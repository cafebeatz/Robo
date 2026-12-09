"""B3 Radar - backend FastAPI independente.

Toda a lógica do analisador B3 fica neste arquivo para o Render iniciar
com: uvicorn server:app --host 0.0.0.0 --port $PORT

Recebe ticks de um feed autorizado e gera sinais informativos PAPER.
Não conecta ao Purple Signal, MongoDB, corretoras ou envia ordens.
"""
from __future__ import annotations

import asyncio
import os
import re
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from strategy import analyze_candles
from btc_engine import state as btc_state, signals as btc_signals, run_btc_collector
from starlette.middleware.cors import CORSMiddleware

ROOT_DIR = Path(__file__).resolve().parent

# Configurações B3
MAX_TICK_AGE_MS = int(os.getenv("B3_MAX_TICK_AGE_MS", "10000"))
LOOKBACK = 20
ATR_PERIOD = 14
STOP_ATR = float(os.getenv("B3_STOP_ATR", "1.2"))
TARGET_ATR = float(os.getenv("B3_TARGET_ATR", "2.0"))

app = FastAPI(
    title="B3 Radar",
    description="Analisador de mercado B3 em modo paper.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Estado em memória do feed e dos sinais
ticks: dict[str, deque] = defaultdict(lambda: deque(maxlen=5000))
candles: dict[str, deque] = defaultdict(lambda: deque(maxlen=500))
signals: dict[str, dict] = {}
last_tick: dict[str, dict] = {}
clients: set[WebSocket] = set()
lock = asyncio.Lock()
btc_collector_task = None
ingested = 0
rejected = 0


class TickIn(BaseModel):
    symbol: str = Field(min_length=3, max_length=24)
    price: float = Field(gt=0)
    volume: float = Field(default=0, ge=0)
    exchange_ts_ms: int = Field(gt=0)
    source: str = Field(min_length=2, max_length=80)


def _now_iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat()


def _valid_symbol(symbol: str) -> bool:
    return bool(re.fullmatch(r"(WIN|WDO)[A-Z]?\d{0,2}", symbol.upper()))


def _update_candle(symbol: str, tick: dict) -> None:
    minute = tick["exchange_ts_ms"] // 60000 * 60000
    series = candles[symbol]
    if not series or series[-1]["ts_ms"] != minute:
        if series and minute < series[-1]["ts_ms"]:
            return
        series.append({
            "ts_ms": minute,
            "open": tick["price"],
            "high": tick["price"],
            "low": tick["price"],
            "close": tick["price"],
            "volume": tick["volume"],
        })
    else:
        candle = series[-1]
        candle["high"] = max(candle["high"], tick["price"])
        candle["low"] = min(candle["low"], tick["price"])
        candle["close"] = tick["price"]
        candle["volume"] += tick["volume"]


def _atr(series: list[dict]) -> float | None:
    if len(series) < ATR_PERIOD + 1:
        return None
    true_ranges = []
    for i in range(1, len(series)):
        current, previous = series[i], series[i - 1]
        true_ranges.append(max(
            current["high"] - current["low"],
            abs(current["high"] - previous["close"]),
            abs(current["low"] - previous["close"]),
        ))
    sample = true_ranges[-ATR_PERIOD:]
    return sum(sample) / len(sample) if sample else None


def _evaluate(symbol: str, tick: dict) -> dict | None:
    """Gera sinal informativo usando a estratégia atual do Purple Signal."""
    series = list(candles[symbol])

    # O último candle está em formação; a estratégia só recebe candles encerrados.
    completed = series[:-1]
    if len(completed) < 50:
        return None

    atr = _atr(completed)
    if atr is None or atr <= 0:
        return None

    analysis = analyze_candles(completed)
    if not analysis.get("ready"):
        return None

    purple_direction = str(analysis.get("direction", "NEUTRO")).upper()
    if purple_direction not in ("CALL", "PUT"):
        return None

    direction = "COMPRA" if purple_direction == "CALL" else "VENDA"
    key = f"{symbol}:{direction}:{tick['exchange_ts_ms'] // 60000}"
    if key in signals:
        return None

    entry = float(tick["price"])
    distance = atr * STOP_ATR
    stop = entry - distance if direction == "COMPRA" else entry + distance
    target_distance = atr * TARGET_ATR
    target = entry + target_distance if direction == "COMPRA" else entry - target_distance

    indicators = analysis.get("indicators") or {}
    trigger = indicators.get("rsi_kdj_primary_trigger") or indicators.get("rsi_kdj_flow_gate") or {}

    return {
        "id": key,
        "symbol": symbol,
        "direction": direction,
        "entry": round(entry, 2),
        "stop_loss": round(stop, 2),
        "take_profit": round(target, 2),
        "atr_1m": round(atr, 2),
        "risk_points": round(distance, 2),
        "reward_points": round(target_distance, 2),
        "rr": round(TARGET_ATR / STOP_ATR, 2),
        "timeframe": "M1",
        "status": "PAPER_SIGNAL",
        "orders_enabled": False,
        "strategy": "PURPLE_SIGNAL_GITHUB_MAIN",
        "strategy_version": indicators.get("strategy_version", "UNKNOWN"),
        "confidence": int(analysis.get("confidence", 0) or 0),
        "strategy_reason": analysis.get("reason", ""),
        "trigger_mode": indicators.get("entry_trigger_mode", trigger.get("trigger_mode", "")),
        "trigger_reason": trigger.get("reason", ""),
        "fusion_score": indicators.get("fusion_score"),
        "fusion_group_scores": indicators.get("fusion_group_scores"),
        "fusion_group_weights": indicators.get("fusion_group_weights"),
        "rsi": indicators.get("rsi"),
        "kdj_k": indicators.get("kdj_k"),
        "kdj_d": indicators.get("kdj_d"),
        "kdj_j": indicators.get("kdj_j"),
        "flow_direction": indicators.get("flow_direction", "NEUTRO"),
        "flow_strength": indicators.get("flow_strength", 0),
        "candle_strength_direction": indicators.get("candle_strength_direction", "NEUTRO"),
        "market_structure_direction": indicators.get("market_structure_direction", "NEUTRO"),
        "exhaustion_reversal_confirmed": indicators.get("rsi_exhaustion_reversal_confirmed", False),
        "exchange_ts": _now_iso(tick["exchange_ts_ms"]),
        "received_ts": _now_iso(tick["received_ts_ms"]),
        "feed_latency_ms": tick["feed_latency_ms"],
        "source": tick["source"],
    }


@app.on_event("startup")
async def start_btc_collector():
    global btc_collector_task
    if btc_collector_task is None or btc_collector_task.done():
        btc_collector_task = asyncio.create_task(run_btc_collector())


@app.on_event("shutdown")
async def stop_btc_collector():
    global btc_collector_task
    if btc_collector_task and not btc_collector_task.done():
        btc_collector_task.cancel()
        try:
            await btc_collector_task
        except asyncio.CancelledError:
            pass


@app.get("/api/btc/status", tags=["BTC - paper analyzer"])
async def btc_status():
    return {**btc_state, "signals_count": len(btc_signals), "orders_enabled": False}


@app.get("/api/btc/signals", tags=["BTC - paper analyzer"])
async def btc_recent_signals(limit: int = 50):
    return {"items": btc_signals[:max(1, min(limit, 100))], "orders_enabled": False}


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(ROOT_DIR / "index.html", media_type="text/html")


@app.get("/api/health", tags=["Health"])
async def health():
    return JSONResponse({
        "service": "B3 Radar",
        "status": "ok",
        "mode": "PAPER_ONLY",
        "orders_enabled": False,
    })


@app.post("/api/b3/tick", tags=["B3 - paper analyzer"])
async def ingest_tick(
    payload: TickIn,
    x_b3_ingest_key: str | None = Header(default=None),
):
    global ingested, rejected

    secret = os.getenv("B3_INGEST_KEY", "")
    if not secret or x_b3_ingest_key != secret:
        raise HTTPException(
            status_code=401,
            detail="Feed não autorizado. Configure B3_INGEST_KEY.",
        )

    symbol = payload.symbol.upper()
    if not _valid_symbol(symbol):
        rejected += 1
        raise HTTPException(
            status_code=422,
            detail="Símbolo inválido: use contratos WIN ou WDO.",
        )

    started = time.perf_counter_ns()
    received_ms = time.time_ns() // 1_000_000

    # Alguns adaptadores enviam Unix timestamp em segundos, apesar do campo
    # exchange_ts_ms. Normaliza segundos para milissegundos antes da validação.
    exchange_ts_ms = int(payload.exchange_ts_ms)
    if exchange_ts_ms < 100_000_000_000:
        exchange_ts_ms *= 1000

    age = received_ms - exchange_ts_ms
    if age < -500 or age > MAX_TICK_AGE_MS:
        rejected += 1
        raise HTTPException(
            status_code=422,
            detail=f"Tick fora da janela permitida ({age} ms).",
        )

    previous = last_tick.get(symbol)
    if previous and exchange_ts_ms < previous["exchange_ts_ms"]:
        rejected += 1
        raise HTTPException(status_code=409, detail="Tick fora de ordem.")

    tick = {
        "symbol": symbol,
        "price": payload.price,
        "volume": payload.volume,
        "exchange_ts_ms": exchange_ts_ms,
        "received_ts_ms": received_ms,
        "feed_latency_ms": max(0, age),
        "source": payload.source,
    }

    async with lock:
        ticks[symbol].append(tick)
        _update_candle(symbol, tick)
        last_tick[symbol] = tick
        ingested += 1
        signal = _evaluate(symbol, tick)
        tick["processing_ms"] = round(
            (time.perf_counter_ns() - started) / 1_000_000, 3
        )
        if signal:
            signal["processing_ms"] = tick["processing_ms"]
            signals[signal["id"]] = signal

        snapshot = {"type": "tick", **tick}
        if signal:
            snapshot["signal"] = signal

    stale = []
    for ws in list(clients):
        try:
            await ws.send_json(snapshot)
        except Exception:
            stale.append(ws)
    for ws in stale:
        clients.discard(ws)

    return {
        "accepted": True,
        "symbol": symbol,
        "feed_latency_ms": tick["feed_latency_ms"],
        "processing_ms": tick["processing_ms"],
        "signal": signal,
    }


@app.get("/api/b3/status", tags=["B3 - paper analyzer"])
async def b3_status():
    now = time.time_ns() // 1_000_000
    feed = {}
    for symbol, tick in last_tick.items():
        age = now - tick["exchange_ts_ms"]
        feed[symbol] = {
            "price": tick["price"],
            "source": tick["source"],
            "age_ms": age,
            "fresh": 0 <= age <= MAX_TICK_AGE_MS,
            "feed_latency_ms": tick["feed_latency_ms"],
            "processing_ms": tick.get("processing_ms"),
        }

    fresh_symbols = [symbol for symbol, item in feed.items() if item["fresh"]]
    key_configured = bool(os.getenv("B3_INGEST_KEY"))
    feed_active = bool(fresh_symbols)
    if feed_active:
        feed_note = "Feed B3 recebendo cotações recentes: " + ", ".join(fresh_symbols)
    elif key_configured:
        feed_note = (
            "Chave de ingestão configurada, mas nenhum tick recente chegou. "
            "Conecte o coletor do seu fornecedor autorizado ao POST /api/b3/tick."
        )
    else:
        feed_note = (
            "Feed B3 não configurado. Cadastre B3_INGEST_KEY no Render e conecte "
            "um fornecedor autorizado ao POST /api/b3/tick. Nenhum preço é inventado."
        )

    return {
        "market": "B3",
        "mode": "PAPER_ONLY",
        "orders_enabled": False,
        "feed_configured": key_configured,
        "feed_active": feed_active,
        "feed_status": "LIVE" if feed_active else "WAITING_FOR_PROVIDER",
        "feed_note": feed_note,
        "ingest_endpoint": "/api/b3/tick",
        "required_header": "X-B3-Ingest-Key",
        "timestamp_unit": "Unix milliseconds (seconds also normalized automatically)",
        "max_tick_age_ms": MAX_TICK_AGE_MS,
        "symbols": feed,
        "symbols_count": len(feed),
        "fresh_symbols": fresh_symbols,
        "ticks_received": ingested,
        "ticks_rejected": rejected,
        "signals_count": len(signals),
        "stop_atr": STOP_ATR,
        "target_atr": TARGET_ATR,
        "strategy": "PURPLE_SIGNAL_GITHUB_MAIN",
        "strategy_version": "V17_RSI14_DIRECTION_KDJ933_CONFIRMATION",
    }


@app.get("/api/b3/signals", tags=["B3 - paper analyzer"])
async def b3_signals(limit: int = 50):
    limit = max(1, min(limit, 200))
    items = sorted(
        signals.values(),
        key=lambda item: item["exchange_ts"],
        reverse=True,
    )[:limit]
    return {"items": items, "orders_enabled": False}


@app.websocket("/api/b3/stream")
async def b3_stream(ws: WebSocket):
    await ws.accept()
    clients.add(ws)
    try:
        await ws.send_json({
            "type": "status",
            "market": "B3",
            "orders_enabled": False,
        })
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        clients.discard(ws)
