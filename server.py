"""B3 Radar API: B3 tick ingestion + consolidated BTC paper analysis."""
from __future__ import annotations

import asyncio
import os
import re
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from pymongo import MongoClient
from starlette.middleware.cors import CORSMiddleware

from strategy import analyze_candles
from btc_engine import state as btc_state, signals as btc_signals, run_btc_collector
from b3_sources import state as b3_provider_state, run_collector as run_b3_provider_collector
from cedro_feed import CedroFeed

ROOT_DIR = Path(__file__).resolve().parent
MAX_TICK_AGE_MS = int(os.getenv("B3_MAX_TICK_AGE_MS", "10000"))
ATR_PERIOD = 14
STOP_ATR = float(os.getenv("B3_STOP_ATR", "1.2"))
TARGET_ATR = float(os.getenv("B3_TARGET_ATR", "2.0"))
MAX_SIGNALS = 300

app = FastAPI(title="BTC Signal Radar", description="Sinais de Bitcoin em modo paper.", version="2.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False,
                   allow_methods=["*"], allow_headers=["*"])

ticks = defaultdict(lambda: deque(maxlen=5000))
candles = defaultdict(lambda: deque(maxlen=500))
signals = {}
last_tick = {}
processed_candles = set()
clients = set()
lock = asyncio.Lock()
btc_collector_task = None
b3_provider_task = None
cedro_feed = CedroFeed()
ingested = 0
rejected = 0



# Configuração compatível com StrategyConfig do Mesa B3 (Base44).
# Persistida em MongoDB para sobreviver a reinícios e novos deploys.
B3_CONFIG_DEFAULTS = {
    "symbol": "WINZ26", "feed_source": "b3", "feed_symbol": "",
    "tick_size": 5, "point_value": 0.2, "risk_per_trade": 200,
    "daily_loss_limit": 600, "max_trades": 4, "max_lot": 20,
    "cost_per_contract": 0.2, "rr": 2, "session_start": "09:05",
    "session_end": "17:45", "cooldown_min": 3,
    "min_confluence_trend": 0.62, "min_confluence_reversal": 0.72,
    "w_context": 0.35, "w_trigger": 0.3, "w_book": 0.15, "w_agents": 0.2,
    "use_book": False, "use_agents": False, "j_high": 100, "j_low": 0,
    "k_high": 80, "k_low": 20, "rsi_high": 70, "rsi_low": 30,
    "book_imbalance": 0, "agents_net": 0,
}
b3_config = dict(B3_CONFIG_DEFAULTS)
b3_config_updated_at = None
mongo_client = None
b3_config_collection = None
b3_config_persistence = {"enabled": False, "status": "not_configured"}


def _connect_config_store():
    global mongo_client, b3_config_collection, b3_config_persistence
    mongo_url = os.getenv("MONGO_URL", "").strip()
    db_name = os.getenv("DB_NAME", "").strip()
    if not mongo_url or not db_name:
        b3_config_persistence = {"enabled": False, "status": "missing_mongo_environment"}
        return
    try:
        mongo_client = MongoClient(mongo_url, serverSelectionTimeoutMS=4000,
                                   connectTimeoutMS=4000, socketTimeoutMS=4000)
        mongo_client.admin.command("ping")
        b3_config_collection = mongo_client[db_name][os.getenv("B3_CONFIG_COLLECTION", "b3_radar_config")]
        b3_config_persistence = {"enabled": True, "status": "connected"}
    except Exception as exc:
        b3_config_collection = None
        b3_config_persistence = {"enabled": False, "status": "unavailable",
                                 "error": type(exc).__name__}


def _load_persisted_b3_config():
    global b3_config, b3_config_updated_at
    if b3_config_collection is None:
        return
    try:
        doc = b3_config_collection.find_one({"_id": "b3_config"})
        if doc and isinstance(doc.get("config"), dict):
            b3_config = _clean_b3_config(doc["config"])
            b3_config_updated_at = doc.get("updated_at")
            b3_config_persistence.update({"enabled": True, "status": "connected"})
    except Exception as exc:
        b3_config_persistence.update({"enabled": False, "status": "read_error",
                                      "error": type(exc).__name__})


def _persist_b3_config(config: dict, updated_at: str):
    if b3_config_collection is None:
        raise HTTPException(status_code=503, detail="MongoDB indisponível: configuração não foi salva. Verifique MONGO_URL e DB_NAME no Render.")
    try:
        b3_config_collection.update_one(
            {"_id": "b3_config"},
            {"$set": {"config": config, "updated_at": updated_at,
                      "updated_by": "b3_radar"}},
            upsert=True,
        )
        b3_config_persistence.update({"enabled": True, "status": "connected"})
    except Exception as exc:
        b3_config_persistence.update({"enabled": False, "status": "write_error",
                                      "error": type(exc).__name__})
        raise HTTPException(status_code=503, detail="Falha ao persistir configuração no MongoDB: " + type(exc).__name__)


class B3ConfigIn(BaseModel):
    config: dict


def _clean_b3_config(incoming: dict) -> dict:
    clean = dict(B3_CONFIG_DEFAULTS)
    for key in clean:
        if key in incoming:
            clean[key] = incoming[key]
    for key in ("symbol", "feed_symbol"):
        clean[key] = str(clean[key] or "").strip().upper()
    if not _valid_symbol(clean["symbol"]):
        raise HTTPException(status_code=422, detail="Símbolo principal inválido. Use WIN/WDO + vencimento.")
    if clean["feed_symbol"] and not _valid_symbol(clean["feed_symbol"]):
        raise HTTPException(status_code=422, detail="Código do feed inválido. Use WIN/WDO + vencimento.")
    numeric = ("tick_size", "point_value", "risk_per_trade", "daily_loss_limit",
               "max_trades", "max_lot", "cost_per_contract", "rr", "cooldown_min",
               "min_confluence_trend", "min_confluence_reversal", "w_context",
               "w_trigger", "w_book", "w_agents", "j_high", "j_low", "k_high",
               "k_low", "rsi_high", "rsi_low", "book_imbalance", "agents_net")
    for key in numeric:
        try:
            clean[key] = float(clean[key])
        except (TypeError, ValueError):
            raise HTTPException(status_code=422, detail=f"Configuração numérica inválida: {key}.")
        if not __import__("math").isfinite(clean[key]):
            raise HTTPException(status_code=422, detail=f"Configuração não finita: {key}.")
    if clean["tick_size"] <= 0 or clean["point_value"] < 0 or clean["risk_per_trade"] <= 0:
        raise HTTPException(status_code=422, detail="Tick, valor do ponto e risco precisam ser positivos.")
    if clean["max_trades"] < 1 or clean["max_lot"] < 1 or clean["rr"] <= 0 or clean["cooldown_min"] < 0:
        raise HTTPException(status_code=422, detail="Limites de operação inválidos.")
    # Não aceitar ativação manual de fontes que ainda não existem no Radar.
    clean["use_book"] = False
    clean["use_agents"] = False
    if clean["feed_source"] not in ("off", "b3", "yahoo", "binance", "brapi"):
        raise HTTPException(status_code=422, detail="Fonte de dados inválida.")
    for key in ("session_start", "session_end"):
        value = str(clean[key])
        if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value):
            raise HTTPException(status_code=422, detail=f"Horário inválido: {key}.")
        clean[key] = value
    for key in ("min_confluence_trend", "min_confluence_reversal", "w_context", "w_trigger", "w_book", "w_agents"):
        if not 0 <= clean[key] <= 1:
            raise HTTPException(status_code=422, detail=f"Valor fora de 0 a 1: {key}.")
    for key in ("book_imbalance", "agents_net"):
        if not -1 <= clean[key] <= 1:
            raise HTTPException(status_code=422, detail=f"Valor fora de -1 a 1: {key}.")
    if clean["rsi_low"] >= clean["rsi_high"] or not (0 <= clean["rsi_low"] <= 100 and 0 <= clean["rsi_high"] <= 100):
        raise HTTPException(status_code=422, detail="Limites de RSI inválidos: venda deve ser menor que compra, entre 0 e 100.")
    if clean["k_low"] >= clean["k_high"] or not (0 <= clean["k_low"] <= 100 and 0 <= clean["k_high"] <= 100):
        raise HTTPException(status_code=422, detail="Limites de K inválidos: venda deve ser menor que compra, entre 0 e 100.")
    if clean["j_low"] >= clean["j_high"]:
        raise HTTPException(status_code=422, detail="Limites de J inválidos: venda deve ser menor que compra.")
    if clean["w_context"] + clean["w_trigger"] <= 0:
        raise HTTPException(status_code=422, detail="A soma dos pesos ativos de contexto e gatilho deve ser maior que zero.")
    return clean


def _market_now():
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("America/Sao_Paulo"))


def _within_session(now=None):
    now = now or _market_now()
    start_h, start_m = map(int, b3_config["session_start"].split(":"))
    end_h, end_m = map(int, b3_config["session_end"].split(":"))
    current = now.hour * 60 + now.minute
    return start_h * 60 + start_m <= current <= end_h * 60 + end_m


def _today_signal_count(now=None):
    from zoneinfo import ZoneInfo
    day = (now or _market_now()).date().isoformat()
    count = 0
    for item in signals.values():
        try:
            stamp = datetime.fromisoformat(str(item.get("received_ts", "")).replace("Z", "+00:00"))
            if stamp.astimezone(ZoneInfo("America/Sao_Paulo")).date().isoformat() == day:
                count += 1
        except (TypeError, ValueError):
            continue
    return count


def _cooldown_active(symbol: str, now=None) -> bool:
    from zoneinfo import ZoneInfo
    cooldown = float(b3_config["cooldown_min"])
    if cooldown <= 0:
        return False
    now = now or datetime.now(timezone.utc)
    for item in signals.values():
        if item.get("symbol") != symbol:
            continue
        try:
            created = datetime.fromisoformat(str(item.get("received_ts", "")).replace("Z", "+00:00"))
            if (now - created.astimezone(timezone.utc)).total_seconds() < cooldown * 60:
                return True
        except (TypeError, ValueError):
            continue
    return False



class TickIn(BaseModel):
    symbol: str = Field(min_length=3, max_length=24)
    price: float = Field(gt=0)
    volume: float = Field(default=0, ge=0)
    exchange_ts_ms: int = Field(gt=0)
    source: str = Field(min_length=2, max_length=80)


class TickBatchIn(BaseModel):
    ticks: List[TickIn] = Field(min_length=1, max_length=500)


def _iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat()


def _valid_symbol(symbol: str) -> bool:
    return bool(re.fullmatch(r"(WIN|WDO)[A-Z]?\d{0,2}", symbol.upper()))


def _append_tick_to_candle(symbol: str, tick: dict) -> Optional[dict]:
    """Fecha e devolve o candle anterior quando chega o primeiro tick do minuto seguinte."""
    minute = tick["exchange_ts_ms"] // 60000 * 60000
    series = candles[symbol]
    closed = None
    if not series:
        series.append({"ts_ms": minute, "open": tick["price"], "high": tick["price"],
                       "low": tick["price"], "close": tick["price"], "volume": tick["volume"]})
    elif minute > series[-1]["ts_ms"]:
        closed = dict(series[-1])
        series.append({"ts_ms": minute, "open": tick["price"], "high": tick["price"],
                       "low": tick["price"], "close": tick["price"], "volume": tick["volume"]})
    elif minute == series[-1]["ts_ms"]:
        candle = series[-1]
        candle["high"] = max(candle["high"], tick["price"])
        candle["low"] = min(candle["low"], tick["price"])
        candle["close"] = tick["price"]
        candle["volume"] += tick["volume"]
    # Ticks atrasados não alteram candles já encerrados.
    return closed


def _atr(series: list[dict]) -> Optional[float]:
    if len(series) < ATR_PERIOD + 1:
        return None
    ranges = []
    for i in range(1, len(series)):
        cur, prev = series[i], series[i - 1]
        ranges.append(max(cur["high"] - cur["low"],
                          abs(cur["high"] - prev["close"]),
                          abs(cur["low"] - prev["close"])))
    sample = ranges[-ATR_PERIOD:]
    return sum(sample) / len(sample) if sample else None


def _evaluate_closed_candle(symbol: str, closed_candle: dict) -> Optional[dict]:
    selected_symbol = (b3_config.get("feed_symbol") or b3_config.get("symbol") or "").upper()
    cedro_enabled = os.getenv("CEDRO_FEED_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")
    cedro_symbols = {
        item.strip().upper()
        for item in os.getenv("CEDRO_SYMBOLS", "WINZ26,WDOZ26").split(",")
        if item.strip()
    } if cedro_enabled else set()
    # Este radar opera somente o contrato selecionado; não mistura WIN com WDO.
    allowed_symbols = {selected_symbol} if selected_symbol else set()
    if cedro_enabled and selected_symbol not in cedro_symbols:
        return None
    if b3_config.get("feed_source") == "off" or symbol not in allowed_symbols:
        return None
    now_sp = _market_now()
    if not _within_session(now_sp) or _today_signal_count(now_sp) >= int(b3_config["max_trades"]):
        return None
    if _cooldown_active(symbol):
        return None
    series = list(candles[symbol])
    # O candle recém-iniciado é removido; somente candles completamente encerrados entram na estratégia.
    completed = [c for c in series if c["ts_ms"] <= closed_candle["ts_ms"]]
    candle_id = int(closed_candle["ts_ms"])
    dedupe_key = (symbol, candle_id)
    if dedupe_key in processed_candles:
        return None
    processed_candles.add(dedupe_key)
    if len(completed) < 50:
        return None

    atr = _atr(completed)
    if atr is None or atr <= 0:
        return None

    # strategy.py aceita list[dict] e exige candles OHLCV fechados.
    analysis = analyze_candles(completed)
    if not analysis.get("ready"):
        return None
    raw_direction = str(analysis.get("direction", "NEUTRO")).upper()
    if raw_direction not in ("CALL", "PUT"):
        return None

    indicators = analysis.get("indicators") or {}
    trigger = indicators.get("rsi_kdj_primary_trigger") or indicators.get("rsi_kdj_flow_gate") or {}
    trigger_mode = str(trigger.get("trigger_mode", indicators.get("entry_trigger_mode", ""))).upper()
    is_reversal = "REVERS" in trigger_mode or "EXHAUST" in trigger_mode
    min_confidence = float(b3_config["min_confluence_reversal" if is_reversal else "min_confluence_trend"]) * 100
    confidence = float(analysis.get("confidence", 0) or 0)
    if confidence < min_confidence:
        return None

    direction = "COMPRA" if raw_direction == "CALL" else "VENDA"
    entry = float(closed_candle["close"])
    tick_size = float(b3_config["tick_size"])
    stop_distance = atr * STOP_ATR
    stop = entry - stop_distance if direction == "COMPRA" else entry + stop_distance
    swing_high = float(indicators.get("last_swing_high") or max(c["high"] for c in completed[-80:]))
    swing_low = float(indicators.get("last_swing_low") or min(c["low"] for c in completed[-80:]))
    if swing_high <= swing_low:
        swing_high = max(c["high"] for c in completed[-80:])
        swing_low = min(c["low"] for c in completed[-80:])
    fib_span = max(swing_high - swing_low, atr)
    if direction == "COMPRA":
        fib_base = swing_high
        fib_targets = [fib_base + fib_span * x for x in (0.272, 0.618, 1.0)]
        if fib_targets[0] <= entry:
            risk_unit = max(entry - stop, atr)
            fib_targets = [entry + risk_unit * x for x in (1.272, 1.618, 2.0)]
    else:
        fib_base = swing_low
        fib_targets = [fib_base - fib_span * x for x in (0.272, 0.618, 1.0)]
        if fib_targets[0] >= entry:
            risk_unit = max(stop - entry, atr)
            fib_targets = [entry - risk_unit * x for x in (1.272, 1.618, 2.0)]
    stop = round(round(stop / tick_size) * tick_size, 8)
    fib_targets = [round(round(value / tick_size) * tick_size, 8) for value in fib_targets]
    target = fib_targets[0]
    per_contract_risk = abs(entry - stop) * float(b3_config["point_value"]) + 2 * float(b3_config["cost_per_contract"])
    lot = min(int(b3_config["max_lot"]), int(float(b3_config["risk_per_trade"]) / per_contract_risk)) if per_contract_risk > 0 else 0
    if lot < 1:
        return None
    estimated_risk_brl = round(per_contract_risk * lot, 2)
    stop_distance = abs(entry - stop)
    target_distance = abs(target - entry)
    return {
        "id": f"{symbol}:{candle_id}", "candle_id": candle_id,
        "symbol": symbol, "direction": direction, "entry": round(entry, 2),
        "stop_loss": round(stop, 2), "stop_win": round(target, 2),
        "take_profit": round(target, 2), "take_profit_2": round(fib_targets[1], 2),
        "take_profit_3": round(fib_targets[2], 2),
        "fib_extension_1": 1.272, "fib_extension_2": 1.618, "fib_extension_3": 2.0,
        "fib_swing_high": round(swing_high, 2), "fib_swing_low": round(swing_low, 2),
        "candle_history": [{**c, "time": int(c["ts_ms"] // 1000)} for c in completed[-80:]],
        "signal_candle_time": int(candle_id // 1000),
        "atr_1m": round(atr, 2), "risk_points": round(stop_distance, 2),
        "reward_points": round(target_distance, 2), "rr": round(float(b3_config["rr"]), 2),
        "timeframe": "M1", "status": "PAPER_SIGNAL", "orders_enabled": False,
        "strategy": "PURPLE_SIGNAL_GITHUB_MAIN",
        "config_source": "MESA_B3_COMPATIBLE_SETTINGS",
        "book_applied": False, "agents_applied": False,
        "strategy_version": indicators.get("strategy_version", "UNKNOWN"),
        "confidence": int(confidence),
        "min_confidence_required": round(min_confidence, 1),
        "lot": lot, "estimated_risk_brl": estimated_risk_brl,
        "risk_budget_brl": float(b3_config["risk_per_trade"]),
        "rr_configured": float(b3_config["rr"]),
        "strategy_reason": analysis.get("reason", ""),
        "trigger_mode": indicators.get("entry_trigger_mode", trigger.get("trigger_mode", "")),
        "trigger_reason": trigger.get("reason", ""),
        "fusion_score": indicators.get("fusion_score"),
        "fusion_context_score": indicators.get("fusion_context_score"),
        "fusion_trigger_score": indicators.get("fusion_trigger_score"),
        "fusion_context_quality": indicators.get("fusion_context_quality"),
        "fusion_group_scores": indicators.get("fusion_group_scores"),
        "fusion_group_weights": indicators.get("fusion_group_weights"),
        "fusion_active_weights": indicators.get("fusion_active_weights"),
        "fusion_configured_weights": indicators.get("fusion_configured_weights"),
        "fusion_context_group_weights": indicators.get("fusion_context_group_weights"),
        "fusion_trigger_components": indicators.get("fusion_trigger_components"),
        "confluence_passed": indicators.get("fusion_confluence_passed", False),
        "minimum_confluence": indicators.get("fusion_minimum_confluence", min_confidence / 100.0),
        "rsi": indicators.get("rsi"), "rsi_direction": indicators.get("rsi_direction"),
        "kdj_k": indicators.get("kdj_k"), "kdj_d": indicators.get("kdj_d"), "kdj_j": indicators.get("kdj_j"),
        "kdj_j_crossed_up": trigger.get("kdj_j_crossed_up", False),
        "kdj_j_crossed_down": trigger.get("kdj_j_crossed_down", False),
        "flow_direction": indicators.get("flow_direction", "NEUTRO"),
        "flow_strength": indicators.get("flow_strength", 0),
        "flow_alignment": trigger.get("flow_alignment", 0),
        "candle_strength_direction": indicators.get("candle_strength_direction", "NEUTRO"),
        "candle_alignment": trigger.get("candle_alignment", 0),
        "candle_confirmation_passed": trigger.get("candle_confirmation_passed", False),
        "flow_confirmation_passed": trigger.get("flow_confirmation_passed", False),
        "market_structure_direction": indicators.get("market_structure_direction", "NEUTRO"),
        "exhaustion_reversal_confirmed": indicators.get("rsi_exhaustion_reversal_confirmed", False),
        "exchange_ts": _iso(candle_id + 59999),
        "received_ts": datetime.now(timezone.utc).isoformat(),
        "source": last_tick.get(symbol, {}).get("source", "feed externo autorizado")
    }


async def _broadcast(message: dict):
    stale = []
    for ws in list(clients):
        try:
            await ws.send_json(message)
        except Exception:
            stale.append(ws)
    for ws in stale:
        clients.discard(ws)


async def _ingest_cedro_tick(tick: dict):
    """Normaliza negócio Cedro e reutiliza as validações do endpoint oficial."""
    secret = os.getenv("B3_INGEST_KEY", "")
    if not secret:
        return
    try:
        await ingest_tick(TickIn(**tick), secret)
    except HTTPException as exc:
        if exc.status_code not in (409, 422):
            raise


@app.on_event("startup")
async def startup():
    global btc_collector_task, b3_provider_task
    if btc_collector_task is None or btc_collector_task.done():
        btc_collector_task = asyncio.create_task(run_btc_collector())

    # Referências públicas WIN/WDO (EOD/atrasadas) são coletadas separadamente.
    # Nunca alimentam candles M1 nem geram sinais.
    if b3_provider_task is None or b3_provider_task.done():
        b3_provider_task = asyncio.create_task(run_b3_provider_collector())

    # O Cedro só gera ticks M1 quando houver credenciais e licença válidas.
    cedro_enabled = os.getenv("CEDRO_FEED_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")
    if cedro_enabled:
        cedro_feed.start(asyncio.get_running_loop(), _ingest_cedro_tick)


@app.on_event("shutdown")
async def shutdown():
    global btc_collector_task, b3_provider_task
    cedro_feed.stop()
    for task in (btc_collector_task, b3_provider_task):
        if task and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(ROOT_DIR / "index.html", media_type="text/html")


@app.get("/api/health")
async def health():
    return JSONResponse({"service": "B3 Radar", "status": "ok", "mode": "PAPER_ONLY",
                         "orders_enabled": False, "version": "2.0.0"})


@app.get("/api/btc/status")
async def btc_status():
    return {**btc_state, "signals_count": len(btc_signals), "orders_enabled": False}


@app.get("/api/btc/signals")
async def btc_recent_signals(limit: int = 50):
    now = datetime.now(timezone.utc)
    items = []
    for signal in btc_signals[:max(1, min(limit, 100))]:
        item = dict(signal)
        try:
            created = datetime.fromisoformat(str(item.get("timestamp", "")).replace("Z", "+00:00"))
            elapsed = max(0, int((now - created).total_seconds()))
            item["time_in_trade_seconds"] = elapsed
            item["time_in_trade_label"] = (
                f"{elapsed // 3600:02d}:{(elapsed % 3600) // 60:02d}:{elapsed % 60:02d}"
            )
        except (TypeError, ValueError):
            item["time_in_trade_seconds"] = None
            item["time_in_trade_label"] = "—"
        item["duration_semantics"] = "TEMPO_DESDE_SINAL_PAPER_NAO_E_POSICAO_REAL"
        items.append(item)
    return {"items": items, "orders_enabled": False}


@app.post("/api/b3/tick")
async def ingest_tick(payload: TickIn, x_b3_ingest_key: str | None = Header(default=None)):
    global ingested, rejected
    secret = os.getenv("B3_INGEST_KEY", "")
    if not secret or x_b3_ingest_key != secret:
        raise HTTPException(status_code=401, detail="Feed não autorizado. Configure B3_INGEST_KEY.")

    symbol = payload.symbol.upper()
    if not _valid_symbol(symbol):
        rejected += 1
        raise HTTPException(status_code=422, detail="Símbolo inválido: use WIN ou WDO.")

    received_ms = time.time_ns() // 1_000_000
    exchange_ms = int(payload.exchange_ts_ms)
    if exchange_ms < 100_000_000_000:
        exchange_ms *= 1000
    age = received_ms - exchange_ms
    if age < -500 or age > MAX_TICK_AGE_MS:
        rejected += 1
        raise HTTPException(status_code=422, detail=f"Tick fora da janela permitida ({age} ms).")

    previous = last_tick.get(symbol)
    if previous and exchange_ms < previous["exchange_ts_ms"]:
        rejected += 1
        raise HTTPException(status_code=409, detail="Tick fora de ordem.")

    tick = {"symbol": symbol, "price": float(payload.price), "volume": float(payload.volume),
            "exchange_ts_ms": exchange_ms, "received_ts_ms": received_ms,
            "feed_latency_ms": max(0, age), "source": payload.source}

    async with lock:
        closed = _append_tick_to_candle(symbol, tick)
        ticks[symbol].append(tick)
        last_tick[symbol] = tick
        ingested += 1
        signal = _evaluate_closed_candle(symbol, closed) if closed else None
        if closed:
            for existing in signals.values():
                if existing.get("symbol") == symbol and closed["ts_ms"] > existing.get("candle_id", 0):
                    history = existing.setdefault("candle_history", [])
                    history.append({**closed, "time": int(closed["ts_ms"] // 1000)})
                    existing["candle_history"] = history[-240:]
        if signal:
            signals[signal["id"]] = signal
            if len(signals) > MAX_SIGNALS:
                oldest = sorted(signals, key=lambda k: signals[k]["candle_id"])[:len(signals)-MAX_SIGNALS]
                for key in oldest:
                    signals.pop(key, None)

    await _broadcast({"type": "tick", **tick, "signal": signal})
    return {"accepted": True, "symbol": symbol, "feed_latency_ms": tick["feed_latency_ms"],
            "signal": signal, "closed_candle_evaluated": closed is not None}



@app.post("/api/b3/tick/batch")
async def ingest_tick_batch(payload: TickBatchIn, x_b3_ingest_key: str | None = Header(default=None)):
    """Recebe lotes do adaptador do fornecedor sem relaxar a autenticação/validação por tick."""
    accepted = 0
    rejected_items = []
    for index, item in enumerate(payload.ticks):
        try:
            await ingest_tick(item, x_b3_ingest_key)
            accepted += 1
        except HTTPException as exc:
            rejected_items.append({"index": index, "status": exc.status_code, "detail": exc.detail})
    return {
        "accepted": accepted,
        "rejected": len(rejected_items),
        "received": len(payload.ticks),
        "errors": rejected_items[:50],
    }


@app.get("/api/b3/integration")
async def b3_integration_guide():
    return {
        "status": "ready_for_authorized_provider",
        "native_cedro_adapter": {
            "enabled_by_env": "CEDRO_FEED_ENABLED=true",
            "credentials": ["CEDRO_USER", "CEDRO_PASSWORD"],
            "symbols_env": "CEDRO_SYMBOLS (ex.: WINZ26,WDOZ26)",
            "realtime_env": "CEDRO_ACTIVE_REALTIME=true",
            "commands": "GQT <symbol> S",
            "notes": "Conector oficial cd3_connector; exige permissão RealTime e assinatura que inclua fita de negócios GQT."
        },
        "single_tick_endpoint": "/api/b3/tick",
        "batch_endpoint": "/api/b3/tick/batch",
        "method": "POST",
        "required_header": "X-B3-Ingest-Key",
        "content_type": "application/json",
        "required_fields": {
            "symbol": "WIN ou WDO + vencimento (ex.: WINZ26, WDOZ26)",
            "price": "preço real do negócio",
            "volume": "volume negociado no tick (0 se o fornecedor não disponibilizar)",
            "exchange_ts_ms": "timestamp da bolsa em Unix milliseconds (Unix seconds também é aceito)",
            "source": "nome identificável do fornecedor/adaptador",
        },
        "example": {
            "symbol": "WINZ26",
            "price": 130000.0,
            "volume": 1,
            "exchange_ts_ms": 1796846400000,
            "source": "nome-do-fornecedor",
        },
        "batch_example": {"ticks": [{
            "symbol": "WINZ26", "price": 130000.0, "volume": 1,
            "exchange_ts_ms": 1796846400000, "source": "nome-do-fornecedor"
        }]},
        "max_batch_size": 500,
        "max_tick_age_ms": MAX_TICK_AGE_MS,
        "note": "Exemplos são apenas formato de integração, não cotações reais. Não usar candles sintéticos.",
    }


@app.get("/api/b3/config")
async def get_b3_config():
    return {
        "config": dict(b3_config),
        "updated_at": b3_config_updated_at,
        "config_key_required": True,
        "integration": {
            "settings_schema": "Mesa B3 / StrategyConfig",
            "book_available": False, "agents_available": False,
            "strategy_model": "B3_CONTEXT_TRIGGER_PURPLE_SIGNAL",
            "active_strategy_weights": ["context", "trigger"],
            "inactive_strategy_weights": ["book", "agents"],
            "book_note": "O feed B3 atual recebe ticks, não book de ofertas.",
            "agents_note": "Não há endpoint de agentes conectado nesta integração.",
            "daily_loss_enforcement": False,
            "daily_loss_note": "O Radar não recebe P&L confirmado de ordens; limite diário de perda não pode ser aplicado como resultado real.",
            "persistent": bool(b3_config_persistence.get("enabled")),
            "persistence": dict(b3_config_persistence),
            "persistence_note": "Configuração salva em MongoDB e recuperada no startup." if b3_config_persistence.get("enabled") else "MongoDB não conectado; salvamento bloqueado para evitar perda silenciosa."
        }
    }


@app.put("/api/b3/config")
async def update_b3_config(payload: B3ConfigIn, x_b3_config_key: str | None = Header(default=None)):
    global b3_config, b3_config_updated_at
    secret = os.getenv("B3_CONFIG_KEY", "").strip()
    if not secret or x_b3_config_key != secret:
        raise HTTPException(status_code=401, detail="Configure B3_CONFIG_KEY no Render e informe a chave no painel.")
    clean = _clean_b3_config(payload.config)
    updated_at = datetime.now(timezone.utc).isoformat()
    await asyncio.to_thread(_persist_b3_config, clean, updated_at)
    b3_config = clean
    b3_config_updated_at = updated_at
    await _broadcast({"type": "config", "updated_at": b3_config_updated_at})
    return {"saved": True, "persistent": True, "config": dict(b3_config), "updated_at": b3_config_updated_at}


@app.get("/api/b3/providers")
async def b3_providers():
    return b3_provider_state


@app.get("/api/b3/status")
async def b3_status():
    now = time.time_ns() // 1_000_000
    feed = {}
    for symbol, tick in last_tick.items():
        age = now - tick["exchange_ts_ms"]
        feed[symbol] = {"price": tick["price"], "source": tick["source"], "age_ms": age,
                        "fresh": 0 <= age <= MAX_TICK_AGE_MS,
                        "feed_latency_ms": tick["feed_latency_ms"]}
    fresh = [s for s, x in feed.items() if x["fresh"]]
    configured = bool(os.getenv("B3_INGEST_KEY"))
    cedro_status = cedro_feed.get_status()
    if fresh:
        note = "Feed B3 recebendo ticks recentes: " + ", ".join(fresh)
    elif cedro_status.get("status") in ("starting", "authenticating", "connected"):
        note = "Adaptador Cedro: " + str(cedro_status.get("note") or "conectando.")
    elif cedro_status.get("status") in ("missing_credentials", "error", "disconnected"):
        note = "Adaptador Cedro: " + str(cedro_status.get("note") or cedro_status.get("last_error") or "verifique a conexão.")
    elif configured:
        note = "Chave de ingestão configurada; aguardando feed intraday autorizado ou ativação do adaptador Cedro."
    else:
        note = "B3_INGEST_KEY ausente. Configure a chave no Render e conecte o feed autorizado."
    return {
        "market": "B3", "mode": "PAPER_ONLY", "orders_enabled": False,
        "feed_configured": configured, "feed_active": bool(fresh),
        "feed_status": "LIVE" if fresh else "WAITING_FOR_PROVIDER", "feed_note": note,
        "ingest_endpoint": "/api/b3/tick", "batch_ingest_endpoint": "/api/b3/tick/batch",
        "integration_guide": "/api/b3/integration", "required_header": "X-B3-Ingest-Key",
        "timestamp_unit": "Unix milliseconds; segundos também são normalizados",
        "max_tick_age_ms": MAX_TICK_AGE_MS, "symbols": feed,
        "symbols_count": len(feed), "fresh_symbols": fresh, "ticks_received": ingested,
        "ticks_rejected": rejected, "signals_count": len(signals),
        "strategy": "PURPLE_SIGNAL_GITHUB_MAIN",
        "strategy_version": "V18_B3_CONTEXT_TRIGGER_RSI_KDJ_CROSS",
        "cedro": cedro_status,
        "auxiliary_providers": {"status_endpoint": "/api/b3/providers", "signals_enabled": False, "note": "Referências auxiliares não alimentam candles M1."},
        "config_endpoint": "/api/b3/config", "config_updated_at": b3_config_updated_at,
        "active_config": {"symbol": b3_config["symbol"], "feed_symbol": b3_config["feed_symbol"],
            "feed_source": b3_config["feed_source"], "session_start": b3_config["session_start"],
            "session_end": b3_config["session_end"], "max_trades": b3_config["max_trades"],
            "signals_today": _today_signal_count()}
    }



@app.get("/api/b3/test/daily")
async def test_daily_reference(symbol: str = "WINZ26", limit: int = 180):
    """Executa a estratégia em histórico D1 atrasado/fim de dia, isolado dos sinais M1."""
    from b3_sources import get_future_history
    symbol = str(symbol or "").strip().upper()
    try:
        reference = await get_future_history(symbol, limit)
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Falha ao consultar histórico diário brapi: " + type(exc).__name__ + ". Confira contrato, conectividade e plano/chave da brapi.")

    raw = reference["history"]
    usable = []
    previous_close = None
    for item in raw:
        try:
            high, low, close = float(item["high"]), float(item["low"]), float(item["close"])
            if not all(__import__("math").isfinite(v) for v in (high, low, close)) or high < low:
                continue
            # A API de futuros da brapi entrega open=null. Para testar o pipeline
            # sem fingir que temos abertura real, usamos close anterior como proxy.
            opened = float(item["open"]) if item.get("open") is not None else previous_close
            if opened is None:
                opened = close
            if not low <= min(opened, close) <= max(opened, close) <= high:
                continue
            stamp = int(item.get("date") or 0)
            if stamp <= 0:
                continue
            usable.append({
                "ts_ms": stamp * 1000, "time": stamp,
                "open": opened, "high": high, "low": low, "close": close,
                "volume": float(item.get("volume") or item.get("trades") or 0),
                "open_is_proxy": item.get("open") is None,
                "settlement": item.get("settlement"),
            })
            previous_close = close
        except (TypeError, ValueError, KeyError):
            continue

    if len(usable) < 50:
        raise HTTPException(status_code=422, detail=f"Histórico diário insuficiente: {len(usable)} candles válidos; são necessários 50.")
    analysis = analyze_candles(usable)
    if not analysis.get("ready"):
        return {"status": "insufficient_data", "symbol": symbol, "timeframe": "D1",
                "source": reference["source"], "data_class": "END_OF_DAY",
                "candles_count": len(usable), "analysis": analysis,
                "test_only": True, "orders_enabled": False}

    direction = str(analysis.get("direction", "NEUTRO")).upper()
    entry = float(usable[-1]["close"])
    ranges = [max(x["high"] - x["low"], abs(x["high"] - usable[i-1]["close"]), abs(x["low"] - usable[i-1]["close"]))
              for i, x in enumerate(usable) if i > 0]
    atr = sum(ranges[-14:]) / min(14, len(ranges)) if ranges else 0
    signal = None
    if direction in ("CALL", "PUT") and atr > 0:
        side = "COMPRA" if direction == "CALL" else "VENDA"
        risk = atr * 1.2
        reward = atr * 2.0
        stop = entry - risk if side == "COMPRA" else entry + risk
        target = entry + reward if side == "COMPRA" else entry - reward
        swing_high = max(x["high"] for x in usable[-80:])
        swing_low = min(x["low"] for x in usable[-80:])
        span = max(swing_high - swing_low, atr)
        sign = 1 if side == "COMPRA" else -1
        signal = {
            "id": f"TEST-D1:{symbol}:{usable[-1]['time']}", "symbol": symbol,
            "direction": side, "entry": round(entry, 2),
            "stop_loss": round(stop, 2), "stop_win": round(target, 2),
            "take_profit": round(target, 2),
            "take_profit_2": round(entry + sign * reward * 1.5, 2),
            "take_profit_3": round(entry + sign * reward * 2.0, 2),
            "risk_points": round(risk, 2), "rr": 2.0,
            "confidence": int(analysis.get("confidence", 0) or 0),
            "timeframe": "D1", "status": "TESTE_HISTORICO",
            "strategy": "PURPLE_SIGNAL_GITHUB_MAIN",
            "source": "brapi.dev • histórico diário fim de dia",
            "signal_candle_time": usable[-1]["time"],
            "candle_history": usable[-80:],
            "open_proxy_used": any(x["open_is_proxy"] for x in usable[-80:]),
            "orders_enabled": False, "test_only": True,
        }

    return {
        "status": "analysis_complete", "symbol": symbol, "timeframe": "D1",
        "source": reference["source"], "data_class": "END_OF_DAY",
        "retrieved_at": reference.get("requested_at"),
        "candles_count": len(usable), "last_candle_date": datetime.fromtimestamp(usable[-1]["time"], timezone.utc).date().isoformat(),
        "latest_close": usable[-1]["close"],
        "open_proxy_used": any(x["open_is_proxy"] for x in usable[-80:]),
        "open_proxy_note": "A brapi não entrega abertura no histórico de futuros; o teste usa fechamento anterior como proxy. Fluxo/força de candle são aproximados e não devem ser avaliados como dados reais intraday.",
        "analysis": analysis, "signal": signal,
        "test_only": True, "orders_enabled": False,
        "note": "Teste histórico D1 isolado. Não alimenta o motor M1, não publica sinal operacional e não envia ordens."
    }

@app.get("/api/b3/signals")
async def b3_recent_signals(limit: int = 50):
    limit = max(1, min(limit, 200))
    items = sorted(signals.values(), key=lambda x: x["candle_id"], reverse=True)[:limit]
    return {"items": items, "orders_enabled": False}


@app.websocket("/api/b3/stream")
async def b3_stream(ws: WebSocket):
    await ws.accept()
    clients.add(ws)
    try:
        await ws.send_json({"type": "status", "market": "B3", "orders_enabled": False})
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        clients.discard(ws)


# --- ActivTrades MetaTrader 5: ingestão somente leitura ---
mt5_snapshot = {"status": "waiting_for_windows_bridge", "received_at_ms": None,
                "generated_at_ms": None, "terminal": {}, "symbols": [],
                "symbols_count": 0, "source": "ActivTrades MT5"}
MT5_MAX_AGE_MS = int(os.getenv("MT5_MAX_AGE_MS", "20000"))


class MT5SnapshotIn(BaseModel):
    generated_at_ms: int = Field(gt=0)
    terminal: dict = Field(default_factory=dict)
    symbols: List[dict] = Field(default_factory=list, max_length=200)


@app.post("/api/mt5/snapshot")
async def ingest_mt5_snapshot(payload: MT5SnapshotIn,
                               x_mt5_ingest_key: str | None = Header(default=None)):
    secret = os.getenv("MT5_INGEST_KEY", "").strip()
    if not secret or x_mt5_ingest_key != secret:
        raise HTTPException(status_code=401, detail="MT5 não autorizado. Configure MT5_INGEST_KEY no Render.")
    now_ms = time.time_ns() // 1_000_000
    age = now_ms - int(payload.generated_at_ms)
    if age < -5000 or age > 60000:
        raise HTTPException(status_code=422, detail="Snapshot MT5 com horário inválido ou muito antigo.")
    clean_symbols = []
    for item in payload.symbols[:200]:
        if not isinstance(item, dict) or not item.get("symbol"):
            continue
        try:
            clean = {
                "symbol": str(item["symbol"])[:64],
                "description": str(item.get("description") or "")[:160],
                "path": str(item.get("path") or "")[:160],
                "currency_base": str(item.get("currency_base") or "")[:12],
                "currency_profit": str(item.get("currency_profit") or "")[:12],
                "trade_mode": item.get("trade_mode"),
                "bid": float(item["bid"]) if item.get("bid") is not None else None,
                "ask": float(item["ask"]) if item.get("ask") is not None else None,
                "last": float(item["last"]) if item.get("last") is not None else None,
                "volume": float(item.get("volume") or 0),
                "time_msc": int(item.get("time_msc") or 0),
                "book": [row for row in (item.get("book") or [])[:20]
                         if isinstance(row, dict)],
                "rates_m1": [row for row in (item.get("rates_m1") or [])[-120:]
                             if isinstance(row, dict)],
                "quote_age_ms": max(0, now_ms - int(item.get("time_msc") or now_ms))
                                if item.get("time_msc") else None,
            }
            clean_symbols.append(clean)
        except (TypeError, ValueError, OverflowError):
            continue
    mt5_snapshot.update({
        "status": "live" if clean_symbols else "connected_no_symbols",
        "received_at_ms": now_ms,
        "generated_at_ms": int(payload.generated_at_ms),
        "terminal": payload.terminal,
        "symbols": clean_symbols,
        "symbols_count": len(clean_symbols),
        "source": "ActivTrades MT5",
    })
    return {"accepted": True, "symbols_received": len(clean_symbols),
            "received_at_ms": now_ms, "read_only": True, "orders_enabled": False}


@app.get("/api/mt5/status")
async def mt5_status():
    now_ms = time.time_ns() // 1_000_000
    received = mt5_snapshot.get("received_at_ms")
    age = now_ms - received if received else None
    live = age is not None and 0 <= age <= MT5_MAX_AGE_MS
    return {**mt5_snapshot, "status": "live" if live else
            ("stale" if received else "waiting_for_windows_bridge"),
            "age_ms": age, "fresh": live, "read_only": True,
            "account_is_demo": bool(mt5_snapshot.get("terminal", {}).get("account_is_demo", False)),
            "auto_trade_configured": bool(mt5_snapshot.get("terminal", {}).get("auto_trade_configured", False)),
            "execution_note": ("Execução local habilitada em modo DEMO; o terminal Windows valida a conta antes de enviar ordens."
                if mt5_snapshot.get("terminal", {}).get("auto_trade_configured") and mt5_snapshot.get("terminal", {}).get("account_is_demo")
                else "Execução automática bloqueada. Configure a ponte local, mapeamento do ativo e lote; conta real nunca é aceita."),
            "orders_enabled": False,
            "book_note": "Profundidade disponibilizada pelo servidor ActivTrades/MT5; não é book consolidado oficial da B3 nem das exchanges."}


@app.get("/api/mt5/symbols")
async def mt5_symbols():
    status = await mt5_status()
    return {"status": status["status"], "symbols": status["symbols"],
            "source": status["source"], "read_only": True}
