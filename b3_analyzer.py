"""B3 market-data analyzer (paper-only).

Receives authorized market ticks from an external licensed feed adapter.
It deliberately contains no broker/order-routing code.
"""
from __future__ import annotations

import asyncio
import math
import os
import re
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Header, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

router = APIRouter(prefix="/b3", tags=["B3 - paper analyzer"])
MAX_TICK_AGE_MS = int(os.getenv("B3_MAX_TICK_AGE_MS", "2000"))
LOOKBACK = 20
ATR_PERIOD = 14
STOP_ATR = float(os.getenv("B3_STOP_ATR", "1.2"))
TARGET_ATR = float(os.getenv("B3_TARGET_ATR", "2.0"))

class TickIn(BaseModel):
    symbol: str = Field(min_length=3, max_length=24)
    price: float = Field(gt=0, allow_inf_nan=False)
    volume: float = Field(default=0, ge=0, allow_inf_nan=False)
    exchange_ts_ms: int = Field(gt=0)
    source: str = Field(min_length=2, max_length=80)

ticks: dict[str, deque] = defaultdict(lambda: deque(maxlen=5000))
candles: dict[str, deque] = defaultdict(lambda: deque(maxlen=500))
signals: dict[str, dict] = {}
last_tick: dict[str, dict] = {}
feed_latency_samples: dict[str, deque] = defaultdict(lambda: deque(maxlen=1000))
processing_samples: dict[str, deque] = defaultdict(lambda: deque(maxlen=1000))
clients: set[WebSocket] = set()
lock = asyncio.Lock()
ingested = 0
rejected = 0

def _latency_summary(samples: deque) -> dict:
    values = sorted(samples)
    if not values:
        return {"samples": 0, "min_ms": None, "avg_ms": None, "p50_ms": None, "p95_ms": None, "max_ms": None}
    def percentile(p: float) -> float:
        index = max(0, min(len(values) - 1, math.ceil(p * len(values)) - 1))
        return round(values[index], 3)
    return {
        "samples": len(values), "min_ms": round(values[0], 3),
        "avg_ms": round(sum(values) / len(values), 3),
        "p50_ms": percentile(0.50), "p95_ms": percentile(0.95),
        "max_ms": round(values[-1], 3),
    }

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
        series.append({"ts_ms": minute, "open": tick["price"], "high": tick["price"],
                       "low": tick["price"], "close": tick["price"], "volume": tick["volume"]})
    else:
        c = series[-1]
        c["high"] = max(c["high"], tick["price"])
        c["low"] = min(c["low"], tick["price"])
        c["close"] = tick["price"]
        c["volume"] += tick["volume"]

def _atr(series: list[dict]) -> float | None:
    if len(series) < ATR_PERIOD + 1:
        return None
    trs = []
    for i in range(1, len(series)):
        cur, prev = series[i], series[i - 1]
        trs.append(max(cur["high"] - cur["low"],
                       abs(cur["high"] - prev["close"]),
                       abs(cur["low"] - prev["close"])))
    sample = trs[-ATR_PERIOD:]
    return sum(sample) / len(sample) if sample else None

def _evaluate(symbol: str, tick: dict) -> dict | None:
    series = list(candles[symbol])
    # Use only completed 1-minute bars; never let the active candle define its own breakout.
    if len(series) < max(ATR_PERIOD + 1, LOOKBACK + 1):
        return None
    completed = series[:-1]
    window = completed[-LOOKBACK:]
    atr = _atr(completed)
    if not atr or atr <= 0:
        return None
    prior_high = max(c["high"] for c in window)
    prior_low = min(c["low"] for c in window)
    direction = "COMPRA" if tick["price"] > prior_high else (
        "VENDA" if tick["price"] < prior_low else None)
    if not direction:
        return None
    key = f"{symbol}:{direction}:{tick['exchange_ts_ms'] // 60000}"
    if key in signals:
        return None
    entry = tick["price"]
    distance = atr * STOP_ATR
    stop = entry - distance if direction == "COMPRA" else entry + distance
    target = entry + atr * TARGET_ATR if direction == "COMPRA" else entry - atr * TARGET_ATR
    return {
        "id": key, "symbol": symbol, "direction": direction, "entry": round(entry, 2),
        "stop_loss": round(stop, 2), "take_profit": round(target, 2),
        "atr_1m": round(atr, 2), "risk_points": round(distance, 2),
        "reward_points": round(atr * TARGET_ATR, 2),
        "rr": round(TARGET_ATR / STOP_ATR, 2), "timeframe": "M1",
        "status": "PAPER_SIGNAL", "orders_enabled": False,
        "exchange_ts": _now_iso(tick["exchange_ts_ms"]),
        "received_ts": _now_iso(tick["received_ts_ms"]),
        "feed_latency_ms": tick["feed_latency_ms"],
        "processing_ms": tick["processing_ms"], "source": tick["source"],
    }

@router.post("/tick")
async def ingest_tick(payload: TickIn, x_b3_ingest_key: str | None = Header(default=None)):
    global ingested, rejected
    secret = os.getenv("B3_INGEST_KEY", "")
    if not secret or x_b3_ingest_key != secret:
        raise HTTPException(status_code=401, detail="Feed não autorizado. Configure B3_INGEST_KEY.")
    symbol = payload.symbol.upper()
    if not _valid_symbol(symbol):
        rejected += 1
        raise HTTPException(status_code=422, detail="Símbolo inválido: use contratos WIN ou WDO.")
    started = time.perf_counter_ns()
    received_ms = time.time_ns() // 1_000_000
    age = received_ms - payload.exchange_ts_ms
    if age < -500 or age > MAX_TICK_AGE_MS:
        rejected += 1
        raise HTTPException(status_code=422, detail=f"Tick fora da janela permitida ({age} ms).")
    previous = last_tick.get(symbol)
    if previous and payload.exchange_ts_ms < previous["exchange_ts_ms"]:
        rejected += 1
        raise HTTPException(status_code=409, detail="Tick fora de ordem.")
    tick = {"symbol": symbol, "price": payload.price, "volume": payload.volume,
            "exchange_ts_ms": payload.exchange_ts_ms, "received_ts_ms": received_ms,
            "feed_latency_ms": max(0, age), "clock_skew_ms": max(0, -age), "source": payload.source}
    async with lock:
        ticks[symbol].append(tick)
        _update_candle(symbol, tick)
        last_tick[symbol] = tick
        ingested += 1
        signal = _evaluate(symbol, tick)
        tick["processing_ms"] = round((time.perf_counter_ns() - started) / 1_000_000, 3)
        feed_latency_samples[symbol].append(tick["feed_latency_ms"])
        processing_samples[symbol].append(tick["processing_ms"])
        if signal:
            signal["processing_ms"] = tick["processing_ms"]
            signals[signal["id"]] = signal
        snapshot = {"type": "tick", **tick}
        if signal:
            snapshot["signal"] = signal
    if clients:
        stale = []
        for ws in list(clients):
            try:
                await ws.send_json(snapshot)
            except Exception:
                stale.append(ws)
        for ws in stale:
            clients.discard(ws)
    return {"accepted": True, "symbol": symbol, "feed_latency_ms": tick["feed_latency_ms"],
            "processing_ms": tick["processing_ms"], "signal": signal}

@router.get("/status")
async def b3_status():
    now = time.time_ns() // 1_000_000
    feed = {}
    for symbol, tick in last_tick.items():
        age = now - tick["exchange_ts_ms"]
        feed[symbol] = {"price": tick["price"], "source": tick["source"],
                        "age_ms": age, "fresh": 0 <= age <= MAX_TICK_AGE_MS,
                        "feed_latency_ms": tick["feed_latency_ms"],
                        "processing_ms": tick.get("processing_ms"),
                        "clock_skew_ms": tick.get("clock_skew_ms", 0),
                        "feed_latency": _latency_summary(feed_latency_samples[symbol]),
                        "processing_latency": _latency_summary(processing_samples[symbol])}
    return {"market": "B3", "mode": "PAPER_ONLY", "orders_enabled": False,
            "feed_configured": bool(os.getenv("B3_INGEST_KEY")),
            "feed_note": "Sem feed conectado: nenhum preço é inventado. Envie ticks de um provedor autorizado.",
            "max_tick_age_ms": MAX_TICK_AGE_MS, "symbols": feed,
            "ticks_received": ingested, "ticks_rejected": rejected,
            "latency_window_size": 1000,
            "signals_count": len(signals), "stop_atr": STOP_ATR, "target_atr": TARGET_ATR}

@router.get("/signals")
async def b3_signals(limit: int = 50):
    limit = max(1, min(limit, 200))
    items = sorted(signals.values(), key=lambda s: s["exchange_ts"], reverse=True)[:limit]
    return {"items": items, "orders_enabled": False}

@router.websocket("/stream")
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
