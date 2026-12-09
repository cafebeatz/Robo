"""Motor BTC read-only com fallback entre exchanges públicas."""
import asyncio
import json
import time
from datetime import datetime, timezone
from urllib.request import Request, urlopen

import pandas as pd
from strategy import analyze_candles

BINANCE = "https://api.binance.com"
COINBASE = "https://api.exchange.coinbase.com"
KRAKEN = "https://api.kraken.com/0/public"
HYPERLIQUID = "https://api.hyperliquid.xyz/info"
WALLETS = {
    "Polar Fathom": "0xf517639a8872e756ac98d3c65507d2ebc25cc032",
    "Polar Kraken": "0xb1ec7febea4f841d525785955b7fe0e812d6e86a",
}
state = {"status": "starting", "orders_enabled": False, "mode": "PAPER_ONLY",
         "sources": {"binance": "starting", "coinbase": "starting",
                     "kraken": "starting", "hyperliquid": "starting"}}
signals = []
last_candle = None
last_wallet_update = 0


def _request(url, payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    req = Request(url, data=body, method="POST" if body else "GET",
                  headers={"User-Agent": "B3-Radar-BTC/1.2",
                           "Content-Type": "application/json"})
    with urlopen(req, timeout=8) as response:
        return json.loads(response.read().decode())


async def _get(url):
    return await asyncio.to_thread(_request, url)


async def _post(url, payload):
    return await asyncio.to_thread(_request, url, payload)


def _status(result):
    return "live" if not isinstance(result, Exception) else (
        "blocked_or_unavailable: " + type(result).__name__ + " " + str(result)[:100]
    )


def _binance_data(klines, ticker):
    rows = [{"open_time": int(k[0]), "open": float(k[1]), "high": float(k[2]),
             "low": float(k[3]), "close": float(k[4]), "volume": float(k[5])}
            for k in klines[:-1]]
    return float(ticker["price"]), rows


def _coinbase_data(candles, ticker):
    # Coinbase candles: [time, low, high, open, close, volume], mais recente primeiro.
    rows = [{"open_time": int(k[0]) * 1000, "open": float(k[3]),
             "high": float(k[2]), "low": float(k[1]), "close": float(k[4]),
             "volume": float(k[5])} for k in reversed(candles[1:])]
    return float(ticker["price"]), rows


def _kraken_data(ohlc, ticker):
    result = ohlc.get("result", {})
    pair_key = next((k for k in result if k != "last"), None)
    if not pair_key:
        raise ValueError("Kraken não retornou candles BTC/USD")
    # Kraken: [time, open, high, low, close, vwap, volume, count]
    candles = result[pair_key]
    rows = [{"open_time": int(k[0]) * 1000, "open": float(k[1]),
             "high": float(k[2]), "low": float(k[3]), "close": float(k[4]),
             "volume": float(k[6])} for k in candles[:-1]]
    ticker_result = ticker.get("result", {})
    ticker_key = next(iter(ticker_result), None)
    price = float(ticker_result[ticker_key]["c"][0]) if ticker_key else float(rows[-1]["close"])
    return price, rows


async def collect_once():
    global last_candle, last_wallet_update

    # Consultas independentes. A Binance pode retornar HTTP 451 em algumas regiões
    # do Render; Coinbase e Kraken mantêm o motor funcionando sem depender dela.
    urls = [
        ("binance", [
            BINANCE + "/api/v3/klines?symbol=BTCUSDT&interval=1m&limit=240",
            BINANCE + "/api/v3/ticker/price?symbol=BTCUSDT",
        ]),
        ("coinbase", [
            COINBASE + "/products/BTC-USD/candles?granularity=60",
            COINBASE + "/products/BTC-USD/ticker",
        ]),
        ("kraken", [
            KRAKEN + "/OHLC?pair=XBTUSD&interval=1",
            KRAKEN + "/Ticker?pair=XBTUSD",
        ]),
    ]
    tasks = []
    for _, pair in urls:
        tasks.extend([_get(pair[0]), _get(pair[1])])
    results = await asyncio.gather(*tasks, return_exceptions=True)
    source_results = {}
    parsed = {}
    for idx, (name, _) in enumerate(urls):
        first, second = results[idx * 2], results[idx * 2 + 1]
        source_results[name] = first if isinstance(first, Exception) else second
        try:
            if isinstance(first, Exception):
                raise first
            if isinstance(second, Exception):
                raise second
            if name == "binance":
                parsed[name] = _binance_data(first, second)
            elif name == "coinbase":
                parsed[name] = _coinbase_data(first, second)
            else:
                parsed[name] = _kraken_data(first, second)
            if len(parsed[name][1]) < 100:
                raise ValueError("Histórico menor que 100 candles fechados")
        except Exception as exc:
            source_results[name] = exc
            parsed.pop(name, None)

    # Preferência Binance, Coinbase e por último Kraken.
    selected = next((name for name in ("binance", "coinbase", "kraken") if name in parsed), None)
    if selected is None:
        reasons = {name: _status(source_results[name]) for name, _ in urls}
        state.update({"status": "degraded", "error": "Nenhuma exchange entregou candles BTC válidos",
                      "sources": reasons})
        return

    price, rows = parsed[selected]
    df = pd.DataFrame(rows)
    if len(df) < 100 or price <= 0:
        state.update({"status": "degraded", "error": "Histórico BTC insuficiente ou preço inválido"})
        return

    # Fontes auxiliares nunca bloqueiam o preço e a estratégia primária.
    depth_result, hyper_result = await asyncio.gather(
        _get(BINANCE + "/api/v3/depth?symbol=BTCUSDT&limit=100"),
        _post(HYPERLIQUID, {"type": "metaAndAssetCtxs"}),
        return_exceptions=True,
    )
    book_imbalance = None
    bid_qty = ask_qty = None
    if not isinstance(depth_result, Exception):
        try:
            bids = [(float(x[0]), float(x[1])) for x in depth_result.get("bids", [])]
            asks = [(float(x[0]), float(x[1])) for x in depth_result.get("asks", [])]
            bid_qty, ask_qty = sum(q for _, q in bids), sum(q for _, q in asks)
            total = bid_qty + ask_qty
            book_imbalance = (bid_qty - ask_qty) / total if total else 0.0
        except (TypeError, ValueError, AttributeError):
            depth_result = ValueError("Livro de ofertas inválido")

    funding = open_interest = None
    if not isinstance(hyper_result, Exception):
        try:
            idx = next((i for i, a in enumerate(hyper_result[0].get("universe", []))
                        if a.get("name") == "BTC"), None)
            if idx is not None and idx < len(hyper_result[1]):
                funding = float(hyper_result[1][idx].get("funding", 0) or 0)
                open_interest = float(hyper_result[1][idx].get("openInterest", 0) or 0)
        except (IndexError, TypeError, ValueError, AttributeError):
            hyper_result = ValueError("Resposta Hyperliquid fora do formato esperado")

    analysis = analyze_candles(rows)
    atr = float((df.high - df.low).tail(14).mean())
    direction = str(analysis.get("direction", "NEUTRO")).upper()
    candle_id = int(rows[-1]["open_time"])
    opposing_book = book_imbalance is not None and (
        (direction == "CALL" and book_imbalance <= -0.20) or
        (direction == "PUT" and book_imbalance >= 0.20)
    )
    if (analysis.get("ready") and direction in ("CALL", "PUT") and atr > 0
            and not opposing_book and candle_id != last_candle):
        distance = atr * 1.2
        signals.insert(0, {
            "id": "BTC:" + str(candle_id), "symbol": "BTCUSD",
            "direction": "COMPRA" if direction == "CALL" else "VENDA",
            "entry": round(price, 2),
            "stop_loss": round(price - distance if direction == "CALL" else price + distance, 2),
            "take_profit": round(price + atr * 2 if direction == "CALL" else price - atr * 2, 2),
            "confidence": int(analysis.get("confidence", 0) or 0),
            "strategy": "PURPLE_SIGNAL_GITHUB_MAIN",
            "strategy_version": (analysis.get("indicators") or {}).get("strategy_version", "UNKNOWN"),
            "book_imbalance": round(book_imbalance, 4) if book_imbalance is not None else None,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "source": selected.upper() + (" + Hyperliquid" if funding is not None else ""),
            "status": "PAPER_SIGNAL", "orders_enabled": False,
        })
        del signals[100:]
        last_candle = candle_id

    source_map = {name: _status(source_results[name]) for name, _ in urls}
    source_map["selected_price_and_candles"] = selected
    source_map["binance_order_book"] = _status(depth_result)
    source_map["hyperliquid"] = _status(hyper_result)
    # Estado LIVE depende da fonte principal de preço/candles; auxiliares são opcionais.
    state.update({
        "status": "live", "last_update": datetime.now(timezone.utc).isoformat(),
        "price": price, "price_source": selected.upper(),
        "coinbase_price": parsed.get("coinbase", (None, []))[0],
        "book_imbalance": round(book_imbalance, 4) if book_imbalance is not None else None,
        "bid_depth_btc": round(bid_qty, 4) if bid_qty is not None else None,
        "ask_depth_btc": round(ask_qty, 4) if ask_qty is not None else None,
        "hyperliquid_funding": funding, "hyperliquid_open_interest": open_interest,
        "wallets": {}, "candles_loaded": len(df),
        "strategy_direction": direction,
        "strategy_confidence": int(analysis.get("confidence", 0) or 0),
        "strategy_ready": bool(analysis.get("ready")),
        "strategy_reason": analysis.get("reason"),
        "orders_enabled": False, "mode": "PAPER_ONLY",
        "error": None, "sources": source_map,
    })


async def run_btc_collector():
    while True:
        try:
            await collect_once()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            state.update({"status": "degraded",
                          "error": type(exc).__name__ + ": " + str(exc)[:240]})
        await asyncio.sleep(12)
