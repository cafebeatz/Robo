"""Motor BTC somente leitura: Binance como fonte principal; Coinbase/Hyperliquid auxiliares."""
import asyncio
import time
from datetime import datetime, timezone
from urllib.request import Request, urlopen
import json

import pandas as pd
from strategy import analyze_candles

BINANCE = "https://api.binance.com"
COINBASE = "https://api.exchange.coinbase.com"
HYPERLIQUID = "https://api.hyperliquid.xyz/info"
WALLETS = {
    "Polar Fathom": "0xf517639a8872e756ac98d3c65507d2ebc25cc032",
    "Polar Kraken": "0xb1ec7febea4f841d525785955b7fe0e812d6e86a",
}
state = {"status": "starting", "orders_enabled": False, "mode": "PAPER_ONLY",
         "sources": {"binance": "starting", "coinbase": "starting",
                     "hyperliquid": "starting", "public_wallets": "starting"}}
signals = []
last_candle = None
last_wallet_update = 0


def _request(url, payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    req = Request(url, data=body, method="POST" if body else "GET",
                  headers={"User-Agent": "B3-Radar-BTC/1.1",
                           "Content-Type": "application/json"})
    with urlopen(req, timeout=8) as response:
        return json.loads(response.read().decode())


async def _get(url):
    return await asyncio.to_thread(_request, url)


async def _post(url, payload):
    return await asyncio.to_thread(_request, url, payload)


def _source_status(result):
    if isinstance(result, Exception):
        return "unavailable: " + type(result).__name__
    return "live"


async def collect_once():
    global last_candle, last_wallet_update

    # Binance é a fonte primária. As fontes auxiliares nunca bloqueiam seu preço/candles.
    primary = await asyncio.gather(
        _get(BINANCE + "/api/v3/klines?symbol=BTCUSDT&interval=1m&limit=240"),
        _get(BINANCE + "/api/v3/ticker/price?symbol=BTCUSDT"),
        return_exceptions=True,
    )
    klines, ticker = primary
    if isinstance(klines, Exception) or isinstance(ticker, Exception):
        reason = klines if isinstance(klines, Exception) else ticker
        state.update({"status": "degraded",
                      "error": "Binance indisponível: " + type(reason).__name__ + ": " + str(reason)[:180]})
        state.setdefault("sources", {})["binance"] = "unavailable"
        return

    try:
        price = float(ticker["price"])
        if price <= 0:
            raise ValueError("Preço Binance inválido")
        rows = [{"open_time": int(k[0]), "open": float(k[1]), "high": float(k[2]),
                 "low": float(k[3]), "close": float(k[4]), "volume": float(k[5])}
                for k in klines[:-1]]
        df = pd.DataFrame(rows)
        if len(df) < 100:
            raise ValueError("Histórico Binance insuficiente para análise")
    except Exception as exc:
        state.update({"status": "degraded", "error": "Dados Binance inválidos: " + str(exc)[:180]})
        return

    depth_result, coinbase_result, hyper_result = await asyncio.gather(
        _get(BINANCE + "/api/v3/depth?symbol=BTCUSDT&limit=100"),
        _get(COINBASE + "/products/BTC-USD/ticker"),
        _post(HYPERLIQUID, {"type": "metaAndAssetCtxs"}),
        return_exceptions=True,
    )

    book_imbalance = None
    bid_qty = ask_qty = None
    if not isinstance(depth_result, Exception):
        bids = [(float(x[0]), float(x[1])) for x in depth_result.get("bids", [])]
        asks = [(float(x[0]), float(x[1])) for x in depth_result.get("asks", [])]
        bid_qty = sum(q for _, q in bids)
        ask_qty = sum(q for _, q in asks)
        total = bid_qty + ask_qty
        book_imbalance = (bid_qty - ask_qty) / total if total else 0.0

    cb_price = None
    premium_pct = None
    if not isinstance(coinbase_result, Exception):
        try:
            cb_price = float(coinbase_result["price"])
            premium_pct = (cb_price - price) / price * 100 if price else None
        except (KeyError, TypeError, ValueError):
            coinbase_result = ValueError("Resposta Coinbase sem preço válido")

    funding = open_interest = None
    if not isinstance(hyper_result, Exception):
        try:
            if isinstance(hyper_result, list) and len(hyper_result) > 1:
                idx = next((i for i, a in enumerate(hyper_result[0].get("universe", []))
                            if a.get("name") == "BTC"), None)
                if idx is not None and idx < len(hyper_result[1]):
                    funding = float(hyper_result[1][idx].get("funding", 0) or 0)
                    open_interest = float(hyper_result[1][idx].get("openInterest", 0) or 0)
        except (IndexError, TypeError, ValueError, AttributeError):
            hyper_result = ValueError("Resposta Hyperliquid fora do formato esperado")

    wallets = state.get("wallets", {})
    if time.time() - last_wallet_update > 60:
        wallet_results = await asyncio.gather(*[
            _post(HYPERLIQUID, {"type": "clearinghouseState", "user": address})
            for address in WALLETS.values()
        ], return_exceptions=True)
        updated_wallets = {}
        for (name, address), result in zip(WALLETS.items(), wallet_results):
            positions = []
            if not isinstance(result, Exception):
                try:
                    for item in result.get("assetPositions", []):
                        pos = item.get("position", {})
                        if pos.get("coin") == "BTC":
                            size = float(pos.get("szi", 0) or 0)
                            positions.append({"side": "LONG" if size > 0 else "SHORT",
                                              "size": abs(size),
                                              "entry_price": float(pos.get("entryPx", 0) or 0),
                                              "unrealized_pnl": float(pos.get("unrealizedPnl", 0) or 0)})
                except (AttributeError, TypeError, ValueError):
                    result = ValueError("Formato de carteira inválido")
            updated_wallets[name] = {"address": address, "btc_positions": positions,
                                     "available": not isinstance(result, Exception)}
        wallets = updated_wallets
        last_wallet_update = time.time()

    # A estratégia Purple Signal recebe uma lista de candles, não um DataFrame.
    analysis = analyze_candles(rows)
    atr = float((df.high - df.low).tail(14).mean()) if len(df) >= 15 else 0.0
    direction = str(analysis.get("direction", "NEUTRO")).upper()
    candle_id = int(df.iloc[-1]["open_time"])

    # Livro é filtro secundário. Se indisponível, não impede a análise pelo candle.
    opposing_book = (
        book_imbalance is not None and
        ((direction == "CALL" and book_imbalance <= -0.20) or
         (direction == "PUT" and book_imbalance >= 0.20))
    )
    if (analysis.get("ready") and direction in ("CALL", "PUT") and
            atr > 0 and not opposing_book and candle_id != last_candle):
        stop_distance = atr * 1.2
        indicators = analysis.get("indicators", {})
        signals.insert(0, {
            "id": "BTCUSDT:" + str(candle_id), "symbol": "BTCUSDT",
            "direction": "COMPRA" if direction == "CALL" else "VENDA",
            "entry": round(price, 2),
            "stop_loss": round(price - stop_distance if direction == "CALL" else price + stop_distance, 2),
            "take_profit": round(price + atr * 2 if direction == "CALL" else price - atr * 2, 2),
            "confidence": int(analysis.get("confidence", 0) or 0),
            "strategy": "PURPLE_SIGNAL_GITHUB_MAIN",
            "strategy_version": indicators.get("strategy_version", "UNKNOWN"),
            "book_imbalance": round(book_imbalance, 4) if book_imbalance is not None else None,
            "coinbase_premium_pct": round(premium_pct, 5) if premium_pct is not None else None,
            "hyperliquid_funding": funding, "hyperliquid_open_interest": open_interest,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "source": "Binance" + (" + Coinbase" if cb_price is not None else "") +
                      (" + Hyperliquid" if funding is not None else ""),
            "status": "PAPER_SIGNAL", "orders_enabled": False
        })
        del signals[100:]
        last_candle = candle_id

    source_map = {
        "binance": "live",
        "binance_order_book": _source_status(depth_result),
        "coinbase": _source_status(coinbase_result),
        "hyperliquid": _source_status(hyper_result),
        "public_wallets": "polled_60s" if wallets else "unavailable",
        "etf_flows": "not_connected_delayed_context_only",
        "proof_of_reserves": "not_used_not_realtime",
    }
    optional_failed = any(str(source_map[k]).startswith("unavailable") for k in
                          ("binance_order_book", "coinbase", "hyperliquid"))
    state.update({
        "status": "degraded" if optional_failed else "live",
        "last_update": datetime.now(timezone.utc).isoformat(),
        "price": price, "coinbase_price": cb_price,
        "coinbase_premium_pct": round(premium_pct, 5) if premium_pct is not None else None,
        "book_imbalance": round(book_imbalance, 4) if book_imbalance is not None else None,
        "bid_depth_btc": round(bid_qty, 4) if bid_qty is not None else None,
        "ask_depth_btc": round(ask_qty, 4) if ask_qty is not None else None,
        "hyperliquid_funding": funding, "hyperliquid_open_interest": open_interest,
        "wallets": wallets, "candles_loaded": len(df),
        "strategy_direction": direction,
        "strategy_confidence": int(analysis.get("confidence", 0) or 0),
        "strategy_ready": bool(analysis.get("ready")),
        "orders_enabled": False, "mode": "PAPER_ONLY",
        "error": "Uma ou mais fontes auxiliares indisponíveis" if optional_failed else None,
        "sources": source_map,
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
