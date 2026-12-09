"""Motor BTC somente leitura: Binance, Coinbase e Hyperliquid + estratégia Purple Signal."""
import asyncio
import json
import time
from datetime import datetime, timezone
from urllib.request import Request, urlopen

import pandas as pd
from strategy import analyze_candles

BINANCE = "https://api.binance.com"
COINBASE = "https://api.exchange.coinbase.com"
HYPERLIQUID = "https://api.hyperliquid.xyz/info"
WALLETS = {
    "Polar Fathom": "0xf517639a8872e756ac98d3c65507d2ebc25cc032",
    "Polar Kraken": "0xb1ec7febea4f841d525785955b7fe0e812d6e86a",
}
state = {"status": "starting", "orders_enabled": False, "mode": "PAPER_ONLY"}
signals = []
last_candle = None
last_wallet_update = 0


def _request(url, payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    req = Request(url, data=body, method="POST" if body else "GET",
                  headers={"User-Agent": "B3-Radar-BTC/1.0", "Content-Type": "application/json"})
    with urlopen(req, timeout=8) as response:
        return json.loads(response.read().decode())


async def _get(url):
    return await asyncio.to_thread(_request, url)


async def _post(url, payload):
    return await asyncio.to_thread(_request, url, payload)


async def collect_once():
    global last_candle, last_wallet_update
    try:
        klines, ticker, depth, coinbase = await asyncio.gather(
            _get(BINANCE + "/api/v3/klines?symbol=BTCUSDT&interval=1m&limit=240"),
            _get(BINANCE + "/api/v3/ticker/price?symbol=BTCUSDT"),
            _get(BINANCE + "/api/v3/depth?symbol=BTCUSDT&limit=100"),
            _get(COINBASE + "/products/BTC-USD/ticker"),
        )
        price = float(ticker["price"])
        bids = [(float(x[0]), float(x[1])) for x in depth.get("bids", [])]
        asks = [(float(x[0]), float(x[1])) for x in depth.get("asks", [])]
        bid_qty = sum(q for _, q in bids)
        ask_qty = sum(q for _, q in asks)
        book_imbalance = (bid_qty - ask_qty) / (bid_qty + ask_qty) if bid_qty + ask_qty else 0
        cb_price = float(coinbase["price"])
        premium_pct = (cb_price - price) / price * 100 if price else 0

        rows = [{"open_time": int(k[0]), "open": float(k[1]), "high": float(k[2]),
                 "low": float(k[3]), "close": float(k[4]), "volume": float(k[5])}
                for k in klines[:-1]]
        df = pd.DataFrame(rows)
        candle_id = int(df.iloc[-1]["open_time"])
        hyper = await _post(HYPERLIQUID, {"type": "metaAndAssetCtxs"})
        funding = open_interest = None
        if isinstance(hyper, list) and len(hyper) > 1:
            idx = next((i for i, a in enumerate(hyper[0].get("universe", []))
                        if a.get("name") == "BTC"), None)
            if idx is not None and idx < len(hyper[1]):
                funding = float(hyper[1][idx].get("funding", 0) or 0)
                open_interest = float(hyper[1][idx].get("openInterest", 0) or 0)

        wallets = state.get("wallets", {})
        if time.time() - last_wallet_update > 60:
            results = await asyncio.gather(*[
                _post(HYPERLIQUID, {"type": "clearinghouseState", "user": address})
                for address in WALLETS.values()
            ], return_exceptions=True)
            wallets = {}
            for (name, address), result in zip(WALLETS.items(), results):
                positions = []
                if not isinstance(result, Exception):
                    for item in result.get("assetPositions", []):
                        pos = item.get("position", {})
                        if pos.get("coin") == "BTC":
                            size = float(pos.get("szi", 0) or 0)
                            positions.append({"side": "LONG" if size > 0 else "SHORT",
                                              "size": abs(size),
                                              "entry_price": float(pos.get("entryPx", 0) or 0),
                                              "unrealized_pnl": float(pos.get("unrealizedPnl", 0) or 0)})
                wallets[name] = {"address": address, "btc_positions": positions,
                                 "available": not isinstance(result, Exception)}
            last_wallet_update = time.time()

        analysis = analyze_candles(df) if len(df) >= 100 else {"ready": False}
        atr = float((df.high - df.low).tail(14).mean()) if len(df) >= 15 else 0
        direction = str(analysis.get("direction", "NEUTRO")).upper()
        opposing_book = ((direction == "CALL" and book_imbalance <= -0.20)
                         or (direction == "PUT" and book_imbalance >= 0.20))
        if analysis.get("ready") and direction in ("CALL", "PUT") and not opposing_book and candle_id != last_candle:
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
                "book_imbalance": round(book_imbalance, 4),
                "coinbase_premium_pct": round(premium_pct, 5),
                "hyperliquid_funding": funding, "hyperliquid_open_interest": open_interest,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "source": "Binance + Coinbase + Hyperliquid",
                "status": "PAPER_SIGNAL", "orders_enabled": False
            })
            del signals[100:]
            last_candle = candle_id

        state.update({
            "status": "live", "last_update": datetime.now(timezone.utc).isoformat(),
            "price": price, "coinbase_price": cb_price, "coinbase_premium_pct": round(premium_pct, 5),
            "book_imbalance": round(book_imbalance, 4), "bid_depth_btc": round(bid_qty, 4),
            "ask_depth_btc": round(ask_qty, 4), "hyperliquid_funding": funding,
            "hyperliquid_open_interest": open_interest, "wallets": wallets,
            "candles_loaded": len(df), "strategy_direction": direction,
            "strategy_confidence": int(analysis.get("confidence", 0) or 0),
            "strategy_ready": bool(analysis.get("ready")), "orders_enabled": False,
            "mode": "PAPER_ONLY", "error": None,
            "sources": {"binance_spot_depth": "live", "coinbase_spot": "live",
                        "hyperliquid_perpetuals": "live", "public_wallets": "polled_60s",
                        "etf_flows": "not_connected_delayed_context_only",
                        "proof_of_reserves": "not_used_not_realtime"}
        })
    except Exception as exc:
        state.update({"status": "degraded", "error": type(exc).__name__ + ": " + str(exc)[:240]})


async def run_btc_collector():
    while True:
        await collect_once()
        await asyncio.sleep(12)
