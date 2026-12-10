"""Motor BTC consolidado: estratégia Purple Signal, book e fluxo de negócios."""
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
KUCOIN = "https://api.kucoin.com"
HYPERLIQUID = "https://api.hyperliquid.xyz/info"

state = {
    "status": "starting", "mode": "PAPER_ONLY", "orders_enabled": False,
    "sources": {}, "book": {}, "aggressors": {}
}
signals = []
last_evaluated_candle = None
signal_ids = set()

# Rastreamento por nível agregado do book público; não identifica ordens individuais.
LARGE_ORDER_THRESHOLD_BTC = 50.0
_previous_book_levels = {"BID": {}, "ASK": {}}
_previous_book_source = None
large_order_events = []
large_order_active = []


def _request(url):
    req = Request(url, headers={"User-Agent": "B3-Radar-BTC/2.0"})
    with urlopen(req, timeout=8) as response:
        return json.loads(response.read().decode())


async def _get(url):
    return await asyncio.to_thread(_request, url)


def _post_json(url, payload):
    req = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"User-Agent": "Purple-Signal/1.0", "Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(req, timeout=8) as response:
        return json.loads(response.read().decode("utf-8"))


async def _post(url, payload):
    return await asyncio.to_thread(_post_json, url, payload)


async def _get_micro(source, kind, url=None):
    if source == "hyperliquid":
        request_type = "l2Book" if kind == "book" else "recentTrades"
        return await _post(HYPERLIQUID, {"type": request_type, "coin": "BTC"})
    if source == "kucoin":
        endpoint = ("/api/v3/market/orderbook/level2?symbol=BTC-USDT"
                    if kind == "book" else "/api/v1/market/histories?symbol=BTC-USDT")
        return await _get(KUCOIN + endpoint)
    return await _get(url)


def _hyperliquid_parse(candles, mids):
    now_ms = int(time.time() * 1000)
    rows = []
    for k in candles:
        # Exclui o candle M1 ainda em formação.
        if int(k.get("T", 0)) >= now_ms:
            continue
        rows.append({
            "open_time": int(k["t"]), "open": float(k["o"]),
            "high": float(k["h"]), "low": float(k["l"]),
            "close": float(k["c"]), "volume": float(k["v"]),
        })
    rows.sort(key=lambda x: x["open_time"])
    price = float(mids["BTC"])
    return price, rows


def _kucoin_parse(candles, ticker):
    payload = candles.get("data", [])
    rows = [{
        "open_time": int(k[0]) * 1000, "open": float(k[1]),
        "high": float(k[3]), "low": float(k[4]),
        "close": float(k[2]), "volume": float(k[5]),
    } for k in payload]
    rows.sort(key=lambda x: x["open_time"])
    data = ticker.get("data") or {}
    price = float(data.get("last") or data.get("price"))
    return price, rows


def _status(result):
    if isinstance(result, Exception):
        return "indisponível: " + type(result).__name__ + " " + str(result)[:90]
    return "live"


def _binance_parse(klines, ticker):
    rows = [{"open_time": int(k[0]), "open": float(k[1]), "high": float(k[2]),
             "low": float(k[3]), "close": float(k[4]), "volume": float(k[5])}
            for k in klines[:-1]]
    return float(ticker["price"]), rows


def _coinbase_parse(candles, ticker):
    rows = [{"open_time": int(k[0]) * 1000, "open": float(k[3]),
             "high": float(k[2]), "low": float(k[1]), "close": float(k[4]),
             "volume": float(k[5])} for k in reversed(candles[1:])]
    return float(ticker["price"]), rows


def _kraken_parse(ohlc, ticker):
    result = ohlc.get("result", {})
    key = next((k for k in result if k != "last"), None)
    if not key:
        raise ValueError("Kraken sem candles")
    rows = [{"open_time": int(k[0]) * 1000, "open": float(k[1]),
             "high": float(k[2]), "low": float(k[3]), "close": float(k[4]),
             "volume": float(k[6])} for k in result[key][:-1]]
    tr = ticker.get("result", {})
    tk = next(iter(tr), None)
    price = float(tr[tk]["c"][0]) if tk else rows[-1]["close"]
    return price, rows


def _parse_book(source, raw):
    if source == "binance":
        bids, asks = raw.get("bids", []), raw.get("asks", [])
    elif source == "coinbase":
        bids, asks = raw.get("bids", []), raw.get("asks", [])
    elif source == "kucoin":
        data = raw.get("data") or {}
        bids, asks = data.get("bids", []), data.get("asks", [])
    elif source == "hyperliquid":
        levels = raw.get("levels") or [[], []]
        bids = [[x.get("px"), x.get("sz")] for x in levels[0]]
        asks = [[x.get("px"), x.get("sz")] for x in levels[1]]
    else:
        result = raw.get("result", {})
        key = next(iter(result), None)
        if not key:
            raise ValueError("Livro Kraken vazio")
        bids, asks = result[key].get("bids", []), result[key].get("asks", [])
    bid_levels = sorted([[float(x[0]), float(x[1])] for x in bids], key=lambda x: -x[0])[:100]
    ask_levels = sorted([[float(x[0]), float(x[1])] for x in asks], key=lambda x: x[0])[:100]
    bid_qty = sum(x[1] for x in bid_levels)
    ask_qty = sum(x[1] for x in ask_levels)
    total = bid_qty + ask_qty
    return {
        "bids": bid_levels[:30], "asks": ask_levels[:30],
        "_depth_bids": bid_levels, "_depth_asks": ask_levels,
        "bid_volume_btc": bid_qty, "ask_volume_btc": ask_qty,
        "imbalance": (bid_qty - ask_qty) / total if total else 0.0,
        "best_bid": bid_levels[0][0] if bid_levels else None,
        "best_ask": ask_levels[0][0] if ask_levels else None,
        "levels_read": min(100, len(bid_levels)), "levels_aggregated": min(100, len(ask_levels))
    }


def _track_large_orders(book, source):
    """Compara snapshots do book e acompanha níveis agregados >= 50 BTC."""
    global _previous_book_levels, _previous_book_source, large_order_events, large_order_active
    now = datetime.now(timezone.utc).isoformat()
    # Não comparar snapshots de exchanges diferentes como se fossem o mesmo book.
    if _previous_book_source and _previous_book_source != source:
        _previous_book_levels = {"BID": {}, "ASK": {}}
    _previous_book_source = source
    current = {
        "BID": {f"{p:.2f}": float(q) for p, q in book.get("_depth_bids", [])},
        "ASK": {f"{p:.2f}": float(q) for p, q in book.get("_depth_asks", [])}
    }
    active = []
    changes = []
    for side in ("BID", "ASK"):
        previous = _previous_book_levels.get(side, {})
        for price_key, qty in current[side].items():
            old_qty = previous.get(price_key)
            if qty >= LARGE_ORDER_THRESHOLD_BTC:
                if old_qty is None or old_qty < LARGE_ORDER_THRESHOLD_BTC:
                    status, delta = "DETECTADA", qty - (old_qty or 0.0)
                elif abs(qty - old_qty) >= 0.01:
                    status = "AUMENTOU" if qty > old_qty else "REDUZIU"
                    delta = qty - old_qty
                else:
                    status, delta = "MANTIDA", 0.0
                item = {
                    "side": side, "price": float(price_key), "quantity_btc": round(qty, 6),
                    "previous_quantity_btc": round(old_qty, 6) if old_qty is not None else None,
                    "delta_btc": round(delta, 6), "status": status,
                    "source": source.upper(), "last_seen": now
                }
                active.append(item)
                if status != "MANTIDA":
                    changes.append({**item, "timestamp": now})
        for price_key, old_qty in previous.items():
            if old_qty >= LARGE_ORDER_THRESHOLD_BTC and current[side].get(price_key, 0.0) < LARGE_ORDER_THRESHOLD_BTC:
                changes.append({
                    "side": side, "price": float(price_key),
                    "quantity_btc": round(current[side].get(price_key, 0.0), 6),
                    "previous_quantity_btc": round(old_qty, 6),
                    "delta_btc": round(current[side].get(price_key, 0.0) - old_qty, 6),
                    "status": "SAIU_DO_FILTRO_OU_NAO_VISIVEL",
                    "source": source.upper(), "timestamp": now
                })
    _previous_book_levels = current
    active.sort(key=lambda x: x["quantity_btc"], reverse=True)
    large_order_active = active[:100]
    if changes:
        large_order_events = (changes + large_order_events)[:100]
    return {
        "threshold_btc": LARGE_ORDER_THRESHOLD_BTC,
        "active": large_order_active,
        "events": large_order_events[:30],
        "active_count": len(large_order_active),
        "events_count": len(large_order_events),
        "last_scan": now,
        "source": source.upper()
    }


def _parse_trades(source, raw):
    trades = []
    if source == "binance":
        for x in raw:
            # m=true: comprador é maker, portanto vendedor foi o agressor.
            side = "VENDA" if bool(x.get("m")) else "COMPRA"
            trades.append((int(x["T"]), float(x["p"]), float(x["q"]), side))
    elif source == "coinbase":
        for x in raw:
            # O campo side identifica o maker; agressor/taker é o lado oposto.
            maker = str(x.get("side", "")).lower()
            side = "COMPRA" if maker == "sell" else "VENDA"
            ts = int(datetime.fromisoformat(x["time"].replace("Z", "+00:00")).timestamp() * 1000)
            trades.append((ts, float(x["price"]), float(x["size"]), side))
    elif source == "hyperliquid":
        for x in raw if isinstance(raw, list) else []:
            side = "COMPRA" if str(x.get("side", "")).upper() == "B" else "VENDA"
            trades.append((int(x.get("time", 0)), float(x["px"]), float(x["sz"]), side))
    elif source == "kucoin":
        data = raw.get("data") or []
        for x in data:
            side = "COMPRA" if str(x.get("side", "")).lower() == "buy" else "VENDA"
            stamp = int(x.get("time", 0))
            if stamp < 10_000_000_000:
                stamp *= 1000
            trades.append((stamp, float(x["price"]), float(x["size"]), side))
    else:
        result = raw.get("result", {})
        key = next((k for k in result if k != "last"), None)
        for x in result.get(key, []) if key else []:
            side = "COMPRA" if str(x[3]).lower() == "b" else "VENDA"
            trades.append((int(float(x[2]) * 1000), float(x[0]), float(x[1]), side))
    trades.sort(key=lambda x: x[0])
    if not trades:
        raise ValueError("Sem negócios recentes")
    buy = sum(q for _, _, q, side in trades if side == "COMPRA")
    sell = sum(q for _, _, q, side in trades if side == "VENDA")
    total = buy + sell
    first_ts, last_ts = trades[0][0], trades[-1][0]
    delta = buy - sell
    return {
        "aggressor_buy_btc": round(buy, 6),
        "aggressor_sell_btc": round(sell, 6),
        "delta_btc": round(delta, 6),
        "buy_share_pct": round(100 * buy / total, 2) if total else 50,
        "sell_share_pct": round(100 * sell / total, 2) if total else 50,
        "dominant_aggressor": "COMPRADOR" if delta > 0 else "VENDEDOR" if delta < 0 else "EQUILIBRADO",
        "trades_count": len(trades),
        "window_seconds": round(max(0, (last_ts - first_ts) / 1000), 2),
        "last_trade_age_ms": max(0, int(time.time() * 1000) - last_ts),
        "trades_per_second": round(len(trades) / max((last_ts - first_ts) / 1000, 1), 2),
        "recent_trades": [
            {"time_ms": t, "price": p, "qty_btc": q, "aggressor": side}
            for t, p, q, side in trades[-12:]
        ]
    }


def _fib_targets(direction, price, indicators, rows):
    # Prioriza os pivôs e níveis Fibonacci calculados pela estratégia Purple Signal.
    high = float(indicators.get("last_swing_high") or max(x["high"] for x in rows[-100:]))
    low = float(indicators.get("last_swing_low") or min(x["low"] for x in rows[-100:]))
    if high <= low:
        high = max(x["high"] for x in rows[-100:])
        low = min(x["low"] for x in rows[-100:])
    span = high - low
    if span <= 0:
        return None
    atr = sum(x["high"] - x["low"] for x in rows[-14:]) / min(14, len(rows[-14:]))
    buffer = max(atr * 0.15, price * 0.00015)
    if direction == "CALL":
        stop = low - buffer
        tp1, tp2, tp3 = high + span * 0.272, high + span * 0.618, high + span
        if tp1 <= price:
            risk_unit = max(price - stop, atr)
            tp1, tp2, tp3 = price + risk_unit * 1.272, price + risk_unit * 1.618, price + risk_unit * 2.0
    else:
        stop = high + buffer
        tp1, tp2, tp3 = low - span * 0.272, low - span * 0.618, low - span
        if tp1 >= price:
            risk_unit = max(stop - price, atr)
            tp1, tp2, tp3 = price - risk_unit * 1.272, price - risk_unit * 1.618, price - risk_unit * 2.0
    return {
        "stop_loss": round(stop, 2), "take_profit": round(tp1, 2),
        "take_profit_2": round(tp2, 2), "take_profit_3": round(tp3, 2), "fib_swing_high": round(high, 2),
        "fib_swing_low": round(low, 2), "fib_extension_1": 1.272,
        "fib_extension_2": 1.618, "fib_extension_3": 2.0,
        "fib_38_2": indicators.get("fibonacci_38_2"),
        "fib_50": indicators.get("fibonacci_50"),
        "fib_61_8": indicators.get("fibonacci_61_8")
    }


async def collect_once():
    global last_evaluated_candle
    endpoints = {
        "binance": [
            BINANCE + "/api/v3/klines?symbol=BTCUSDT&interval=1m&limit=240",
            BINANCE + "/api/v3/ticker/price?symbol=BTCUSDT"],
        "coinbase": [
            COINBASE + "/products/BTC-USD/candles?granularity=60",
            COINBASE + "/products/BTC-USD/ticker"],
        "kraken": [
            KRAKEN + "/OHLC?pair=XBTUSD&interval=1",
            KRAKEN + "/Ticker?pair=XBTUSD"]
    }
    tasks = [_get(url) for pair in endpoints.values() for url in pair]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    parsed, source_status = {}, {}
    for i, source in enumerate(endpoints):
        a, b = results[i * 2], results[i * 2 + 1]
        try:
            if isinstance(a, Exception): raise a
            if isinstance(b, Exception): raise b
            parsed[source] = (_binance_parse(a, b) if source == "binance"
                              else _coinbase_parse(a, b) if source == "coinbase"
                              else _kraken_parse(a, b))
            if len(parsed[source][1]) < 100:
                raise ValueError("Histórico menor que 100 candles fechados")
            source_status[source] = "live"
        except Exception as exc:
            parsed.pop(source, None)
            source_status[source] = _status(exc)

    # Fontes adicionais independentes: Hyperliquid (POST /info) e KuCoin (REST público).
    now_ms = int(time.time() * 1000)
    hl_start = now_ms - 260 * 60 * 1000
    hl_jobs = await asyncio.gather(
        _post(HYPERLIQUID, {"type": "candleSnapshot", "req": {
            "coin": "BTC", "interval": "1m", "startTime": hl_start, "endTime": now_ms
        }}),
        _post(HYPERLIQUID, {"type": "allMids"}),
        return_exceptions=True,
    )
    try:
        if isinstance(hl_jobs[0], Exception): raise hl_jobs[0]
        if isinstance(hl_jobs[1], Exception): raise hl_jobs[1]
        parsed["hyperliquid"] = _hyperliquid_parse(hl_jobs[0], hl_jobs[1])
        if len(parsed["hyperliquid"][1]) < 100:
            raise ValueError("Histórico Hyperliquid menor que 100 candles fechados")
        source_status["hyperliquid"] = "live"
    except Exception as exc:
        parsed.pop("hyperliquid", None)
        source_status["hyperliquid"] = _status(exc)

    kucoin_jobs = await asyncio.gather(
        _get(KUCOIN + "/api/v1/market/candles?symbol=BTC-USDT&type=1min"),
        _get(KUCOIN + "/api/v1/market/stats?symbol=BTC-USDT"),
        return_exceptions=True,
    )
    try:
        if isinstance(kucoin_jobs[0], Exception): raise kucoin_jobs[0]
        if isinstance(kucoin_jobs[1], Exception): raise kucoin_jobs[1]
        parsed["kucoin"] = _kucoin_parse(kucoin_jobs[0], kucoin_jobs[1])
        if len(parsed["kucoin"][1]) < 100:
            raise ValueError("Histórico KuCoin menor que 100 candles fechados")
        source_status["kucoin"] = "live"
    except Exception as exc:
        parsed.pop("kucoin", None)
        source_status["kucoin"] = _status(exc)

    selected = next((x for x in ("binance", "coinbase", "hyperliquid", "kucoin", "kraken") if x in parsed), None)
    if not selected:
        state.update({"status": "degraded", "error": "Nenhuma exchange forneceu candles válidos",
                      "sources": source_status})
        return
    price, rows = parsed[selected]
    # Atualiza os candles posteriores ao sinal para que cada gráfico acompanhe a operação paper.
    for existing in signals:
        start = int(existing.get("signal_candle_time") or 0)
        history = existing.setdefault("candle_history", [])
        known = {int(x.get("time", 0)) for x in history}
        for candle in rows:
            stamp = int(candle["open_time"] // 1000)
            if stamp >= start and stamp not in known:
                history.append({**candle, "time": stamp})
        existing["candle_history"] = history[-240:]
    if price <= 0:
        raise ValueError("Preço BTC inválido")

    micro_urls = {
        "binance": (
            BINANCE + "/api/v3/depth?symbol=BTCUSDT&limit=100",
            BINANCE + "/api/v3/aggTrades?symbol=BTCUSDT&limit=1000"
        ),
        "coinbase": (
            COINBASE + "/products/BTC-USD/book?level=2",
            COINBASE + "/products/BTC-USD/matches?limit=100"
        ),
        "kraken": (
            KRAKEN + "/Depth?pair=XBTUSD&count=100",
            KRAKEN + "/Trades?pair=XBTUSD"
        ),
        "kucoin": (None, None),
        "hyperliquid": (None, None),
    }
    # Consulta book e negócios em todas as exchanges; mantém a origem de cada snapshot.
    preference = [selected] + [x for x in ("binance", "coinbase", "hyperliquid", "kucoin", "kraken") if x != selected]
    micro_tasks = [
        _get_micro(source, kind, micro_urls[source][0 if kind == "book" else 1])
        for source in preference for kind in ("book", "trades")
    ]
    micro_results = await asyncio.gather(*micro_tasks, return_exceptions=True)
    books, trade_sets = [], []
    micro_status = {}
    book_raw = trades_raw = RuntimeError("Nenhuma exchange forneceu microestrutura")
    for idx, source in enumerate(preference):
        raw_book, raw_trades = micro_results[idx * 2], micro_results[idx * 2 + 1]
        book_ok = trade_ok = False
        if not isinstance(raw_book, Exception):
            try:
                parsed_book = _parse_book(source, raw_book)
                books.append((source, parsed_book))
                book_ok = True
            except Exception as exc:
                micro_status.setdefault(source, {})["order_book_error"] = _status(exc)
        else:
            micro_status.setdefault(source, {})["order_book_error"] = _status(raw_book)
        if not isinstance(raw_trades, Exception):
            try:
                parsed_trades = _parse_trades(source, raw_trades)
                trade_sets.append((source, parsed_trades))
                trade_ok = True
            except Exception as exc:
                micro_status.setdefault(source, {})["trades_error"] = _status(exc)
        else:
            micro_status.setdefault(source, {})["trades_error"] = _status(raw_trades)
        micro_status.setdefault(source, {}).update({
            "order_book": "live" if book_ok else "unavailable",
            "executed_trades": "live" if trade_ok else "unavailable",
        })

    if books:
        book_raw = books[0][1]
    if trade_sets:
        trades_raw = trade_sets[0][1]
    book_source = books[0][0] if books else None
    book = books[0][1] if books else {}
    if books:
        book["exchange_books"] = [{
            "source": src.upper(), "imbalance": round(float(item.get("imbalance", 0)), 6),
            "best_bid": item.get("best_bid"), "best_ask": item.get("best_ask"),
            "bid_volume_btc": round(float(item.get("bid_volume_btc", 0)), 6),
            "ask_volume_btc": round(float(item.get("ask_volume_btc", 0)), 6),
            "levels_read": item.get("levels_read", 0),
        } for src, item in books]
        book["imbalance"] = round(sum(float(item.get("imbalance", 0)) for _, item in books) / len(books), 6)
    trades_source = trade_sets[0][0] if trade_sets else None
    aggressors = trade_sets[0][1] if trade_sets else {}
    if trade_sets:
        # Não somar volumes brutos de exchanges com janelas e quantidades diferentes.
        # A confirmação cruzada usa a média do desequilíbrio normalizado por exchange.
        ratios = []
        summaries = []
        for src, item in trade_sets:
            buy = float(item.get("aggressor_buy_btc", 0))
            sell = float(item.get("aggressor_sell_btc", 0))
            total = buy + sell
            ratio = (buy - sell) / total if total else 0.0
            ratios.append(ratio)
            summaries.append({
                "source": src.upper(), "buy_volume_btc": round(buy, 6),
                "sell_volume_btc": round(sell, 6),
                "buy_share_pct": round(100 * buy / total, 2) if total else 50,
                "normalized_delta": round(ratio, 6),
            })
        cross_delta = sum(ratios) / len(ratios)
        aggressors.update({
            "sources": [src.upper() for src, _ in trade_sets],
            "source_summaries": summaries,
            "cross_exchange_delta_ratio": round(cross_delta, 6),
            "cross_exchange_buy_share_pct": round(50 * (1 + cross_delta), 2),
            "cross_exchange_sell_share_pct": round(50 * (1 - cross_delta), 2),
            "cross_exchange_dominant_aggressor": (
                "COMPRADOR" if cross_delta > 0.02 else
                "VENDEDOR" if cross_delta < -0.02 else "EQUILIBRADO"
            ),
        })

    # Cada corretora analisa seus próprios candles fechados; não misturamos
    # volumes nem OHLC entre mercados com liquidez e janelas diferentes.
    exchange_analyses = {}
    for exchange, (exchange_price, exchange_rows) in parsed.items():
        try:
            result = analyze_candles(exchange_rows)
            exchange_indicators = result.get("indicators") or {}
            exchange_analyses[exchange] = {
                "direction": str(result.get("direction", "NEUTRO")).upper(),
                "ready": bool(result.get("ready")),
                "confidence": int(result.get("confidence", 0) or 0),
                "reason": result.get("reason"),
                "strategy_version": exchange_indicators.get("strategy_version", "UNKNOWN"),
                "price": round(float(exchange_price), 2),
                "candles": len(exchange_rows),
            }
        except Exception as exc:
            exchange_analyses[exchange] = {
                "direction": "NEUTRO", "ready": False, "confidence": 0,
                "reason": _status(exc), "price": round(float(exchange_price), 2),
                "candles": len(exchange_rows),
            }

    analysis = analyze_candles(rows)
    indicators = analysis.get("indicators") or {}
    ready_votes = {
        name: item for name, item in exchange_analyses.items()
        if item.get("ready") and item.get("direction") in ("CALL", "PUT")
    }
    call_votes = sum(1 for item in ready_votes.values() if item["direction"] == "CALL")
    put_votes = sum(1 for item in ready_votes.values() if item["direction"] == "PUT")
    direction = (
        "CALL" if call_votes >= 2 and call_votes > put_votes else
        "PUT" if put_votes >= 2 and put_votes > call_votes else
        "NEUTRO"
    )
    agreeing = call_votes if direction == "CALL" else put_votes if direction == "PUT" else 0
    exchange_count = len(ready_votes)
    agreement_pct = round(100 * agreeing / exchange_count, 1) if exchange_count else 0.0
    # Preço de entrada é a mediana dos preços spot disponíveis nas corretoras.
    prices = sorted(float(item[0]) for item in parsed.values() if float(item[0]) > 0)
    entry_price = prices[len(prices) // 2] if len(prices) % 2 else (
        (prices[len(prices)//2 - 1] + prices[len(prices)//2]) / 2 if prices else price
    )
    candle_id = int(rows[-1]["open_time"])
    imbalance = book.get("imbalance")
    flow_delta = aggressors.get("cross_exchange_delta_ratio", aggressors.get("delta_btc"))
    book_opposes = imbalance is not None and (
        (direction == "CALL" and imbalance < -0.12) or
        (direction == "PUT" and imbalance > 0.12))
    tape_opposes = flow_delta is not None and (
        (direction == "CALL" and flow_delta < 0) or
        (direction == "PUT" and flow_delta > 0))
    base_confidence = (
        sum(item["confidence"] for item in ready_votes.values()) / exchange_count
        if exchange_count else 0
    )
    confidence = int(max(0, min(95, round(
        base_confidence * (0.70 + 0.30 * agreement_pct / 100)
        + (2 if direction == "CALL" and imbalance is not None and imbalance > 0.12 else
           2 if direction == "PUT" and imbalance is not None and imbalance < -0.12 else 0)
        + (2 if direction == "CALL" and flow_delta is not None and flow_delta > 0.05 else
           2 if direction == "PUT" and flow_delta is not None and flow_delta < -0.05 else 0)
        - (3 if book_opposes else 0) - (3 if tape_opposes else 0)
    ))))
    levels = _fib_targets(direction, entry_price, indicators, rows) if direction in ("CALL", "PUT") else None

    # Sinal só é criado quando pelo menos duas corretoras independentes concordam.
    if candle_id != last_evaluated_candle:
        last_evaluated_candle = candle_id
        if analysis.get("ready") and direction in ("CALL", "PUT") and levels:
            signal = {
                "id": "BTC:" + str(candle_id), "candle_id": candle_id,
                "symbol": "BTCUSD", "direction": "COMPRA" if direction == "CALL" else "VENDA",
                "entry": round(entry_price, 2), **levels,
                "confidence": confidence,
                "exchange_confirmations": exchange_analyses,
                "exchange_agreement_pct": agreement_pct,
                "exchange_votes": {"buy": call_votes, "sell": put_votes, "total": exchange_count},
                "price_sources": {name.upper(): round(value[0], 2) for name, value in parsed.items()},
                "strategy": "PURPLE_SIGNAL_MULTI_EXCHANGE",
                "strategy_version": indicators.get("strategy_version", "UNKNOWN"),
                "strategy_reason": "CONFLUENCIA_MULTI_EXCHANGE: " + str(agreeing) + "/" + str(exchange_count) + " corretoras confirmaram a direção; " + str(analysis.get("reason") or ""),
                "fib_zone": indicators.get("fibonacci_zone"),
                "book_imbalance": imbalance,
                "book_sources": [src.upper() for src, _ in books],
                "aggressor": aggressors.get("cross_exchange_dominant_aggressor", aggressors.get("dominant_aggressor")),
                "flow_delta_btc": aggressors.get("delta_btc"),
                "flow_delta_ratio": flow_delta,
                "trade_sources": [src.upper() for src, _ in trade_sets],
                "book_opposes_strategy": bool(book_opposes),
                "tape_opposes_strategy": bool(tape_opposes),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "signal_candle_time": int(candle_id // 1000),
                "candle_history": [{**c, "time": int(c["open_time"] // 1000)} for c in rows[-120:]],
                "status": "PAPER_SIGNAL", "orders_enabled": False
            }
            if signal["id"] not in signal_ids:
                signal_ids.add(signal["id"])
                signals.insert(0, signal)
                del signals[50:]

    large_orders = _track_large_orders(book, book_source) if book else {
        "threshold_btc": LARGE_ORDER_THRESHOLD_BTC, "active": large_order_active,
        "events": large_order_events[:30], "active_count": len(large_order_active),
        "events_count": len(large_order_events), "last_scan": None, "source": None
    }
    book.pop("_depth_bids", None)
    book.pop("_depth_asks", None)

    source_status.update({
        "price_and_candles": selected,
        "price_sources": {name.upper(): {"status": source_status.get(name, "unavailable"),
                                         "price": round(value[0], 2) if name in parsed else None}
                          for name, value in parsed.items()},
        "order_book": _status(book_raw),
        "order_book_sources": [src.upper() for src, _ in books],
        "executed_trades_sources": [src.upper() for src, _ in trade_sets],
        "microstructure_by_exchange": micro_status,
        "order_book_source": book_source.upper() if book_source else None,
        "executed_trades": _status(trades_raw),
        "executed_trades_source": trades_source.upper() if trades_source else None
    })
    state.update({
        "status": "live", "last_update": datetime.now(timezone.utc).isoformat(),
        "price": price, "price_source": selected.upper(),
        "price_sources": {name.upper(): round(value[0], 2) for name, value in parsed.items()},
        "candles_loaded": len(rows),
        "strategy_direction": direction,
        "strategy_confidence": int(analysis.get("confidence", 0) or 0),
        "strategy_ready": bool(analysis.get("ready")),
        "strategy_reason": analysis.get("reason"),
        "strategy_version": indicators.get("strategy_version", "UNKNOWN"),
        "fibonacci": {
            "zone": indicators.get("fibonacci_zone"),
            "retracement_38_2": indicators.get("fibonacci_38_2"),
            "retracement_50": indicators.get("fibonacci_50"),
            "retracement_61_8": indicators.get("fibonacci_61_8"),
            "swing_high": indicators.get("last_swing_high"),
            "swing_low": indicators.get("last_swing_low")
        },
        "book": book, "book_source": book_source.upper() if book_source else None,
        "large_orders": large_orders,
        "aggressors": aggressors, "trades_source": trades_source.upper() if trades_source else None,
        "book_opposes_strategy": bool(book_opposes),
        "tape_opposes_strategy": bool(tape_opposes),
        "signals_count": len(signals),
        "orders_enabled": False, "mode": "PAPER_ONLY",
        "error": None, "sources": source_status
    })


async def run_btc_collector():
    while True:
        try:
            await collect_once()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            state.update({"status": "degraded", "error": type(exc).__name__ + ": " + str(exc)[:220]})
        await asyncio.sleep(12)
