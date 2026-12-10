#!/usr/bin/env python3
"""
Ponte local somente leitura: MetaTrader 5 (ActivTrades) -> Robo no Render.
Execute no Windows com o terminal MT5 aberto e conectado.
Não envia ordens, não lê posições e não solicita senha da conta.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
import urllib.error
from datetime import datetime, timezone


def iso_from_seconds(value):
    try:
        return datetime.fromtimestamp(float(value), timezone.utc).isoformat()
    except (TypeError, ValueError, OSError):
        return None


def main():
    parser = argparse.ArgumentParser(description="ActivTrades MT5 -> Robo (somente leitura)")
    parser.add_argument("--url", default=os.getenv("ROBO_URL", "https://robo-u8kz.onrender.com"))
    parser.add_argument("--interval", type=float, default=float(os.getenv("MT5_INTERVAL", "3")))
    parser.add_argument("--max-symbols", type=int, default=int(os.getenv("MT5_MAX_SYMBOLS", "120")))
    parser.add_argument("--symbols", default=os.getenv("MT5_SYMBOLS", ""),
                        help="Opcional: lista separada por vírgula; vazio = instrumentos disponíveis no MT5")
    parser.add_argument("--terminal", default=os.getenv("MT5_TERMINAL_PATH", ""))
    args = parser.parse_args()

    api_key = os.getenv("MT5_INGEST_KEY", "").strip()
    if not api_key:
        print("ERRO: defina MT5_INGEST_KEY no Windows (não envie a chave pelo chat).")
        return 2
    if args.interval < 1 or args.max_symbols < 1:
        print("ERRO: intervalo mínimo 1s e max-symbols precisa ser positivo.")
        return 2

    try:
        import MetaTrader5 as mt5
    except ImportError:
        print("Instale a biblioteca: py -m pip install MetaTrader5")
        return 2

    initialized = mt5.initialize(path=args.terminal) if args.terminal else mt5.initialize()
    if not initialized:
        print("Falha ao conectar ao terminal MT5:", mt5.last_error())
        return 3

    try:
        terminal = mt5.terminal_info()
        account = mt5.account_info()
        if terminal is None or account is None:
            print("MT5 abriu, mas não há sessão autenticada. Entre na conta ActivTrades no terminal.")
            return 3

        requested = [x.strip() for x in args.symbols.split(",") if x.strip()]
        if requested:
            symbols = []
            for name in requested:
                info = mt5.symbol_info(name)
                if info is not None:
                    symbols.append(info)
        else:
            symbols = list(mt5.symbols_get() or [])
        symbols = symbols[: min(args.max_symbols, 200)]
        if not symbols:
            print("Nenhum instrumento disponível. Confira a Observação do Mercado (Market Watch).")
            return 4

        print(f"Conectado ao MT5. Instrumentos monitorados: {len(symbols)}.")
        print("Ponte somente leitura ativa. Ctrl+C para encerrar.")
        book_types = {
            getattr(mt5, "BOOK_TYPE_BUY", 1): "BID",
            getattr(mt5, "BOOK_TYPE_SELL", 2): "ASK",
            getattr(mt5, "BOOK_TYPE_BUY_MARKET", 3): "BID_MARKET",
            getattr(mt5, "BOOK_TYPE_SELL_MARKET", 4): "ASK_MARKET",
        }
        subscribed_books = set()
        for info in symbols:
            name = info.name
            mt5.symbol_select(name, True)
            try:
                if mt5.market_book_add(name):
                    subscribed_books.add(name)
            except Exception:
                pass

        while True:
            generated_ms = int(time.time() * 1000)
            items = []
            for info in symbols:
                name = info.name
                tick = mt5.symbol_info_tick(name)
                if tick is None:
                    continue
                time_msc = int(getattr(tick, "time_msc", 0) or (getattr(tick, "time", 0) * 1000))
                book_rows = []
                if name in subscribed_books:
                    try:
                        raw_book = mt5.market_book_get(name) or ()
                        for level in raw_book[:20]:
                            book_rows.append({
                                "type": book_types.get(int(level.type), "OTHER"),
                                "type_code": int(level.type),
                                "price": float(level.price),
                                "volume": float(getattr(level, "volume_real", 0) or level.volume),
                            })
                    except Exception:
                        pass

                rates_out = []
                rates = mt5.copy_rates_from_pos(name, mt5.TIMEFRAME_M1, 0, 120)
                if rates is not None:
                    for bar in rates:
                        rates_out.append({
                            "time": int(bar["time"]),
                            "time_iso": iso_from_seconds(bar["time"]),
                            "open": float(bar["open"]),
                            "high": float(bar["high"]),
                            "low": float(bar["low"]),
                            "close": float(bar["close"]),
                            "tick_volume": int(bar["tick_volume"]),
                            "spread": int(bar["spread"]),
                            "real_volume": int(bar["real_volume"]),
                        })
                items.append({
                    "symbol": name,
                    "description": str(info.description or ""),
                    "path": str(info.path or ""),
                    "currency_base": str(info.currency_base or ""),
                    "currency_profit": str(info.currency_profit or ""),
                    "trade_mode": int(info.trade_mode),
                    "bid": float(tick.bid) if tick.bid else None,
                    "ask": float(tick.ask) if tick.ask else None,
                    "last": float(tick.last) if tick.last else None,
                    "volume": float(getattr(tick, "volume_real", 0) or tick.volume or 0),
                    "time_msc": time_msc,
                    "book": book_rows,
                    "rates_m1": rates_out,
                })

            payload = {
                "generated_at_ms": generated_ms,
                "terminal": {
                    "connected": bool(terminal.connected),
                    "trade_allowed": bool(terminal.trade_allowed),
                    "company": str(account.company or ""),
                    "server": str(account.server or ""),
                    "currency": str(account.currency or ""),
                    "read_only": True,
                },
                "symbols": items,
            }
            body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
            request = urllib.request.Request(
                args.url.rstrip("/") + "/api/mt5/snapshot",
                data=body,
                headers={"Content-Type": "application/json", "X-MT5-Ingest-Key": api_key},
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=15) as response:
                    result = json.loads(response.read().decode("utf-8"))
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] Enviados: {result.get('symbols_received', 0)} instrumentos.")
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
                print(f"HTTP {exc.code}: {detail}")
                if exc.code == 401:
                    print("Confira MT5_INGEST_KEY no Render e no Windows.")
                    time.sleep(5)
            except Exception as exc:
                print("Falha ao enviar snapshot:", type(exc).__name__, str(exc)[:200])
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nEncerrando ponte MT5...")
    finally:
        for name in list(locals().get("subscribed_books", set())):
            try:
                mt5.market_book_release(name)
            except Exception:
                pass
        mt5.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
