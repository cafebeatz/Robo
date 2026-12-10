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



def load_processed(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return set(str(x) for x in json.load(handle)[-2000:])
    except (OSError, ValueError, TypeError):
        return set()


def save_processed(path, processed):
    try:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(sorted(processed)[-2000:], handle)
    except OSError as exc:
        print("Aviso: falha ao salvar deduplicação:", exc)


def poll_and_execute(mt5, base_url, processed, state_path):
    if os.getenv("MT5_AUTO_TRADE", "false").strip().lower() not in ("1", "true", "yes", "on"):
        return
    raw_map = os.getenv("MT5_SYMBOL_MAP", "").strip()
    raw_volume = os.getenv("MT5_ORDER_VOLUME", "").strip()
    if not raw_map or not raw_volume:
        print("AUTO TRADE bloqueado: configure MT5_SYMBOL_MAP e MT5_ORDER_VOLUME no Windows.")
        return
    try:
        symbol_map, volume = json.loads(raw_map), float(raw_volume)
    except (ValueError, TypeError):
        print("AUTO TRADE bloqueado: mapeamento JSON ou lote inválido.")
        return
    if not isinstance(symbol_map, dict) or volume <= 0:
        return
    account, terminal = mt5.account_info(), mt5.terminal_info()
    demo = getattr(mt5, "ACCOUNT_TRADE_MODE_DEMO", 0)
    if account is None or terminal is None or not terminal.connected or int(account.trade_mode) != int(demo):
        print("AUTO TRADE BLOQUEADO: terminal desconectado ou conta diferente de DEMO.")
        return
    if not terminal.trade_allowed or not getattr(account, "trade_allowed", True):
        print("AUTO TRADE bloqueado: negociação desabilitada.")
        return
    req = urllib.request.Request(base_url.rstrip("/") + "/api/b3/signals?limit=20")
    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            signals_data = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        print("Falha ao consultar sinais:", type(exc).__name__)
        return
    for signal in reversed(signals_data.get("items") or []):
        sid = str(signal.get("id") or "")
        if not sid or sid in processed:
            continue
        if signal.get("test_only") or signal.get("timeframe") != "M1" or signal.get("status") != "PAPER_SIGNAL":
            continue
        try:
            stamp = float(signal.get("signal_candle_time") or 0)
            if stamp > 10_000_000_000:
                stamp /= 1000
            if stamp <= 0 or time.time() - stamp > float(os.getenv("MT5_MAX_SIGNAL_AGE_SEC", "90")):
                continue
            src = str(signal.get("symbol") or "").upper()
            symbol = str(symbol_map.get(src) or "").strip()
            side = str(signal.get("direction") or "").upper()
            sl = float(signal["stop_loss"])
            tp = float(signal.get("take_profit") or signal["stop_win"])
        except (KeyError, TypeError, ValueError):
            continue
        if not symbol or side not in ("COMPRA", "VENDA"):
            continue
        info = mt5.symbol_info(symbol)
        if info is None or not mt5.symbol_select(symbol, True):
            print("Sinal", sid, ": ativo MT5 não encontrado:", symbol)
            continue
        tick = mt5.symbol_info_tick(symbol)
        if tick is None or not tick.bid or not tick.ask:
            continue
        if info.trade_mode != getattr(mt5, "SYMBOL_TRADE_MODE_FULL", 4):
            continue
        step = float(info.volume_step or 0.01)
        if volume < float(info.volume_min) or volume > float(info.volume_max) or abs(round(volume / step) * step - volume) > 1e-8:
            print("Sinal", sid, ": lote não respeita as regras do ativo.")
            continue
        buy = side == "COMPRA"
        price = float(tick.ask if buy else tick.bid)
        sl, tp = round(sl, int(info.digits)), round(tp, int(info.digits))
        if (buy and not sl < price < tp) or (not buy and not tp < price < sl):
            print("Sinal", sid, ": níveis SL/TP incompatíveis; ordem recusada.")
            continue
        fillings = [getattr(mt5, "ORDER_FILLING_IOC", 1), getattr(mt5, "ORDER_FILLING_FOK", 0), getattr(mt5, "ORDER_FILLING_RETURN", 2)]
        result = None
        for fill in fillings:
            order = {"action": mt5.TRADE_ACTION_DEAL, "symbol": symbol, "volume": volume,
                     "type": mt5.ORDER_TYPE_BUY if buy else mt5.ORDER_TYPE_SELL, "price": price,
                     "sl": sl, "tp": tp, "deviation": int(os.getenv("MT5_DEVIATION", "20")),
                     "magic": int(os.getenv("MT5_MAGIC", "6121026")), "comment": ("Robo " + sid)[:31],
                     "type_time": mt5.ORDER_TIME_GTC, "type_filling": fill}
            result = mt5.order_send(order)
            if result is not None and result.retcode == mt5.TRADE_RETCODE_DONE:
                break
            if result is not None and result.retcode != getattr(mt5, "TRADE_RETCODE_INVALID_FILL", 10030):
                break
        if result is not None and result.retcode == mt5.TRADE_RETCODE_DONE:
            processed.add(sid)
            save_processed(state_path, processed)
            print("ORDEM DEMO EXECUTADA:", side, symbol, "lote", volume, "ticket", result.order)
        else:
            print("Ordem não executada:", sid, getattr(result, "comment", mt5.last_error()))



def main():
    parser = argparse.ArgumentParser(description="ActivTrades MT5 -> Robo (somente leitura)")
    parser.add_argument("--url", default=os.getenv("ROBO_URL", "https://robo-u8kz.onrender.com"))
    parser.add_argument("--interval", type=float, default=float(os.getenv("MT5_INTERVAL", "3")))
    parser.add_argument("--max-symbols", type=int, default=int(os.getenv("MT5_MAX_SYMBOLS", "120")))
    parser.add_argument("--symbols", default=os.getenv("MT5_SYMBOLS", ""),
                        help="Opcional: lista separada por vírgula; vazio = instrumentos disponíveis no MT5")
    parser.add_argument("--terminal", default=os.getenv("MT5_TERMINAL_PATH", ""))
    parser.add_argument("--state-file", default=os.getenv("MT5_STATE_FILE", "mt5_processed_signals.json"))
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

    # Credenciais ficam somente no Windows local; nunca devem ser cadastradas no Render.
    login_raw = os.getenv("MT5_LOGIN", "").strip()
    password = os.getenv("MT5_PASSWORD", "")
    server = os.getenv("MT5_SERVER", "").strip()
    supplied = bool(login_raw or password or server)
    if supplied and not (login_raw and password and server):
        print("ERRO: para login automático defina MT5_LOGIN, MT5_PASSWORD e MT5_SERVER no Windows.")
        return 2
    try:
        login = int(login_raw) if login_raw else None
    except ValueError:
        print("ERRO: MT5_LOGIN deve ser o número da conta.")
        return 2

    init_kwargs = {}
    if login is not None:
        init_kwargs.update({"login": login, "password": password, "server": server})
    if args.terminal:
        initialized = mt5.initialize(args.terminal, **init_kwargs)
    else:
        initialized = mt5.initialize(**init_kwargs)
    if not initialized:
        print("Falha ao conectar/autenticar no terminal MT5:", mt5.last_error())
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
        print("Ponte MT5 conectada. Auto trade exige opt-in DEMO, símbolo mapeado e lote configurado. Ctrl+C para encerrar.")
        processed = load_processed(args.state_file)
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
                    "account_trade_mode": int(account.trade_mode),
                    "account_is_demo": int(account.trade_mode) == int(getattr(mt5, "ACCOUNT_TRADE_MODE_DEMO", 0)),
                    "auto_trade_configured": os.getenv("MT5_AUTO_TRADE", "false").strip().lower() in ("1", "true", "yes", "on"),
                    "read_only": not (os.getenv("MT5_AUTO_TRADE", "false").strip().lower() in ("1", "true", "yes", "on")),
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
            poll_and_execute(mt5, args.url, processed, args.state_file)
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
