"""Native Cedro Crystal streaming adapter for real B3 trades (GQT)."""
from __future__ import annotations
import importlib, os, queue, threading
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

TZ = ZoneInfo("America/Sao_Paulo")

class CedroFeed:
    def __init__(self):
        self._queue = queue.Queue(maxsize=20000)
        self._thread = None
        self._connector = None
        self._loop = None
        self._on_tick = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.state = {
            "provider": "Market Data Cedro", "status": "disabled", "connected": False,
            "realtime_requested": False, "symbols": [], "ticks_received": 0,
            "ticks_forwarded": 0, "ticks_dropped": 0, "last_message_at": None,
            "last_tick_at": None, "last_error": None,
            "note": "Configure CEDRO_FEED_ENABLED, CEDRO_USER e CEDRO_PASSWORD para ativar."
        }

    def get_status(self):
        with self._lock:
            return dict(self.state)

    def _set(self, **values):
        with self._lock:
            self.state.update(values)

    def start(self, loop, on_tick):
        enabled = os.getenv("CEDRO_FEED_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")
        user = os.getenv("CEDRO_USER", "").strip()
        password = os.getenv("CEDRO_PASSWORD", "")
        symbols = [x.strip().upper() for x in os.getenv("CEDRO_SYMBOLS", "WINZ26,WDOZ26").split(",") if x.strip()]
        realtime = os.getenv("CEDRO_ACTIVE_REALTIME", "true").strip().lower() in ("1", "true", "yes", "on")
        if not enabled:
            self._set(status="disabled", note="Adaptador Cedro instalado; ativação depende de CEDRO_FEED_ENABLED=true.")
            return
        if not user or not password:
            self._set(status="missing_credentials", note="Defina CEDRO_USER e CEDRO_PASSWORD no Render.")
            return
        if not symbols:
            self._set(status="missing_symbols", note="Defina CEDRO_SYMBOLS com contratos WIN/WDO vigentes.")
            return
        self._loop, self._on_tick = loop, on_tick
        self._stop.clear()
        self._set(status="starting", symbols=symbols, realtime_requested=realtime,
                   note="Conectando ao Cedro Crystal; aguardando autenticação e permissão RealTime.")
        self._thread = threading.Thread(target=self._run, args=(user, password, symbols, realtime),
                                        name="cedro-market-data", daemon=True)
        self._thread.start()

    def _run(self, user, password, symbols, realtime):
        try:
            sdk = importlib.import_module("cd3_connector")
            connector_type = getattr(sdk, "CD3Connector")
            def on_disconnect():
                self._set(connected=False, status="disconnected",
                          note="Conexão Cedro interrompida; aguardando reconexão do conector.")
            def on_message(message):
                try:
                    self._queue.put_nowait(str(message))
                    self._set(last_message_at=datetime.now(TZ).isoformat())
                except queue.Full:
                    self._set(ticks_dropped=self.state.get("ticks_dropped", 0) + 1)
            def on_connect():
                self._set(connected=True, status="connected",
                          note="Conectado ao Cedro Crystal; assinando negócios GQT.")
                for symbol in symbols:
                    self._connector.send_command("GQT " + symbol + " S")
            self._connector = connector_type(
                user, password, on_disconnect, on_message, on_connect,
                active_realtime=realtime
            )
            self._worker = threading.Thread(target=self._consume, name="cedro-tick-consumer", daemon=True)
            self._worker.start()
            self._connector.start()
            self._set(status="connected" if self.state.get("connected") else "authenticating")
            while not self._stop.wait(1):
                pass
        except Exception as exc:
            self._set(status="error", connected=False,
                      last_error=type(exc).__name__ + ": " + str(exc)[:220],
                      note="Falha no adaptador Cedro. Confira pacote, credenciais, host e permissões.")
        finally:
            try:
                if self._connector:
                    self._connector.stop()
            except Exception:
                pass
            self._set(connected=False)

    @staticmethod
    def _parse_trade(line):
        # V:<ativo>:<operação>:<HHMMSS>:<preço>:<broker compra>:<broker venda>:<qtd>:...
        parts = str(line).strip().split(":")
        if len(parts) < 9 or parts[0] != "V" or parts[2] != "A":
            return None
        symbol = parts[1].strip().upper()
        if not (symbol.startswith("WIN") or symbol.startswith("WDO")):
            return None
        try:
            hhmmss = parts[3].strip()
            if len(hhmmss) < 6 or not hhmmss[:6].isdigit():
                return None
            hour, minute, second = int(hhmmss[:2]), int(hhmmss[2:4]), int(hhmmss[4:6])
            now = datetime.now(TZ)
            stamp = now.replace(hour=hour, minute=minute, second=second, microsecond=0)
            if stamp - now > timedelta(minutes=2):
                stamp -= timedelta(days=1)
            price = float(parts[4].replace(",", "."))
            volume = float(parts[7].replace(",", "."))
            if price <= 0 or volume < 0:
                return None
            return {"symbol": symbol, "price": price, "volume": volume,
                    "exchange_ts_ms": int(stamp.timestamp() * 1000),
                    "source": "cedro_gqt_realtime"}
        except (ValueError, IndexError, OverflowError):
            return None

    def _consume(self):
        while not self._stop.is_set():
            try:
                line = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                tick = self._parse_trade(line)
                if not tick:
                    continue
                self._set(ticks_received=self.state.get("ticks_received", 0) + 1,
                          last_tick_at=datetime.now(TZ).isoformat())
                if self._loop and self._on_tick:
                    future = __import__("asyncio").run_coroutine_threadsafe(self._on_tick(tick), self._loop)
                    def completed(result):
                        try:
                            result.result()
                            self._set(ticks_forwarded=self.state.get("ticks_forwarded", 0) + 1)
                        except Exception as exc:
                            self._set(last_error=type(exc).__name__ + ": " + str(exc)[:180])
                    future.add_done_callback(completed)
            finally:
                self._queue.task_done()

    def stop(self):
        self._stop.set()
        try:
            if self._connector:
                self._connector.stop()
        except Exception:
            pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3)
