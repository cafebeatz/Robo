"""Auxiliary B3 reference feeds. Never used as intraday ticks or signal inputs."""
import asyncio
import os
import time
from datetime import datetime, timezone
from urllib.parse import quote
from urllib.request import Request, urlopen

state = {
    "status": "waiting_credentials",
    "official_provider": "hgbrasil",
    "secondary_provider": "brapi",
    "reference_priority": ["hgbrasil", "brapi", "dadosdemercado"],
    "feeds": {
        "brapi": {"status": "not_configured", "role": "future_eod_reference"},
        "dadosdemercado": {"status": "not_configured", "role": "daily_reference"},
        "hgbrasil": {"status": "not_configured", "role": "delayed_reference"},
    },
    "warning": "Dados auxiliares não alimentam candles M1 nem geram sinais.",
    "signals_enabled": False,
    "intraday_tick_source": False,
}
task = None


def _get_json(url, headers=None):
    req = Request(url, headers={"User-Agent": "B3-Radar/1.0", **(headers or {})})
    with urlopen(req, timeout=12) as response:
        return __import__("json").loads(response.read().decode("utf-8"))


async def _get(url, headers=None):
    return await asyncio.to_thread(_get_json, url, headers)


async def _brapi():
    token = os.getenv("BRAPI_API_KEY", "").strip()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    base = "https://brapi.dev/api/v2/futures"
    # Discovery of current, unexpired WIN/WDO contracts; no hard-coded expiry.
    win, wdo = await asyncio.gather(
        _get(base + "/list?asset=WIN&limit=100&sortBy=expirationDate&sortOrder=asc", headers),
        _get(base + "/list?asset=WDO&limit=100&sortBy=expirationDate&sortOrder=asc", headers),
    )
    futures = (win.get("futures") or []) + (wdo.get("futures") or [])
    today = datetime.now(timezone.utc).date().isoformat()
    active = [x for x in futures if x.get("expirationDate", "0000-00-00") >= today]
    # One active contract per underlying, nearest expiration.
    selected = {}
    for item in sorted(active, key=lambda x: x.get("expirationDate", "9999")):
        selected.setdefault(item.get("underlyingAsset"), item.get("symbol"))
    symbols = [selected[x] for x in ("WIN", "WDO") if selected.get(x)]
    quotes = {}
    if symbols:
        url = base + "/quote?symbols=" + quote(",".join(symbols))
        data = await _get(url, headers)
        quotes = {x.get("symbol"): x for x in data.get("quotes", [])}
    return {
        "status": "live" if quotes else "empty",
        "role": "secondary_future_eod_reference_only",
        "provider_priority": "secondary",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "contracts": selected,
        "quotes": quotes,
        "data_class": "END_OF_DAY",
        "provider_priority": "secondary",
        "can_generate_m1_signals": False,
        "note": "A brapi documenta cotações de futuros WIN/WDO de fim de dia; não são ticks intraday.",
    }


async def _dadosdemercado():
    token = os.getenv("DADOSDEmercado_API_KEY", "").strip() or os.getenv("DADOSDE_MERCADO_API_KEY", "").strip()
    if not token:
        return {"status": "not_configured", "role": "daily_reference_only",
                "note": "Configure DADOSDE_MERCADO_API_KEY para habilitar referências."}
    ticker = os.getenv("DDM_REFERENCE_TICKER", "IBOV").strip().upper()
    data = await _get(
        "https://api.dadosdemercado.com.br/v1/tickers/" + quote(ticker) + "/quotes",
        {"Authorization": "Bearer " + token},
    )
    return {"status": "live", "role": "daily_reference_only", "ticker": ticker,
            "data": data, "retrieved_at": datetime.now(timezone.utc).isoformat(),
            "can_generate_m1_signals": False,
            "note": "Endpoint de cotações históricas/referência; não é feed de negócios WIN/WDO."}


async def _hgbrasil():
    token = os.getenv("HGBRASIL_API_KEY", "").strip()
    if not token:
        return {"status": "not_configured", "role": "delayed_reference_only",
                "note": "Configure HGBRASIL_API_KEY para habilitar referências."}

    # O endpoint Finance documentado retorna os índices em results.stocks.
    # Ele atualiza em intervalos de 15–45 min e não fornece ticks/candles M1 de WIN.
    url = "https://api.hgbrasil.com/finance?key=" + quote(token)
    data = await _get(url)
    valid_key = data.get("valid_key") is True
    results = data.get("results") if isinstance(data, dict) else None
    stocks = results.get("stocks", {}) if isinstance(results, dict) else {}
    ibovespa = stocks.get("IBOVESPA") if isinstance(stocks, dict) else None

    if not valid_key:
        return {"status": "invalid_key", "role": "delayed_reference_only",
                "valid_key": False, "can_generate_m1_signals": False,
                "note": "A HG Brasil não confirmou a chave. Confira a chave e as permissões no Console."}
    if not isinstance(ibovespa, dict):
        return {"status": "no_market_data", "role": "delayed_reference_only",
                "valid_key": True, "can_generate_m1_signals": False,
                "note": "Chave aceita, mas a resposta não trouxe o índice IBOVESPA."}

    return {
        "status": "connected",
        "role": "official_delayed_market_reference",
        "provider_priority": "official",
        "valid_key": True,
        "asset": "IBOVESPA",
        "quote": {
            "name": ibovespa.get("name"),
            "points": ibovespa.get("points"),
            "variation": ibovespa.get("variation"),
        },
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "provider_cache": data.get("from_cache"),
        "can_generate_m1_signals": False,
        "note": "HG Brasil conectada: IBOVESPA como contexto atrasado (atualização documentada de 15–45 min). Não fornece WINZ26 intraday nem alimenta sinais M1.",
    }


async def collect_once():
    jobs = await asyncio.gather(_brapi(), _dadosdemercado(), _hgbrasil(), return_exceptions=True)
    names = ("brapi", "dadosdemercado", "hgbrasil")
    feeds = {}
    for name, result in zip(names, jobs):
        if isinstance(result, Exception):
            # Não propagar mensagens HTTP: podem conter URLs com credenciais.
            feeds[name] = {"status": "error", "role": "reference_only",
                            "error": type(result).__name__}
        else:
            feeds[name] = result
    configured = any(x.get("status") in ("live", "empty") for x in feeds.values())
    state.update({
        "status": "reference_data_available" if configured else "waiting_credentials_or_provider",
        "official_provider": "hgbrasil",
        "secondary_provider": "brapi",
        "reference_priority": ["hgbrasil", "brapi", "dadosdemercado"],
        "feeds": feeds,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "signals_enabled": False,
        "intraday_tick_source": False,
        "warning": "Nenhum destes provedores está sendo tratado como tick M1. Sinais WIN/WDO exigem feed intraday autorizado.",
    })


async def run_collector():
    while True:
        try:
            await collect_once()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            state.update({"status": "error", "error": type(exc).__name__ + ": " + str(exc)[:180]})
        await asyncio.sleep(1800)


async def get_future_history(symbol: str, limit: int = 180):
    """Histórico diário oficializado pela brapi; não é intraday nem tick."""
    import re
    symbol = str(symbol or "").strip().upper()
    if not re.fullmatch(r"(WIN|WDO)[FGHJKMNQUVXZ]\\d{2}", symbol):
        raise ValueError("Contrato inválido. Use WIN/WDO + mês + ano, ex.: WINZ26.")
    token = os.getenv("BRAPI_API_KEY", "").strip()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    url = "https://brapi.dev/api/v2/futures/historical?symbol=" + quote(symbol) + "&sortOrder=asc"
    payload = await _get(url, headers)
    future = payload.get("future") or {}
    history = future.get("history") or []
    if not history:
        raise ValueError("A brapi não retornou histórico para " + symbol + ". Verifique o contrato e o plano da API.")
    return {
        "symbol": future.get("symbol") or symbol,
        "asset_description": future.get("assetDescription"),
        "expiration_date": future.get("expirationDate"),
        "history": history[-max(50, min(int(limit), 365)):],
        "requested_at": payload.get("requestedAt"),
        "source": "brapi.dev /api/v2/futures/historical",
        "data_class": "END_OF_DAY",
        "native_open_available": all(x.get("open") is not None for x in history[-max(50, min(int(limit), 365)):]),
        "note": "Histórico diário de fim de dia. A documentação informa open=null; o teste usa fechamento anterior como proxy explícito de abertura, nunca como candle intraday real."
    }
