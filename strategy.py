"""Purple Signal — estratégia consolidada v5 (Modificada).

Base: RSI 14, KDJ 21, Centro de Gravidade, Estocástico Dual, fluxo e estrutura de mercado. Didi Index removido. """
from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd



def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)



def kdj_custom(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
    k_period: int = 9,
    d_period: int = 3,
):
    """KDJ 14,9,3: janela RSV=14, suavização K=9, D=3 e J=3K-2D."""
    lowest = low.rolling(period, min_periods=period).min()
    highest = high.rolling(period, min_periods=period).max()
    spread = (highest - lowest).replace(0, np.nan)
    rsv = (100 * (close - lowest) / spread).fillna(50)
    k = rsv.ewm(alpha=1 / k_period, adjust=False).mean()
    d = k.ewm(alpha=1 / d_period, adjust=False).mean()
    j = 3 * k - 2 * d
    return k, d, j


def dual_stochastic(df: pd.DataFrame, fast_p: int = 5, slow_p: int = 21):
    low_fast = df.low.rolling(fast_p, min_periods=fast_p).min()
    high_fast = df.high.rolling(fast_p, min_periods=fast_p).max()
    spread_fast = (high_fast - low_fast).replace(0, np.nan)
    fast_k = (100 * (df.close - low_fast) / spread_fast).fillna(50).rolling(3).mean()

    low_slow = df.low.rolling(slow_p, min_periods=slow_p).min()
    high_slow = df.high.rolling(slow_p, min_periods=slow_p).max()
    spread_slow = (high_slow - low_slow).replace(0, np.nan)
    slow_k = (100 * (df.close - low_slow) / spread_slow).fillna(50).rolling(3).mean()
    
    return fast_k, slow_k


def center_of_gravity(series: pd.Series, period: int = 10) -> pd.Series:
    weights = np.arange(1, period + 1)
    return -series.rolling(period).apply(lambda w: np.dot(w[::-1], weights) / w.sum(), raw=True).fillna(0)


def _estimated_flow(df: pd.DataFrame, window: int = 12) -> float:
    spread = (df.high - df.low).replace(0, np.nan)
    pressure = ((df.close - df.open) / spread).clip(-1, 1).fillna(0)
    volume = pd.to_numeric(
        df.get("volume", pd.Series(0, index=df.index)),
        errors="coerce",
    ).fillna(0).clip(lower=0)
    weights = volume.tail(window)
    values = pressure.tail(window)
    if float(weights.sum()) <= 0:
        return float(values.mean())
    return float((values * weights).sum() / weights.sum())


def _hidden_structure_confluence(
    df: pd.DataFrame, direction: str, atr_value: float
) -> tuple[int, str]:
    if len(df) < 12 or not np.isfinite(atr_value) or atr_value <= 0:
        return 0, "NONE"

    highs = df.high.astype(float).to_numpy()
    lows = df.low.astype(float).to_numpy()
    piv_hi, piv_lo = [], []

    for i in range(max(2, len(df) - 45), len(df) - 2):
        if highs[i] >= max(highs[i - 2:i]) and highs[i] > max(highs[i + 1:i + 3]):
            piv_hi.append(highs[i])
        if lows[i] <= min(lows[i - 2:i]) and lows[i] < min(lows[i + 1:i + 3]):
            piv_lo.append(lows[i])

    price = float(df.close.iloc[-1])
    tolerance = max(atr_value * 0.35, abs(price) * 0.00005)
    near_support = bool(
        piv_lo and min(abs(price - x) for x in piv_lo[-8:]) <= tolerance
    )
    near_resistance = bool(
        piv_hi and min(abs(price - x) for x in piv_hi[-8:]) <= tolerance
    )
    prior_high = max(piv_hi[-8:]) if piv_hi else None
    prior_low = min(piv_lo[-8:]) if piv_lo else None
    last = df.iloc[-1]
    avg_vol = (
        float(pd.to_numeric(df.volume, errors="coerce").fillna(0).tail(20).mean())
        if "volume" in df else 0
    )
    vol = float(last.get("volume", 0) or 0)
    breakout_up = (
        prior_high is not None
        and price > prior_high + tolerance * 0.15
        and (avg_vol <= 0 or vol >= avg_vol * 1.15)
    )
    breakout_down = (
        prior_low is not None
        and price < prior_low - tolerance * 0.15
        and (avg_vol <= 0 or vol >= avg_vol * 1.15)
    )

    if direction == "CALL":
        if near_support or breakout_up:
            return 8, "SUPPORT_OR_BREAKOUT"
        if near_resistance:
            return -8, "RESISTANCE"
    elif direction == "PUT":
        if near_resistance or breakout_down:
            return 8, "RESISTANCE_OR_BREAKDOWN"
        if near_support:
            return -8, "SUPPORT"
    return 0, "NONE"


def _market_structure_analysis(df: pd.DataFrame, atr_value: float) -> dict:
    empty = {
        "direction": "NEUTRO", "structure": "INDEFINIDA",
        "higher_high": False, "higher_low": False,
        "lower_high": False, "lower_low": False,
        "last_swing_high": 0.0, "last_swing_low": 0.0,
        "breakout": "NONE",
    }
    if len(df) < 12 or not np.isfinite(atr_value) or atr_value <= 0:
        return empty

    highs = df.high.astype(float).to_numpy()
    lows = df.low.astype(float).to_numpy()
    pivot_highs, pivot_lows = [], []
    for idx in range(max(2, len(df) - 80), len(df) - 2):
        if highs[idx] >= max(highs[idx - 2:idx]) and highs[idx] > max(highs[idx + 1:idx + 3]):
            pivot_highs.append((idx, float(highs[idx])))
        if lows[idx] <= min(lows[idx - 2:idx]) and lows[idx] < min(lows[idx + 1:idx + 3]):
            pivot_lows.append((idx, float(lows[idx])))

    tolerance = max(atr_value * 0.08, abs(float(df.close.iloc[-1])) * 0.00001)
    hh = lh = hl = ll = False
    if len(pivot_highs) >= 2:
        hh = pivot_highs[-1][1] > pivot_highs[-2][1] + tolerance
        lh = pivot_highs[-1][1] < pivot_highs[-2][1] - tolerance
    if len(pivot_lows) >= 2:
        hl = pivot_lows[-1][1] > pivot_lows[-2][1] + tolerance
        ll = pivot_lows[-1][1] < pivot_lows[-2][1] - tolerance

    price = float(df.close.iloc[-1])
    last_high = pivot_highs[-1][1] if pivot_highs else 0.0
    last_low = pivot_lows[-1][1] if pivot_lows else 0.0
    breakout = "NONE"
    if last_high and price > last_high + tolerance:
        breakout = "BULLISH_BOS"
    elif last_low and price < last_low - tolerance:
        breakout = "BEARISH_BOS"

    if hh and hl:
        direction, structure = "CALL", "TOPO_E_FUNDO_ASCENDENTES"
    elif lh and ll:
        direction, structure = "PUT", "TOPO_E_FUNDO_DESCENDENTES"
    elif breakout == "BULLISH_BOS":
        direction, structure = "CALL", "QUEBRA_DE_ESTRUTURA_ALTA"
    elif breakout == "BEARISH_BOS":
        direction, structure = "PUT", "QUEBRA_DE_ESTRUTURA_BAIXA"
    elif hh or hl:
        direction, structure = "NEUTRO", "ESTRUTURA_PARCIALMENTE_ALTISTA"
    elif lh or ll:
        direction, structure = "NEUTRO", "ESTRUTURA_PARCIALMENTE_BAIXISTA"
    else:
        direction, structure = "NEUTRO", "INDEFINIDA"

    return {
        "direction": direction, "structure": structure,
        "higher_high": bool(hh), "higher_low": bool(hl),
        "lower_high": bool(lh), "lower_low": bool(ll),
        "last_swing_high": round(last_high, 8),
        "last_swing_low": round(last_low, 8),
        "breakout": breakout,
    }


def _pullback_analysis(
    df: pd.DataFrame, trend_direction: str, ema21_value: float,
    atr_value: float, fib_zone: str,
    bullish_reversal: bool, bearish_reversal: bool,
) -> dict:
    result = {"detected": False, "direction": "NEUTRO", "zone": "NONE", "strength": 0}
    if len(df) < 5 or atr_value <= 0 or trend_direction not in ("CALL", "PUT"):
        return result

    recent = df.tail(5)
    price = float(df.close.iloc[-1])
    previous_close = float(df.close.iloc[-2])
    tolerance = atr_value * 0.45

    if trend_direction == "CALL":
        extreme = float(recent.low.min())
        ema_retest = abs(extreme - ema21_value) <= tolerance
        reversal = bullish_reversal and price > previous_close
    else:
        extreme = float(recent.high.max())
        ema_retest = abs(extreme - ema21_value) <= tolerance
        reversal = bearish_reversal and price < previous_close

    fib_retest = fib_zone in ("38.2", "50.0", "61.8")
    # O toque na EMA21 fica apenas como contexto; não dispara entrada.
    zone = (
        "EMA21_CONTEXT_FIBONACCI" if ema_retest and fib_retest else
        "FIBONACCI" if fib_retest else
        "EMA21_CONTEXT" if ema_retest else
        "NONE"
    )
    detected = fib_retest and reversal
    if detected:
        strength = 55 + (15 if fib_retest else 0)
        return {
            "detected": True, "direction": trend_direction,
            "zone": zone, "strength": min(100, strength),
        }
    result["zone"] = zone
    return result




def _flow_diagnostics(
    df: pd.DataFrame, atr_value: float, window: int = 20
) -> dict:
    recent = df.tail(window).copy()
    spread = (recent.high - recent.low).replace(0, np.nan)
    body_ratio = (
        (recent.close - recent.open).abs() / spread
    ).clip(0, 1).fillna(0)
    candle_top = recent[["open", "close"]].max(axis=1)
    candle_bottom = recent[["open", "close"]].min(axis=1)
    upper_wick_ratio = ((recent.high - candle_top) / spread).clip(0, 1).fillna(0)
    lower_wick_ratio = ((candle_bottom - recent.low) / spread).clip(0, 1).fillna(0)
    wick_rejection = (lower_wick_ratio - upper_wick_ratio).clip(-1, 1)
    volume = pd.to_numeric(
        recent.get("volume", pd.Series(0, index=recent.index)),
        errors="coerce",
    ).fillna(0).clip(lower=0)

    vol_ref = float(volume.median()) if len(volume) else 0.0
    last_vol = float(volume.iloc[-1]) if len(volume) else 0.0
    last_body = float(body_ratio.iloc[-1]) if len(body_ratio) else 0.0
    volume_ratio = last_vol / vol_ref if vol_ref > 0 else 0.0
    absorption = bool(vol_ref > 0 and volume_ratio >= 1.5 and last_body <= 0.30)
    last_range = (
        float(spread.iloc[-1])
        if len(spread) and pd.notna(spread.iloc[-1]) else 0.0
    )
    displacement_atr = last_range / atr_value if atr_value > 0 else 0.0
    impact = (
        (last_range / atr_value) / max(volume_ratio, 0.25)
        if atr_value > 0 else 0.0
    )

    last_signed_body = (
        float((recent.close.iloc[-1] - recent.open.iloc[-1]) / spread.iloc[-1])
        if len(recent) and pd.notna(spread.iloc[-1]) else 0.0
    )
    last_upper = float(upper_wick_ratio.iloc[-1]) if len(upper_wick_ratio) else 0.0
    last_lower = float(lower_wick_ratio.iloc[-1]) if len(lower_wick_ratio) else 0.0
    buyer_strength = min(100, max(0, int(max(last_signed_body, 0.0) * 70 + last_lower * 30)))
    seller_strength = min(100, max(0, int(max(-last_signed_body, 0.0) * 70 + last_upper * 30)))
    if buyer_strength - seller_strength >= 15:
        candle_strength_direction, candle_strength_label = "CALL", "FORCA_COMPRADORA"
    elif seller_strength - buyer_strength >= 15:
        candle_strength_direction, candle_strength_label = "PUT", "FORCA_VENDEDORA"
    elif last_lower - last_upper >= 0.20:
        candle_strength_direction, candle_strength_label = "CALL", "REJEICAO_COMPRADORA"
    elif last_upper - last_lower >= 0.20:
        candle_strength_direction, candle_strength_label = "PUT", "REJEICAO_VENDEDORA"
    else:
        candle_strength_direction, candle_strength_label = "NEUTRO", "EQUILIBRIO"

    return {
        "absorption_detected": absorption,
        "absorption_strength": round(
            min(100.0, volume_ratio * (1 - last_body) * 35), 1
        ),
        "volume_ratio": round(volume_ratio, 2),
        "candle_body_ratio": round(last_body, 3),
        "candle_upper_wick_ratio": round(float(upper_wick_ratio.iloc[-1]), 3) if len(upper_wick_ratio) else 0.0,
        "candle_lower_wick_ratio": round(float(lower_wick_ratio.iloc[-1]), 3) if len(lower_wick_ratio) else 0.0,
        "candle_wick_rejection": round(float(wick_rejection.iloc[-1]), 3) if len(wick_rejection) else 0.0,
        "candle_strength_direction": candle_strength_direction,
        "candle_strength_label": candle_strength_label,
        "buyer_strength_score": buyer_strength,
        "seller_strength_score": seller_strength,
        "price_impact_estimate": round(impact, 3),
        "displacement_atr": round(displacement_atr, 3),
    }


def _flow_components(df: pd.DataFrame, window: int = 12) -> dict:
    recent = df.tail(window).copy()
    spread = (recent.high - recent.low).replace(0, np.nan)
    body_pressure = (
        (recent.close - recent.open) / spread
    ).clip(-1, 1).fillna(0.0)

    candle_top = recent[["open", "close"]].max(axis=1)
    candle_bottom = recent[["open", "close"]].min(axis=1)
    upper_wick = ((recent.high - candle_top) / spread).clip(0, 1).fillna(0.0)
    lower_wick = ((candle_bottom - recent.low) / spread).clip(0, 1).fillna(0.0)
    wick_pressure = (lower_wick - upper_wick).clip(-1, 1)
    candle_pressure = (0.70 * body_pressure + 0.30 * wick_pressure).clip(-1, 1)

    volume = pd.to_numeric(
        recent.get("volume", pd.Series(0.0, index=recent.index)),
        errors="coerce",
    ).fillna(0.0).clip(lower=0.0)

    candle_body_flow = float(body_pressure.mean()) if len(body_pressure) else 0.0
    candle_wick_flow = float(wick_pressure.mean()) if len(wick_pressure) else 0.0
    candle_flow = float(candle_pressure.mean()) if len(candle_pressure) else 0.0

    volume_available = float(volume.sum()) > 0
    if volume_available:
        candle_volume_flow = float(
            (candle_pressure * volume).sum() / volume.sum()
        )
    else:
        candle_volume_flow = candle_flow

    close_change = recent.close.diff().fillna(0.0)
    path = float(close_change.abs().sum())
    market_flow = float(close_change.sum() / path) if path > 0 else 0.0

    bar_direction = np.sign(close_change)
    signed_volume = float((bar_direction * volume).sum())
    market_volume_flow = (
        signed_volume / float(volume.sum())
        if volume_available else market_flow
    )

    values = {
        "market_flow": float(np.clip(market_flow, -1.0, 1.0)),
        "candle_flow": float(np.clip(candle_flow, -1.0, 1.0)),
        "candle_body_flow": float(np.clip(candle_body_flow, -1.0, 1.0)),
        "candle_wick_flow": float(np.clip(candle_wick_flow, -1.0, 1.0)),
        "candle_volume_flow": float(np.clip(candle_volume_flow, -1.0, 1.0)),
        "market_volume_flow": float(np.clip(market_volume_flow, -1.0, 1.0)),
    }

    active_values = (
        [
            values["market_flow"],
            values["candle_flow"],
            values["candle_volume_flow"],
            values["market_volume_flow"],
        ]
        if volume_available
        else [values["market_flow"], values["candle_flow"]]
    )

    directional_votes = [
        "CALL" if value >= 0.08 else
        "PUT" if value <= -0.08 else
        "NEUTRO"
        for value in active_values
    ]
    bullish = directional_votes.count("CALL")
    bearish = directional_votes.count("PUT")
    majority = len(directional_votes) // 2 + 1

    direction = (
        "CALL" if bullish >= majority else
        "PUT" if bearish >= majority else
        "NEUTRO"
    )
    composite = float(np.mean(active_values)) if active_values else 0.0
    strength = min(100, int(abs(composite) * 100))

    return {
        **values,
        "direction": direction,
        "directional_votes": directional_votes,
        "active_vote_count": len(directional_votes),
        "volume_available": volume_available,
        "pressure": composite,
        "strength": strength,
        "bullish_votes": bullish,
        "bearish_votes": bearish,
    }


def _trend_component(
    close: pd.Series, atr_value: float, window: int = 20
) -> dict:
    values = close.tail(window).astype(float).to_numpy()
    if len(values) < window or not np.isfinite(atr_value) or atr_value <= 0:
        return {"direction": "NEUTRO", "slope_atr": 0.0, "strength": 0}

    x = np.arange(len(values), dtype=float)
    slope = float(np.polyfit(x, values, 1)[0])
    normalized = slope / atr_value
    direction = (
        "CALL" if normalized >= 0.015 else
        "PUT" if normalized <= -0.015 else
        "NEUTRO"
    )
    return {
        "direction": direction,
        "slope_atr": normalized,
        "strength": min(100, int(abs(normalized) * 100)),
    }


def _advanced_structure_v5(df: pd.DataFrame, atr_value: float) -> dict:
    empty = {
        "price_action_pattern": "NONE", "price_action_direction": "NEUTRO",
        "bos_choch": "NONE", "smc_structure_direction": "NEUTRO",
        "liquidity_sweep": "NONE", "liquidity_sweep_direction": "NEUTRO",
        "sweep_level": 0.0, "order_block": "NONE",
        "order_block_low": 0.0, "order_block_high": 0.0,
        "order_block_direction": "NEUTRO", "fvg": "NONE",
        "fvg_low": 0.0, "fvg_high": 0.0, "fvg_direction": "NEUTRO",
        "smc_score_call": 0, "smc_score_put": 0, "smc_score": 0,
        "smc_confluence": "NEUTRO",
    }
    if len(df) < 20 or not np.isfinite(atr_value) or atr_value <= 0:
        return empty

    o = df.open.astype(float).to_numpy()
    h = df.high.astype(float).to_numpy()
    l = df.low.astype(float).to_numpy()
    c = df.close.astype(float).to_numpy()
    n = len(df)
    last, prev = n - 1, n - 2
    tol = max(atr_value * 0.04, abs(c[last]) * 1e-7)

    ph, pl = [], []
    for k in range(max(2, n - 90), n - 2):
        if h[k] >= max(h[k-2:k]) and h[k] > max(h[k+1:k+3]):
            ph.append((k, h[k]))
        if l[k] <= min(l[k-2:k]) and l[k] < min(l[k+1:k+3]):
            pl.append((k, l[k]))
    last_hi = ph[-1][1] if ph else None
    last_lo = pl[-1][1] if pl else None

    out = dict(empty)
    body = abs(c[last] - o[last])
    rng = max(h[last] - l[last], 1e-12)
    upper = h[last] - max(o[last], c[last])
    lower = min(o[last], c[last]) - l[last]
    prev_body_low, prev_body_high = min(o[prev], c[prev]), max(o[prev], c[prev])
    if c[last] > o[last] and c[prev] < o[prev] and min(o[last], c[last]) <= prev_body_low and max(o[last], c[last]) >= prev_body_high:
        out["price_action_pattern"], out["price_action_direction"] = "BULLISH_ENGULFING", "CALL"
    elif c[last] < o[last] and c[prev] > o[prev] and min(o[last], c[last]) <= prev_body_low and max(o[last], c[last]) >= prev_body_high:
        out["price_action_pattern"], out["price_action_direction"] = "BEARISH_ENGULFING", "PUT"
    elif lower / rng >= 0.58 and body / rng <= 0.35 and c[last] >= o[last]:
        out["price_action_pattern"], out["price_action_direction"] = "BULLISH_PIN_BAR", "CALL"
    elif upper / rng >= 0.58 and body / rng <= 0.35 and c[last] <= o[last]:
        out["price_action_pattern"], out["price_action_direction"] = "BEARISH_PIN_BAR", "PUT"
    elif (h[prev] - l[prev]) < (h[prev-1] - l[prev-1]) and c[last] > h[prev]:
        out["price_action_pattern"], out["price_action_direction"] = "INSIDE_BAR_BREAK_UP", "CALL"
    elif (h[prev] - l[prev]) < (h[prev-1] - l[prev-1]) and c[last] < l[prev]:
        out["price_action_pattern"], out["price_action_direction"] = "INSIDE_BAR_BREAK_DOWN", "PUT"

    bullish_structure = len(ph) >= 2 and len(pl) >= 2 and ph[-1][1] > ph[-2][1] + tol and pl[-1][1] > pl[-2][1] + tol
    bearish_structure = len(ph) >= 2 and len(pl) >= 2 and ph[-1][1] < ph[-2][1] - tol and pl[-1][1] < pl[-2][1] - tol
    if last_hi is not None and c[last] > last_hi + tol:
        out["bos_choch"] = "BULLISH_CHOCH" if bearish_structure else "BULLISH_BOS"
        out["smc_structure_direction"] = "CALL"
    elif last_lo is not None and c[last] < last_lo - tol:
        out["bos_choch"] = "BEARISH_CHOCH" if bullish_structure else "BEARISH_BOS"
        out["smc_structure_direction"] = "PUT"

    if last_hi is not None and h[last] > last_hi + tol and c[last] < last_hi:
        out["liquidity_sweep"], out["liquidity_sweep_direction"] = "BUY_SIDE_SWEEP", "PUT"
        out["sweep_level"] = float(last_hi)
    elif last_lo is not None and l[last] < last_lo - tol and c[last] > last_lo:
        out["liquidity_sweep"], out["liquidity_sweep_direction"] = "SELL_SIDE_SWEEP", "CALL"
        out["sweep_level"] = float(last_lo)

    if l[last] > h[last-2] + tol:
        out["fvg"], out["fvg_low"], out["fvg_high"], out["fvg_direction"] = "BULLISH_FVG", float(h[last-2]), float(l[last]), "CALL"
    elif h[last] < l[last-2] - tol:
        out["fvg"], out["fvg_low"], out["fvg_high"], out["fvg_direction"] = "BEARISH_FVG", float(h[last]), float(l[last-2]), "PUT"

    search_start = max(1, last - 8)
    for k in range(last - 1, search_start - 1, -1):
        displacement = abs(c[last] - c[k])
        if displacement < atr_value * 1.0:
            continue
        if c[last] > c[k] and c[k] < o[k]:
            out["order_block"], out["order_block_direction"] = "BULLISH_ORDER_BLOCK", "CALL"
            out["order_block_low"], out["order_block_high"] = float(l[k]), float(h[k])
            break
        if c[last] < c[k] and c[k] > o[k]:
            out["order_block"], out["order_block_direction"] = "BEARISH_ORDER_BLOCK", "PUT"
            out["order_block_low"], out["order_block_high"] = float(l[k]), float(h[k])
            break

    scores = {"CALL": 0, "PUT": 0}
    for key, weight in (("price_action_direction", 2), ("smc_structure_direction", 3),
                        ("liquidity_sweep_direction", 3), ("order_block_direction", 1),
                        ("fvg_direction", 1)):
        side = out[key]
        if side in scores:
            scores[side] += weight
    out["smc_score_call"], out["smc_score_put"] = scores["CALL"], scores["PUT"]
    out["smc_score"] = scores["CALL"] - scores["PUT"]
    out["smc_confluence"] = "CALL" if scores["CALL"] >= scores["PUT"] + 2 else "PUT" if scores["PUT"] >= scores["CALL"] + 2 else "NEUTRO"
    return out


Direction = Literal["CALL", "PUT", "NEUTRO"]


def analyze_candles(candles: list[dict]) -> dict:
    if not isinstance(candles, (list, tuple)) or len(candles) < 50:
        return {"ready": False, "reason": "Candles insuficientes para EMA 50"}

    df = pd.DataFrame(candles).copy()
    for col in ("open", "high", "low", "close"):
        if col not in df:
            return {"ready": False, "reason": f"Campo obrigatório ausente: {col}"}
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if "volume" not in df:
        df["volume"] = 0.0
    df["volume"] = pd.to_numeric(
        df["volume"], errors="coerce"
    ).fillna(0.0).clip(lower=0.0)

    df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    valid = (
        (df.high >= df[["open", "close", "low"]].max(axis=1))
        & (df.low <= df[["open", "close", "high"]].min(axis=1))
    )
    df = df.loc[valid].reset_index(drop=True)

    if len(df) < 50:
        return {"ready": False, "reason": "Candles válidos insuficientes para EMA 50"}

    close, high, low = df.close, df.high, df.low
    ma9, ma21, ma50 = ema(close, 9), ema(close, 21), ema(close, 50)
    
    rsi14 = rsi(close, 14)
    cog_series = center_of_gravity(close, period=10)
    k, d, j = kdj_custom(high, low, close, period=14, k_period=9, d_period=3)
    fast_stoch, slow_stoch = dual_stochastic(df, fast_p=5, slow_p=21)
    

    i, ip = len(df) - 1, len(df) - 2
    price = float(close.iloc[i])
    atr = (high - low).rolling(14).mean()
    atr_value = float(atr.iloc[i]) if pd.notna(atr.iloc[i]) else 0.0

    ma9_value, ma21_value, ma50_value = float(ma9.iloc[i]), float(ma21.iloc[i]), float(ma50.iloc[i])
    rsi_value = float(rsi14.iloc[i])
    cog_value = float(cog_series.iloc[i])
    k_now, d_now, j_now = float(k.iloc[i]), float(d.iloc[i]), float(j.iloc[i])
    fast_stoch_val, slow_stoch_val = float(fast_stoch.iloc[i]), float(slow_stoch.iloc[i])
    

    flow_data = _flow_components(df)
    trend_data = _trend_component(close, atr_value)
    flow_direction = flow_data["direction"]
    trend_direction = trend_data["direction"]
    flow = flow_data["pressure"]
    flow_strength = flow_data["strength"]

    direction_votes = [trend_direction] + flow_data["directional_votes"]
    direction_bullish_votes = direction_votes.count("CALL")
    direction_bearish_votes = direction_votes.count("PUT")
    direction_majority = len(direction_votes) // 2 + 1

    direction: Direction = (
        "CALL" if direction_bullish_votes >= direction_majority else
        "PUT" if direction_bearish_votes >= direction_majority else
        "NEUTRO"
    )
    direction_strength = min(
        100,
        int(
            abs(
                sum(
                    1 if v == "CALL" else -1 if v == "PUT" else 0
                    for v in direction_votes
                ) / len(direction_votes)
            ) * 100
        ),
    )

    ma9_previous = float(ma9.iloc[i - 3])
    ma21_previous = float(ma21.iloc[i - 3])

    ema50_previous = float(ma50.iloc[i - 3])
    ema50_direction = (
        "CALL" if price > ma50_value and ma50_value > ema50_previous else
        "PUT" if price < ma50_value and ma50_value < ema50_previous else
        "NEUTRO"
    )
    ema50_bull = ema50_direction == "CALL"
    ema50_bear = ema50_direction == "PUT"

    ema_spread_atr = (
        abs(ma9_value - ma21_value) / atr_value if atr_value > 0 else 0.0
    )
    ema_slope_atr = (
        abs(ma9_value - ma9_previous) / atr_value if atr_value > 0 else 0.0
    )
    
    atr_reference = atr.tail(50).dropna()
    atr_median = float(atr_reference.median()) if len(atr_reference) else 0.0
    atr_ratio = atr_value / atr_median if atr_median > 0 else 1.0
    volatility_too_low = bool(atr_median > 0 and atr_ratio < 0.35)
    volatility_spike = bool(atr_median > 0 and atr_ratio > 2.50)

    rsi_bull = rsi_value <= 20 or (rsi_value < 45 and cog_value > 0)
    rsi_bear = rsi_value >= 80 or (rsi_value > 55 and cog_value < 0)

    ma_bull = (
        ma9_value > ma21_value
        and ma9_value > ma9_previous
        and ma21_value > ma21_previous
    )
    ma_bear = (
        ma9_value < ma21_value
        and ma9_value < ma9_previous
        and ma21_value < ma21_previous
    )
    ema_direction = "CALL" if ma_bull else ("PUT" if ma_bear else "NEUTRO")

    kdj_bull = (j_now <= -13 or (d_now > 20 and j_now > d_now)) and slow_stoch_val > 20
    kdj_bear = (j_now >= 131 or (d_now < 80 and j_now < d_now)) and slow_stoch_val < 80
    kdj_direction = "CALL" if kdj_bull else ("PUT" if kdj_bear else "NEUTRO")

    confirms_for = {
        "CALL": [
            rsi_bull,
            kdj_bull, ma_bull, ema50_bull,
        ],
        "PUT": [
            rsi_bear,
            kdj_bear, ma_bear, ema50_bear,
        ],
    }
    confirm_count = (
        sum(bool(x) for x in confirms_for[direction])
        if direction != "NEUTRO" else 0
    )

    distance_from_ema21_atr = (
        (price - ma21_value) / atr_value if atr_value > 0 else 0.0
    )
    previous_price = float(close.iloc[ip])
    last_open = float(df.open.iloc[i])
    last_close = float(df.close.iloc[i])
    last_high = float(df.high.iloc[i])
    last_low = float(df.low.iloc[i])
    candle_range = max(last_high - last_low, 1e-12)
    lower_wick = min(last_open, last_close) - last_low
    upper_wick = last_high - max(last_open, last_close)

    bullish_reversal_candle = (
        last_close > last_open
        and (
            lower_wick / candle_range >= 0.25
            or last_close > previous_price
        )
    )
    bearish_reversal_candle = (
        last_close < last_open
        and (
            upper_wick / candle_range >= 0.25
            or last_close < previous_price
        )
    )

    fib_window = min(100, len(df))
    fib_high = float(high.tail(fib_window).max())
    fib_low = float(low.tail(fib_window).min())
    fib_range = fib_high - fib_low
    fib_levels = {}
    fib_zone = "NONE"
    fib_position = 0.0
    fib_confirmation = False
    fib_direction = "NEUTRO"
    fib_tolerance = max(atr_value * 0.20, abs(price) * 0.00005)

    if fib_range > 0:
        fib_up = {
            "38.2": fib_high - fib_range * 0.382,
            "50.0": fib_high - fib_range * 0.500,
            "61.8": fib_high - fib_range * 0.618,
        }
        fib_down = {
            "38.2": fib_low + fib_range * 0.382,
            "50.0": fib_low + fib_range * 0.500,
            "61.8": fib_low + fib_range * 0.618,
        }
        fib_levels = fib_up if trend_direction == "CALL" else fib_down
        nearest_fib_name, nearest_fib_price = min(
            fib_levels.items(), key=lambda item: abs(price - item[1])
        )
        fib_position = (price - fib_low) / fib_range

        if abs(price - nearest_fib_price) <= fib_tolerance:
            fib_zone = nearest_fib_name
            fib_confirmation = (
                (trend_direction == "CALL" and bullish_reversal_candle)
                or (trend_direction == "PUT" and bearish_reversal_candle)
            )
            if fib_confirmation:
                fib_direction = trend_direction
                if direction == fib_direction:
                    confirm_count += 1

    pullback_data = _pullback_analysis(
        df=df,
        trend_direction=trend_direction,
        ema21_value=ma21_value,
        atr_value=atr_value,
        fib_zone=fib_zone,
        bullish_reversal=bullish_reversal_candle,
        bearish_reversal=bearish_reversal_candle,
    )
    if pullback_data["detected"] and direction == pullback_data["direction"]:
        confirm_count += 1

    mean_reversion_direction = "NEUTRO"
    mean_reversion_confirmations = 0

    if (
        atr_value > 0
        and distance_from_ema21_atr <= -1.0
        and bullish_reversal_candle
    ):
        mean_reversion_confirmations = sum(
            [rsi_value < 50, kdj_bull]
        )
        if mean_reversion_confirmations >= 2:
            mean_reversion_direction = "CALL"

    elif (
        atr_value > 0
        and distance_from_ema21_atr >= 1.0
        and bearish_reversal_candle
    ):
        mean_reversion_confirmations = sum(
            [rsi_value > 50, kdj_bear]
        )
        if mean_reversion_confirmations >= 2:
            mean_reversion_direction = "PUT"

    signal_mode = "FLOW"
    if mean_reversion_direction != "NEUTRO":
        reversal_sign = 1.0 if mean_reversion_direction == "CALL" else -1.0
        strong_opposing_flow = flow * reversal_sign <= -0.35
        if (
            direction == "NEUTRO"
            or direction == mean_reversion_direction
            or not strong_opposing_flow
        ):
            direction = mean_reversion_direction
            signal_mode = "MEAN_REVERSION"
            confirm_count = mean_reversion_confirmations

    if direction != "NEUTRO" and confirm_count < 2:
        direction = "NEUTRO"

    diagnostics = _flow_diagnostics(df, atr_value)
    last_candle_direction = (
        "CALL" if last_close > last_open else
        "PUT" if last_close < last_open else
        "NEUTRO"
    )
    absorption_conflict = (
        diagnostics["absorption_detected"]
        and direction != "NEUTRO"
        and last_candle_direction not in ("NEUTRO", direction)
    )

    structure_bonus, _private_structure_tag = _hidden_structure_confluence(
        df, direction, atr_value
    )
    market_structure = _market_structure_analysis(df, atr_value)
    brain_score = 0
    if direction != "NEUTRO":
        brain_score = (
            35
            + min(20, flow_strength // 3)
            + min(25, confirm_count * 5)
        )
        brain_score += structure_bonus
        if market_structure["direction"] == direction:
            brain_score += 5
        elif market_structure["direction"] in ("CALL", "PUT"):
            brain_score -= 5
        if pullback_data["detected"] and pullback_data["direction"] == direction:
            brain_score += 4
        brain_score -= 15 if absorption_conflict else 0
        brain_score -= 10 if diagnostics["absorption_detected"] else 0
        if signal_mode == "MEAN_REVERSION":
            brain_score += 3
        brain_score = max(0, min(97, brain_score))

        if absorption_conflict and brain_score < 65:
            direction = "NEUTRO"

    entry_filter_reasons = []
    entry_context_warnings = []
    if absorption_conflict:
        entry_context_warnings.append("ABSORCAO_CONTRA_DIRECAO_PENALIZADA")
    if direction != "NEUTRO":
        if market_structure["direction"] not in ("NEUTRO", direction):
            entry_context_warnings.append("ESTRUTURA_CONTRARIA")
        if market_structure["direction"] == direction:
            entry_context_warnings.append("ESTRUTURA_ALINHADA")
        if pullback_data["detected"] and pullback_data["direction"] == direction:
            entry_context_warnings.append("PULLBACK_CONFIRMADO")
    if direction == "NEUTRO":
        entry_filter_reasons.append("DIRECAO_NAO_CONFIRMADA")
    else:
        direction_sign = 1.0 if direction == "CALL" else -1.0

        if confirm_count < 2:
            entry_filter_reasons.append("CONFIRMACOES_INSUFICIENTES")

        if volatility_too_low:
            entry_filter_reasons.append("VOLATILIDADE_BAIXA")
        if volatility_spike:
            entry_filter_reasons.append("PICO_DE_VOLATILIDADE")

        if signal_mode == "MEAN_REVERSION":
            if trend_direction != direction:
                entry_context_warnings.append("REVERSAO_CONTRA_TENDENCIA")
            if ema50_direction != direction:
                entry_context_warnings.append("EMA50_DIVERGENTE_SEM_BLOQUEIO")
            if flow * direction_sign <= -0.35:
                entry_filter_reasons.append("FLUXO_FORTE_CONTRA_REVERSAO")
        else:
            if trend_direction != direction:
                brain_score -= 8
                entry_context_warnings.append("TENDENCIA_DIVERGENTE_PENALIZADA")
            if ema50_direction != direction:
                entry_context_warnings.append("EMA50_DIVERGENTE_SEM_BLOQUEIO")
            aligned_flow_pressure = flow * direction_sign
            if aligned_flow_pressure <= -0.20:
                brain_score -= 10
                entry_context_warnings.append("FLUXO_CONTRARIO_PENALIZADO")
            elif flow_direction != direction:
                brain_score -= 3
                entry_context_warnings.append("FLUXO_SEM_MAIORIA_DIRECIONAL")

        brain_score = max(0, min(97, brain_score))
        minimum_score = 52
        minimum_confirms = 2
        if confirm_count < minimum_confirms:
            entry_filter_reasons.append("CONFIRMACOES_INSUFICIENTES")
        if brain_score < minimum_score:
            entry_filter_reasons.append("PONTUACAO_ABAIXO_DO_MINIMO")

        if entry_filter_reasons:
            direction = "NEUTRO"
            brain_score = 0

    candidate_direction = direction
    final_confirmation_status = "NOT_REQUIRED"
    final_confirmation_reason = "SEM_FORCA_CONTRARIA_RELEVANTE"
    opposing_force_detected = False
    final_confirmation_passed = direction != "NEUTRO"

    if direction in ("CALL", "PUT"):
        opposite_direction = "PUT" if direction == "CALL" else "CALL"
        aligned_strength = (
            diagnostics["buyer_strength_score"]
            if direction == "CALL" else diagnostics["seller_strength_score"]
        )
        opposing_strength = (
            diagnostics["seller_strength_score"]
            if direction == "CALL" else diagnostics["buyer_strength_score"]
        )
        candle_body_ratio = float(diagnostics["candle_body_ratio"])
        candle_strength_direction = diagnostics["candle_strength_direction"]

        opposing_force_detected = bool(
            candle_strength_direction == opposite_direction
            and opposing_strength >= 35
            and opposing_strength >= aligned_strength + 10
            and candle_body_ratio >= 0.20
        )


        if opposing_force_detected:
            resumed_in_candidate_direction = bool(
                last_candle_direction == direction
                and candle_body_ratio >= 0.15
                and aligned_strength >= opposing_strength + 5
                and candle_strength_direction == direction
            )
            if resumed_in_candidate_direction:
                final_confirmation_status = "CONFIRMED_AFTER_OPPOSING_FORCE"
                final_confirmation_reason = "RETOMADA_CONFIRMADA_NO_CANDLE_FECHADO"
                final_confirmation_passed = True
            else:
                final_confirmation_status = "WAIT"
                final_confirmation_reason = "FORCA_CONTRARIA_AGUARDANDO_FECHAMENTO_E_RETOMADA"
                final_confirmation_passed = False
                entry_filter_reasons.append("CONFIRMACAO_FINAL_AGUARDANDO_VELA")
                direction = "NEUTRO"
        elif direction != "NEUTRO":
            final_confirmation_status = "APPROVED"
            final_confirmation_reason = "SEM_CONFLITO_DE_FORCA_CONTRARIA"
            final_confirmation_passed = True
    else:
        final_confirmation_status = "NO_CANDIDATE"
        final_confirmation_reason = "SEM_SINAL_PRINCIPAL_PARA_CONFIRMAR"

    final_entry_filter_passed = not bool(entry_filter_reasons) and final_confirmation_passed
    advanced_structure = _advanced_structure_v5(df, atr_value)
    if direction in ("CALL", "PUT"):
        smc_side = advanced_structure["smc_confluence"]
        if smc_side == direction:
            brain_score = min(97, brain_score + 4)
        elif smc_side in ("CALL", "PUT") and smc_side != direction:
            brain_score = max(0, brain_score - 3)
        if advanced_structure["liquidity_sweep_direction"] == direction:
            brain_score = min(97, brain_score + 2)
    confidence = int(brain_score) if direction != "NEUTRO" else 0

    previous_row = df.iloc[-2]
    previous_range = max(float(previous_row.high) - float(previous_row.low), 1e-12)
    previous_body = float(previous_row.close) - float(previous_row.open)
    previous_body_ratio = abs(previous_body) / previous_range
    previous_direction = (
        "CALL" if previous_body > 0 else "PUT" if previous_body < 0 else "NEUTRO"
    )
    previous_upper_wick = (
        float(previous_row.high) - max(float(previous_row.open), float(previous_row.close))
    ) / previous_range
    previous_lower_wick = (
        min(float(previous_row.open), float(previous_row.close)) - float(previous_row.low)
    ) / previous_range
    previous_rejection = (
        previous_lower_wick - previous_upper_wick
    ) * (1.0 if previous_direction == "CALL" else -1.0 if previous_direction == "PUT" else 0.0)
    previous_candle_strength = int(np.clip(
        previous_body_ratio * 75.0 + max(0.0, previous_rejection) * 25.0, 0, 100
    ))
    previous_volume = float(pd.to_numeric(
        pd.Series([previous_row.get("volume", 0.0)]), errors="coerce"
    ).fillna(0.0).iloc[0])

    indicators = {
        "strategy_version": "V5_WITHOUT_DIDI_INDEX",
        "price_action_pattern": advanced_structure["price_action_pattern"],
        "price_action_direction": advanced_structure["price_action_direction"],
        "bos_choch": advanced_structure["bos_choch"],
        "smc_structure_direction": advanced_structure["smc_structure_direction"],
        "liquidity_sweep": advanced_structure["liquidity_sweep"],
        "liquidity_sweep_direction": advanced_structure["liquidity_sweep_direction"],
        "liquidity_sweep_level": round(float(advanced_structure["sweep_level"]), 8),
        "order_block": advanced_structure["order_block"],
        "order_block_direction": advanced_structure["order_block_direction"],
        "order_block_low": round(float(advanced_structure["order_block_low"]), 8),
        "order_block_high": round(float(advanced_structure["order_block_high"]), 8),
        "fvg": advanced_structure["fvg"],
        "fvg_direction": advanced_structure["fvg_direction"],
        "fvg_low": round(float(advanced_structure["fvg_low"]), 8),
        "fvg_high": round(float(advanced_structure["fvg_high"]), 8),
        "smc_score_call": int(advanced_structure["smc_score_call"]),
        "smc_score_put": int(advanced_structure["smc_score_put"]),
        "smc_score": int(advanced_structure["smc_score"]),
        "smc_confluence": advanced_structure["smc_confluence"],
        "current_price": round(price, 8),
        "previous_candle_direction": previous_direction,
        "previous_candle_strength": previous_candle_strength,
        "previous_candle_body_ratio": round(previous_body_ratio, 3),
        "previous_candle_volume": round(previous_volume, 3),
        "previous_candle_upper_wick_ratio": round(previous_upper_wick, 3),
        "previous_candle_lower_wick_ratio": round(previous_lower_wick, 3),
        "flow_direction": flow_direction,
        "flow_pressure": round(flow, 3),
        "flow_strength": flow_strength,
        "flow_source": "ESTIMADO_OHLCV",
        "flow_volume_available": bool(flow_data["volume_available"]),
        "flow_active_vote_count": int(flow_data["active_vote_count"]),
        "market_flow": round(flow_data["market_flow"], 3),
        "candle_flow": round(flow_data["candle_flow"], 3),
        "candle_body_flow": round(flow_data["candle_body_flow"], 3),
        "candle_wick_flow": round(flow_data["candle_wick_flow"], 3),
        "candle_volume_flow": round(flow_data["candle_volume_flow"], 3),
        "market_volume_flow": round(flow_data["market_volume_flow"], 3),
        "flow_bullish_votes": int(flow_data["bullish_votes"]),
        "flow_bearish_votes": int(flow_data["bearish_votes"]),
        "trend_direction": trend_direction,
        "trend_slope_atr": round(trend_data["slope_atr"], 4),
        "trend_component_strength": int(trend_data["strength"]),
        "direction_trend_vote": trend_direction,
        "direction_bullish_votes": int(direction_bullish_votes),
        "direction_bearish_votes": int(direction_bearish_votes),
        "direction_vote_count": int(len(direction_votes)),
        "direction_strength": int(direction_strength),
        "market_structure": market_structure["structure"],
        "market_structure_direction": market_structure["direction"],
        "structure_higher_high": market_structure["higher_high"],
        "structure_higher_low": market_structure["higher_low"],
        "structure_lower_high": market_structure["lower_high"],
        "structure_lower_low": market_structure["lower_low"],
        "structure_breakout": market_structure["breakout"],
        "last_swing_high": market_structure["last_swing_high"],
        "last_swing_low": market_structure["last_swing_low"],
        "pullback_detected": bool(pullback_data["detected"]),
        "pullback_direction": pullback_data["direction"],
        "pullback_zone": pullback_data["zone"],
        "pullback_strength": int(pullback_data["strength"]),
        "atr_value": round(atr_value, 8),
        "atr_median_50": round(atr_median, 8),
        "atr_relative_ratio": round(atr_ratio, 3),
        "volatility_too_low": volatility_too_low,
        "volatility_spike": volatility_spike,
        "entry_filter_passed": final_entry_filter_passed,
        "candidate_direction": candidate_direction,
        "final_entry_confirmation": final_confirmation_status,
        "final_entry_confirmation_passed": bool(final_confirmation_passed),
        "final_entry_confirmation_reason": final_confirmation_reason,
        "opposing_force_detected": bool(opposing_force_detected),
        "entry_filter_reasons": entry_filter_reasons,
        "entry_context_warnings": entry_context_warnings,
        "ema_spread_atr": round(ema_spread_atr, 3),
        "ema_slope_atr": round(ema_slope_atr, 3),
        "ema9": round(ma9_value, 6),
        "ema21": round(ma21_value, 6),
        "ema50": round(ma50_value, 6),
        "ema_confirmation": ema_direction,
        "ema50_direction": ema50_direction,
        "ema50_filter": ema50_direction,
        "kdj_k": round(k_now, 2),
        "kdj_d": round(d_now, 2),
        "kdj_j": round(j_now, 2),
        "kdj_j_previous": round(float(j.iloc[ip]), 2),
        "kdj_j_previous_previous": round(float(j.iloc[i - 2]), 2),
        "kdj_j_previous_previous_previous": round(float(j.iloc[i - 3]), 2),
        "kdj_k_previous": round(float(k.iloc[ip]), 2),
        "kdj_d_previous": round(float(d.iloc[ip]), 2),
        "kdj_direction": kdj_direction,
        "kdj_j_direction": "UP" if j_rising else "DOWN" if j_falling else "FLAT",
        "kdj_call_cross_above_k": bool(kdj_call_trigger),
        "kdj_put_below_k_and_d": bool(kdj_put_trigger),
        "kdj_j_overbought": bool(kdj_overbought),
        "kdj_j_oversold": bool(kdj_oversold),
        "rsi_previous": round(rsi_previous, 2),
        "rsi_previous_previous": round(float(rsi14.iloc[i - 2]), 2),
        "kdj_j_previous_previous_previous": round(float(j.iloc[i - 3]), 2),
        "rsi_direction": "UP" if rsi_rising else "DOWN" if rsi_falling else "FLAT",
        "rsi_previous": round(rsi_previous, 2),
        "rsi_previous_previous": round(float(rsi14.iloc[i - 2]), 2),
        "rsi_kdj_call_trigger": bool(entry_call_trigger),
        "rsi_kdj_put_trigger": bool(entry_put_trigger),
        "rsi_kdj_trigger_authorized": bool(entry_call_trigger or entry_put_trigger),
        "rsi_overbought_active": bool(rsi_overbought),
        "rsi_oversold_active": bool(rsi_oversold),
        "exhaustion_overbought": bool(exhaustion_overbought),
        "exhaustion_oversold": bool(exhaustion_oversold),
        "exhaustion_overbought_recent": bool(exhaustion_overbought),
        "exhaustion_oversold_recent": bool(exhaustion_oversold),
        "exhaustion_overbought_age": int(exhaustion_overbought_age),
        "exhaustion_oversold_age": int(exhaustion_oversold_age),
        "exhaustion_tracking_window": exhaustion_window,
        "rsi": round(rsi_value, 2),
        "rsi_status": (
            "SOBRECOMPRA" if rsi_value >= 80 else
            "SOBREVENDA" if rsi_value <= 20 else
            "COMPRA" if rsi_bull else
            "VENDA" if rsi_bear else
            "NEUTRO"
        ),
        "rsi_period": 14,
        "rsi_overbought": 80,
        "rsi_oversold": 24,
        "entry_confirmations": int(confirm_count),
        "brain_score": int(brain_score),
        "signal_mode": signal_mode if direction != "NEUTRO" else "NONE",
        "mean_reversion_direction": mean_reversion_direction,
        "mean_reversion_distance_atr": round(distance_from_ema21_atr, 3),
        "mean_reversion_threshold_atr": 1.0,
        "mean_reversion_confirmations": int(mean_reversion_confirmations),
        "fibonacci_zone": fib_zone,
        "fibonacci_direction": fib_direction,
        "fibonacci_confirmation": bool(fib_confirmation),
        "fibonacci_position": round(fib_position, 4),
        "fibonacci_38_2": round(float(fib_levels.get("38.2", 0.0)), 6),
        "fibonacci_50": round(float(fib_levels.get("50.0", 0.0)), 6),
        "fibonacci_61_8": round(float(fib_levels.get("61.8", 0.0)), 6),
        "fibonacci_tolerance": round(fib_tolerance, 6),
        "fibonacci_lookback": int(fib_window),
        "absorption_source": "ESTIMADO_OHLCV",
        "center_of_gravity": round(cog_value, 4),
        "fast_stochastic": round(fast_stoch_val, 2),
        "slow_stochastic": round(slow_stoch_val, 2),
        **diagnostics,
    }

    return {
        "ready": True,
        "direction": direction,
        "candidate_direction": candidate_direction,
        "confidence": confidence,
        "price": price,
        "indicators": indicators,
    }



def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def wilder_atr(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> pd.Series:
    tr = pd.concat(
        [
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(
        alpha=1 / period, adjust=False, min_periods=period
    ).mean()
    avg_loss = loss.ewm(
        alpha=1 / period, adjust=False, min_periods=period
    ).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)



def kdj_custom(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
    k_period: int = 9,
    d_period: int = 3,
):
    """KDJ 14,9,3: janela RSV=14, suavização K=9, D=3 e J=3K-2D."""
    lowest = low.rolling(period, min_periods=period).min()
    highest = high.rolling(period, min_periods=period).max()
    spread = (highest - lowest).replace(0, np.nan)
    rsv = (100 * (close - lowest) / spread).fillna(50)
    k = rsv.ewm(alpha=1 / k_period, adjust=False).mean()
    d = k.ewm(span=d_period, adjust=False, min_periods=d_period).mean()
    j = 3 * k - 2 * d
    return k, d, j


def dual_stochastic(df: pd.DataFrame, fast_p: int = 5, slow_p: int = 21):
    low_fast = df.low.rolling(fast_p, min_periods=fast_p).min()
    high_fast = df.high.rolling(fast_p, min_periods=fast_p).max()
    spread_fast = (high_fast - low_fast).replace(0, np.nan)
    fast_k = (
        (100 * (df.close - low_fast) / spread_fast).fillna(50).rolling(3).mean()
    )

    low_slow = df.low.rolling(slow_p, min_periods=slow_p).min()
    high_slow = df.high.rolling(slow_p, min_periods=slow_p).max()
    spread_slow = (high_slow - low_slow).replace(0, np.nan)
    slow_k = (
        (100 * (df.close - low_slow) / spread_slow).fillna(50).rolling(3).mean()
    )

    return fast_k, slow_k


def center_of_gravity(series: pd.Series, period: int = 10) -> pd.Series:
    weights = np.arange(1, period + 1)
    cog = series.rolling(period).apply(
        lambda w: np.dot(w[::-1], weights) / w.sum(), raw=True
    )
    return cog.bfill().fillna(series)


def _estimated_flow(df: pd.DataFrame, window: int = 12) -> float:
    spread = (df.high - df.low).replace(0, np.nan)
    pressure = ((df.close - df.open) / spread).clip(-1, 1).fillna(0)
    volume = (
        pd.to_numeric(
            df.get("volume", pd.Series(0, index=df.index)),
            errors="coerce",
        )
        .fillna(0)
        .clip(lower=0)
    )
    weights = volume.tail(window)
    values = pressure.tail(window)
    if float(weights.sum()) <= 0:
        return float(values.mean())
    return float((values * weights).sum() / weights.sum())


def _hidden_structure_confluence(
    df: pd.DataFrame, direction: str, atr_value: float
) -> tuple[int, str]:
    if len(df) < 12 or not np.isfinite(atr_value) or atr_value <= 0:
        return 0, "NONE"

    highs = df.high.astype(float).to_numpy()
    lows = df.low.astype(float).to_numpy()
    piv_hi, piv_lo = [], []

    for i in range(max(2, len(df) - 45), len(df) - 2):
        if highs[i] >= max(highs[i - 2 : i]) and highs[i] > max(
            highs[i + 1 : i + 3]
        ):
            piv_hi.append(highs[i])
        if lows[i] <= min(lows[i - 2 : i]) and lows[i] < min(
            lows[i + 1 : i + 3]
        ):
            piv_lo.append(lows[i])

    price = float(df.close.iloc[-1])
    tolerance = max(atr_value * 0.35, abs(price) * 0.00005)
    near_support = bool(
        piv_lo and min(abs(price - x) for x in piv_lo[-8:]) <= tolerance
    )
    near_resistance = bool(
        piv_hi and min(abs(price - x) for x in piv_hi[-8:]) <= tolerance
    )
    prior_high = max(piv_hi[-8:]) if piv_hi else None
    prior_low = min(piv_lo[-8:]) if piv_lo else None
    last = df.iloc[-1]
    avg_vol = (
        float(
            pd.to_numeric(df.volume, errors="coerce").fillna(0).tail(20).mean()
        )
        if "volume" in df
        else 0
    )
    vol = float(last.get("volume", 0) or 0)
    breakout_up = (
        prior_high is not None
        and price > prior_high + tolerance * 0.15
        and (avg_vol <= 0 or vol >= avg_vol * 1.15)
    )
    breakout_down = (
        prior_low is not None
        and price < prior_low - tolerance * 0.15
        and (avg_vol <= 0 or vol >= avg_vol * 1.15)
    )

    if direction == "CALL":
        if near_support or breakout_up:
            return 8, "SUPPORT_OR_BREAKOUT"
        if near_resistance:
            return -8, "RESISTANCE"
    elif direction == "PUT":
        if near_resistance or breakout_down:
            return 8, "RESISTANCE_OR_BREAKDOWN"
        if near_support:
            return -8, "SUPPORT"
    return 0, "NONE"


def _market_structure_analysis(df: pd.DataFrame, atr_value: float) -> dict:
    empty = {
        "direction": "NEUTRO",
        "structure": "INDEFINIDA",
        "higher_high": False,
        "higher_low": False,
        "lower_high": False,
        "lower_low": False,
        "last_swing_high": 0.0,
        "last_swing_low": 0.0,
        "breakout": "NONE",
    }
    if len(df) < 12 or not np.isfinite(atr_value) or atr_value <= 0:
        return empty

    highs = df.high.astype(float).to_numpy()
    lows = df.low.astype(float).to_numpy()
    pivot_highs, pivot_lows = [], []
    for idx in range(max(2, len(df) - 80), len(df) - 2):
        if highs[idx] >= max(highs[idx - 2 : idx]) and highs[idx] > max(
            highs[idx + 1 : idx + 3]
        ):
            pivot_highs.append((idx, float(highs[idx])))
        if lows[idx] <= min(lows[idx - 2 : idx]) and lows[idx] < min(
            lows[idx + 1 : idx + 3]
        ):
            pivot_lows.append((idx, float(lows[idx])))

    tolerance = max(
        atr_value * 0.08, abs(float(df.close.iloc[-1])) * 0.00001
    )
    hh = lh = hl = ll = False
    if len(pivot_highs) >= 2:
        hh = pivot_highs[-1][1] > pivot_highs[-2][1] + tolerance
        lh = pivot_highs[-1][1] < pivot_highs[-2][1] - tolerance
    if len(pivot_lows) >= 2:
        hl = pivot_lows[-1][1] > pivot_lows[-2][1] + tolerance
        ll = pivot_lows[-1][1] < pivot_lows[-2][1] - tolerance

    price = float(df.close.iloc[-1])
    last_high = pivot_highs[-1][1] if pivot_highs else 0.0
    last_low = pivot_lows[-1][1] if pivot_lows else 0.0
    breakout = "NONE"
    if last_high and price > last_high + tolerance:
        breakout = "BULLISH_BOS"
    elif last_low and price < last_low - tolerance:
        breakout = "BEARISH_BOS"

    if hh and hl:
        direction, structure = "CALL", "TOPO_E_FUNDO_ASCENDENTES"
    elif lh and ll:
        direction, structure = "PUT", "TOPO_E_FUNDO_DESCENDENTES"
    elif breakout == "BULLISH_BOS":
        direction, structure = "CALL", "QUEBRA_DE_ESTRUTURA_ALTA"
    elif breakout == "BEARISH_BOS":
        direction, structure = "PUT", "QUEBRA_DE_ESTRUTURA_BAIXA"
    elif hh or hl:
        direction, structure = "NEUTRO", "ESTRUTURA_PARCIALMENTE_ALTISTA"
    elif lh or ll:
        direction, structure = "NEUTRO", "ESTRUTURA_PARCIALMENTE_BAIXISTA"
    else:
        direction, structure = "NEUTRO", "INDEFINIDA"

    return {
        "direction": direction,
        "structure": structure,
        "higher_high": bool(hh),
        "higher_low": bool(hl),
        "lower_high": bool(lh),
        "lower_low": bool(ll),
        "last_swing_high": round(last_high, 8),
        "last_swing_low": round(last_low, 8),
        "breakout": breakout,
    }


def _pullback_analysis(
    df: pd.DataFrame,
    trend_direction: str,
    ema21_value: float,
    atr_value: float,
    fib_zone: str,
    bullish_reversal: bool,
    bearish_reversal: bool,
) -> dict:
    result = {
        "detected": False,
        "direction": "NEUTRO",
        "zone": "NONE",
        "strength": 0,
    }
    if len(df) < 5 or atr_value <= 0 or trend_direction not in ("CALL", "PUT"):
        return result

    recent = df.tail(5)
    price = float(df.close.iloc[-1])
    previous_close = float(df.close.iloc[-2])
    tolerance = atr_value * 0.45

    if trend_direction == "CALL":
        extreme = float(recent.low.min())
        ema_retest = abs(extreme - ema21_value) <= tolerance
        reversal = bullish_reversal and price > previous_close
    else:
        extreme = float(recent.high.max())
        ema_retest = abs(extreme - ema21_value) <= tolerance
        reversal = bearish_reversal and price < previous_close

    fib_retest = fib_zone in ("38.2", "50.0", "61.8")
    zone = (
        "EMA21_FIBONACCI"
        if ema_retest and fib_retest
        else "EMA21"
        if ema_retest
        else "FIBONACCI"
        if fib_retest
        else "NONE"
    )
    detected = zone != "NONE" and reversal
    if detected:
        strength = 55 + (20 if ema_retest else 0) + (15 if fib_retest else 0)
        return {
            "detected": True,
            "direction": trend_direction,
            "zone": zone,
            "strength": min(100, strength),
        }
    result["zone"] = zone
    return result




def _flow_diagnostics(
    df: pd.DataFrame, atr_value: float, window: int = 20
) -> dict:
    recent = df.tail(window).copy()
    spread = (recent.high - recent.low).replace(0, np.nan)
    body_ratio = ((recent.close - recent.open).abs() / spread).clip(0, 1).fillna(0)
    candle_top = recent[["open", "close"]].max(axis=1)
    candle_bottom = recent[["open", "close"]].min(axis=1)
    upper_wick_ratio = ((recent.high - candle_top) / spread).clip(0, 1).fillna(0)
    lower_wick_ratio = ((candle_bottom - recent.low) / spread).clip(0, 1).fillna(0)
    wick_rejection = (lower_wick_ratio - upper_wick_ratio).clip(-1, 1)
    volume = (
        pd.to_numeric(
            recent.get("volume", pd.Series(0, index=recent.index)),
            errors="coerce",
        )
        .fillna(0)
        .clip(lower=0)
    )

    vol_ref = float(volume.median()) if len(volume) else 0.0
    last_vol = float(volume.iloc[-1]) if len(volume) else 0.0
    last_body = float(body_ratio.iloc[-1]) if len(body_ratio) else 0.0
    volume_ratio = last_vol / vol_ref if vol_ref > 0 else 0.0
    absorption = bool(vol_ref > 0 and volume_ratio >= 1.5 and last_body <= 0.30)
    last_range = (
        float(spread.iloc[-1])
        if len(spread) and pd.notna(spread.iloc[-1])
        else 0.0
    )
    displacement_atr = last_range / atr_value if atr_value > 0 else 0.0
    impact = (
        (last_range / atr_value) / max(volume_ratio, 0.25)
        if atr_value > 0
        else 0.0
    )

    last_signed_body = (
        float((recent.close.iloc[-1] - recent.open.iloc[-1]) / spread.iloc[-1])
        if len(recent) and pd.notna(spread.iloc[-1])
        else 0.0
    )
    last_upper = float(upper_wick_ratio.iloc[-1]) if len(upper_wick_ratio) else 0.0
    last_lower = float(lower_wick_ratio.iloc[-1]) if len(lower_wick_ratio) else 0.0
    buyer_strength = min(
        100,
        max(0, int(max(last_signed_body, 0.0) * 70 + last_lower * 30)),
    )
    seller_strength = min(
        100, max(0, int(max(-last_signed_body, 0.0) * 70 + last_upper * 30))
    )
    if buyer_strength - seller_strength >= 15:
        candle_strength_direction, candle_strength_label = (
            "CALL",
            "FORCA_COMPRADORA",
        )
    elif seller_strength - buyer_strength >= 15:
        candle_strength_direction, candle_strength_label = (
            "PUT",
            "FORCA_VENDEDORA",
        )
    elif last_lower - last_upper >= 0.20:
        candle_strength_direction, candle_strength_label = (
            "CALL",
            "REJEICAO_COMPRADORA",
        )
    elif last_upper - last_lower >= 0.20:
        candle_strength_direction, candle_strength_label = (
            "PUT",
            "REJEICAO_VENDEDORA",
        )
    else:
        candle_strength_direction, candle_strength_label = "NEUTRO", "EQUILIBRIO"

    return {
        "absorption_detected": absorption,
        "absorption_strength": round(
            min(100.0, volume_ratio * (1 - last_body) * 35), 1
        ),
        "volume_ratio": round(volume_ratio, 2),
        "candle_body_ratio": round(last_body, 3),
        "candle_upper_wick_ratio": round(last_upper, 3),
        "candle_lower_wick_ratio": round(last_lower, 3),
        "candle_wick_rejection": round(
            float(wick_rejection.iloc[-1]), 3
        )
        if len(wick_rejection)
        else 0.0,
        "candle_strength_direction": candle_strength_direction,
        "candle_strength_label": candle_strength_label,
        "buyer_strength_score": buyer_strength,
        "seller_strength_score": seller_strength,
        "price_impact_estimate": round(impact, 3),
        "displacement_atr": round(displacement_atr, 3),
    }


def _flow_components(df: pd.DataFrame, window: int = 12) -> dict:
    recent = df.tail(window).copy()
    spread = (recent.high - recent.low).replace(0, np.nan)
    body_pressure = ((recent.close - recent.open) / spread).clip(-1, 1).fillna(0.0)

    candle_top = recent[["open", "close"]].max(axis=1)
    candle_bottom = recent[["open", "close"]].min(axis=1)
    upper_wick = ((recent.high - candle_top) / spread).clip(0, 1).fillna(0.0)
    lower_wick = ((candle_bottom - recent.low) / spread).clip(0, 1).fillna(0.0)
    wick_pressure = (lower_wick - upper_wick).clip(-1, 1)
    candle_pressure = (0.70 * body_pressure + 0.30 * wick_pressure).clip(-1, 1)

    volume = (
        pd.to_numeric(
            recent.get("volume", pd.Series(0.0, index=recent.index)),
            errors="coerce",
        )
        .fillna(0.0)
        .clip(lower=0.0)
    )

    candle_body_flow = float(body_pressure.mean()) if len(body_pressure) else 0.0
    candle_wick_flow = float(wick_pressure.mean()) if len(wick_pressure) else 0.0
    candle_flow = float(candle_pressure.mean()) if len(candle_pressure) else 0.0

    volume_available = float(volume.sum()) > 0
    if volume_available:
        candle_volume_flow = float(
            (candle_pressure * volume).sum() / volume.sum()
        )
    else:
        candle_volume_flow = candle_flow

    close_change = recent.close.diff().fillna(0.0)
    path = float(close_change.abs().sum())
    market_flow = float(close_change.sum() / path) if path > 0 else 0.0

    bar_direction = np.sign(close_change)
    signed_volume = float((bar_direction * volume).sum())
    market_volume_flow = (
        signed_volume / float(volume.sum()) if volume_available else market_flow
    )

    values = {
        "market_flow": float(np.clip(market_flow, -1.0, 1.0)),
        "candle_flow": float(np.clip(candle_flow, -1.0, 1.0)),
        "candle_body_flow": float(np.clip(candle_body_flow, -1.0, 1.0)),
        "candle_wick_flow": float(np.clip(candle_wick_flow, -1.0, 1.0)),
        "candle_volume_flow": float(np.clip(candle_volume_flow, -1.0, 1.0)),
        "market_volume_flow": float(np.clip(market_volume_flow, -1.0, 1.0)),
    }

    active_values = (
        [
            values["market_flow"],
            values["candle_flow"],
            values["candle_volume_flow"],
            values["market_volume_flow"],
        ]
        if volume_available
        else [values["market_flow"], values["candle_flow"]]
    )

    directional_votes = [
        "CALL" if value >= 0.08 else "PUT" if value <= -0.08 else "NEUTRO"
        for value in active_values
    ]
    bullish = directional_votes.count("CALL")
    bearish = directional_votes.count("PUT")
    majority = len(directional_votes) // 2 + 1

    direction = (
        "CALL"
        if bullish >= majority
        else "PUT"
        if bearish >= majority
        else "NEUTRO"
    )
    composite = float(np.mean(active_values)) if active_values else 0.0
    strength = min(100, int(abs(composite) * 100))

    return {
        **values,
        "direction": direction,
        "directional_votes": directional_votes,
        "active_vote_count": len(directional_votes),
        "volume_available": volume_available,
        "pressure": composite,
        "strength": strength,
        "bullish_votes": bullish,
        "bearish_votes": bearish,
    }


def _trend_component(
    close: pd.Series, atr_value: float, window: int = 20
) -> dict:
    values = close.tail(window).astype(float).to_numpy()
    if len(values) < window or not np.isfinite(atr_value) or atr_value <= 0:
        return {"direction": "NEUTRO", "slope_atr": 0.0, "strength": 0}

    x = np.arange(len(values), dtype=float)
    slope = float(np.polyfit(x, values, 1)[0])
    normalized = slope / atr_value
    direction = (
        "CALL"
        if normalized >= 0.015
        else "PUT"
        if normalized <= -0.015
        else "NEUTRO"
    )
    return {
        "direction": direction,
        "slope_atr": normalized,
        "strength": min(100, int(abs(normalized) * 100)),
    }


def _advanced_structure_v5(df: pd.DataFrame, atr_value: float) -> dict:
    empty = {
        "price_action_pattern": "NONE",
        "price_action_direction": "NEUTRO",
        "bos_choch": "NONE",
        "smc_structure_direction": "NEUTRO",
        "liquidity_sweep": "NONE",
        "liquidity_sweep_direction": "NEUTRO",
        "sweep_level": 0.0,
        "order_block": "NONE",
        "order_block_low": 0.0,
        "order_block_high": 0.0,
        "order_block_direction": "NEUTRO",
        "fvg": "NONE",
        "fvg_low": 0.0,
        "fvg_high": 0.0,
        "fvg_direction": "NEUTRO",
        "smc_score_call": 0,
        "smc_score_put": 0,
        "smc_score": 0,
        "smc_confluence": "NEUTRO",
    }
    if len(df) < 20 or not np.isfinite(atr_value) or atr_value <= 0:
        return empty

    o = df.open.astype(float).to_numpy()
    h = df.high.astype(float).to_numpy()
    l = df.low.astype(float).to_numpy()
    c = df.close.astype(float).to_numpy()
    n = len(df)
    last, prev = n - 1, n - 2
    tol = max(atr_value * 0.04, abs(c[last]) * 1e-7)

    ph, pl = [], []
    for k in range(max(2, n - 90), n - 2):
        if h[k] >= max(h[k - 2 : k]) and h[k] > max(h[k + 1 : k + 3]):
            ph.append((k, h[k]))
        if l[k] <= min(l[k - 2 : k]) and l[k] < min(l[k + 1 : k + 3]):
            pl.append((k, l[k]))
    last_hi = ph[-1][1] if ph else None
    last_lo = pl[-1][1] if pl else None

    out = dict(empty)
    body = abs(c[last] - o[last])
    rng = max(h[last] - l[last], 1e-12)
    upper = h[last] - max(o[last], c[last])
    lower = min(o[last], c[last]) - l[last]
    prev_body_low, prev_body_high = min(o[prev], c[prev]), max(o[prev], c[prev])
    if (
        c[last] > o[last]
        and c[prev] < o[prev]
        and min(o[last], c[last]) <= prev_body_low
        and max(o[last], c[last]) >= prev_body_high
    ):
        out["price_action_pattern"], out["price_action_direction"] = (
            "BULLISH_ENGULFING",
            "CALL",
        )
    elif (
        c[last] < o[last]
        and c[prev] > o[prev]
        and min(o[last], c[last]) <= prev_body_low
        and max(o[last], c[last]) >= prev_body_high
    ):
        out["price_action_pattern"], out["price_action_direction"] = (
            "BEARISH_ENGULFING",
            "PUT",
        )
    elif lower / rng >= 0.58 and body / rng <= 0.35 and c[last] >= o[last]:
        out["price_action_pattern"], out["price_action_direction"] = (
            "BULLISH_PIN_BAR",
            "CALL",
        )
    elif upper / rng >= 0.58 and body / rng <= 0.35 and c[last] <= o[last]:
        out["price_action_pattern"], out["price_action_direction"] = (
            "BEARISH_PIN_BAR",
            "PUT",
        )
    elif (h[prev] - l[prev]) < (h[prev - 1] - l[prev - 1]) and c[last] > h[prev]:
        out["price_action_pattern"], out["price_action_direction"] = (
            "INSIDE_BAR_BREAK_UP",
            "CALL",
        )
    elif (h[prev] - l[prev]) < (h[prev - 1] - l[prev - 1]) and c[last] < l[prev]:
        out["price_action_pattern"], out["price_action_direction"] = (
            "INSIDE_BAR_BREAK_DOWN",
            "PUT",
        )

    bullish_structure = (
        len(ph) >= 2
        and len(pl) >= 2
        and ph[-1][1] > ph[-2][1] + tol
        and pl[-1][1] > pl[-2][1] + tol
    )
    bearish_structure = (
        len(ph) >= 2
        and len(pl) >= 2
        and ph[-1][1] < ph[-2][1] - tol
        and pl[-1][1] < pl[-2][1] - tol
    )
    if last_hi is not None and c[last] > last_hi + tol:
        out["bos_choch"] = (
            "BULLISH_CHOCH" if bearish_structure else "BULLISH_BOS"
        )
        out["smc_structure_direction"] = "CALL"
    elif last_lo is not None and c[last] < last_lo - tol:
        out["bos_choch"] = (
            "BEARISH_CHOCH" if bullish_structure else "BEARISH_BOS"
        )
        out["smc_structure_direction"] = "PUT"

    if last_hi is not None and h[last] > last_hi + tol and c[last] < last_hi:
        out["liquidity_sweep"], out["liquidity_sweep_direction"] = (
            "BUY_SIDE_SWEEP",
            "PUT",
        )
        out["sweep_level"] = float(last_hi)
    elif last_lo is not None and l[last] < last_lo - tol and c[last] > last_lo:
        out["liquidity_sweep"], out["liquidity_sweep_direction"] = (
            "SELL_SIDE_SWEEP",
            "CALL",
        )
        out["sweep_level"] = float(last_lo)

    if l[last] > h[last - 2] + tol:
        out["fvg"], out["fvg_low"], out["fvg_high"], out["fvg_direction"] = (
            "BULLISH_FVG",
            float(h[last - 2]),
            float(l[last]),
            "CALL",
        )
    elif h[last] < l[last - 2] - tol:
        out["fvg"], out["fvg_low"], out["fvg_high"], out["fvg_direction"] = (
            "BEARISH_FVG",
            float(h[last]),
            float(l[last - 2]),
            "PUT",
        )

    search_start = max(1, last - 8)
    for k in range(last - 1, search_start - 1, -1):
        displacement = abs(c[last] - c[k])
        if displacement < atr_value * 1.0:
            continue
        if c[last] > c[k] and c[k] < o[k]:
            out["order_block"], out["order_block_direction"] = (
                "BULLISH_ORDER_BLOCK",
                "CALL",
            )
            out["order_block_low"], out["order_block_high"] = float(
                l[k]
            ), float(h[k])
            break
        if c[last] < c[k] and c[k] > o[k]:
            out["order_block"], out["order_block_direction"] = (
                "BEARISH_ORDER_BLOCK",
                "PUT",
            )
            out["order_block_low"], out["order_block_high"] = float(
                l[k]
            ), float(h[k])
            break

    scores = {"CALL": 0, "PUT": 0}
    for key, weight in (
        ("price_action_direction", 2),
        ("smc_structure_direction", 3),
        ("liquidity_sweep_direction", 3),
        ("order_block_direction", 1),
        ("fvg_direction", 1),
    ):
        side = out[key]
        if side in scores:
            scores[side] += weight
    out["smc_score_call"], out["smc_score_put"] = scores["CALL"], scores["PUT"]
    out["smc_score"] = scores["CALL"] - scores["PUT"]
    out["smc_confluence"] = (
        "CALL"
        if scores["CALL"] >= scores["PUT"] + 2
        else "PUT"
        if scores["PUT"] >= scores["CALL"] + 2
        else "NEUTRO"
    )
    return out


Direction = Literal["CALL", "PUT", "NEUTRO"]


def _analyze_breakout_ma_rsi(candles: list[dict]) -> dict:
    """Estratégia auxiliar de rompimento confirmada por preço e RSI.

    Médias móveis são apenas contexto e nunca são requisito de entrada.
    O rompimento é medido contra as 20 velas anteriores. Mantém o contrato
    de retorno usado pelo server.py."""
    if not isinstance(candles, (list, tuple)) or len(candles) < 50:
        return {
            "ready": False,
            "reason": "Candles insuficientes para EMA 50 e rompimento.",
            "direction": "NEUTRO",
            "candidate_direction": "NEUTRO",
            "confidence": 0,
            "price": 0.0,
            "indicators": {},
        }

    df = pd.DataFrame(candles).copy()
    for col in ("open", "high", "low", "close"):
        if col not in df:
            return {
                "ready": False,
                "reason": f"Campo obrigatório ausente: {col}",
                "direction": "NEUTRO",
                "candidate_direction": "NEUTRO",
                "confidence": 0,
                "price": 0.0,
                "indicators": {},
            }
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    valid = (
        (df.high >= df[["open", "close", "low"]].max(axis=1))
        & (df.low <= df[["open", "close", "high"]].min(axis=1))
    )
    df = df.loc[valid].reset_index(drop=True)
    if len(df) < 50:
        return {
            "ready": False,
            "reason": "Candles válidos insuficientes para EMA 50.",
            "direction": "NEUTRO",
            "candidate_direction": "NEUTRO",
            "confidence": 0,
            "price": float(df.close.iloc[-1]) if len(df) else 0.0,
            "indicators": {},
        }

    close, high, low = df.close, df.high, df.low
    ema9, ema21, ema50 = ema(close, 9), ema(close, 21), ema(close, 50)
    rsi14 = rsi(close, 14)
    i = len(df) - 1
    price = float(close.iloc[i])
    previous_close = float(close.iloc[i - 1])
    e9, e21, e50 = float(ema9.iloc[i]), float(ema21.iloc[i]), float(ema50.iloc[i])
    e9_prev, e21_prev = float(ema9.iloc[i - 1]), float(ema21.iloc[i - 1])
    e50_prev = float(ema50.iloc[i - 3])
    rsi_value = float(rsi14.iloc[i])

    # A janela de referência termina na vela anterior: evita usar a própria
    # vela de rompimento para definir a resistência/suporte.
    lookback = 20
    # Exclui as três velas mais recentes da faixa de referência. Assim,
    # a confirmação permanece estável durante a janela de consenso 2-de-3
    # do scanner, sem contar a vela avaliada como resistência/suporte.
    reference_end = i - 2
    reference_start = reference_end - lookback
    prior_high = float(high.iloc[reference_start:reference_end].max())
    prior_low = float(low.iloc[reference_start:reference_end].min())
    bullish_breakout = price > prior_high
    bearish_breakout = price < prior_low

    # Médias móveis ficam somente como contexto visual; não participam do gatilho.
    ma_bull = e9 > e21 and e21 > e50 and e9 > e9_prev and e21 > e21_prev
    ma_bear = e9 < e21 and e21 < e50 and e9 < e9_prev and e21 < e21_prev
    rsi_bull = 52.0 <= rsi_value <= 72.0
    rsi_bear = 28.0 <= rsi_value <= 48.0

    direction = "NEUTRO"
    breakout = "NONE"
    if bullish_breakout and rsi_bull:
        direction, breakout = "CALL", "ROMPIMENTO_ALTA"
    elif bearish_breakout and rsi_bear:
        direction, breakout = "PUT", "ROMPIMENTO_BAIXA"

    confirmations = sum((
        bullish_breakout if direction == "CALL" else bearish_breakout if direction == "PUT" else False,
        rsi_bull if direction == "CALL" else rsi_bear if direction == "PUT" else False,
    ))
    breakout_distance = (
        (price - prior_high) / max(abs(prior_high), 1e-12) * 10000
        if direction == "CALL"
        else (prior_low - price) / max(abs(prior_low), 1e-12) * 10000
        if direction == "PUT"
        else 0.0
    )
    confidence = (
        min(95, 62 + int(min(max(breakout_distance, 0.0), 20) * 0.8)
            + (5 if (58 <= rsi_value <= 68 if direction == "CALL"
                     else 32 <= rsi_value <= 42) else 0))
        if direction != "NEUTRO" else 0
    )

    indicators = {
        "strategy_version": "BREAKOUT_MA_RSI_V1",
        "breakout": breakout,
        "breakout_lookback": lookback,
        "breakout_resistance": round(prior_high, 8),
        "breakout_support": round(prior_low, 8),
        "breakout_distance_bps": round(breakout_distance, 2),
        "ema9": round(e9, 8),
        "ema21": round(e21, 8),
        "ema50": round(e50, 8),
        "ema_confirmation": "CALL" if ma_bull else "PUT" if ma_bear else "NEUTRO",
        "ema50_direction": "CALL" if price > e50 and e50 > e50_prev
                            else "PUT" if price < e50 and e50 < e50_prev else "NEUTRO",
        "rsi": round(rsi_value, 2),
        "rsi_period": 14,
        "rsi_status": "COMPRA" if rsi_bull else "VENDA" if rsi_bear else "NEUTRO",
        "rsi_overbought": 72,
        "rsi_oversold": 28,
        "entry_confirmations": int(confirmations),
        "entry_filter_passed": direction in ("CALL", "PUT"),
        "candidate_direction": direction,
        "final_entry_confirmation": "APPROVED" if direction in ("CALL", "PUT") else "NO_CANDIDATE",
        "final_entry_confirmation_passed": direction in ("CALL", "PUT"),
        "final_entry_confirmation_reason": (
            "ROMPIMENTO_PRECO_RSI_CONFIRMADOS" if direction in ("CALL", "PUT")
            else "AGUARDANDO_ROMPIMENTO_E_RSI_ALINHADOS"
        ),
        "entry_filter_reasons": [] if direction in ("CALL", "PUT") else [
            "ROMPIMENTO_PRECO_RSI_NAO_ALINHADOS"
        ],
        "flow_direction": "NAO_UTILIZADO",
        "signal_mode": "BREAKOUT" if direction in ("CALL", "PUT") else "NONE",
        "brain_score": int(confidence),
    }
    return {
        "ready": True,
        "direction": direction,
        "candidate_direction": direction,
        "confidence": int(confidence),
        "price": price,
        "indicators": indicators,
    }

def _analyze_legacy_filters(candles: list[dict]) -> dict:
    if not isinstance(candles, (list, tuple)) or len(candles) < 50:
        return {"ready": False, "reason": "Candles insuficientes para EMA 50"}

    df = pd.DataFrame(candles).copy()
    for col in ("open", "high", "low", "close"):
        if col not in df:
            return {"ready": False, "reason": f"Campo obrigatório ausente: {col}"}
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if "volume" not in df:
        df["volume"] = 0.0
    df["volume"] = (
        pd.to_numeric(df["volume"], errors="coerce").fillna(0.0).clip(lower=0.0)
    )

    df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(
        drop=True
    )
    valid = (df.high >= df[["open", "close", "low"]].max(axis=1)) & (
        df.low <= df[["open", "close", "high"]].min(axis=1)
    )
    df = df.loc[valid].reset_index(drop=True)

    if len(df) < 50:
        return {
            "ready": False,
            "reason": "Candles válidos insuficientes para EMA 50",
        }

    close, high, low = df.close, df.high, df.low
    ma9, ma21, ma50 = ema(close, 9), ema(close, 21), ema(close, 50)

    rsi14 = rsi(close, 14)
    cog_series = center_of_gravity(close, period=10)
    k, d, j = kdj_custom(high, low, close, period=14, k_period=9, d_period=3)
    fast_stoch, slow_stoch = dual_stochastic(df, fast_p=5, slow_p=21)

    atr_series = wilder_atr(high, low, close, 14)

    i, ip = len(df) - 1, len(df) - 2
    price = float(close.iloc[i])
    atr_value = (
        float(atr_series.iloc[i]) if pd.notna(atr_series.iloc[i]) else 0.0
    )

    ma9_value, ma21_value, ma50_value = (
        float(ma9.iloc[i]),
        float(ma21.iloc[i]),
        float(ma50.iloc[i]),
    )
    rsi_value = float(rsi14.iloc[i])
    rsi_previous = float(rsi14.iloc[ip])
    cog_value = float(cog_series.iloc[i])
    k_now, d_now, j_now = float(k.iloc[i]), float(d.iloc[i]), float(j.iloc[i])
    k_previous, d_previous = float(k.iloc[ip]), float(d.iloc[ip])
    j_previous = float(j.iloc[ip])
    rsi_rising = rsi_value > rsi_previous
    rsi_falling = rsi_value < rsi_previous
    j_rising = j_now > j_previous
    j_falling = j_now < j_previous
    j_before_previous = float(j.iloc[i - 2])
    j_turning_up = bool(j_now > j_previous and j_previous <= j_before_previous)
    j_turning_down = bool(j_now < j_previous and j_previous >= j_before_previous)
    kdj_call_alignment = bool(j_now > k_now > d_now)
    kdj_put_alignment = bool(d_now > k_now > j_now)
    # Região de sobrevenda: RSI entre 10 e 24, inclusive.
    rsi_oversold = 10 <= rsi_value <= 24
    kdj_oversold = j_now <= -13
    kdj_call_exhaustion = bool(rsi_oversold and kdj_oversold)
    kdj_call_trigger = bool(kdj_call_exhaustion or kdj_call_alignment or (j_turning_up and rsi_value > 31))
    kdj_put_trigger = bool(kdj_put_alignment or (j_turning_down and rsi_value < 41))
    entry_call_trigger = kdj_call_trigger
    entry_put_trigger = kdj_put_trigger
    rsi_overbought = rsi_value >= 80
    kdj_overbought = j_now >= 131
    # Guarda a exaustão recente por até 12 velas: o RSI pode sair da faixa
    # extrema antes de a linha J confirmar a virada.
    exhaustion_window = 12
    recent_rsi_extremes = rsi14.tail(exhaustion_window)
    recent_j_extremes = j.tail(exhaustion_window)
    overbought_positions = [
        pos for pos, value in enumerate(recent_rsi_extremes.tolist())
        if pd.notna(value) and float(value) >= 80.0
    ]
    oversold_positions = [
        pos for pos, value in enumerate(recent_rsi_extremes.tolist())
        if pd.notna(value) and 10.0 <= float(value) <= 24.0
    ]
    exhaustion_overbought_age = (
        len(recent_rsi_extremes) - 1 - overbought_positions[-1]
        if overbought_positions else -1
    )
    exhaustion_oversold_age = (
        len(recent_rsi_extremes) - 1 - oversold_positions[-1]
        if oversold_positions else -1
    )
    exhaustion_overbought = exhaustion_overbought_age >= 0
    exhaustion_oversold = exhaustion_oversold_age >= 0
    fast_stoch_val, slow_stoch_val = float(fast_stoch.iloc[i]), float(
        slow_stoch.iloc[i]
    )


    flow_data = _flow_components(df)
    trend_data = _trend_component(close, atr_value)
    flow_direction = flow_data["direction"]
    trend_direction = trend_data["direction"]
    flow = flow_data["pressure"]
    flow_strength = flow_data["strength"]

    direction_votes = [trend_direction] + flow_data["directional_votes"]
    direction_bullish_votes = direction_votes.count("CALL")
    direction_bearish_votes = direction_votes.count("PUT")
    direction_majority = len(direction_votes) // 2 + 1

    direction: Direction = (
        "CALL"
        if direction_bullish_votes >= direction_majority
        else "PUT"
        if direction_bearish_votes >= direction_majority
        else "NEUTRO"
    )
    direction_strength = min(
        100,
        int(
            abs(
                sum(
                    1 if v == "CALL" else -1 if v == "PUT" else 0
                    for v in direction_votes
                )
                / len(direction_votes)
            )
            * 100
        ),
    )

    ma9_previous = float(ma9.iloc[i - 3])
    ma21_previous = float(ma21.iloc[i - 3])

    ema50_previous = float(ma50.iloc[i - 3])
    ema50_direction = (
        "CALL"
        if price > ma50_value and ma50_value > ema50_previous
        else "PUT"
        if price < ma50_value and ma50_value < ema50_previous
        else "NEUTRO"
    )
    ema50_bull = ema50_direction == "CALL"
    ema50_bear = ema50_direction == "PUT"

    ema_spread_atr = (
        abs(ma9_value - ma21_value) / atr_value if atr_value > 0 else 0.0
    )
    ema_slope_atr = (
        abs(ma9_value - ma9_previous) / atr_value if atr_value > 0 else 0.0
    )

    atr_reference = atr_series.tail(50).dropna()
    atr_median = float(atr_reference.median()) if len(atr_reference) else 0.0
    atr_ratio = atr_value / atr_median if atr_median > 0 else 1.0
    volatility_too_low = bool(atr_median > 0 and atr_ratio < 0.35)
    volatility_spike = bool(atr_median > 0 and atr_ratio > 2.50)

    # RSI confirma direção pela inclinação; extremos são tratados como exaustão.
    rsi_bull = rsi_rising
    rsi_bear = rsi_falling

    ma9_previous_bar = float(ma9.iloc[ip])
    ma21_previous_bar = float(ma21.iloc[ip])
    ema_gap_now = ma9_value - ma21_value
    ema_gap_previous = ma9_previous_bar - ma21_previous_bar
    ema_gap_signed_atr = ema_gap_now / atr_value if atr_value > 0 else 0.0
    ema_gap_expansion_atr = (
        (abs(ema_gap_now) - abs(ema_gap_previous)) / atr_value
        if atr_value > 0 else 0.0
    )
    ma_bull = (
        ma9_value > ma21_value
        and ma9_value > ma9_previous_bar
        and ma21_value >= ma21_previous_bar
    )
    ma_bear = (
        ma9_value < ma21_value
        and ma9_value < ma9_previous_bar
        and ma21_value <= ma21_previous_bar
    )
    ema_flow_bull = (
        ma9_value > ma9_previous_bar
        and ma21_value >= ma21_previous_bar
        and (ma9_value >= ma21_value or ema_gap_now > ema_gap_previous)
    )
    ema_flow_bear = (
        ma9_value < ma9_previous_bar
        and ma21_value <= ma21_previous_bar
        and (ma9_value <= ma21_value or ema_gap_now < ema_gap_previous)
    )
    ema_direction = "CALL" if ma_bull else ("PUT" if ma_bear else "NEUTRO")

    # A linha J é a referência direcional: importa a inclinação, não apenas o nível.
    kdj_flow_bull = kdj_call_trigger
    kdj_flow_bear = kdj_put_trigger
    kdj_bull = kdj_flow_bull
    kdj_bear = kdj_flow_bear
    kdj_direction = "CALL" if kdj_bull else ("PUT" if kdj_bear else "NEUTRO")

    # EMAs ficam fora da contagem de gatilhos; serão usadas só na confirmação.
    confirms_for = {
        "CALL": [rsi_bull, kdj_bull],
        "PUT": [rsi_bear, kdj_bear],
    }
    confirm_count = (
        sum(bool(x) for x in confirms_for[direction])
        if direction != "NEUTRO"
        else 0
    )

    distance_from_ema21_atr = (
        (price - ma21_value) / atr_value if atr_value > 0 else 0.0
    )
    previous_price = float(close.iloc[ip])
    last_open = float(df.open.iloc[i])
    last_close = float(df.close.iloc[i])
    last_high = float(df.high.iloc[i])
    last_low = float(df.low.iloc[i])
    candle_range = max(last_high - last_low, 1e-12)
    lower_wick = min(last_open, last_close) - last_low
    upper_wick = last_high - max(last_open, last_close)

    bullish_reversal_candle = last_close > last_open and (
        lower_wick / candle_range >= 0.25 or last_close > previous_price
    )
    bearish_reversal_candle = last_close < last_open and (
        upper_wick / candle_range >= 0.25 or last_close < previous_price
    )

    fib_window = min(100, len(df))
    fib_high = float(high.tail(fib_window).max())
    fib_low = float(low.tail(fib_window).min())
    fib_range = fib_high - fib_low
    fib_levels = {}
    fib_zone = "NONE"
    fib_position = 0.0
    fib_confirmation = False
    fib_direction = "NEUTRO"
    fib_tolerance = max(atr_value * 0.20, abs(price) * 0.00005)

    if fib_range > 0:
        fib_up = {
            "38.2": fib_high - fib_range * 0.382,
            "50.0": fib_high - fib_range * 0.500,
            "61.8": fib_high - fib_range * 0.618,
        }
        fib_down = {
            "38.2": fib_low + fib_range * 0.382,
            "50.0": fib_low + fib_range * 0.500,
            "61.8": fib_low + fib_range * 0.618,
        }
        fib_levels = fib_up if trend_direction == "CALL" else fib_down
        nearest_fib_name, nearest_fib_price = min(
            fib_levels.items(), key=lambda item: abs(price - item[1])
        )
        fib_position = (price - fib_low) / fib_range

        if abs(price - nearest_fib_price) <= fib_tolerance:
            fib_zone = nearest_fib_name
            fib_confirmation = (
                trend_direction == "CALL" and bullish_reversal_candle
            ) or (trend_direction == "PUT" and bearish_reversal_candle)
            if fib_confirmation:
                fib_direction = trend_direction
                if direction == fib_direction:
                    confirm_count += 1

    pullback_data = _pullback_analysis(
        df=df,
        trend_direction=trend_direction,
        ema21_value=ma21_value,
        atr_value=atr_value,
        fib_zone=fib_zone,
        bullish_reversal=bullish_reversal_candle,
        bearish_reversal=bearish_reversal_candle,
    )
    if pullback_data["detected"] and direction == pullback_data["direction"]:
        confirm_count += 1

    market_structure = _market_structure_analysis(df, atr_value)
    diagnostics = _flow_diagnostics(df, atr_value)

    # Contexto de mercado flexível: fluxo, tendência, estrutura e candle
    # orientam a direção; nenhum componente isolado é um bloqueio obrigatório.
    structure_tolerance = max(atr_value * 0.65, abs(price) * 0.0001)
    last_swing_high = float(market_structure["last_swing_high"])
    last_swing_low = float(market_structure["last_swing_low"])
    near_resistance = bool(
        last_swing_high > 0
        and -structure_tolerance <= last_swing_high - price <= structure_tolerance
    )
    near_support = bool(
        last_swing_low > 0
        and -structure_tolerance <= price - last_swing_low <= structure_tolerance
    )
    context_weights = {
        "flow": 1.15,
        "trend": 0.95,
        "structure": 0.85,
        "candle": 0.95,
    }
    context_score = sum(
        context_weights[name] * (
            1 if side == "CALL" else -1 if side == "PUT" else 0
        )
        for name, side in {
            "flow": flow_direction,
            "trend": trend_direction,
            "structure": market_structure["direction"],
            "candle": diagnostics["candle_strength_direction"],
        }.items()
    )
    if near_support and bullish_reversal_candle:
        context_score += 0.45
    if near_resistance and bearish_reversal_candle:
        context_score -= 0.45
    if context_score >= 1.35:
        direction = "CALL"
    elif context_score <= -1.35:
        direction = "PUT"
    direction_strength = min(100, int(abs(context_score) / 4.75 * 100))

    flow_call_conditions = {
        "rsi_pointing_up": bool(rsi_rising),
        "kdj_j_pointing_up": bool(j_rising),
        "not_exhausted_overbought": bool(not exhaustion_overbought),
    }
    flow_put_conditions = {
        "rsi_pointing_down": bool(rsi_falling),
        "kdj_j_pointing_down": bool(j_falling),
        "not_exhausted_oversold": bool(not exhaustion_oversold),
    }
    flow_call_confirmations = sum(flow_call_conditions.values())
    flow_put_confirmations = sum(flow_put_conditions.values())
    # Quatro leituras de fluxo passam a compor a confiança, não um veto.
    flow_call = (
        rsi_rising and j_rising and not exhaustion_overbought
        and flow_call_confirmations >= 3
    )
    flow_put = (
        rsi_falling and j_falling and not exhaustion_oversold
        and flow_put_confirmations >= 3
    )

    # Reversão por exaustão: J e RSI precisam virar na mesma direção.
    kdj_reversal_put = kdj_put_trigger
    kdj_reversal_call = kdj_call_trigger
    rsi_reversal_put = bool(rsi_falling)
    rsi_reversal_call = bool(rsi_rising)

    reversal_put_conditions = {
        "kdj_j_pointing_down": kdj_reversal_put,
        "rsi_pointing_down": rsi_reversal_put,
        "overbought_exhaustion": bool(exhaustion_overbought),
        "resistance_or_lower_high": bool(near_resistance or market_structure["lower_high"]),
    }
    reversal_call_conditions = {
        "kdj_j_pointing_up": kdj_reversal_call,
        "rsi_pointing_up": rsi_reversal_call,
        "oversold_exhaustion": bool(exhaustion_oversold),
        "support_or_higher_low": bool(near_support or market_structure["higher_low"]),
    }
    reversal_put_confirmations = sum(reversal_put_conditions.values())
    reversal_call_confirmations = sum(reversal_call_conditions.values())
    reversal_put = reversal_put_confirmations == 4
    reversal_call = reversal_call_confirmations == 4

    mean_reversion_direction = "NEUTRO"
    mean_reversion_confirmations = 0
    signal_mode = "NONE"
    entry_conflict = bool(
        (flow_call and reversal_put)
        or (flow_put and reversal_call)
        or (entry_call_trigger and flow_put)
        or (entry_put_trigger and flow_call)
    )

    # RSI + KDJ J são os gatilhos principais de entrada.
    # Os demais módulos qualificam a confiança, mas não anulam o gatilho.
    if entry_call_trigger:
        direction = "CALL"
        signal_mode = "RSI_KDJ_TRIGGER"
        confirm_count = 2
    elif entry_put_trigger:
        direction = "PUT"
        signal_mode = "RSI_KDJ_TRIGGER"
        confirm_count = 2
    elif flow_call and not reversal_put:
        direction = "CALL"
        signal_mode = "FLOW"
        confirm_count = flow_call_confirmations
    elif flow_put and not reversal_call:
        direction = "PUT"
        signal_mode = "FLOW"
        confirm_count = flow_put_confirmations
    elif reversal_call and not reversal_put:
        direction = "CALL"
        signal_mode = "MEAN_REVERSION"
        mean_reversion_direction = "CALL"
        mean_reversion_confirmations = reversal_call_confirmations
        confirm_count = reversal_call_confirmations
    elif reversal_put and not reversal_call:
        direction = "PUT"
        signal_mode = "MEAN_REVERSION"
        mean_reversion_direction = "PUT"
        mean_reversion_confirmations = reversal_put_confirmations
        confirm_count = reversal_put_confirmations
    else:
        # Preserva a direção consensual como candidato de menor confiança
        # quando não há setup completo de fluxo ou reversão.
        if direction in ("CALL", "PUT"):
            signal_mode = "FLOW_CONTEXT"
            confirm_count = (
                flow_call_confirmations if direction == "CALL"
                else flow_put_confirmations
            )
        else:
            direction = "NEUTRO"
            confirm_count = 0

    # RSI e KDJ são evidências de apoio: divergências reduzem confiança,
    # mas não anulam automaticamente uma leitura favorável do mercado.
    last_candle_direction = (
        "CALL"
        if last_close > last_open
        else "PUT"
        if last_close < last_open
        else "NEUTRO"
    )
    absorption_conflict = (
        diagnostics["absorption_detected"]
        and direction != "NEUTRO"
        and last_candle_direction not in ("NEUTRO", direction)
    )

    structure_bonus, _private_structure_tag = _hidden_structure_confluence(
        df, direction, atr_value
    )
    brain_score = 0
    if direction != "NEUTRO":
        brain_score = 30 + min(20, flow_strength // 3) + min(20, confirm_count * 4)
        rsi_aligned = (
            (direction == "CALL" and rsi_rising)
            or (direction == "PUT" and rsi_falling)
        )
        kdj_aligned = (
            (direction == "CALL" and (j_rising or kdj_call_trigger))
            or (direction == "PUT" and (j_falling or kdj_put_trigger))
        )
        brain_score += 4 if rsi_aligned else -2
        brain_score += 4 if kdj_aligned else -2
        if (direction == "CALL" and exhaustion_overbought) or (
            direction == "PUT" and exhaustion_oversold
        ):
            brain_score -= 5

        if volatility_too_low:
            brain_score -= 3
        if volatility_spike:
            brain_score -= 5

        # Corpo e sombras do candle entram como evidência direcional.
        candle_balance = (
            diagnostics["buyer_strength_score"] - diagnostics["seller_strength_score"]
        ) * (1 if direction == "CALL" else -1)
        if candle_balance >= 15:
            brain_score += min(7, max(1, int(candle_balance / 10)))
        elif candle_balance <= -15:
            brain_score -= min(7, max(1, int(abs(candle_balance) / 10)))

        # Confirmações adicionais aumentam a nota sem mínimo obrigatório.
        brain_score += min(6, max(0, confirm_count * 2))
        brain_score += structure_bonus
        if market_structure["direction"] == direction:
            brain_score += 5
        elif market_structure["direction"] in ("CALL", "PUT"):
            brain_score -= 5
        if pullback_data["detected"] and pullback_data["direction"] == direction:
            brain_score += 4
        brain_score -= 15 if absorption_conflict else 0
        brain_score -= 10 if diagnostics["absorption_detected"] else 0
        if signal_mode == "MEAN_REVERSION":
            brain_score += 3
        brain_score = max(0, min(97, brain_score))

    entry_filter_reasons = []
    entry_context_warnings = []
    if entry_conflict:
        entry_context_warnings.append("CONFLITO_FLUXO_REVERSAO_PONTUADO")
    if direction != "NEUTRO":
        if not rsi_aligned:
            entry_context_warnings.append("RSI_DIVERGENTE_PONTUA_MENOS")
        if not kdj_aligned:
            entry_context_warnings.append("KDJ_DIVERGENTE_PONTUA_MENOS")
        if (direction == "CALL" and exhaustion_overbought) or (
            direction == "PUT" and exhaustion_oversold
        ):
            entry_context_warnings.append("REGIAO_EXTREMA_EXIGE_CAUTELA")
        if market_structure["direction"] not in ("NEUTRO", direction):
            entry_context_warnings.append("ESTRUTURA_CONTRARIA")
        if market_structure["direction"] == direction:
            entry_context_warnings.append("ESTRUTURA_ALINHADA")
        if pullback_data["detected"] and pullback_data["direction"] == direction:
            entry_context_warnings.append("PULLBACK_CONFIRMADO")
    if direction == "NEUTRO":
        entry_filter_reasons.append("DIRECAO_NAO_CONFIRMADA")
    else:
        direction_sign = 1.0 if direction == "CALL" else -1.0

        if confirm_count < 2:
            entry_context_warnings.append("POUCAS_CONFIRMACOES_PONTUAM_MENOS")
        if volatility_too_low:
            entry_context_warnings.append("VOLATILIDADE_BAIXA_PONTUADA")
        if volatility_spike:
            entry_context_warnings.append("PICO_DE_VOLATILIDADE_PONTUADO")
        if signal_mode == "MEAN_REVERSION":
            if trend_direction != direction:
                entry_context_warnings.append("REVERSAO_CONTRA_TENDENCIA")
            if ema50_direction != direction:
                entry_context_warnings.append("EMA50_DIVERGENTE_SEM_BLOQUEIO")
            if flow * direction_sign <= -0.35:
                brain_score -= 8
                entry_context_warnings.append("FLUXO_CONTRARIO_A_REVERSAO_PENALIZADO")
        else:
            if trend_direction != direction:
                brain_score -= 8
                entry_context_warnings.append("TENDENCIA_DIVERGENTE_PENALIZADA")
            if ema50_direction != direction:
                entry_context_warnings.append("EMA50_DIVERGENTE_SEM_BLOQUEIO")
            aligned_flow_pressure = flow * direction_sign
            if aligned_flow_pressure <= -0.20:
                brain_score -= 10
                entry_context_warnings.append("FLUXO_CONTRARIO_PENALIZADO")
            elif flow_direction != direction:
                brain_score -= 3
                entry_context_warnings.append("FLUXO_SEM_MAIORIA_DIRECIONAL")

        brain_score = max(0, min(97, brain_score))

    advanced_structure = _advanced_structure_v5(df, atr_value)

    candidate_direction = direction
    final_confirmation_status = "NO_CANDIDATE"
    final_confirmation_reason = "SEM_DIRECAO_DE_ENTRADA"
    opposing_force_detected = False

    if direction in ("CALL", "PUT"):
        opposite_direction = "PUT" if direction == "CALL" else "CALL"
        aligned_strength = (
            diagnostics["buyer_strength_score"]
            if direction == "CALL"
            else diagnostics["seller_strength_score"]
        )
        opposing_strength = (
            diagnostics["seller_strength_score"]
            if direction == "CALL"
            else diagnostics["buyer_strength_score"]
        )
        candle_body_ratio = float(diagnostics["candle_body_ratio"])
        candle_strength_direction = diagnostics["candle_strength_direction"]

        opposing_force_detected = bool(
            candle_strength_direction == opposite_direction
            and opposing_strength >= 35
            and opposing_strength >= aligned_strength + 10
            and candle_body_ratio >= 0.20
        )

        final_confirmation_passed = not opposing_force_detected
        final_confirmation_status = (
            "APPROVED" if final_confirmation_passed else "PENDING_OPPOSING_FORCE"
        )
        final_confirmation_reason = (
            "SEM_FORCA_CONTRARIA_RELEVANTE"
            if final_confirmation_passed
            else "FORCA_CONTRARIA_RELEVANTE_AGUARDANDO_CONFIRMACAO"
        )
        if opposing_force_detected:
            entry_context_warnings.append("FORCA_CONTRARIA_RELEVANTE")
    else:
        final_confirmation_passed = False

    final_entry_filter_passed = bool(
        direction in ("CALL", "PUT")
        and final_confirmation_passed
        and not entry_filter_reasons
    )

    confidence = int(brain_score) if direction != "NEUTRO" else 0

    indicators = {
        "strategy_version": "V6_SOFT_STRENGTH_SCORING",
        "price_action_pattern": advanced_structure["price_action_pattern"],
        "price_action_direction": advanced_structure["price_action_direction"],
        "bos_choch": advanced_structure["bos_choch"],
        "smc_structure_direction": advanced_structure["smc_structure_direction"],
        "liquidity_sweep": advanced_structure["liquidity_sweep"],
        "liquidity_sweep_direction": advanced_structure[
            "liquidity_sweep_direction"
        ],
        "liquidity_sweep_level": round(
            float(advanced_structure["sweep_level"]), 8
        ),
        "order_block": advanced_structure["order_block"],
        "order_block_direction": advanced_structure["order_block_direction"],
        "order_block_low": round(
            float(advanced_structure["order_block_low"]), 8
        ),
        "order_block_high": round(
            float(advanced_structure["order_block_high"]), 8
        ),
        "fvg": advanced_structure["fvg"],
        "fvg_direction": advanced_structure["fvg_direction"],
        "fvg_low": round(float(advanced_structure["fvg_low"]), 8),
        "fvg_high": round(float(advanced_structure["fvg_high"]), 8),
        "smc_score_call": int(advanced_structure["smc_score_call"]),
        "smc_score_put": int(advanced_structure["smc_score_put"]),
        "smc_score": int(advanced_structure["smc_score"]),
        "smc_confluence": advanced_structure["smc_confluence"],
        "flow_direction": flow_direction,
        "flow_pressure": round(flow, 3),
        "flow_strength": flow_strength,
        "flow_source": "ESTIMADO_OHLCV",
        "flow_volume_available": bool(flow_data["volume_available"]),
        "flow_active_vote_count": int(flow_data["active_vote_count"]),
        "market_flow": round(flow_data["market_flow"], 3),
        "candle_flow": round(flow_data["candle_flow"], 3),
        "candle_body_flow": round(flow_data["candle_body_flow"], 3),
        "candle_wick_flow": round(flow_data["candle_wick_flow"], 3),
        "candle_volume_flow": round(flow_data["candle_volume_flow"], 3),
        "market_volume_flow": round(flow_data["market_volume_flow"], 3),
        "flow_bullish_votes": int(flow_data["bullish_votes"]),
        "flow_bearish_votes": int(flow_data["bearish_votes"]),
        "direction_atr": round(atr_value, 8),
        "volatility_too_low": volatility_too_low,
        "volatility_spike": volatility_spike,
        "entry_filter_passed": final_entry_filter_passed,
        "candidate_direction": candidate_direction,
        "final_entry_confirmation": final_confirmation_status,
        "final_entry_confirmation_passed": bool(final_confirmation_passed),
        "final_entry_confirmation_reason": final_confirmation_reason,
        "opposing_force_detected": bool(opposing_force_detected),
        "entry_filter_reasons": entry_filter_reasons,
        "entry_context_warnings": entry_context_warnings,
        "ema_spread_atr": round(ema_spread_atr, 3),
        "ema_gap_signed_atr": round(ema_gap_signed_atr, 4),
        "ema_gap_expansion_atr": round(ema_gap_expansion_atr, 4),
        "ema_gap_expanding": bool(ema_gap_expansion_atr > 0.015),
        "candle_directional_balance": int(
            diagnostics["buyer_strength_score"] - diagnostics["seller_strength_score"]
        ),
        "strength_inputs_are_soft_scores": True,
        "ema_slope_atr": round(ema_slope_atr, 3),
        "ema9": round(ma9_value, 6),
        "ema21": round(ma21_value, 6),
        "ema50": round(ma50_value, 6),
        "ema_confirmation": ema_direction,
        "ema_confirmation_role": "DISPLAY_ONLY_NO_TRIGGER_NO_CONFIDENCE",
        "ema_confirmation_passed": bool(
            ma_bull if candidate_direction == "CALL"
            else ma_bear if candidate_direction == "PUT"
            else False
        ),
        "ema50_direction": ema50_direction,
        "ema50_filter": ema50_direction,
        "kdj_k": round(k_now, 2),
        "kdj_d": round(d_now, 2),
        "kdj_j": round(j_now, 2),
        "kdj_j_previous": round(float(j.iloc[ip]), 2),
        "kdj_j_previous_previous": round(float(j.iloc[i - 2]), 2),
        "kdj_k_previous": round(float(k.iloc[ip]), 2),
        "kdj_d_previous": round(float(d.iloc[ip]), 2),
        "kdj_direction": kdj_direction,
        "kdj_call_alignment": bool(kdj_call_alignment),
        "kdj_put_alignment": bool(kdj_put_alignment),
        "kdj_call_exhaustion": bool(kdj_call_exhaustion),
        "kdj_j_turning_up": bool(j_turning_up),
        "kdj_j_turning_down": bool(j_turning_down),
        "kdj_j_direction": "UP" if j_rising else "DOWN" if j_falling else "FLAT",
        "kdj_j_overbought": bool(kdj_overbought),
        "kdj_j_oversold": bool(kdj_oversold),
        "rsi_direction": "UP" if rsi_rising else "DOWN" if rsi_falling else "FLAT",
        "rsi_kdj_call_trigger": bool(entry_call_trigger),
        "rsi_kdj_put_trigger": bool(entry_put_trigger),
        "rsi_kdj_trigger_authorized": bool(entry_call_trigger or entry_put_trigger),
        "rsi_overbought_active": bool(rsi_overbought),
        "rsi_oversold_active": bool(rsi_oversold),
        "exhaustion_overbought": bool(exhaustion_overbought),
        "exhaustion_oversold": bool(exhaustion_oversold),
        "rsi": round(rsi_value, 2),
        "rsi_status": (
            "SOBRECOMPRA"
            if rsi_value >= 80
            else "SOBREVENDA"
            if rsi_value <= 20
            else "COMPRA"
            if rsi_bull
            else "VENDA"
            if rsi_bear
            else "NEUTRO"
        ),
        "rsi_period": 14,
        "rsi_overbought": 80,
        "rsi_oversold": 20,
        "rsi_overbought_range": [80, 100],
        "rsi_oversold_range": [10, 24],
        "entry_confirmations": int(confirm_count),
        "brain_score": int(brain_score),
        "signal_mode": signal_mode if direction != "NEUTRO" else "NONE",
        "flow_call_conditions": flow_call_conditions,
        "flow_put_conditions": flow_put_conditions,
        "flow_call_confirmations": int(flow_call_confirmations),
        "flow_put_confirmations": int(flow_put_confirmations),
        "reversal_call_conditions": reversal_call_conditions,
        "reversal_put_conditions": reversal_put_conditions,
        "reversal_call_confirmations": int(reversal_call_confirmations),
        "reversal_put_confirmations": int(reversal_put_confirmations),
        "reversal_put_required": 5,
        "reversal_call_required": 5,
        "reversal_near_support": bool(near_support),
        "reversal_near_resistance": bool(near_resistance),
        "mean_reversion_direction": mean_reversion_direction,
        "mean_reversion_distance_atr": round(distance_from_ema21_atr, 3),
        "mean_reversion_threshold_atr": 1.0,
        "mean_reversion_confirmations": int(mean_reversion_confirmations),
        "fibonacci_zone": fib_zone,
        "fibonacci_direction": fib_direction,
        "fibonacci_confirmation": bool(fib_confirmation),
        "fibonacci_position": round(fib_position, 4),
        "fibonacci_38_2": round(float(fib_levels.get("38.2", 0.0)), 6),
        "fibonacci_50": round(float(fib_levels.get("50.0", 0.0)), 6),
        "fibonacci_61_8": round(float(fib_levels.get("61.8", 0.0)), 6),
        "fibonacci_tolerance": round(fib_tolerance, 6),
        "fibonacci_lookback": int(fib_window),
        "absorption_source": "ESTIMADO_OHLCV",
        "center_of_gravity": round(cog_value, 4),
        "fast_stochastic": round(fast_stoch_val, 2),
        "slow_stochastic": round(slow_stoch_val, 2),
        **diagnostics,
    }

    return {
        "ready": True,
        "direction": direction,
        "candidate_direction": candidate_direction,
        "confidence": confidence,
        "price": price,
        "indicators": indicators,
    }





def _independent_strategy_modules(df: pd.DataFrame) -> dict:
    """Calcula setups paralelos para descoberta e pontuação; nenhum módulo bloqueia sozinho."""
    neutral = {"direction": "NEUTRO", "active": False}
    modules = {
        "liquidity_sweep_rsi_kdj": dict(neutral),
        "order_block_fvg": dict(neutral),
        "bos": dict(neutral),
        "ema_9_21": dict(neutral),
    }
    if len(df) < 50:
        return modules

    close, high, low, opn = df.close, df.high, df.low, df.open
    rsi_series = rsi(close, 14)
    k_series, d_series, j_series = kdj_custom(high, low, close, period=14, k_period=9, d_period=3)
    ema9_series, ema21_series = ema(close, 9), ema(close, 21)
    atr_series = wilder_atr(high, low, close, 14)
    atr_value = float(atr_series.iloc[-1]) if pd.notna(atr_series.iloc[-1]) else 0.0
    structure = _advanced_structure_v5(df, atr_value)

    rsi_now, rsi_prev = float(rsi_series.iloc[-1]), float(rsi_series.iloc[-2])
    j_now, j_prev = float(j_series.iloc[-1]), float(j_series.iloc[-2])
    k_now, k_prev = float(k_series.iloc[-1]), float(k_series.iloc[-2])
    d_now = float(d_series.iloc[-1])
    rsi_up, rsi_down = rsi_now > rsi_prev, rsi_now < rsi_prev
    j_up, j_down = j_now > j_prev, j_now < j_prev
    call_trigger = bool(rsi_up and j_prev <= k_prev and j_now > k_now)
    put_trigger = bool(rsi_down and j_now < k_now and j_now < d_now)
    recent_rsi = rsi_series.tail(6)
    recent_j = j_series.tail(6)
    call_exhaustion = bool(
        float(recent_rsi.min()) <= 20.0 or float(recent_j.min()) <= 4.0
    )
    put_exhaustion = bool(
        float(recent_rsi.max()) >= 80.0 or float(recent_j.max()) >= 131.0
    )
    sweep_side = structure["liquidity_sweep_direction"]
    reversal_side = "NEUTRO"
    if sweep_side == "CALL" and call_exhaustion and call_trigger:
        reversal_side = "CALL"
    elif sweep_side == "PUT" and put_exhaustion and put_trigger:
        reversal_side = "PUT"
    modules["liquidity_sweep_rsi_kdj"] = {
        "direction": reversal_side, "active": reversal_side != "NEUTRO",
        "liquidity_sweep": structure["liquidity_sweep"],
        "rsi": round(rsi_now, 2),
        "rsi_direction": "UP" if rsi_up else "DOWN" if rsi_down else "FLAT",
        "rsi_exhaustion_call": bool(call_exhaustion),
        "rsi_exhaustion_put": bool(put_exhaustion),
        "kdj_j": round(j_now, 2),
        "kdj_j_previous": round(j_prev, 2),
        "kdj_k_previous": round(k_prev, 2),
        "kdj_d_previous": round(float(d_series.iloc[-2]), 2),
        "j_direction": "UP" if j_up else "DOWN" if j_down else "FLAT",
        "call_cross_above_k": bool(call_trigger),
        "put_below_k_and_d": bool(put_trigger),
    }

    ob_side, fvg_side = structure["order_block_direction"], structure["fvg_direction"]
    ob_low, ob_high = float(structure["order_block_low"]), float(structure["order_block_high"])
    fvg_low, fvg_high = float(structure["fvg_low"]), float(structure["fvg_high"])
    same_side = ob_side == fvg_side and ob_side in ("CALL", "PUT")
    zone_gap = max(0.0, max(ob_low, fvg_low) - min(ob_high, fvg_high))
    zones_near = bool(atr_value > 0 and zone_gap <= atr_value * 0.35)
    retest = bool(same_side and float(low.iloc[-1]) <= max(ob_high, fvg_high)
                  and float(high.iloc[-1]) >= min(ob_low, fvg_low))
    bullish_reaction = float(close.iloc[-1]) > float(opn.iloc[-1])
    bearish_reaction = float(close.iloc[-1]) < float(opn.iloc[-1])
    ob_fvg_side = "NEUTRO"
    if same_side and zones_near and retest:
        if ob_side == "CALL" and bullish_reaction:
            ob_fvg_side = "CALL"
        elif ob_side == "PUT" and bearish_reaction:
            ob_fvg_side = "PUT"
    modules["order_block_fvg"] = {
        "direction": ob_fvg_side, "active": ob_fvg_side != "NEUTRO",
        "order_block": structure["order_block"], "fvg": structure["fvg"],
        "zones_near": zones_near, "retest": retest,
    }

    candle_range = max(float(high.iloc[-1]) - float(low.iloc[-1]), 1e-12)
    body_ratio = abs(float(close.iloc[-1]) - float(opn.iloc[-1])) / candle_range
    bos_side = structure["smc_structure_direction"]
    impulse = bool(atr_value > 0 and candle_range >= atr_value * 1.10 and body_ratio >= 0.55)
    bos_signal = bos_side if impulse and structure["bos_choch"].endswith("_BOS") else "NEUTRO"
    modules["bos"] = {
        "direction": bos_signal, "active": bos_signal != "NEUTRO",
        "structure": structure["bos_choch"], "impulse": impulse,
        "body_ratio": round(body_ratio, 3),
    }

    e9_now, e21_now = float(ema9_series.iloc[-1]), float(ema21_series.iloc[-1])
    e9_prev, e21_prev = float(ema9_series.iloc[-2]), float(ema21_series.iloc[-2])
    ema_side = "CALL" if (
        e9_now > e21_now and e9_now > e9_prev and e21_now >= e21_prev
    ) else "PUT" if (
        e9_now < e21_now and e9_now < e9_prev and e21_now <= e21_prev
    ) else "NEUTRO"
    modules["ema_9_21"] = {
        "direction": ema_side, "active": ema_side != "NEUTRO",
        "ema9": round(e9_now, 8), "ema21": round(e21_now, 8),
        "alignment": "9>21" if ema_side == "CALL" else "9<21" if ema_side == "PUT" else "MIXED",
    }

    return modules


def _analyze_candles_legacy(candles: list[dict]) -> dict:
    """Motor legado preservado + cinco estratégias independentes em observação."""
    result = _analyze_legacy_filters(candles)
    if not result.get("ready"):
        return result

    df = pd.DataFrame(candles).copy()
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "volume" not in df:
        df["volume"] = 0.0
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0).clip(lower=0.0)
    df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    valid = (df.high >= df[["open", "close", "low"]].max(axis=1)) & (
        df.low <= df[["open", "close", "high"]].min(axis=1)
    )
    df = df.loc[valid].reset_index(drop=True)

    # Séries necessárias aos diagnósticos RSI/KDJ exibidos abaixo.
    # Eram referenciadas sem inicialização neste escopo, causando NameError: rsi14.
    rsi14 = rsi(df.close, 14)
    k, d, j = kdj_custom(df.high, df.low, df.close, period=14, k_period=9, d_period=3)

    modules = _independent_strategy_modules(df)
    active = [name for name, data in modules.items() if data.get("active")]
    indicators = dict(result.get("indicators") or {})
    indicators.update({
        "rsi_recent_values": [round(float(x), 4) for x in rsi14.tail(12).tolist()],
        "kdj_k_recent_values": [round(float(x), 4) for x in k.tail(12).tolist()],
        "kdj_j_recent_values": [round(float(x), 4) for x in j.tail(12).tolist()],
        "strategy_version": "V9_FLEXIBLE_MARKET_CONTEXT",
        "primary_strategy": "PARALLEL_INDEPENDENT_STRATEGIES",
        "strategy_modules": modules,
        "strategy_modules_mode": "ADVISORY_FILTERS",
        "strategy_modules_auto_connected": True,
        "strategy_modules_active": active,
        "strategy_modules_active_count": len(active),
        "strategy_modules_call_count": sum(modules[name]["direction"] == "CALL" for name in active),
        "strategy_modules_put_count": sum(modules[name]["direction"] == "PUT" for name in active),
        "rsi_exhaustion_upper": 80,
        "rsi_exhaustion_lower": 9,
        "kdj_direction_source": "J_SLOPE",
        "entry_requires_rsi_j_alignment": True,
        "exhaustion_requires_directional_turn": True,
        "kdj_k_period": 9,
        "kdj_k_smoothing": 9,
        "kdj_d_period": 3,
        "kdj_j_multiplier": 3,
        "kdj_overbought": 131,
        "kdj_oversold": 4,
    })
    # Camada auxiliar de precisão: apenas pontua convergências; não bloqueia nem
    # altera direção, confiança ou critérios de entrada da estratégia principal.
    candidate = result.get("candidate_direction") or result.get("direction") or "NEUTRO"
    rsi_dir = indicators.get("rsi_direction", "FLAT")
    j_dir = indicators.get("kdj_j_direction", "FLAT")
    ema_dir = indicators.get("ema_confirmation", indicators.get("ema50_direction", "NEUTRO"))

    if candidate in ("CALL", "PUT"):
        expected_rsi = "UP" if candidate == "CALL" else "DOWN"
        expected_j = expected_rsi
        rsi_aux = 100.0 if rsi_dir == expected_rsi else 50.0 if rsi_dir == "FLAT" else 0.0

        kdj_trigger_key = "rsi_kdj_call_trigger" if candidate == "CALL" else "rsi_kdj_put_trigger"
        kdj_aux = (
            100.0 if indicators.get(kdj_trigger_key, False)
            else 75.0 if j_dir == expected_j
            else 50.0 if j_dir == "FLAT"
            else 0.0
        )

        ema_aux = 100.0 if ema_dir == candidate else 50.0 if ema_dir == "NEUTRO" else 0.0
        candle_key = "buyer_strength_score" if candidate == "CALL" else "seller_strength_score"
        candle_aux = float(np.clip(indicators.get(candle_key, 50), 0, 100))

        precision_score = (
            0.35 * rsi_aux
            + 0.40 * kdj_aux
            + 0.15 * ema_aux
            + 0.10 * candle_aux
        )
        precision_status = (
            "CONVERGENCIA_FORTE" if precision_score >= 75
            else "CONVERGENCIA_MODERADA" if precision_score >= 55
            else "CONVERGENCIA_FRACA"
        )
    else:
        rsi_aux = kdj_aux = ema_aux = candle_aux = precision_score = 0.0
        precision_status = "SEM_DIRECAO_CANDIDATA"

    indicators.update({
        "trigger_precision_enabled": True,
        "trigger_precision_mode": "AUXILIAR_NAO_BLOQUEANTE",
        "trigger_precision_score": round(float(precision_score), 1),
        "trigger_precision_status": precision_status,
        "trigger_precision_weights": {
            "rsi": 0.40, "kdj": 0.40, "moving_averages": 0.0, "candle_strength": 0.20
        },
        "trigger_precision_components": {
            "rsi": round(float(rsi_aux), 1),
            "kdj": round(float(kdj_aux), 1),
            "moving_averages": 0.0,
            "candle_strength": round(float(candle_aux), 1),
        },
        "trigger_precision_affects_direction": False,
        "trigger_precision_affects_confidence": False,
        "trigger_precision_blocks_entry": False,
    })

    result["indicators"] = indicators
    return result



def _rsi_kdj_flow_gate(indicators: dict) -> dict:
    """Gatilho obrigatório RSI/KDJ com confirmação de vela e fluxo.

    Quando a IQ Option não fornece volume, usa fluxo estimado exclusivamente
    pelos preços/OHLC. Esse fallback nunca é rotulado como volume real.
    """
    rsi_value = float(indicators.get("rsi", 50.0) or 50.0)
    j = float(indicators.get("kdj_j", 50.0) or 50.0)
    k = float(indicators.get("kdj_k", 50.0) or 50.0)
    d = float(indicators.get("kdj_d", 50.0) or 50.0)
    j_prev = float(indicators.get("kdj_j_previous", j) or j)
    k_prev = float(indicators.get("kdj_k_previous", k) or k)
    d_prev = float(indicators.get("kdj_d_previous", d) or d)

    # RSI: acima de 41 habilita compra; abaixo de 41 habilita venda.
    # KDJ: compra quando J e K estão acima de D; venda quando D e K
    # estão acima de J. Cruzamentos isolados não substituem esse alinhamento.
    rsi_call = rsi_value > 41.0
    rsi_put = rsi_value < 41.0
    kdj_call = j > d and k > d
    kdj_put = d > j and k > j
    j_below_both = d > j and k > j
    j_above_both = j > d and k > d
    j_crossed_down = (j_prev >= d_prev and j < d) or (k_prev <= d_prev and k > d)
    j_crossed_up = (j_prev <= d_prev and j > d) or (k_prev <= d_prev and k > d)

    candidate = (
        "CALL" if rsi_call and kdj_call else
        "PUT" if rsi_put and kdj_put else
        "NEUTRO"
    )

    if candidate == "NEUTRO":
        if 41.0 <= rsi_value <= 51.0:
            reason = "AGUARDANDO_RSI_SAIR_DA_FAIXA_41_51"
        elif rsi_put and not kdj_put:
            reason = "AGUARDANDO_KDJ_CONFIRMAR_VENDA"
        elif rsi_call and not kdj_call:
            reason = "AGUARDANDO_KDJ_CONFIRMAR_COMPRA"
        else:
            reason = "AGUARDANDO_ALINHAMENTO_RSI_KDJ"
        return {
            "passed": False, "direction": "NEUTRO",
            "reason": reason,
            "rsi": round(rsi_value, 2),
            "rsi_call_threshold": 41.0,
            "rsi_put_threshold": 41.0,
            "rsi_confirmed_call": rsi_call,
            "rsi_confirmed_put": rsi_put,
            "kdj_j_and_k_above_d": bool(kdj_call),
            "kdj_d_and_k_above_j": bool(kdj_put),
            "kdj_j_and_k_above_d": bool(kdj_call),
        "kdj_d_and_k_above_j": bool(kdj_put),
        "kdj_j_above_k_d": bool(j_above_both),
            "kdj_j_below_k_d": bool(j_below_both),
            "kdj_j_crossed_up": bool(j_crossed_up),
            "kdj_j_crossed_down": bool(j_crossed_down),
            "candle_strength_passed": False,
            "volume_passed": False,
            "flow_source": "NOT_EVALUATED",
        }

    aligned_key = "buyer_strength_score" if candidate == "CALL" else "seller_strength_score"
    opposing_key = "seller_strength_score" if candidate == "CALL" else "buyer_strength_score"
    aligned_strength = float(indicators.get(aligned_key, 0.0) or 0.0)
    opposing_strength = float(indicators.get(opposing_key, 0.0) or 0.0)
    candle_direction = str(indicators.get("candle_strength_direction", "NEUTRO")).upper()

    # Mantém força da vela como confirmação, mas evita que o rótulo
    # NEUTRO de uma única vela bloqueie uma pressão direcional consistente.
    candle_body_flow = float(indicators.get("candle_body_flow", 0.0) or 0.0)
    directional_body_flow = (1.0 if candidate == "CALL" else -1.0) * candle_body_flow
    candle_passed = bool(
        aligned_strength >= 25
        and opposing_strength < aligned_strength + 15
        and (
            candle_direction == candidate
            or aligned_strength >= opposing_strength + 5
            or directional_body_flow >= 0.08
        )
    )

    volume_available = bool(indicators.get("flow_volume_available", False))
    sign = 1.0 if candidate == "CALL" else -1.0
    market_volume = float(indicators.get("market_volume_flow", 0.0) or 0.0)
    candle_volume = float(indicators.get("candle_volume_flow", 0.0) or 0.0)
    market_estimate = float(indicators.get("market_flow", 0.0) or 0.0)
    candle_estimate = float(indicators.get("candle_flow", 0.0) or 0.0)

    if volume_available:
        flow_source = "REAL_VOLUME"
        flow_passed = bool(
            max(sign * market_volume, sign * candle_volume) >= 0.05
        )
        estimated_flow_passed = False
    else:
        # Fallback OHLC: as duas leituras independentes de preço precisam
        # apontar para a direção do gatilho; não se apresenta isso como volume.
        flow_source = "OHLC_ESTIMATED"
        estimated_flow_passed = bool(
            sign * market_estimate >= 0.05
            and sign * candle_estimate >= 0.05
        )
        flow_passed = estimated_flow_passed

    passed = candle_passed and flow_passed
    reason = (
        "RSI_KDJ_VELA_VOLUME_REAL_CONFIRMADOS" if passed and volume_available else
        "RSI_KDJ_VELA_FLUXO_ESTIMADO_CONFIRMADOS" if passed else
        "AGUARDANDO_FORCA_DA_VELA" if not candle_passed else
        "AGUARDANDO_VOLUME_DIRECIONAL" if volume_available else
        "AGUARDANDO_FLUXO_OHLC_DIRECIONAL"
    )
    return {
        "passed": passed,
        "direction": candidate if passed else "NEUTRO",
        "candidate_direction": candidate,
        "reason": reason,
        "rsi": round(rsi_value, 2),
        "rsi_call_threshold": 41.0,
        "rsi_put_threshold": 41.0,
        "rsi_confirmed_call": rsi_call,
        "rsi_confirmed_put": rsi_put,
        "kdj_j_above_k_d": bool(j_above_both),
        "kdj_j_below_k_d": bool(j_below_both),
        "kdj_j_crossed_up": bool(j_crossed_up),
        "kdj_j_crossed_down": bool(j_crossed_down),
        "candle_strength_passed": candle_passed,
        "candle_strength_direction": candle_direction,
        "aligned_candle_strength": round(aligned_strength, 1),
        "opposing_candle_strength": round(opposing_strength, 1),
        "volume_passed": flow_passed,
        "flow_passed": flow_passed,
        "volume_available": volume_available,
        "flow_source": flow_source,
        "estimated_flow_passed": estimated_flow_passed,
        "market_volume_flow": round(market_volume, 3),
        "candle_volume_flow": round(candle_volume, 3),
        "market_flow": round(market_estimate, 3),
        "candle_flow": round(candle_estimate, 3),
    }


def _price_action_primary_gate(indicators: dict, config: dict | None = None) -> dict:
    config = config or {}
    """Gatilho RSI/KDJ por cruzamento, exaustão e confirmação conjunta de candle/fluxo."""
    rsi_value = float(indicators.get("rsi", 50.0) or 50.0)
    rsi_direction = str(indicators.get("rsi_direction", "FLAT")).upper()
    rsi_previous = float(indicators.get("rsi_previous", rsi_value) or rsi_value)
    rsi_previous_previous = float(indicators.get("rsi_previous_previous", rsi_previous) or rsi_previous)
    rsi_was_rising = rsi_previous > rsi_previous_previous
    rsi_was_falling = rsi_previous < rsi_previous_previous

    k = float(indicators.get("kdj_k", 50.0) or 50.0)
    d = float(indicators.get("kdj_d", 50.0) or 50.0)
    j = float(indicators.get("kdj_j", 50.0) or 50.0)
    j_prev = float(indicators.get("kdj_j_previous", j) or j)
    j_prev2 = float(indicators.get("kdj_j_previous_previous", j_prev) or j_prev)
    j_prev3 = float(indicators.get("kdj_j_previous_previous_previous", j_prev2) or j_prev2)

    j_cross_up = j_prev <= float(indicators.get("kdj_k_previous", k) or k) and j > k
    j_cross_down = j_prev >= float(indicators.get("kdj_k_previous", k) or k) and j < k
    j_above_both = j > k and j > d
    j_below_both = j < k and j < d
    j_turning_up_previous = j_prev > j_prev2 and j_prev2 <= j_prev3
    j_turning_down_previous = j_prev < j_prev2 and j_prev2 >= j_prev3

    # A estratégia não usa tendência nem reversão central por RSI>50/<50.
    # A confirmação é feita pelo cruzamento J/K, força do candle e fluxo.
    candle_direction = str(indicators.get("candle_strength_direction", "NEUTRO")).upper()
    buyer_strength = float(indicators.get("buyer_strength_score", 0.0) or 0.0)
    seller_strength = float(indicators.get("seller_strength_score", 0.0) or 0.0)
    candle_call_confirmed = candle_direction == "CALL" and buyer_strength >= seller_strength + 12
    candle_put_confirmed = candle_direction == "PUT" and seller_strength >= buyer_strength + 12
    central_reversal_call = False
    central_reversal_put = False

    # Exaustão permanece ativa por até 12 velas após atingir os limites configurados de RSI/KDJ.
    # A entrada só dispara quando RSI vira e J cruza K na direção contrária.
    rsi_high = float(config.get("rsi_high", 70))
    rsi_low = float(config.get("rsi_low", 30))
    j_high = float(config.get("j_high", 100))
    j_low = float(config.get("j_low", 0))
    k_high = float(config.get("k_high", 80))
    k_low = float(config.get("k_low", 20))
    rsi_history = list(indicators.get("rsi_recent_values") or [rsi_value])
    k_history = list(indicators.get("kdj_k_recent_values") or [k])
    j_history = list(indicators.get("kdj_j_recent_values") or [j])

    def latest_extreme_age(values, predicate):
        positions = [idx for idx, value in enumerate(values) if value is not None and predicate(float(value))]
        return len(values) - 1 - positions[-1] if positions else -1

    overbought_ages = [
        latest_extreme_age(rsi_history, lambda value: value >= rsi_high),
        latest_extreme_age(k_history, lambda value: value >= k_high),
        latest_extreme_age(j_history, lambda value: value >= j_high),
    ]
    oversold_ages = [
        latest_extreme_age(rsi_history, lambda value: value <= rsi_low),
        latest_extreme_age(k_history, lambda value: value <= k_low),
        latest_extreme_age(j_history, lambda value: value <= j_low),
    ]
    overbought_age = min((age for age in overbought_ages if age >= 0), default=-1)
    oversold_age = min((age for age in oversold_ages if age >= 0), default=-1)
    overbought_exhaustion = 0 <= overbought_age < 12
    oversold_exhaustion = 0 <= oversold_age < 12
    exhaustion_put = bool(
        overbought_exhaustion and 0 <= overbought_age < 12
        and rsi_direction == "DOWN" and j_cross_down
    )
    exhaustion_call = bool(
        oversold_exhaustion and 0 <= oversold_age < 12
        and rsi_direction == "UP" and j_cross_up
    )

    # O gatilho direcional é o cruzamento J/K acompanhado da inclinação do RSI.
    # Exaustão só define o contexto de reversão; não dispara entrada sozinha.
    directional_call = bool(rsi_direction == "UP" and j_cross_up)
    directional_put = bool(rsi_direction == "DOWN" and j_cross_down)
    reversal_call_wait = False
    reversal_put_wait = False

    selected = (
        "PUT" if exhaustion_put else
        "CALL" if exhaustion_call else
        "CALL" if directional_call else
        "PUT" if directional_put else
        "NEUTRO"
    )
    mode = (
        "RSI_KDJ_EXHAUSTION_PUT" if exhaustion_put else
        "RSI_KDJ_EXHAUSTION_CALL" if exhaustion_call else
        "RSI_KDJ_CROSS_UP" if directional_call else
        "RSI_KDJ_CROSS_DOWN" if directional_put else
        "WAITING_RSI_KDJ_CROSS"
    )

    # A confirmação exige força do candle E fluxo estimado/real alinhados ao sinal.
    market_flow = float(indicators.get("market_flow", 0.0) or 0.0)
    candle_flow = float(indicators.get("candle_flow", 0.0) or 0.0)
    sign = 1.0 if selected == "CALL" else -1.0 if selected == "PUT" else 0.0
    flow_alignment = sign * (0.5 * market_flow + 0.5 * candle_flow) if sign else 0.0
    candle_alignment = sign * (buyer_strength - seller_strength) if sign else 0.0
    candle_confirmation = bool(
        selected != "NEUTRO" and candle_direction == selected and candle_alignment >= 12
    )
    flow_confirmation = bool(selected != "NEUTRO" and flow_alignment >= 0.05)
    strong_opposing_flow = bool(selected != "NEUTRO" and flow_alignment <= -0.12)
    passed = bool(
        selected in {"CALL", "PUT"} and candle_confirmation
        and flow_confirmation and not strong_opposing_flow
    )
    direction = selected if passed else "NEUTRO"

    # Força da vela e fluxo são confirmações obrigatórias junto ao cruzamento RSI+KDJ.
    directional_sign = 1.0 if selected == "CALL" else -1.0 if selected == "PUT" else 0.0
    candle_strength_balance = buyer_strength - seller_strength
    aligned_candle_strength = (
        candle_strength_balance * directional_sign
        if selected != "NEUTRO" else 0.0
    )
    candle_reference_confirmed = bool(
        selected != "NEUTRO"
        and candle_direction == selected
        and aligned_candle_strength >= 15
    )
    volume_available = bool(indicators.get("flow_volume_available", False))
    market_volume_flow = float(indicators.get("market_volume_flow", 0.0) or 0.0)
    candle_volume_flow = float(indicators.get("candle_volume_flow", 0.0) or 0.0)
    market_flow_reference = float(indicators.get("market_flow", 0.0) or 0.0)
    candle_flow_reference = float(indicators.get("candle_flow", 0.0) or 0.0)
    directional_volume_pressure = (
        max(directional_sign * market_volume_flow, directional_sign * candle_volume_flow)
        if volume_available and selected != "NEUTRO"
        else max(directional_sign * market_flow_reference, directional_sign * candle_flow_reference)
        if selected != "NEUTRO" else 0.0
    )
    volume_reference_confirmed = bool(
        selected != "NEUTRO" and directional_volume_pressure >= 0.05
    )
    volume_reference_source = "REAL_VOLUME" if volume_available else "OHLC_ESTIMATED"

    reason = (
        "RSI_KDJ_EXHAUSTION_CROSS_CANDLE_FLOW_CONFIRMED" if passed and (exhaustion_put or exhaustion_call) else
        "RSI_KDJ_CROSS_CANDLE_FLOW_CONFIRMED" if passed and (directional_call or directional_put) else
        "BLOCKED_BY_OPPOSING_FLOW" if strong_opposing_flow else
        "WAITING_CANDLE_STRENGTH_CONFIRMATION" if selected != "NEUTRO" and not candle_confirmation else
        "WAITING_FLOW_CONFIRMATION" if selected != "NEUTRO" and not flow_confirmation else
        "WAITING_RSI_KDJ_CROSS"
    )

    call_score = 4.0 if direction == "CALL" else 0.0
    put_score = 4.0 if direction == "PUT" else 0.0
    confirmations = 2 if passed else 0
    return {
        "passed": passed, "direction": direction,
        "candidate_direction": selected, "trigger_mode": mode,
        "primary_rsi_kdj_aligned": selected != "NEUTRO",
        "fallback_used": False, "fallback_score": 4.0 if selected != "NEUTRO" else 0.0,
        "fallback_confirmations": confirmations, "fallback_context_count": 0,
        "reason": reason, "primary_basis": "RSI14_KDJ1493_INTEGRATED_RULES",
        "flow_passed": bool(passed and not strong_opposing_flow),
        "volume_passed": bool(volume_reference_confirmed),
        "volume_available": volume_available,
        "volume_source": volume_reference_source,
        "candle_reference_confirmed": candle_reference_confirmed,
        "candle_strength_balance": round(aligned_candle_strength, 2),
        "volume_reference_confirmed": volume_reference_confirmed,
        "directional_volume_pressure": round(directional_volume_pressure, 3),
        "candle_volume_role": "CONFIRMATION_REFERENCE_NOT_PRIMARY_TRIGGER",
        "trend_direction": indicators.get("trend_direction", "NEUTRO"),
        "flow_direction": indicators.get("flow_direction", "NEUTRO"),
        "previous_candle_direction": indicators.get("previous_candle_direction", "NEUTRO"),
        "previous_candle_strength": float(indicators.get("previous_candle_strength", 0.0) or 0.0),
        "previous_candle_passed": bool(passed),
        "pullback_detected": bool(indicators.get("pullback_detected", False)),
        "pullback_direction": indicators.get("pullback_direction", "NEUTRO"),
        "near_support": bool(indicators.get("near_support", False)),
        "near_resistance": bool(indicators.get("near_resistance", False)),
        "price_action_direction": indicators.get("price_action_direction", "NEUTRO"),
        "market_structure_direction": indicators.get("market_structure_direction", "NEUTRO"),
        "structure_confirmation": False,
        "rsi_kdj_confirmation": passed,
        "rsi_overbought_exhaustion": overbought_exhaustion,
        "rsi_oversold_exhaustion": oversold_exhaustion,
        "exhaustion_priority": "REVERSAL_SELL_PRIORITY" if overbought_exhaustion else "REVERSAL_BUY_PRIORITY" if oversold_exhaustion else "NORMAL",
        "exhaustion_reversal_confirmed": bool(exhaustion_put or exhaustion_call),
        "central_reversal_waiting_one_candle": False,
        "central_reversal_candle_confirmed": False,
        "candle_confirmation_passed": candle_confirmation,
        "flow_confirmation_passed": flow_confirmation,
        "flow_alignment": round(flow_alignment, 3),
        "candle_alignment": round(candle_alignment, 1),
        "rsi_kdj_cross_passed": bool(selected != "NEUTRO" and (j_cross_up if selected == "CALL" else j_cross_down)),
        "rsi_slope_passed": bool(selected != "NEUTRO" and rsi_direction == ("UP" if selected == "CALL" else "DOWN")),
        "rsi": round(rsi_value, 2), "kdj_k": round(k, 2), "kdj_d": round(d, 2), "kdj_j": round(j, 2),
        "kdj_j_crossed_up": bool(j_cross_up), "kdj_j_crossed_down": bool(j_cross_down),
        "kdj_j_above_k_d": bool(j_above_both), "kdj_j_below_k_d": bool(j_below_both),
        "ema_role": "CONTEXT_ONLY_NOT_A_TRIGGER",
        "directional_scores": {"CALL": call_score, "PUT": put_score},
        "directional_confirmations": {"CALL": confirmations if direction == "CALL" else 0, "PUT": confirmations if direction == "PUT" else 0},
        "directional_evidence": {
            "CALL": ["RSI_KDJ_EXHAUSTION" if exhaustion_call else "RSI_UP_J_CROSS"],
            "PUT": ["RSI_KDJ_EXHAUSTION" if exhaustion_put else "RSI_DOWN_J_CROSS"],
        },
        "score_margin": 4.0 if passed else 0.0, "context_count": confirmations,
        "minimum_score": 2.75, "minimum_confirmations": 2,
        "indicator_priority": ["RSI14_SLOPE", "KDJ_J_K_CROSS", "CANDLE_STRENGTH", "FLOW_ALIGNMENT", "EXHAUSTION_CONTEXT"],
    }


def _simultaneous_fusion(indicators: dict, config: dict | None = None) -> dict:
    """Confluência B3 Signal Pro adaptada: contexto + gatilho; sem duplicar indicadores."""
    config = config or {}

    def sign_direction(value: object) -> float:
        direction = str(value or "NEUTRO").upper()
        return 1.0 if direction == "CALL" else -1.0 if direction == "PUT" else 0.0

    def mean_available(values: list[float]) -> float:
        usable = [float(v) for v in values if np.isfinite(v)]
        return float(np.mean(usable)) if usable else 0.0

    bos_name = str(indicators.get("bos_choch", "")).upper()
    bos_component = (
        1.0 if "BULLISH" in bos_name else
        -1.0 if "BEARISH" in bos_name else 0.0
    )
    # Estrutura usa apenas swing structure + BOS/CHoCH.
    # SMC agregado e price_action_direction ficam fora para não contar novamente
    # liquidez/OB/FVG nem a força do candle, já avaliados em grupos próprios.
    structure = mean_available([
        sign_direction(indicators.get("market_structure_direction")),
        bos_component,
    ])
    liquidity = mean_available([
        sign_direction(indicators.get("liquidity_sweep_direction")),
        sign_direction(indicators.get("order_block_direction")),
        sign_direction(indicators.get("fvg_direction")),
    ])
    pullback_values = []
    if indicators.get("pullback_detected"):
        pullback_values.append(sign_direction(indicators.get("pullback_direction")))
    if indicators.get("fibonacci_confirmation"):
        pullback_values.append(sign_direction(indicators.get("fibonacci_direction")))
    mean_reversion = sign_direction(indicators.get("mean_reversion_direction"))
    if mean_reversion:
        pullback_values.append(mean_reversion)
    pullback = mean_available(pullback_values)

    # Contexto reúne estrutura, liquidez e pullback/Fibonacci já existentes no Purple Signal.
    context_group_weights = {
        "market_structure_bos_smc": 0.45,
        "liquidity_sweep_ob_fvg": 0.30,
        "pullback_fibonacci_reversal": 0.25,
    }
    groups = {
        "market_structure_bos_smc": structure,
        "liquidity_sweep_ob_fvg": liquidity,
        "pullback_fibonacci_reversal": pullback,
    }
    context_score = float(sum(
        groups[name] * context_group_weights[name] for name in context_group_weights
    ))
    context_score = float(np.clip(context_score, -1.0, 1.0))

    trigger_gate = _price_action_primary_gate(indicators, config)
    direction = trigger_gate.get("direction", "NEUTRO") if trigger_gate.get("passed") else "NEUTRO"
    direction_sign = sign_direction(direction)
    context_quality = (
        float(np.clip((1.0 + direction_sign * context_score) / 2.0, 0.0, 1.0))
        if direction_sign else 0.0
    )
    candle_alignment = float(trigger_gate.get("candle_alignment", 0.0) or 0.0)
    flow_alignment = float(trigger_gate.get("flow_alignment", 0.0) or 0.0)
    trigger_components = {
        "rsi_kdj": 1.0 if direction_sign and trigger_gate.get("rsi_kdj_cross_passed") and trigger_gate.get("rsi_slope_passed") else 0.0,
        "candle_strength": float(np.clip(candle_alignment / 40.0, 0.0, 1.0)) if direction_sign else 0.0,
        "flow": float(np.clip(flow_alignment / 0.20, 0.0, 1.0)) if direction_sign else 0.0,
    }
    # Os três elementos são requisitos; a menor qualidade limita o gatilho.
    trigger_quality = min(trigger_components.values()) if direction_sign else 0.0

    # Book e agentes não entram no cálculo enquanto não houver feeds reais conectados.
    w_context = max(0.0, float(config.get("w_context", 0.35)))
    w_trigger = max(0.0, float(config.get("w_trigger", 0.30)))
    active_weight = w_context + w_trigger
    if active_weight <= 0:
        w_context, w_trigger, active_weight = 0.35, 0.30, 0.65
    confidence = 0
    if direction_sign:
        confidence = int(round(
            100.0 * (
                (w_context * context_quality + w_trigger * trigger_quality)
                / active_weight
            )
        ))
        if trigger_gate.get("exhaustion_reversal_confirmed"):
            confidence += 4
        if indicators.get("volatility_too_low"):
            confidence -= 3
        if indicators.get("volatility_spike"):
            confidence -= 5
        if indicators.get("absorption_detected"):
            absorption_side = str(indicators.get("candle_strength_direction", "NEUTRO"))
            if absorption_side not in ("NEUTRO", direction):
                confidence -= 3
        confidence = int(np.clip(confidence, 0, 90))

    is_reversal = bool(trigger_gate.get("exhaustion_reversal_confirmed"))
    minimum_confluence = float(config.get(
        "min_confluence_reversal" if is_reversal else "min_confluence_trend",
        0.72 if is_reversal else 0.62
    ))
    confluence_passed = bool(direction_sign and confidence / 100.0 >= minimum_confluence)
    raw_direction = direction
    if not confluence_passed:
        direction = "NEUTRO"

    active_modules = dict(indicators.get("strategy_modules") or {})
    module_names = [name for name, item in active_modules.items() if item.get("active")]
    fusion_direction = (
        "CALL" if context_score >= 0.16 else
        "PUT" if context_score <= -0.16 else "NEUTRO"
    )
    active_weights = {
        "context": round(w_context / active_weight, 4),
        "trigger": round(w_trigger / active_weight, 4),
        "book": 0.0,
        "agents": 0.0,
    }
    configured_weights = {
        "context": round(w_context, 4),
        "trigger": round(w_trigger, 4),
        "book": round(float(config.get("w_book", 0.15)), 4),
        "agents": round(float(config.get("w_agents", 0.20)), 4),
    }
    return {
        "direction": direction,
        "raw_direction": raw_direction,
        "confluence_passed": confluence_passed,
        "minimum_confluence": minimum_confluence,
        "trigger_components": trigger_components,
        "fusion_direction": fusion_direction,
        "trigger_gate": trigger_gate,
        "confidence": confidence,
        "score": round(context_score, 4),
        "context_score": round(context_score, 4),
        "trigger_score": round(trigger_quality, 4),
        "context_quality": round(context_quality, 4),
        "threshold": 0.16,
        "groups": {name: round(float(value), 4) for name, value in groups.items()},
        "weights": active_weights,
        "context_group_weights": context_group_weights,
        "active_weights": active_weights,
        "configured_weights": configured_weights,
        "active_modules": module_names,
        # Compatibilidade com o payload legado: EMA é apenas diagnóstico, sem bônus.
        "ema_confirmation_bonus": 0.0,
        "reason": (
            "RSI_KDJ_TRIGGER_WITH_WEIGHTED_CONTEXT" if direction != "NEUTRO"
            else trigger_gate.get("reason", "WAITING_PRIMARY_TRIGGER")
        ),
    }


def analyze_candles(candles: list[dict], config: dict | None = None) -> dict:
    """Motor de fusão simultânea: todas as famílias de estratégia alimentam uma decisão única."""
    if not isinstance(candles, (list, tuple)) or len(candles) < 50:
        return {
            "ready": False,
            "reason": "Histórico insuficiente: são necessárias pelo menos 50 velas fechadas.",
            "direction": "NEUTRO",
            "candidate_direction": "NEUTRO",
            "confidence": 0,
            "price": 0.0,
            "indicators": {},
        }

    base = _analyze_candles_legacy(candles)
    if not base.get("ready"):
        return base

    indicators = dict(base.get("indicators") or {})
    fusion = _simultaneous_fusion(indicators, config)
    direction = fusion["direction"]
    indicators.update({
        "strategy_version": "V18_B3_CONTEXT_TRIGGER_RSI_KDJ_CROSS",
        "primary_strategy": "RSI14_KDJ_JK_CROSS_WITH_CANDLE_FLOW_CONFIRMATION",
        "fusion_model": "CONTINUOUS_NORMALIZED_MULTI_GROUP",
        "fusion_mode": "SIMULTANEOUS_NO_VOTING_NO_FIXED_GATE",
        "fusion_score": fusion["score"],
        "fusion_threshold": fusion["threshold"],
        "fusion_group_scores": fusion["groups"],
        "fusion_group_weights": fusion["weights"],
        "fusion_context_score": fusion["context_score"],
        "fusion_trigger_score": fusion["trigger_score"],
        "fusion_context_quality": fusion["context_quality"],
        "fusion_active_weights": fusion["active_weights"],
        "fusion_configured_weights": fusion["configured_weights"],
        "fusion_context_group_weights": fusion["context_group_weights"],
        "fusion_trigger_components": fusion["trigger_components"],
        "fusion_confluence_passed": fusion["confluence_passed"],
        "fusion_minimum_confluence": fusion["minimum_confluence"],
        "fusion_active_modules": fusion["active_modules"],
        "fusion_reason": fusion["reason"],
        "rsi_kdj_primary_trigger": fusion["trigger_gate"],
        "rsi_exhaustion_priority": fusion["trigger_gate"].get("exhaustion_priority", "NORMAL"),
        "rsi_exhaustion_reversal_confirmed": bool(fusion["trigger_gate"].get("exhaustion_reversal_confirmed")),
        "rsi_exhaustion_priority_bonus": 4 if fusion["trigger_gate"].get("exhaustion_reversal_confirmed") else 0,
        "rsi_kdj_primary_trigger_passed": bool(fusion["trigger_gate"].get("passed")),
        "rsi_kdj_primary_trigger_reason": fusion["trigger_gate"].get("reason"),
        "multi_strategy_fallback_used": False,
        "entry_trigger_mode": fusion["trigger_gate"].get("trigger_mode", "RSI_KDJ_PRIMARY"),
        # Campos antigos preservados para compatibilidade com a interface.
        "rsi_kdj_flow_gate": fusion["trigger_gate"],
        "rsi_kdj_flow_gate_passed": bool(fusion["trigger_gate"].get("passed")),
        "rsi_kdj_flow_gate_reason": fusion["trigger_gate"].get("reason"),
        "entry_requires_rsi_direction_confirmation": True,
        "entry_requires_j_k_cross": True,
        "entry_requires_candle_strength_and_flow": True,
        "entry_requires_kdj_j_position": True,
        "entry_requires_candle_strength": True,
        "entry_requires_directional_volume": True,
        "candle_strength_role": "REQUIRED_TRIGGER_CONFIRMATION",
        "volume_role": "REQUIRED_FLOW_CONFIRMATION",
        "candle_volume_affect_direction": False,
        "candle_volume_affect_confidence": True,
        "entry_flow_fallback": "OHLC_ESTIMATED_WHEN_FEED_VOLUME_UNAVAILABLE",
        "entry_requires_rsi_j_alignment": True,
        "trigger_precision_mode": "RSI_KDJ_PRIMARY_TRIGGER",
        "trigger_precision_blocks_entry": False,
        "fusion_direction_before_trigger_gate": fusion["fusion_direction"],
        "fusion_confidence_is_probability": False,
        "ema_confirmation_bonus": fusion["ema_confirmation_bonus"],
        "ema_confirmation_role": "CONTEXT_ONLY_NO_TRIGGER_NO_CONFIDENCE",
        "strategy_modules_mode": "ADVISORY_DIAGNOSTICS_ONLY",
        "strategy_modules_contribute_to_direction": False,
        "strategy_modules_contribute_to_confidence": False,
        "strategy_modules_active": fusion["active_modules"],
        "entry_filter_passed": direction in ("CALL", "PUT"),
        "candidate_direction": direction,
        "final_entry_confirmation": fusion["trigger_gate"].get("trigger_mode", "RSI_KDJ_PRIMARY") + "_CONFIRMED" if direction != "NEUTRO" else "WAIT_PRIMARY_OR_FALLBACK_CONFLUENCE",
        "final_entry_confirmation_passed": direction != "NEUTRO",
        "final_entry_confirmation_reason": (
            fusion["reason"] if direction != "NEUTRO"
            else fusion["trigger_gate"].get("reason", fusion["reason"])
        ),
        "entry_filter_reasons": (
            [] if direction != "NEUTRO"
            else [fusion["trigger_gate"].get("reason", "FUSAO_SEM_DIRECAO_FORTE")]
        ),
        "trigger_precision_affects_direction": False,
        "trigger_precision_affects_confidence": False,
        "trigger_precision_blocks_entry": False,
    })

    base.update({
        "direction": direction,
        "candidate_direction": direction,
        "confidence": fusion["confidence"],
        "price": float(base.get("price", 0.0) or 0.0),
        "indicators": indicators,
    })
    return base
