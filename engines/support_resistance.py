"""Conservative, backward-compatible support/resistance engine for MoON PSX Hunter V2."""
from __future__ import annotations

import numpy as np
import pandas as pd
from models import SupportResistanceResult


def _find_swing_points(df: pd.DataFrame, window: int = 4) -> tuple[list[float], list[float]]:
    """Return confirmed swing pivots (requires the `window` subsequent bars)."""
    high = df["High"].to_numpy(dtype=float)
    low = df["Low"].to_numpy(dtype=float)
    sh, sl = [], []
    for i in range(window, len(df) - window):
        h_region = high[i-window:i+window+1]
        l_region = low[i-window:i+window+1]
        if np.isfinite(h_region).all() and high[i] == h_region.max():
            sh.append(float(high[i]))
        if np.isfinite(l_region).all() and low[i] == l_region.min():
            sl.append(float(low[i]))
    return sh, sl


def _cluster_levels(levels: list[float], tolerance_pct: float = 0.018) -> list[tuple[float, int]]:
    """Cluster positive finite prices. Pivot counts are *not* independent touch counts."""
    lvls = sorted(float(v) for v in levels if np.isfinite(v) and v > 0)
    if not lvls:
        return []
    clusters = [[lvls[0]]]
    for lvl in lvls[1:]:
        anchor = float(np.mean(clusters[-1]))
        if abs(lvl - anchor) / anchor <= tolerance_pct:
            clusters[-1].append(lvl)
        else:
            clusters.append([lvl])
    return sorted([(round(float(np.mean(c)), 2), len(c)) for c in clusters], key=lambda x: x[1], reverse=True)


def _detect_demand_supply_zones(df: pd.DataFrame, lookback: int = 120) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Heuristic zones from a base followed by an impulse; not verified order flow."""
    sub = df.tail(lookback).copy()
    if len(sub) < 23:
        return [], []
    vol_baseline = sub["Volume"].shift(1).rolling(20, min_periods=20).mean()
    demand, supply = [], []
    for i in range(20, len(sub) - 1):
        base, impulse = sub.iloc[i - 1], sub.iloc[i]
        prior_vol = float(vol_baseline.iloc[i])
        local_atr = float(sub["ATR_14"].iloc[i - 1]) if "ATR_14" in sub else np.nan
        if not np.isfinite(local_atr) or local_atr <= 0:
            continue
        if not np.isfinite(prior_vol) or prior_vol <= 0 or float(impulse["Volume"]) < prior_vol * 1.1:
            continue
        body = float(impulse["Close"] - impulse["Open"])
        if body >= 1.35 * local_atr:
            low, high = float(base["Low"]), max(float(base["Open"]), float(base["Close"]))
            if 0 < low < high:
                demand.append((round(low, 2), round(high, 2)))
        elif body <= -1.35 * local_atr:
            low, high = min(float(base["Open"]), float(base["Close"])), float(base["High"])
            if 0 < low < high:
                supply.append((round(low, 2), round(high, 2)))
    return demand[-4:], supply[-4:]


def analyze_support_resistance(df: pd.DataFrame) -> SupportResistanceResult:
    """Analyse available historical levels; avoid optimistic fabricated resistance."""
    required = {"Open", "High", "Low", "Close", "Volume"}
    if df is None or len(df) < 25 or not required.issubset(df.columns):
        raise ValueError("Support/resistance requires at least 25 valid OHLCV bars")
    sub = df.tail(180).copy()
    numeric = sub[list(required)].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy()).all() or (numeric[["Open", "High", "Low", "Close"]] <= 0).any().any() or (numeric["Volume"] < 0).any():
        raise ValueError("Invalid or missing OHLCV values")
    if ((numeric["High"] < numeric[["Open", "Close", "Low"]].max(axis=1)) | (numeric["Low"] > numeric[["Open", "Close"]].min(axis=1))).any():
        raise ValueError("Inconsistent OHLC candles")
    price = float(sub["Close"].iloc[-1])
    atr = (float(sub["ATR_14"].iloc[-1]) if "ATR_14" in sub.columns else np.nan)
    if not np.isfinite(atr) or atr <= 0:
        atr = float((sub["High"] - sub["Low"]).tail(14).mean())
    if not np.isfinite(atr) or atr <= 0:
        atr = price * 0.01

    swing_highs, swing_lows = _find_swing_points(sub)
    # Use prior sessions only for breakout and for extra range extremes.
    prior = sub.iloc[:-1]
    all_highs = swing_highs + [float(prior["High"].tail(k).max()) for k in (20, 60)]
    all_lows = swing_lows + [float(prior["Low"].tail(k).min()) for k in (20, 60)]
    clustered_s = _cluster_levels([x for x in all_lows if x <= price * 1.005])
    clustered_r = _cluster_levels([x for x in all_highs if x > price * 1.002])
    major_s = sorted([v for v, n in clustered_s if n >= 2] or [v for v, _ in clustered_s[:2]], reverse=True)[:3]
    minor_s = sorted([v for v, n in clustered_s if n == 1 and v not in major_s], reverse=True)[:3]
    major_r = sorted([v for v, n in clustered_r if n >= 2] or [v for v, _ in clustered_r[:2]])[:3]
    minor_r = sorted([v for v, n in clustered_r if n == 1 and v not in major_r])[:3]
    demand, supply = _detect_demand_supply_zones(sub)

    last = sub.iloc[-1]
    dynamic = {}
    for key in ("EMA_20", "SMA_50", "SMA_100", "SMA_200"):
        if key in sub.columns and pd.notna(last[key]) and np.isfinite(float(last[key])) and float(last[key]) > 0:
            dynamic[key] = round(float(last[key]), 2)
    candidates_s = [x for x in major_s + minor_s + list(dynamic.values()) if 0 < x <= price * 1.005]
    has_support = bool(candidates_s)
    nearest_s = round(max(candidates_s), 2) if has_support else round(max(price - 1.5 * atr, 0.01), 2)
    candidates_r = [x for x in major_r + minor_r if x > price * 1.002]
    has_resistance = bool(candidates_r)
    # No historical overhead resistance found: zero observed room, not 2*ATR invented upside.
    nearest_r = round(min(candidates_r), 2) if has_resistance else round(price, 2)
    dist_s = round(max(0.0, (price - nearest_s) / price * 100), 2)
    dist_r = round(max(0.0, (nearest_r - price) / price * 100), 2)
    in_demand = any(lo * 0.99 <= price <= hi * 1.015 for lo, hi in demand)
    near_s = has_support and (dist_s <= 3.5 or price - nearest_s <= 1.3 * atr or in_demand)
    # Support retest must occur on the *current* candle and still hold at close.
    retest = bool(has_support and float(last["Low"]) <= nearest_s * 1.015 and price >= nearest_s)
    prior_20_high = float(prior["High"].tail(20).max())
    breakout = round(max(prior_20_high, nearest_r), 2)
    breakdown = round(max(nearest_s * 0.985, 0.01), 2)
    return SupportResistanceResult(
        major_supports=major_s or [nearest_s],
        minor_supports=minor_s,
        major_resistances=major_r or [nearest_r],
        minor_resistances=minor_r,
        demand_zones=demand,
        supply_zones=supply,
        swing_highs=[round(x, 2) for x in swing_highs[-6:]],
        swing_lows=[round(x, 2) for x in swing_lows[-6:]],
        dynamic_supports=dynamic,
        nearest_support=nearest_s,
        nearest_resistance=nearest_r,
        distance_to_support_pct=dist_s,
        distance_to_resistance_pct=dist_r,
        is_near_support=bool(near_s),
        is_support_retest=retest,
        breakout_level=breakout,
        breakdown_level=breakdown,
    )
