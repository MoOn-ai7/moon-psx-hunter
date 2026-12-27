"""MoON PSX Hunter V2: conservative volume and price-volume proxy analysis.

Inputs must be validated historical daily OHLCV; outputs are proxy indicators,
not evidence of actual institutional orders.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from models import VolumeAnalysisResult


def analyze_volume(df: pd.DataFrame, breakout_level: float) -> VolumeAnalysisResult:
    """Calculate pressure proxies, suppressing signals on insufficient/invalid data."""
    required = ("Open", "High", "Low", "Close", "Volume")
    if df is None or any(c not in df for c in required) or len(df) < 22:
        raise ValueError("Volume analysis requires at least 22 complete daily OHLCV bars")
    sub = df.tail(60).copy()
    for col in required:
        sub[col] = pd.to_numeric(sub[col], errors="coerce")
    if sub[list(required)].isna().any().any():
        raise ValueError("Missing/non-numeric daily OHLCV values")
    if not np.isfinite(sub[list(required)].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite OHLCV value")
    if ((sub[["Open", "High", "Low", "Close"]] <= 0).any().any()
            or (sub["Volume"] < 0).any()
            or (sub["High"] < sub[["Open", "Low", "Close"]].max(axis=1)).any()
            or (sub["Low"] > sub[["Open", "High", "Close"]].min(axis=1)).any()):
        raise ValueError("Invalid OHLCV candle")

    last = sub.iloc[-1]
    curr_vol = int(last["Volume"])
    prior20 = sub["Volume"].iloc[-21:-1]
    avg_vol_20 = float(prior20.mean())
    # A zero-volume or zero-baseline security cannot provide a reliable volume signal.
    valid_volume = bool(curr_vol > 0 and avg_vol_20 > 0)
    rvol = round(curr_vol / avg_vol_20, 2) if valid_volume else 0.0
    is_unusual = valid_volume and rvol >= 1.5
    is_spike = valid_volume and rvol >= 2.2

    span = float(last["High"] - last["Low"])
    clv = round(float((2 * last["Close"] - last["High"] - last["Low"]) / span), 3) if span > 0 else 0.0
    prev_close = float(sub["Close"].iloc[-2])
    day_gain = float(last["Close"] - prev_close)

    recent20 = sub.tail(20)
    changes = sub["Close"].diff().loc[recent20.index]
    up_vol = float(recent20.loc[changes > 0, "Volume"].sum())
    down_vol = float(recent20.loc[changes < 0, "Volume"].sum())
    if down_vol > 0:
        up_down_ratio = round(up_vol / down_vol, 2)
    else:
        up_down_ratio = 1.0  # neutral if denominator is unknown/zero

    range20 = recent20["High"] - recent20["Low"]
    mfm = ((2 * recent20["Close"] - recent20["High"] - recent20["Low"])
           / range20.replace(0, np.nan)).fillna(0.0)
    total_vol20 = float(recent20["Volume"].sum())
    cmf_20 = round(float((mfm * recent20["Volume"]).sum() / total_vol20), 3) if total_vol20 > 0 else 0.0

    obv = (np.sign(sub["Close"].diff().fillna(0)) * sub["Volume"]).cumsum()
    obv_delta = float(obv.iloc[-1] - obv.iloc[-15])
    if valid_volume and obv_delta > avg_vol_20 * 1.2:
        obv_trend = "RISING"
    elif valid_volume and obv_delta < -avg_vol_20 * 1.2:
        obv_trend = "FALLING"
    else:
        obv_trend = "FLAT"

    is_bull_candle = last["Close"] >= last["Open"] and (clv >= -0.05 or day_gain > 0)
    is_bear_candle = last["Close"] < last["Open"] and clv < -0.20 and day_gain < 0
    buying_score = 50.0
    if valid_volume:
        buying_score += clv * 20
        buying_score += float(np.clip((up_down_ratio - 1) * 12, -15, 15))
        buying_score += float(np.clip(cmf_20 * 55, -15, 15))
        buying_score += (8 if obv_trend == "RISING" else (-10 if obv_trend == "FALLING" else 0))
        if is_unusual and is_bull_candle:
            buying_score += 10
        elif is_unusual and is_bear_candle:
            buying_score -= 18
    buying_score = round(float(np.clip(buying_score, 0, 100)), 1)
    pressure_label = (
        "NEUTRAL" if not valid_volume else
        "STRONG BUYING" if buying_score >= 68 else
        "ACCUMULATION" if buying_score >= 56 else
        "DISTRIBUTION / SELLING" if buying_score <= 38 else "NEUTRAL"
    )

    price_chg_15 = (float(sub["Close"].iloc[-1] / sub["Close"].iloc[-15]) - 1)
    if valid_volume and price_chg_15 <= .015 and obv_trend == "RISING" and cmf_20 > .05:
        vp_div = "BULLISH ACCUMULATION"
    elif valid_volume and price_chg_15 > .04 and (obv_trend == "FALLING" or (down_vol > 0 and up_down_ratio < .85)):
        vp_div = "BEARISH DISTRIBUTION"
    else:
        vp_div = "NONE"

    recent10_range_pct = float((sub["High"].tail(10).max() - sub["Low"].tail(10).min()) / last["Close"])
    accumulation_detected = bool(valid_volume and (
        (cmf_20 >= .06 and up_down_ratio >= 1.15 and obv_trend == "RISING")
        or vp_div == "BULLISH ACCUMULATION"
    ))
    # Historical candles cannot establish who traded: retain the existing API
    # field but only treat it as a technical 'institutional-like' footprint.
    institutional_signal = bool(valid_volume and (
        (accumulation_detected and rvol >= 1.4 and is_bull_candle)
        or (recent10_range_pct < .07 and up_down_ratio >= 1.35 and cmf_20 >= .08)
    ))
    breakout_confirmed = bool(valid_volume and np.isfinite(breakout_level)
        and breakout_level > 0 and float(last["Close"]) >= breakout_level * .995
        and rvol >= 1.5 and is_bull_candle)

    return VolumeAnalysisResult(
        current_volume=curr_vol, avg_volume_20d=round(avg_vol_20, 0),
        rvol=rvol, is_unusual_volume=is_unusual, is_volume_spike=is_spike,
        buying_pressure_score=buying_score, pressure_label=pressure_label,
        clv=clv, up_down_vol_ratio_20d=up_down_ratio, cmf_20=cmf_20,
        obv_trend=obv_trend, volume_price_divergence=vp_div,
        accumulation_detected=accumulation_detected, institutional_signal=institutional_signal,
        breakout_volume_confirmed=breakout_confirmed,
    )
