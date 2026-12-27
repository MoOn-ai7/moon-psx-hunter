"""Conservative multi-timeframe analysis across Daily, Weekly, Monthly, 4H, and 1H.

Only completed higher-timeframe buckets are evaluated. Intraday timeframes are
never manufactured, and unavailable timeframes are never counted as bullish.
"""

from __future__ import annotations

from typing import Optional
import numpy as np
import pandas as pd

from models import TimeframeSummary
from .indicators import add_all_indicators


def _unavailable(label: str, reason: str) -> TimeframeSummary:
    return TimeframeSummary(
        timeframe=label,
        available=False,
        trend="UNAVAILABLE",
        ema20_above_sma50=None,
        rsi=None,
        macd_bullish=None,
        note=reason,
    )


def _summarize_df_trend(df: Optional[pd.DataFrame], label: str, min_bars: int = 50) -> TimeframeSummary:
    needed = max(min_bars, 50)
    if df is None or len(df) < needed:
        count = 0 if df is None else len(df)
        return _unavailable(label, f"Insufficient {label} completed bars ({count}/{needed} required).")
    required = ("Open", "High", "Low", "Close", "Volume")
    if any(k not in df for k in required):
        return _unavailable(label, "OHLCV columns missing.")
    subset = df[list(required)].apply(pd.to_numeric, errors="coerce")
    if (
        not np.isfinite(subset.to_numpy(dtype=float)).all()
        or (subset[["Open", "High", "Low", "Close"]] <= 0).any().any()
        or (subset["Volume"] < 0).any()
    ):
        return _unavailable(label, "Missing or invalid OHLCV values.")
    if (
        (subset["High"] < subset[["Open", "Close", "Low"]].max(axis=1) - 1e-9)
        | (subset["Low"] > subset[["Open", "Close", "High"]].min(axis=1) + 1e-9)
    ).any():
        return _unavailable(label, "Inconsistent OHLC candles.")
    try:
        enriched = add_all_indicators(df)
        last = enriched.iloc[-1]
        names = ("Close", "EMA_20", "SMA_50", "RSI_14", "MACD", "MACD_Signal")
        if any(k not in last or not pd.notna(last[k]) or not np.isfinite(float(last[k])) for k in names):
            return _unavailable(label, "Technical indicators still in warm-up period.")
        close, ema, sma, rsi = (float(last[k]) for k in ("Close", "EMA_20", "SMA_50", "RSI_14"))
        macd_bull = bool(float(last["MACD"]) > float(last["MACD_Signal"]))
        ema_above = bool(ema > sma)
        points = sum((close > ema, close > sma, ema_above, macd_bull, rsi >= 50.0))
        trend = "BULLISH" if points >= 4 else "BEARISH" if points <= 1 else "NEUTRAL"
        return TimeframeSummary(
            timeframe=label,
            available=True,
            trend=trend,
            ema20_above_sma50=ema_above,
            rsi=round(rsi, 1),
            macd_bullish=macd_bull,
            note=f"Close {close:.2f} vs EMA20 {ema:.2f} / SMA50 {sma:.2f} | RSI {rsi:.1f} | {len(df)} bars",
        )
    except (KeyError, ValueError, TypeError, IndexError, ZeroDivisionError) as exc:
        return _unavailable(label, f"Indicator analysis unavailable: {type(exc).__name__}.")


def _resample_ohlcv(daily_df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Aggregate COMPLETED calendar periods only; drop in-progress week/month."""
    if daily_df is None or daily_df.empty or not isinstance(daily_df.index, pd.DatetimeIndex):
        return pd.DataFrame()
    df = daily_df.sort_index()
    if df.index.has_duplicates:
        return pd.DataFrame()
    rule = "W-FRI" if label == "Weekly" else "ME"
    try:
        end = df.index[-1]
        end_date = end.date()
        if label == "Weekly":
            period_end = (pd.Timestamp(end_date) + pd.offsets.Week(weekday=4)).date()
            if end.weekday() == 4:
                period_end = end_date
        else:
            period_end = (pd.Timestamp(end_date) + pd.offsets.MonthEnd(0)).date()
        agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
        result = df.resample(rule).agg(agg).dropna()
        if end_date < period_end and len(result):
            result = result.iloc[:-1]
        return result
    except (ValueError, TypeError, KeyError):
        return pd.DataFrame()


def analyze_multi_timeframe(
    daily_df: pd.DataFrame,
    intraday_1h: Optional[pd.DataFrame] = None,
    intraday_4h: Optional[pd.DataFrame] = None,
) -> tuple[dict[str, TimeframeSummary], str]:
    """Return (timeframe_map, horizon_label) without manufacturing intraday bars."""
    if daily_df is None or daily_df.empty:
        return (
            {k: _unavailable(k, "No historical data.") for k in ("Daily", "Weekly", "Monthly", "4H", "1H")},
            "Wait / Monitor",
        )

    daily = _summarize_df_trend(daily_df, "Daily", min_bars=50)
    weekly = _summarize_df_trend(_resample_ohlcv(daily_df, "Weekly"), "Weekly", min_bars=50)
    monthly = _summarize_df_trend(_resample_ohlcv(daily_df, "Monthly"), "Monthly", min_bars=50)
    h4 = (
        _summarize_df_trend(intraday_4h, "4H", min_bars=50)
        if intraday_4h is not None and not intraday_4h.empty
        else _unavailable("4H", "Intraday 4H candles unavailable from current feed (not fabricated).")
    )
    h1 = (
        _summarize_df_trend(intraday_1h, "1H", min_bars=50)
        if intraday_1h is not None and not intraday_1h.empty
        else _unavailable("1H", "Intraday 1H candles unavailable from current feed (not fabricated).")
    )

    mtf = {"Daily": daily, "Weekly": weekly, "Monthly": monthly, "4H": h4, "1H": h1}

    # Check for conflicting available trends
    avail_trends = {k: v.trend for k, v in mtf.items() if v.available and v.trend in ("BULLISH", "BEARISH")}
    if "BULLISH" in avail_trends.values() and "BEARISH" in avail_trends.values():
        daily.note = f"{daily.note} [CONFLICT vs higher/lower TF]"

    if daily.trend == "BULLISH" and weekly.available and weekly.trend == "BULLISH":
        horizon = "Medium-Term Swing (2-6 weeks)"
    elif daily.trend == "BULLISH" and weekly.available and weekly.trend == "BEARISH":
        horizon = "Counter-Trend Short-Term (2-5 days — Caution)"
    elif daily.trend == "BULLISH" or (h4.available and h4.trend == "BULLISH"):
        horizon = "Short-Term Swing (3-10 days)"
    elif weekly.available and weekly.trend == "BULLISH" and daily.trend == "NEUTRAL":
        horizon = "Medium-Term Pullback Watch (5-15 days)"
    else:
        horizon = "Wait / Monitor"
    return mtf, horizon
