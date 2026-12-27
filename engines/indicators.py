"""MoON PSX Hunter V2.5: mathematically consistent technical indicators.

No backfill or neutral warm-up padding is applied. Future-data leakage is avoided
by computing RVOL baselines strictly from prior sessions (shift(1)).
"""

from __future__ import annotations

from typing import Optional
import numpy as np
import pandas as pd


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's smoothed RSI(period), leaving warm-up bars as NaN."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    ready = avg_gain.notna() & avg_loss.notna()
    out = out.mask(ready & (avg_loss == 0) & (avg_gain > 0), 100.0)
    out = out.mask(ready & (avg_gain == 0) & (avg_loss > 0), 0.0)
    out = out.mask(ready & (avg_gain == 0) & (avg_loss == 0), 50.0)
    return out.clip(0.0, 100.0)


def compute_macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Standard MACD(12, 26, 9) with strict min_periods warm-ups."""
    fast_ema = close.ewm(span=fast, adjust=False, min_periods=fast).mean()
    slow_ema = close.ewm(span=slow, adjust=False, min_periods=slow).mean()
    line = fast_ema - slow_ema
    signal_line = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return line, signal_line, line - signal_line


def _true_range(df: pd.DataFrame) -> pd.Series:
    high, low, prev_close = df["High"], df["Low"], df["Close"].shift(1)
    return pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder's smoothed ATR(period)."""
    return _true_range(df).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def compute_adx(df: pd.DataFrame, period: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Wilder's ADX, +DI, and -DI."""
    up = df["High"].diff()
    down = -df["Low"].diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    plus_dm.iloc[0] = np.nan
    minus_dm.iloc[0] = np.nan
    atr = compute_atr(df, period).replace(0.0, np.nan)
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean() / atr
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean() / atr
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    adx = dx.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    return adx.clip(0.0, 100.0), plus_di.clip(0.0, 100.0), minus_di.clip(0.0, 100.0)


def compute_stoch_rsi(
    rsi: pd.Series, stoch_period: int = 14, k_smooth: int = 3, d_smooth: int = 3
) -> tuple[pd.Series, pd.Series]:
    """Stochastic RSI %K and %D."""
    lo = rsi.rolling(stoch_period, min_periods=stoch_period).min()
    hi = rsi.rolling(stoch_period, min_periods=stoch_period).max()
    raw = 100.0 * (rsi - lo) / (hi - lo).replace(0.0, np.nan)
    k = raw.rolling(k_smooth, min_periods=k_smooth).mean().clip(0.0, 100.0)
    d = k.rolling(d_smooth, min_periods=d_smooth).mean().clip(0.0, 100.0)
    return k, d


def compute_obv(df: pd.DataFrame) -> pd.Series:
    """On-Balance Volume."""
    direction = np.sign(df["Close"].diff().fillna(0.0))
    return (direction * df["Volume"]).cumsum()


def compute_mfi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Money Flow Index(period); leaves zero-both-sides flow as NaN."""
    typical = (df["High"] + df["Low"] + df["Close"]) / 3.0
    flow = typical * df["Volume"]
    diff = typical.diff()
    pos = pd.Series(np.where(diff > 0, flow, 0.0), index=df.index)
    neg = pd.Series(np.where(diff < 0, flow, 0.0), index=df.index)
    pos.iloc[0] = np.nan
    neg.iloc[0] = np.nan
    ps = pos.rolling(period, min_periods=period).sum()
    ns = neg.rolling(period, min_periods=period).sum()
    ratio = ps / ns.replace(0.0, np.nan)
    mfi = 100.0 - 100.0 / (1.0 + ratio)
    ready = ps.notna() & ns.notna()
    mfi = mfi.mask(ready & (ns == 0) & (ps > 0), 100.0)
    mfi = mfi.mask(ready & (ps == 0) & (ns > 0), 0.0)
    return mfi.clip(0.0, 100.0)


def compute_vwap(intraday_df: Optional[pd.DataFrame]) -> Optional[float]:
    """Session VWAP from genuine intraday candles only; returns None otherwise."""
    if intraday_df is None or intraday_df.empty or not isinstance(intraday_df.index, pd.DatetimeIndex):
        return None
    needed = {"High", "Low", "Close", "Volume"}
    if not needed.issubset(intraday_df.columns):
        return None
    df = intraday_df.sort_index()
    day = df.index[-1].date()
    session = df[df.index.date == day]
    vals = session[list(needed)].apply(pd.to_numeric, errors="coerce")
    if (
        vals.empty
        or not np.isfinite(vals.to_numpy(dtype=float)).all()
        or (vals[["High", "Low", "Close"]] <= 0).any().any()
        or (vals["Volume"] < 0).any()
    ):
        return None
    volume = float(vals["Volume"].sum())
    if volume <= 0:
        return None
    typical = (vals["High"] + vals["Low"] + vals["Close"]) / 3.0
    return round(float((typical * vals["Volume"]).sum() / volume), 2)


def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all technical indicators strictly causally without backfilling."""
    out = df.copy()
    close = out["Close"]
    out["EMA_9"] = close.ewm(span=9, min_periods=9, adjust=False).mean()
    out["EMA_20"] = close.ewm(span=20, min_periods=20, adjust=False).mean()
    for n in (50, 100, 200):
        out[f"SMA_{n}"] = close.rolling(n, min_periods=n).mean()
    out["RSI_14"] = compute_rsi(close)
    out["MACD"], out["MACD_Signal"], out["MACD_Hist"] = compute_macd(close)
    mid = close.rolling(20, min_periods=20).mean()
    dev = close.rolling(20, min_periods=20).std()
    out["BB_Middle"] = mid
    out["BB_Upper"] = mid + 2.0 * dev
    out["BB_Lower"] = mid - 2.0 * dev
    out["BB_Width"] = (4.0 * dev) / mid.replace(0.0, np.nan)
    out["ATR_14"] = compute_atr(out)
    out["ADX_14"], out["PLUS_DI"], out["MINUS_DI"] = compute_adx(out)
    out["STOCH_RSI_K"], out["STOCH_RSI_D"] = compute_stoch_rsi(out["RSI_14"])
    out["OBV"] = compute_obv(out)
    out["MFI_14"] = compute_mfi(out)
    out["VOL_SMA_20"] = out["Volume"].shift(1).rolling(20, min_periods=20).mean()
    out["RVOL"] = out["Volume"] / out["VOL_SMA_20"].replace(0.0, np.nan)
    return out


def detect_rsi_bullish_divergence(df: pd.DataFrame, lookback: int = 35) -> bool:
    """Check whether a lower/equal swing low occurred with a higher corresponding RSI(14)."""
    if df is None or len(df) < lookback or "RSI_14" not in df or "Low" not in df:
        return False
    sub = df.tail(lookback)
    half = len(sub) // 2
    if half < 5:
        return False
    a, b = sub.iloc[:half], sub.iloc[half:]
    if a["RSI_14"].isna().any() or b["RSI_14"].isna().any():
        return False
    if a.index.has_duplicates or b.index.has_duplicates:
        return False
    i1, i2 = a["Low"].idxmin(), b["Low"].idxmin()
    low1, low2 = float(a.loc[i1, "Low"]), float(b.loc[i2, "Low"])
    r1, r2 = float(a.loc[i1, "RSI_14"]), float(b.loc[i2, "RSI_14"])
    return low2 <= low1 * 1.015 and r2 >= r1 + 3.0 and float(sub["RSI_14"].iloc[-1]) > r2


def check_corporate_action_discontinuity(
    df: pd.DataFrame,
    lookback: int = 90,
    warn_pct: float = 0.12,
    block_pct: float = 0.25,
) -> tuple[str, str]:
    """Return (message, severity) where severity is NONE, WARN, or CRITICAL."""
    if df is None or len(df) < 10 or "Close" not in df:
        return "", "NONE"
    sub = df["Close"].tail(lookback + 1)
    swings = sub.pct_change().abs().tail(lookback)
    if swings.empty or swings.isna().all():
        return "", "NONE"
    mx = float(swings.max())
    dt = swings.idxmax()
    day = dt.strftime("%Y-%m-%d") if hasattr(dt, "strftime") else str(dt)
    if mx >= block_pct:
        return (
            f"Detected {mx * 100:.1f}% single-session price jump on {day}; "
            "verify unadjusted bonus/right/split corporate action or data error.",
            "CRITICAL",
        )
    if mx >= warn_pct:
        return (
            f"Detected {mx * 100:.1f}% single-session price move on {day} (above typical ±10% PSX limit); "
            "verify corporate actions or dividend/bonus ex-date.",
            "WARN",
        )
    return "", "NONE"
