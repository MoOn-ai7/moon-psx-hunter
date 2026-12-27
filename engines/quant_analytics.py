"""Advanced quantitative analytics for MoON PSX Hunter V2.6.

Strictly causal, zero look-ahead, zero fabricated values.
All metrics are computed from validated daily OHLCV and optional KSE-100 history.
Returns None / 'UNAVAILABLE' whenever sufficient data does not exist.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional

import numpy as np
import pandas as pd

from models import StockAnalysis


@dataclass
class StockQuantMetrics:
    symbol: str
    sector: str
    rs_20d_pct: Optional[float]
    rs_60d_pct: Optional[float]
    rs_120d_pct: Optional[float]
    beta_60d: Optional[float]
    corr_kse100_60d: Optional[float]
    annualized_vol_pct: Optional[float]
    var_95_daily_pct: Optional[float]
    cvar_95_daily_pct: Optional[float]
    max_drawdown_pct: Optional[float]
    squeeze_status: str  # SQUEEZE ON | FIRED BULLISH | FIRED BEARISH | NORMAL | UNAVAILABLE
    bb_width_pct_rank: Optional[float]  # 0-100 percentile (lower = tighter contraction)
    range_high: Optional[float]
    range_low: Optional[float]
    pct_from_high: Optional[float]
    range_position_pct: Optional[float]
    unfilled_bull_fvg: Optional[tuple[float, float]]
    unfilled_bear_fvg: Optional[tuple[float, float]]
    rs_label: str
    notes: list[str] = field(default_factory=list)


def _safe_return_pct(series: pd.Series, lookback: int) -> Optional[float]:
    if series is None or len(series) <= lookback:
        return None
    now = float(series.iloc[-1])
    prev = float(series.iloc[-1 - lookback])
    if not (math.isfinite(now) and math.isfinite(prev) and prev > 0):
        return None
    return round((now / prev - 1.0) * 100.0, 2)


def _detect_ttm_squeeze(df: pd.DataFrame) -> tuple[str, Optional[float]]:
    """Detect Bollinger Band (20, 2.0) contraction inside Keltner Channel (20, 1.5*ATR)."""
    if df is None or len(df) < 40 or not {"High", "Low", "Close"}.issubset(df.columns):
        return "UNAVAILABLE", None

    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    sma20 = close.rolling(20, min_periods=20).mean()
    std20 = close.rolling(20, min_periods=20).std()
    bb_u = sma20 + 2.0 * std20
    bb_l = sma20 - 2.0 * std20
    bb_w = (bb_u - bb_l) / sma20.replace(0.0, np.nan)

    prev_c = close.shift(1)
    tr = pd.concat([high - low, (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean()
    kc_u = sma20 + 1.5 * atr20
    kc_l = sma20 - 1.5 * atr20

    squeeze_on = (bb_l > kc_l) & (bb_u < kc_u)
    if pd.isna(bb_u.iloc[-1]) or pd.isna(kc_u.iloc[-1]):
        return "UNAVAILABLE", None

    now_on = bool(squeeze_on.iloc[-1])
    prev_on = bool(squeeze_on.iloc[-2]) if len(squeeze_on) >= 2 else False
    mom = float(close.iloc[-1] - sma20.iloc[-1])

    if now_on:
        status = "SQUEEZE ON"
    elif prev_on and not now_on:
        status = "FIRED BULLISH" if mom >= 0 else "FIRED BEARISH"
    else:
        status = "NORMAL"

    hist_w = bb_w.dropna().tail(120)
    pct_rank: Optional[float] = None
    if len(hist_w) >= 20 and math.isfinite(float(bb_w.iloc[-1])):
        curr_w = float(bb_w.iloc[-1])
        pct_rank = round(float((hist_w <= curr_w).mean() * 100.0), 1)
    return status, pct_rank


def _detect_unfilled_fvgs(
    df: pd.DataFrame, lookback: int = 40
) -> tuple[Optional[tuple[float, float]], Optional[tuple[float, float]]]:
    """Identify most recent unfilled bullish/bearish 3-candle Fair Value Gaps."""
    if df is None or len(df) < 10:
        return None, None
    sub = df.tail(lookback)
    highs = sub["High"].to_numpy(dtype=float)
    lows = sub["Low"].to_numpy(dtype=float)
    n = len(sub)
    bull_fvg: Optional[tuple[float, float]] = None
    bear_fvg: Optional[tuple[float, float]] = None

    for i in range(2, n):
        # Bullish FVG: bar i low > bar i-2 high
        if lows[i] > highs[i - 2]:
            gap_lo, gap_hi = highs[i - 2], lows[i]
            if (gap_hi - gap_lo) / max(gap_lo, 1e-6) >= 0.005:
                subsequent_low = float(lows[i + 1 :].min()) if i + 1 < n else float("inf")
                if subsequent_low > gap_lo:
                    bull_fvg = (round(gap_lo, 2), round(gap_hi, 2))
        # Bearish FVG: bar i high < bar i-2 low
        if highs[i] < lows[i - 2]:
            gap_lo, gap_hi = highs[i], lows[i - 2]
            if (gap_hi - gap_lo) / max(gap_hi, 1e-6) >= 0.005:
                subsequent_high = float(highs[i + 1 :].max()) if i + 1 < n else -1.0
                if subsequent_high < gap_hi:
                    bear_fvg = (round(gap_lo, 2), round(gap_hi, 2))
    return bull_fvg, bear_fvg


def compute_stock_quant_metrics(
    analysis: StockAnalysis,
    kse100_df: Optional[pd.DataFrame] = None,
) -> StockQuantMetrics:
    """Compute advanced risk, squeeze, FVG, range, and RS-vs-KSE100 metrics for one stock."""
    df = analysis.df
    notes: list[str] = []

    if df is None or len(df) < 30 or "Close" not in df.columns:
        return StockQuantMetrics(
            symbol=analysis.symbol,
            sector=analysis.sector,
            rs_20d_pct=None,
            rs_60d_pct=None,
            rs_120d_pct=None,
            beta_60d=None,
            corr_kse100_60d=None,
            annualized_vol_pct=None,
            var_95_daily_pct=None,
            cvar_95_daily_pct=None,
            max_drawdown_pct=None,
            squeeze_status="UNAVAILABLE",
            bb_width_pct_rank=None,
            range_high=None,
            range_low=None,
            pct_from_high=None,
            range_position_pct=None,
            unfilled_bull_fvg=None,
            unfilled_bear_fvg=None,
            rs_label="UNAVAILABLE",
            notes=["Insufficient OHLCV history for quant analytics."],
        )

    close = df["Close"].astype(float)
    daily_rets = close.pct_change().dropna()

    # Annualized volatility, empirical VaR/CVaR (95%), and max drawdown
    ann_vol = round(float(daily_rets.tail(120).std(ddof=1) * math.sqrt(252) * 100.0), 1) if len(daily_rets) >= 20 else None
    var_95: Optional[float] = None
    cvar_95: Optional[float] = None
    if len(daily_rets) >= 60:
        sample = daily_rets.tail(252).to_numpy(dtype=float)
        q05 = float(np.percentile(sample, 5))
        tail = sample[sample <= q05]
        var_95 = round(abs(min(0.0, q05)) * 100.0, 2)
        cvar_95 = round(abs(float(tail.mean())) * 100.0, 2) if len(tail) > 0 else var_95

    roll_peak = close.cummax()
    dd = ((roll_peak - close) / roll_peak.replace(0.0, np.nan)) * 100.0
    max_dd = round(float(dd.max()), 2) if not dd.dropna().empty else None

    # Available range (up to 252 trading days ~ 52 weeks)
    rsub = df.tail(252)
    r_high = round(float(rsub["High"].max()), 2)
    r_low = round(float(rsub["Low"].min()), 2)
    curr = float(close.iloc[-1])
    pct_from_high = round((curr / r_high - 1.0) * 100.0, 2) if r_high > 0 else None
    range_pos = (
        round(float(np.clip((curr - r_low) / max(r_high - r_low, 1e-6) * 100.0, 0.0, 100.0)), 1)
        if r_high > r_low
        else None
    )

    # Volatility squeeze & unfilled FVGs
    squeeze_status, bb_pct = _detect_ttm_squeeze(df)
    bull_fvg, bear_fvg = _detect_unfilled_fvgs(df)

    # Relative Strength, Beta & Correlation vs KSE-100
    rs_20 = rs_60 = rs_120 = beta_60 = corr_60 = None
    rs_label = "NO BENCHMARK"
    if kse100_df is not None and len(kse100_df) >= 30 and "Close" in kse100_df.columns:
        idx_close = kse100_df["Close"].astype(float)
        aligned = pd.concat([close.rename("s"), idx_close.rename("m")], axis=1).dropna()
        if len(aligned) >= 25:
            s_ser, m_ser = aligned["s"], aligned["m"]
            for lb in (20, 60, 120):
                sr, mr = _safe_return_pct(s_ser, lb), _safe_return_pct(m_ser, lb)
                val = round(sr - mr, 2) if (sr is not None and mr is not None) else None
                if lb == 20:
                    rs_20 = val
                elif lb == 60:
                    rs_60 = val
                else:
                    rs_120 = val

            rets_al = aligned.pct_change().dropna().tail(60)
            if len(rets_al) >= 25:
                m_var = float(np.var(rets_al["m"], ddof=1))
                if m_var > 1e-12:
                    cov = float(np.cov(rets_al["s"], rets_al["m"], ddof=1)[0, 1])
                    beta_60 = round(cov / m_var, 2)
                c_val = float(rets_al["s"].corr(rets_al["m"]))
                if math.isfinite(c_val):
                    corr_60 = round(c_val, 2)

            if rs_60 is not None:
                rs_label = (
                    "STRONG LEADER" if rs_60 >= 8.0
                    else "OUTPERFORMING" if rs_60 >= 2.0
                    else "INLINE" if rs_60 > -2.0
                    else "LAGGING"
                )
            elif rs_20 is not None:
                rs_label = "OUTPERFORMING" if rs_20 >= 2.0 else "LAGGING" if rs_20 <= -2.0 else "INLINE"
        else:
            notes.append("Insufficient overlapping trading dates with KSE-100.")
    else:
        notes.append("KSE-100 benchmark unavailable; relative strength and beta omitted.")

    return StockQuantMetrics(
        symbol=analysis.symbol,
        sector=analysis.sector,
        rs_20d_pct=rs_20,
        rs_60d_pct=rs_60,
        rs_120d_pct=rs_120,
        beta_60d=beta_60,
        corr_kse100_60d=corr_60,
        annualized_vol_pct=ann_vol,
        var_95_daily_pct=var_95,
        cvar_95_daily_pct=cvar_95,
        max_drawdown_pct=max_dd,
        squeeze_status=squeeze_status,
        bb_width_pct_rank=bb_pct,
        range_high=r_high,
        range_low=r_low,
        pct_from_high=pct_from_high,
        range_position_pct=range_pos,
        unfilled_bull_fvg=bull_fvg,
        unfilled_bear_fvg=bear_fvg,
        rs_label=rs_label,
        notes=notes,
    )


def compute_all_quant_metrics(
    analyses: list[StockAnalysis],
    kse100_df: Optional[pd.DataFrame] = None,
) -> dict[str, StockQuantMetrics]:
    """Compute StockQuantMetrics keyed by ticker symbol."""
    return {a.symbol: compute_stock_quant_metrics(a, kse100_df) for a in analyses}


def compute_correlation_matrix(
    raw_histories: dict[str, tuple[str, pd.DataFrame]],
    symbols: list[str],
    lookback_days: int = 90,
) -> pd.DataFrame:
    """Pairwise daily return correlation matrix across requested symbols."""
    series_map: dict[str, pd.Series] = {}
    for sym in symbols:
        entry = raw_histories.get(sym)
        if not entry:
            continue
        _, df = entry
        if df is None or len(df) < 25 or "Close" not in df.columns:
            continue
        s = df["Close"].astype(float).pct_change().dropna().tail(lookback_days)
        if len(s) >= 20:
            series_map[sym] = s
    if len(series_map) < 2:
        return pd.DataFrame()
    combined = pd.DataFrame(series_map).dropna(how="all")
    return combined.corr().round(2)


def find_high_correlation_pairs(corr_df: pd.DataFrame, threshold: float = 0.75) -> list[dict[str, object]]:
    """Return symbol pairs with correlation >= threshold (diversification alert)."""
    if corr_df is None or corr_df.empty:
        return []
    cols = list(corr_df.columns)
    pairs: list[dict[str, object]] = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = corr_df.iloc[i, j]
            if pd.notna(val) and abs(float(val)) >= threshold:
                pairs.append(
                    {
                        "Pair": f"{cols[i]} ↔ {cols[j]}",
                        "Correlation": round(float(val), 2),
                        "Risk Note": "High co-movement (concentrated risk)" if float(val) >= threshold else "Strong inverse hedge",
                    }
                )
    pairs.sort(key=lambda x: abs(float(x["Correlation"])), reverse=True)
    return pairs
