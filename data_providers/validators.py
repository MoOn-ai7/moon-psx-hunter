"""Strict OHLCV and symbol/instrument validation utilities for MoON PSX Hunter."""

from __future__ import annotations

from datetime import datetime
from typing import Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from config import ScannerConfig
from models import OHLCVValidationReport

PKT = ZoneInfo("Asia/Karachi")
REQUIRED_OHLCV_COLS = ("Open", "High", "Low", "Close", "Volume")


def validate_ohlcv_dataframe(
    df: Optional[pd.DataFrame],
    symbol: str,
    config: ScannerConfig,
    reference_date: Optional[datetime] = None,
    anomaly_flags: Optional[pd.Series] = None,
) -> tuple[Optional[pd.DataFrame], OHLCVValidationReport]:
    """Validate OHLCV completeness, price relationships, duplicates, gaps, and staleness.

    Returns (validated_df_or_None, OHLCVValidationReport).
    Does NOT fabricate missing OHLCV rows or fill NaN prices.
    """
    sym = str(symbol or "UNKNOWN").upper().strip()
    issues: list[str] = []

    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None, OHLCVValidationReport(
            symbol=sym, is_valid=False, bar_count=0, issues=["No historical OHLCV data returned."]
        )

    missing_cols = [c for c in REQUIRED_OHLCV_COLS if c not in df.columns]
    if missing_cols:
        return None, OHLCVValidationReport(
            symbol=sym,
            is_valid=False,
            bar_count=len(df),
            issues=[f"Missing required OHLCV columns: {', '.join(missing_cols)}"],
        )

    if not isinstance(df.index, pd.DatetimeIndex):
        return None, OHLCVValidationReport(
            symbol=sym,
            is_valid=False,
            bar_count=len(df),
            issues=["OHLCV index is not a valid DatetimeIndex."],
        )

    work = df[list(REQUIRED_OHLCV_COLS)].copy()
    work.index = pd.to_datetime(work.index).tz_localize(None)
    work = work.sort_index()

    # Check and remove exact duplicate trading dates (keep last observation)
    dup_count = int(work.index.duplicated().sum())
    if dup_count > 0:
        issues.append(f"Removed {dup_count} duplicate trading-session date(s).")
        work = work[~work.index.duplicated(keep="last")]

    # Convert to numeric safely
    for col in REQUIRED_OHLCV_COLS:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    finite_mask = np.isfinite(work[list(REQUIRED_OHLCV_COLS)].to_numpy(dtype=float)).all(axis=1)
    pos_price_mask = (work[["Open", "High", "Low", "Close"]] > 0).all(axis=1)
    non_neg_vol_mask = work["Volume"] >= 0
    ohlc_rel_mask = (
        (work["High"] >= work[["Open", "Close", "Low"]].max(axis=1) - 1e-9)
        & (work["Low"] <= work[["Open", "Close", "High"]].min(axis=1) + 1e-9)
    )

    valid_mask = finite_mask & pos_price_mask & non_neg_vol_mask & ohlc_rel_mask
    invalid_count = int((~valid_mask).sum())
    if invalid_count > 0:
        issues.append(f"Rejected {invalid_count} invalid OHLCV bar(s) (NaN, <=0 price, <0 vol, or broken OHLC).")
        work = work.loc[valid_mask].copy()

    if work.empty:
        return None, OHLCVValidationReport(
            symbol=sym,
            is_valid=False,
            bar_count=0,
            duplicate_dates_found=dup_count,
            invalid_rows_rejected=invalid_count,
            issues=issues + ["No valid OHLCV bars remain after validation."],
        )

    # Check missing trading-session gaps (business days between consecutive bars)
    idx_dates = work.index
    largest_gap = 0
    gap_count = 0
    if len(idx_dates) >= 2:
        diffs = np.diff(idx_dates.values.astype("datetime64[D]")).astype(int)
        # Normal weekend is 3 calendar days; Eid/holidays can add 3-6 days -> flag gaps > threshold
        for d in diffs:
            if d > largest_gap:
                largest_gap = int(d)
            if d >= config.max_missing_session_gap_days:
                gap_count += 1
        if gap_count > 0:
            issues.append(
                f"Detected {gap_count} extended calendar gap(s) (>= {config.max_missing_session_gap_days} days; max {largest_gap} days)."
            )

    # Detect suspicious single-session price discontinuities (recent 90 bars)
    recent_close = work["Close"].tail(91)
    pct_jumps = recent_close.pct_change().abs().dropna()
    max_jump = float(pct_jumps.max()) if not pct_jumps.empty else 0.0
    disc_warn = ""
    disc_sev = "NONE"
    if not pct_jumps.empty:
        jump_dt = pct_jumps.idxmax()
        jump_str = jump_dt.strftime("%Y-%m-%d")
        if max_jump >= config.max_single_day_jump_block_pct:
            disc_sev = "CRITICAL"
            disc_warn = (
                f"Large {max_jump * 100:.1f}% single-session jump on {jump_str}; "
                "possible unadjusted split/bonus/rights or data error."
            )
            issues.append(disc_warn)
        elif max_jump >= config.max_single_day_jump_warn_pct:
            disc_sev = "WARN"
            disc_warn = (
                f"{max_jump * 100:.1f}% single-session move on {jump_str} exceeds typical ±10% PSX daily limit; "
                "verify corporate action or price adjustment."
            )
            issues.append(disc_warn)

    # Count provider-flagged anomalies if supplied
    anom_count = 0
    if anomaly_flags is not None and not anomaly_flags.empty:
        try:
            anom_count = int(anomaly_flags.astype(bool).sum())
            if anom_count > 0:
                issues.append(f"Provider flagged {anom_count} anomalous historical bar(s).")
        except Exception:
            pass

    # Compute staleness in business days relative to PKT reference date
    ref_dt = (reference_date or datetime.now(PKT)).date()
    last_bar_date = work.index[-1].date()
    if last_bar_date >= ref_dt:
        stale_bdays = 0
    else:
        stale_bdays = max(0, len(pd.bdate_range(start=last_bar_date, end=ref_dt)) - 1)
    is_stale = stale_bdays > config.max_stale_trading_days
    if is_stale:
        issues.append(
            f"Data is stale: last bar is {last_bar_date.isoformat()} ({stale_bdays} trading days old; max {config.max_stale_trading_days})."
        )

    # Cast Volume cleanly to integer where possible
    work["Volume"] = work["Volume"].round().astype(np.int64)

    report = OHLCVValidationReport(
        symbol=sym,
        is_valid=len(work) > 0,
        bar_count=len(work),
        first_date=work.index[0].strftime("%Y-%m-%d"),
        last_date=last_bar_date.isoformat(),
        duplicate_dates_found=dup_count,
        invalid_rows_rejected=invalid_count,
        missing_session_gaps=gap_count,
        largest_gap_days=largest_gap,
        max_single_day_jump_pct=round(max_jump * 100.0, 2),
        anomaly_flagged_bars=anom_count,
        stale_trading_days=stale_bdays,
        is_stale=is_stale,
        discontinuity_warning=disc_warn,
        discontinuity_severity=disc_sev,
        issues=issues,
    )
    return work, report


def sanitize_strict_ohlcv(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Quick strict validation used by scoring/indicator engines (rejects corrupt frames)."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None
    if not set(REQUIRED_OHLCV_COLS).issubset(df.columns):
        return None
    if not isinstance(df.index, pd.DatetimeIndex):
        return None
    out = df.sort_index().copy()
    if out.index.has_duplicates:
        return None
    vals = out[list(REQUIRED_OHLCV_COLS)].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(vals.to_numpy(dtype=float)).all():
        return None
    if (vals[["Open", "High", "Low", "Close"]] <= 0).any().any() or (vals["Volume"] < 0).any():
        return None
    if (
        (vals["High"] < vals[["Open", "Close", "Low"]].max(axis=1) - 1e-9)
        | (vals["Low"] > vals[["Open", "Close", "High"]].min(axis=1) + 1e-9)
    ).any():
        return None
    return out
