"""Concurrent, thread-safe PSX scanning pipeline for MoON PSX Hunter V2.5."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import logging
from typing import Callable, Optional

import pandas as pd

from config import ScannerConfig
from data_providers.base import MarketDataProvider
from data_providers.universe import filter_liquid_quotes
from data_providers.validators import validate_ohlcv_dataframe
from models import DataQualityMeta, MarketCondition, SignalClass, StockAnalysis, StockQuote
from .market_analyzer import analyze_market_condition
from .signal_scorer import analyze_single_stock, finalize_market_alignment_and_rank

logger = logging.getLogger("psx_hunter.pipeline")


@dataclass
class FullScanOutput:
    quality_meta: DataQualityMeta
    market: MarketCondition
    all_analyses: list[StockAnalysis]
    buy_watchlist: list[StockAnalysis]
    excluded_stocks: list[dict[str, str]]
    raw_histories: dict[str, tuple[str, pd.DataFrame]]
    kse100_history: Optional[pd.DataFrame] = None
    scan_warnings: list[str] = field(default_factory=list)


def run_full_psx_scan(
    provider: MarketDataProvider,
    config: ScannerConfig,
    fetch_intraday: bool = False,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> FullScanOutput:
    """Execute end-to-end PSX scan; never pads watchlist or hides critical provider failures."""
    if progress_cb:
        progress_cb(0.05, "Fetching PSX market universe...")

    all_quotes = provider.get_market_watch()
    if not all_quotes:
        raise ValueError("DATA UNAVAILABLE: No market-watch quotes received; cannot perform a valid scan.")

    liquid_quotes, excluded = filter_liquid_quotes(all_quotes, config)
    if not liquid_quotes:
        raise ValueError("No ordinary shares passed the preliminary liquidity & instrument filter.")

    if progress_cb:
        progress_cb(0.15, f"Fetching KSE-100 / KSE-30 indices and scanning {len(liquid_quotes)} stocks...")

    kse100_df = provider.get_index_history("KSE100", days=config.history_days)
    kse30_df = provider.get_index_history("KSE30", days=config.history_days)
    qmeta = provider.get_quality_meta()

    scan_warnings: list[str] = []
    if kse100_df is None or len(kse100_df) < 50:
        scan_warnings.append("KSE-100 index history unavailable or < 50 bars; market regime will be DATA UNAVAILABLE.")

    raw_histories: dict[str, tuple[str, pd.DataFrame]] = {}
    analyses: list[StockAnalysis] = []
    failed_count = 0

    def process(q: StockQuote):
        try:
            df = provider.get_historical_ohlcv(q.symbol, days=config.history_days)
            if df is None or len(df) < max(200, config.min_history_bars):
                return q, pd.DataFrame(), None, f"Insufficient historical OHLCV (< {max(200, config.min_history_bars)} bars)", False

            # Validate OHLCV frame strictly (catches bad data even from custom/mock providers)
            validated_df, vrep = validate_ohlcv_dataframe(df, q.symbol, config)
            if validated_df is None or len(validated_df) < max(200, config.min_history_bars):
                issue_str = "; ".join(vrep.issues[:2]) if vrep.issues else "Insufficient valid bars"
                return q, pd.DataFrame(), None, f"Data validation failed: {issue_str}", False

            h1 = provider.get_intraday_ohlcv(q.symbol, "1h") if fetch_intraday else None
            h4 = provider.get_intraday_ohlcv(q.symbol, "4h") if fetch_intraday else None
            analysis = analyze_single_stock(
                q,
                validated_df,
                config=config,
                intraday_1h=h1,
                intraday_4h=h4,
                quality_meta=qmeta,
                validation_notes=vrep.issues,
            )
            if analysis is None:
                return q, validated_df, None, "Did not pass indicator-readiness or 20-day liquidity floor", False
            return q, validated_df, analysis, "", False
        except Exception as exc:
            logger.warning("Failed analyzing %s: %s", q.symbol, exc)
            return q, pd.DataFrame(), None, f"Analysis error ({type(exc).__name__})", True

    total = len(liquid_quotes)
    workers = max(1, int(config.max_workers))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(process, q) for q in liquid_quotes]
        for completed, future in enumerate(as_completed(futures), start=1):
            q, df, analysis, reason, failed = future.result()
            if failed:
                failed_count += 1
            if not df.empty:
                raw_histories[q.symbol] = (q.sector, df)
            if analysis is not None:
                analyses.append(analysis)
            else:
                excluded.append({"symbol": q.symbol, "reason": reason})
            if progress_cb and (completed % 4 == 0 or completed == total):
                progress_cb(0.15 + 0.70 * completed / total, f"Analyzed {completed}/{total} stocks...")

    # Refresh quality_meta after OHLCV fetches so underlying_data_date reflects real bars
    qmeta = provider.get_quality_meta()
    qmeta.failed_symbols_count = max(qmeta.failed_symbols_count, failed_count)
    qmeta.rejected_symbols_count = len(excluded)
    if failed_count > 0:
        scan_warnings.append(f"{failed_count} stock(s) encountered unexpected processing errors and were excluded.")

    if not analyses and failed_count == total:
        raise RuntimeError(
            "DATA UNAVAILABLE: All symbols failed during analysis. Check network/provider status and logs."
        )

    if progress_cb:
        progress_cb(0.90, "Computing market regime, sector strength, and final rankings...")

    market = analyze_market_condition(all_quotes, analyses, kse100_df, kse30_df, config)
    ranked = finalize_market_alignment_and_rank(analyses, market, config)

    # Ensure every StockAnalysis displays the final refreshed data quality metadata
    for a in ranked:
        a.data_source = qmeta.source_name
        a.data_freshness = qmeta.freshness.value
        if not a.data_as_of_date and qmeta.underlying_data_date:
            a.data_as_of_date = qmeta.underlying_data_date

    qualifying_buys = [
        a
        for a in ranked
        if a.signal in (SignalClass.STRONG_BUY, SignalClass.BUY_ON_CONFIRMATION, SignalClass.SUPPORT_REVERSAL)
        and a.total_score >= config.buy_confirm_min_score
        and a.actionability in ("ACTIONABLE SETUP", "ACTIONABLE NOW", "WAIT FOR CONFIRMATION")
    ]
    buy_watchlist = qualifying_buys[: max(0, int(config.max_watchlist_picks))]

    if progress_cb:
        progress_cb(1.0, f"Scan complete: {len(ranked)} ranked, {len(buy_watchlist)} qualifying buy setups.")

    return FullScanOutput(
        quality_meta=qmeta,
        market=market,
        all_analyses=ranked,
        buy_watchlist=buy_watchlist,
        excluded_stocks=excluded,
        raw_histories=raw_histories,
        kse100_history=kse100_df,
        scan_warnings=scan_warnings,
    )
