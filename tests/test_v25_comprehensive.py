"""Comprehensive V2.5 automated test suite for MoON PSX Hunter.

All synthetic tests are explicitly marked as synthetic.
Cached real PSX snapshot tests (when .cache/ exists) are labeled separately
and do NOT prove live network availability.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from io import BytesIO
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import openpyxl
import pandas as pd
import pytest

from config import ScannerConfig
from data_providers import (
    SamplePSXProvider,
    classify_instrument_type,
    filter_liquid_quotes,
    get_data_provider,
    validate_ohlcv_dataframe,
)
from data_providers.psx_dps_provider import PSXDPSProvider
from engines.backtester import run_backtest
from engines.indicators import (
    add_all_indicators,
    check_corporate_action_discontinuity,
    compute_adx,
    compute_atr,
    compute_macd,
    compute_mfi,
    compute_obv,
    compute_rsi,
    compute_stoch_rsi,
    compute_vwap,
)
from engines.market_analyzer import analyze_market_condition
from engines.mtf_analyzer import analyze_multi_timeframe
from engines.patterns import detect_patterns
from engines.risk_manager import calculate_position_sizing, estimate_psx_trade_costs
from engines.scanner_pipeline import run_full_psx_scan
from engines.signal_scorer import analyze_single_stock, finalize_market_alignment_and_rank
from engines.support_resistance import analyze_support_resistance
from engines.volume_engine import analyze_volume
from models import DataFreshness, InstrumentType, SignalClass, StockQuote
from storage.database import ScannerDatabase
from storage.report_generator import (
    analyses_to_dataframe,
    export_excel_bytes,
    generate_daily_scan_markdown,
)

PKT = ZoneInfo("Asia/Karachi")


def _make_ohlcv(n: int = 260, seed: int = 42, drift: float = 0.08, vol_base: int = 200_000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=datetime(2026, 12, 24).date(), periods=n)
    close = np.maximum(10.0, 100.0 + np.cumsum(rng.normal(drift, 1.1, n)))
    open_ = close + rng.normal(0, 0.35, n)
    high = np.maximum(open_, close) + rng.uniform(0.2, 1.2, n)
    low = np.minimum(open_, close) - rng.uniform(0.2, 1.2, n)
    low = np.maximum(0.5, low)
    vol = rng.integers(int(vol_base * 0.7), int(vol_base * 1.4), size=n)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}, index=dates)


def _make_quote(symbol: str = "TST", sector: str = "Banks", **kwargs) -> StockQuote:
    defaults = dict(
        symbol=symbol,
        company_name=f"{symbol} Test Ltd",
        sector=sector,
        ldcp=100.0,
        open_price=100.0,
        high_price=103.0,
        low_price=99.0,
        current_price=102.0,
        change=2.0,
        change_pct=2.0,
        volume=250_000,
        turnover_pkr=25_500_000.0,
    )
    defaults.update(kwargs)
    return StockQuote(**defaults)


# ==============================================================================
# 1. DATA VALIDATION TESTS
# ==============================================================================
def test_validate_ohlcv_rejects_broken_bars_and_duplicates():
    cfg = ScannerConfig()
    df = _make_ohlcv(50)
    # Introduce duplicate date, negative price, and broken High < Low
    dup_row = df.iloc[[-1]].copy()
    bad_df = pd.concat([df, dup_row])
    bad_df.iloc[5, bad_df.columns.get_loc("Close")] = -10.0
    bad_df.iloc[10, bad_df.columns.get_loc("High")] = bad_df.iloc[10]["Low"] - 5.0
    cleaned, rep = validate_ohlcv_dataframe(bad_df, "BAD", cfg, reference_date=datetime(2026, 12, 26, tzinfo=PKT))
    assert cleaned is not None
    assert rep.duplicate_dates_found == 1
    assert rep.invalid_rows_rejected == 2
    assert rep.bar_count == 48
    assert not rep.is_stale


def test_validate_ohlcv_detects_discontinuity_and_staleness():
    cfg = ScannerConfig(max_single_day_jump_warn_pct=0.12, max_single_day_jump_block_pct=0.25, max_stale_trading_days=5)
    df = _make_ohlcv(40)
    # Inject 35% price jump
    df.iloc[-5:, df.columns.get_loc("Open")] *= 1.35
    df.iloc[-5:, df.columns.get_loc("High")] *= 1.35
    df.iloc[-5:, df.columns.get_loc("Low")] *= 1.35
    df.iloc[-5:, df.columns.get_loc("Close")] *= 1.35
    _, rep = validate_ohlcv_dataframe(df, "JUMP", cfg, reference_date=datetime(2027, 2, 1, tzinfo=PKT))
    assert rep.discontinuity_severity == "CRITICAL"
    assert rep.max_single_day_jump_pct >= 25.0
    assert rep.is_stale


# ==============================================================================
# 2. UNIVERSE & INSTRUMENT VERIFICATION TESTS
# ==============================================================================
def test_instrument_classification_filters_non_ordinary_securities():
    assert classify_instrument_type("786R", "INV. BANKS", "", "") == InstrumentType.RIGHTS_ISSUE
    assert classify_instrument_type("MZNPETF", "EXCHANGE TRADED FUNDS", "Meezan Pakistan ETF", "ALLSHR") == InstrumentType.ETF
    assert classify_instrument_type("JSCLPS", "INVESTMENT", "JS Corp Preference", "ALLSHR") == InstrumentType.PREFERENCE
    assert classify_instrument_type("GOPSUKUK1", "DEBT", "", "") == InstrumentType.DEBT_TFC
    assert classify_instrument_type("KSE100", "", "", "") == InstrumentType.INDEX
    assert classify_instrument_type("MEBL", "COMMERCIAL BANKS", "Meezan Bank Ltd", "ALLSHR,KSE100") == InstrumentType.ORDINARY_SHARE

    cfg = ScannerConfig(max_symbols_to_scan=10)
    quotes = [
        _make_quote("MEBL", listed_in="ALLSHR,KSE100"),
        _make_quote("786R", instrument_type=InstrumentType.RIGHTS_ISSUE.value),
        _make_quote("AASM", badge="NC"),
        _make_quote("HALT", is_suspended=True),
        _make_quote("PENNY", current_price=2.0),
    ]
    kept, excluded = filter_liquid_quotes(quotes, cfg)
    assert [q.symbol for q in kept] == ["MEBL"]
    assert len(excluded) == 4


def test_live_mode_never_silently_substitutes_sample_data():
    cfg = ScannerConfig(data_mode="live_dps")
    provider, note = get_data_provider(cfg, requested_mode="live_dps")
    assert isinstance(provider, PSXDPSProvider)
    assert "no simulated fallback" in note.lower()


# ==============================================================================
# 3. TECHNICAL INDICATORS TESTS
# ==============================================================================
def test_indicators_math_and_warmup_integrity():
    df = _make_ohlcv(260)
    enr = add_all_indicators(df)
    # Warm-up bars must remain NaN (no backfill/neutral padding)
    assert pd.isna(enr["SMA_200"].iloc[100])
    assert pd.isna(enr["RSI_14"].iloc[5])
    assert pd.notna(enr["SMA_200"].iloc[-1])
    assert 0.0 <= float(enr["RSI_14"].iloc[-1]) <= 100.0
    assert 0.0 <= float(enr["MFI_14"].iloc[-1]) <= 100.0
    assert float(enr["BB_Upper"].iloc[-1]) >= float(enr["BB_Middle"].iloc[-1]) >= float(enr["BB_Lower"].iloc[-1])
    # RVOL must NOT include current bar in baseline
    manual_base = df["Volume"].iloc[-21:-1].mean()
    assert math.isclose(float(enr["VOL_SMA_20"].iloc[-1]), manual_base, rel_tol=1e-6)
    # VWAP returns None for EOD / empty intraday
    assert compute_vwap(None) is None
    # Corporate action check tiers
    msg, sev = check_corporate_action_discontinuity(df)
    assert sev == "NONE" and msg == ""


# ==============================================================================
# 4. SUPPORT/RESISTANCE, VOLUME, PATTERNS & MTF TESTS
# ==============================================================================
def test_sr_volume_patterns_mtf_no_fabrication():
    df = _make_ohlcv(260, drift=0.15)
    enr = add_all_indicators(df)
    sr = analyze_support_resistance(enr)
    assert sr.nearest_support > 0
    assert sr.nearest_resistance >= float(enr["Close"].iloc[-1])  # never invents 2*ATR fake ceiling
    vol = analyze_volume(enr, sr.breakout_level)
    assert 0.0 <= vol.buying_pressure_score <= 100.0
    assert vol.pressure_label in {"STRONG BUYING", "ACCUMULATION", "NEUTRAL", "DISTRIBUTION / SELLING"}
    pats = detect_patterns(enr, sr)
    assert isinstance(pats, list)

    # Zero-volume data produces NEUTRAL / 0.0 RVOL cleanly
    zero_df = enr.copy()
    zero_df["Volume"] = 0
    zvol = analyze_volume(zero_df, sr.breakout_level)
    assert zvol.rvol == 0.0 and zvol.pressure_label == "NEUTRAL"

    # MTF never treats unavailable intraday or short monthly as bullish
    mtf, _ = analyze_multi_timeframe(df, intraday_1h=None, intraday_4h=None)
    assert mtf["1H"].available is False and mtf["1H"].trend == "UNAVAILABLE"
    assert mtf["4H"].available is False and mtf["4H"].trend == "UNAVAILABLE"
    assert mtf["Monthly"].available is False and mtf["Monthly"].trend == "UNAVAILABLE"


# ==============================================================================
# 5. SCORING ENGINE, MARKET ANALYSIS & SIGNAL SAFEGUARDS TESTS
# ==============================================================================
def test_scoring_rubric_sum_and_bearish_or_unavailable_safeguards():
    cfg = ScannerConfig()
    df = _make_ohlcv(280, seed=7, drift=0.22, vol_base=300_000)
    q = _make_quote("BULL", "Banks")
    a = analyze_single_stock(q, df, cfg)
    assert a is not None
    sb = a.score_breakdown
    # Verify individual category caps match exact 100-point rubric
    assert 0.0 <= sb.trend_strength <= 15.0
    assert 0.0 <= sb.support_resistance <= 15.0
    assert 0.0 <= sb.volume_confirmation <= 20.0
    assert 0.0 <= sb.rsi_macd_momentum <= 15.0
    assert 0.0 <= sb.chart_patterns <= 10.0
    assert 0.0 <= sb.accumulation_signals <= 10.0
    assert 0.0 <= sb.risk_reward <= 10.0
    assert 0.0 <= sb.market_alignment <= 5.0
    cat_sum = round(
        sb.trend_strength + sb.support_resistance + sb.volume_confirmation + sb.rsi_macd_momentum
        + sb.chart_patterns + sb.accumulation_signals + sb.risk_reward + sb.market_alignment,
        1,
    )
    assert math.isclose(cat_sum, a.total_score, abs_tol=0.2)

    # Missing KSE-100 must yield DATA UNAVAILABLE market regime & withhold BUY signals
    mkt_unavail = analyze_market_condition([q], [a], None, None, cfg)
    assert mkt_unavail.regime == "DATA UNAVAILABLE"
    ranked = finalize_market_alignment_and_rank([a], mkt_unavail, cfg)
    assert ranked[0].signal not in (SignalClass.STRONG_BUY, SignalClass.BUY_ON_CONFIRMATION, SignalClass.SUPPORT_REVERSAL)


def test_critical_discontinuity_blocks_buy_signal():
    cfg = ScannerConfig()
    df = _make_ohlcv(260, seed=11, drift=0.2)
    df.iloc[-10:, df.columns.get_loc("Open")] *= 1.40
    df.iloc[-10:, df.columns.get_loc("High")] *= 1.40
    df.iloc[-10:, df.columns.get_loc("Low")] *= 1.40
    df.iloc[-10:, df.columns.get_loc("Close")] *= 1.40
    a = analyze_single_stock(_make_quote("DISC"), df, cfg)
    assert a is not None
    assert a.signal == SignalClass.WAIT_NO_TRADE
    assert "VERIFY CORPORATE ACTION" in a.actionability


# ==============================================================================
# 6. RISK MANAGEMENT TESTS
# ==============================================================================
def test_risk_manager_never_exceeds_budget_and_enforces_caps():
    cfg = ScannerConfig()
    # Normal valid trade
    res = calculate_position_sizing(
        capital_pkr=1_000_000,
        risk_pct=1.0,
        entry_price=100.0,
        stop_loss=95.0,
        target_1=115.0,
        target_2=125.0,
        avg_daily_volume=500_000,
        distance_to_resistance_pct=15.0,
        config=cfg,
        slippage_pct=0.002,
        max_position_exposure_pct=20.0,
    )
    assert res.recommended_shares > 0
    assert res.actual_risk_pkr <= res.max_risk_pkr + 1e-6
    assert res.position_pct_of_capital <= 20.01

    # Sector cap exhausted -> 0 shares (NEVER forces 100 shares!)
    capped = calculate_position_sizing(
        capital_pkr=1_000_000,
        risk_pct=1.0,
        entry_price=100.0,
        stop_loss=95.0,
        target_1=115.0,
        target_2=125.0,
        avg_daily_volume=500_000,
        distance_to_resistance_pct=15.0,
        config=cfg,
        existing_sector_exposure_pkr=400_000,
        max_sector_exposure_pct=35.0,
    )
    assert capped.recommended_shares == 0
    assert not capped.min_trade_ok

    # Invalid stop >= entry -> 0 shares
    bad = calculate_position_sizing(1_000_000, 1.0, 100.0, 105.0, 115.0, 120.0, 500_000, 10.0, cfg)
    assert bad.recommended_shares == 0


# ==============================================================================
# 7. END-TO-END SCAN, DATABASE, BACKTESTER & REPORTS (SAMPLE MODE)
# ==============================================================================
def test_end_to_end_sample_scan_backtest_db_and_reports(tmp_path: Path):
    cfg = ScannerConfig(data_mode="sample", max_symbols_to_scan=20, db_path=tmp_path / "test.db")
    provider = SamplePSXProvider(include_intraday=True)
    scan = run_full_psx_scan(provider, cfg, fetch_intraday=True)
    assert scan.quality_meta.freshness == DataFreshness.SAMPLE_SIMULATED
    assert len(scan.all_analyses) > 0
    assert all(0 <= a.total_score <= 100 for a in scan.all_analyses)
    # Buy watchlist must never contain WAIT or AVOID
    for b in scan.buy_watchlist:
        assert b.signal in (SignalClass.STRONG_BUY, SignalClass.BUY_ON_CONFIRMATION, SignalClass.SUPPORT_REVERSAL)

    # Database save, migration safety, open/close trade with fees, NaN for missing prices
    db = ScannerDatabase(cfg.db_path)
    run_id = db.save_scan(scan)
    assert run_id >= 1
    assert len(db.get_scan_runs()) == 1
    perf = db.get_historical_signal_performance({})
    if not perf.empty:
        assert perf["latest_price"].isna().all()
        assert perf["return_since_signal_pct"].isna().all()

    with pytest.raises(ValueError):
        db.add_watchlist_trade("ZERO", "Zero", "LONG", "A", "BUY", 100, 95, 110, 0)

    tid = db.add_watchlist_trade("MEBL", "Meezan", "LONG", "A+", "BUY ON CONFIRMATION", 200.0, 190.0, 225.0, 100, sector="Banks", config=cfg)
    dep, sec_map = db.get_open_exposure_summary()
    assert math.isclose(dep, 20_000.0)
    assert math.isclose(sec_map["Banks"], 20_000.0)
    db.close_watchlist_trade(tid, 210.0, config=cfg)
    closed = [t for t in db.get_watchlist_trades() if t["status"] == "CLOSED"][0]
    expected_net = round((210.0 - 200.0) * 100 - estimate_psx_trade_costs(100, 200.0, cfg) - estimate_psx_trade_costs(100, 210.0, cfg), 2)
    assert math.isclose(closed["realized_pnl_pkr"], expected_net, abs_tol=0.05)

    # Backtester chronological & walk-forward checks
    bt = run_backtest(scan.raw_histories, cfg, initial_capital_pkr=1_000_000, risk_pct=1.0, kse100_df=scan.kse100_history)
    assert bt.max_drawdown_pct >= 0.0
    assert "Survivorship bias" in " ".join(bt.data_limitations)
    assert isinstance(bt.in_sample_stats, dict) and isinstance(bt.out_of_sample_stats, dict)

    # Empty backtest safe
    bt_empty = run_backtest({}, cfg)
    assert bt_empty.total_trades == 0

    # Reports: Markdown, DataFrame, Excel workbook
    md = generate_daily_scan_markdown(scan)
    assert "MoON PSX HUNTER V2.5" in md
    assert "NOT financial advice" in md
    df = analyses_to_dataframe(scan.all_analyses)
    assert "As-Of Date" in df.columns and "Freshness" in df.columns
    xlsx_bytes = export_excel_bytes(scan)
    wb = openpyxl.load_workbook(BytesIO(xlsx_bytes))
    assert "Data_Quality_Summary" in wb.sheetnames
    assert "Full_PSX_Scan" in wb.sheetnames


# ==============================================================================
# 8. CACHED REAL PSX SNAPSHOT REGRESSION TEST (OFFLINE, NO NETWORK CLAIMED)
# ==============================================================================
def test_cached_real_psx_snapshot_validation_if_available():
    cache_dir = Path(__file__).resolve().parent.parent / ".cache"
    mebl_path = cache_dir / "live_hist_MEBL_365.json"
    kse_path = cache_dir / "live_hist_KSE100_365.json"
    scr_path = cache_dir / "live_psx_screener_all.json"
    if not (mebl_path.exists() and kse_path.exists() and scr_path.exists()):
        pytest.skip("No cached real PSX snapshot present.")

    scr_rows = json.loads(scr_path.read_text(encoding="utf-8"))
    # Confirm real rights issue '786R' and 'NC' badge are excluded properly
    r786 = next((r for r in scr_rows if r.get("symbol") == "786R"), None)
    if r786:
        inst = classify_instrument_type(r786["symbol"], r786.get("sector_name", ""), "", r786.get("listed_in", ""))
        assert inst == InstrumentType.RIGHTS_ISSUE

    raw_mebl = json.loads(mebl_path.read_text(encoding="utf-8"))
    df_mebl = pd.DataFrame(
        [
            {"Date": pd.to_datetime(r["date"]), "Open": r["open"], "High": r["high"], "Low": r["low"], "Close": r["close"], "Volume": r["volume"]}
            for r in raw_mebl
        ]
    ).set_index("Date")
    cfg = ScannerConfig()
    v_df, rep = validate_ohlcv_dataframe(df_mebl, "MEBL", cfg, reference_date=datetime(2026, 12, 26, tzinfo=PKT))
    assert v_df is not None and rep.is_valid
    assert len(v_df) >= 200
    a = analyze_single_stock(_make_quote("MEBL", sector="Banks", current_price=float(v_df["Close"].iloc[-1])), v_df, cfg)
    assert a is not None
    assert 0 <= a.total_score <= 100
    assert a.data_as_of_date == v_df.index[-1].strftime("%Y-%m-%d")


# ==============================================================================
# 9. QUANT ANALYTICS & SECTOR CLASSIFICATION REGRESSION TESTS
# ==============================================================================
def test_holding_company_sector_fix_and_quant_analytics():
    from data_providers.universe import normalize_sector
    from engines.quant_analytics import (
        compute_correlation_matrix,
        compute_stock_quant_metrics,
        find_high_correlation_pairs,
    )

    # ENGROH must NOT be classified as Banks
    assert normalize_sector("INV. BANKS / INV. COS. / SECURITIES COS.", "ENGROH") == "Fertilizer"
    assert normalize_sector("INV. BANKS / INV. COS. / SECURITIES COS.", "UNKNOWNCO") == "Other"
    assert normalize_sector("COMMERCIAL BANKS", "MEBL") == "Banks"

    cfg = ScannerConfig()
    df_stock = _make_ohlcv(260, seed=101, drift=0.20)
    df_idx = _make_ohlcv(260, seed=202, drift=0.05)
    a = analyze_single_stock(_make_quote("QLT", sector="Technology"), df_stock, cfg)
    assert a is not None

    qm = compute_stock_quant_metrics(a, df_idx)
    assert qm.rs_60d_pct is not None
    assert qm.beta_60d is not None
    assert qm.var_95_daily_pct is not None and qm.var_95_daily_pct >= 0.0
    assert qm.cvar_95_daily_pct is not None and qm.cvar_95_daily_pct >= qm.var_95_daily_pct
    assert qm.max_drawdown_pct is not None and qm.max_drawdown_pct >= 0.0
    assert qm.squeeze_status in {"SQUEEZE ON", "FIRED BULLISH", "FIRED BEARISH", "NORMAL"}
    assert qm.range_position_pct is not None and 0.0 <= qm.range_position_pct <= 100.0

    # Without benchmark: honestly omits RS/beta
    qm_nobm = compute_stock_quant_metrics(a, None)
    assert qm_nobm.rs_60d_pct is None and qm_nobm.beta_60d is None
    assert qm_nobm.rs_label == "NO BENCHMARK"

    # Correlation & high-correlation pair alert
    df_dup = df_stock.copy()
    raw_h = {"AAA": ("Banks", df_stock), "BBB": ("Banks", df_dup), "CCC": ("Tech", df_idx)}
    corr = compute_correlation_matrix(raw_h, ["AAA", "BBB", "CCC"], lookback_days=90)
    assert corr.shape == (3, 3)
    assert math.isclose(float(corr.loc["AAA", "BBB"]), 1.0, abs_tol=0.01)
    hi = find_high_correlation_pairs(corr, threshold=0.75)
    assert any("AAA" in p["Pair"] and "BBB" in p["Pair"] for p in hi)
