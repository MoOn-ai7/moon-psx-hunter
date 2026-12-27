"""Typed domain models for MoON PSX Hunter V2.5."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional
import pandas as pd


class DataFreshness(str, Enum):
    LIVE_INTRADAY = "LIVE / INTRADAY"
    DELAYED = "LIVE / DELAYED"
    END_OF_DAY = "END-OF-DAY (EOD)"
    DATA_UNAVAILABLE = "DATA UNAVAILABLE"
    SAMPLE_SIMULATED = "SAMPLE / SIMULATION (NOT LIVE)"


class InstrumentType(str, Enum):
    ORDINARY_SHARE = "ORDINARY_SHARE"
    RIGHTS_ISSUE = "RIGHTS_ISSUE"
    ETF = "ETF"
    PREFERENCE = "PREFERENCE"
    DEBT_TFC = "DEBT_TFC"
    INDEX = "INDEX"
    UNKNOWN = "UNKNOWN"


class SignalClass(str, Enum):
    STRONG_BUY = "STRONG BUY SETUP"
    BUY_ON_CONFIRMATION = "BUY ON CONFIRMATION"
    SUPPORT_REVERSAL = "SUPPORT REVERSAL"
    BREAKOUT_WATCHLIST = "BREAKOUT WATCHLIST"
    WAIT_NO_TRADE = "WAIT / NO TRADE"
    AVOID_BEARISH = "AVOID / BEARISH"


class GradeTier(str, Enum):
    A_PLUS_PLUS = "A++"
    A_PLUS = "A+"
    A = "A"
    B = "B"
    AVOID = "AVOID"


@dataclass
class OHLCVValidationReport:
    symbol: str
    is_valid: bool
    bar_count: int
    first_date: Optional[str] = None
    last_date: Optional[str] = None
    duplicate_dates_found: int = 0
    invalid_rows_rejected: int = 0
    missing_session_gaps: int = 0
    largest_gap_days: int = 0
    max_single_day_jump_pct: float = 0.0
    anomaly_flagged_bars: int = 0
    stale_trading_days: int = 0
    is_stale: bool = False
    discontinuity_warning: str = ""
    discontinuity_severity: str = "NONE"  # NONE | WARN | CRITICAL
    issues: list[str] = field(default_factory=list)


@dataclass
class DataQualityMeta:
    source_name: str
    freshness: DataFreshness
    last_updated: datetime
    is_live_market_open: bool
    has_intraday_ohlcv: bool
    corporate_action_adjusted: bool
    notes: list[str] = field(default_factory=list)
    underlying_data_date: Optional[str] = None
    observed_ohlc_count: int = 0
    proxy_volume_count: int = 0
    failed_symbols_count: int = 0
    rejected_symbols_count: int = 0
    stale_warning: str = ""


@dataclass
class StockQuote:
    symbol: str
    company_name: str
    sector: str
    ldcp: float
    open_price: float
    high_price: float
    low_price: float
    current_price: float
    change: float
    change_pct: float
    volume: int
    turnover_pkr: float
    is_suspended: bool = False
    corporate_action_flag: str = ""
    pe_ratio: Optional[float] = None
    dividend_yield: Optional[float] = None
    market_cap_pkr: Optional[float] = None
    change_1y_pct: Optional[float] = None
    instrument_type: str = InstrumentType.ORDINARY_SHARE.value
    listed_in: str = ""
    badge: str = ""
    volume_is_avg_30d_proxy: bool = False
    ohlc_is_observed: bool = True
    data_timestamp: Optional[str] = None
    free_float: Optional[float] = None


@dataclass
class SupportResistanceResult:
    major_supports: list[float]
    minor_supports: list[float]
    major_resistances: list[float]
    minor_resistances: list[float]
    demand_zones: list[tuple[float, float]]
    supply_zones: list[tuple[float, float]]
    swing_highs: list[float]
    swing_lows: list[float]
    dynamic_supports: dict[str, float]
    nearest_support: float
    nearest_resistance: float
    distance_to_support_pct: float
    distance_to_resistance_pct: float
    is_near_support: bool
    is_support_retest: bool
    breakout_level: float
    breakdown_level: float


@dataclass
class VolumeAnalysisResult:
    current_volume: int
    avg_volume_20d: float
    rvol: float
    is_unusual_volume: bool
    is_volume_spike: bool
    buying_pressure_score: float
    pressure_label: str
    clv: float
    up_down_vol_ratio_20d: float
    cmf_20: float
    obv_trend: str
    volume_price_divergence: str
    accumulation_detected: bool
    institutional_signal: bool
    breakout_volume_confirmed: bool


@dataclass
class PatternMatch:
    name: str
    status: str
    bias: str
    breakout_price: Optional[float]
    invalidation_price: Optional[float]
    description: str


@dataclass
class TimeframeSummary:
    timeframe: str
    available: bool
    trend: str
    ema20_above_sma50: Optional[bool]
    rsi: Optional[float]
    macd_bullish: Optional[bool]
    note: str = ""


@dataclass
class ScoreBreakdown:
    trend_strength: float
    support_resistance: float
    volume_confirmation: float
    rsi_macd_momentum: float
    chart_patterns: float
    accumulation_signals: float
    risk_reward: float
    market_alignment: float
    total_score: float


@dataclass
class StockAnalysis:
    rank: int
    symbol: str
    company_name: str
    sector: str
    scan_timestamp: datetime
    current_price: float
    change_pct: float
    volume: int
    avg_volume_20d: float
    rvol: float
    rsi_14: float
    macd: float
    macd_signal: float
    macd_hist: float
    ema_9: float
    ema_20: float
    sma_50: float
    sma_100: float
    sma_200: float
    bb_upper: float
    bb_middle: float
    bb_lower: float
    vwap: Optional[float]
    atr_14: float
    adx_14: float
    stoch_rsi_k: float
    stoch_rsi_d: float
    obv: float
    mfi_14: float
    sr: SupportResistanceResult
    vol: VolumeAnalysisResult
    patterns: list[PatternMatch]
    mtf: dict[str, TimeframeSummary]
    horizon: str
    signal: SignalClass
    grade: GradeTier
    ui_color: str
    actionability: str
    entry_low: float
    entry_high: float
    confirmation_price: float
    support_level: float
    resistance_level: float
    stop_loss: float
    target_1: float
    target_2: float
    target_3: float
    risk_reward_ratio: float
    expected_holding_period: str
    score_breakdown: ScoreBreakdown
    total_score: float
    technical_justification: list[str]
    warnings: list[str]
    sparkline_closes: list[float]
    corporate_action_warning: str = ""
    pe_ratio: Optional[float] = None
    dividend_yield: Optional[float] = None
    market_cap_pkr: Optional[float] = None
    change_1y_pct: Optional[float] = None
    corporate_action_flag: str = ""
    data_source: str = ""
    data_freshness: str = ""
    data_as_of_date: str = ""
    validation_notes: list[str] = field(default_factory=list)
    bullish_confirmations_count: int = 0
    is_breakout_confirmed: bool = False
    df: Optional[pd.DataFrame] = field(default=None, repr=False)


@dataclass
class SectorPerformance:
    sector: str
    stock_count: int
    advancers: int
    decliners: int
    avg_change_pct: float
    relative_strength_vs_kse100: float
    avg_rvol: float
    bullish_pct: float
    top_symbol: str
    top_score: float
    status: str


@dataclass
class MarketCondition:
    timestamp: datetime
    kse100_close: float
    kse100_change_pct: float
    kse100_trend: str
    kse100_rsi: float
    kse30_close: Optional[float]
    kse30_change_pct: Optional[float]
    kse30_trend: str
    advancers: int
    decliners: int
    unchanged: int
    ad_ratio: float
    pct_above_sma50: float
    market_volume: int
    market_volume_ratio: float
    regime: str
    regime_score: float
    strongest_sectors: list[str]
    weakest_sectors: list[str]
    sector_table: list[SectorPerformance]
    summary_notes: list[str]


@dataclass
class RiskSizingResult:
    capital_pkr: float
    risk_pct: float
    max_risk_pkr: float
    entry_price: float
    stop_loss: float
    risk_per_share_pkr: float
    recommended_shares: int
    position_value_pkr: float
    position_pct_of_capital: float
    actual_risk_pkr: float
    estimated_entry_costs_pkr: float
    estimated_exit_costs_pkr: float
    total_roundtrip_costs_pkr: float
    net_profit_t1_pkr: float
    net_profit_t2_pkr: float
    net_loss_sl_pkr: float
    liquidity_pct_of_20d_vol: float
    liquidity_ok: bool
    rr_ok: bool
    flags: list[str]
    available_capital_pkr: float = 0.0
    slippage_pct: float = 0.0
    estimated_slippage_pkr: float = 0.0
    max_position_exposure_pct: float = 100.0
    max_sector_exposure_pct: float = 100.0
    max_portfolio_exposure_pct: float = 100.0
    projected_sector_exposure_pct: float = 0.0
    projected_portfolio_exposure_pct: float = 0.0
    exposure_ok: bool = True
    min_trade_ok: bool = True
    sizing_cap_reason: str = ""


@dataclass
class BacktestTrade:
    symbol: str
    sector: str
    setup_type: str
    signal_date: str
    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    stop_loss: float
    target_price: float
    shares: int
    gross_pnl_pkr: float
    costs_pkr: float
    net_pnl_pkr: float
    return_pct: float
    exit_reason: str
    holding_days: int
    regime: str = "UNKNOWN"
    slippage_pct: float = 0.0


@dataclass
class BacktestSummary:
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate_pct: float
    avg_profit_pkr: float
    avg_loss_pkr: float
    avg_win_pct: float
    avg_loss_pct: float
    profit_factor: float
    max_drawdown_pct: float
    total_net_pnl_pkr: float
    total_return_pct: float
    final_capital_pkr: float
    by_sector: dict[str, dict[str, Any]]
    by_strategy: dict[str, dict[str, Any]]
    equity_curve: pd.DataFrame
    trades: list[BacktestTrade]
    disclaimer: str
    expectancy_pkr: float = 0.0
    expectancy_r: float = 0.0
    sharpe_ratio: Optional[float] = None
    calmar_ratio: Optional[float] = None
    avg_holding_days: float = 0.0
    by_regime: dict[str, dict[str, Any]] = field(default_factory=dict)
    in_sample_stats: dict[str, Any] = field(default_factory=dict)
    out_of_sample_stats: dict[str, Any] = field(default_factory=dict)
    walk_forward_splits: list[dict[str, Any]] = field(default_factory=list)
    data_limitations: list[str] = field(default_factory=list)
