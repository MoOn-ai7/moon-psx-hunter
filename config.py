"""Central configuration for MoON PSX Hunter V2.5."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from logging.handlers import RotatingFileHandler
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def configure_logging(log_file: Path | None = None, level: str = "INFO") -> None:
    """Configure thread-safe application logging once without duplicating handlers."""
    root = logging.getLogger("psx_hunter")
    if root.handlers:
        return
    lvl = getattr(logging, str(level or "INFO").upper(), logging.INFO)
    root.setLevel(lvl)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(threadName)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    root.addHandler(stream_handler)

    if log_file is not None:
        try:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                log_file, maxBytes=2_000_000, backupCount=2, encoding="utf-8"
            )
            file_handler.setFormatter(fmt)
            root.addHandler(file_handler)
        except OSError:
            pass


@dataclass
class ScannerConfig:
    """Configuration values for data providers, validation, scoring, risk, and backtesting."""

    app_name: str = "MoON PSX Hunter"
    app_version: str = "2.5.0"

    # Paths
    base_dir: Path = BASE_DIR
    db_path: Path = Path(os.getenv("PSX_DB_PATH", str(BASE_DIR / "psx_scanner.db")))
    cache_dir: Path = Path(os.getenv("PSX_CACHE_DIR", str(BASE_DIR / ".cache")))
    reports_dir: Path = Path(os.getenv("PSX_REPORTS_DIR", str(BASE_DIR / "reports")))
    log_file: Path = Path(os.getenv("PSX_LOG_FILE", str(BASE_DIR / "psx_scanner.log")))
    log_level: str = os.getenv("PSX_LOG_LEVEL", "INFO")

    # Data provider settings
    data_mode: str = os.getenv("PSX_DATA_MODE", "auto")  # auto | live_dps | sample
    dps_base_url: str = os.getenv("PSX_DPS_URL", "https://dps.psx.com.pk")
    psxdata_api_url: str = os.getenv("PSX_API_URL", "https://psxdata-api.fastapicloud.dev")
    request_timeout_sec: int = int(os.getenv("PSX_REQUEST_TIMEOUT", "8"))
    max_retries: int = int(os.getenv("PSX_MAX_RETRIES", "1"))
    retry_backoff_sec: float = float(os.getenv("PSX_RETRY_BACKOFF", "0.3"))
    max_workers: int = int(os.getenv("PSX_MAX_WORKERS", "3"))
    rate_limit_delay_sec: float = float(os.getenv("PSX_RATE_DELAY", "0.08"))
    cache_ttl_minutes: int = int(os.getenv("PSX_CACHE_TTL_MIN", "30"))
    eod_closed_cache_ttl_minutes: int = int(os.getenv("PSX_EOD_CACHE_TTL_MIN", "360"))
    history_days: int = int(os.getenv("PSX_HISTORY_DAYS", "365"))
    max_stale_trading_days: int = int(os.getenv("PSX_MAX_STALE_DAYS", "5"))

    # Data validation / anomaly thresholds
    max_single_day_jump_warn_pct: float = float(os.getenv("PSX_JUMP_WARN_PCT", "0.12"))
    max_single_day_jump_block_pct: float = float(os.getenv("PSX_JUMP_BLOCK_PCT", "0.25"))
    max_missing_session_gap_days: int = int(os.getenv("PSX_MAX_GAP_DAYS", "10"))
    allow_non_compliant: bool = os.getenv("PSX_ALLOW_NC", "false").lower() == "true"

    # Liquidity & universe filters
    min_price_pkr: float = float(os.getenv("PSX_MIN_PRICE", "5.0"))
    min_avg_daily_volume: int = int(os.getenv("PSX_MIN_AVG_VOL", "50000"))
    min_avg_daily_turnover_pkr: float = float(os.getenv("PSX_MIN_TURNOVER_PKR", "2500000"))
    min_history_bars: int = int(os.getenv("PSX_MIN_BARS", "200"))
    max_symbols_to_scan: int = int(os.getenv("PSX_MAX_SYMBOLS", "80"))

    # Risk & PSX transaction cost defaults
    default_capital_pkr: float = float(os.getenv("PSX_DEFAULT_CAPITAL", "1000000"))
    default_risk_pct: float = float(os.getenv("PSX_DEFAULT_RISK_PCT", "1.0"))
    max_position_exposure_pct: float = float(os.getenv("PSX_MAX_POS_EXPOSURE_PCT", "20.0"))
    max_sector_exposure_pct: float = float(os.getenv("PSX_MAX_SECTOR_EXPOSURE_PCT", "35.0"))
    max_portfolio_exposure_pct: float = float(os.getenv("PSX_MAX_PORTFOLIO_EXPOSURE_PCT", "80.0"))
    min_trade_value_pkr: float = float(os.getenv("PSX_MIN_TRADE_VALUE_PKR", "5000"))
    default_slippage_pct: float = float(os.getenv("PSX_SLIPPAGE_PCT", "0.002"))
    min_rr_ratio: float = float(os.getenv("PSX_MIN_RR", "1.6"))
    brokerage_pct: float = float(os.getenv("PSX_BROKERAGE_PCT", "0.0015"))
    brokerage_min_per_share_pkr: float = float(os.getenv("PSX_BROKERAGE_MIN_SHARE", "0.03"))
    fed_tax_on_brokerage_pct: float = float(os.getenv("PSX_FED_TAX_PCT", "0.15"))
    cdc_nccpl_levy_pct: float = float(os.getenv("PSX_CDC_LEVY_PCT", "0.0002"))
    cgt_tax_pct: float = float(os.getenv("PSX_CGT_PCT", "0.15"))

    # Scoring thresholds
    strong_buy_min_score: float = 78.0
    buy_confirm_min_score: float = 65.0
    watchlist_min_score: float = 52.0
    max_watchlist_picks: int = 10

    # Scheduler / timezone
    daily_scan_cron_hour: int = int(os.getenv("PSX_SCAN_HOUR", "15"))
    daily_scan_cron_minute: int = int(os.getenv("PSX_SCAN_MINUTE", "45"))
    timezone: str = "Asia/Karachi"

    # Standardized 12 PSX sectors
    sectors: list[str] = field(
        default_factory=lambda: [
            "Banks",
            "Oil and Gas",
            "Fertilizer",
            "Cement",
            "Power and Energy",
            "Technology",
            "Pharmaceuticals",
            "Chemicals",
            "Automobile",
            "Textile",
            "Food and Consumer Goods",
            "Other",
        ]
    )

    def ensure_dirs(self) -> None:
        for path in (self.cache_dir, self.reports_dir, self.db_path.parent):
            try:
                path.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass


DEFAULT_CONFIG = ScannerConfig()
DEFAULT_CONFIG.ensure_dirs()
configure_logging(DEFAULT_CONFIG.log_file, DEFAULT_CONFIG.log_level)
