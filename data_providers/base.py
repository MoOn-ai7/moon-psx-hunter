"""Abstract base interface for PSX market data providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional
import pandas as pd

from models import DataQualityMeta, StockQuote


class MarketDataProvider(ABC):
    """Modular data-provider interface for PSX live, EOD, or simulated data."""

    @abstractmethod
    def get_quality_meta(self) -> DataQualityMeta:
        """Return explicit metadata about freshness, source, and limitations."""

    @abstractmethod
    def get_market_watch(self) -> list[StockQuote]:
        """Fetch latest quotes for all available PSX stocks."""

    @abstractmethod
    def get_historical_ohlcv(
        self,
        symbol: str,
        days: int = 365,
    ) -> Optional[pd.DataFrame]:
        """Return OHLCV DataFrame indexed by Date with columns [Open, High, Low, Close, Volume]."""

    @abstractmethod
    def get_intraday_ohlcv(
        self,
        symbol: str,
        interval: str = "1h",
    ) -> Optional[pd.DataFrame]:
        """Return intraday OHLCV DataFrame if reliable intraday data is available, else None."""

    @abstractmethod
    def get_index_history(
        self,
        index_symbol: str = "KSE100",
        days: int = 365,
    ) -> Optional[pd.DataFrame]:
        """Return OHLCV DataFrame for KSE100 or KSE30."""
