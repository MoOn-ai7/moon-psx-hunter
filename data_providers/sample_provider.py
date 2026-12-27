"""Deterministic, realistic PSX Sample Data Provider for offline testing & UI verification."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from models import DataFreshness, DataQualityMeta, StockQuote
from .base import MarketDataProvider
from .universe import PSX_SYMBOL_META

PKT = ZoneInfo("Asia/Karachi")


# Archetypes produce realistic technical structures so every scanner capability can be exercised deterministically.
_SYMBOL_PROFILES: dict[str, dict] = {
    # Strong Buy / Breakout / Support Reversal candidates
    "MEBL": {"base": 238.0, "regime": "breakout_accumulation", "vol": 2_800_000, "rvol_boost": 2.35},
    "LUCK": {"base": 965.0, "regime": "support_reversal", "vol": 680_000, "rvol_boost": 1.95},
    "EFERT": {"base": 196.0, "regime": "cup_handle", "vol": 2_100_000, "rvol_boost": 2.15},
    "OGDC": {"base": 182.0, "regime": "ascending_triangle", "vol": 5_400_000, "rvol_boost": 2.40},
    "SYS": {"base": 512.0, "regime": "double_bottom", "vol": 520_000, "rvol_boost": 1.85},
    "CHCC": {"base": 248.0, "regime": "bull_flag", "vol": 910_000, "rvol_boost": 2.10},
    "NBP": {"base": 64.5, "regime": "support_reversal", "vol": 4_200_000, "rvol_boost": 2.25},
    "ACPL": {"base": 154.0, "regime": "consolidation_breakout", "vol": 430_000, "rvol_boost": 1.90},
    "FFC": {"base": 292.0, "regime": "higher_highs", "vol": 1_750_000, "rvol_boost": 1.75},
    "MARI": {"base": 465.0, "regime": "falling_wedge", "vol": 390_000, "rvol_boost": 2.05},
    "HUBC": {"base": 124.0, "regime": "support_reversal", "vol": 4_800_000, "rvol_boost": 1.80},
    "SEARL": {"base": 78.0, "regime": "double_bottom", "vol": 3_100_000, "rvol_boost": 2.20},
    "ILP": {"base": 72.0, "regime": "ascending_triangle", "vol": 1_250_000, "rvol_boost": 1.70},
    "NATF": {"base": 188.0, "regime": "bull_flag", "vol": 490_000, "rvol_boost": 1.65},
    "SAZEW": {"base": 1020.0, "regime": "higher_highs", "vol": 310_000, "rvol_boost": 1.88},
    # Watchlist / Neutral / Consolidating
    "MCB": {"base": 258.0, "regime": "sideways", "vol": 720_000, "rvol_boost": 1.10},
    "UBL": {"base": 318.0, "regime": "sideways", "vol": 1_100_000, "rvol_boost": 1.15},
    "HBL": {"base": 148.0, "regime": "consolidation_pre", "vol": 1_900_000, "rvol_boost": 1.45},
    "PPL": {"base": 146.0, "regime": "consolidation_pre", "vol": 4_100_000, "rvol_boost": 1.55},
    "POL": {"base": 585.0, "regime": "sideways", "vol": 340_000, "rvol_boost": 1.05},
    "PSO": {"base": 244.0, "regime": "consolidation_pre", "vol": 2_300_000, "rvol_boost": 1.48},
    "APL": {"base": 442.0, "regime": "higher_highs", "vol": 210_000, "rvol_boost": 1.52},
    "ENGRO": {"base": 345.0, "regime": "sideways", "vol": 640_000, "rvol_boost": 1.12},
    "DGKC": {"base": 92.0, "regime": "consolidation_pre", "vol": 3_400_000, "rvol_boost": 1.58},
    "MLCF": {"base": 41.5, "regime": "sideways", "vol": 5_600_000, "rvol_boost": 1.20},
    "FCCL": {"base": 33.8, "regime": "sideways", "vol": 6_200_000, "rvol_boost": 1.32},
    "AIRLINK": {"base": 148.0, "regime": "extended_overbought", "vol": 3_800_000, "rvol_boost": 1.90},
    "AVN": {"base": 58.0, "regime": "sideways", "vol": 1_900_000, "rvol_boost": 1.05},
    "GLAXO": {"base": 285.0, "regime": "extended_overbought", "vol": 410_000, "rvol_boost": 1.65},
    "EPCL": {"base": 39.2, "regime": "sideways", "vol": 2_400_000, "rvol_boost": 1.08},
    "INDU": {"base": 1910.0, "regime": "sideways", "vol": 68_000, "rvol_boost": 1.02},
    "MTL": {"base": 620.0, "regime": "sideways", "vol": 145_000, "rvol_boost": 0.95},
    "NML": {"base": 76.5, "regime": "sideways", "vol": 1_450_000, "rvol_boost": 1.18},
    "UNITY": {"base": 31.4, "regime": "sideways", "vol": 3_900_000, "rvol_boost": 1.14},
    "ISL": {"base": 82.0, "regime": "consolidation_pre", "vol": 1_200_000, "rvol_boost": 1.46},
    # Bearish / Distribution / Avoid candidates
    "TPL": {"base": 7.8, "regime": "bearish_breakdown", "vol": 2_600_000, "rvol_boost": 2.10},
    "AGHA": {"base": 11.4, "regime": "bearish_downtrend", "vol": 2_100_000, "rvol_boost": 1.65},
    "TRG": {"base": 56.0, "regime": "bearish_distribution", "vol": 4_500_000, "rvol_boost": 1.75},
    "KEL": {"base": 4.95, "regime": "bearish_downtrend", "vol": 18_000_000, "rvol_boost": 1.30},
    "PASL": {"base": 1.85, "regime": "illiquid_penny", "vol": 14_000, "rvol_boost": 0.80},
    "LOTCHEM": {"base": 18.2, "regime": "bearish_downtrend", "vol": 1_800_000, "rvol_boost": 1.40},
    "SSGC": {"base": 17.5, "regime": "bearish_distribution", "vol": 3_200_000, "rvol_boost": 1.60},
    "ASTL": {"base": 21.0, "regime": "bearish_downtrend", "vol": 1_100_000, "rvol_boost": 1.35},
}


class SamplePSXProvider(MarketDataProvider):
    """Generates authentic, reproducible PSX-calibrated OHLCV datasets for testing and demonstration."""

    def __init__(self, include_intraday: bool = True) -> None:
        self.include_intraday = include_intraday
        self.generated_at = datetime.now(PKT)
        self._ohlcv_cache: dict[str, pd.DataFrame] = {}
        self._index_cache: dict[str, pd.DataFrame] = {}

    def get_quality_meta(self) -> DataQualityMeta:
        last_dt = self._trading_dates(1)[-1].strftime("%Y-%m-%d")
        return DataQualityMeta(
            source_name="PSX Sample Simulator (Offline Synthetic Mode)",
            freshness=DataFreshness.SAMPLE_SIMULATED,
            last_updated=self.generated_at,
            is_live_market_open=False,
            has_intraday_ohlcv=self.include_intraday,
            corporate_action_adjusted=True,
            underlying_data_date=last_dt,
            notes=[
                "SAMPLE / SIMULATION MODE: Synthetic calibrated PSX bars only (NOT real exchange data).",
                "Simulated 1H/4H intraday bars are for testing UI and code paths only.",
                "Do not place real trades based on simulated data. Switch to Live PSX Official Feed when online.",
            ],
        )

    def _trading_dates(self, days: int) -> pd.DatetimeIndex:
        end_date = self.generated_at.date()
        # Generate weekdays (Mon-Fri)
        dates = pd.bdate_range(end=end_date, periods=days)
        return dates

    def _build_series(self, symbol: str, days: int = 365) -> pd.DataFrame:
        if symbol in self._ohlcv_cache and len(self._ohlcv_cache[symbol]) >= days:
            return self._ohlcv_cache[symbol].tail(days).copy()

        prof = _SYMBOL_PROFILES[symbol]
        seed = sum(ord(ch) * (i + 1) for i, ch in enumerate(symbol))
        rng = np.random.default_rng(seed)

        n = max(days, 280)
        dates = self._trading_dates(n)
        base = float(prof["base"])
        regime = prof["regime"]
        avg_vol = float(prof["vol"])
        rvol_boost = float(prof["rvol_boost"])

        # Construct realistic multi-month price curve ending near `base`
        t = np.linspace(0, 1, n)
        noise = rng.normal(0, 0.011, n)
        closes = np.zeros(n)
        volumes = rng.lognormal(mean=np.log(avg_vol), sigma=0.32, size=n)

        if regime == "breakout_accumulation":
            # Long steady uptrend -> 25-day tight base -> strong breakout last 4 bars
            trend = 0.72 + 0.25 * t
            trend[-35:-5] = trend[-36] + rng.normal(0, 0.005, 30)
            trend[-5:] = trend[-6] + np.array([0.012, 0.018, 0.024, 0.031, 0.038])
            volumes[-15:-5] *= 1.15
            volumes[-5:] *= np.array([1.3, 1.5, 1.8, 2.0, rvol_boost])
        elif regime == "support_reversal":
            # Rally -> healthy pullback to SMA50 support -> hammer & bullish engulfing bounce
            trend = 0.78 + 0.28 * np.minimum(t * 1.15, 0.85)
            trend[-22:-4] -= np.linspace(0.0, 0.11, 18)
            trend[-4:] = trend[-5] + np.array([0.004, 0.013, 0.022, 0.030])
            volumes[-10:-3] *= 0.75
            volumes[-3:] *= np.array([1.4, 1.75, rvol_boost])
        elif regime == "double_bottom":
            # Dip -> bounce -> retest exact support -> neckline push
            trend = np.full(n, 0.92) + 0.08 * t
            trend[-55:-38] -= np.sin(np.linspace(0, np.pi, 17)) * 0.12
            trend[-38:-22] += np.linspace(0.0, 0.04, 16)
            trend[-22:-6] -= np.sin(np.linspace(0, np.pi, 16)) * 0.118
            trend[-6:] = trend[-7] + np.array([0.010, 0.019, 0.028, 0.036, 0.045, 0.056])
            volumes[-5:] *= np.array([1.2, 1.5, 1.7, 1.9, rvol_boost])
        elif regime == "cup_handle":
            trend = 0.82 + 0.18 * t
            trend[-60:-14] -= np.sin(np.linspace(0, np.pi, 46)) * 0.14
            trend[-14:-4] -= np.linspace(0.0, 0.035, 10)
            trend[-4:] = trend[-5] + np.array([0.012, 0.022, 0.030, 0.042])
            volumes[-14:-4] *= 0.7
            volumes[-4:] *= np.array([1.4, 1.8, 2.0, rvol_boost])
        elif regime == "ascending_triangle":
            trend = 0.76 + 0.22 * t
            # Flat resistance cap around 0.98 with rising swing lows
            for i in range(n - 45, n - 3):
                phase = (i - (n - 45)) % 14
                floor_lift = ((i - (n - 45)) / 42.0) * 0.08
                trend[i] = 0.91 + floor_lift + (0.07 * (phase / 13.0))
            trend[-3:] = np.array([0.982, 0.996, 1.018])
            volumes[-3:] *= np.array([1.5, 1.9, rvol_boost])
        elif regime == "bull_flag":
            trend = 0.74 + 0.18 * t
            trend[-20:-10] += np.linspace(0, 0.12, 10)
            trend[-10:-2] = trend[-11] - np.linspace(0, 0.035, 8)
            trend[-2:] = trend[-3] + np.array([0.018, 0.035])
            volumes[-10:-2] *= 0.65
            volumes[-2:] *= np.array([1.7, rvol_boost])
        elif regime == "falling_wedge":
            trend = 0.80 + 0.20 * t
            trend[-35:-3] -= np.linspace(0, 0.09, 32) - 0.02 * np.sin(np.linspace(0, 5 * np.pi, 32)) * np.linspace(1.0, 0.25, 32)
            trend[-3:] = trend[-4] + np.array([0.014, 0.025, 0.038])
            volumes[-3:] *= np.array([1.4, 1.7, rvol_boost])
        elif regime == "consolidation_breakout":
            trend = 0.82 + 0.14 * t
            trend[-28:-3] = 0.955 + rng.normal(0, 0.004, 25)
            trend[-3:] = np.array([0.972, 0.991, 1.014])
            volumes[-3:] *= np.array([1.5, 1.8, rvol_boost])
        elif regime == "higher_highs":
            trend = 0.72 + 0.28 * t + 0.025 * np.sin(np.linspace(0, 8 * np.pi, n))
            volumes[-4:] *= np.array([1.2, 1.4, 1.5, rvol_boost])
        elif regime == "consolidation_pre":
            trend = 0.86 + 0.12 * t
            trend[-18:] = 0.975 + rng.normal(0, 0.006, 18)
            volumes[-5:] *= rvol_boost
        elif regime == "extended_overbought":
            trend = 0.70 + 0.24 * t
            trend[-10:] += np.linspace(0.02, 0.16, 10)
            volumes[-5:] *= rvol_boost
        elif regime == "bearish_breakdown":
            trend = 1.18 - 0.18 * t
            trend[-15:-3] = 1.01 + rng.normal(0, 0.005, 12)
            trend[-3:] = np.array([0.975, 0.945, 0.915])
            volumes[-3:] *= np.array([1.5, 1.8, rvol_boost])
        elif regime in ("bearish_downtrend", "bearish_distribution"):
            trend = 1.28 - 0.28 * t + 0.02 * np.sin(np.linspace(0, 6 * np.pi, n))
            volumes[-5:] *= rvol_boost
        else:  # sideways / illiquid
            trend = 0.96 + 0.04 * np.sin(np.linspace(0, 5 * np.pi, n))

        raw_curve = trend * np.exp(np.cumsum(noise * 0.35))
        scale = base / raw_curve[-1]
        closes = np.maximum(1.0, raw_curve * scale)

        opens = np.roll(closes, 1)
        opens[0] = closes[0] * (1.0 - 0.003)
        spread = np.abs(rng.normal(0.009, 0.004, n))
        highs = np.maximum(opens, closes) * (1.0 + spread)
        lows = np.minimum(opens, closes) * (1.0 - spread)

        # Craft explicit bullish engulfing / hammer candle on final bar for reversal setups
        if regime in ("support_reversal", "double_bottom", "falling_wedge", "breakout_accumulation"):
            opens[-1] = closes[-2] * 0.996
            lows[-1] = min(opens[-1], closes[-1]) * 0.989
            highs[-1] = closes[-1] * 1.004

        if regime in ("bearish_breakdown", "bearish_downtrend", "bearish_distribution"):
            opens[-1] = closes[-2] * 1.004
            closes[-1] = closes[-2] * 0.972
            highs[-1] = max(opens[-1], closes[-1]) * 1.005
            lows[-1] = closes[-1] * 0.994

        df = pd.DataFrame(
            {
                "Open": np.round(opens, 2),
                "High": np.round(highs, 2),
                "Low": np.round(lows, 2),
                "Close": np.round(closes, 2),
                "Volume": np.round(volumes).astype(int),
            },
            index=dates,
        )
        self._ohlcv_cache[symbol] = df
        return df.tail(days).copy()

    def get_market_watch(self) -> list[StockQuote]:
        quotes: list[StockQuote] = []
        for sym in _SYMBOL_PROFILES:
            df = self._build_series(sym, days=280)
            last = df.iloc[-1]
            prev = df.iloc[-2]
            ldcp = float(prev["Close"])
            curr = float(last["Close"])
            chg = round(curr - ldcp, 2)
            chg_pct = round((chg / ldcp) * 100.0, 2) if ldcp > 0 else 0.0
            vol = int(last["Volume"])
            name, sector = PSX_SYMBOL_META.get(sym, (f"{sym} Limited", "Other"))
            quotes.append(
                StockQuote(
                    symbol=sym,
                    company_name=name,
                    sector=sector,
                    ldcp=ldcp,
                    open_price=float(last["Open"]),
                    high_price=float(last["High"]),
                    low_price=float(last["Low"]),
                    current_price=curr,
                    change=chg,
                    change_pct=chg_pct,
                    volume=vol,
                    turnover_pkr=round(curr * vol, 2),
                    is_suspended=False,
                )
            )
        return quotes

    def get_historical_ohlcv(self, symbol: str, days: int = 365) -> Optional[pd.DataFrame]:
        sym = symbol.upper().strip()
        if sym not in _SYMBOL_PROFILES:
            return None
        return self._build_series(sym, days=days)

    def get_intraday_ohlcv(self, symbol: str, interval: str = "1h") -> Optional[pd.DataFrame]:
        if not self.include_intraday or symbol.upper() not in _SYMBOL_PROFILES:
            return None
        daily = self._build_series(symbol.upper(), days=40)
        bars_per_day = 6 if interval == "1h" else 2
        records = []
        rng = np.random.default_rng(sum(ord(c) for c in symbol) + bars_per_day)
        for dt, row in daily.tail(25).iterrows():
            day_open = float(row["Open"])
            day_close = float(row["Close"])
            day_vol = float(row["Volume"])
            step_prices = np.linspace(day_open, day_close, bars_per_day + 1)
            for b in range(bars_per_day):
                hour = 9 + (b if interval == "1h" else b * 3)
                ts = datetime(dt.year, dt.month, dt.day, hour, 30)
                o = step_prices[b]
                c = step_prices[b + 1] * (1.0 + rng.normal(0, 0.002) if b < bars_per_day - 1 else 1.0)
                h = max(o, c) * 1.003
                l = min(o, c) * 0.997
                v = int(max(100, (day_vol / bars_per_day) * rng.uniform(0.7, 1.3)))
                records.append({"Date": ts, "Open": round(o, 2), "High": round(h, 2), "Low": round(l, 2), "Close": round(c, 2), "Volume": v})
        return pd.DataFrame(records).set_index("Date")

    def get_index_history(self, index_symbol: str = "KSE100", days: int = 365) -> Optional[pd.DataFrame]:
        idx = index_symbol.upper().strip()
        if idx in self._index_cache:
            return self._index_cache[idx].tail(days).copy()
        n = max(days, 280)
        dates = self._trading_dates(n)
        rng = np.random.default_rng(100 if idx == "KSE100" else 30)
        base = 98_450.0 if idx == "KSE100" else 31_240.0
        t = np.linspace(0, 1, n)
        trend = 0.78 + 0.22 * t + 0.018 * np.sin(np.linspace(0, 5 * np.pi, n))
        noise = np.exp(np.cumsum(rng.normal(0, 0.006, n)))
        raw = trend * noise
        closes = raw * (base / raw[-1])
        opens = np.roll(closes, 1)
        opens[0] = closes[0] * 0.998
        highs = np.maximum(opens, closes) * 1.005
        lows = np.minimum(opens, closes) * 0.995
        vols = rng.lognormal(mean=np.log(285_000_000 if idx == "KSE100" else 115_000_000), sigma=0.22, size=n)
        df = pd.DataFrame(
            {
                "Open": np.round(opens, 2),
                "High": np.round(highs, 2),
                "Low": np.round(lows, 2),
                "Close": np.round(closes, 2),
                "Volume": np.round(vols).astype(int),
            },
            index=dates,
        )
        self._index_cache[idx] = df
        return df.tail(days).copy()
