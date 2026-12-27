"""Validation tests for MoON PSX Hunter V2.5 scoring engine (synthetic data only)."""

import numpy as np
import pandas as pd

from config import ScannerConfig
from engines.signal_scorer import analyze_single_stock


def make_sample_data():
    dates = pd.bdate_range("2025-01-01", periods=220)
    prices = np.linspace(100.0, 130.0, len(dates))
    return pd.DataFrame(
        {
            "Open": prices,
            "High": prices + 2.0,
            "Low": prices - 2.0,
            "Close": prices + 1.0,
            "Volume": np.full(len(dates), 100000),
        },
        index=dates,
    )


def test_empty_data_returns_none():
    assert analyze_single_stock(None, pd.DataFrame(), ScannerConfig()) is None


def test_insufficient_history_returns_none():
    df = make_sample_data().head(50)
    assert analyze_single_stock(None, df, ScannerConfig()) is None


def test_missing_volume_column():
    df = make_sample_data().drop(columns=["Volume"])
    assert analyze_single_stock(None, df, ScannerConfig()) is None


def test_duplicate_dates():
    df = make_sample_data()
    dates = df.index.tolist()
    dates[-1] = dates[-2]
    df.index = pd.DatetimeIndex(dates)
    assert analyze_single_stock(None, df, ScannerConfig()) is None


def test_negative_prices():
    df = make_sample_data()
    df.loc[df.index[-1], "Close"] = -5.0
    assert analyze_single_stock(None, df, ScannerConfig()) is None


def test_negative_volume():
    df = make_sample_data()
    df.loc[df.index[-1], "Volume"] = -100
    assert analyze_single_stock(None, df, ScannerConfig()) is None


def test_missing_date_index():
    df = make_sample_data().reset_index(drop=True)
    assert analyze_single_stock(None, df, ScannerConfig()) is None
