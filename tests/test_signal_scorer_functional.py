"""Functional smoke test for MoON PSX Hunter V2.5 scoring engine (synthetic OHLCV only)."""

from types import SimpleNamespace
import numpy as np
import pandas as pd

from config import ScannerConfig
from engines.signal_scorer import analyze_single_stock


def test_complete_synthetic_ohlcv_scoring():
    rng = np.random.default_rng(2026)
    n = 300
    dates = pd.bdate_range("2024-01-01", periods=n)
    close = 110 + np.cumsum(rng.normal(0.04, 0.75, n))
    open_ = close + rng.normal(0, 0.25, n)
    high = np.maximum(open_, close) + 0.8
    low = np.minimum(open_, close) - 0.8
    df = pd.DataFrame(
        {
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": rng.integers(150000, 250000, size=n),
        },
        index=dates,
    )
    quote = SimpleNamespace(
        symbol="SYNTH",
        company_name="Synthetic Test Stock",
        sector="Technology",
        change_pct=0.5,
        pe_ratio=None,
        dividend_yield=None,
        market_cap_pkr=None,
        change_1y_pct=None,
        corporate_action_flag="",
    )
    result = analyze_single_stock(quote, df, ScannerConfig())
    assert result is not None
    assert 0 <= result.total_score <= 100
    assert result.score_breakdown.total_score == result.total_score
    assert result.entry_low <= result.entry_high
    assert result.stop_loss < (result.entry_low + result.entry_high) / 2
    assert result.risk_reward_ratio >= 0
    assert result.data_as_of_date == dates[-1].strftime("%Y-%m-%d")
