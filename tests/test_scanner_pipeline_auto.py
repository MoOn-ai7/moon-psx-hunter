"""Synthetic, offline orchestration checks for MoON PSX Hunter V2.5."""

from types import SimpleNamespace as NS
import pandas as pd
import pytest

from engines import scanner_pipeline as pipeline


def config():
    return NS(
        history_days=365,
        min_history_bars=200,
        max_workers=2,
        buy_confirm_min_score=65,
        max_watchlist_picks=5,
        max_single_day_jump_warn_pct=0.12,
        max_single_day_jump_block_pct=0.25,
        max_missing_session_gap_days=10,
        max_stale_trading_days=5,
    )


def quotes():
    return [NS(symbol="AAA", sector="Technology"), NS(symbol="BBB", sector="Banks")]


def _valid_df(n=220):
    dates = pd.bdate_range("2025-01-01", periods=n)
    return pd.DataFrame(
        {"Open": 100.0, "High": 102.0, "Low": 99.0, "Close": 101.0, "Volume": 100000},
        index=dates,
    )


class FakeProvider:
    def __init__(self, empty=False, short=False):
        self.empty, self.short = empty, short

    def get_market_watch(self):
        return [] if self.empty else quotes()

    def get_index_history(self, name, days):
        return pd.DataFrame()

    def get_historical_ohlcv(self, symbol, days):
        return _valid_df(50 if self.short else 220)

    def get_intraday_ohlcv(self, symbol, timeframe):
        return None

    def get_quality_meta(self):
        return NS(
            source_name="synthetic",
            freshness=NS(value="SAMPLE / SIMULATION (NOT LIVE)"),
            underlying_data_date="2025-11-01",
            failed_symbols_count=0,
            rejected_symbols_count=0,
        )


def test_complete_pipeline_orchestration(monkeypatch):
    from models import SignalClass

    monkeypatch.setattr(pipeline, "filter_liquid_quotes", lambda q, c: (q, []))

    def fake_stock(q, df, config, intraday_1h=None, intraday_4h=None, quality_meta=None, validation_notes=None):
        sig = SignalClass.BUY_ON_CONFIRMATION if q.symbol == "AAA" else SignalClass.WAIT_NO_TRADE
        return NS(
            symbol=q.symbol,
            sector=q.sector,
            signal=sig,
            total_score=75 if q.symbol == "AAA" else 30,
            actionability="WAIT FOR CONFIRMATION" if q.symbol == "AAA" else "MONITOR",
            data_source="",
            data_freshness="",
            data_as_of_date="2025-11-01",
        )

    monkeypatch.setattr(pipeline, "analyze_single_stock", fake_stock)
    monkeypatch.setattr(pipeline, "analyze_market_condition", lambda *args: NS(regime="SIDEWAYS / SELECTIVE"))
    monkeypatch.setattr(
        pipeline,
        "finalize_market_alignment_and_rank",
        lambda a, m, c: sorted(a, key=lambda x: x.total_score, reverse=True),
    )
    output = pipeline.run_full_psx_scan(FakeProvider(), config())
    assert len(output.all_analyses) == 2
    assert [x.symbol for x in output.buy_watchlist] == ["AAA"]
    assert set(output.raw_histories) == {"AAA", "BBB"}
    assert output.excluded_stocks == []


def test_empty_universe_rejected():
    with pytest.raises(ValueError, match="market-watch"):
        pipeline.run_full_psx_scan(FakeProvider(empty=True), config())


def test_short_history_excluded(monkeypatch):
    monkeypatch.setattr(pipeline, "filter_liquid_quotes", lambda q, c: (q, []))
    monkeypatch.setattr(pipeline, "analyze_market_condition", lambda *args: NS(regime="SIDEWAYS / SELECTIVE"))
    monkeypatch.setattr(pipeline, "finalize_market_alignment_and_rank", lambda a, m, c: a)
    output = pipeline.run_full_psx_scan(FakeProvider(short=True), config())
    assert output.all_analyses == []
    assert output.buy_watchlist == []
    assert len(output.excluded_stocks) == 2
