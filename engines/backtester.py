"""Chronological, causal walk-forward backtester for MoON PSX Hunter V2.5.

Key integrity guarantees:
- Uses canonical V2 indicators and risk_manager (zero V1 imports).
- Strict next-bar-open execution (t+1) with slippage & PSX fees deducted.
- Conservative same-bar SL/TP tie-break (stop-loss checked BEFORE target).
- Chronological portfolio-level equity, exposure cap, and sector cap across symbols.
- Market-regime tagging (when KSE-100 history is provided) + In-Sample / Out-of-Sample
  and rolling walk-forward evaluation.
- Explicitly discloses survivorship bias and sample-size limitations.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
import pandas as pd

from config import ScannerConfig
from models import BacktestSummary, BacktestTrade
from .indicators import add_all_indicators
from .risk_manager import estimate_psx_trade_costs


def _classify_causal_setup(
    row: pd.Series, prev: pd.Series, df_slice_low20: float, df_slice_high20: float
) -> Optional[str]:
    """Evaluate strictly causal entry setups at bar t close (all indicators required finite)."""
    needed = ("Close", "Open", "EMA_20", "SMA_50", "RSI_14", "MACD", "MACD_Signal", "MACD_Hist", "RVOL", "ATR_14")
    if any(k not in row or not pd.notna(row[k]) or not math.isfinite(float(row[k])) for k in needed):
        return None
    if any(k not in prev or not pd.notna(prev[k]) or not math.isfinite(float(prev[k])) for k in ("RSI_14", "MACD", "MACD_Signal", "MACD_Hist")):
        return None

    close = float(row["Close"])
    ema20 = float(row["EMA_20"])
    sma50 = float(row["SMA_50"])
    rsi = float(row["RSI_14"])
    prev_rsi = float(prev["RSI_14"])
    macd = float(row["MACD"])
    macd_sig = float(row["MACD_Signal"])
    macd_hist = float(row["MACD_Hist"])
    prev_hist = float(prev["MACD_Hist"])
    rvol = float(row["RVOL"])
    bull_candle = close >= float(row["Open"])

    # Strategy 1: Breakout from prior 20-day high with elevated volume
    if close > df_slice_high20 and rvol >= 1.45 and bull_candle and 48.0 <= rsi <= 72.0 and macd > macd_sig:
        return "Volume Breakout"

    # Strategy 2: Support Reversal / Pullback to EMA20/SMA50
    near_ma = (abs(close - ema20) / max(close, 1e-6) <= 0.025) or (abs(close - sma50) / max(close, 1e-6) <= 0.025)
    if near_ma and close >= sma50 * 0.985 and 35.0 <= rsi <= 58.0 and rsi > prev_rsi and macd_hist > prev_hist and bull_candle and rvol >= 1.15:
        return "Support Reversal"

    # Strategy 3: Momentum Trend Continuation (MACD crossover above SMA50)
    macd_cross = macd > macd_sig and float(prev["MACD"]) <= float(prev["MACD_Signal"])
    if macd_cross and close > sma50 and 45.0 <= rsi <= 68.0 and rvol >= 1.25 and bull_candle:
        return "Momentum Crossover"

    return None


def _build_regime_lookup(kse100_df: Optional[pd.DataFrame]) -> dict[pd.Timestamp, str]:
    """Causal daily market-regime map from KSE-100 index history."""
    if kse100_df is None or len(kse100_df) < 60:
        return {}
    needed = {"Open", "High", "Low", "Close", "Volume"}
    if not needed.issubset(kse100_df.columns) or not isinstance(kse100_df.index, pd.DatetimeIndex):
        return {}
    idx_df = add_all_indicators(kse100_df.sort_index().copy())
    lookup: dict[pd.Timestamp, str] = {}
    for dt, row in idx_df.iterrows():
        c, ema, sma, rsi = row.get("Close"), row.get("EMA_20"), row.get("SMA_50"), row.get("RSI_14")
        if any(not pd.notna(v) or not math.isfinite(float(v)) for v in (c, ema, sma, rsi)):
            continue
        c, ema, sma, rsi = float(c), float(ema), float(sma), float(rsi)
        if c > ema > sma and rsi >= 52:
            regime = "BULLISH"
        elif c < sma and ema < sma and rsi < 45:
            regime = "BEARISH"
        else:
            regime = "SIDEWAYS"
        lookup[pd.Timestamp(dt).normalize()] = regime
    return lookup


def _summarize_subset(trades: list[BacktestTrade]) -> dict[str, Any]:
    if not trades:
        return {
            "trades": 0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "net_pnl_pkr": 0.0,
            "expectancy_pkr": 0.0,
            "avg_return_pct": 0.0,
        }
    wins = [t for t in trades if t.net_pnl_pkr > 0]
    losses = [t for t in trades if t.net_pnl_pkr <= 0]
    gross_w = sum(t.net_pnl_pkr for t in wins)
    gross_l = abs(sum(t.net_pnl_pkr for t in losses))
    pf = round(gross_w / gross_l, 2) if gross_l > 0 else (99.9 if gross_w > 0 else 0.0)
    return {
        "trades": len(trades),
        "win_rate_pct": round((len(wins) / len(trades)) * 100.0, 1),
        "profit_factor": pf,
        "net_pnl_pkr": round(sum(t.net_pnl_pkr for t in trades), 2),
        "expectancy_pkr": round(float(np.mean([t.net_pnl_pkr for t in trades])), 2),
        "avg_return_pct": round(float(np.mean([t.return_pct for t in trades])), 2),
    }


def run_backtest(
    symbol_dfs: dict[str, tuple[str, pd.DataFrame]],
    config: ScannerConfig,
    initial_capital_pkr: float = 1_000_000.0,
    risk_pct: float = 1.0,
    slippage_pct: float = 0.002,
    max_hold_days: int = 20,
    rr_target_multiple: float = 2.2,
    strategy_filter: str = "ALL",
    kse100_df: Optional[pd.DataFrame] = None,
    max_concurrent_positions: int = 8,
) -> BacktestSummary:
    """Run a realistic, strictly causal chronological portfolio backtest."""
    limitations: list[str] = [
        "Survivorship bias: backtest runs only on currently listed/scanned symbols (delisted stocks excluded).",
        "Execution assumption: signal at close of bar t, fill at open of bar t+1 with slippage; SL checked before TP intrabar.",
        "Brokerage, SST/FED, and CDC/NCCPL levies are deducted; CGT is NOT deducted per-trade in the equity curve.",
    ]

    if not symbol_dfs or initial_capital_pkr <= 0 or risk_pct <= 0:
        return BacktestSummary(
            total_trades=0, winning_trades=0, losing_trades=0, win_rate_pct=0.0,
            avg_profit_pkr=0.0, avg_loss_pkr=0.0, avg_win_pct=0.0, avg_loss_pct=0.0,
            profit_factor=0.0, max_drawdown_pct=0.0, total_net_pnl_pkr=0.0,
            total_return_pct=0.0, final_capital_pkr=round(max(0.0, initial_capital_pkr), 2),
            by_sector={}, by_strategy={},
            equity_curve=pd.DataFrame([{"Trade": 0, "Date": "Start", "Equity_PKR": round(max(0.0, initial_capital_pkr), 2)}]),
            trades=[],
            disclaimer="Insufficient historical data or invalid parameters to execute backtest.",
            data_limitations=limitations,
        )

    regime_lookup = _build_regime_lookup(kse100_df)
    if not regime_lookup:
        limitations.append("KSE-100 benchmark history unavailable: market-regime breakdown labeled NO_BENCHMARK.")

    # Prepare indicator-enriched DataFrames and build unified trading calendar
    prepared: dict[str, tuple[str, pd.DataFrame, dict[pd.Timestamp, int]]] = {}
    all_dates_set: set[pd.Timestamp] = set()
    skipped_short = 0

    for symbol, (sector, raw_df) in symbol_dfs.items():
        if raw_df is None or len(raw_df) < 85:
            skipped_short += 1
            continue
        if not {"Open", "High", "Low", "Close", "Volume"}.issubset(raw_df.columns):
            continue
        if not isinstance(raw_df.index, pd.DatetimeIndex):
            continue
        df = add_all_indicators(raw_df.sort_index().copy())
        if df.index.has_duplicates:
            df = df[~df.index.duplicated(keep="last")]
        date_to_pos = {pd.Timestamp(dt).normalize(): idx for idx, dt in enumerate(df.index)}
        prepared[symbol] = (sector, df, date_to_pos)
        all_dates_set.update(date_to_pos.keys())

    if skipped_short > 0:
        limitations.append(f"Skipped {skipped_short} symbol(s) with < 85 historical bars.")

    calendar = sorted(all_dates_set)
    capital = float(initial_capital_pkr)
    open_positions: dict[str, dict[str, Any]] = {}
    trades: list[BacktestTrade] = []
    eq_daily: list[dict[str, Any]] = []

    max_port_exp_pct = config.max_portfolio_exposure_pct / 100.0
    max_pos_exp_pct = config.max_position_exposure_pct / 100.0
    max_sec_exp_pct = config.max_sector_exposure_pct / 100.0
    slip = max(0.0, float(slippage_pct))

    # Chronological event loop across ALL symbols simultaneously
    for dt in calendar:
        # 1. Process exits on open positions
        to_close: list[str] = []
        for sym, pos in open_positions.items():
            sector, df, dmap = prepared[sym]
            idx = dmap.get(dt)
            if idx is None:
                continue
            bar = df.iloc[idx]
            days_held = idx - pos["entry_idx"] + 1
            exit_price: Optional[float] = None
            exit_reason = ""

            # Conservative intrabar rule: check Stop Loss FIRST
            if float(bar["Low"]) <= pos["stop_loss"]:
                exit_price = round(pos["stop_loss"] * (1.0 - slip), 2)
                exit_reason = "STOP_LOSS"
            elif float(bar["High"]) >= pos["target_price"]:
                exit_price = round(pos["target_price"] * (1.0 - slip * 0.5), 2)
                exit_reason = "TARGET"
            elif days_held >= max_hold_days or idx == len(df) - 1:
                exit_price = round(float(bar["Close"]) * (1.0 - slip), 2)
                exit_reason = "TIME_STOP"

            if exit_price is not None:
                shares = pos["shares"]
                entry_p = pos["entry_price"]
                gross_pnl = shares * (exit_price - entry_p)
                costs = estimate_psx_trade_costs(shares, entry_p, config) + estimate_psx_trade_costs(shares, exit_price, config)
                net_pnl = round(gross_pnl - costs, 2)
                ret_pct = round(((exit_price - entry_p) / max(entry_p, 1e-6)) * 100.0, 2)
                capital += net_pnl
                trades.append(
                    BacktestTrade(
                        symbol=sym,
                        sector=sector,
                        setup_type=pos["setup_type"],
                        signal_date=pos["signal_date"],
                        entry_date=pos["entry_date"],
                        exit_date=dt.strftime("%Y-%m-%d"),
                        entry_price=entry_p,
                        exit_price=exit_price,
                        stop_loss=pos["stop_loss"],
                        target_price=pos["target_price"],
                        shares=shares,
                        gross_pnl_pkr=round(gross_pnl, 2),
                        costs_pkr=round(costs, 2),
                        net_pnl_pkr=net_pnl,
                        return_pct=ret_pct,
                        exit_reason=exit_reason,
                        holding_days=max(1, days_held),
                        regime=pos["regime"],
                        slippage_pct=round(slip * 100.0, 3),
                    )
                )
                to_close.append(sym)

        for sym in to_close:
            del open_positions[sym]

        # 2. Evaluate new causal entries (signal at bar t-1 close -> fill at bar t open!)
        if len(open_positions) < max_concurrent_positions and capital > 0:
            used_capital = sum(p["entry_price"] * p["shares"] for p in open_positions.values())
            sector_used: dict[str, float] = {}
            for p in open_positions.values():
                sector_used[p["sector"]] = sector_used.get(p["sector"], 0.0) + p["entry_price"] * p["shares"]

            for sym, (sector, df, dmap) in prepared.items():
                if sym in open_positions or len(open_positions) >= max_concurrent_positions:
                    continue
                idx = dmap.get(dt)
                if idx is None or idx < 61 or idx >= len(df):
                    continue
                sig_idx = idx - 1
                row = df.iloc[sig_idx]
                prev = df.iloc[sig_idx - 1]
                low20 = float(df["Low"].iloc[sig_idx - 20 : sig_idx].min())
                high20 = float(df["High"].iloc[sig_idx - 20 : sig_idx].max())

                setup_type = _classify_causal_setup(row, prev, low20, high20)
                if setup_type is None or (strategy_filter != "ALL" and setup_type != strategy_filter):
                    continue

                entry_bar = df.iloc[idx]
                entry_price = round(float(entry_bar["Open"]) * (1.0 + slip), 2)
                if entry_price <= 0:
                    continue
                atr = max(float(row["ATR_14"]), entry_price * 0.01)
                stop_loss = round(max(0.01, max(entry_price - 1.65 * atr, low20 * 0.99)), 2)
                if stop_loss >= entry_price * 0.985:
                    stop_loss = round(entry_price * 0.96, 2)
                risk_per_share = max(entry_price - stop_loss, entry_price * 0.015)
                target_price = round(entry_price + rr_target_multiple * risk_per_share, 2)

                # Enforce portfolio, sector, position, and risk-budget constraints
                avail_port = max(0.0, capital * max_port_exp_pct - used_capital)
                avail_sec = max(0.0, capital * max_sec_exp_pct - sector_used.get(sector, 0.0))
                avail_pos = capital * max_pos_exp_pct
                max_alloc = min(avail_port, avail_sec, avail_pos)
                if max_alloc < config.min_trade_value_pkr:
                    continue

                risk_budget = capital * (risk_pct / 100.0)
                shares = min(int(risk_budget // risk_per_share), int(max_alloc // entry_price))
                if shares <= 0 or shares * entry_price < config.min_trade_value_pkr:
                    continue

                sig_dt_norm = pd.Timestamp(df.index[sig_idx]).normalize()
                regime = regime_lookup.get(sig_dt_norm, "NO_BENCHMARK")
                open_positions[sym] = {
                    "sector": sector,
                    "setup_type": setup_type,
                    "signal_date": df.index[sig_idx].strftime("%Y-%m-%d"),
                    "entry_date": dt.strftime("%Y-%m-%d"),
                    "entry_idx": idx,
                    "entry_price": entry_price,
                    "stop_loss": stop_loss,
                    "target_price": target_price,
                    "shares": shares,
                    "regime": regime,
                }
                used_capital += entry_price * shares
                sector_used[sector] = sector_used.get(sector, 0.0) + entry_price * shares

        eq_daily.append({"Date": dt.strftime("%Y-%m-%d"), "Equity_PKR": round(capital, 2)})

    # Build chronological trade equity curve & drawdown
    trades.sort(key=lambda t: t.exit_date)
    eq_rows = [{"Trade": 0, "Date": "Start", "Equity_PKR": round(initial_capital_pkr, 2)}]
    running = float(initial_capital_pkr)
    peak = running
    max_dd = 0.0
    for idx, t in enumerate(trades, start=1):
        running += t.net_pnl_pkr
        peak = max(peak, running)
        dd = ((peak - running) / max(peak, 1e-6)) * 100.0
        max_dd = max(max_dd, dd)
        eq_rows.append({"Trade": idx, "Date": t.exit_date, "Equity_PKR": round(running, 2)})

    eq_df = pd.DataFrame(eq_rows)
    wins = [t for t in trades if t.net_pnl_pkr > 0]
    losses = [t for t in trades if t.net_pnl_pkr <= 0]
    total_trades = len(trades)
    win_rate = round((len(wins) / total_trades) * 100.0, 1) if total_trades else 0.0
    avg_prof = round(float(np.mean([t.net_pnl_pkr for t in wins])), 2) if wins else 0.0
    avg_loss = round(float(np.mean([t.net_pnl_pkr for t in losses])), 2) if losses else 0.0
    avg_win_pct = round(float(np.mean([t.return_pct for t in wins])), 2) if wins else 0.0
    avg_loss_pct = round(float(np.mean([t.return_pct for t in losses])), 2) if losses else 0.0
    gross_wins = sum(t.net_pnl_pkr for t in wins)
    gross_losses = abs(sum(t.net_pnl_pkr for t in losses))
    profit_factor = round(gross_wins / gross_losses, 2) if gross_losses > 0 else (99.9 if gross_wins > 0 else 0.0)
    expectancy_pkr = round(float(np.mean([t.net_pnl_pkr for t in trades])), 2) if trades else 0.0
    r_multiples = [
        t.net_pnl_pkr / max((t.entry_price - t.stop_loss) * t.shares, 1e-6) for t in trades
    ]
    expectancy_r = round(float(np.mean(r_multiples)), 2) if r_multiples else 0.0
    avg_hold = round(float(np.mean([t.holding_days for t in trades])), 1) if trades else 0.0

    # Risk-adjusted ratios (trade-return proxy Sharpe & Calmar)
    total_net = round(running - initial_capital_pkr, 2)
    total_ret = round((total_net / max(initial_capital_pkr, 1e-6)) * 100.0, 2)
    sharpe: Optional[float] = None
    if len(trades) >= 5:
        rets = np.array([t.return_pct / 100.0 for t in trades], dtype=float)
        std = float(np.std(rets, ddof=1))
        if std > 1e-9:
            trades_per_year = min(50.0, max(1.0, total_trades * (252.0 / max(len(calendar), 1))))
            sharpe = round(float(np.mean(rets) / std * math.sqrt(trades_per_year)), 2)
    calmar = round(total_ret / max_dd, 2) if max_dd > 0 else None

    if total_trades < 20:
        limitations.append(
            f"Small sample size ({total_trades} trades): statistical reliability is limited; treat results cautiously."
        )

    def _group_stats(key_fn) -> dict[str, dict[str, Any]]:
        buckets: dict[str, list[BacktestTrade]] = {}
        for tr in trades:
            buckets.setdefault(key_fn(tr), []).append(tr)
        return {k: _summarize_subset(grp) for k, grp in buckets.items()}

    # In-Sample (first 65%) vs Out-of-Sample (last 35%) split by exit date
    split_idx = int(len(trades) * 0.65)
    is_trades = trades[:split_idx]
    oos_trades = trades[split_idx:]
    in_sample = _summarize_subset(is_trades)
    out_of_sample = _summarize_subset(oos_trades)

    # 3-window rolling walk-forward summary
    wf_splits: list[dict[str, Any]] = []
    if len(trades) >= 9:
        chunk_size = len(trades) // 3
        for w in range(3):
            s = w * chunk_size
            e = len(trades) if w == 2 else (w + 1) * chunk_size
            grp = trades[s:e]
            stats = _summarize_subset(grp)
            wf_splits.append(
                {
                    "Fold": f"WF-{w + 1}",
                    "Period": f"{grp[0].exit_date} → {grp[-1].exit_date}",
                    "Trades": stats["trades"],
                    "Win Rate %": stats["win_rate_pct"],
                    "PF": stats["profit_factor"],
                    "Expectancy PKR": stats["expectancy_pkr"],
                    "Net PnL PKR": stats["net_pnl_pkr"],
                }
            )

    return BacktestSummary(
        total_trades=total_trades,
        winning_trades=len(wins),
        losing_trades=len(losses),
        win_rate_pct=win_rate,
        avg_profit_pkr=avg_prof,
        avg_loss_pkr=avg_loss,
        avg_win_pct=avg_win_pct,
        avg_loss_pct=avg_loss_pct,
        profit_factor=profit_factor,
        max_drawdown_pct=round(max_dd, 2),
        total_net_pnl_pkr=total_net,
        total_return_pct=total_ret,
        final_capital_pkr=round(running, 2),
        by_sector=_group_stats(lambda t: t.sector),
        by_strategy=_group_stats(lambda t: t.setup_type),
        equity_curve=eq_df,
        trades=trades,
        disclaimer=(
            "Causal walk-forward simulation with brokerage, levies, slippage, and portfolio/sector exposure caps. "
            "Surviving-symbol universe only. Past simulated performance does NOT guarantee future live results."
        ),
        expectancy_pkr=expectancy_pkr,
        expectancy_r=expectancy_r,
        sharpe_ratio=sharpe,
        calmar_ratio=calmar,
        avg_holding_days=avg_hold,
        by_regime=_group_stats(lambda t: t.regime),
        in_sample_stats=in_sample,
        out_of_sample_stats=out_of_sample,
        walk_forward_splits=wf_splits,
        data_limitations=limitations,
    )
