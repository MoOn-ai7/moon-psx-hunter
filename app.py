"""MoON PSX Hunter V2.5 — Professional Pakistan Stock Exchange Trading Intelligence Platform."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from config import DEFAULT_CONFIG, ScannerConfig
from data_providers import get_data_provider
from engines.backtester import run_backtest
from engines.quant_analytics import (
    compute_all_quant_metrics,
    compute_correlation_matrix,
    find_high_correlation_pairs,
)
from engines.risk_manager import calculate_position_sizing
from engines.scanner_pipeline import FullScanOutput, run_full_psx_scan
from engines.signal_scorer import analyze_single_stock
from models import DataFreshness, GradeTier, SignalClass, StockAnalysis
from storage.database import ScannerDatabase
from storage.report_generator import (
    analyses_to_dataframe,
    export_excel_bytes,
    generate_daily_scan_markdown,
)
from ui.charts import (
    build_conviction_gauge,
    build_correlation_heatmap,
    build_equity_curve_chart,
    build_rs_beta_scatter,
    build_sector_treemap,
    build_squeeze_bar_chart,
    build_stock_comparison_radar,
    build_stock_technical_chart,
)
from ui.styles import (
    avatar_color_for_symbol,
    build_sparkline_svg,
    inject_custom_css,
    moon_hunter_logo_svg,
)

PKT = ZoneInfo("Asia/Karachi")

st.set_page_config(
    page_title="MoON PSX Hunter V2.5 — PSX Trading Intelligence",
    page_icon=":material/candlestick_chart:",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_custom_css()


def _get_db() -> ScannerDatabase:
    return ScannerDatabase(DEFAULT_CONFIG.db_path)


def _execute_scan(mode: str, fetch_intraday: bool, max_symbols: int, force_refresh: bool = False) -> tuple[FullScanOutput, str]:
    """Run PSX scan with a live progress bar so the UI never appears frozen."""
    if force_refresh:
        st.session_state["scan_cache_bust"] = st.session_state.get("scan_cache_bust", 0) + 1
    bust = st.session_state.get("scan_cache_bust", 0)
    cfg = ScannerConfig(data_mode=mode, max_symbols_to_scan=max_symbols)
    cfg.ensure_dirs()
    prog = st.progress(0.0, text=f"Initializing PSX scan ({mode.upper()})...")
    try:
        provider, note = get_data_provider(cfg, requested_mode=mode)
        effective_intraday = fetch_intraday and (mode == "sample" or "Sample" in note)
        output = run_full_psx_scan(
            provider,
            cfg,
            fetch_intraday=effective_intraday,
            progress_cb=lambda pct, msg: prog.progress(min(1.0, max(0.0, float(pct))), text=msg),
        )
    finally:
        prog.empty()
    if force_refresh or st.session_state.get("last_saved_bust") != bust or st.session_state.get("last_saved_mode") != mode:
        try:
            _get_db().save_scan(output)
            st.session_state["last_saved_bust"] = bust
            st.session_state["last_saved_mode"] = mode
        except Exception:
            pass
    return output, note


def _hunt_single_symbol(symbol: str, mode: str) -> tuple[StockAnalysis | None, str]:
    """On-demand deep scan for any single PSX ordinary share."""
    sym = symbol.upper().strip()
    if not sym:
        return None, "Please enter a valid PSX ticker symbol (e.g., MEBL, OGDC, LUCK)."
    cfg = ScannerConfig(data_mode=mode, min_avg_daily_volume=0, min_avg_daily_turnover_pkr=0)
    provider, note = get_data_provider(cfg, requested_mode=mode)
    try:
        quotes = provider.get_market_watch()
    except Exception as exc:
        return None, f"DATA UNAVAILABLE: {exc}"
    quote = next((q for q in quotes if q.symbol.upper() == sym), None)
    if quote is None:
        return None, f"Symbol '{sym}' not found in the active PSX universe ({note})."
    df = provider.get_historical_ohlcv(sym, days=cfg.history_days)
    if df is None or len(df) < max(200, cfg.min_history_bars):
        return None, f"DATA UNAVAILABLE: Insufficient validated OHLCV bars for {sym} (requires >= {max(200, cfg.min_history_bars)})."
    qmeta = provider.get_quality_meta()
    analysis = analyze_single_stock(quote, df, cfg, quality_meta=qmeta)
    if analysis is None:
        return None, f"Could not score {sym} (indicator warm-up or data validation failed)."
    return analysis, f"Loaded {sym} ({qmeta.freshness.value}, as of {analysis.data_as_of_date})."


def _grade_pill_html(a: StockAnalysis) -> str:
    if a.signal == SignalClass.AVOID_BEARISH:
        cls, lbl = "grade-avoid-red", "AVOID"
    elif a.grade == GradeTier.A_PLUS_PLUS:
        cls, lbl = "grade-app-green", "A++"
    elif a.grade == GradeTier.A_PLUS:
        cls, lbl = "grade-ap-blue", "A+"
    elif a.grade == GradeTier.A:
        cls, lbl = "grade-a-gold", "A"
    else:
        cls, lbl = "grade-b-slate", "B"
    return f'<span class="grade-pill {cls}">{lbl}</span>'


def _signal_badge_html(a: StockAnalysis) -> str:
    cls_map = {"Green": "sig-green", "Blue": "sig-blue", "Yellow": "sig-yellow", "Red": "sig-red"}
    return f'<span class="sig-badge {cls_map.get(a.ui_color, "sig-yellow")}">{a.signal.value}</span>'


def _freshness_css(freshness: DataFreshness) -> str:
    if freshness == DataFreshness.LIVE_INTRADAY:
        return "fresh-live"
    if freshness in (DataFreshness.DELAYED, DataFreshness.END_OF_DAY):
        return "fresh-eod"
    if freshness == DataFreshness.SAMPLE_SIMULATED:
        return "fresh-sim"
    return "fresh-bad"


def _render_setup_panel(
    title: str,
    panel_key: str,
    items: list[StockAnalysis],
    db: ScannerDatabase,
    open_symbols: set[str],
    capital_pkr: float,
    risk_pct: float,
    slippage_pct: float,
    max_pos_pct: float,
    max_sec_pct: float,
    max_port_pct: float,
) -> None:
    with st.container(border=True):
        c_title, c_search, c_sort = st.columns([2.2, 1.8, 1.3], vertical_alignment="bottom")
        c_title.markdown(f"#### {title}")
        search_q = c_search.text_input(
            "Search symbol, company, or sector",
            key=f"search_{panel_key}",
            placeholder="Search symbol or sector...",
            label_visibility="collapsed",
        ).strip().upper()
        sort_by = c_sort.selectbox(
            "Sort setups",
            ["Highest Score", "Highest RVOL", "Best R:R", "Symbol A-Z"],
            key=f"sort_{panel_key}",
            label_visibility="collapsed",
        )

        filtered = [
            a for a in items
            if not search_q or search_q in a.symbol.upper() or search_q in a.company_name.upper() or search_q in a.sector.upper()
        ]
        if sort_by == "Highest Score":
            filtered.sort(key=lambda x: x.total_score, reverse=True)
        elif sort_by == "Highest RVOL":
            filtered.sort(key=lambda x: x.rvol, reverse=True)
        elif sort_by == "Best R:R":
            filtered.sort(key=lambda x: x.risk_reward_ratio, reverse=True)
        else:
            filtered.sort(key=lambda x: x.symbol)

        if not filtered:
            st.info("No setups match the current filter.")
            return

        total_dep, sec_exp = db.get_open_exposure_summary()

        for a in filtered[:10]:
            is_added = a.symbol in open_symbols
            with st.container(border=True):
                c_sym, c_sig, c_plan, c_spark, c_act = st.columns([2.0, 1.4, 1.9, 1.2, 1.2], vertical_alignment="center")
                av_bg = avatar_color_for_symbol(a.symbol)
                c_sym.markdown(
                    f"""
                    <div class="sym-cell">
                        <div class="sym-avatar" style="background:{av_bg};">{a.symbol[:2]}</div>
                        <div>
                            <span class="sym-main">{a.symbol} · {a.total_score:.1f}/100</span>
                            <span class="sym-sub">PKR {a.current_price:.2f} ({a.change_pct:+.2f}%) · {a.sector}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                c_sig.markdown(f"{_grade_pill_html(a)} {_signal_badge_html(a)}", unsafe_allow_html=True)
                c_plan.caption(
                    f"**Entry:** {a.entry_low:.2f}–{a.entry_high:.2f} · **SL:** {a.stop_loss:.2f} · "
                    f"**T1:** {a.target_1:.2f} · **R:R:** {a.risk_reward_ratio:.2f}:1 · **RVOL:** {a.rvol:.2f}x"
                )
                bull_spark = a.signal != SignalClass.AVOID_BEARISH and (a.sparkline_closes[-1] >= a.sparkline_closes[0])
                c_spark.markdown(build_sparkline_svg(a.sparkline_closes, bullish=bull_spark), unsafe_allow_html=True)
                with c_act:
                    b1, b2 = st.columns(2)
                    if b1.button("Inspect", key=f"view_{panel_key}_{a.symbol}", width="stretch"):
                        st.session_state["selected_symbol"] = a.symbol
                    if is_added:
                        if b2.button("Remove", key=f"rem_{panel_key}_{a.symbol}", width="stretch"):
                            db.remove_open_watchlist_trade(a.symbol)
                            st.rerun()
                    else:
                        if b2.button("Track", key=f"add_{panel_key}_{a.symbol}", type="primary", width="stretch"):
                            mid_entry = round((a.entry_low + a.entry_high) / 2.0, 2)
                            sizing = calculate_position_sizing(
                                capital_pkr=capital_pkr,
                                risk_pct=risk_pct,
                                entry_price=mid_entry,
                                stop_loss=a.stop_loss,
                                target_1=a.target_1,
                                target_2=a.target_2,
                                avg_daily_volume=a.avg_volume_20d,
                                distance_to_resistance_pct=a.sr.distance_to_resistance_pct,
                                config=DEFAULT_CONFIG,
                                slippage_pct=slippage_pct,
                                existing_portfolio_exposure_pkr=total_dep,
                                existing_sector_exposure_pkr=sec_exp.get(a.sector, 0.0),
                                max_position_exposure_pct=max_pos_pct,
                                max_sector_exposure_pct=max_sec_pct,
                                max_portfolio_exposure_pct=max_port_pct,
                            )
                            # Phase 8 safety: NEVER force a minimum share quantity exceeding risk budget!
                            if sizing.recommended_shares <= 0:
                                st.warning(
                                    f"Cannot track {a.symbol}: {sizing.sizing_cap_reason or 'Risk budget or exposure cap allows 0 shares.'}"
                                )
                            elif a.signal == SignalClass.AVOID_BEARISH:
                                st.warning(f"{a.symbol} is marked AVOID / BEARISH — long tracking skipped.")
                            else:
                                db.add_watchlist_trade(
                                    symbol=a.symbol,
                                    company_name=a.company_name,
                                    sector=a.sector,
                                    direction="LONG",
                                    grade=a.grade.value,
                                    signal=a.signal.value,
                                    entry_price=mid_entry,
                                    stop_loss=a.stop_loss,
                                    target_1=a.target_1,
                                    shares=sizing.recommended_shares,
                                    notes=f"Score {a.total_score}/100 | R:R {a.risk_reward_ratio:.2f}:1 | {a.data_as_of_date}",
                                    config=DEFAULT_CONFIG,
                                )
                                st.rerun()


# ==============================================================================
# SIDEBAR COMMAND DECK
# ==============================================================================
with st.sidebar:
    now_pkt = datetime.now(PKT)
    wd = now_pkt.weekday()
    t_now = now_pkt.time()
    psx_open = (wd < 5) and (
        (wd != 4 and datetime.strptime("09:30", "%H:%M").time() <= t_now <= datetime.strptime("15:30", "%H:%M").time())
        or (
            wd == 4
            and (
                datetime.strptime("09:15", "%H:%M").time() <= t_now <= datetime.strptime("12:00", "%H:%M").time()
                or datetime.strptime("14:30", "%H:%M").time() <= t_now <= datetime.strptime("16:30", "%H:%M").time()
            )
        )
    )
    sess_lbl = "PSX SESSION OPEN" if psx_open else "PSX MARKET CLOSED"

    st.markdown(
        f"""
        <div class="moon-sb-crest">
            <div style="display:flex; align-items:center; gap:10px;">
                {moon_hunter_logo_svg()}
                <div>
                    <div class="moon-sb-title">MoON <span>PSX HUNTER</span></div>
                    <div class="moon-sb-sub">V2.5 Trading Intelligence</div>
                </div>
            </div>
            <div class="moon-sb-session">{sess_lbl} · {now_pkt.strftime('%I:%M %p PKT')}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Data feed")
    mode_labels = {
        "auto": "Auto (Live → Sample)",
        "live_dps": "Live PSX Official",
        "sample": "Sample Simulator",
    }
    if "sb_mode" not in st.session_state:
        st.session_state["sb_mode"] = DEFAULT_CONFIG.data_mode.lower()

    selected_mode = st.selectbox(
        "Feed mode",
        options=list(mode_labels.keys()),
        index=list(mode_labels.keys()).index(st.session_state["sb_mode"]) if st.session_state["sb_mode"] in mode_labels else 0,
        format_func=lambda k: mode_labels[k],
    )
    st.session_state["sb_mode"] = selected_mode

    max_syms = st.slider("Top liquid stocks to scan", min_value=20, max_value=150, value=60, step=10)
    fetch_intraday = st.checkbox(
        "Simulated 1H/4H intraday (Sample mode only)",
        value=False,
        disabled=(selected_mode == "live_dps"),
    )
    run_btn = st.button("Run full PSX scan", type="primary", icon=":material/refresh:", width="stretch")

    st.divider()
    st.subheader("Quick symbol lookup")
    quick_sym = st.text_input("PSX ticker", placeholder="e.g., MEBL, OGDC, LUCK").strip().upper()
    if st.button("Analyze symbol", icon=":material/search:", width="stretch"):
        hunted, h_msg = _hunt_single_symbol(quick_sym, selected_mode)
        if hunted is not None:
            st.session_state["hunted_stock"] = hunted
            st.session_state["selected_symbol"] = hunted.symbol
            st.success(h_msg)
        else:
            st.error(h_msg)

    st.divider()
    st.subheader("Risk & exposure defaults")
    capital_pkr = st.number_input("Trading capital (PKR)", min_value=50_000, max_value=500_000_000, value=1_000_000, step=50_000)
    risk_pct = st.slider("Max risk per trade (%)", min_value=0.25, max_value=3.0, value=1.0, step=0.25)
    slippage_pct = st.slider("Slippage assumption (%)", min_value=0.0, max_value=1.0, value=0.20, step=0.05) / 100.0
    max_pos_pct = st.slider("Max single position (%)", min_value=5.0, max_value=50.0, value=20.0, step=5.0)
    max_sec_pct = st.slider("Max sector exposure (%)", min_value=10.0, max_value=75.0, value=35.0, step=5.0)
    max_port_pct = st.slider("Max portfolio exposure (%)", min_value=20.0, max_value=100.0, value=80.0, step=5.0)
    st.caption(f"Risk budget / trade: **PKR {capital_pkr * risk_pct / 100.0:,.0f}**")


# ==============================================================================
# DATA LOADING (NEVER SILENTLY SUBSTITUTE SAMPLE DATA IN LIVE MODE!)
# ==============================================================================
live_error_msg: str | None = None
if run_btn or "scan_output" not in st.session_state or st.session_state.get("last_mode") != selected_mode:
    try:
        out, note = _execute_scan(selected_mode, fetch_intraday, max_syms, force_refresh=run_btn)
        st.session_state["scan_output"] = out
        st.session_state["provider_note"] = note
        st.session_state["last_mode"] = selected_mode
        st.session_state["scan_error"] = None
    except Exception as exc:
        live_error_msg = str(exc)
        st.session_state["scan_error"] = live_error_msg
        st.session_state["last_mode"] = selected_mode
        if selected_mode == "live_dps":
            st.session_state["scan_output"] = None
        else:
            st.error(f"Scan error: {exc}", title="DATA UNAVAILABLE")
            st.stop()

if st.session_state.get("scan_error") and st.session_state.get("scan_output") is None:
    st.markdown(
        f"""
        <div class="moon-topbar">
            <div class="moon-topbar-left">
                <div class="moon-logo-box">{moon_hunter_logo_svg()}</div>
                <div>
                    <div class="moon-title">MoON <span>PSX HUNTER</span> V2.5</div>
                    <div class="moon-sub">Live mode selected — simulated data is never substituted silently.</div>
                </div>
            </div>
            <span class="moon-fresh-pill fresh-bad">DATA UNAVAILABLE</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.error(
        f"Live PSX feed failed: {st.session_state['scan_error']}\n\n"
        "Switch feed mode to **Auto** or **Sample Simulator** explicitly in the sidebar if you want to test offline.",
        title="DATA UNAVAILABLE",
    )
    st.stop()

scan: FullScanOutput = st.session_state["scan_output"]
qm = scan.quality_meta
mkt = scan.market
db = _get_db()
open_symbols = db.get_open_symbols()
analyses_map = {a.symbol: a for a in scan.all_analyses}
quant_map = compute_all_quant_metrics(scan.all_analyses, scan.kse100_history)

if "hunted_stock" in st.session_state:
    hs: StockAnalysis = st.session_state["hunted_stock"]
    if hs.symbol not in analyses_map:
        analyses_map[hs.symbol] = hs

if "selected_symbol" not in st.session_state or st.session_state["selected_symbol"] not in analyses_map:
    st.session_state["selected_symbol"] = (
        scan.buy_watchlist[0].symbol if scan.buy_watchlist else (scan.all_analyses[0].symbol if scan.all_analyses else "")
    )

# ==============================================================================
# HEADER & DATA-QUALITY TRANSPARENCY BANNER
# ==============================================================================
fresh_cls = _freshness_css(qm.freshness)
kse_str = (
    f"{mkt.kse100_close:,.2f} ({mkt.kse100_change_pct:+.2f}%)"
    if mkt.kse100_trend != "UNAVAILABLE"
    else "DATA UNAVAILABLE"
)
st.markdown(
    f"""
    <div class="moon-topbar">
        <div class="moon-topbar-left">
            <div class="moon-logo-box">{moon_hunter_logo_svg()}</div>
            <div>
                <div class="moon-title">MoON <span>PSX HUNTER</span> V2.5</div>
                <div class="moon-sub">
                    Source: <b>{qm.source_name}</b> · Data Date: <b>{qm.underlying_data_date or 'N/A'}</b>
                    · KSE-100: <b>{kse_str}</b> · Regime: <b>{mkt.regime}</b>
                </div>
            </div>
        </div>
        <span class="moon-fresh-pill {fresh_cls}">{qm.freshness.value}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

if qm.freshness == DataFreshness.SAMPLE_SIMULATED:
    st.warning(
        f"{st.session_state.get('provider_note', 'Offline simulation active.')} "
        "Values below are synthetic — do NOT place real trades based on simulated data.",
        title="Sample Simulation Mode (NOT Live Market Data)",
    )
elif qm.freshness == DataFreshness.DATA_UNAVAILABLE or mkt.regime == "DATA UNAVAILABLE":
    st.error(
        "Benchmark or market-data feed is incomplete. Buy signals are withheld until verified data is restored.",
        title="DATA UNAVAILABLE / Incomplete Market Feed",
    )
if qm.stale_warning:
    st.warning(qm.stale_warning, title="Stale Market Data Alert")
for note in qm.notes:
    if "dropped multiple connections" in note or "using cached snapshot" in note:
        st.warning(note, title="Provider Connectivity Note")
for sw in scan.scan_warnings:
    st.info(sw)

# ==============================================================================
# TOP KPI STRIP (Realized vs Unrealized P&L strictly separated!)
# ==============================================================================
tracked_all = db.get_watchlist_trades()
open_trades = [t for t in tracked_all if t["status"] == "OPEN"]
closed_trades = [t for t in tracked_all if t["status"] == "CLOSED"]
deployed_pkr, sector_exp_map = db.get_open_exposure_summary()
unrealized_pkr = sum(
    ((analyses_map[t["symbol"]].current_price if t["symbol"] in analyses_map else float(t["entry_price"])) - float(t["entry_price"]))
    * int(t["shares"])
    * (1.0 if t["direction"] == "LONG" else -1.0)
    for t in open_trades
)
realized_pkr = sum(float(t["realized_pnl_pkr"]) for t in closed_trades)
closed_wins = sum(1 for t in closed_trades if float(t["realized_pnl_pkr"]) > 0)
closed_wr = (closed_wins / len(closed_trades) * 100.0) if closed_trades else 0.0

k1, k2, k3, k4, k5 = st.columns(5)
k1.markdown(f'<div class="moon-kpi-card"><div class="moon-kpi-lbl">Validated Stocks</div><div class="moon-kpi-val">{len(scan.all_analyses)}</div><div class="moon-kpi-sub">{len(scan.excluded_stocks)} excluded / filtered</div></div>', unsafe_allow_html=True)
k2.markdown(f'<div class="moon-kpi-card"><div class="moon-kpi-lbl">Qualifying Buys</div><div class="moon-kpi-val" style="color:#86EFAC;">{len(scan.buy_watchlist)}</div><div class="moon-kpi-sub">Never padded with weak picks</div></div>', unsafe_allow_html=True)
k3.markdown(f'<div class="moon-kpi-card"><div class="moon-kpi-lbl">Open Exposure</div><div class="moon-kpi-val">PKR {deployed_pkr:,.0f}</div><div class="moon-kpi-sub">{(deployed_pkr / capital_pkr * 100):.1f}% of capital (cap {max_port_pct:.0f}%)</div></div>', unsafe_allow_html=True)
k4.markdown(f'<div class="moon-kpi-card"><div class="moon-kpi-lbl">Unrealized P&L (Open)</div><div class="moon-kpi-val" style="color:{"#86EFAC" if unrealized_pkr>=0 else "#FCA5A5"};">PKR {unrealized_pkr:+,.0f}</div><div class="moon-kpi-sub">{len(open_trades)} open (mark-to-market)</div></div>', unsafe_allow_html=True)
k5.markdown(f'<div class="moon-kpi-card"><div class="moon-kpi-lbl">Realized P&L (Closed)</div><div class="moon-kpi-val" style="color:{"#86EFAC" if realized_pkr>=0 else "#FCA5A5"};">PKR {realized_pkr:+,.0f}</div><div class="moon-kpi-sub">Win rate: {closed_wr:.0f}% ({len(closed_trades)} closed)</div></div>', unsafe_allow_html=True)

# ==============================================================================
# NAVIGATION TABS
# ==============================================================================
tab_scanner, tab_quant, tab_matrix, tab_chart, tab_market, tab_risk, tab_portfolio, tab_backtest, tab_report = st.tabs(
    [
        "Scanner & Setups",
        "Quant Lab",
        "Full Matrix & Exports",
        "Deep Chart & Technicals",
        "PSX Market & Sectors",
        "Risk Calculator",
        "Portfolio Tracker",
        "Backtesting",
        "Reports & History",
    ]
)

# ------------------------------------------------------------------------------
# TAB 1: SCANNER & SETUPS
# ------------------------------------------------------------------------------
with tab_scanner:
    radar_options = [
        "All Setups",
        "High-Conviction",
        "Breakout Watchlist",
        "Support Reversal",
        "Accumulation Proxy",
        "Avoid / Bearish",
    ]
    radar_choice = st.segmented_control(
        "Filter setups",
        options=radar_options,
        default="All Setups",
        label_visibility="collapsed",
    ) or "All Setups"

    if radar_choice == "All Setups":
        if scan.buy_watchlist:
            _render_setup_panel(
                "High-Conviction Buy Watchlist (Qualified Only)", "buys",
                scan.buy_watchlist, db, open_symbols, capital_pkr, risk_pct,
                slippage_pct, max_pos_pct, max_sec_pct, max_port_pct,
            )
        else:
            st.info(
                "No ordinary share satisfied all multi-indicator, volume, liquidity, risk/reward, and market-regime criteria today.",
                title="No Qualifying Buy Setup Found Today",
            )
        buy_syms = {x.symbol for x in scan.buy_watchlist}
        others = [a for a in scan.all_analyses if a.symbol not in buy_syms]
        if others:
            _render_setup_panel(
                "Developing Setups & Market Radar", "radar",
                others, db, open_symbols, capital_pkr, risk_pct,
                slippage_pct, max_pos_pct, max_sec_pct, max_port_pct,
            )
    else:
        flt_map = {
            "High-Conviction": [a for a in scan.all_analyses if a.signal == SignalClass.STRONG_BUY],
            "Breakout Watchlist": [a for a in scan.all_analyses if a.signal == SignalClass.BREAKOUT_WATCHLIST],
            "Support Reversal": [a for a in scan.all_analyses if a.signal == SignalClass.SUPPORT_REVERSAL or a.sr.is_support_retest],
            "Accumulation Proxy": [a for a in scan.all_analyses if a.vol.accumulation_detected or a.vol.institutional_signal],
            "Avoid / Bearish": [a for a in scan.all_analyses if a.signal == SignalClass.AVOID_BEARISH],
        }
        _render_setup_panel(
            f"Filtered Setups — {radar_choice}", "flt",
            flt_map.get(radar_choice, []), db, open_symbols, capital_pkr, risk_pct,
            slippage_pct, max_pos_pct, max_sec_pct, max_port_pct,
        )

    sel_sym = st.session_state.get("selected_symbol")
    if sel_sym and sel_sym in analyses_map:
        sel_a = analyses_map[sel_sym]
        st.divider()
        st.subheader(f"Selected Setup Snapshot — {sel_a.symbol} ({sel_a.company_name})")
        col_i, col_c = st.columns([1.1, 2.4])
        with col_i:
            st.markdown(_signal_badge_html(sel_a), unsafe_allow_html=True)
            st.plotly_chart(build_conviction_gauge(sel_a), width="stretch")
            st.caption(f"**Data:** {sel_a.data_freshness} · As of `{sel_a.data_as_of_date}`")
            st.write(f"**Reference Price:** PKR {sel_a.current_price:.2f} ({sel_a.change_pct:+.2f}%)")
            st.write(f"**Entry Range:** PKR {sel_a.entry_low:.2f} – {sel_a.entry_high:.2f}")
            st.write(f"**Confirmation Price:** PKR {sel_a.confirmation_price:.2f}")
            st.write(f"**Stop Loss:** PKR {sel_a.stop_loss:.2f}")
            st.write(f"**Structural Resistance / T1:** PKR {sel_a.resistance_level:.2f} / {sel_a.target_1:.2f}")
            st.write(f"**Risk:Reward:** {sel_a.risk_reward_ratio:.2f}:1 · **Horizon:** {sel_a.expected_holding_period}")
            st.write(f"**Independent Bullish Groups:** {sel_a.bullish_confirmations_count}/5")
            st.write("**Supporting Evidence:**")
            for j in sel_a.technical_justification[:6]:
                st.caption(f"• {j}")
            if sel_a.warnings:
                st.write("**Warnings:**")
                for w in sel_a.warnings[:5]:
                    st.caption(f"⚠ {w}")
        with col_c:
            st.plotly_chart(build_stock_technical_chart(sel_a, lookback_bars=110), width="stretch")

# ------------------------------------------------------------------------------
# TAB 2: QUANT LAB (RS/BETA, SQUEEZE, SCREENER, CORRELATION/VaR, VALUE)
# ------------------------------------------------------------------------------
with tab_quant:
    st.subheader("Quant Lab — Institutional Analytics (Zero Fabricated Data)")
    ql_mode = st.segmented_control(
        "Quant Lab module",
        options=[
            "RS & Beta vs KSE-100",
            "Volatility Squeeze",
            "Custom Screener",
            "Correlation & VaR Risk",
            "Dividend & Value Leaders",
        ],
        default="RS & Beta vs KSE-100",
        label_visibility="collapsed",
    ) or "RS & Beta vs KSE-100"

    if not scan.all_analyses:
        st.info("No validated stocks available. Run a scan first.")
    elif ql_mode == "RS & Beta vs KSE-100":
        rs_rows = [
            {
                "Symbol": a.symbol,
                "Sector": a.sector,
                "Price": a.current_price,
                "Score": a.total_score,
                "RS 20D %": qm_s.rs_20d_pct,
                "RS 60D %": qm_s.rs_60d_pct,
                "RS 120D %": qm_s.rs_120d_pct,
                "Beta 60D": qm_s.beta_60d,
                "Corr KSE100": qm_s.corr_kse100_60d,
                "Vol %": qm_s.annualized_vol_pct,
                "Squeeze": qm_s.squeeze_status,
                "RS Label": qm_s.rs_label,
            }
            for a in scan.all_analyses
            if (qm_s := quant_map.get(a.symbol)) is not None
        ]
        scatter_rows = [r for r in rs_rows if r["Beta 60D"] is not None and r["RS 60D %"] is not None]
        if scatter_rows:
            st.plotly_chart(build_rs_beta_scatter(scatter_rows), width="stretch")
        else:
            st.info("KSE-100 overlapping history unavailable — relative strength and beta cannot be computed.")
        st.dataframe(
            pd.DataFrame(rs_rows).sort_values("RS 60D %", ascending=False, na_position="last"),
            width="stretch",
            hide_index=True,
        )

    elif ql_mode == "Volatility Squeeze":
        st.caption(
            "Bollinger Bands (20, 2.0) inside Keltner Channels (20, 1.5×ATR). "
            "**SQUEEZE ON** highlights tight price compression before potential expansion; direction is NOT guaranteed."
        )
        sq_rows = [
            {
                "Symbol": a.symbol,
                "Sector": a.sector,
                "Price": a.current_price,
                "Score": a.total_score,
                "Squeeze": qm_s.squeeze_status,
                "BB Width Pct": qm_s.bb_width_pct_rank,
                "RVOL": a.rvol,
                "RSI": a.rsi_14,
                "Signal": a.signal.value,
                "Range Pos %": qm_s.range_position_pct,
            }
            for a in scan.all_analyses
            if (qm_s := quant_map.get(a.symbol)) is not None and qm_s.bb_width_pct_rank is not None
        ]
        if sq_rows:
            c_sq1, c_sq2 = st.columns([1.25, 1.35])
            with c_sq1:
                st.plotly_chart(build_squeeze_bar_chart(sq_rows), width="stretch")
            with c_sq2:
                st.dataframe(
                    pd.DataFrame(sq_rows).sort_values("BB Width Pct", ascending=True),
                    width="stretch",
                    hide_index=True,
                    height=420,
                )
        else:
            st.info("Insufficient history to evaluate volatility squeezes.")

    elif ql_mode == "Custom Screener":
        st.caption("Combine technical, relative-strength, squeeze, and fundamental filters. Export matches instantly.")
        sc1, sc2, sc3, sc4 = st.columns(4)
        min_sc = sc1.slider("Min Score", 0, 100, 50, key="ql_min_sc")
        min_rvol = sc2.slider("Min RVOL", 0.0, 4.0, 0.8, 0.1, key="ql_min_rvol")
        min_rs60 = sc3.slider("Min RS 60D % vs KSE-100", -40.0, 40.0, -40.0, 2.0, key="ql_min_rs")
        max_pe = sc4.number_input("Max P/E (0 = ignore)", min_value=0.0, max_value=100.0, value=0.0, step=1.0, key="ql_max_pe")

        sf1, sf2, sf3, sf4 = st.columns(4)
        min_div = sf1.number_input("Min Div Yield %", min_value=0.0, max_value=40.0, value=0.0, step=0.5, key="ql_min_div")
        only_squeeze = sf2.checkbox("Squeeze ON / Fired only", value=False, key="ql_sq_only")
        only_near_sup = sf3.checkbox("Near Support only", value=False, key="ql_sup_only")
        excl_avoid = sf4.checkbox("Exclude AVOID / BEARISH", value=True, key="ql_excl_avoid")

        matches = []
        for a in scan.all_analyses:
            qm_s = quant_map.get(a.symbol)
            if a.total_score < min_sc or a.rvol < min_rvol:
                continue
            if excl_avoid and a.signal == SignalClass.AVOID_BEARISH:
                continue
            if only_near_sup and not a.sr.is_near_support:
                continue
            if only_squeeze and (not qm_s or qm_s.squeeze_status not in ("SQUEEZE ON", "FIRED BULLISH")):
                continue
            if min_rs60 > -40.0 and (not qm_s or qm_s.rs_60d_pct is None or qm_s.rs_60d_pct < min_rs60):
                continue
            if max_pe > 0 and (a.pe_ratio is None or a.pe_ratio <= 0 or a.pe_ratio > max_pe):
                continue
            if min_div > 0 and (a.dividend_yield is None or a.dividend_yield < min_div):
                continue
            matches.append(
                {
                    "Symbol": a.symbol,
                    "Sector": a.sector,
                    "Price": a.current_price,
                    "Score": a.total_score,
                    "Signal": a.signal.value,
                    "RVOL": a.rvol,
                    "RSI": a.rsi_14,
                    "RS 60D %": qm_s.rs_60d_pct if qm_s else None,
                    "Squeeze": qm_s.squeeze_status if qm_s else "UNAVAILABLE",
                    "P/E": round(a.pe_ratio, 2) if a.pe_ratio else None,
                    "Div Yield %": round(a.dividend_yield, 2) if a.dividend_yield is not None else None,
                    "VaR 95% %": qm_s.var_95_daily_pct if qm_s else None,
                }
            )
        st.metric("Matching Stocks", len(matches))
        if matches:
            mdf = pd.DataFrame(matches)
            st.dataframe(mdf, width="stretch", hide_index=True)
            st.download_button(
                "Download Filtered Screener CSV",
                data=mdf.to_csv(index=False).encode("utf-8"),
                file_name=f"moon_psx_screener_{datetime.now(PKT).strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
            )
        else:
            st.info("No stocks match these filters. Relax one or more criteria.")

    elif ql_mode == "Correlation & VaR Risk":
        avail_syms = sorted(scan.raw_histories.keys())
        default_corr = [s for s in open_symbols if s in avail_syms]
        if len(default_corr) < 2:
            default_corr = [a.symbol for a in scan.all_analyses[:8] if a.symbol in avail_syms]
        picked = st.multiselect(
            "Select 2 to 12 symbols for correlation & tail-risk check",
            options=avail_syms,
            default=default_corr[:8],
            max_selections=12,
        )
        if len(picked) >= 2:
            corr_df = compute_correlation_matrix(scan.raw_histories, picked, lookback_days=90)
            if not corr_df.empty:
                st.plotly_chart(build_correlation_heatmap(corr_df), width="stretch")
                hi_pairs = find_high_correlation_pairs(corr_df, threshold=0.75)
                if hi_pairs:
                    st.warning("Highly correlated pairs detected (≥ 0.75) — holding both increases sector/factor concentration risk.")
                    st.dataframe(pd.DataFrame(hi_pairs), width="stretch", hide_index=True)
                else:
                    st.success("No pairs exceed 0.75 daily return correlation in the last 90 sessions.")
        else:
            st.info("Select at least 2 symbols to compute the correlation matrix.")

        st.markdown("#### Empirical Historical Risk Metrics (95% Daily VaR / CVaR / Max Drawdown)")
        risk_rows = [
            {
                "Symbol": a.symbol,
                "Sector": a.sector,
                "Ann Vol %": qm_s.annualized_vol_pct,
                "VaR 95% (Daily %)": qm_s.var_95_daily_pct,
                "CVaR 95% (Daily %)": qm_s.cvar_95_daily_pct,
                "Est. VaR PKR (per 100k)": round(qm_s.var_95_daily_pct * 1000.0, 0) if qm_s.var_95_daily_pct is not None else None,
                "Max Drawdown %": qm_s.max_drawdown_pct,
                "From High %": qm_s.pct_from_high,
                "Range Pos %": qm_s.range_position_pct,
            }
            for a in scan.all_analyses
            if (qm_s := quant_map.get(a.symbol)) is not None
        ]
        st.dataframe(
            pd.DataFrame(risk_rows).sort_values("VaR 95% (Daily %)", ascending=False, na_position="last"),
            width="stretch",
            hide_index=True,
        )

    else:  # Dividend & Value Leaders
        st.caption("Real screener-reported fundamentals only (missing values remain blank — never invented).")
        val_rows = [
            {
                "Symbol": a.symbol,
                "Company": a.company_name,
                "Sector": a.sector,
                "Price": a.current_price,
                "P/E": round(a.pe_ratio, 2) if (a.pe_ratio is not None and a.pe_ratio > 0) else None,
                "Div Yield %": round(a.dividend_yield, 2) if a.dividend_yield is not None else None,
                "Mkt Cap (Bn PKR)": round(a.market_cap_pkr / 1e9, 2) if a.market_cap_pkr else None,
                "1Y Chg %": round(a.change_1y_pct, 2) if a.change_1y_pct is not None else None,
                "Score": a.total_score,
                "Signal": a.signal.value,
            }
            for a in scan.all_analyses
        ]
        vdf = pd.DataFrame(val_rows)
        has_fund = vdf["P/E"].notna().any() or vdf["Div Yield %"].notna().any()
        if not has_fund:
            st.info("Fundamental metrics (P/E, Dividend Yield) are unavailable in the current feed mode. Switch to Live PSX Official / Auto.")
        else:
            dv1, dv2 = st.columns(2)
            with dv1:
                st.markdown("#### Top Dividend Yield")
                st.dataframe(
                    vdf.sort_values("Div Yield %", ascending=False, na_position="last").head(12),
                    width="stretch",
                    hide_index=True,
                )
            with dv2:
                st.markdown("#### Lowest Positive P/E")
                pe_df = vdf[vdf["P/E"].notna() & (vdf["P/E"] > 0)].sort_values("P/E", ascending=True).head(12)
                st.dataframe(pe_df, width="stretch", hide_index=True)


# ------------------------------------------------------------------------------
# TAB 3: FULL MATRIX & EXPORTS
# ------------------------------------------------------------------------------
with tab_matrix:
    st.subheader("Full PSX Validated Universe Matrix")
    f1, f2, f3 = st.columns(3)
    sec_filter = f1.multiselect("Filter by sector", options=DEFAULT_CONFIG.sectors, default=[])
    sig_filter = f2.multiselect("Filter by signal", options=[s.value for s in SignalClass], default=[])
    min_score_flt = f3.slider("Minimum score", 0, 100, 0)

    filtered_all = [
        a for a in scan.all_analyses
        if (not sec_filter or a.sector in sec_filter)
        and (not sig_filter or a.signal.value in sig_filter)
        and a.total_score >= min_score_flt
    ]
    full_df = analyses_to_dataframe(filtered_all)
    st.dataframe(full_df, width="stretch", hide_index=True, height=480)

    dl1, dl2, dl3 = st.columns(3)
    dl1.download_button(
        "Download CSV",
        data=full_df.to_csv(index=False).encode("utf-8"),
        file_name=f"moon_psx_hunter_{datetime.now(PKT).strftime('%Y%m%d_%H%M')}.csv",
        mime="text/csv",
        width="stretch",
    )
    dl2.download_button(
        "Download Excel (.xlsx)",
        data=export_excel_bytes(scan),
        file_name=f"moon_psx_hunter_{datetime.now(PKT).strftime('%Y%m%d_%H%M')}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
    )
    dl3.download_button(
        "Download Report (.md)",
        data=generate_daily_scan_markdown(scan).encode("utf-8"),
        file_name=f"moon_psx_hunter_report_{datetime.now(PKT).strftime('%Y%m%d_%H%M')}.md",
        mime="text/markdown",
        width="stretch",
    )

    with st.expander(f"Excluded / non-ordinary / illiquid symbols ({len(scan.excluded_stocks)})"):
        if scan.excluded_stocks:
            st.dataframe(pd.DataFrame(scan.excluded_stocks), width="stretch", hide_index=True)

# ------------------------------------------------------------------------------
# TAB 3: DEEP CHART & TECHNICALS
# ------------------------------------------------------------------------------
with tab_chart:
    symbols_sorted = sorted(analyses_map.keys(), key=lambda s: analyses_map[s].total_score, reverse=True)
    if not symbols_sorted:
        st.info("No validated stocks available to chart.")
    else:
        default_idx = symbols_sorted.index(st.session_state["selected_symbol"]) if st.session_state.get("selected_symbol") in symbols_sorted else 0
        c_sel, c_ov1, c_ov2 = st.columns([2.0, 1.0, 1.0], vertical_alignment="bottom")
        chosen = c_sel.selectbox("Select stock for technical analysis", symbols_sorted, index=default_idx)
        show_bb = c_ov1.checkbox("Bollinger Bands", value=True)
        show_dz = c_ov2.checkbox("Demand/Supply zones", value=True)
        st.session_state["selected_symbol"] = chosen
        a = analyses_map[chosen]

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Price (PKR)", f"{a.current_price:.2f}", f"{a.change_pct:+.2f}%")
        m2.metric("Total score", f"{a.total_score}/100", a.grade.value)
        m3.metric("RVOL", f"{a.rvol:.2f}x", a.vol.pressure_label)
        m4.metric("RSI / MFI", f"{a.rsi_14:.1f} / {a.mfi_14:.1f}", f"ADX {a.adx_14:.1f}")
        m5.metric("ATR / R:R", f"PKR {a.atr_14:.2f}", f"{a.risk_reward_ratio:.2f}:1")

        if a.corporate_action_warning:
            st.warning(a.corporate_action_warning, title="Corporate Action / Discontinuity Alert")
        for vn in a.validation_notes:
            st.caption(f"Data note: {vn}")

        qa = quant_map.get(chosen)
        if qa is not None:
            q1, q2, q3, q4, q5 = st.columns(5)
            q1.metric("RS vs KSE-100 (60D)", f"{qa.rs_60d_pct:+.2f}%" if qa.rs_60d_pct is not None else "N/A", qa.rs_label)
            q2.metric("Beta (60D)", f"{qa.beta_60d:.2f}" if qa.beta_60d is not None else "N/A", f"Corr {qa.corr_kse100_60d:.2f}" if qa.corr_kse100_60d is not None else "No benchmark")
            q3.metric("Volatility Squeeze", qa.squeeze_status, f"BB Pct {qa.bb_width_pct_rank:.0f}%" if qa.bb_width_pct_rank is not None else "N/A")
            q4.metric("95% Daily VaR", f"{qa.var_95_daily_pct:.2f}%" if qa.var_95_daily_pct is not None else "N/A", f"Max DD {qa.max_drawdown_pct:.1f}%" if qa.max_drawdown_pct is not None else "N/A")
            q5.metric("Range Position (1Y)", f"{qa.range_position_pct:.0f}%" if qa.range_position_pct is not None else "N/A", f"{qa.pct_from_high:+.1f}% from high" if qa.pct_from_high is not None else "N/A")
            fvg_parts = []
            if qa.unfilled_bull_fvg:
                fvg_parts.append(f"Unfilled Bullish FVG: `PKR {qa.unfilled_bull_fvg[0]:.2f}–{qa.unfilled_bull_fvg[1]:.2f}`")
            if qa.unfilled_bear_fvg:
                fvg_parts.append(f"Unfilled Bearish FVG: `PKR {qa.unfilled_bear_fvg[0]:.2f}–{qa.unfilled_bear_fvg[1]:.2f}`")
            if fvg_parts:
                st.caption(" · ".join(fvg_parts))

        st.plotly_chart(build_stock_technical_chart(a, lookback_bars=150, show_bollinger=show_bb, show_zones=show_dz), width="stretch")

        c_l, c_m, c_r = st.columns(3)
        with c_l:
            st.markdown("#### Support & resistance")
            st.write(f"**Major supports:** {', '.join(f'{x:.2f}' for x in a.sr.major_supports) or '-'}")
            st.write(f"**Minor supports:** {', '.join(f'{x:.2f}' for x in a.sr.minor_supports) or '-'}")
            st.write(f"**Major resistances:** {', '.join(f'{x:.2f}' for x in a.sr.major_resistances) or '-'}")
            st.write(f"**Minor resistances:** {', '.join(f'{x:.2f}' for x in a.sr.minor_resistances) or '-'}")
            st.write(f"**EMA9 / EMA20:** `{a.ema_9:.2f}` / `{a.ema_20:.2f}`")
            st.write(f"**SMA50 / 100 / 200:** `{a.sma_50:.2f}` / `{a.sma_100:.2f}` / `{a.sma_200:.2f}`")
            st.write(f"**Breakout / Breakdown:** `{a.sr.breakout_level:.2f}` / `{a.sr.breakdown_level:.2f}`")
            st.write(f"**VWAP (Intraday):** `{a.vwap:.2f}`" if a.vwap else "**VWAP:** N/A (EOD only)")
        with c_m:
            st.markdown("#### Patterns & multi-timeframe")
            if a.patterns:
                for p in a.patterns:
                    st.write(f"- **{p.name}** (`{p.status}`) — Break `{p.breakout_price}`, Inv `{p.invalidation_price}`")
            else:
                st.write("No qualifying multi-bar chart pattern detected.")
            mtf_rows = [
                {
                    "TF": tf,
                    "Available": "Yes" if info.available else "No",
                    "Trend": info.trend,
                    "RSI": f"{info.rsi:.1f}" if info.rsi is not None else "N/A",
                    "Note": info.note,
                }
                for tf, info in a.mtf.items()
            ]
            st.dataframe(pd.DataFrame(mtf_rows), width="stretch", hide_index=True)
        with c_r:
            st.markdown("#### 100-point score breakdown")
            sb = a.score_breakdown
            st.dataframe(
                pd.DataFrame([
                    {"Category": "Trend strength (15)", "Score": sb.trend_strength},
                    {"Category": "Support & resistance (15)", "Score": sb.support_resistance},
                    {"Category": "Volume confirmation (20)", "Score": sb.volume_confirmation},
                    {"Category": "RSI & MACD momentum (15)", "Score": sb.rsi_macd_momentum},
                    {"Category": "Chart patterns (10)", "Score": sb.chart_patterns},
                    {"Category": "Accumulation proxy (10)", "Score": sb.accumulation_signals},
                    {"Category": "Risk / reward (10)", "Score": sb.risk_reward},
                    {"Category": "Market alignment (5)", "Score": sb.market_alignment},
                ]),
                width="stretch",
                hide_index=True,
            )

        if len(symbols_sorted) >= 2:
            st.divider()
            st.markdown("#### Multi-stock comparison radar")
            duel_picks = st.multiselect("Compare 2 to 4 stocks", symbols_sorted, default=symbols_sorted[:3], max_selections=4)
            if len(duel_picks) >= 2:
                st.plotly_chart(build_stock_comparison_radar([analyses_map[s] for s in duel_picks]), width="stretch")

# ------------------------------------------------------------------------------
# TAB 4: PSX MARKET & SECTORS
# ------------------------------------------------------------------------------
with tab_market:
    st.subheader("Pakistan Stock Exchange Market Regime & Sector Strength")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "KSE-100 Index",
        f"{mkt.kse100_close:,.2f}" if mkt.kse100_trend != "UNAVAILABLE" else "UNAVAILABLE",
        f"{mkt.kse100_change_pct:+.2f}% ({mkt.kse100_trend})" if mkt.kse100_trend != "UNAVAILABLE" else "No index feed",
    )
    m2.metric(
        "KSE-30 Index",
        f"{mkt.kse30_close:,.2f}" if mkt.kse30_close else "UNAVAILABLE",
        f"{mkt.kse30_change_pct:+.2f}%" if mkt.kse30_change_pct is not None else mkt.kse30_trend,
    )
    m3.metric("Breadth (Adv / Dec)", f"{mkt.advancers} / {mkt.decliners}", f"A/D {mkt.ad_ratio:.2f} · {mkt.pct_above_sma50:.1f}% > SMA50")
    m4.metric("Market regime", mkt.regime, f"Score {mkt.regime_score}/100")

    for note in mkt.summary_notes:
        st.write(f"• {note}")

    st.plotly_chart(build_sector_treemap(scan.all_analyses), width="stretch")

    st.markdown("#### Sector relative strength ranking")
    sec_df = pd.DataFrame([s.__dict__ for s in mkt.sector_table])
    sec_df.columns = [
        "Sector", "Stocks", "Advancers", "Decliners", "Avg Chg %",
        "RS vs KSE-100", "Avg RVOL", "% > SMA50", "Top Stock", "Top Score", "Status",
    ]
    st.dataframe(sec_df, width="stretch", hide_index=True)

# ------------------------------------------------------------------------------
# TAB 5: RISK CALCULATOR
# ------------------------------------------------------------------------------
with tab_risk:
    st.subheader("Exposure-Aware PKR Risk & Position Size Calculator")
    if not scan.all_analyses:
        st.info("Run a scan first to pre-fill stock parameters.")
    else:
        rc1, rc2 = st.columns([1.05, 1.45])
        with rc1:
            r_sym = st.selectbox("Select stock", [a.symbol for a in scan.all_analyses], key="risk_sym")
            ra = analyses_map[r_sym]
            r_cap = st.number_input("Account capital (PKR)", min_value=25_000.0, value=float(capital_pkr), step=50_000.0, key="rcap")
            r_pct = st.slider("Risk per trade (%)", 0.25, 3.0, float(risk_pct), 0.25, key="rpct")
            r_entry = st.number_input("Entry price (PKR)", min_value=0.5, value=float(round((ra.entry_low + ra.entry_high) / 2.0, 2)), step=0.5)
            r_sl = st.number_input("Stop-loss price (PKR)", min_value=0.1, value=float(ra.stop_loss), step=0.5)
            r_t1 = st.number_input("Target 1 (PKR)", min_value=0.5, value=float(max(ra.target_1, r_entry + 0.5)), step=0.5)
            r_t2 = st.number_input("Target 2 (PKR)", min_value=0.5, value=float(max(ra.target_2, r_entry + 1.0)), step=0.5)

        sizing = calculate_position_sizing(
            capital_pkr=r_cap,
            risk_pct=r_pct,
            entry_price=r_entry,
            stop_loss=r_sl,
            target_1=r_t1,
            target_2=r_t2,
            avg_daily_volume=ra.avg_volume_20d,
            distance_to_resistance_pct=ra.sr.distance_to_resistance_pct,
            config=DEFAULT_CONFIG,
            slippage_pct=slippage_pct,
            existing_portfolio_exposure_pkr=deployed_pkr,
            existing_sector_exposure_pkr=sector_exp_map.get(ra.sector, 0.0),
            max_position_exposure_pct=max_pos_pct,
            max_sector_exposure_pct=max_sec_pct,
            max_portfolio_exposure_pct=max_port_pct,
        )
        with rc2:
            s1, s2, s3 = st.columns(3)
            s1.metric("Recommended shares", f"{sizing.recommended_shares:,}", f"Cap: {sizing.sizing_cap_reason}")
            s2.metric("Position value", f"PKR {sizing.position_value_pkr:,.0f}", f"{sizing.position_pct_of_capital:.1f}% of capital")
            s3.metric("Actual risk at SL", f"PKR {sizing.actual_risk_pkr:,.0f}", f"Budget: PKR {sizing.max_risk_pkr:,.0f}")

            p1, p2, p3 = st.columns(3)
            p1.metric("Hypothetical net @ T1", f"PKR {sizing.net_profit_t1_pkr:,.0f}", "Est. after fees & CGT")
            p2.metric("Hypothetical net @ T2", f"PKR {sizing.net_profit_t2_pkr:,.0f}", "Est. after fees & CGT")
            p3.metric("Fees + slippage est.", f"PKR {sizing.total_roundtrip_costs_pkr + sizing.estimated_slippage_pkr:,.0f}", f"Slippage: {sizing.slippage_pct:.2f}%/side")

            st.caption(
                f"Available capital: **PKR {sizing.available_capital_pkr:,.0f}** · "
                f"Projected sector ({ra.sector}) exposure: **{sizing.projected_sector_exposure_pct:.1f}%** (cap {max_sec_pct:.0f}%) · "
                f"Projected portfolio exposure: **{sizing.projected_portfolio_exposure_pct:.1f}%** (cap {max_port_pct:.0f}%) · "
                f"Volume share: **{sizing.liquidity_pct_of_20d_vol:.3f}%** of 20d avg."
            )
            for flg in sizing.flags:
                st.warning(flg)

# ------------------------------------------------------------------------------
# TAB 6: PORTFOLIO TRACKER
# ------------------------------------------------------------------------------
with tab_portfolio:
    st.subheader("Portfolio & Tracked Positions (SQLite)")
    if not tracked_all:
        st.info("No tracked positions yet. Use the **Track** button on any qualifying setup in the Scanner tab.")
    else:
        st.markdown("#### Open positions (mark-to-market unrealized P&L)")
        if not open_trades:
            st.caption("No open positions.")
        else:
            for tr in open_trades:
                sym = tr["symbol"]
                live_p = analyses_map[sym].current_price if sym in analyses_map else float(tr["entry_price"])
                entry_p = float(tr["entry_price"])
                shares = int(tr["shares"])
                unreal = round((live_p - entry_p) * shares * (1.0 if tr["direction"] == "LONG" else -1.0), 2)
                with st.container(border=True):
                    pc1, pc2, pc3, pc4 = st.columns([2.0, 1.8, 1.4, 1.2], vertical_alignment="center")
                    pc1.markdown(f"**{sym}** ({tr.get('sector', 'Other')}) · `{shares:,}` shares")
                    pc2.caption(f"Entry: PKR {entry_p:.2f} · Ref: PKR {live_p:.2f} · SL: PKR {float(tr['stop_loss']):.2f} · T1: PKR {float(tr['target_1']):.2f}")
                    pc3.metric("Unrealized P&L", f"PKR {unreal:+,.0f}")
                    with pc4:
                        if st.button("Close @ ref", key=f"cls_{tr['id']}", type="primary", width="stretch"):
                            db.close_watchlist_trade(int(tr["id"]), live_p, config=DEFAULT_CONFIG)
                            st.rerun()

        st.markdown("#### Closed trades (realized P&L net of configured fees)")
        if not closed_trades:
            st.caption("No closed trades yet.")
        else:
            st.dataframe(
                pd.DataFrame([
                    {
                        "Symbol": t["symbol"],
                        "Sector": t.get("sector", "Other"),
                        "Shares": t["shares"],
                        "Entry PKR": t["entry_price"],
                        "Exit PKR": t["exit_price"],
                        "Entry Fee": t.get("entry_fees_pkr", 0.0),
                        "Exit Fee": t.get("exit_fees_pkr", 0.0),
                        "Realized Net P&L": t["realized_pnl_pkr"],
                        "Date": t["added_date"],
                    }
                    for t in closed_trades
                ]),
                width="stretch",
                hide_index=True,
            )

        if sector_exp_map:
            st.markdown("#### Open sector exposure")
            st.dataframe(
                pd.DataFrame([
                    {
                        "Sector": sec,
                        "Deployed PKR": round(val, 2),
                        "% of Capital": round(val / capital_pkr * 100.0, 1),
                        "Limit %": max_sec_pct,
                    }
                    for sec, val in sorted(sector_exp_map.items(), key=lambda x: x[1], reverse=True)
                ]),
                width="stretch",
                hide_index=True,
            )

# ------------------------------------------------------------------------------
# TAB 7: BACKTESTING DASHBOARD
# ------------------------------------------------------------------------------
with tab_backtest:
    st.subheader("Walk-Forward Historical Backtester (Zero Look-Ahead Bias)")
    bc1, bc2, bc3, bc4, bc5 = st.columns(5)
    bt_scope = bc1.selectbox("Universe scope", ["All Scanned Stocks"] + DEFAULT_CONFIG.sectors + sorted(scan.raw_histories.keys()))
    bt_strat = bc2.selectbox("Strategy setup", ["ALL", "Volume Breakout", "Support Reversal", "Momentum Crossover"])
    bt_rr = bc3.slider("Target R:R multiple", 1.5, 4.0, 2.2, 0.1)
    bt_hold = bc4.slider("Max hold days", 5, 40, 20, 1)
    bt_slip = bc5.slider("Backtest slippage (%)", 0.0, 1.0, 0.2, 0.05) / 100.0

    if st.button("Run walk-forward backtest", type="primary", icon=":material/play_arrow:"):
        if bt_scope == "All Scanned Stocks":
            sub_hist = scan.raw_histories
        elif bt_scope in DEFAULT_CONFIG.sectors:
            sub_hist = {k: v for k, v in scan.raw_histories.items() if v[0] == bt_scope}
        else:
            sub_hist = {bt_scope: scan.raw_histories[bt_scope]} if bt_scope in scan.raw_histories else {}

        bt = run_backtest(
            sub_hist,
            DEFAULT_CONFIG,
            initial_capital_pkr=float(capital_pkr),
            risk_pct=float(risk_pct),
            slippage_pct=bt_slip,
            max_hold_days=bt_hold,
            rr_target_multiple=bt_rr,
            strategy_filter=bt_strat,
            kse100_df=scan.kse100_history,
        )
        st.session_state["last_backtest"] = bt

    if "last_backtest" in st.session_state:
        bt = st.session_state["last_backtest"]
        bm1, bm2, bm3, bm4, bm5, bm6 = st.columns(6)
        bm1.metric("Total trades", bt.total_trades)
        bm2.metric("Win rate", f"{bt.win_rate_pct:.1f}%")
        bm3.metric("Profit factor", f"{bt.profit_factor:.2f}")
        bm4.metric("Max drawdown", f"{bt.max_drawdown_pct:.2f}%")
        bm5.metric("Expectancy", f"PKR {bt.expectancy_pkr:,.0f}", f"{bt.expectancy_r:+.2f} R")
        bm6.metric("Net return", f"{bt.total_return_pct:+.2f}%", f"PKR {bt.total_net_pnl_pkr:+,.0f}")

        rs1, rs2, rs3, rs4 = st.columns(4)
        rs1.metric("Avg win / loss", f"PKR {bt.avg_profit_pkr:,.0f}", f"Loss: PKR {bt.avg_loss_pkr:,.0f}")
        rs2.metric("Avg hold days", f"{bt.avg_holding_days:.1f}")
        rs3.metric("Sharpe (trade proxy)", f"{bt.sharpe_ratio:.2f}" if bt.sharpe_ratio is not None else "N/A")
        rs4.metric("Calmar ratio", f"{bt.calmar_ratio:.2f}" if bt.calmar_ratio is not None else "N/A")

        st.warning(bt.disclaimer, title="Backtest Disclosure")
        for lim in bt.data_limitations:
            st.caption(f"• {lim}")

        st.plotly_chart(build_equity_curve_chart(bt), width="stretch")

        io1, io2 = st.columns(2)
        with io1:
            st.markdown("#### In-sample (first 65%) vs Out-of-sample (last 35%)")
            st.dataframe(
                pd.DataFrame([
                    {"Split": "In-Sample (65%)", **bt.in_sample_stats},
                    {"Split": "Out-of-Sample (35%)", **bt.out_of_sample_stats},
                ]),
                width="stretch",
                hide_index=True,
            )
        with io2:
            st.markdown("#### Performance by market regime")
            if bt.by_regime:
                st.dataframe(
                    pd.DataFrame.from_dict(bt.by_regime, orient="index").reset_index().rename(columns={"index": "Regime"}),
                    width="stretch",
                    hide_index=True,
                )

        if bt.walk_forward_splits:
            st.markdown("#### Rolling walk-forward folds")
            st.dataframe(pd.DataFrame(bt.walk_forward_splits), width="stretch", hide_index=True)

        g1, g2 = st.columns(2)
        with g1:
            st.markdown("#### By sector")
            if bt.by_sector:
                st.dataframe(
                    pd.DataFrame.from_dict(bt.by_sector, orient="index").reset_index().rename(columns={"index": "Sector"}),
                    width="stretch",
                    hide_index=True,
                )
        with g2:
            st.markdown("#### By strategy")
            if bt.by_strategy:
                st.dataframe(
                    pd.DataFrame.from_dict(bt.by_strategy, orient="index").reset_index().rename(columns={"index": "Strategy"}),
                    width="stretch",
                    hide_index=True,
                )

        if bt.trades:
            with st.expander(f"All simulated trades ({len(bt.trades)})"):
                st.dataframe(pd.DataFrame([t.__dict__ for t in bt.trades]), width="stretch", hide_index=True)

# ------------------------------------------------------------------------------
# TAB 8: REPORTS & HISTORY
# ------------------------------------------------------------------------------
with tab_report:
    st.subheader("Daily Intelligence Report")
    st.markdown(generate_daily_scan_markdown(scan))

    st.divider()
    st.subheader("Data Quality & Provider Notes")
    st.json(
        {
            "source_name": qm.source_name,
            "freshness": qm.freshness.value,
            "underlying_data_date": qm.underlying_data_date,
            "is_live_market_open": qm.is_live_market_open,
            "has_intraday_ohlcv": qm.has_intraday_ohlcv,
            "corporate_action_adjusted": qm.corporate_action_adjusted,
            "observed_ohlc_count": qm.observed_ohlc_count,
            "proxy_volume_count": qm.proxy_volume_count,
            "failed_symbols_count": qm.failed_symbols_count,
            "rejected_symbols_count": qm.rejected_symbols_count,
            "notes": qm.notes,
        }
    )

    st.divider()
    st.subheader("Scan History & Signal Tracking (SQLite)")
    h1, h2 = st.columns(2)
    with h1:
        st.markdown("#### Recent scan runs")
        st.dataframe(db.get_scan_runs(limit=15), width="stretch", hide_index=True)
    with h2:
        st.markdown("#### Historical BUY signals vs latest reference price")
        latest_prices = {a.symbol: a.current_price for a in scan.all_analyses}
        perf_df = db.get_historical_signal_performance(latest_prices, limit=50)
        if perf_df.empty:
            st.caption("No historical BUY signals logged yet.")
        else:
            st.dataframe(perf_df, width="stretch", hide_index=True)
