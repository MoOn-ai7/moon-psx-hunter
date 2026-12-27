"""Dark-blue, gold, and white interactive Plotly charts for MoON PSX Hunter V2.5."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from models import BacktestSummary, StockAnalysis

BG_PAPER = "#0A1426"
BG_PLOT = "#101E36"
GRID_COLOR = "rgba(148,163,184,0.16)"
FONT_COLOR = "#E2E8F0"
GOLD = "#F5C451"


def _apply_dark_layout(fig: go.Figure, height: int, title: str = "") -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=BG_PAPER,
        plot_bgcolor=BG_PLOT,
        font=dict(color=FONT_COLOR, family="Plus Jakarta Sans, sans-serif"),
        height=height,
        title=title or None,
        margin=dict(l=16, r=24, t=44, b=16),
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    return fig


def build_stock_technical_chart(
    analysis: StockAnalysis,
    lookback_bars: int = 120,
    show_bollinger: bool = True,
    show_zones: bool = True,
) -> go.Figure:
    """4-pane Plotly chart: Candlesticks/MAs/BB/S&R/Entry/SL/T1-T2, Volume, RSI(14), MACD."""
    df = analysis.df.tail(lookback_bars).copy() if analysis.df is not None else pd.DataFrame()
    if df.empty:
        return go.Figure()

    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.035,
        row_heights=[0.54, 0.14, 0.16, 0.16],
        subplot_titles=(
            f"{analysis.symbol} — {analysis.company_name} (PKR) | {analysis.signal.value} [{analysis.total_score}/100]",
            "Volume & 20D Avg",
            "RSI (14)",
            "MACD (12, 26, 9)",
        ),
    )

    if show_bollinger and "BB_Upper" in df.columns and "BB_Lower" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["BB_Upper"],
                name="BB Upper",
                line=dict(color="rgba(148,163,184,0.45)", width=1, dash="dot"),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["BB_Lower"],
                name="BB Lower",
                fill="tonexty",
                fillcolor="rgba(96,165,250,0.08)",
                line=dict(color="rgba(148,163,184,0.45)", width=1, dash="dot"),
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="Price",
            increasing_line_color="#22C55E",
            decreasing_line_color="#EF4444",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(go.Scatter(x=df.index, y=df["EMA_20"], name="EMA 20", line=dict(color="#60A5FA", width=1.6)), row=1, col=1)
    if "SMA_50" in df.columns and df["SMA_50"].notna().any():
        fig.add_trace(go.Scatter(x=df.index, y=df["SMA_50"], name="SMA 50", line=dict(color=GOLD, width=1.8)), row=1, col=1)
    if "SMA_200" in df.columns and df["SMA_200"].notna().any():
        fig.add_trace(
            go.Scatter(x=df.index, y=df["SMA_200"], name="SMA 200", line=dict(color="#E2E8F0", width=1.3, dash="dash")),
            row=1,
            col=1,
        )

    if show_zones:
        for z_low, z_high in analysis.sr.demand_zones[-2:]:
            fig.add_hrect(
                y0=z_low, y1=z_high, fillcolor="rgba(34,197,94,0.12)", line_width=0,
                annotation_text="Demand", annotation_position="bottom left", row=1, col=1,
            )
        for z_low, z_high in analysis.sr.supply_zones[-2:]:
            fig.add_hrect(
                y0=z_low, y1=z_high, fillcolor="rgba(239,68,68,0.12)", line_width=0,
                annotation_text="Supply", annotation_position="top left", row=1, col=1,
            )

    for sup in analysis.sr.major_supports[:2]:
        fig.add_hline(
            y=sup, line_dash="dot", line_color="#22C55E", line_width=1.2,
            annotation_text=f"S {sup:.2f}", annotation_position="bottom left", row=1, col=1,
        )
    for res in analysis.sr.major_resistances[:2]:
        fig.add_hline(
            y=res, line_dash="dot", line_color="#EF4444", line_width=1.2,
            annotation_text=f"R {res:.2f}", annotation_position="top left", row=1, col=1,
        )

    fig.add_hrect(
        y0=analysis.entry_low, y1=analysis.entry_high, fillcolor="rgba(96,165,250,0.16)", line_width=0,
        annotation_text=f"Entry {analysis.entry_low:.2f}-{analysis.entry_high:.2f}",
        annotation_position="top right", row=1, col=1,
    )
    fig.add_hline(
        y=analysis.stop_loss, line_dash="dash", line_color="#F87171", line_width=1.5,
        annotation_text=f"SL {analysis.stop_loss:.2f}", annotation_position="bottom right", row=1, col=1,
    )
    if analysis.target_1 > analysis.entry_high:
        fig.add_hline(
            y=analysis.target_1, line_dash="dash", line_color="#34D399", line_width=1.5,
            annotation_text=f"T1 {analysis.target_1:.2f}", annotation_position="top right", row=1, col=1,
        )

    vol_colors = ["#22C55E" if c >= o else "#EF4444" for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume", marker_color=vol_colors, opacity=0.78), row=2, col=1)
    if "VOL_SMA_20" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["VOL_SMA_20"], name="Vol Avg 20", line=dict(color=GOLD, width=1.2)), row=2, col=1)

    fig.add_trace(go.Scatter(x=df.index, y=df["RSI_14"], name="RSI (14)", line=dict(color="#C084FC", width=1.7)), row=3, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="#EF4444", line_width=1, row=3, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="#22C55E", line_width=1, row=3, col=1)

    hist_colors = ["#22C55E" if v >= 0 else "#EF4444" for v in df["MACD_Hist"]]
    fig.add_trace(go.Bar(x=df.index, y=df["MACD_Hist"], name="MACD Hist", marker_color=hist_colors, opacity=0.72), row=4, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD", line=dict(color="#60A5FA", width=1.4)), row=4, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD_Signal"], name="Signal", line=dict(color="#FB923C", width=1.4)), row=4, col=1)

    _apply_dark_layout(fig, height=760)
    fig.update_layout(
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_sector_treemap(analyses: list[StockAnalysis]) -> go.Figure:
    if not analyses:
        return go.Figure()
    rows = [
        {
            "Sector": a.sector,
            "Symbol": a.symbol,
            "Turnover_PKR": max(a.current_price * max(a.volume, 1), 1000.0),
            "Change_Pct": a.change_pct,
            "Score": a.total_score,
            "Price": a.current_price,
            "RVOL": a.rvol,
        }
        for a in analyses
    ]
    df = pd.DataFrame(rows)
    fig = px.treemap(
        df,
        path=[px.Constant("PSX Liquid Market"), "Sector", "Symbol"],
        values="Turnover_PKR",
        color="Change_Pct",
        color_continuous_scale=["#991B1B", "#EF4444", "#1E293B", "#22C55E", "#15803D"],
        color_continuous_midpoint=0.0,
        hover_data={"Score": True, "Price": ":.2f", "RVOL": ":.2f", "Change_Pct": ":+.2f"},
    )
    _apply_dark_layout(fig, height=450, title="PSX Sector & Liquidity Heatmap (Size = Turnover PKR · Color = Daily % Change)")
    return fig


def build_equity_curve_chart(bt: BacktestSummary) -> go.Figure:
    fig = go.Figure()
    if bt.equity_curve.empty:
        return fig
    fig.add_trace(
        go.Scatter(
            x=bt.equity_curve["Trade"],
            y=bt.equity_curve["Equity_PKR"],
            mode="lines+markers",
            name="Equity (PKR)",
            line=dict(color=GOLD, width=2.4),
            fill="tozeroy",
            fillcolor="rgba(245,196,81,0.10)",
        )
    )
    _apply_dark_layout(fig, height=360, title="Walk-Forward Backtest Equity Curve (PKR, Net of Fees & Slippage)")
    fig.update_layout(xaxis_title="Closed Trade #", yaxis_title="Capital (PKR)")
    return fig


def build_conviction_gauge(analysis: StockAnalysis) -> go.Figure:
    score = float(analysis.total_score)
    bar_col = "#22C55E" if score >= 78 else ("#60A5FA" if score >= 65 else ("#F59E0B" if score >= 52 else "#EF4444"))
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "/100", "font": {"size": 26, "color": "#F8FAFC"}},
            title={"text": f"{analysis.symbol} Score", "font": {"size": 14, "color": "#CBD5E1"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94A3B8"},
                "bar": {"color": bar_col},
                "bgcolor": "#101E36",
                "steps": [
                    {"range": [0, 52], "color": "rgba(239,68,68,0.22)"},
                    {"range": [52, 65], "color": "rgba(245,158,11,0.22)"},
                    {"range": [65, 78], "color": "rgba(96,165,250,0.22)"},
                    {"range": [78, 100], "color": "rgba(34,197,94,0.22)"},
                ],
                "threshold": {"line": {"color": GOLD, "width": 3}, "thickness": 0.8, "value": 78},
            },
        )
    )
    fig.update_layout(
        height=210, margin=dict(l=18, r=18, t=34, b=8),
        paper_bgcolor="rgba(0,0,0,0)", font=dict(color=FONT_COLOR),
    )
    return fig


def build_stock_comparison_radar(items: list[StockAnalysis]) -> go.Figure:
    categories = ["Trend", "S/R Position", "Volume", "Momentum", "Patterns", "Accumulation", "Risk:Reward", "Market Align"]
    maxima = [15.0, 15.0, 20.0, 15.0, 10.0, 10.0, 10.0, 5.0]
    palette = [GOLD, "#22C55E", "#60A5FA", "#F97316"]
    fig = go.Figure()
    for idx, a in enumerate(items[:4]):
        sb = a.score_breakdown
        raw = [
            sb.trend_strength, sb.support_resistance, sb.volume_confirmation, sb.rsi_macd_momentum,
            sb.chart_patterns, sb.accumulation_signals, sb.risk_reward, sb.market_alignment,
        ]
        norm = [round((v / m) * 100.0, 1) for v, m in zip(raw, maxima)]
        fig.add_trace(
            go.Scatterpolar(
                r=norm + [norm[0]],
                theta=categories + [categories[0]],
                fill="toself",
                name=f"{a.symbol} ({a.total_score:.0f})",
                line=dict(color=palette[idx % len(palette)], width=2.2),
            )
        )
    _apply_dark_layout(fig, height=400, title="Multi-Factor Quant Radar (% of Max Category Score)")
    fig.update_layout(
        polar=dict(
            bgcolor=BG_PLOT,
            radialaxis=dict(visible=True, range=[0, 100], gridcolor=GRID_COLOR),
            angularaxis=dict(gridcolor=GRID_COLOR),
        )
    )
    return fig


def build_rs_beta_scatter(rows: list[dict]) -> go.Figure:
    """Scatter plot of 60-day Relative Strength vs KSE-100 against 60-day Beta."""
    if not rows:
        return go.Figure()
    df = pd.DataFrame(rows)
    fig = px.scatter(
        df,
        x="Beta 60D",
        y="RS 60D %",
        size="Score",
        color="Sector",
        text="Symbol",
        hover_data={"Price": ":.2f", "RS 20D %": True, "Vol %": True, "Squeeze": True},
        size_max=22,
    )
    fig.update_traces(textposition="top center", textfont=dict(size=10, color=FONT_COLOR))
    fig.add_hline(y=0.0, line_dash="dash", line_color=GOLD, line_width=1.2)
    fig.add_vline(x=1.0, line_dash="dot", line_color="#94A3B8", line_width=1.1)
    _apply_dark_layout(
        fig,
        height=460,
        title="Relative Strength (60D Excess Return vs KSE-100) vs Beta (Bubble = Score)",
    )
    return fig


def build_correlation_heatmap(corr_df: pd.DataFrame) -> go.Figure:
    """Pairwise daily return correlation heatmap across portfolio / selected symbols."""
    if corr_df is None or corr_df.empty:
        return go.Figure()
    fig = go.Figure(
        data=go.Heatmap(
            z=corr_df.values,
            x=list(corr_df.columns),
            y=list(corr_df.index),
            zmin=-1.0,
            zmax=1.0,
            colorscale=[[0.0, "#1D4ED8"], [0.5, "#101E36"], [1.0, "#EF4444"]],
            text=corr_df.values,
            texttemplate="%{text:.2f}",
            textfont={"size": 11, "color": "#F8FAFC"},
            colorbar=dict(title="Corr"),
        )
    )
    _apply_dark_layout(fig, height=440, title="Daily Return Correlation Matrix (Red > 0.75 = Concentration Risk)")
    return fig


def build_squeeze_bar_chart(rows: list[dict]) -> go.Figure:
    """Horizontal bar chart of Bollinger Band width percentile (lower = tighter coil)."""
    if not rows:
        return go.Figure()
    df = pd.DataFrame(rows).sort_values("BB Width Pct", ascending=True).head(15)
    colors = [
        GOLD if s == "SQUEEZE ON" else ("#22C55E" if s == "FIRED BULLISH" else ("#EF4444" if s == "FIRED BEARISH" else "#60A5FA"))
        for s in df["Squeeze"]
    ]
    fig = go.Figure(
        go.Bar(
            x=df["BB Width Pct"],
            y=df["Symbol"],
            orientation="h",
            marker_color=colors,
            text=df["Squeeze"],
            textposition="auto",
        )
    )
    _apply_dark_layout(fig, height=420, title="Tightest Volatility Coils (BB Width Percentile — Lower = More Compressed)")
    fig.update_layout(xaxis_title="120-Day BB Width Percentile (0–100%)", yaxis=dict(autorange="reversed"))
    return fig
