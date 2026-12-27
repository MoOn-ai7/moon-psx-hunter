"""Daily Scan Report Formatter & CSV / Multi-Sheet Excel Exporter for MoON PSX Hunter V2.5."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd

from models import SignalClass, StockAnalysis


def analyses_to_dataframe(analyses: list[StockAnalysis]) -> pd.DataFrame:
    """Convert StockAnalysis list into the dashboard & export DataFrame schema."""
    rows = []
    for a in analyses:
        rows.append(
            {
                "Rank": a.rank,
                "Symbol": a.symbol,
                "Company": a.company_name,
                "Sector": a.sector,
                "Price (PKR)": a.current_price,
                "Change %": a.change_pct,
                "Entry Range": f"{a.entry_low:.2f} - {a.entry_high:.2f}",
                "Confirmation Price": a.confirmation_price,
                "Support": a.support_level,
                "Resistance": a.resistance_level,
                "Stop Loss": a.stop_loss,
                "Target 1": a.target_1,
                "Target 2": a.target_2,
                "Target 3": a.target_3,
                "R:R": f"{a.risk_reward_ratio:.2f}:1",
                "RVOL": a.rvol,
                "RSI": a.rsi_14,
                "MACD Hist": a.macd_hist,
                "ADX": a.adx_14,
                "MFI": a.mfi_14,
                "Buying Pressure": a.vol.pressure_label,
                "Patterns": ", ".join(f"{p.name} ({p.status})" for p in a.patterns[:2]) or "None",
                "Confirmations": a.bullish_confirmations_count,
                "Horizon": a.horizon,
                "Grade": a.grade.value,
                "Score": a.total_score,
                "Signal": a.signal.value,
                "Actionability": a.actionability,
                "As-Of Date": a.data_as_of_date,
                "Freshness": a.data_freshness,
                "Source": a.data_source,
                "P/E": round(a.pe_ratio, 2) if a.pe_ratio else None,
                "Div Yield %": round(a.dividend_yield, 2) if a.dividend_yield is not None else None,
                "1Y Chg %": round(a.change_1y_pct, 2) if a.change_1y_pct is not None else None,
            }
        )
    return pd.DataFrame(rows)


def _format_stock_detail(idx: int, a: StockAnalysis) -> str:
    pats = ", ".join(f"{p.name} [{p.status}]" for p in a.patterns) or "No major pattern; structure-driven"
    mtf_str = " | ".join(
        f"{k}: {v.trend}" for k, v in a.mtf.items() if v.available
    ) or "Daily only"
    just_str = "; ".join(a.technical_justification)
    warn_str = f"\n  - **Warnings:** {'; '.join(a.warnings)}" if a.warnings else ""
    return (
        f"#### {idx}. {a.symbol} — {a.company_name} ({a.sector}) | Score: {a.total_score}/100 ({a.grade.value} · {a.signal.value})\n"
        f"- **Data:** {a.data_source} | {a.data_freshness} | As of `{a.data_as_of_date}`\n"
        f"- **Supporting Evidence ({a.bullish_confirmations_count} independent groups):** {just_str}\n"
        f"- **Support / Resistance:** Support PKR {a.support_level:.2f} ({a.sr.distance_to_support_pct:.1f}% below) · Resistance PKR {a.resistance_level:.2f}\n"
        f"- **Volume & Accumulation:** RVOL {a.rvol:.2f}x · Pressure: {a.vol.pressure_label} (CLV {a.vol.clv:+.2f}, CMF-20 {a.vol.cmf_20:+.3f}, OBV {a.vol.obv_trend})\n"
        f"- **Indicators & Patterns:** RSI {a.rsi_14:.1f} · MACD Hist {a.macd_hist:+.3f} · ADX {a.adx_14:.1f} · MFI {a.mfi_14:.1f} · Patterns: {pats} · MTF: {mtf_str}\n"
        f"- **Trade Plan (Reference Only):** Entry PKR {a.entry_low:.2f}–{a.entry_high:.2f} · Confirmation PKR {a.confirmation_price:.2f} · SL PKR {a.stop_loss:.2f} · T1 PKR {a.target_1:.2f} · R:R **{a.risk_reward_ratio:.2f}:1** · Horizon: {a.expected_holding_period}\n"
        f"- **Actionability:** **{a.actionability}**{warn_str}\n"
    )


def generate_daily_scan_markdown(scan_output: Any) -> str:
    """Build structured Daily Scan Intelligence Report in Markdown."""
    qm = scan_output.quality_meta
    mkt = scan_output.market
    buys = scan_output.buy_watchlist
    all_a = scan_output.all_analyses

    lines: list[str] = [
        "# MoON PSX HUNTER V2.5 — QUANTITATIVE DAILY SCAN REPORT",
        f"- **Data Source:** {qm.source_name}",
        f"- **Data Freshness:** {qm.freshness.value}",
        f"- **Underlying Data Date:** {qm.underlying_data_date or 'UNAVAILABLE'}",
        f"- **Scan Timestamp:** {qm.last_updated.strftime('%Y-%m-%d %H:%M PKT')}",
        f"- **Market Regime:** {mkt.regime} (Score: {mkt.regime_score}/100)",
        f"- **KSE-100:** {mkt.kse100_close:,.2f} ({mkt.kse100_change_pct:+.2f}%, {mkt.kse100_trend}, RSI {mkt.kse100_rsi:.1f})" if mkt.kse100_trend != "UNAVAILABLE" else "- **KSE-100:** DATA UNAVAILABLE",
        f"- **Market Breadth:** {mkt.advancers} Advancers / {mkt.decliners} Decliners (A/D {mkt.ad_ratio:.2f}) | {mkt.pct_above_sma50:.1f}% > SMA50",
        f"- **Strongest Sectors:** {', '.join(mkt.strongest_sectors) or 'N/A'}",
        f"- **Weakest Sectors:** {', '.join(mkt.weakest_sectors) or 'N/A'}",
    ]
    if qm.stale_warning:
        lines.append(f"- **⚠️ Freshness Alert:** {qm.stale_warning}")
    for sw in getattr(scan_output, "scan_warnings", []):
        lines.append(f"- **⚠️ Scan Warning:** {sw}")

    lines.extend(["", "---", "## QUALIFYING BUY SETUPS"])
    if not buys:
        lines.append("\n> **NO HIGH-QUALITY BUY SETUP QUALIFIED TODAY.**\n")
        lines.append("No scanned ordinary share satisfied all confirmation, volume, risk/reward, and regime filters.")
    else:
        for i, item in enumerate(buys[:10], start=1):
            lines.append(_format_stock_detail(i, item))

    lines.append("\n---\n## BREAKOUT WATCHLIST (DEVELOPING — NOT CONFIRMED)")
    breakouts = [a for a in all_a if a.signal == SignalClass.BREAKOUT_WATCHLIST][:10]
    if not breakouts:
        lines.append("No developing breakout watchlist candidates today.")
    else:
        for a in breakouts:
            lines.append(
                f"- **{a.symbol}** (PKR {a.current_price:.2f}) approaching breakout **PKR {a.sr.breakout_level:.2f}** | RVOL {a.rvol:.2f}x | Score {a.total_score}/100"
            )

    lines.append("\n---\n## AVOID / BEARISH LIST")
    avoids = [a for a in all_a if a.signal == SignalClass.AVOID_BEARISH][:10]
    if not avoids:
        lines.append("No high-risk bearish breakdown setups flagged among scanned universe.")
    else:
        for a in avoids:
            lines.append(
                f"- **{a.symbol}** (PKR {a.current_price:.2f}) — Score {a.total_score}/100 | Pressure: {a.vol.pressure_label} | RSI {a.rsi_14:.1f} | SMA50 {a.sma_50:.2f}"
            )

    lines.append(
        "\n---\n*Disclaimer: Technical research and decision-support output only — NOT financial advice. "
        "No signal guarantees profitable trading. Always verify live PSX exchange quotes, corporate actions, and manage position risk strictly.*"
    )
    return "\n".join(lines)


def export_excel_bytes(scan_output: Any) -> bytes:
    """Create a multi-sheet Excel workbook (.xlsx) in memory."""
    buf = BytesIO()
    qm = scan_output.quality_meta
    all_df = analyses_to_dataframe(scan_output.all_analyses)
    buys_df = analyses_to_dataframe(scan_output.buy_watchlist)
    sector_df = pd.DataFrame([s.__dict__ for s in scan_output.market.sector_table])
    excl_df = pd.DataFrame(scan_output.excluded_stocks)
    meta_df = pd.DataFrame(
        [
            {"Field": "Source", "Value": qm.source_name},
            {"Field": "Freshness", "Value": qm.freshness.value},
            {"Field": "Underlying Data Date", "Value": qm.underlying_data_date or "UNAVAILABLE"},
            {"Field": "Scan Timestamp (PKT)", "Value": qm.last_updated.strftime("%Y-%m-%d %H:%M:%S")},
            {"Field": "Intraday OHLCV Available", "Value": str(qm.has_intraday_ohlcv)},
            {"Field": "Corporate Action Adjusted", "Value": str(qm.corporate_action_adjusted)},
            {"Field": "Market Regime", "Value": scan_output.market.regime},
            {"Field": "Failed Symbols", "Value": str(qm.failed_symbols_count)},
            {"Field": "Excluded Symbols", "Value": str(len(scan_output.excluded_stocks))},
            {"Field": "Stale Warning", "Value": qm.stale_warning or "None"},
        ]
    )

    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        if not buys_df.empty:
            buys_df.to_excel(writer, sheet_name="Top_Buy_Watchlist", index=False)
        else:
            pd.DataFrame([{"Notice": "NO HIGH-QUALITY BUY SETUP QUALIFIED TODAY."}]).to_excel(
                writer, sheet_name="Top_Buy_Watchlist", index=False
            )
        all_df.to_excel(writer, sheet_name="Full_PSX_Scan", index=False)
        sector_df.to_excel(writer, sheet_name="Sector_Rankings", index=False)
        meta_df.to_excel(writer, sheet_name="Data_Quality_Summary", index=False)
        if not excl_df.empty:
            excl_df.to_excel(writer, sheet_name="Excluded_Symbols", index=False)

    buf.seek(0)
    return buf.getvalue()


def save_report_files(scan_output: Any, reports_dir: Path) -> dict[str, Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    stamp = scan_output.quality_meta.last_updated.strftime("%Y%m%d_%H%M")
    md_path = reports_dir / f"psx_daily_report_{stamp}.md"
    csv_path = reports_dir / f"psx_scan_{stamp}.csv"
    xlsx_path = reports_dir / f"psx_scan_{stamp}.xlsx"

    md_path.write_text(generate_daily_scan_markdown(scan_output), encoding="utf-8")
    analyses_to_dataframe(scan_output.all_analyses).to_csv(csv_path, index=False)
    xlsx_path.write_bytes(export_excel_bytes(scan_output))
    return {"markdown": md_path, "csv": csv_path, "excel": xlsx_path}
