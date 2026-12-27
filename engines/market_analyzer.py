"""PSX market regime, breadth, KSE-100/KSE-30 trend, and sector relative strength."""

from __future__ import annotations

from datetime import datetime
from typing import Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from config import ScannerConfig
from models import MarketCondition, SectorPerformance, StockAnalysis, StockQuote
from .indicators import add_all_indicators

PKT = ZoneInfo("Asia/Karachi")


def _evaluate_index_trend(df: Optional[pd.DataFrame]) -> tuple[float, float, str, float, float]:
    """Return (close, chg_pct, trend, rsi, rvol). Zeroes with UNAVAILABLE if invalid/missing."""
    required = {"Open", "High", "Low", "Close", "Volume"}
    if df is None or len(df) < 50 or not required.issubset(df.columns):
        return 0.0, 0.0, "UNAVAILABLE", 0.0, 0.0
    raw = df[list(required)].apply(pd.to_numeric, errors="coerce")
    if (
        not np.isfinite(raw.to_numpy(dtype=float)).all()
        or (raw[["Open", "High", "Low", "Close"]] <= 0).any().any()
        or (raw["Volume"] < 0).any()
    ):
        return 0.0, 0.0, "UNAVAILABLE", 0.0, 0.0
    try:
        enriched = add_all_indicators(df)
        last, prev = enriched.iloc[-1], enriched.iloc[-2]
        mandatory = ("Close", "EMA_20", "SMA_50", "RSI_14")
        if any(k not in last or not pd.notna(last[k]) or not np.isfinite(float(last[k])) for k in mandatory):
            return 0.0, 0.0, "UNAVAILABLE", 0.0, 0.0
        close = float(last["Close"])
        prev_c = float(prev["Close"])
        if prev_c <= 0:
            return 0.0, 0.0, "UNAVAILABLE", 0.0, 0.0
        change = round((close / prev_c - 1.0) * 100.0, 2)
        rsi, ema, sma = (float(last[x]) for x in ("RSI_14", "EMA_20", "SMA_50"))
        sma200 = (
            float(last["SMA_200"])
            if "SMA_200" in last and pd.notna(last["SMA_200"]) and np.isfinite(float(last["SMA_200"]))
            else None
        )
        rvol = (
            float(last["RVOL"])
            if "RVOL" in last and pd.notna(last["RVOL"]) and np.isfinite(float(last["RVOL"]))
            else 0.0
        )
        if close > ema > sma and (sma200 is None or close > sma200) and rsi >= 52:
            trend = "BULLISH" if sma200 is not None else "CAUTIOUSLY BULLISH"
        elif close > sma and rsi >= 46:
            trend = "CAUTIOUSLY BULLISH"
        elif close < sma and ema < sma and rsi < 45:
            trend = "BEARISH"
        else:
            trend = "SIDEWAYS"
        return round(close, 2), change, trend, round(rsi, 1), round(max(0.0, rvol), 2)
    except (ValueError, TypeError, KeyError, IndexError, ZeroDivisionError):
        return 0.0, 0.0, "UNAVAILABLE", 0.0, 0.0


def analyze_market_condition(
    quotes: list[StockQuote],
    analyses: list[StockAnalysis],
    kse100_df: Optional[pd.DataFrame],
    kse30_df: Optional[pd.DataFrame],
    config: ScannerConfig,
) -> MarketCondition:
    """Assess genuine index, breadth, and sector data without neutral padding."""
    kc, kchg, kt, krsi, krvol = _evaluate_index_trend(kse100_df)
    k30c, k30chg, k30t, _, _ = _evaluate_index_trend(kse30_df)

    valid_quotes = [
        q
        for q in quotes
        if np.isfinite(float(q.change_pct)) and np.isfinite(float(q.volume)) and float(q.volume) >= 0
    ]
    adv = sum(q.change_pct > 0.05 for q in valid_quotes)
    dec = sum(q.change_pct < -0.05 for q in valid_quotes)
    unchanged = len(valid_quotes) - adv - dec
    ad_ratio = round(adv / dec, 2) if dec else (round(float(adv), 2) if adv else 0.0)
    valid_analyses = [
        a for a in analyses if np.isfinite(float(a.sma_50)) and a.sma_50 > 0 and np.isfinite(float(a.current_price))
    ]
    pct_above = (
        round(100.0 * sum(a.current_price > a.sma_50 for a in valid_analyses) / len(valid_analyses), 1)
        if valid_analyses
        else 0.0
    )
    total_vol = int(sum(max(0, int(q.volume)) for q in valid_quotes))

    has_other = any(q.sector not in config.sectors for q in valid_quotes) or any(
        a.sector not in config.sectors for a in analyses
    )
    sectors = list(dict.fromkeys(list(config.sectors) + (["Other"] if has_other else [])))
    q_by: dict[str, list[StockQuote]] = {s: [] for s in sectors}
    a_by: dict[str, list[StockAnalysis]] = {s: [] for s in sectors}
    for q in valid_quotes:
        q_by[q.sector if q.sector in q_by else "Other"].append(q)
    for a in valid_analyses:
        a_by[a.sector if a.sector in a_by else "Other"].append(a)

    rows: list[SectorPerformance] = []
    for sector in sectors:
        sq, sa = q_by[sector], a_by[sector]
        if not sq and not sa:
            rows.append(
                SectorPerformance(
                    sector=sector,
                    stock_count=0,
                    advancers=0,
                    decliners=0,
                    avg_change_pct=0.0,
                    relative_strength_vs_kse100=0.0,
                    avg_rvol=0.0,
                    bullish_pct=0.0,
                    top_symbol="-",
                    top_score=0.0,
                    status="NO DATA",
                )
            )
            continue
        avg_chg = round(float(np.mean([q.change_pct for q in sq])), 2) if sq else 0.0
        comparable = kt != "UNAVAILABLE" and bool(sq)
        rs = round(avg_chg - kchg, 2) if comparable else 0.0
        rvols = [float(a.rvol) for a in sa if np.isfinite(float(a.rvol)) and float(a.rvol) >= 0]
        avg_rvol = round(float(np.mean(rvols)), 2) if rvols else 0.0
        bull = round(100.0 * sum(a.current_price > a.sma_50 for a in sa) / len(sa), 1) if sa else 0.0
        top = max(sa, key=lambda a: a.total_score) if sa else None
        if not comparable or not sa or len(sq) < 2:
            status = "INSUFFICIENT DATA"
        elif rs >= 0.4 and bull >= 55:
            status = "LEADING"
        elif rs >= -0.2 and bull >= 45:
            status = "IMPROVING"
        elif rs < -0.8 or bull < 30:
            status = "LAGGING"
        else:
            status = "WEAKENING"
        rows.append(
            SectorPerformance(
                sector=sector,
                stock_count=len(sq),
                advancers=sum(q.change_pct > 0.05 for q in sq),
                decliners=sum(q.change_pct < -0.05 for q in sq),
                avg_change_pct=avg_chg,
                relative_strength_vs_kse100=rs,
                avg_rvol=avg_rvol,
                bullish_pct=bull,
                top_symbol=top.symbol if top else (sq[0].symbol if sq else "-"),
                top_score=top.total_score if top else 0.0,
                status=status,
            )
        )

    eligible = sorted(
        [r for r in rows if r.status not in ("NO DATA", "INSUFFICIENT DATA")],
        key=lambda r: (r.relative_strength_vs_kse100, r.bullish_pct, r.top_score),
        reverse=True,
    )
    other = [r for r in rows if r not in eligible]
    rows = eligible + other
    strongest = [r.sector for r in eligible[:3] if r.status in ("LEADING", "IMPROVING")]
    weakest = [r.sector for r in reversed(eligible[-3:]) if r.status in ("LAGGING", "WEAKENING")]

    if kt == "UNAVAILABLE" or not valid_quotes or not valid_analyses:
        score = 0.0
        regime = "DATA UNAVAILABLE"
    else:
        score = 50.0
        if kt == "BULLISH":
            score += 22
        elif kt == "CAUTIOUSLY BULLISH":
            score += 12
        elif kt == "BEARISH":
            score -= 22
        if dec and adv / dec >= 1.35:
            score += 12
        elif adv == 0 and dec:
            score -= 12
        elif dec and adv / dec < 0.75:
            score -= 12
        if pct_above >= 60:
            score += 10
        elif pct_above < 35:
            score -= 10
        if krvol >= 1.15 and kchg >= 0:
            score += 6
        score = round(float(np.clip(score, 0.0, 100.0)), 1)
        regime = (
            "BULLISH"
            if score >= 70
            else "CAUTIOUSLY BULLISH"
            if score >= 56
            else "SIDEWAYS / SELECTIVE"
            if score >= 42
            else "BEARISH / RISK-OFF"
        )

    notes = [
        (
            f"KSE-100: {kc:,.2f} ({kchg:+.2f}%), trend {kt}, RSI {krsi:.1f}."
            if kt != "UNAVAILABLE"
            else "KSE-100 index history unavailable or insufficient; market regime is DATA UNAVAILABLE."
        ),
        (
            f"Breadth from {len(valid_quotes)} valid quotes: {adv} advancing, {dec} declining, {unchanged} unchanged. "
            f"Liquid stocks with valid SMA50: {len(valid_analyses)}; above SMA50: {pct_above:.1f}%."
        ),
        (
            f"Sector leaders: {', '.join(strongest) if strongest else 'N/A'}; "
            f"laggards: {', '.join(weakest) if weakest else 'N/A'}."
        ),
    ]
    if regime == "DATA UNAVAILABLE":
        notes.append("Insufficient verified benchmark/breadth data; buy signals are withheld until verified.")
    elif regime == "BEARISH / RISK-OFF":
        notes.append("Defensive market regime: STRONG BUY setups are suppressed and stricter thresholds apply.")

    return MarketCondition(
        timestamp=datetime.now(PKT),
        kse100_close=kc,
        kse100_change_pct=kchg,
        kse100_trend=kt,
        kse100_rsi=krsi,
        kse30_close=k30c if k30t != "UNAVAILABLE" else None,
        kse30_change_pct=k30chg if k30t != "UNAVAILABLE" else None,
        kse30_trend=k30t,
        advancers=adv,
        decliners=dec,
        unchanged=unchanged,
        ad_ratio=ad_ratio,
        pct_above_sma50=pct_above,
        market_volume=total_vol,
        market_volume_ratio=krvol,
        regime=regime,
        regime_score=score,
        strongest_sectors=strongest,
        weakest_sectors=weakest,
        sector_table=rows,
        summary_notes=notes,
    )
