"""MoON PSX Hunter V2.5: 100-point quantitative scoring and signal classification engine.

Rubric (strict 100 points, zero double-counting of single breakout candles):
- Trend strength:          15
- Support & resistance:    15
- Volume confirmation:     20
- RSI & MACD momentum:     15
- Chart patterns:          10
- Accumulation signals:    10
- Risk/reward:             10
- Market alignment:         5
TOTAL:                    100
"""

from __future__ import annotations

from datetime import datetime
import math
from typing import Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from config import ScannerConfig
from models import (
    DataQualityMeta,
    GradeTier,
    MarketCondition,
    ScoreBreakdown,
    SignalClass,
    StockAnalysis,
    StockQuote,
)
from .indicators import (
    add_all_indicators,
    check_corporate_action_discontinuity,
    compute_vwap,
    detect_rsi_bullish_divergence,
)
from .mtf_analyzer import analyze_multi_timeframe
from .patterns import detect_patterns
from .support_resistance import analyze_support_resistance
from .volume_engine import analyze_volume

PKT = ZoneInfo("Asia/Karachi")
BUY_SIGNALS = (
    SignalClass.STRONG_BUY,
    SignalClass.BUY_ON_CONFIRMATION,
    SignalClass.SUPPORT_REVERSAL,
)


def _finite(value: object) -> bool:
    try:
        return math.isfinite(float(value))
    except (ValueError, TypeError, OverflowError):
        return False


def _downgrade_to_wait(a: StockAnalysis, reason: str) -> None:
    a.signal = SignalClass.WAIT_NO_TRADE
    a.grade = GradeTier.B
    a.ui_color = "Yellow"
    a.actionability = "MONITOR"
    if reason not in a.warnings:
        a.warnings.append(reason)


def _downgrade_to_confirm(a: StockAnalysis, reason: str) -> None:
    a.signal = SignalClass.BUY_ON_CONFIRMATION
    a.grade = GradeTier.A_PLUS
    a.ui_color = "Blue"
    a.actionability = "WAIT FOR CONFIRMATION"
    if reason not in a.warnings:
        a.warnings.append(reason)


def _recompute_total(a: StockAnalysis) -> None:
    b = a.score_breakdown
    fields = (
        "trend_strength",
        "support_resistance",
        "volume_confirmation",
        "rsi_macd_momentum",
        "chart_patterns",
        "accumulation_signals",
        "risk_reward",
        "market_alignment",
    )
    total = round(float(np.clip(sum(float(getattr(b, name)) for name in fields), 0.0, 100.0)), 1)
    b.total_score = total
    a.total_score = total


def analyze_single_stock(
    quote: StockQuote,
    daily_df: pd.DataFrame,
    config: ScannerConfig,
    intraday_1h: Optional[pd.DataFrame] = None,
    intraday_4h: Optional[pd.DataFrame] = None,
    market_regime_hint: str = "SIDEWAYS / SELECTIVE",
    strong_sectors_hint: Optional[list[str]] = None,
    quality_meta: Optional[DataQualityMeta] = None,
    validation_notes: Optional[list[str]] = None,
) -> Optional[StockAnalysis]:
    """Score one validated PSX ordinary share with zero look-ahead bias."""
    if daily_df is None or len(daily_df) < max(200, config.min_history_bars):
        return None
    needed_cols = {"Open", "High", "Low", "Close", "Volume"}
    if not needed_cols.issubset(daily_df.columns) or not isinstance(daily_df.index, pd.DatetimeIndex):
        return None
    df = daily_df.sort_index().copy()
    if df.index.has_duplicates:
        return None
    values = df[list(needed_cols)].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        return None
    if (values[["Open", "High", "Low", "Close"]] <= 0).any().any() or (values["Volume"] < 0).any():
        return None
    if (
        (values["High"] < values[["Open", "Close", "Low"]].max(axis=1) - 1e-9)
        | (values["Low"] > values[["Open", "Close", "High"]].min(axis=1) + 1e-9)
    ).any():
        return None

    df = add_all_indicators(df)
    last, prev = df.iloc[-1], df.iloc[-2]
    required = (
        "EMA_9", "EMA_20", "SMA_50", "SMA_100", "SMA_200",
        "RSI_14", "MACD", "MACD_Signal", "MACD_Hist",
        "BB_Upper", "BB_Middle", "BB_Lower",
        "ATR_14", "ADX_14", "PLUS_DI", "MINUS_DI",
        "STOCH_RSI_K", "STOCH_RSI_D", "OBV", "MFI_14",
    )
    if any(not _finite(last[k]) for k in required) or any(
        not _finite(prev[k]) for k in ("RSI_14", "MACD", "MACD_Signal", "MACD_Hist", "EMA_20")
    ):
        return None

    price = float(last["Close"])
    atr = float(last["ATR_14"])
    if atr <= 0:
        return None

    av = float(df["Volume"].tail(20).mean())
    turnover = float((df["Close"] * df["Volume"]).tail(20).mean())
    if av < config.min_avg_daily_volume or turnover < config.min_avg_daily_turnover_pkr:
        return None

    sr = analyze_support_resistance(df)
    vol = analyze_volume(df, breakout_level=sr.breakout_level)
    pats = detect_patterns(df, sr)
    mtf, horizon = analyze_multi_timeframe(df, intraday_1h=intraday_1h, intraday_4h=intraday_4h)
    vwap = compute_vwap(intraday_1h)
    corp_msg, corp_sev = check_corporate_action_discontinuity(
        df,
        lookback=90,
        warn_pct=config.max_single_day_jump_warn_pct,
        block_pct=config.max_single_day_jump_block_pct,
    )
    divergence = detect_rsi_bullish_divergence(df)

    rsi = float(last["RSI_14"])
    ema9, ema20 = float(last["EMA_9"]), float(last["EMA_20"])
    sma50, sma100, sma200 = float(last["SMA_50"]), float(last["SMA_100"]), float(last["SMA_200"])
    adx, plus_di, minus_di = float(last["ADX_14"]), float(last["PLUS_DI"]), float(last["MINUS_DI"])
    macd, sig, hist = float(last["MACD"]), float(last["MACD_Signal"]), float(last["MACD_Hist"])

    confirmed: list[str] = []
    warnings: list[str] = []
    if corp_msg:
        warnings.append(corp_msg)
    if quote.corporate_action_flag:
        warnings.append(f"Provider ex-date / corporate action flag: {quote.corporate_action_flag}")

    # 1. TREND STRENGTH (15 pts) — distinct structural components (no overlapping double count)
    trend = 0.0
    if price > sma200:
        trend += 3.0
    if price > sma50:
        trend += 3.0
    if ema9 > ema20 > sma50:
        trend += 3.5
        confirmed.append("Bullish EMA9 > EMA20 > SMA50 stack")
    elif price > ema20 and float(prev["Close"]) <= float(prev["EMA_20"]):
        trend += 2.5
        confirmed.append("Price reclaimed EMA20 on close")
    elif price > ema20:
        trend += 1.5
    if adx >= 20.0 and plus_di > minus_di:
        trend += 3.0
        confirmed.append(f"ADX {adx:.1f} confirms directional strength (+DI > -DI)")
    if mtf["Weekly"].available and mtf["Weekly"].trend == "BULLISH":
        trend += 2.5
        confirmed.append("Completed weekly timeframe is bullish")
    elif mtf["Weekly"].available and mtf["Weekly"].trend == "BEARISH":
        warnings.append("Weekly timeframe trend is bearish (higher-timeframe headwind)")
    trend = round(min(15.0, trend), 1)

    # 2. SUPPORT & RESISTANCE (15 pts)
    support = 0.0
    if sr.is_near_support:
        support += 6.5
        confirmed.append(f"Trading near support PKR {sr.nearest_support:.2f} ({sr.distance_to_support_pct:.1f}% away)")
    elif 0.0 <= sr.distance_to_support_pct <= 6.5:
        support += 3.5
    if sr.is_support_retest:
        support += 3.5
        confirmed.append("Support retest held at close")
    if sr.nearest_resistance > price:
        if sr.distance_to_resistance_pct >= 7.0:
            support += 5.0
        elif sr.distance_to_resistance_pct >= 4.0:
            support += 3.0
        elif sr.distance_to_resistance_pct >= 2.0:
            support += 1.0
    else:
        warnings.append("No confirmed overhead resistance reference; upside room is unverified.")
    support = round(min(15.0, support), 1)

    # 3. VOLUME CONFIRMATION (20 pts) — session volume conviction & breakout confirmation
    volume = 0.0
    if vol.pressure_label in ("STRONG BUYING", "ACCUMULATION"):
        if vol.rvol >= 2.0:
            volume += 10.0
            confirmed.append(f"Elevated bullish volume ({vol.rvol:.2f}x RVOL)")
        elif vol.rvol >= 1.5:
            volume += 7.5
            confirmed.append(f"Above-average bullish volume ({vol.rvol:.2f}x RVOL)")
        elif vol.rvol >= 1.15:
            volume += 4.5
    if vol.buying_pressure_score >= 65.0:
        volume += 5.0
    elif vol.buying_pressure_score >= 55.0:
        volume += 3.0
    if vol.breakout_volume_confirmed:
        volume += 5.0
        confirmed.append("Breakout confirmed by volume close above prior ceiling")
    elif vol.up_down_vol_ratio_20d >= 1.25:
        volume += 2.5
    volume = round(min(20.0, volume), 1)
    if vol.pressure_label == "DISTRIBUTION / SELLING":
        warnings.append("Distribution / selling volume pressure detected")

    # 4. RSI & MACD MOMENTUM (15 pts)
    momentum = 0.0
    if macd > sig and float(prev["MACD"]) <= float(prev["MACD_Signal"]):
        momentum += 5.5
        confirmed.append("Fresh bullish MACD crossover")
    elif macd > sig and hist > float(prev["MACD_Hist"]):
        momentum += 4.0
        confirmed.append("Expanding bullish MACD histogram")
    elif hist < 0 and hist > float(prev["MACD_Hist"]):
        momentum += 2.0
    if 42.0 <= rsi <= 68.0 and rsi > float(prev["RSI_14"]):
        momentum += 4.5
        confirmed.append(f"RSI ({rsi:.1f}) rising in constructive zone")
    elif 30.0 <= rsi <= 45.0 and rsi > float(prev["RSI_14"]) and float(prev["RSI_14"]) < 38.0:
        momentum += 4.5
        confirmed.append(f"RSI ({rsi:.1f}) recovering from oversold")
    if divergence:
        momentum += 3.0
        confirmed.append("Bullish price/RSI divergence candidate")
    if float(last["STOCH_RSI_K"]) > float(last["STOCH_RSI_D"]) and float(last["STOCH_RSI_K"]) < 75.0:
        momentum += 1.0
    if 50.0 <= float(last["MFI_14"]) <= 78.0:
        momentum += 1.0
    momentum = round(min(15.0, momentum), 1)
    if rsi > 74.0:
        warnings.append(f"RSI overextended ({rsi:.1f} > 74)")

    # 5. CHART PATTERNS (10 pts) — exclude generic 'Breakout from Consolidation' double-count when vol already scored breakout
    bullish_pats = [p for p in pats if p.bias == "BULLISH"]
    structural = {
        "Double Bottom", "Cup and Handle", "Bullish Flag",
        "Ascending Triangle", "Falling Wedge", "Inverse Head and Shoulders",
    }
    if not vol.breakout_volume_confirmed:
        structural.add("Breakout from Consolidation")
    confirmed_struct = [p for p in bullish_pats if p.status == "CONFIRMED" and p.name in structural]
    confirmed_candles = [
        p for p in bullish_pats if p.status == "CONFIRMED" and p.name not in structural and p.name != "Breakout from Consolidation"
    ]
    forming = [p for p in bullish_pats if p.status in ("FORMING", "WATCH")]
    pattern_pts = 7.0 if confirmed_struct else 4.0 if confirmed_candles else 2.5 if forming else 0.0
    if confirmed_struct and confirmed_candles:
        pattern_pts = min(10.0, pattern_pts + 2.0)
    pattern_pts = round(min(10.0, pattern_pts), 1)
    if confirmed_struct:
        confirmed.append(f"Confirmed chart structure: {confirmed_struct[0].name}")
    elif confirmed_candles:
        confirmed.append(f"Completed candlestick trigger: {confirmed_candles[0].name}")

    # 6. ACCUMULATION SIGNALS (10 pts) — multi-session OHLCV proxies (independent of single breakout bar)
    accumulation = 0.0
    if vol.institutional_signal:
        accumulation += 5.5
        confirmed.append("Multi-session accumulation proxy detected (actual institutional flow unverified)")
    elif vol.accumulation_detected:
        accumulation += 3.5
        confirmed.append("Accumulation-like CMF/OBV structure")
    if vol.volume_price_divergence == "BULLISH ACCUMULATION":
        accumulation += 3.0
    if vol.obv_trend == "RISING":
        accumulation += 1.5
    accumulation = round(min(10.0, accumulation), 1)

    # 7. ENTRY, STOP, TARGETS & RISK/REWARD (10 pts)
    near_support = sr.is_near_support or price <= ema20 * 1.02
    if near_support:
        low = max(0.01, min(price, sr.nearest_support * 0.995), price - 0.5 * atr)
        high = min(price * 1.006, max(price, sr.nearest_support + 0.85 * atr))
    else:
        low = max(0.01, min(ema20 * 0.992, price - 0.8 * atr))
        high = price * 1.003
    low, high = round(low, 2), round(high, 2)
    if low > high:
        low = round(max(0.01, high * 0.985), 2)
    entry = (low + high) / 2.0
    stop = round(max(0.01, min(sr.nearest_support - 0.65 * atr, entry - 1.65 * atr)), 2)
    if stop >= entry:
        return None
    risk = entry - stop
    resistance = float(sr.nearest_resistance)
    target1 = round(resistance, 2) if resistance > entry else round(entry, 2)
    rr = round(max(0.0, (target1 - entry) / risk), 2)
    target2 = round(entry + 2.8 * risk, 2)
    target3 = round(entry + 4.0 * risk, 2)
    if target1 <= entry:
        warnings.append("No structural overhead resistance above entry; Target 1 not established.")
    warnings.append("Targets 2 & 3 are theoretical R-multiples, not price forecasts.")
    rr_pts = 10.0 if rr >= 2.8 else 8.0 if rr >= 2.2 else 6.5 if rr >= 1.8 else 4.0 if rr >= 1.5 else 1.5

    # 8. MARKET ALIGNMENT (5 pts) — provisional until finalize_market_alignment_and_rank
    market_pts = (
        4.0 if market_regime_hint == "BULLISH"
        else 1.0 if market_regime_hint == "BEARISH / RISK-OFF"
        else 0.0 if market_regime_hint == "DATA UNAVAILABLE"
        else 2.5
    )
    if strong_sectors_hint and quote.sector in strong_sectors_hint and market_regime_hint != "DATA UNAVAILABLE":
        market_pts = min(5.0, market_pts + 1.0)
    total = round(float(np.clip(sum((trend, support, volume, momentum, pattern_pts, accumulation, rr_pts, market_pts)), 0.0, 100.0)), 1)
    breakdown = ScoreBreakdown(
        trend_strength=trend,
        support_resistance=support,
        volume_confirmation=volume,
        rsi_macd_momentum=momentum,
        chart_patterns=pattern_pts,
        accumulation_signals=accumulation,
        risk_reward=rr_pts,
        market_alignment=round(market_pts, 1),
        total_score=total,
    )

    extended = (price - ema20 > 2.3 * atr) or rsi > 74.0
    if extended:
        warnings.append("Stock is overextended vs EMA20/RSI; avoid chasing.")
    knife = price < sma50 and price < sma200 and ema20 < sma50 and hist < 0
    bullish_groups = sum((trend >= 9.0, volume >= 8.0, momentum >= 6.0, pattern_pts >= 4.0, accumulation >= 4.0))

    # Breakout watchlist detection: developing setup near prior resistance/breakout level
    near_breakout = (
        sr.breakout_level > 0
        and sr.breakout_level * 0.945 <= price <= sr.breakout_level * 1.005
        and not vol.breakout_volume_confirmed
    )
    has_forming_breakout = any(
        p.status in ("FORMING", "WATCH") for p in bullish_pats
    )

    if corp_sev == "CRITICAL":
        signal, grade, colour, action = SignalClass.WAIT_NO_TRADE, GradeTier.B, "Yellow", "VERIFY CORPORATE ACTION"
    elif knife:
        signal, grade, colour, action = SignalClass.AVOID_BEARISH, GradeTier.AVOID, "Red", "AVOID"
    elif (
        total >= config.strong_buy_min_score
        and bullish_groups >= 4
        and rr >= 1.8
        and not extended
        and vol.pressure_label in ("STRONG BUYING", "ACCUMULATION")
        and price >= sma50
    ):
        signal, grade, colour, action = SignalClass.STRONG_BUY, GradeTier.A_PLUS_PLUS, "Green", "ACTIONABLE SETUP"
    elif (
        sr.is_near_support
        and sr.is_support_retest
        and total >= config.buy_confirm_min_score
        and bullish_groups >= 3
        and rr >= 1.5
        and not extended
    ):
        signal, grade, colour, action = SignalClass.SUPPORT_REVERSAL, GradeTier.A_PLUS, "Blue", "WAIT FOR CONFIRMATION"
    elif total >= config.buy_confirm_min_score and bullish_groups >= 3 and rr >= 1.5 and not extended:
        signal, grade, colour, action = SignalClass.BUY_ON_CONFIRMATION, GradeTier.A_PLUS, "Blue", "WAIT FOR CONFIRMATION"
    elif (
        total >= config.watchlist_min_score
        and (near_breakout or has_forming_breakout)
        and price >= sma50 * 0.97
        and vol.pressure_label != "DISTRIBUTION / SELLING"
        and not extended
    ):
        signal, grade, colour, action = SignalClass.BREAKOUT_WATCHLIST, GradeTier.A, "Blue", "WATCH FOR BREAKOUT"
    elif total >= config.watchlist_min_score:
        signal, grade, colour, action = SignalClass.WAIT_NO_TRADE, GradeTier.B, "Yellow", "MONITOR"
    else:
        signal, grade, colour, action = (
            (SignalClass.AVOID_BEARISH, GradeTier.AVOID, "Red", "AVOID")
            if price < sma50
            else (SignalClass.WAIT_NO_TRADE, GradeTier.B, "Yellow", "MONITOR")
        )

    confirmation_price = round(max(float(last["High"]) * 1.002, float(sr.breakout_level) * 1.002), 2)
    holding = (
        "3-10 trading days"
        if "Short-Term" in horizon
        else "2-6 weeks"
        if "Medium-Term" in horizon
        else "Wait / Monitor"
    )
    last_bar_date = df.index[-1].strftime("%Y-%m-%d")

    return StockAnalysis(
        rank=0,
        symbol=quote.symbol,
        company_name=quote.company_name,
        sector=quote.sector,
        scan_timestamp=datetime.now(PKT),
        current_price=round(price, 2),
        change_pct=round(float(quote.change_pct), 2),
        volume=int(last["Volume"]),
        avg_volume_20d=vol.avg_volume_20d,
        rvol=vol.rvol,
        rsi_14=round(rsi, 1),
        macd=round(macd, 3),
        macd_signal=round(sig, 3),
        macd_hist=round(hist, 3),
        ema_9=round(ema9, 2),
        ema_20=round(ema20, 2),
        sma_50=round(sma50, 2),
        sma_100=round(sma100, 2),
        sma_200=round(sma200, 2),
        bb_upper=round(float(last["BB_Upper"]), 2),
        bb_middle=round(float(last["BB_Middle"]), 2),
        bb_lower=round(float(last["BB_Lower"]), 2),
        vwap=vwap,
        atr_14=round(atr, 2),
        adx_14=round(adx, 1),
        stoch_rsi_k=round(float(last["STOCH_RSI_K"]), 1),
        stoch_rsi_d=round(float(last["STOCH_RSI_D"]), 1),
        obv=round(float(last["OBV"]), 0),
        mfi_14=round(float(last["MFI_14"]), 1),
        sr=sr,
        vol=vol,
        patterns=pats,
        mtf=mtf,
        horizon=horizon,
        signal=signal,
        grade=grade,
        ui_color=colour,
        actionability=action,
        entry_low=low,
        entry_high=high,
        confirmation_price=confirmation_price,
        support_level=sr.nearest_support,
        resistance_level=sr.nearest_resistance,
        stop_loss=stop,
        target_1=target1,
        target_2=target2,
        target_3=target3,
        risk_reward_ratio=rr,
        expected_holding_period=holding,
        score_breakdown=breakdown,
        total_score=total,
        technical_justification=confirmed or ["No independent bullish confirmation"],
        warnings=warnings,
        sparkline_closes=[round(float(x), 2) for x in df["Close"].tail(20)],
        corporate_action_warning=corp_msg,
        pe_ratio=quote.pe_ratio,
        dividend_yield=quote.dividend_yield,
        market_cap_pkr=quote.market_cap_pkr,
        change_1y_pct=quote.change_1y_pct,
        corporate_action_flag=quote.corporate_action_flag,
        data_source=quality_meta.source_name if quality_meta else "",
        data_freshness=quality_meta.freshness.value if quality_meta else "",
        data_as_of_date=last_bar_date,
        validation_notes=list(validation_notes or []),
        bullish_confirmations_count=bullish_groups,
        is_breakout_confirmed=bool(vol.breakout_volume_confirmed),
        df=df,
    )


def finalize_market_alignment_and_rank(
    analyses: list[StockAnalysis],
    market: MarketCondition,
    config: ScannerConfig,
) -> list[StockAnalysis]:
    """Recalculate market alignment; NEVER upgrade signals artificially after adjustment."""
    unavailable = getattr(market, "kse100_trend", "UNAVAILABLE") == "UNAVAILABLE" or market.regime == "DATA UNAVAILABLE"
    bearish_regime = market.regime == "BEARISH / RISK-OFF"

    for a in analyses:
        if unavailable:
            points = 0.0
        elif market.regime == "BULLISH":
            points = 4.0
        elif market.regime == "CAUTIOUSLY BULLISH":
            points = 3.2
        elif market.regime == "SIDEWAYS / SELECTIVE":
            points = 2.2
        else:
            points = 1.0

        if not unavailable and a.sector in market.strongest_sectors:
            points = min(5.0, points + 1.0)
        elif not unavailable and a.sector in market.weakest_sectors:
            points = max(0.0, points - 0.8)

        a.score_breakdown.market_alignment = round(points, 1)
        _recompute_total(a)

        # Safeguards: never promote; enforce stricter rules in unavailable or bearish regimes
        if unavailable and a.signal in BUY_SIGNALS:
            _downgrade_to_wait(a, "KSE-100 benchmark unavailable; buy signal withheld pending verified data.")
        elif bearish_regime:
            if a.signal == SignalClass.STRONG_BUY:
                if a.total_score >= config.buy_confirm_min_score + 4.0:
                    _downgrade_to_confirm(a, "Bearish market regime: Strong Buy downgraded to Buy on Confirmation.")
                else:
                    _downgrade_to_wait(a, "Bearish market regime: Strong Buy withheld.")
            elif a.signal in BUY_SIGNALS and a.total_score < config.buy_confirm_min_score + 4.0:
                _downgrade_to_wait(a, f"Bearish market regime requires score >= {config.buy_confirm_min_score + 4.0:.0f} for buys.")
        else:
            if a.signal == SignalClass.STRONG_BUY and a.total_score < config.strong_buy_min_score:
                if a.total_score >= config.buy_confirm_min_score:
                    _downgrade_to_confirm(a, "Strong Buy score dropped below threshold after market alignment.")
                else:
                    _downgrade_to_wait(a, "Strong Buy score failed after market alignment.")
            elif a.signal in BUY_SIGNALS and a.total_score < config.buy_confirm_min_score:
                _downgrade_to_wait(a, "Buy score dropped below threshold after market alignment.")

    analyses.sort(key=lambda x: (x.total_score, x.rvol, x.risk_reward_ratio), reverse=True)
    for i, a in enumerate(analyses, 1):
        a.rank = i
    return analyses
