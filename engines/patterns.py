"""Conservative OHLCV chart-pattern detector for MoON PSX Hunter V2.

Heuristic patterns are not guarantees of price movement. All breakouts use
completed bars and levels established before the current candle.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from models import PatternMatch, SupportResistanceResult


def detect_patterns(df: pd.DataFrame, sr: SupportResistanceResult) -> list[PatternMatch]:
    """Return independently identified patterns; reserve CONFIRMED for closed-bar evidence."""
    out: list[PatternMatch] = []
    if df is None or len(df) < 60:
        return out
    cols = ["Open", "High", "Low", "Close", "Volume"]
    if any(k not in df for k in cols):
        return out
    recent = df.tail(80).copy()
    data = recent[cols].apply(pd.to_numeric, errors="coerce")
    a = data.to_numpy(dtype=float)
    if not np.isfinite(a).all() or (data[["Open", "High", "Low", "Close"]] <= 0).any().any() or (data.Volume < 0).any():
        return out
    if ((data.High < data[["Open", "Close", "Low"]].max(axis=1)) | (data.Low > data[["Open", "Close"]].min(axis=1))).any():
        return out
    o, h, l, c, v = (data[x].to_numpy(dtype=float) for x in cols)
    price = c[-1]
    volume_base = float(np.mean(v[-21:-1]))
    volume_ok = volume_base > 0 and v[-1] >= 1.25 * volume_base

    def emit(name: str, status: str, level: float, invalid: float, detail: str) -> None:
        if not np.isfinite([level, invalid]).all() or level <= 0 or invalid <= 0 or invalid >= level:
            return
        if any(p.name == name for p in out):
            return
        out.append(PatternMatch(name=name, status=status, bias="BULLISH",
                                breakout_price=round(float(level), 2),
                                invalidation_price=round(float(invalid), 2),
                                description=detail))

    # Reversal candles do not imply an upside breakout: classification describes
    # the completed candlestick, with next-bar confirmation still needed.
    if c[-2] < o[-2] and c[-1] > o[-1] and o[-1] <= c[-2] and c[-1] >= o[-2] and (c[-1]-o[-1]) >= 1.05*(o[-2]-c[-2]):
        emit("Bullish Engulfing", "CONFIRMED", h[-1], min(l[-2], l[-1])*.992,
             "Completed bullish body engulfing; follow-through remains unconfirmed.")
    body = abs(c[-1]-o[-1]); candle_range = h[-1]-l[-1]
    lower = min(o[-1],c[-1])-l[-1]; upper = h[-1]-max(o[-1],c[-1])
    if candle_range > 0 and lower >= 2*max(body, candle_range*.12) and upper <= candle_range*.25 and c[-2] < np.mean(c[-11:-2]):
        emit("Hammer", "CONFIRMED", h[-1], l[-1]*.992,
             "Completed lower-shadow rejection candle; trend reversal not yet verified.")
    b1 = o[-3]-c[-3]
    if b1 > 0 and b1 >= .45*(h[-3]-l[-3]) and abs(c[-2]-o[-2]) <= .38*(h[-3]-l[-3]) and c[-1]>o[-1] and c[-1] >= (o[-3]+c[-3])/2:
        emit("Morning Star", "CONFIRMED", h[-1], min(l[-3:])*.99,
             "Three-candle reversal structure; breakout follow-through not verified.")

    # Use explicitly separated troughs and a neckline set before the latest bar.
    lows55=l[-55:]; highs55=h[-55:]
    left=int(np.argmin(lows55[:24])); right=26+int(np.argmin(lows55[26:-2]))
    t1,t2=lows55[left],lows55[right]
    neck=float(highs55[left+1:right].max()) if right-left>4 else 0.0
    if neck > max(t1,t2)*1.045 and abs(t1-t2)/t1 <= .032 and price>t2:
        confirmed=price > neck*1.002 and volume_ok
        emit("Double Bottom", "CONFIRMED" if confirmed else "FORMING", neck, min(t1,t2)*.985,
             "Two separated troughs; confirmation requires close above neckline on volume.")

    # Cup/handle: geometry from bars before today, confirmed only above prior rim.
    cup=c[-70:]; left_rim=float(cup[:18].max()); cup_low=float(cup[15:48].min())
    right_rim=float(cup[42:58].max()); handle=float(cup[56:-1].min())
    depth=(left_rim-cup_low)/left_rim; dip=(right_rim-handle)/right_rim
    if .08<=depth<=.32 and abs(left_rim-right_rim)/left_rim<=.05 and .01<=dip<=.11 and handle>cup_low:
        rim=max(left_rim,right_rim)
        emit("Cup and Handle", "CONFIRMED" if price>rim*1.002 and volume_ok else "FORMING",
             rim, handle*.985, "Cup/handle geometry candidate; volume-confirmed rim break required.")

    # Flag: pole measured before flag, breakout above flag highs before today.
    thirty=data.tail(30); pole=thirty.iloc[2:14]; flag=thirty.iloc[14:-1]
    pole_gain=(float(pole.Close.iloc[-1])-float(pole.Close.iloc[0]))/float(pole.Close.iloc[0])
    drift=(float(flag.Close.iloc[-1])-float(flag.Close.iloc[0]))/float(flag.Close.iloc[0])
    if pole_gain>=.08 and -.075<=drift<=.015 and float(pole.Volume.mean())>0 and float(flag.Volume.mean())<=float(pole.Volume.mean())*.95:
        ceiling=float(flag.High.max()); floor=float(flag.Low.min())
        emit("Bullish Flag", "CONFIRMED" if price>ceiling*1.002 and volume_ok else "FORMING",
             ceiling, floor*.988, "Upward pole followed by lower-volume consolidation.")

    # Three windows constructed without current candle so latest close cannot move ceiling.
    prior45=data.iloc[-46:-1]; chunks=np.array_split(np.arange(len(prior45)),3)
    highs=[float(prior45.iloc[ix].High.max()) for ix in chunks]
    lows=[float(prior45.iloc[ix].Low.min()) for ix in chunks]
    if (max(highs)-min(highs))/np.mean(highs)<=.032 and lows[1]>lows[0]*1.005 and lows[2]>=lows[1]*.998:
        ceiling=max(highs)
        emit("Ascending Triangle", "CONFIRMED" if price>ceiling*1.002 and volume_ok else "FORMING",
             ceiling, lows[-1]*.985, "Flat upper resistance and consecutive higher range lows.")

    # Wedge: each half excludes today's candle; output remains a heuristic.
    wedge=data.iloc[-41:-1]; first=wedge.iloc[:18]; second=wedge.iloc[18:]
    uh=float(first.High.max()); uh2=float(second.High.max())
    lo=float(first.Low.min()); lo2=float(second.Low.min())
    ud=(uh-uh2)/uh; ld=(lo-lo2)/lo
    if ud>.035 and ld>.01 and ud>ld*1.15:
        ceiling=float(second.High.max())
        emit("Falling Wedge", "CONFIRMED" if price>ceiling*1.002 and volume_ok else "FORMING",
             ceiling, lo2*.985, "Descending range with narrowing upper/lower boundaries.")

    # Inverse head and shoulders uses all pre-signal bars for neckline.
    x=data.iloc[-76:-1]; lows75=x.Low.to_numpy(); highs75=x.High.to_numpy()
    ls=float(lows75[:22].min()); hd=float(lows75[22:48].min()); rs=float(lows75[48:].min())
    neckline=max(float(highs75[15:30].max()),float(highs75[40:56].max()))
    if hd<ls*.97 and hd<rs*.97 and abs(ls-rs)/ls<=.045 and price>rs:
        emit("Inverse Head and Shoulders", "CONFIRMED" if price>neckline*1.002 and volume_ok else "FORMING",
             neckline, min(rs,hd)*.985, "Three-trough reversal candidate with prior neckline.")

    # Consolidation range excludes current and prior candle; check actual close plus RVOL.
    box=data.iloc[-25:-2]; top=float(box.High.max()); bottom=float(box.Low.min())
    if (top-bottom)/bottom<=.11:
        if price>top*1.003 and volume_ok:
            emit("Breakout from Consolidation", "CONFIRMED", top,bottom*.99,
                 "Close above prior trading range with increased volume.")
        elif top*.975<=price<=top*1.003:
            emit("Breakout from Consolidation", "WATCH", top,bottom*.99,
                 "Price approaching prior range ceiling; breakout not validated.")

    if sr.is_near_support and sr.is_support_retest and c[-1]>o[-1] and c[-1]>c[-2]:
        emit("Support Reversal", "CONFIRMED", h[-1], sr.nearest_support*.985,
             "Bullish candle after support test; future follow-through not verified.")

    # Use prior thirds for structural highs/lows; don't let current breakout create the signal.
    p=data.iloc[-46:-1]; chunks=np.array_split(np.arange(len(p)),3)
    hs=[float(p.iloc[ix].High.max()) for ix in chunks]
    ls=[float(p.iloc[ix].Low.min()) for ix in chunks]
    if hs[2]>hs[1]>hs[0] and ls[2]>ls[1]>ls[0]:
        emit("Higher Highs and Higher Lows", "CONFIRMED", max(hs[2],float(h[-1])), ls[2]*.988,
             "Higher range extremes in three completed historical segments.")
    return out
