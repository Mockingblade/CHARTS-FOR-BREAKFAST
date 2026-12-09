"""Dow theory trend state from confirmed swing pivots."""
import numpy as np
import pandas as pd

from trader.structure.pivots import Pivot, pivot_stream


def dow_trend(pivots: list[Pivot], close: float | None = None) -> dict:
    """Uptrend = higher high + higher low; downtrend = lower high + lower low; else range.

    If close is given, 'break' flags a close beyond the last opposing swing, which is the
    classic Dow warning that the trend may be changing.
    """
    highs = [p for p in pivots if p.kind == "H"][-2:]
    lows = [p for p in pivots if p.kind == "L"][-2:]
    if len(highs) < 2 or len(lows) < 2:
        return {"trend": "unknown", "break": None, "last_high": None, "last_low": None}

    hh, hl = highs[1].price > highs[0].price, lows[1].price > lows[0].price
    trend = "up" if hh and hl else "down" if not hh and not hl else "range"
    brk = None
    if close is not None:
        if trend == "up" and close < lows[1].price:
            brk = "down"
        elif trend == "down" and close > highs[1].price:
            brk = "up"
    return {"trend": trend, "break": brk, "higher_high": hh, "higher_low": hl,
            "last_high": highs[1].price, "last_low": lows[1].price}


def dow_series(df: pd.DataFrame, n: int = 5, min_swing_atr: float = 1.5) -> pd.Series:
    """Point-in-time Dow trend ('up'/'down'/'range'/'unknown') for every bar of df."""
    state = np.full(len(df), None, dtype=object)
    for conf, piv in pivot_stream(df, n, min_swing_atr):
        if conf < len(df):
            state[conf] = dow_trend(piv[-4:])["trend"]   # last 4 alternating = 2 highs + 2 lows
    return pd.Series(state, index=df.index).ffill().fillna("unknown")
