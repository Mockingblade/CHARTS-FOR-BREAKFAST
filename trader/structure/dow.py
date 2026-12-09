"""Dow theory trend state from confirmed swing pivots."""
from trader.structure.pivots import Pivot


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
