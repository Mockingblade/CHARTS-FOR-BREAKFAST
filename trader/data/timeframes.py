import pandas as pd

RULES = {"1D": None, "1W": "W-FRI", "1M": "ME"}

_AGG = {"Open": "first", "High": "max", "Low": "min", "Close": "last",
        "AdjClose": "last", "Volume": "sum"}


def resample(daily: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Build 1W/1M bars from daily bars, dropping a bar that is still forming.

    A weekly/monthly bar is labelled with its period end. If the last daily bar falls before
    that label the bar is treated as incomplete and dropped. (A week shortened by a Friday
    holiday is therefore dropped until the next week starts; conservative but safe.)
    """
    rule = RULES[tf]
    if rule is None:
        return daily
    agg = {c: f for c, f in _AGG.items() if c in daily.columns}
    out = daily.resample(rule).agg(agg).dropna(subset=["Open", "High", "Low", "Close"])
    if len(out) and out.index[-1] > daily.index[-1]:
        out = out.iloc[:-1]
    return out


def all_timeframes(daily: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {tf: resample(daily, tf) for tf in RULES}
