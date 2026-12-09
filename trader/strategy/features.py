"""Point-in-time multi-timeframe feature table.

Daily bars carry their own indicators plus the latest *completed* weekly (W_) and monthly (M_)
values. Weekly/monthly bars are labelled with their period end, so merge_asof(backward) never
shows a bar before it has closed.
"""
import pandas as pd

from trader.data.timeframes import resample
from trader.indicators import add_indicators
from trader.structure.dow import dow_series

HTF_COLUMNS = ["Close", "MACD", "MACD_Signal", "MACD_Histogram", "RSI_14", "ADX_14", "Plus_DI",
               "Minus_DI", "Stoch_K", "Stoch_D", "EMA_20", "EMA_50", "EMA_200",
               "BB2_Upper", "BB3_Upper", "Dow"]


def build_features(daily: pd.DataFrame) -> pd.DataFrame:
    d = add_indicators(daily)
    d["Dow"] = dow_series(d)
    d["VolRatio"] = (d["Volume"] / d["Volume_SMA_20"]).where(d["Volume_SMA_20"] > 0)
    out = d
    for tf, prefix in (("1W", "W_"), ("1M", "M_")):
        h = add_indicators(resample(daily, tf))
        h["Dow"] = dow_series(h)
        h = h[HTF_COLUMNS].add_prefix(prefix)
        h.index.name = "htf_date"
        out = pd.merge_asof(out, h, left_index=True, right_index=True, direction="backward")
    return out
