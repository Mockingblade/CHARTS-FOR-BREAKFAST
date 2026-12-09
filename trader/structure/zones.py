"""Support/resistance zones: clustered swing pivots across timeframes.

Pipeline per timeframe: swing pivots -> cluster by ATR tolerance into price bands -> score
(touches x recency x volume x timeframe weight). Bands from different timeframes that
overlap are merged. Support vs resistance is decided by where the latest close sits.
"""
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from trader.indicators import atr
from trader.structure.pivots import Pivot, find_pivots


@dataclass
class ZoneParams:
    pivot_n: int = 5                # bars each side for a fractal pivot
    min_swing_atr: float = 1.5      # ignore swings smaller than this many ATRs
    tol_atr: float = 0.5            # pivots within this many ATRs join the same cluster
    max_width_atr: float = 1.5      # a zone never grows wider than this
    pad_atr: float = 0.1            # padding added each side of the clustered pivots
    merge_atr: float = 0.25         # zones from different timeframes closer than this merge
    tf_weight: dict = field(default_factory=lambda: {"1D": 1.0, "1W": 2.0, "1M": 3.0})
    half_life_bars: dict = field(default_factory=lambda: {"1D": 250, "1W": 104, "1M": 36})
    min_score: float = 0.0


@dataclass
class Zone:
    low: float
    high: float
    touches: int
    score: float
    last_touch: pd.Timestamp
    timeframes: tuple
    n_high: int          # pivot highs inside the zone
    n_low: int           # pivot lows inside the zone
    kind: str = ""       # support | resistance | inside
    flipped: bool = False  # role reversal: former resistance now below price, or vice versa

    @property
    def mid(self) -> float:
        return (self.low + self.high) / 2

    def as_dict(self) -> dict:
        d = asdict(self)
        d["mid"] = self.mid
        return d


def cluster(pivots: list[Pivot], tol: float, max_width: float) -> list[list[Pivot]]:
    """Group pivots whose log-prices are within tol of the previous one and max_width overall.

    Log space makes tolerances proportional to price, so a pivot from years ago at a much
    lower price level is not swallowed by today's (larger) absolute ATR.
    """
    groups: list[list[Pivot]] = []
    for p in sorted(pivots, key=lambda p: p.price):
        if groups:
            g = groups[-1]
            if np.log(p.price / g[-1].price) <= tol and np.log(p.price / g[0].price) <= max_width:
                g.append(p)
                continue
        groups.append([p])
    return groups


def _frame_zones(df: pd.DataFrame, tf: str, prm: ZoneParams) -> list[Zone]:
    if "ATR_14" not in df:
        df = df.assign(ATR_14=atr(df))
    pivots = find_pivots(df, prm.pivot_n, prm.min_swing_atr)
    a = df["ATR_14"].dropna()
    if not pivots or a.empty:
        return []
    # Volatility as a fraction of price, so every threshold scales with the price level.
    a = float(a.iloc[-1] / df["Close"].iloc[-1])
    last = len(df) - 1
    out = []
    for g in cluster(pivots, prm.tol_atr * a, prm.max_width_atr * a):
        score = 0.0
        for p in g:
            recency = 0.5 ** ((last - p.idx) / prm.half_life_bars[tf])
            score += prm.tf_weight[tf] * recency * float(np.clip(p.volume_ratio, 0.5, 2.0))
        prices = [p.price for p in g]
        out.append(Zone(
            low=min(prices) * np.exp(-prm.pad_atr * a), high=max(prices) * np.exp(prm.pad_atr * a),
            touches=len(g), score=score, last_touch=max(p.date for p in g), timeframes=(tf,),
            n_high=sum(p.kind == "H" for p in g), n_low=sum(p.kind == "L" for p in g),
        ))
    return out


def merge(zones: list[Zone], tol: float, max_width: float) -> list[Zone]:
    """Merge overlapping/adjacent zones; tol and max_width are log-price distances."""
    merged: list[Zone] = []
    for z in sorted(zones, key=lambda z: z.low):
        if merged:
            m = merged[-1]
            if (np.log(z.low / m.high) <= tol
                    and np.log(max(m.high, z.high) / m.low) <= max_width):
                merged[-1] = Zone(
                    low=m.low, high=max(m.high, z.high), touches=m.touches + z.touches,
                    score=m.score + z.score, last_touch=max(m.last_touch, z.last_touch),
                    timeframes=tuple(sorted(set(m.timeframes) | set(z.timeframes))),
                    n_high=m.n_high + z.n_high, n_low=m.n_low + z.n_low)
                continue
        merged.append(z)
    return merged


def classify(zones: list[Zone], close: float) -> list[Zone]:
    for z in zones:
        if z.low <= close <= z.high:
            z.kind = "inside"
        elif z.high < close:
            z.kind = "support"
            z.flipped = z.n_high > z.n_low   # built mostly from highs, now below price
        else:
            z.kind = "resistance"
            z.flipped = z.n_low > z.n_high
    return zones


def build_zones(frames: dict[str, pd.DataFrame], prm: ZoneParams | None = None) -> list[Zone]:
    """frames: timeframe -> OHLCV frame ('1D' required; '1W', '1M' optional).

    Uses only data present in the frames, so slice them at time t for point-in-time zones.
    """
    prm = prm or ZoneParams()
    daily = frames["1D"]
    daily_atr = float((atr(daily) / daily["Close"]).dropna().iloc[-1])  # fraction of price
    zones: list[Zone] = []
    for tf, df in frames.items():
        zones += _frame_zones(df, tf, prm)
    zones = merge(zones, prm.merge_atr * daily_atr, 2 * prm.max_width_atr * daily_atr)
    zones = [z for z in zones if z.score >= prm.min_score]
    return classify(zones, float(daily["Close"].iloc[-1]))


def nearest(zones: list[Zone], price: float, n: int = 1) -> dict[str, list[Zone]]:
    """The n closest zones below (support) and above (resistance) a price, nearest first."""
    below = sorted((z for z in zones if z.high <= price), key=lambda z: price - z.high)
    above = sorted((z for z in zones if z.low >= price), key=lambda z: z.low - price)
    return {"support": below[:n], "resistance": above[:n]}
