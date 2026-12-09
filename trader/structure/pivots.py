"""Swing pivots (fractals) with an ATR-based minimum swing size.

A pivot high at bar i needs the highest High among bars i-n..i+n, so it is only *confirmed*
at bar i+n. Passing a DataFrame truncated at time t therefore yields exactly the pivots that
were known at t (no lookahead).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from trader.indicators import atr


@dataclass(frozen=True)
class Pivot:
    idx: int            # bar position of the extreme
    date: pd.Timestamp
    price: float
    kind: str           # "H" or "L"
    confirmed_idx: int  # first bar at which the pivot was knowable
    volume_ratio: float  # bar volume / 20-bar average volume (1.0 if unavailable)


def _fractals(values: np.ndarray, n: int, want_max: bool) -> list[int]:
    if len(values) < 2 * n + 1:
        return []
    win = sliding_window_view(values, 2 * n + 1)
    pick = win.argmax(axis=1) if want_max else win.argmin(axis=1)
    # argmax/argmin return the first extreme, so equal-priced twins yield a single pivot.
    return [int(i) + n for i in np.flatnonzero(pick == n)]


def pivot_stream(df: pd.DataFrame, n: int = 5, min_swing_atr: float = 1.5):
    """Yield (confirmed_idx, pivots) after each candidate pivot becomes known.

    `pivots` is the live alternating list; read it before advancing. The state yielded at
    confirmed_idx t equals find_pivots(df.iloc[:t+1]), because a fractal at bar i only needs
    bars up to i+n and ATR at i only needs bars up to i. This gives point-in-time structure
    for a whole history in a single pass.
    """
    high, low = df["High"].to_numpy(float), df["Low"].to_numpy(float)
    a = (df["ATR_14"] if "ATR_14" in df else atr(df)).to_numpy(float)
    if "Volume_SMA_20" in df:
        vr = (df["Volume"] / df["Volume_SMA_20"]).replace([np.inf, -np.inf], np.nan)
        vol_ratio = vr.fillna(1.0).to_numpy(float)
    else:
        vol_ratio = np.ones(len(df))

    cands = [(i, "H") for i in _fractals(high, n, True)] + [(i, "L") for i in _fractals(low, n, False)]
    cands.sort(key=lambda c: (c[0], c[1] == "L"))

    out: list[Pivot] = []
    for i, kind in cands:
        price = high[i] if kind == "H" else low[i]
        p = Pivot(i, df.index[i], float(price), kind, i + n, float(vol_ratio[i]))
        if not out:
            out.append(p)
        elif out[-1].kind == kind:
            # Same side twice in a row: keep the more extreme one.
            better = p.price > out[-1].price if kind == "H" else p.price < out[-1].price
            if better:
                out[-1] = p
        else:
            thr = min_swing_atr * a[i] if np.isfinite(a[i]) else 0.0
            if abs(p.price - out[-1].price) >= thr:
                out.append(p)
        yield i + n, out


def find_pivots(df: pd.DataFrame, n: int = 5, min_swing_atr: float = 1.5) -> list[Pivot]:
    """Alternating swing highs/lows. Swings smaller than min_swing_atr * ATR are ignored."""
    out: list[Pivot] = []
    for _, out in pivot_stream(df, n, min_swing_atr):
        pass
    return list(out)
