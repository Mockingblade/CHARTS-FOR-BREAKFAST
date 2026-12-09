"""Entry setups: pullback to support and breakout of resistance (long only).

Everything here uses information available at the close of bar i. Zones come from a
ZoneProvider that only ever looks at bars up to its (earlier or equal) recompute point.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from trader.data.timeframes import all_timeframes
from trader.indicators import atr
from trader.structure.zones import Zone, ZoneParams, build_zones, nearest


class ZoneProvider:
    """Point-in-time S/R zones, recomputed every `step` bars and cached."""

    def __init__(self, daily: pd.DataFrame, step: int = 10, params: ZoneParams | None = None):
        self.daily, self.step, self.params = daily, max(1, step), params or ZoneParams()
        self._cache: dict[int, list[Zone]] = {}

    def at(self, i: int) -> list[Zone]:
        j = (i // self.step) * self.step
        if j not in self._cache:
            frames = {}
            for tf, df in all_timeframes(self.daily.iloc[: j + 1]).items():
                frames[tf] = df.assign(ATR_14=atr(df), Volume_SMA_20=df["Volume"].rolling(20).mean())
            try:
                self._cache[j] = build_zones(frames, self.params) if len(frames["1D"]) > 60 else []
            except (ValueError, IndexError):   # e.g. no ATR yet on a very short history
                self._cache[j] = []
        return self._cache[j]


@dataclass
class Signal:
    i: int
    date: pd.Timestamp
    setup: str
    ref_price: float          # signal-bar close; the real fill is the next open
    stop: float
    target: float
    rr: float
    zone_low: float
    zone_high: float
    zone_score: float
    info: dict = field(default_factory=dict)


def trend_gate(f: pd.DataFrame, cfg) -> np.ndarray:
    """Vectorised higher-timeframe and daily-trend filter (the cheap checks)."""
    h, t = cfg.higher_tf, cfg.daily_trend
    ok = (f["M_Dow"] != h.monthly_dow_not) & (f["W_Dow"] == h.weekly_dow)
    if h.weekly_macd_hist_positive:
        ok &= f["W_MACD_Histogram"] > 0
    slow, mid = f[f"EMA_{t.ema_slow}"], f[f"EMA_{t.ema_mid}"]
    ok &= (f["Close"] > slow) & (mid > slow) & (f["ADX_14"] >= t.adx_min)
    if t.require_di_bull:
        ok &= f["Plus_DI"] > f["Minus_DI"]
    ok &= f["Dow"].isin(t.dow)
    return ok.fillna(False).to_numpy(bool)


def _risk_levels(entry, zone_low, bar_low, a, resistances, cfg):
    r = cfg.risk
    stop = min(bar_low, zone_low) - r.stop_atr_buffer * a
    risk = entry - stop
    if risk <= 0 or risk > r.max_risk_atr * a:
        return None
    target = next((z.low for z in resistances if z.low > entry and z.score >= r.target_min_zone_score), None)
    if target is None:
        target = entry + r.fallback_target_r * risk
    rr = (target - entry) / risk
    return (stop, target, rr) if rr >= r.min_rr else None


def check_pullback(f, i, zones_fn, cfg) -> Signal | None:
    s, row, prev = cfg.setups.pullback, f.iloc[i], f.iloc[i - 1]
    a = row["ATR_14"]
    if not np.isfinite(a) or row["Close"] <= row["Open"] or row["Close"] <= prev["Close"]:
        return None
    lo, hi = s.rsi_range
    if not (lo <= row["RSI_14"] <= hi):
        return None
    if s.require_rsi_rising and not row["RSI_14"] > prev["RSI_14"]:
        return None
    if s.require_stoch_cross and not (row["Stoch_K"] > row["Stoch_D"] and prev["Stoch_K"] <= prev["Stoch_D"]):
        return None
    if row["Stoch_K"] > s.stoch_k_max:
        return None
    if np.isfinite(row["VolRatio"]) and row["VolRatio"] < s.min_volume_ratio:
        return None
    zones = zones_fn(i)   # computed lazily: only bars that pass the cheap checks above
    # A support zone the bar tested without closing below it.
    tested = [z for z in zones if z.score >= s.zone_min_score and z.high < row["Close"]
              and row["Low"] <= z.high + s.touch_tol_atr * a and row["Close"] >= z.low]
    if not tested:
        return None
    z = max(tested, key=lambda z: z.high)
    res = nearest(zones, row["Close"], n=3)["resistance"]
    lv = _risk_levels(row["Close"], z.low, row["Low"], a, res, cfg)
    if lv is None:
        return None
    return Signal(i, f.index[i], "pullback", float(row["Close"]), *lv, z.low, z.high, z.score,
                  _info(row))


def check_breakout(f, i, zones_fn, cfg) -> Signal | None:
    s, row, prev = cfg.setups.breakout, f.iloc[i], f.iloc[i - 1]
    a = row["ATR_14"]
    if not np.isfinite(a) or row["Close"] <= row["Open"] or row["RSI_14"] > s.rsi_max:
        return None
    if not (np.isfinite(row["VolRatio"]) and row["VolRatio"] >= s.min_volume_ratio):
        return None
    if s.below_bb3_upper and row["Close"] >= row["BB3_Upper"]:
        return None
    zones = zones_fn(i)
    buf = s.break_buffer_atr * a
    crossed = [z for z in zones if z.score >= s.zone_min_score
               and row["Close"] > z.high + buf and prev["Close"] <= z.high + buf]
    if not crossed:
        return None
    z = max(crossed, key=lambda z: z.score)
    res = nearest(zones, row["Close"], n=3)["resistance"]
    lv = _risk_levels(row["Close"], z.low, row["Low"], a, res, cfg)
    if lv is None:
        return None
    return Signal(i, f.index[i], "breakout", float(row["Close"]), *lv, z.low, z.high, z.score,
                  _info(row))


def _info(row) -> dict:
    keys = ["RSI_14", "ADX_14", "Stoch_K", "MACD_Histogram", "VolRatio", "Dow", "W_Dow", "M_Dow",
            "W_MACD_Histogram", "W_RSI_14", "ATR_14"]
    return {k: (row[k] if isinstance(row[k], str) else float(row[k])) for k in keys}


CHECKS = {"pullback": check_pullback, "breakout": check_breakout}
