"""Per-symbol backtest: signals at the close, entries at the next open, one position at a time.

Conservative fills: gaps through the stop exit at the open; if a bar touches both stop and
target the stop is assumed hit first. Results are in R (multiples of the initial risk), net of
round-trip costs, so they do not depend on account size.
"""
import numpy as np
import pandas as pd

from trader.strategy.features import build_features
from trader.strategy.signals import CHECKS, Signal, ZoneProvider, trend_gate

MIN_HISTORY = 260   # bars needed before the 200 EMA and weekly structure mean anything


def simulate(o, h, l, c, ema_fast, ema_slow, ema_trail, atr, entry_i: int, sig: Signal,
             cfg, cost_pct: float) -> dict | None:
    """Play one trade forward from the entry bar. Returns None if the entry is not takeable."""
    n = len(c)
    entry = o[entry_i]
    stop, target = sig.stop, sig.target
    if not (stop < entry < target):          # gapped through the stop or past the target
        return None
    risk = entry - stop
    ex = cfg.exits
    hh, mfe, mae = entry, 0.0, 0.0
    pending = None
    exit_k = exit_px = reason = None

    for k in range(entry_i, n):
        if pending:
            exit_k, exit_px, reason = k, o[k], pending
            break
        if o[k] <= stop:
            exit_k, exit_px, reason = k, o[k], "stop" if stop < entry else "trail"
            break
        if l[k] <= stop:
            exit_k, exit_px, reason = k, stop, "stop" if stop < entry else "trail"
            break
        if h[k] >= target:
            exit_k, exit_px, reason = k, max(o[k], target), "target"
            break
        hh = max(hh, h[k])
        mfe = max(mfe, (h[k] - entry) / risk)
        mae = min(mae, (l[k] - entry) / risk)
        if (c[k] - entry) / risk >= ex.breakeven_at_r and stop < entry:
            stop = entry
        if stop >= entry:                     # trailing only starts once breakeven is armed
            if ex.trail["type"] == "ema" and c[k] > ema_trail[k]:
                stop = max(stop, ema_trail[k])
            elif ex.trail["type"] == "chandelier":
                stop = max(stop, hh - ex.chandelier_atr * atr[k])
        if k > 0 and ema_fast[k] < ema_slow[k] and ema_fast[k - 1] >= ema_slow[k - 1]:
            pending = "ema_cross"
        elif k - entry_i + 1 >= ex.max_hold_bars:
            pending = "time"

    is_open = exit_k is None
    if is_open:
        exit_k, exit_px, reason = n - 1, c[n - 1], "open"
    gross_r = (exit_px - entry) / risk
    cost_r = 2 * cost_pct / 100 * entry / risk
    return {"entry_i": entry_i, "exit_i": exit_k, "entry": entry, "exit": exit_px, "reason": reason,
            "stop0": sig.stop, "target0": sig.target, "bars": exit_k - entry_i + 1,
            "gross_R": gross_r, "cost_R": cost_r, "R": gross_r - cost_r,
            "mfe_R": mfe, "mae_R": mae, "is_open": is_open}


def run_symbol(symbol: str, market: str, daily: pd.DataFrame, cfg, setups=("pullback", "breakout"),
               zone_provider: ZoneProvider | None = None) -> list[dict]:
    if len(daily) < MIN_HISTORY + 50:
        return []
    f = build_features(daily)
    gate = trend_gate(f, cfg)
    o, h, l, c = (f[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    ema_fast = f[f"EMA_{cfg.exits.ema_cross_exit[0]}"].to_numpy(float)
    ema_slow = f[f"EMA_{cfg.exits.ema_cross_exit[1]}"].to_numpy(float)
    ema_trail = f[f"EMA_{cfg.exits.trail['ema']}"].to_numpy(float) if cfg.exits.trail["type"] == "ema" \
        else np.full(len(f), np.nan)
    atr = f["ATR_14"].to_numpy(float)
    zp = zone_provider or ZoneProvider(daily, cfg.backtest.zone_step)
    cost = cfg.costs_pct_per_side[market]

    start = max(MIN_HISTORY, int(f.index.searchsorted(pd.Timestamp(cfg.backtest.start))))
    trades, busy_until = [], 0
    for i in range(start, len(f) - 1):
        if i < busy_until or not gate[i]:
            continue
        sig = None
        for name in setups:
            sig = CHECKS[name](f, i, zp.at, cfg)
            if sig:
                break
        if not sig:
            continue
        t = simulate(o, h, l, c, ema_fast, ema_slow, ema_trail, atr, i + 1, sig, cfg, cost)
        if t is None:
            continue
        busy_until = t["exit_i"]
        trades.append({"symbol": symbol, "market": market, "setup": sig.setup,
                       "signal_date": sig.date, "entry_date": f.index[t["entry_i"]],
                       "exit_date": f.index[t["exit_i"]], "rr_planned": sig.rr,
                       "zone_low": sig.zone_low, "zone_high": sig.zone_high,
                       "zone_score": sig.zone_score, **t, **{f"f_{k}": v for k, v in sig.info.items()}})
        if t["is_open"]:
            break
    return trades
