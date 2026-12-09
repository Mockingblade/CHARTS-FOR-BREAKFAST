import numpy as np
import pandas as pd


def _max_consecutive_losses(r: np.ndarray) -> int:
    best = run = 0
    for x in r:
        run = run + 1 if x <= 0 else 0
        best = max(best, run)
    return best


def summarise(trades: pd.DataFrame) -> dict:
    """Performance of closed trades in R multiples (net of costs)."""
    t = trades[~trades["is_open"]].sort_values("exit_date")
    if t.empty:
        return {"trades": 0}
    r = t["R"].to_numpy()
    wins, losses = r[r > 0], r[r <= 0]
    equity = np.cumsum(r)
    return {
        "trades": len(t),
        "win_rate_%": round(100 * len(wins) / len(r), 1),
        "avg_R": round(r.mean(), 3),
        "median_R": round(float(np.median(r)), 3),
        "avg_win_R": round(wins.mean(), 2) if len(wins) else 0.0,
        "avg_loss_R": round(losses.mean(), 2) if len(losses) else 0.0,
        "profit_factor": round(wins.sum() / -losses.sum(), 2) if losses.sum() < 0 else float("inf"),
        "total_R": round(r.sum(), 1),
        "max_drawdown_R": round(float((np.maximum.accumulate(equity) - equity).max()), 1),
        "max_consec_losses": _max_consecutive_losses(r),
        "avg_bars": round(t["bars"].mean(), 1),
    }


def report(trades: pd.DataFrame, oos_start: str) -> pd.DataFrame:
    """Summary rows by setup x (all / in-sample / out-of-sample)."""
    rows = []
    oos = pd.Timestamp(oos_start)
    for setup in [*sorted(trades["setup"].unique()), "ALL"]:
        t = trades if setup == "ALL" else trades[trades["setup"] == setup]
        for label, part in (("all", t), ("in-sample", t[t["signal_date"] < oos]),
                            ("out-of-sample", t[t["signal_date"] >= oos])):
            rows.append({"setup": setup, "period": label, **summarise(part)})
    return pd.DataFrame(rows)
