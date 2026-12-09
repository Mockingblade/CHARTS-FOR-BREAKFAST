import numpy as np
import pandas as pd
import pytest

from trader.strategy.backtest import simulate
from trader.strategy.config import load_config
from trader.strategy.signals import Signal, check_breakout, check_pullback
from trader.structure.zones import Zone

CFG = load_config()
NAN = np.nan


def sig(stop=95.0, target=110.0):
    return Signal(0, pd.Timestamp("2024-01-01"), "pullback", 100.0, stop, target,
                  (target - 100) / (100 - stop), 90, 94, 3.0)


def run(bars, stop=95.0, target=110.0, cost=0.0, fast=None, slow=None, trail=None, atr=None):
    """bars: list of (open, high, low, close). Entry is bar 0."""
    o, h, l, c = (np.array(x, float) for x in zip(*bars))
    n = len(c)
    nanv = np.full(n, NAN)
    return simulate(o, h, l, c, fast if fast is not None else nanv, slow if slow is not None else nanv,
                    trail if trail is not None else nanv, atr if atr is not None else np.full(n, 2.0),
                    0, sig(stop, target), CFG, cost)


def test_stop_hit_intrabar_is_minus_one_r():
    t = run([(100, 101, 99, 100), (99, 100, 94, 96)])
    assert t["reason"] == "stop" and t["exit"] == 95 and t["gross_R"] == pytest.approx(-1)


def test_gap_through_stop_exits_at_open():
    t = run([(100, 101, 99, 100), (90, 92, 88, 91)])
    assert t["exit"] == 90 and t["gross_R"] == pytest.approx(-2)


def test_target_hit():
    t = run([(100, 101, 99, 100), (102, 111, 101, 109)])
    assert t["reason"] == "target" and t["exit"] == 110 and t["gross_R"] == pytest.approx(2)


def test_gap_over_target_fills_at_open():
    t = run([(100, 101, 99, 100), (115, 118, 114, 117)])
    assert t["reason"] == "target" and t["exit"] == 115


def test_stop_wins_when_bar_touches_both():
    t = run([(100, 101, 99, 100), (100, 112, 94, 100)])
    assert t["reason"] == "stop"


def test_breakeven_then_trail_exit_near_zero_r():
    # +1R close (105) arms breakeven; next bar dips to entry -> exit at 100 as a 'trail'.
    t = run([(100, 101, 99, 100), (101, 106, 100.5, 105), (104, 104.5, 99.5, 101)])
    assert t["reason"] == "trail" and t["exit"] == 100 and t["gross_R"] == pytest.approx(0)


def test_ema_cross_exits_next_open():
    bars = [(100, 101, 99, 100), (100, 102, 99.5, 101), (101, 102, 100, 101.5), (103, 104, 102, 103)]
    fast = np.array([NAN, 101.0, 99.0, 99.0])
    slow = np.array([NAN, 100.0, 100.0, 100.0])    # fast crosses below slow on bar 2
    t = run(bars, fast=fast, slow=slow)
    assert t["reason"] == "ema_cross" and t["exit_i"] == 3 and t["exit"] == 103


def test_costs_reduce_r():
    t = run([(100, 101, 99, 100), (99, 100, 94, 96)], cost=0.1)
    assert t["cost_R"] == pytest.approx(2 * 0.1 / 100 * 100 / 5)
    assert t["R"] == pytest.approx(t["gross_R"] - t["cost_R"])


def test_untakeable_entries_are_skipped():
    assert run([(94, 96, 93, 95)]) is None      # opens below the stop
    assert run([(112, 113, 111, 112)]) is None  # opens above the target


def test_still_open_at_end_marked():
    t = run([(100, 101, 99, 100), (100, 102, 99.5, 101)])
    assert t["is_open"] and t["reason"] == "open"


# ---------------------------------------------------------------- setups

def frame(prev: dict, row: dict) -> pd.DataFrame:
    base = {"Open": 100, "High": 103, "Low": 99, "Close": 100, "ATR_14": 2.0, "RSI_14": 50.0,
            "Stoch_K": 50.0, "Stoch_D": 50.0, "VolRatio": 1.0, "BB3_Upper": 150.0,
            "MACD_Histogram": 1.0, "ADX_14": 25.0, "Dow": "up", "W_Dow": "up", "M_Dow": "up",
            "W_MACD_Histogram": 1.0, "W_RSI_14": 60.0}
    return pd.DataFrame([{**base, **prev}, {**base, **row}],
                        index=pd.to_datetime(["2024-01-02", "2024-01-03"]))


def zone(low, high, score=3.0):
    return Zone(low, high, 3, score, pd.Timestamp("2023-06-01"), ("1D",), 1, 2)


PULLBACK_PREV = {"Close": 100, "RSI_14": 45, "Stoch_K": 20, "Stoch_D": 25}
PULLBACK_ROW = {"Open": 100, "Close": 102, "Low": 99, "RSI_14": 50, "Stoch_K": 30, "Stoch_D": 25}


def test_pullback_signal_levels():
    f = frame(PULLBACK_PREV, PULLBACK_ROW)
    s = check_pullback(f, 1, lambda i: [zone(97.5, 99)], CFG)
    assert s and s.setup == "pullback"
    assert s.stop == pytest.approx(96.5)                      # zone low 97.5 - 0.5 * ATR
    assert s.target == pytest.approx(102 + 3 * (102 - 96.5))  # fallback 3R, no resistance above
    assert s.rr >= CFG.risk.min_rr


def test_pullback_rejected_without_zone_or_stoch_cross_or_weak_zone():
    f = frame(PULLBACK_PREV, PULLBACK_ROW)
    assert check_pullback(f, 1, lambda i: [], CFG) is None
    assert check_pullback(f, 1, lambda i: [zone(97.5, 99, score=0.5)], CFG) is None
    no_cross = frame(PULLBACK_PREV, {**PULLBACK_ROW, "Stoch_K": 20})
    assert check_pullback(no_cross, 1, lambda i: [zone(97.5, 99)], CFG) is None


def test_pullback_rejected_when_resistance_caps_reward():
    f = frame(PULLBACK_PREV, PULLBACK_ROW)
    zones = [zone(97.5, 99), zone(104, 106)]   # target 104: reward 2 vs risk 5.5
    assert check_pullback(f, 1, lambda i: zones, CFG) is None


BREAK_PREV = {"Close": 109}
BREAK_ROW = {"Open": 108, "Close": 112, "Low": 108, "VolRatio": 2.0, "RSI_14": 65}


def test_breakout_signal_and_filters():
    f = frame(BREAK_PREV, BREAK_ROW)
    s = check_breakout(f, 1, lambda i: [zone(109, 110)], CFG)
    assert s and s.setup == "breakout" and s.stop == pytest.approx(108 - 1)  # min(low, zone low) - 0.5 ATR
    low_vol = frame(BREAK_PREV, {**BREAK_ROW, "VolRatio": 1.0})
    assert check_breakout(low_vol, 1, lambda i: [zone(109, 110)], CFG) is None
    stretched = frame(BREAK_PREV, {**BREAK_ROW, "BB3_Upper": 111.0})
    assert check_breakout(stretched, 1, lambda i: [zone(109, 110)], CFG) is None
    already_above = frame({"Close": 111.0}, BREAK_ROW)       # prior close already above the zone
    assert check_breakout(already_above, 1, lambda i: [zone(109, 110)], CFG) is None


def test_features_have_no_lookahead():
    from trader.strategy.features import build_features
    rng = np.random.default_rng(5)
    close = 100 + np.cumsum(rng.normal(0.05, 1.2, 900))
    idx = pd.bdate_range("2018-01-01", periods=900)
    daily = pd.DataFrame({"Open": close + rng.normal(0, .3, 900), "High": close + 1.2,
                          "Low": close - 1.2, "Close": close,
                          "Volume": rng.integers(800, 1200, 900)}, index=idx)
    full = build_features(daily)
    cols = [c for c in full.columns if c not in ("Volume",)]
    for t in (400, 523, 524, 600, 777, 899):    # mix of mid-week and Friday bars
        part = build_features(daily.iloc[: t + 1]).iloc[-1]
        ref = full.iloc[t]
        for c in cols:
            a, b = part[c], ref[c]
            if isinstance(b, str):
                assert a == b, (t, c)
            elif np.isfinite(b):
                assert a == pytest.approx(b, rel=1e-9, abs=1e-9), (t, c)
            else:
                assert not np.isfinite(a), (t, c)
