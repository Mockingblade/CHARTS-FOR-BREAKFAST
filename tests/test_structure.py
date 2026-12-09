import numpy as np
import pandas as pd

from trader.data.timeframes import resample
from trader.indicators import add_indicators
from trader.structure.dow import dow_trend
from trader.structure.pivots import Pivot, find_pivots
from trader.structure.zones import ZoneParams, build_zones, classify, cluster, nearest


def zigzag(levels, leg=12):
    """Piecewise-linear close path through `levels`, `leg` bars per leg."""
    pts = [np.linspace(a, b, leg, endpoint=False) for a, b in zip(levels[:-1], levels[1:])]
    close = np.concatenate(pts + [[levels[-1]]])
    idx = pd.bdate_range("2021-01-01", periods=len(close))
    return pd.DataFrame({"Open": close, "High": close + 0.5, "Low": close - 0.5,
                         "Close": close, "Volume": 1000}, index=idx)


def test_pivots_found_and_alternate():
    df = add_indicators(zigzag([100, 120, 105, 125, 108, 130]))
    piv = find_pivots(df, n=3, min_swing_atr=0.5)
    kinds = [p.kind for p in piv]
    assert all(a != b for a, b in zip(kinds, kinds[1:]))
    highs = [p.price for p in piv if p.kind == "H"]
    lows = [p.price for p in piv if p.kind == "L"]
    assert highs[:3] == [120.5, 125.5, 130.5][:len(highs[:3])] and len(highs) >= 2
    assert lows[:2] == [104.5, 107.5]


def test_pivot_confirmed_only_after_n_bars_no_lookahead():
    df = add_indicators(zigzag([100, 120, 105, 125, 108, 130]))
    piv = find_pivots(df, n=3, min_swing_atr=0.5)
    assert all(p.confirmed_idx == p.idx + 3 for p in piv)
    # Truncate right after the first top: it must not be visible until n bars later.
    first_high = next(p for p in piv if p.kind == "H")
    early = find_pivots(df.iloc[: first_high.idx + 3], n=3, min_swing_atr=0.5)
    assert all(p.idx != first_high.idx for p in early if p.kind == "H")
    later = find_pivots(df.iloc[: first_high.idx + 4], n=3, min_swing_atr=0.5)
    assert any(p.idx == first_high.idx for p in later)


def test_small_swings_filtered():
    rng = np.random.default_rng(3)
    close = 100 + np.cumsum(rng.normal(0, 0.3, 300))
    idx = pd.bdate_range("2021-01-01", periods=300)
    df = add_indicators(pd.DataFrame({"Open": close, "High": close + 1, "Low": close - 1,
                                      "Close": close, "Volume": 1000}, index=idx))
    loose = find_pivots(df, 3, 0.0)
    strict = find_pivots(df, 3, 4.0)
    assert len(strict) < len(loose)


def _p(price, kind="H", idx=0):
    return Pivot(idx, pd.Timestamp("2022-01-03"), price, kind, idx + 5, 1.0)


def test_cluster_groups_nearby_prices_in_log_space():
    pivots = [_p(100.0), _p(100.4), _p(100.8), _p(130.0), _p(130.5)]
    groups = cluster(pivots, tol=0.01, max_width=0.05)
    assert [len(g) for g in groups] == [3, 2]


def test_cluster_respects_max_width_even_with_chain_of_close_points():
    pivots = [_p(100 + i * 0.5) for i in range(20)]   # chain spanning 9.5%
    groups = cluster(pivots, tol=0.01, max_width=0.03)
    assert all(np.log(g[-1].price / g[0].price) <= 0.03 for g in groups)
    assert len(groups) > 1


def test_dow_trend_states():
    up = [_p(100, "L", 0), _p(110, "H", 1), _p(105, "L", 2), _p(115, "H", 3)]
    assert dow_trend(up)["trend"] == "up"
    down = [_p(120, "H", 0), _p(100, "L", 1), _p(115, "H", 2), _p(95, "L", 3)]
    assert dow_trend(down)["trend"] == "down"
    rng = [_p(120, "H", 0), _p(100, "L", 1), _p(115, "H", 2), _p(102, "L", 3)]
    assert dow_trend(rng)["trend"] == "range"
    assert dow_trend(up[:2])["trend"] == "unknown"


def test_dow_break_flag():
    up = [_p(100, "L", 0), _p(110, "H", 1), _p(105, "L", 2), _p(115, "H", 3)]
    assert dow_trend(up, close=103)["break"] == "down"
    assert dow_trend(up, close=112)["break"] is None


def test_zone_from_repeated_tops_and_classification():
    # Price repeatedly rejected near 130 and bounces off 100; ends mid-range.
    levels = [100, 130, 101, 130.5, 99.5, 129.5, 100.5, 130, 115]
    daily = add_indicators(zigzag(levels, leg=15))
    zones = build_zones({"1D": daily}, ZoneParams(pivot_n=4, min_swing_atr=1.0))
    res = [z for z in zones if z.kind == "resistance"]
    sup = [z for z in zones if z.kind == "support"]
    assert res and sup
    top = max(res, key=lambda z: z.touches)
    assert top.low < 131 and top.high > 129 and top.touches >= 3
    near = nearest(zones, 115.0)
    assert near["support"][0].high <= 115 <= near["resistance"][0].low


def test_flipped_zone_flag():
    from trader.structure.zones import Zone
    z_old_res = Zone(99, 101, 3, 5, pd.Timestamp("2022-01-03"), ("1D",), n_high=3, n_low=0)
    z_old_sup = Zone(139, 141, 3, 5, pd.Timestamp("2022-01-03"), ("1D",), n_high=0, n_low=3)
    classify([z_old_res, z_old_sup], close=120.0)
    assert z_old_res.kind == "support" and z_old_res.flipped
    assert z_old_sup.kind == "resistance" and z_old_sup.flipped


def test_weekly_resample_drops_incomplete_week():
    idx = pd.bdate_range("2024-01-01", "2024-01-17")   # ends Wednesday 17th
    daily = pd.DataFrame({"Open": 1.0, "High": 2.0, "Low": 0.5, "Close": 1.5, "Volume": 10}, index=idx)
    wk = resample(daily, "1W")
    assert wk.index[-1] == pd.Timestamp("2024-01-12")          # Friday of the last full week
    assert wk["Volume"].iloc[0] == 50
    mo = resample(daily, "1M")
    assert mo.empty                                            # January not finished yet


def test_dow_series_is_point_in_time():
    from trader.structure.dow import dow_series
    rng = np.random.default_rng(11)
    close = 100 + np.cumsum(rng.normal(0, 1.0, 400))
    idx = pd.bdate_range("2020-01-01", periods=400)
    df = add_indicators(pd.DataFrame({"Open": close, "High": close + 1, "Low": close - 1,
                                      "Close": close, "Volume": 1000}, index=idx))
    series = dow_series(df, n=4, min_swing_atr=1.0)
    for t in range(60, 400, 37):
        expected = dow_trend(find_pivots(df.iloc[: t + 1], 4, 1.0))["trend"]
        assert series.iloc[t] == expected, t
