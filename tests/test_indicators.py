import numpy as np
import pandas as pd
import pytest

from trader.indicators import add_indicators, atr, wilder


def make_ohlc(close, spread=1.0, volume=1000):
    close = np.asarray(close, float)
    idx = pd.bdate_range("2020-01-01", periods=len(close))
    return pd.DataFrame({"Open": close, "High": close + spread, "Low": close - spread,
                         "Close": close, "Volume": volume}, index=idx)


def test_wilder_matches_recursive_definition():
    s = pd.Series(np.arange(1.0, 51.0))
    n = 14
    # TradingView seeds with an SMA; ours seeds with the first value, so compare the
    # recursion itself: rma[t] = rma[t-1] + (x[t] - rma[t-1]) / n
    got = wilder(s, n).dropna()
    for t in range(1, len(got)):
        assert got.iloc[t] == pytest.approx(got.iloc[t - 1] + (s.iloc[n - 1 + t] - got.iloc[t - 1]) / n)


def test_rsi_extremes():
    up = add_indicators(make_ohlc(np.arange(1, 80, dtype=float)))
    assert up["RSI_14"].iloc[-1] == pytest.approx(100)
    down = add_indicators(make_ohlc(np.arange(200, 120, -1, dtype=float)))
    assert down["RSI_14"].iloc[-1] == pytest.approx(0, abs=1e-6)


def test_ema_first_value_needs_full_period():
    df = add_indicators(make_ohlc(np.linspace(100, 200, 300)))
    assert df["EMA_200"].iloc[:199].isna().all()
    assert df["EMA_200"].iloc[199:].notna().all()
    assert df["EMA_9"].iloc[-1] > df["EMA_20"].iloc[-1] > df["EMA_50"].iloc[-1]  # uptrend stack


def test_bollinger_ordering_and_width():
    rng = np.random.default_rng(0)
    df = add_indicators(make_ohlc(100 + rng.normal(0, 2, 200).cumsum()))
    d = df.dropna(subset=["BB3_Upper"])
    assert (d["BB3_Upper"] >= d["BB2_Upper"]).all() and (d["BB2_Upper"] >= d["BB_Middle"]).all()
    assert ((d["BB3_Upper"] - d["BB_Middle"]) / (d["BB2_Upper"] - d["BB_Middle"])).iloc[-1] == pytest.approx(1.5)


def test_adx_di_bounds_and_direction():
    df = add_indicators(make_ohlc(np.linspace(100, 300, 200)))
    last = df.iloc[-1]
    assert 0 <= last["ADX_14"] <= 100
    assert last["Plus_DI"] > last["Minus_DI"]   # steady uptrend


def test_stochastic_bounds():
    rng = np.random.default_rng(1)
    df = add_indicators(make_ohlc(100 + rng.normal(0, 2, 200).cumsum(), spread=2))
    assert df["Stoch_K"].dropna().between(0, 100).all()


def test_atr_constant_range():
    df = make_ohlc(np.full(100, 50.0), spread=2.0)   # true range is always 4
    assert atr(df).iloc[-1] == pytest.approx(4.0)


def test_volume_sma_nan_without_volume():
    df = add_indicators(make_ohlc(np.linspace(1, 100, 60), volume=0))
    assert df["Volume_SMA_20"].isna().all()


def test_input_not_mutated():
    raw = make_ohlc(np.linspace(1, 100, 60))
    cols = list(raw.columns)
    add_indicators(raw)
    assert list(raw.columns) == cols
