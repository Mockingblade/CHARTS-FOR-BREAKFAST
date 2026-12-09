import numpy as np
import pandas as pd

from trader import validate
from trader.indicators import add_indicators


def fake_tv_export(tmp_path, perturb=0.0):
    rng = np.random.default_rng(7)
    close = 100 + rng.normal(0, 1.5, 700).cumsum()
    idx = pd.bdate_range("2022-01-03", periods=700)
    ohlc = pd.DataFrame({"Open": close, "High": close + 1, "Low": close - 1, "Close": close,
                         "Volume": 1000}, index=idx)
    ind = add_indicators(ohlc)
    out = pd.DataFrame({
        "time": (idx.astype("int64") // 10**9),
        "open": ohlc["Open"].values, "high": ohlc["High"].values,
        "low": ohlc["Low"].values, "close": ohlc["Close"].values,
        "RSI": ind["RSI_14"].values + perturb, "MACD": ind["MACD"].values,
        "Upper": ind["BB2_Upper"].values,
    })
    path = tmp_path / "tv.csv"
    out.to_csv(path, index=False)
    return path


def test_identical_values_pass(tmp_path):
    res = validate.run(fake_tv_export(tmp_path))
    assert set(res["tv_column"]) == {"RSI", "MACD", "Upper"}
    assert (res["status"] == "OK").all()


def test_perturbed_column_is_flagged(tmp_path):
    res = validate.run(fake_tv_export(tmp_path, perturb=1.0)).set_index("tv_column")
    assert res.loc["RSI", "status"] == "CHECK"
    assert res.loc["MACD", "status"] == "OK"


def test_custom_map_and_missing_column(tmp_path):
    res = validate.run(fake_tv_export(tmp_path), ["Nope=EMA_20"]).set_index("tv_column")
    assert res.loc["Nope", "status"] == "missing in CSV"
