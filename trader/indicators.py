"""Technical indicators, ported from the original experiments.

Conventions follow TradingView defaults so values can be cross-checked:
Wilder smoothing (RMA) for RSI/ATR/DMI/ADX, population std-dev for Bollinger Bands.
Wilder/EMA series here are seeded from the first value, so they differ from TradingView's
SMA-seeded versions only in the first ~100 bars and converge after that.
"""
import numpy as np
import pandas as pd

EMA_PERIODS = (9, 20, 50, 100, 150, 200)


def wilder(series: pd.Series, n: int) -> pd.Series:
    return series.ewm(alpha=1 / n, min_periods=n, adjust=False).mean()


def true_range(df: pd.DataFrame) -> pd.Series:
    prev = df["Close"].shift(1)
    return pd.concat([df["High"] - df["Low"], (df["High"] - prev).abs(),
                      (df["Low"] - prev).abs()], axis=1).max(axis=1)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return wilder(true_range(df), n)


def add_indicators(data: pd.DataFrame, stoch=(14, 3, 3)) -> pd.DataFrame:
    df = data.copy()
    close = df["Close"]

    # MACD (12, 26, 9)
    df["MACD"] = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Histogram"] = df["MACD"] - df["MACD_Signal"]

    # RSI (14)
    delta = close.diff()
    avg_gain = wilder(delta.clip(lower=0), 14)
    avg_loss = wilder(-delta.clip(upper=0), 14)
    df["RSI_14"] = 100 - 100 / (1 + avg_gain / avg_loss)
    df.loc[(avg_loss == 0) & (avg_gain > 0), "RSI_14"] = 100

    # Stochastic (length, %K smoothing, %D smoothing)
    length, k_smooth, d_smooth = stoch
    low_n = df["Low"].rolling(length).min()
    high_n = df["High"].rolling(length).max()
    raw_k = (close - low_n) / (high_n - low_n).replace(0, np.nan) * 100
    df["Stoch_K"] = raw_k.rolling(k_smooth).mean()
    df["Stoch_D"] = df["Stoch_K"].rolling(d_smooth).mean()

    # Bollinger Bands (20; 2 and 3 sigma)
    mid = close.rolling(20).mean()
    sd = close.rolling(20).std(ddof=0)
    df["BB_Middle"] = mid
    for k in (2, 3):
        df[f"BB{k}_Upper"] = mid + k * sd
        df[f"BB{k}_Lower"] = mid - k * sd

    # ATR, DMI, ADX (14)
    a = atr(df, 14)
    df["ATR_14"] = a
    up, down = df["High"].diff(), -df["Low"].diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    plus_di = 100 * wilder(plus_dm, 14) / a
    minus_di = 100 * wilder(minus_dm, 14) / a
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    df["Plus_DI"], df["Minus_DI"] = plus_di, minus_di
    df["ADX_14"] = wilder(dx, 14)

    # Volume SMA (20); NaN when the instrument has no usable volume (e.g. indices)
    if "Volume" in df and (df["Volume"].fillna(0) > 0).any():
        df["Volume_SMA_20"] = df["Volume"].rolling(20).mean()
    else:
        df["Volume_SMA_20"] = np.nan

    # EMAs
    for p in EMA_PERIODS:
        df[f"EMA_{p}"] = close.ewm(span=p, adjust=False, min_periods=p).mean()

    return df
