
import yfinance as yf
import pandas as pd
import numpy as np
import os

# ==================================================
# CONFIGURATION
# ==================================================

PERIOD = "2y"

INSTRUMENTS = {
    "NIFTY50": "^NSEI",
    "RELIANCE": "RELIANCE.NS"
}

TIMEFRAMES = ["1D", "1W", "1M"]

OUTPUT_DIR = "indicator_test_data"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==================================================
# WILDER SMOOTHING
# Used by RSI, ATR, DMI and ADX
# ==================================================

def wilder_smoothing(series, period):

    return series.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()


# ==================================================
# INDICATOR CALCULATIONS
# ==================================================

def calculate_indicators(data):

    df = data.copy()

    # ----------------------------------------------
    # 1. MACD (12, 26, 9)
    # ----------------------------------------------

    ema12 = df["Close"].ewm(
        span=12,
        adjust=False
    ).mean()

    ema26 = df["Close"].ewm(
        span=26,
        adjust=False
    ).mean()

    df["MACD"] = ema12 - ema26

    df["MACD_Signal"] = df["MACD"].ewm(
        span=9,
        adjust=False
    ).mean()

    df["MACD_Histogram"] = (
        df["MACD"] - df["MACD_Signal"]
    )

    # ----------------------------------------------
    # 2. RSI (14)
    # ----------------------------------------------

    delta = df["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = wilder_smoothing(gain, 14)
    avg_loss = wilder_smoothing(loss, 14)

    rs = avg_gain / avg_loss

    df["RSI_14"] = 100 - (100 / (1 + rs))

    # Handle cases with no losses
    df.loc[
        (avg_loss == 0) & (avg_gain > 0),
        "RSI_14"
    ] = 100

    # ----------------------------------------------
    # 3. STOCHASTIC (14, 3, 3)
    # ----------------------------------------------

    lowest_low = df["Low"].rolling(14).min()
    highest_high = df["High"].rolling(14).max()

    denominator = highest_high - lowest_low

    raw_k = (
        (df["Close"] - lowest_low)
        / denominator.replace(0, np.nan)
    ) * 100

    df["Stoch_K"] = raw_k.rolling(3).mean()

    df["Stoch_D"] = df["Stoch_K"].rolling(3).mean()

    # ----------------------------------------------
    # 4. BOLLINGER BANDS (20, 2 and 3)
    # ----------------------------------------------

    sma20 = df["Close"].rolling(20).mean()

    std20 = df["Close"].rolling(20).std(ddof=0)

    df["BB_Middle"] = sma20

    df["BB2_Upper"] = sma20 + (2 * std20)
    df["BB2_Lower"] = sma20 - (2 * std20)

    df["BB3_Upper"] = sma20 + (3 * std20)
    df["BB3_Lower"] = sma20 - (3 * std20)

    # ----------------------------------------------
    # 5. ATR, DMI AND ADX (14)
    # ----------------------------------------------

    previous_close = df["Close"].shift(1)

    true_range = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - previous_close).abs(),
        (df["Low"] - previous_close).abs()
    ], axis=1).max(axis=1)

    atr = wilder_smoothing(true_range, 14)

    upward_move = df["High"].diff()

    downward_move = -df["Low"].diff()

    plus_dm = pd.Series(
        np.where(
            (upward_move > downward_move) & (upward_move > 0),
            upward_move,
            0
        ),
        index=df.index
    )

    minus_dm = pd.Series(
        np.where(
            (downward_move > upward_move) & (downward_move > 0),
            downward_move,
            0
        ),
        index=df.index
    )

    plus_di = 100 * (
        wilder_smoothing(plus_dm, 14) / atr
    )

    minus_di = 100 * (
        wilder_smoothing(minus_dm, 14) / atr
    )

    di_sum = plus_di + minus_di

    dx = (
        100 * (plus_di - minus_di).abs()
        / di_sum.replace(0, np.nan)
    )

    df["Plus_DI"] = plus_di
    df["Minus_DI"] = minus_di

    df["ADX_14"] = wilder_smoothing(dx, 14)

    # ----------------------------------------------
    # 6. VOLUME SMA (20)
    # ----------------------------------------------

    if (
        "Volume" in df.columns
        and (df["Volume"].fillna(0) > 0).any()
    ):

        df["Volume_SMA_20"] = (
            df["Volume"].rolling(20).mean()
        )

    else:

        df["Volume_SMA_20"] = np.nan

    # ----------------------------------------------
    # 7. SIX EXPONENTIAL MOVING AVERAGES
    # ----------------------------------------------

    EMA_PERIODS = [9, 20, 50, 100, 150, 200]

    for period in EMA_PERIODS:
        df[f"EMA_{period}"] = (
            df["Close"].ewm(
                span=period,
                adjust=False,
                min_periods=period
            ).mean()
        )


# ==================================================
# CREATE WEEKLY AND MONTHLY OHLCV FROM DAILY DATA
# ==================================================

def create_timeframes(daily):

    aggregation = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum"
    }

    weekly = daily.resample("W-FRI").agg(
        aggregation
    ).dropna(subset=["Open", "High", "Low", "Close"])

    monthly = daily.resample("ME").agg(
        aggregation
    ).dropna(subset=["Open", "High", "Low", "Close"])

    last_date = daily.index.max()

    # Exclude an unfinished current week
    if last_date.weekday() < 4:
        weekly = weekly.iloc[:-1]

    # Exclude an unfinished current month
    if last_date.day < last_date.days_in_month:
        monthly = monthly.iloc[:-1]

    return {
        "1D": daily,
        "1W": weekly,
        "1M": monthly
    }


# ==================================================
# DOWNLOAD AND CALCULATE
# ==================================================

summary = []

for name, symbol in INSTRUMENTS.items():

    print("\n" + "=" * 55)
    print(f"Processing {name} ({symbol})")
    print("=" * 55)

    try:

        daily = yf.Ticker(symbol).history(
            period=PERIOD,
            interval="1d",
            auto_adjust=False,
            actions=False
        )

        if daily.empty:
            raise Exception("No daily data returned")

        daily = daily[
            ["Open", "High", "Low", "Close", "Volume"]
        ].copy()

        daily.dropna(
            subset=["Open", "High", "Low", "Close"],
            inplace=True
        )

        timeframe_data = create_timeframes(daily)

        for timeframe, raw_data in timeframe_data.items():

            if raw_data.empty:
                print(f"{timeframe}: No data")
                continue

            result = calculate_indicators(raw_data)

            filename = (
                f"{name}_{timeframe}_indicators.csv"
            )

            filepath = os.path.join(
                OUTPUT_DIR,
                filename
            )

            result.to_csv(filepath)

            # Count valid values in selected indicators
            check_columns = [
                "MACD",
                "RSI_14",
                "Stoch_K",
                "ADX_14",
                "EMA_200"
            ]

            valid_counts = {
                col: int(result[col].notna().sum())
                for col in check_columns
            }

            print(
                f"{timeframe}: {len(result)} rows | "
                f"Saved: {filename}"
            )

            print("  Valid indicator rows:", valid_counts)

            if (
                "Volume" in result.columns
                and (result["Volume"].fillna(0) > 0).any()
            ):
                volume_status = "Available"
            else:
                volume_status = "No usable volume"

            summary.append({
                "Instrument": name,
                "Timeframe": timeframe,
                "Rows": len(result),
                "First_Date": result.index.min().date(),
                "Last_Date": result.index.max().date(),
                "Valid_RSI": valid_counts["RSI_14"],
                "Valid_ADX": valid_counts["ADX_14"],
                "Valid_EMA200": valid_counts["EMA_200"],
                "Volume_Status": volume_status,
                "File": filename
            })

    except Exception as e:

        print(f"ERROR processing {name}: {e}")


# ==================================================
# SAVE SUMMARY
# ==================================================

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    os.path.join(OUTPUT_DIR, "indicator_test_summary.csv"),
    index=False
)

print("\n" + "=" * 55)
print("INDICATOR TEST COMPLETE")
print("=" * 55)

print(summary_df.to_string(index=False))

print("\nFiles saved in:", OUTPUT_DIR)
