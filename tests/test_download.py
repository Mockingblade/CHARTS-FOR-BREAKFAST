
import yfinance as yf
import pandas as pd
import os
from datetime import datetime

# ----------------------------------
# CONFIGURATION
# ----------------------------------

PERIOD = "2y"

TIMEFRAMES = {
    "1D": "1d",
    "1W": "1wk",
    "1M": "1mo"
}

INSTRUMENTS = {
    "NIFTY50": "^NSEI",
    "GOLDBEES": "GOLDBEES.NS",
    "SILVERBEES": "SILVERBEES.NS",
    "RELIANCE": "RELIANCE.NS",
    "INFOSYS": "INFY.NS",
    "HDFCBANK": "HDFCBANK.NS"
}

OUTPUT_DIR = "downloaded_data"

# ----------------------------------
# CREATE OUTPUT FOLDERS
# ----------------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)

for timeframe in TIMEFRAMES:
    os.makedirs(
        os.path.join(OUTPUT_DIR, timeframe),
        exist_ok=True
    )

# ----------------------------------
# DOWNLOAD DATA
# ----------------------------------

results = []

for name, symbol in INSTRUMENTS.items():

    print(f"\nDownloading {name} ({symbol})")

    for timeframe, interval in TIMEFRAMES.items():

        try:
            ticker = yf.Ticker(symbol)

            df = ticker.history(
                period=PERIOD,
                interval=interval,
                auto_adjust=False,
                actions=False
            )

            if df.empty:
                print(f"  FAILED: {timeframe} - No data")

                results.append({
                    "Instrument": name,
                    "Symbol": symbol,
                    "Timeframe": timeframe,
                    "Status": "FAILED",
                    "Rows": 0
                })

                continue

            # Keep required market data
            columns = [
                "Open",
                "High",
                "Low",
                "Close",
                "Volume"
            ]

            df = df[columns].copy()

            # Save CSV
            filename = f"{name}_{timeframe}.csv"

            filepath = os.path.join(
                OUTPUT_DIR,
                timeframe,
                filename
            )

            df.to_csv(filepath)

            first_date = df.index.min().date()
            last_date = df.index.max().date()

            print(
                f"  SUCCESS: {timeframe} | "
                f"{len(df)} rows | "
                f"{first_date} to {last_date}"
            )

            results.append({
                "Instrument": name,
                "Symbol": symbol,
                "Timeframe": timeframe,
                "Status": "SUCCESS",
                "Rows": len(df),
                "First Date": str(first_date),
                "Last Date": str(last_date)
            })

        except Exception as e:

            print(f"  ERROR: {timeframe} - {e}")

            results.append({
                "Instrument": name,
                "Symbol": symbol,
                "Timeframe": timeframe,
                "Status": "ERROR",
                "Rows": 0,
                "Error": str(e)
            })

# ----------------------------------
# DOWNLOAD SUMMARY
# ----------------------------------

summary = pd.DataFrame(results)

summary.to_csv(
    os.path.join(OUTPUT_DIR, "download_summary.csv"),
    index=False
)

print("\n" + "=" * 50)
print("DOWNLOAD SUMMARY")
print("=" * 50)

print(
    summary.pivot(
        index="Instrument",
        columns="Timeframe",
        values="Status"
    )
)

print("\nAll files saved in:", OUTPUT_DIR)
