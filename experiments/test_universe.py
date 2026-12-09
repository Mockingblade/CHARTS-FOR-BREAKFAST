
import yfinance as yf
import pandas as pd
import os
import time

# ==========================================
# CONFIGURATION
# ==========================================

PERIOD = "2y"

TIMEFRAMES = {
    "1D": "1d",
    "1W": "1wk",
    "1M": "1mo"
}

OUTPUT_DIR = "universe_test_data"

# ==========================================
# INSTRUMENTS TO TEST
#
# For indices, candidates are possible Yahoo
# Finance symbols. The script tests them.
# ==========================================

INSTRUMENTS = {

    # ---- BROAD MARKET INDICES ----

    "NIFTY500": {
        "type": "Broad Index",
        "symbols": ["^CRSLDX"]
    },

    "MIDCAP150": {
        "type": "Broad Index",
        "symbols": ["^NSEMDCP150"]
    },

    "SMALLCAP250": {
        "type": "Broad Index",
        "symbols": ["^NSESMCP250"]
    },

    "MICROCAP250": {
        "type": "Broad Index",
        "symbols": ["^NSEMCAP250"]
    },

    # ---- SECTOR INDICES ----

    "NIFTY_AUTO": {
        "type": "Sector Index",
        "symbols": ["^CNXAUTO"]
    },

    "NIFTY_BANK": {
        "type": "Sector Index",
        "symbols": ["^NSEBANK"]
    },

    "NIFTY_FINANCIAL": {
        "type": "Sector Index",
        "symbols": ["^CNXFINANCE"]
    },

    "NIFTY_FMCG": {
        "type": "Sector Index",
        "symbols": ["^CNXFMCG"]
    },

    "NIFTY_IT": {
        "type": "Sector Index",
        "symbols": ["^CNXIT"]
    },

    "NIFTY_MEDIA": {
        "type": "Sector Index",
        "symbols": ["^CNXMEDIA"]
    },

    "NIFTY_METAL": {
        "type": "Sector Index",
        "symbols": ["^CNXMETAL"]
    },

    "NIFTY_PHARMA": {
        "type": "Sector Index",
        "symbols": ["^CNXPHARMA"]
    },

    "NIFTY_PSU_BANK": {
        "type": "Sector Index",
        "symbols": ["^CNXPSUBANK"]
    },

    "NIFTY_REALTY": {
        "type": "Sector Index",
        "symbols": ["^CNXREALTY"]
    },

    "NIFTY_CONSUMER_DURABLES": {
        "type": "Sector Index",
        "symbols": ["^CNXCONSUMER"]
    },

    "NIFTY_OIL_GAS": {
        "type": "Sector Index",
        "symbols": ["^CNXENERGY"]
    },

    # ---- SAMPLE INDIVIDUAL STOCKS ----

    "RELIANCE": {
        "type": "Stock",
        "symbols": ["RELIANCE.NS"]
    },

    "ONGC": {
        "type": "Stock",
        "symbols": ["ONGC.NS"]
    },

    "IOC": {
        "type": "Stock",
        "symbols": ["IOC.NS"]
    },

    "HDFCBANK": {
        "type": "Stock",
        "symbols": ["HDFCBANK.NS"]
    },

    "ICICIBANK": {
        "type": "Stock",
        "symbols": ["ICICIBANK.NS"]
    },

    "SBIN": {
        "type": "Stock",
        "symbols": ["SBIN.NS"]
    },

    "BAJFINANCE": {
        "type": "Stock",
        "symbols": ["BAJFINANCE.NS"]
    },

    "INFOSYS": {
        "type": "Stock",
        "symbols": ["INFY.NS"]
    },

    "TCS": {
        "type": "Stock",
        "symbols": ["TCS.NS"]
    },

    "HCLTECH": {
        "type": "Stock",
        "symbols": ["HCLTECH.NS"]
    },

    "BHARTIARTL": {
        "type": "Stock",
        "symbols": ["BHARTIARTL.NS"]
    },

    "ITC": {
        "type": "Stock",
        "symbols": ["ITC.NS"]
    },

    "HINDUNILVR": {
        "type": "Stock",
        "symbols": ["HINDUNILVR.NS"]
    },

    "MARUTI": {
        "type": "Stock",
        "symbols": ["MARUTI.NS"]
    },

    "TATAMOTORS": {
        "type": "Stock",
        "symbols": ["TMPV.NS", "TATAMOTORS.NS"]
    },

    "SUNPHARMA": {
        "type": "Stock",
        "symbols": ["SUNPHARMA.NS"]
    },

    "CIPLA": {
        "type": "Stock",
        "symbols": ["CIPLA.NS"]
    },

    "TATASTEEL": {
        "type": "Stock",
        "symbols": ["TATASTEEL.NS"]
    },

    "JSWSTEEL": {
        "type": "Stock",
        "symbols": ["JSWSTEEL.NS"]
    },

    "ULTRACEMCO": {
        "type": "Stock",
        "symbols": ["ULTRACEMCO.NS"]
    },

    "DLF": {
        "type": "Stock",
        "symbols": ["DLF.NS"]
    }
}


# ==========================================
# DOWNLOAD AND TEST
# ==========================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

results = []

for name, details in INSTRUMENTS.items():

    print(f"\nTesting {name} ({details['type']})")

    for timeframe, interval in TIMEFRAMES.items():

        success = False
        selected_symbol = None
        error_message = ""

        # Try candidate symbols until one works
        for symbol in details["symbols"]:

            try:
                data = yf.Ticker(symbol).history(
                    period=PERIOD,
                    interval=interval,
                    auto_adjust=False,
                    actions=False
                )

                if data.empty:
                    error_message = "No data returned"
                    continue

                required_columns = [
                    "Open", "High", "Low", "Close", "Volume"
                ]

                missing = [
                    col for col in required_columns
                    if col not in data.columns
                ]

                if missing:
                    error_message = f"Missing columns: {missing}"
                    continue

                data = data[required_columns].copy()
                data.dropna(subset=["Open", "High", "Low", "Close"],
                            inplace=True)

                if data.empty:
                    error_message = "No valid OHLC rows"
                    continue

                # Save successful download
                filename = f"{name}_{timeframe}.csv"
                filepath = os.path.join(OUTPUT_DIR, filename)

                data.to_csv(filepath)

                success = True
                selected_symbol = symbol

                print(
                    f"  SUCCESS: {timeframe} | "
                    f"{symbol} | {len(data)} rows | "
                    f"{data.index.min().date()} to "
                    f"{data.index.max().date()}"
                )

                break

            except Exception as e:
                error_message = str(e)[:200]

        if success:
            results.append({
                "Instrument": name,
                "Type": details["type"],
                "Timeframe": timeframe,
                "Symbol": selected_symbol,
                "Status": "SUCCESS",
                "Rows": len(data),
                "First_Date": data.index.min().date(),
                "Last_Date": data.index.max().date(),
                "Error": ""
            })

        else:
            print(f"  FAILED: {timeframe} | {error_message}")

            results.append({
                "Instrument": name,
                "Type": details["type"],
                "Timeframe": timeframe,
                "Symbol": "",
                "Status": "FAILED",
                "Rows": 0,
                "First_Date": "",
                "Last_Date": "",
                "Error": error_message
            })

        time.sleep(0.3)


# ==========================================
# SAVE SUMMARY
# ==========================================

summary = pd.DataFrame(results)

summary.to_csv(
    os.path.join(OUTPUT_DIR, "universe_test_summary.csv"),
    index=False
)

print("\n" + "=" * 60)
print("UNIVERSE TEST SUMMARY")
print("=" * 60)

pivot = summary.pivot_table(
    index="Instrument",
    columns="Timeframe",
    values="Status",
    aggfunc="first"
)

print(pivot.to_string())

print("\nTotal successful downloads:",
      (summary["Status"] == "SUCCESS").sum())

print("Total failed downloads:",
      (summary["Status"] == "FAILED").sum())

print(f"\nAll files saved in: {OUTPUT_DIR}")
