
import requests
import pandas as pd
from io import StringIO
import os

# ==========================================
# CONFIGURATION
# ==========================================

TEST_DATE = "20-11-2026"

INDEX_NAMES = [
    "NIFTY MIDCAP 150",
    "NIFTY SMALLCAP 250",
    "NIFTY MICROCAP 250",
    "NIFTY FINANCIAL SERVICES",
    "NIFTY CONSUMER DURABLES",
    "NIFTY MEDIA"
]

OUTPUT_DIR = "nse_archive_test"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# DOWNLOAD NSE DAILY INDEX CSV
# ==========================================

date_for_url = TEST_DATE.replace("-", "")

url = (
    "https://archives.nseindia.com/content/indices/"
    f"ind_close_all_{date_for_url}.csv"
)

headers = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/csv,text/plain,*/*",
    "Referer": "https://www.nseindia.com/"
}

print("Testing NSE daily index archive")
print("Date:", TEST_DATE)
print("URL:", url)

try:
    response = requests.get(
        url,
        headers=headers,
        timeout=30
    )

    print("\nHTTP Status:", response.status_code)
    print("Content Type:", response.headers.get("Content-Type"))
    print("Response preview:")
    print(response.text[:500])

    response.raise_for_status()

    data = pd.read_csv(StringIO(response.text))

    print("\nAvailable columns:")
    print(data.columns.tolist())

except Exception as e:
    print("\nDOWNLOAD FAILED:")
    print(str(e))
    raise SystemExit


# ==========================================
# CHECK THE SIX REQUIRED INDICES
# ==========================================

data.columns = [
    str(col).strip().upper()
    for col in data.columns
]

if "INDEX NAME" not in data.columns:
    print("\nUnexpected CSV structure.")
    print("Please share the response preview and columns.")
    raise SystemExit

results = []

for index_name in INDEX_NAMES:

    matched = data[
        data["INDEX NAME"].astype(str).str.strip().str.upper()
        == index_name
    ]

    if not matched.empty:

        filename = (
            index_name.replace(" ", "_") + "_test.csv"
        )

        matched.to_csv(
            os.path.join(OUTPUT_DIR, filename),
            index=False
        )

        print(
            f"\nSUCCESS: {index_name} | "
            f"{len(matched)} row(s)"
        )

        results.append({
            "Index": index_name,
            "Status": "SUCCESS",
            "Rows": len(matched)
        })

    else:

        print(f"\nNOT FOUND: {index_name}")

        results.append({
            "Index": index_name,
            "Status": "NOT FOUND",
            "Rows": 0
        })


# ==========================================
# SAVE SUMMARY
# ==========================================

summary = pd.DataFrame(results)

summary.to_csv(
    os.path.join(OUTPUT_DIR, "archive_test_summary.csv"),
    index=False
)

print("\n================================")
print("NSE ARCHIVE TEST SUMMARY")
print("================================")

print(summary.to_string(index=False))

print("\nSaved in:", OUTPUT_DIR)
