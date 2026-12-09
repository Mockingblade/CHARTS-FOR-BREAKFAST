from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "market.duckdb"
UNIVERSE_DIR = DATA_DIR / "universe"
CHART_DIR = DATA_DIR / "charts"

# Earliest date to download; gives 25+ years where available.
HISTORY_START = "2000-01-01"

# Benchmarks stored alongside the stock universes.
BENCHMARKS = {
    "nse": [("^NSEI", "NIFTY 50")],
    "us": [("^GSPC", "S&P 500")],
}
