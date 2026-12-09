"""DuckDB storage for daily bars.

Prices are split-adjusted (Yahoo's Open/High/Low/Close) with a separate dividend-adjusted
AdjClose. Zones and indicators use Close (matches TradingView); AdjClose is for returns.
"""
import duckdb
import pandas as pd

from trader.config import DATA_DIR, DB_PATH

_SCHEMA = """
CREATE TABLE IF NOT EXISTS daily (
    symbol VARCHAR, market VARCHAR, date DATE,
    open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, adj_close DOUBLE, volume DOUBLE,
    PRIMARY KEY (symbol, date)
)
"""

_RENAME = {"open": "Open", "high": "High", "low": "Low", "close": "Close",
           "adj_close": "AdjClose", "volume": "Volume"}


def connect(path=DB_PATH, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path), read_only=read_only)
    if not read_only:
        con.execute(_SCHEMA)
    return con


def upsert_daily(con, symbol: str, market: str, df: pd.DataFrame) -> int:
    """Insert or replace bars. df: DatetimeIndex with Open/High/Low/Close/AdjClose/Volume."""
    if df.empty:
        return 0
    d = df.copy()
    d.index.name = "date"
    d = d.reset_index().rename(columns={v: k for k, v in _RENAME.items()})
    d["symbol"], d["market"] = symbol, market
    con.register("_incoming", d)
    try:
        con.execute(
            "INSERT OR REPLACE INTO daily SELECT symbol, market, CAST(date AS DATE), "
            "open, high, low, close, adj_close, volume FROM _incoming"
        )
    finally:
        con.unregister("_incoming")
    return len(d)


def load_daily(con, symbol: str) -> pd.DataFrame:
    df = con.execute(
        "SELECT date, open, high, low, close, adj_close, volume FROM daily "
        "WHERE symbol = ? ORDER BY date", [symbol]
    ).df()
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date").rename(columns=_RENAME)


def last_dates(con, symbols: list[str] | None = None) -> dict[str, pd.Timestamp]:
    rows = con.execute("SELECT symbol, MAX(date) FROM daily GROUP BY symbol").fetchall()
    out = {s: pd.Timestamp(d) for s, d in rows}
    return out if symbols is None else {s: out[s] for s in symbols if s in out}


def list_symbols(con, market: str | None = None) -> list[str]:
    if market:
        rows = con.execute("SELECT DISTINCT symbol FROM daily WHERE market = ? ORDER BY 1", [market])
    else:
        rows = con.execute("SELECT DISTINCT symbol FROM daily ORDER BY 1")
    return [r[0] for r in rows.fetchall()]
