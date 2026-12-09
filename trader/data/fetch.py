"""Download daily bars from Yahoo Finance into the store, incrementally."""
import time

import pandas as pd
import yfinance as yf

from trader.config import HISTORY_START
from trader.data import store

OVERLAP_DAYS = 10
# If re-downloaded recent closes differ from stored ones by more than this, Yahoo has
# restated history (split/bonus), so the whole series is reloaded.
RESTATE_TOL = 0.005

_FIELDS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]


def _clean(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw[_FIELDS].dropna(subset=["Open", "High", "Low", "Close"]).copy()
    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df["Volume"] = df["Volume"].fillna(0)
    return df.rename(columns={"Adj Close": "AdjClose"})


def download(tickers: list[str], start: str) -> dict[str, pd.DataFrame]:
    """Download one batch. Tickers Yahoo returns nothing for are omitted."""
    raw = None
    for attempt in range(3):
        try:
            raw = yf.download(tickers, start=start, auto_adjust=False, group_by="ticker",
                              threads=True, progress=False)
            break
        except Exception:
            time.sleep(2 * (attempt + 1))
    if raw is None or raw.empty:
        return {}
    out = {}
    for t in tickers:
        if t not in raw.columns.get_level_values(0):
            continue
        df = _clean(raw[t])
        if not df.empty:
            out[t] = df
    return out


def _restated(con, symbol: str, new: pd.DataFrame) -> bool:
    old = store.load_daily(con, symbol)
    both = old["Close"].to_frame("old").join(new["Close"].rename("new"), how="inner")
    if both.empty:
        return False
    return bool(((both["new"] / both["old"] - 1).abs() > RESTATE_TOL).any())


def update(con, items: list[tuple[str, str]], full: bool = False, batch: int = 40, log=print) -> dict:
    """items: [(ticker, market)]. Returns {'ok': [...], 'empty': [...], 'reloaded': [...]}."""
    market = dict(items)
    tickers = list(market)
    last = {} if full else store.last_dates(con, tickers)
    fresh = [t for t in tickers if t not in last]
    incremental = [t for t in tickers if t in last]
    result = {"ok": [], "empty": [], "reloaded": []}

    def run(batch_tickers, start, check_restate):
        got = download(batch_tickers, start)
        redo = []
        for t in batch_tickers:
            df = got.get(t)
            if df is None:
                result["empty"].append(t)
            elif check_restate and _restated(con, t, df):
                redo.append(t)
            else:
                store.upsert_daily(con, t, market[t], df)
                result["ok"].append(t)
        if redo:
            for t, df in download(redo, HISTORY_START).items():
                store.upsert_daily(con, t, market[t], df)
                result["reloaded"].append(t)

    for i in range(0, len(incremental), batch):
        chunk = incremental[i:i + batch]
        start = (min(last[t] for t in chunk) - pd.Timedelta(days=OVERLAP_DAYS)).strftime("%Y-%m-%d")
        run(chunk, start, True)
        log(f"incremental {min(i + batch, len(incremental))}/{len(incremental)}")
    for i in range(0, len(fresh), batch):
        run(fresh[i:i + batch], HISTORY_START, False)
        log(f"full {min(i + batch, len(fresh))}/{len(fresh)}")
    return result
