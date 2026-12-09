"""Index constituent lists (Nifty 500, S&P 500), cached as CSV under data/universe."""
from io import StringIO

import pandas as pd
import requests

from trader.config import BENCHMARKS, UNIVERSE_DIR

NSE_URL = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"
SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) personal-research-tool"}

COLUMNS = ["ticker", "name", "sector", "market"]


def _fetch_nifty500() -> pd.DataFrame:
    r = requests.get(NSE_URL, headers={**_UA, "Referer": "https://www.nseindia.com/"}, timeout=30)
    r.raise_for_status()
    raw = pd.read_csv(StringIO(r.text))
    return pd.DataFrame({
        "ticker": raw["Symbol"].str.strip() + ".NS",
        "name": raw["Company Name"].str.strip(),
        "sector": raw["Industry"].str.strip(),
        "market": "nse",
    })


def _fetch_sp500() -> pd.DataFrame:
    r = requests.get(SP500_URL, headers=_UA, timeout=30)
    r.raise_for_status()
    raw = pd.read_html(StringIO(r.text))[0]
    return pd.DataFrame({
        # Yahoo writes share classes with a dash (BRK.B -> BRK-B).
        "ticker": raw["Symbol"].str.strip().str.replace(".", "-", regex=False),
        "name": raw["Security"].str.strip(),
        "sector": raw["GICS Sector"].str.strip(),
        "market": "us",
    })


_FETCHERS = {"nse": _fetch_nifty500, "us": _fetch_sp500}


def load_universe(market: str, refresh: bool = False) -> pd.DataFrame:
    """Return ticker/name/sector/market for a market ('nse' or 'us'), benchmarks included."""
    if market not in _FETCHERS:
        raise ValueError(f"unknown market {market!r}; expected one of {list(_FETCHERS)}")
    UNIVERSE_DIR.mkdir(parents=True, exist_ok=True)
    path = UNIVERSE_DIR / f"{market}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path)
    df = _FETCHERS[market]()
    bench = pd.DataFrame(
        [(t, n, "Index", market) for t, n in BENCHMARKS[market]], columns=COLUMNS
    )
    df = pd.concat([bench, df], ignore_index=True).drop_duplicates("ticker")
    df.to_csv(path, index=False)
    return df
