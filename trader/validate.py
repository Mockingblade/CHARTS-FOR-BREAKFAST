"""Compare our indicators with a TradingView 'Export chart data' CSV.

Usage:  python -m trader.cli validate path/to/export.csv [--map "TV column=our column" ...]

The export includes OHLC, so our indicators are computed from the exact same bars. Only
columns with unambiguous TradingView names are mapped automatically; for the rest (several
EMAs are all called "EMA" in an export) pass --map, or rename the columns in the CSV.
"""
import pandas as pd

from trader.indicators import add_indicators

AUTO_MAP = {
    "RSI": "RSI_14", "MACD": "MACD", "Signal": "MACD_Signal", "Histogram": "MACD_Histogram",
    "%K": "Stoch_K", "%D": "Stoch_D", "ADX": "ADX_14", "+DI": "Plus_DI", "-DI": "Minus_DI",
    "Basis": "BB_Middle", "Upper": "BB2_Upper", "Lower": "BB2_Lower", "ATR": "ATR_14",
}
WARMUP = 300   # skip early bars: our Wilder/EMA seeds differ from TradingView's until they converge


def load_tv_csv(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    tcol = next(c for c in df.columns if c.lower() in ("time", "date", "datetime"))
    t = df[tcol]
    ts = pd.to_datetime(t, unit="s", utc=True) if pd.api.types.is_numeric_dtype(t) \
        else pd.to_datetime(t, utc=False)
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_localize(None)
    df.index = pd.DatetimeIndex(ts).normalize()
    df.index.name = "date"
    df = df.drop(columns=[tcol]).rename(columns={c: c.capitalize() for c in ("open", "high", "low", "close", "volume")})
    return df


def compare(tv: pd.DataFrame, mapping: dict[str, str], warmup: int = WARMUP) -> pd.DataFrame:
    """Rows: one per mapped column with max/mean absolute difference after warmup."""
    ours = add_indicators(tv[["Open", "High", "Low", "Close"] + (["Volume"] if "Volume" in tv else [])])
    rows = []
    for tv_col, our_col in mapping.items():
        if tv_col not in tv.columns:
            rows.append({"tv_column": tv_col, "ours": our_col, "status": "missing in CSV"})
            continue
        a = pd.to_numeric(tv[tv_col], errors="coerce").iloc[warmup:]
        b = ours[our_col].iloc[warmup:]
        d = (a - b).abs().dropna()
        rows.append({"tv_column": tv_col, "ours": our_col, "bars": len(d),
                     "max_abs_diff": d.max() if len(d) else None,
                     "mean_abs_diff": d.mean() if len(d) else None,
                     "status": "n/a" if d.empty else "OK" if d.max() < 0.05 else "CHECK"})
    return pd.DataFrame(rows)


def parse_map(items: list[str] | None) -> dict[str, str]:
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        out[k.strip()] = v.strip()
    return out


def run(path, extra_map: list[str] | None = None) -> pd.DataFrame:
    tv = load_tv_csv(path)
    mapping = {k: v for k, v in AUTO_MAP.items() if k in tv.columns}
    mapping.update(parse_map(extra_map))
    if not mapping:
        raise SystemExit(f"no known indicator columns found. CSV columns: {list(tv.columns)}")
    if len(tv) <= WARMUP + 50:
        print(f"warning: only {len(tv)} bars; export more history for a meaningful comparison")
    return compare(tv, mapping, warmup=min(WARMUP, max(len(tv) // 2, 0)))
