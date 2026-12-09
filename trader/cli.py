"""Command line entry point:  python -m trader.cli <command>

  fetch  [--market nse|us|all] [--limit N] [--full] [--refresh-universe]
  zones  SYMBOL            print zones and Dow trend per timeframe
  chart  SYMBOL [--bars N] write an interactive HTML chart with zones to data/charts
  backtest [--market] [--symbols ...] [--setup pullback|breakout|both]  trades + R statistics
  validate CSV [--map "TV col=our col"]  compare indicators with a TradingView export
"""
import argparse
import sys

import pandas as pd

from trader.config import CHART_DIR
from trader.data import fetch, store, universe
from trader.data.timeframes import all_timeframes
from trader.indicators import add_indicators
from trader.structure.dow import dow_trend
from trader.structure.pivots import find_pivots
from trader.structure.zones import build_zones, nearest

MARKETS = ("nse", "us")


def cmd_fetch(args) -> None:
    markets = MARKETS if args.market == "all" else (args.market,)
    items: list[tuple[str, str]] = []
    for m in markets:
        uni = universe.load_universe(m, refresh=args.refresh_universe)
        tickers = uni["ticker"].tolist()
        items += [(t, m) for t in (tickers[:args.limit] if args.limit else tickers)]
    con = store.connect()
    res = fetch.update(con, items, full=args.full)
    print(f"ok={len(res['ok'])} reloaded={len(res['reloaded'])} empty={len(res['empty'])}")
    if res["empty"]:
        print("no data for:", ", ".join(res["empty"]))


def analyse(symbol: str):
    con = store.connect()
    daily = store.load_daily(con, symbol)
    if daily.empty:
        sys.exit(f"no data for {symbol}; run `fetch` first")
    frames = {tf: add_indicators(df) for tf, df in all_timeframes(daily).items()}
    zones = build_zones(frames)
    return frames, zones


def cmd_zones(args) -> None:
    frames, zones = analyse(args.symbol)
    close = float(frames["1D"]["Close"].iloc[-1])
    print(f"{args.symbol}  last close {close:.2f}  ({frames['1D'].index[-1].date()})")
    for tf, df in frames.items():
        d = dow_trend(find_pivots(df), float(df["Close"].iloc[-1]))
        print(f"  Dow {tf}: {d['trend']}" + (f"  (break {d['break']})" if d["break"] else ""))
    print(f"\n{'kind':<11}{'low':>10}{'high':>10}{'score':>8}{'touch':>6}  tfs / last touch")
    for z in sorted(zones, key=lambda z: -z.mid):
        if z.score < args.min_score:
            continue
        flag = " flipped" if z.flipped else ""
        print(f"{z.kind:<11}{z.low:>10.2f}{z.high:>10.2f}{z.score:>8.2f}{z.touches:>6}  "
              f"{','.join(z.timeframes)} / {z.last_touch.date()}{flag}")
    n = nearest([z for z in zones if z.score >= args.min_score], close)
    print("\nnearest support:", [(round(z.low, 2), round(z.high, 2)) for z in n["support"]])
    print("nearest resistance:", [(round(z.low, 2), round(z.high, 2)) for z in n["resistance"]])


def cmd_chart(args) -> None:
    import plotly.graph_objects as go

    frames, zones = analyse(args.symbol)
    df = frames["1D"].iloc[-args.bars:]
    fig = go.Figure(go.Candlestick(x=df.index, open=df["Open"], high=df["High"], low=df["Low"],
                                   close=df["Close"], name=args.symbol))
    for p, colour in ((50, "#1f77b4"), (200, "#ff7f0e")):
        fig.add_trace(go.Scatter(x=df.index, y=df[f"EMA_{p}"], name=f"EMA {p}",
                                 line=dict(width=1.2, color=colour)))
    palette = {"support": "rgba(46,160,67,0.25)", "resistance": "rgba(218,54,51,0.25)",
               "inside": "rgba(150,150,150,0.30)"}
    lo, hi = df["Low"].min(), df["High"].max()
    for z in zones:
        if z.high < lo * 0.9 or z.low > hi * 1.1 or z.score < args.min_score:
            continue
        fig.add_hrect(y0=z.low, y1=z.high, fillcolor=palette[z.kind], line_width=0,
                      annotation_text=f"{z.score:.1f} {'/'.join(z.timeframes)}",
                      annotation_position="top left", annotation_font_size=10)
    fig.update_layout(title=f"{args.symbol} zones", xaxis_rangeslider_visible=False,
                      height=800, template="plotly_white")
    fig.update_yaxes(range=[lo * 0.95, hi * 1.05])
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    path = CHART_DIR / f"{args.symbol.replace('^', '')}_zones.html"
    fig.write_html(path)
    print("wrote", path)


def _backtest_worker(job):
    symbol, market, setups, cfg_path = job
    from trader.strategy.backtest import run_symbol
    from trader.strategy.config import load_config
    cfg = load_config(cfg_path)
    con = store.connect(read_only=True)
    try:
        return run_symbol(symbol, market, store.load_daily(con, symbol), cfg, setups)
    except Exception as e:   # one bad symbol must not kill a universe run
        return [{"symbol": symbol, "error": repr(e)}]
    finally:
        con.close()


def cmd_backtest(args) -> None:
    from concurrent.futures import ProcessPoolExecutor

    from trader.config import DATA_DIR
    from trader.strategy import stats
    from trader.strategy.config import load_config

    cfg = load_config(args.config)
    setups = ("pullback", "breakout") if args.setup == "both" else (args.setup,)
    con = store.connect(read_only=True)
    jobs = []
    for m in (MARKETS if args.market == "all" else (args.market,)):
        syms = [s for s in store.list_symbols(con, m) if not s.startswith("^")]
        jobs += [(s, m, setups, args.config) for s in (syms[:args.limit] if args.limit else syms)]
    if args.symbols:
        jobs = [(s, "nse" if s.endswith(".NS") else "us", setups, args.config) for s in args.symbols]
    con.close()

    rows, errors = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n, res in enumerate(pool.map(_backtest_worker, jobs, chunksize=2), 1):
            for r in res:
                (errors if "error" in r else rows).append(r)
            if n % 50 == 0:
                print(f"  {n}/{len(jobs)} symbols, {len(rows)} trades", flush=True)
    for e in errors[:10]:
        print("error:", e["symbol"], e["error"])
    if not rows:
        sys.exit("no trades produced")
    trades = pd.DataFrame(rows)
    out = DATA_DIR / "backtests"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.name}.csv"
    trades.to_csv(path, index=False)
    pd.set_option("display.width", 200)
    print(stats.report(trades, cfg.backtest.oos_start).to_string(index=False))
    print(f"\n{len(jobs)} symbols, {len(errors)} errors, trades saved to {path}")


def cmd_validate(args) -> None:
    from trader import validate
    res = validate.run(args.csv, args.map)
    print(res.to_string(index=False))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="trader")
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch")
    f.add_argument("--market", choices=[*MARKETS, "all"], default="all")
    f.add_argument("--limit", type=int, help="only the first N tickers per market (testing)")
    f.add_argument("--full", action="store_true", help="redownload full history")
    f.add_argument("--refresh-universe", action="store_true")
    f.set_defaults(fn=cmd_fetch)

    z = sub.add_parser("zones")
    z.add_argument("symbol")
    z.add_argument("--min-score", type=float, default=1.0)
    z.set_defaults(fn=cmd_zones)

    c = sub.add_parser("chart")
    c.add_argument("symbol")
    c.add_argument("--bars", type=int, default=500)
    c.add_argument("--min-score", type=float, default=1.0)
    c.set_defaults(fn=cmd_chart)

    b = sub.add_parser("backtest", help="run the configured setups over stored history")
    b.add_argument("--market", choices=[*MARKETS, "all"], default="all")
    b.add_argument("--symbols", nargs="*", help="explicit tickers (overrides --market)")
    b.add_argument("--limit", type=int, help="first N symbols per market")
    b.add_argument("--setup", choices=["pullback", "breakout", "both"], default="both")
    b.add_argument("--config", default=None, help="strategy YAML (default config/strategy.yaml)")
    b.add_argument("--workers", type=int, default=4)
    b.add_argument("--name", default="latest", help="output name under data/backtests")
    b.set_defaults(fn=cmd_backtest)

    v = sub.add_parser("validate", help="compare our indicators with a TradingView CSV export")
    v.add_argument("csv")
    v.add_argument("--map", action="append", help='"TV column=our column", repeatable')
    v.set_defaults(fn=cmd_validate)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
