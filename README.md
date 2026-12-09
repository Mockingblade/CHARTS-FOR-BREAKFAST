# Trading research app

Personal tool for Nifty 500 + S&P 500: support/resistance zones, multi-timeframe confluence,
backtesting, email alerts and a trade journal. Research only, not financial advice.

## Status

- [x] Phase 0: package layout, requirements, experiments moved to `experiments/`
- [x] Phase 1: daily data in DuckDB (25+ years, ~1,000 symbols), indicators, 1W/1M resampling
- [ ] Phase 1: validate indicators against a TradingView export (`validate` command, waiting on an export)
- [x] Phase 2: swing pivots, Dow trend, S/R zones (log-price clustering, multi-timeframe merge)
- [x] Phase 3 (draft rules): YAML strategy config, point-in-time multi-timeframe features, pullback + breakout setups, backtester. Thresholds are placeholders until your own rules replace them
- [ ] Phase 4: scanner and email alerts
- [ ] Phase 5: Streamlit journal and open-trade monitor

## Usage (from the repo root, using the venv)

```
venv\Scripts\python -m trader.cli fetch --market all     # incremental after the first run
venv\Scripts\python -m trader.cli zones RELIANCE.NS      # Dow trend + zones per symbol
venv\Scripts\python -m trader.cli chart AAPL             # data\charts\AAPL_zones.html
venv\Scripts\python -m trader.cli backtest --market all      # R-multiple stats, in/out-of-sample split
venv\Scripts\python -m trader.cli validate tv_export.csv # compare indicators with TradingView
venv\Scripts\python -m pytest
```

Prices are Yahoo's split-adjusted OHLC plus a separate dividend-adjusted `AdjClose`.
If recent re-downloads disagree with stored closes (a split/bonus restated history), the
symbol's full history is reloaded automatically.

## Layout

```
trader/data/        universe lists, DuckDB store, Yahoo fetch, 1W/1M resampling
trader/indicators.py
trader/structure/   pivots.py, dow.py, zones.py
trader/strategy/    config (config/strategy.yaml), features, signals, backtest, stats
trader/validate.py  TradingView comparison
tests/              pytest (no network)
experiments/        original exploratory scripts and their outputs
```

Known data caveat: a few dozen very old bars for illiquid NSE names have inconsistent
OHLC from Yahoo; backtests should skip symbols/bars failing a sanity check.
Survivorship bias: universes are today's constituents.
