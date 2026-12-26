# Trading Signals 📈

Signal processing toolkit for algorithmic trading.

A collection of indicators, filters, and backtest utilities I use in my trading systems.

## Features

- **Indicators:** RSI, EMA, Bollinger Bands, VWAP, MACD, **RVWAP**
- **Filters:** Kalman filter, Butterworth low-pass, noise reduction
- **Backtest:** Event-driven backtesting engine with position management
- **Signals:** Multi-timeframe signal aggregation and scoring

## Quick Start

```python
from signals.indicators import rsi, ema, bollinger_bands
from signals.backtest import BacktestEngine

# Calculate indicators
rsi_values = rsi(closes, period=14)
upper, middle, lower = bollinger_bands(closes, period=20, std_dev=2)

# Run backtest
engine = BacktestEngine(initial_capital=10000)
results = engine.run(strategy=my_strategy, data=ohlcv_data)
print(f"Sharpe: {results.sharpe_ratio:.2f}")
```

## Structure

```
signals/
├── indicators/     # Technical indicators (RSI, EMA, VWAP, RVWAP, ...)
├── filters/        # Signal processing filters
├── backtest/       # Backtesting engine
├── models/         # Prediction models
└── utils/          # Helpers
tools/
├── rvwap_efficiency.py  # CLI: market efficiency analyzer
└── btc_levels.py        # CLI: daily HTF levels (opens, ranges, VWAPs, profile, swings)
```

## RVWAP Market Efficiency

Analyze market efficiency using Realized Volume Weighted Average Price:

```bash
python tools/rvwap_efficiency.py --symbol BTCUSDT --interval 1h --chart --backtest
```

Scores market efficiency 0-100 based on deviation, mean-reversion speed, volume consistency, and z-score stability. Generates signals: `STRONG_LONG`, `WEAK_LONG`, `NEUTRAL`, `WEAK_SHORT`, `STRONG_SHORT`.

## BTC HTF Levels

Computes the higher-timeframe reference levels for "HTF structure -> LTF execution" trading:
daily/weekly/monthly/yearly opens, prior day/week/month highs and lows, weekly and monthly
anchored VWAPs, prior-week volume profile (POC/VAH/VAL, approximated from 1h candles),
200D SMA, confirmed daily swing highs/lows with a structure bias, and a 4h RVWAP read.

```bash
python tools/btc_levels.py --out levels.json
```

Data comes from Binance spot candles via `data-api.binance.vision` (the public market-data
host, reachable where `api.binance.com` is geo-blocked).

## Install

```bash
pip install -r requirements.txt
```

## License

MIT
