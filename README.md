# BTC above/below predictor
cd ~/Downloads/btc
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app    

Open http://127.0.0.1:8000. No API keys. Python 3.9+.

## Layout
- `app/data.py` Coinbase BTC-USD candles, cached in `btc.db`; gaps stay empty
- `app/features.py` momentum, RSI, MACD, Bollinger, moving average, volume, volatility
- `app/model.py` logistic regression, backtest, explanation
- `app/main.py` API; `static/index.html` UI

## How the prediction works
The target is measured in "typical moves": log(target/price) / (volatility x sqrt(window)).
A logistic regression on that distance plus the features is one of three checks.
The headline odds compare that distance with past outcomes, using volatility that weights
recent candles and adjusts for time of day.
15m to 4h windows use 15-minute candles (365 days); 1d to 7d use hourly (2 years).
Models retrain hourly. Delete `btc.db` to re-download.

The backtest trains on the older 70% and scores the newest 30%. Compare accuracy with the
"usual outcome" figure: a far-off target is easy to call without any skill.

Pressing Predict locks the end time; later updates use only the time remaining.
Saved scenarios live in your browser and settle on the 1-minute close at the end time.
This is an experiment, not financial advice.

## Kalshi sync
On by default: target and close time come from the live KXBTC15M market and roll over each
window. Kalshi settles on a 60-second average of the CF Benchmarks BRTI index. This app
estimates that index from Coinbase, so close calls can differ. It places no trades.

## Three-way rule
A call appears only when the indicator model, a Monte Carlo reshuffle of recent moves and
the most similar past moments all land on the same side of 50%. They share the same price
data, so agreement is not independent confirmation.

## Timing
With Kalshi sync on, no prediction shows until 5 minutes into a window. It is then locked.

## Window log
While Kalshi sync is on and the page is open, the call showing 5 to 8 minutes into each window
is recorded and later graded. The browser keeps the last 10.
