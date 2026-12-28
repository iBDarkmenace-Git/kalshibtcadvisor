"""Kalshi 15-minute BTC market (series KXBTC15M). Public market data, no key.

Kalshi settles on the CF Benchmarks BRTI index, which this app cannot read for free.
We estimate it as Coinbase plus the gap seen in the minute that set the target."""
import time
from datetime import datetime, timezone
import requests
from . import data

API = "https://api.elections.kalshi.com/trade-api/v2/markets"
_gap = {}

def _get(url, **params):
    r = requests.get(url, params=params, timeout=10)
    r.raise_for_status()
    return r.json()

def _ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()

def _offset(ticker, opens, target):
    """Kalshi index minus Coinbase, over the minute before the window opened."""
    if ticker not in _gap:
        start = int(opens) - 60
        iso = datetime.fromtimestamp(start, timezone.utc).isoformat()
        rows = [r for r in data._get("/candles", granularity=60, start=iso, end=iso) if r[0] == start]
        if not rows:
            return 0.0
        _gap[ticker] = target - sum(rows[0][1:5]) / 4
    return _gap[ticker]

def current():
    live = [m for m in _get(API, series_ticker="KXBTC15M", status="open")["markets"]
            if _ts(m["close_time"]) > time.time()]
    if not live:
        raise RuntimeError("Kalshi has no open 15-minute BTC market right now.")
    m = min(live, key=lambda m: _ts(m["close_time"]))
    if not m.get("floor_strike"):
        raise RuntimeError("Waiting for Kalshi to publish the target price.")
    target = float(m["floor_strike"])
    return {"ticker": m["ticker"], "target": target, "ends_at": _ts(m["close_time"]),
            "shift": _offset(m["ticker"], _ts(m["open_time"]), target),
            "yes_bid": float(m.get("yes_bid_dollars") or 0), "yes_ask": float(m.get("yes_ask_dollars") or 0)}

def result(ticker):
    m = _get(f"{API}/{ticker}")["market"]
    return {"result": m.get("result") or None,
            "value": float(m["expiration_value"]) if m.get("expiration_value") else None}
