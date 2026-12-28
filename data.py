"""Data ingestion: Coinbase BTC-USD candles cached in SQLite (no API key)."""
import logging, sqlite3, threading, time
from pathlib import Path
import pandas as pd
import requests

API = "https://api.exchange.coinbase.com/products/BTC-USD"
DB = Path(__file__).resolve().parent.parent / "btc.db"
HISTORY_DAYS = {900: 365, 3600: 730}
log = logging.getLogger("btc.data")
lock = threading.Lock()

def _get(path, **params):
    for attempt in range(4):
        try:
            r = requests.get(API + path, params=params, timeout=10)
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            log.warning("fetch failed (%s), retrying", e)
            time.sleep(2 ** attempt)
    raise RuntimeError("Coinbase is unreachable. Check your connection and try again.")

def price():
    return float(_get("/ticker")["price"])

def candles(gran):
    """Return closed candles on a regular time grid. Gaps stay NaN."""
    with lock, sqlite3.connect(DB) as db:
        table = f"c{gran}"
        db.execute(f"CREATE TABLE IF NOT EXISTS {table}(t INTEGER PRIMARY KEY,low REAL,high REAL,open REAL,close REAL,volume REAL)")
        now = int(time.time())
        closed = now - now % gran                      # start of the unfinished candle
        last = db.execute(f"SELECT MAX(t) FROM {table}").fetchone()[0]
        start = last + gran if last else closed - HISTORY_DAYS[gran] * 86400
        while start < closed:
            end = min(start + 299 * gran, closed - gran)
            iso = lambda s: pd.Timestamp(s, unit="s", tz="UTC").isoformat()
            rows = [r for r in _get("/candles", granularity=gran, start=iso(start), end=iso(end)) if r[0] < closed]
            db.executemany(f"INSERT OR REPLACE INTO {table} VALUES(?,?,?,?,?,?)", rows)
            db.commit()
            start = end + gran
            time.sleep(0.15)                           # public rate limit
        df = pd.read_sql(f"SELECT * FROM {table} ORDER BY t", db, index_col="t")
    return df.reindex(range(df.index[0], df.index[-1] + gran, gran))
