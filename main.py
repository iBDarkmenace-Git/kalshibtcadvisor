"""API and static UI."""
import logging, time
from datetime import datetime, timezone
from pathlib import Path
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from . import data, kalshi, model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
app = FastAPI(title="BTC target predictor")
UI = Path(__file__).resolve().parent.parent / "static" / "index.html"

def safe(fn, *args):
    try:
        return fn(*args)
    except Exception as e:
        logging.exception("request failed")
        raise HTTPException(503, str(e))

@app.get("/")
def home():
    return FileResponse(UI)

@app.get("/api/price")
def price():
    return {"price": safe(data.price)}

@app.get("/api/live")
def live():
    """Latest 1-minute candles, including the one still forming."""
    rows = safe(lambda: data._get("/candles", granularity=60))
    return [{"time": t, "low": l, "high": h, "open": o, "close": c} for t, l, h, o, c, _ in sorted(rows)]

@app.get("/api/predict")
def predict(window: str = Query(pattern="^(15m|1h|4h|1d|3d|7d)$"), target: float = Query(gt=0), ends_at: float = None, shift: float = 0, average: float = 0):
    return safe(model.predict, window, target, ends_at, shift, average)

@app.get("/api/settle")
def settle(ts: float):
    """Close of the last full minute before ts, or null if it is not available yet."""
    end = int(ts) - int(ts) % 60
    iso = lambda t: datetime.fromtimestamp(t, timezone.utc).isoformat()
    rows = safe(lambda: data._get("/candles", granularity=60, start=iso(end - 60), end=iso(end - 60)))
    hit = [r for r in rows if r[0] == end - 60]
    return {"price": hit[0][4] if hit and time.time() >= end else None}

@app.get("/api/kalshi")
def kalshi_market():
    return safe(kalshi.current)

@app.get("/api/kalshi_result")
def kalshi_result(ticker: str = Query(pattern="^KXBTC15M-[A-Z0-9-]+$")):
    return safe(kalshi.result, ticker)
