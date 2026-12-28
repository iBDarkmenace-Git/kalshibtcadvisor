"""Feature engineering. Every value uses only data up to that candle."""
import numpy as np
import pandas as pd

NAMES = {
    "ret1": "Last candle's move", "ret4": "4-candle momentum", "ret16": "16-candle momentum",
    "ret96": "96-candle trend", "rsi": "RSI (14)", "macd": "MACD histogram",
    "boll": "Position in Bollinger Bands", "sma50": "Distance from 50-candle average",
    "volume": "Volume surge", "volratio": "Volatility expanding",
}

def build(df):
    c = df["close"]
    r = np.log(c).diff()
    sigma = r.rolling(96, min_periods=80).std()
    X = pd.DataFrame(index=df.index)
    for n in (1, 4, 16, 96):
        X[f"ret{n}"] = np.log(c / c.shift(n)) / (sigma * np.sqrt(n))
    d = c.diff()
    up, down = d.clip(lower=0).ewm(alpha=1/14).mean(), (-d.clip(upper=0)).ewm(alpha=1/14).mean()
    X["rsi"] = (100 * up / (up + down) - 50) / 20
    macd = c.ewm(span=12).mean() - c.ewm(span=26).mean()
    X["macd"] = (macd - macd.ewm(span=9).mean()) / (c * sigma)
    X["boll"] = (c - c.rolling(20).mean()) / (2 * c.rolling(20).std())
    X["sma50"] = (c / c.rolling(50).mean() - 1) / (sigma * np.sqrt(50))
    lv = np.log1p(df["volume"])
    X["volume"] = (lv - lv.rolling(96).mean()) / lv.rolling(96).std()
    X["volratio"] = np.log(r.rolling(16).std() / sigma)
    return X.replace([np.inf, -np.inf], np.nan).clip(-5, 5), sigma

def volatility(df, h):
    """Expected per-candle volatility over the next h candles.

    Recent moves are weighted most, adjusted for how lively each hour of the day usually is."""
    r = np.log(df["close"]).diff()
    t = df.index.to_numpy()
    gran = t[1] - t[0]
    hour = (t // 3600) % 24
    usual = (r / r.rolling(96, min_periods=80).std()).pow(2).groupby(hour).median()
    usual = usual / usual.mean()                       # variance multiplier by hour (UTC)
    now = usual.reindex(hour).to_numpy()
    level = (r / np.sqrt(now)).ewm(halflife=16, min_periods=80).std()
    later = np.concatenate([t, t[-1] + gran * np.arange(1, h + 1)])
    ahead = pd.Series(usual.reindex((later // 3600) % 24).to_numpy()).rolling(h).mean().shift(-h)
    return level * np.sqrt(ahead.to_numpy()[:len(t)])
