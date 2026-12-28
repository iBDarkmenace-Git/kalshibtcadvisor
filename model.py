"""Model: logistic regression for P(price ends above target).

The target is expressed as z = log(target/price) / (volatility * sqrt(horizon)),
so one model per window handles any target price."""
import logging, time
from math import ceil
from statistics import NormalDist
import numpy as np
from sklearn.linear_model import LogisticRegression
from . import data, features

log = logging.getLogger("btc.model")
WINDOWS = {"15m": (900, 1), "1h": (900, 4), "4h": (900, 16),
           "1d": (3600, 24), "3d": (3600, 72), "7d": (3600, 168)}
RETRAIN_SECONDS = 3600
_cache = {}

def _fit(X, outcome):
    """Train on random target distances so the model learns all of them."""
    z = np.random.default_rng(0).uniform(-3, 3, (len(X), 4))
    A = np.vstack([np.column_stack([X, z[:, i]]) for i in range(4)])
    y = np.concatenate([outcome > z[:, i] for i in range(4)])
    return LogisticRegression(C=0.01, max_iter=1000).fit(A, y)

def _nearest(library, row, k=300):
    """Indexes of the past moments whose indicators looked most like this one."""
    return np.argpartition(((library - row) ** 2).sum(axis=1), k)[:k]

def _simulate(close, sigma, k, z, runs=20000):
    """Monte Carlo: build k-candle paths by reshuffling the last 500 real moves."""
    moves = (np.log(close).diff() / sigma).dropna().to_numpy()[-500:]
    rng = np.random.default_rng(0)                     # same data gives the same answer
    total = sum(rng.choice(moves, runs) for _ in range(k))
    return float((total / np.sqrt(k) > z).mean())

def _consensus_test(m, z, k):
    """How the all-three-agree rule did on unseen past windows."""
    A = np.column_stack([m["X"][m["pick"]], np.full(len(m["pick"]), z)])
    a = m["test_model"].predict_proba(A)[:, 1]
    b = (m["train_o"][m["near"]] > z).mean(axis=1)
    c = np.array([NormalDist().cdf((np.sqrt(k) * u - z) / s) for u, s in zip(m["mu"], m["sd"])])
    up = (a > .5) & (b > .5) & (c > .5)
    agree = up | ((a < .5) & (b < .5) & (c < .5))
    y = m["o"][m["pick"]] > z
    naive = (m["train_o"] > z).mean() > .5
    return {"agree_rate": agree.mean(),
            "agree_accuracy": (up[agree] == y[agree]).mean() if agree.any() else None,
            "agree_naive": (y[agree] == naive).mean() if agree.any() else None}

def _train(window, X, sigma, close, h):
    hit = _cache.get(window)
    if hit and time.time() - hit["at"] < RETRAIN_SECONDS:
        return hit
    out = np.log(close.shift(-h) / close) / (sigma * np.sqrt(h))
    ok = X.notna().all(axis=1) & out.notna()
    A, o, s = X[ok].to_numpy(), out[ok].to_numpy(), sigma[ok].to_numpy()
    cut = int(len(A) * 0.7)
    _cache[window] = m = {
        "at": time.time(),
        "model": _fit(A, o),                                 # live model: all data
        "test_model": _fit(A[:cut - h], o[:cut - h]),        # backtest: past only
        "train_o": o[:cut - h], "X": A[cut:], "o": o[cut:], "s": s[cut:],
    }
    # past-only neighbours for a sample of unseen windows (used to test the three-way rule)
    pick = np.arange(0, len(A) - cut, max(1, (len(A) - cut) // 400))
    lib = A[:cut - h]
    std = np.log(close).diff() / sigma
    m.update(pick=pick, all_X=A, all_o=o,
             near=np.array([_nearest(lib, row) for row in m["X"][pick]]),
             mu=std.rolling(500, min_periods=80).mean()[ok].to_numpy()[cut:][pick],
             sd=std.rolling(500, min_periods=80).std()[ok].to_numpy()[cut:][pick])
    log.info("trained %s on %d rows", window, len(A))
    return m

def _backtest(m, z, sigma_now, h):
    """Score unseen windows with the same target distance."""
    A = np.column_stack([m["X"], np.full(len(m["X"]), z)])
    p = m["test_model"].predict_proba(A)[:, 1]
    y = m["o"] > z
    right = (p > 0.5) == y
    naive = (m["train_o"] > z).mean() > 0.5            # always guess the usual outcome
    edges = np.quantile(m["s"], [1/3, 2/3])
    same = np.digitize(m["s"], edges) == np.digitize(sigma_now, edges)
    return {"accuracy": right.mean(), "naive": (y == naive).mean(),
            "regime_accuracy": right[same].mean() if same.any() else None,
            "brier": ((p - y) ** 2).mean(), "independent_windows": len(y) // h}

def predict(window, target, ends_at=None, shift=0.0, average=0.0):
    gran, h = WINDOWS[window]
    df = data.candles(gran)
    X, _ = features.build(df)
    sigma = features.volatility(df, h)
    now = data.price() + shift
    x, s = X.iloc[-1].to_numpy(), sigma.iloc[-1]
    if np.isnan(x).any() or not s > 0:
        raise RuntimeError("Recent candles have gaps. Try again after more data arrives.")
    m = _train(window, X, sigma, df["close"], h)
    ends_at = ends_at or time.time() + gran * h
    left = ends_at - time.time()
    if left <= 0:
        raise RuntimeError("This window has ended. Press Predict to start a new one.")
    frac = min(max(left - average, 5) / (gran * h), 1.0)                 # share of the window remaining
    k = max(1, ceil(h * frac))
    s = features.volatility(df, k).iloc[-1]            # volatility for the time left
    z = float(np.log(target / now) / (s * np.sqrt(h * frac)))
    x = x * np.sqrt(frac)                              # less time, less room for momentum
    p = float(m["model"].predict_proba([np.append(x, z)])[0, 1])
    votes = {"Indicator model": p,
             "Monte Carlo": _simulate(df["close"], sigma, k, z),
             "Similar past moments": float((m["all_o"][_nearest(m["all_X"], x / np.sqrt(frac))] > z).mean())}
    call = "UP" if all(v > .5 for v in votes.values()) else "DOWN" if all(v < .5 for v in votes.values()) else None
    # headline odds: distance measured against volatility (best in testing on real data)
    p = min(max(float((m["all_o"] > z).mean()), 0.01), 0.99)
    if call and (call == "UP") != (p > 0.5):
        call = None
    pull = m["model"].coef_[0][:-1] * x                # each feature's log-odds push
    top = np.argsort(-np.abs(pull))[:4]
    rank = float((sigma.dropna() < s).mean())
    return {
        "price": now, "target": target, "p_above": p, "call": call, "votes": votes,
        "confidence": max(p, 1 - p),
        "distance": target / now - 1, "typical_move": float(s * np.sqrt(h * frac)),
        "regime": "calm" if rank < 1/3 else "normal" if rank < 2/3 else "turbulent",
        "drivers": [{"name": features.NAMES[X.columns[i]], "push": float(pull[i])} for i in top],
        "backtest": {k: None if v is None else float(v) for k, v in {**_backtest(m, z, s, h), **_consensus_test(m, z, k)}.items()},
        "ends_at": ends_at,
    }
