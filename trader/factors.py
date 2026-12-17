"""The six-factor score (0-100) for every share.

All indicators only look backwards in time, so a score for a given day uses nothing
that was unknown at that day's close.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import MarketData
from .elliott import read_waves

FACTORS = ["trend", "momentum", "elliott", "relative_strength", "value", "volatility"]


def _rsi(adj: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    delta = adj.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def indicators(md: MarketData) -> dict[str, pd.DataFrame]:
    adj = md.adj.ffill(limit=3)
    sma50 = adj.rolling(50, min_periods=40).mean()
    sma200 = adj.rolling(200, min_periods=150).mean()
    ema12 = adj.ewm(span=12, adjust=False).mean()
    ema26 = adj.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    hist = macd - macd.ewm(span=9, adjust=False).mean()
    rets = adj.pct_change(fill_method=None)
    idx = md.index.ffill()
    return {
        "adj": adj,
        "sma50": sma50,
        "sma200": sma200,
        "sma50_slope": sma50 / sma50.shift(20) - 1,
        "rsi": _rsi(adj),
        "macd_hist": hist,
        "macd_hist_prev": hist.shift(5),
        "r5": adj / adj.shift(5) - 1,
        "r10": adj / adj.shift(10) - 1,
        "r20": adj / adj.shift(20) - 1,
        "r63": adj / adj.shift(63) - 1,
        "r126": adj / adj.shift(126) - 1,
        "idx_r63": (idx / idx.shift(63) - 1).to_frame("v"),
        "idx_r126": (idx / idx.shift(126) - 1).to_frame("v"),
        "vol60": rets.rolling(60, min_periods=40).std() * np.sqrt(252),
    }


def _pct_rank(s: pd.Series, missing: float = 50.0) -> pd.Series:
    """Rank across shares, 0 (worst) to 100 (best); missing values sit in the middle."""
    return (s.rank(pct=True) * 100).fillna(missing)


def _rsi_score(r: float) -> float:
    if r < 30:
        return 45.0           # oversold: may bounce, but it is weak
    if r < 50:
        return 35 + (r - 30)  # 35..55
    if r <= 70:
        return 60 + 1.5 * (r - 50)  # 60..90, the healthy zone
    if r <= 80:
        return 70.0           # getting stretched
    return 45.0               # overbought


def score_day(md: MarketData, ind: dict, date, symbols: list[str],
              fundamentals: dict, weights: dict, use_fundamentals: bool = True) -> pd.DataFrame:
    d = pd.Timestamp(date)
    row = lambda k: ind[k].loc[d].reindex(symbols)  # noqa: E731
    price = row("adj")

    # Trend: four simple checks, 25 points each.
    parts = pd.DataFrame({
        "a": price > row("sma50"),
        "b": price > row("sma200"),
        "c": row("sma50") > row("sma200"),
        "d": row("sma50_slope") > 0,
    }).astype(float)
    have = pd.DataFrame({
        "a": row("sma50").notna(), "b": row("sma200").notna(),
        "c": row("sma200").notna(), "d": row("sma50_slope").notna(),
    }).astype(float)
    trend = (parts * have).sum(axis=1) / have.sum(axis=1).replace(0, np.nan) * 100
    trend = trend.fillna(50)

    # Momentum: RSI zone, MACD direction and whether MACD is improving.
    rsi = row("rsi")
    hist, hist_prev = row("macd_hist"), row("macd_hist_prev")
    momentum = (0.5 * rsi.map(_rsi_score)
                + 25 * (hist > 0).astype(float)
                + 25 * (hist > hist_prev).astype(float))

    # Relative strength against the FTSE 100 over ~3 and ~6 months.
    ir63 = ind["idx_r63"]["v"].get(d, np.nan)
    ir126 = ind["idx_r126"]["v"].get(d, np.nan)
    rel63, rel126 = row("r63") - ir63, row("r126") - ir126
    relative = (_pct_rank(rel63) + _pct_rank(rel126)) / 2

    # Value and income: cheap earnings and good dividends score higher.
    if use_fundamentals and fundamentals:
        pe = pd.Series({s: fundamentals.get(s, {}).get("pe") for s in symbols}, dtype=float)
        dy = pd.Series({s: fundamentals.get(s, {}).get("div_yield") for s in symbols}, dtype=float)
        ey = 1 / pe  # earnings yield; loss-makers come out negative and rank low
        value = (_pct_rank(ey) + _pct_rank(dy)) / 2
    else:
        value = pd.Series(50.0, index=symbols)

    # Volatility: calmer shares score higher.
    volatility = 100 - _pct_rank(row("vol60"))

    # Elliott Wave reading.
    adj_hist = ind["adj"].loc[:d]
    waves = {s: read_waves(adj_hist[s].dropna().values) for s in symbols}
    elliott = pd.Series({s: w["score"] for s, w in waves.items()})

    out = pd.DataFrame({
        "trend": trend, "momentum": momentum, "elliott": elliott,
        "relative_strength": relative, "value": value, "volatility": volatility,
    }).reindex(symbols)
    # Recent rises (used by the "biggest movers" portfolio): % change and its rank 0-100.
    for k in (5, 10, 20):
        rise = row(f"r{k}")
        out[f"rise{k}"] = (rise * 100).round(2)
        out[f"mv{k}"] = _pct_rank(rise).round(1)
    total = sum(out[k] * w for k, w in weights.items()) / sum(weights.values())
    out["score"] = total.round(1)
    for f in FACTORS:
        out[f] = out[f].round(1)
    out["rsi"] = rsi.round(1)
    out["wave"] = pd.Series({s: w["wave"] for s, w in waves.items()})
    out["wave_dir"] = pd.Series({s: w["direction"] for s, w in waves.items()})
    out["wave_conf"] = pd.Series({s: w["confidence"] for s, w in waves.items()})
    out["rank"] = out["score"].rank(ascending=False, method="first").astype(int)
    return out.sort_values("score", ascending=False)


def mover_reason(row: pd.Series) -> str:
    def p(k):
        v = row.get(f"rise{k}")
        return "n/a" if v is None or pd.isna(v) else f"{v:+.1f}%"
    return f"up {p(5)} in 5 days, {p(10)} in 10, {p(20)} in 20"


def reason(row: pd.Series) -> str:
    """Short plain-English reason for a score."""
    bits = []
    best = sorted(FACTORS, key=lambda f: row[f], reverse=True)
    names = {"trend": "strong trend", "momentum": "good momentum", "elliott": row["wave"],
             "relative_strength": "beating the FTSE", "value": "good value/dividend",
             "volatility": "steady price"}
    for f in best[:2]:
        if row[f] >= 60:
            bits.append(names[f])
    return f"score {row['score']:.0f}" + (": " + ", ".join(bits) if bits else "")
