"""A rough, automatic Elliott Wave reading.

Elliott Wave is normally read by eye and analysts often disagree on the count, so this
is an approximation: it finds the major swing points (a "zigzag"), checks the textbook
rules (wave 2 never goes below the start of wave 1, wave 4 doesn't overlap wave 1,
wave 3 goes beyond wave 1) and Fibonacci retracement levels, and gives a best guess
with a confidence. Treat it as one opinion among several, not a forecast.
"""
from __future__ import annotations

import numpy as np

FIBS = (0.382, 0.5, 0.618)


def zigzag(prices: np.ndarray, threshold: float) -> list[tuple[int, float, str]]:
    """Swing points where price reversed by at least `threshold` (e.g. 0.08 = 8%)."""
    if len(prices) < 3:
        return []
    pivots = []
    trend = 0  # 1 = up, -1 = down, 0 = unknown
    ext_i, ext_p = 0, prices[0]
    start_i, start_p = 0, prices[0]
    for i, p in enumerate(prices[1:], start=1):
        if trend == 0:
            if p >= start_p * (1 + threshold):
                pivots.append((start_i, start_p, "L"))
                trend, ext_i, ext_p = 1, i, p
            elif p <= start_p * (1 - threshold):
                pivots.append((start_i, start_p, "H"))
                trend, ext_i, ext_p = -1, i, p
        elif trend == 1:
            if p > ext_p:
                ext_i, ext_p = i, p
            elif p <= ext_p * (1 - threshold):
                pivots.append((ext_i, ext_p, "H"))
                trend, ext_i, ext_p = -1, i, p
        else:
            if p < ext_p:
                ext_i, ext_p = i, p
            elif p >= ext_p * (1 + threshold):
                pivots.append((ext_i, ext_p, "L"))
                trend, ext_i, ext_p = 1, i, p
    return pivots


def _fib_fit(r: float) -> float:
    """1.0 when a retracement sits right on a Fibonacci level, falling to 0."""
    return float(max(0.0, 1 - min(abs(r - f) for f in FIBS) / 0.15))


def read_waves(prices: np.ndarray) -> dict:
    """Best-guess wave position for one share. Score 0-100 (higher = better set-up to buy)."""
    neutral = {"score": 50.0, "wave": "Unclear", "direction": "sideways", "confidence": 0.0}
    prices = np.asarray(prices, dtype=float)
    prices = prices[np.isfinite(prices)][-260:]
    if len(prices) < 80:
        return neutral

    daily = np.std(np.diff(np.log(prices[-120:])))
    threshold = float(np.clip(1.5 * daily * np.sqrt(20), 0.05, 0.20))
    piv = zigzag(prices, threshold)
    if len(piv) < 3:
        return neutral
    cur = prices[-1]
    v = [p for _, p, _ in piv]
    last_type = piv[-1][2]

    if last_type == "L":
        # Price has been rising from the latest low.
        if len(piv) >= 5 and piv[-5][2] == "L":
            l0, h1, l2, h3, l4 = v[-5:]
            if l2 > l0 and h3 > h1 and l4 > h1:
                conf = 0.4 + 0.4 * _fib_fit((h3 - l4) / (h3 - l2))
                return {"score": 58.0, "wave": "Wave 5 up (late stage)", "direction": "up", "confidence": round(conf, 2)}
        l0, h1, l2 = v[-3:]
        if l2 > l0:
            r = (h1 - l2) / (h1 - l0)
            conf = 0.3 + 0.6 * _fib_fit(r)
            if 0.3 <= r <= 0.8:
                if cur > h1:
                    return {"score": 85.0, "wave": "Wave 3 up", "direction": "up", "confidence": round(conf, 2)}
                return {"score": 72.0, "wave": "Early wave 3 up", "direction": "up", "confidence": round(conf * 0.8, 2)}
            return {"score": 60.0, "wave": "Rising, count unclear", "direction": "up", "confidence": 0.2}
        return {"score": 40.0, "wave": "Bounce in a downtrend", "direction": "down", "confidence": 0.4}

    # Latest swing point is a high: price has been falling since.
    if len(piv) >= 6 and piv[-6][2] == "L":
        l0, h1, l2, h3, l4, h5 = v[-6:]
        if l2 > l0 and h3 > h1 and l4 > h1 and h5 > h3:
            return {"score": 30.0, "wave": "Correction after 5 waves up (wave A)", "direction": "down", "confidence": 0.6}
    if len(piv) >= 4 and piv[-4][2] == "L":
        l0, h1, l2, h3 = v[-4:]
        if l2 > l0 and h3 > h1:
            r = (h3 - cur) / (h3 - l2)
            if cur > h1 and r <= 0.62:
                conf = 0.3 + 0.5 * _fib_fit(r) if r >= 0.3 else 0.3
                bonus = 5.0 * _fib_fit(r)
                return {"score": 60.0 + bonus, "wave": "Wave 4 pullback in uptrend", "direction": "up", "confidence": round(conf, 2)}
            return {"score": 40.0, "wave": "Uptrend broken (overlap)", "direction": "sideways", "confidence": 0.4}
        if h3 < h1:
            return {"score": 25.0, "wave": "Falling wave in downtrend", "direction": "down", "confidence": 0.5}
    return {"score": 45.0, "wave": "Pullback, count unclear", "direction": "sideways", "confidence": 0.2}
