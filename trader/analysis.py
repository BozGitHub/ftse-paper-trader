"""Did high scores lead to gains? Checks scores against what prices did 5 and 20
trading days later. Only scores old enough to have a result are counted."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .factors import FACTORS

BANDS = [(0, 45, "Under 45"), (45, 55, "45-55"), (55, 65, "55-65"), (65, 75, "65-75"), (75, 101, "75+")]
HORIZONS = (5, 20)


def forward_returns(scores: pd.DataFrame, close: pd.DataFrame, index: pd.Series) -> pd.DataFrame:
    """Add fwd_5 / fwd_20 returns (and the same vs the FTSE) to each score row."""
    if scores.empty:
        return scores
    days = index.dropna().index
    pos = {d: i for i, d in enumerate(days)}
    out = scores.copy()
    out["date"] = pd.to_datetime(out["date"])
    for h in HORIZONS:
        fut_dates = {d: (days[pos[d] + h] if d in pos and pos[d] + h < len(days) else pd.NaT) for d in out["date"].unique()}
        fd = out["date"].map(fut_dates)
        start = [close.at[d, s] if s in close.columns and d in close.index else np.nan for d, s in zip(out["date"], out["symbol"])]
        end = [close.at[f, s] if pd.notna(f) and s in close.columns else np.nan for f, s in zip(fd, out["symbol"])]
        out[f"fwd_{h}"] = np.array(end, dtype=float) / np.array(start, dtype=float) - 1
        idx_ret = fd.map(lambda f: index.get(f, np.nan) if pd.notna(f) else np.nan) / out["date"].map(index) - 1
        out[f"xs_{h}"] = out[f"fwd_{h}"] - idx_ret.values
    return out


def summarise(scored: pd.DataFrame) -> dict:
    result = {"bands": [], "factors": [], "matured": {}}
    if scored.empty or "fwd_5" not in scored:
        return result
    for h in HORIZONS:
        m = scored.dropna(subset=[f"fwd_{h}"])
        result["matured"][str(h)] = {"rows": int(len(m)), "days": int(m["date"].nunique())}
        for lo, hi, label in BANDS:
            b = m[(m["score"] >= lo) & (m["score"] < hi)]
            result["bands"].append({
                "horizon": h, "band": label, "n": int(len(b)),
                "avg_return_pct": round(float(b[f"fwd_{h}"].mean() * 100), 2) if len(b) else None,
                "vs_ftse_pct": round(float(b[f"xs_{h}"].mean() * 100), 2) if len(b) else None,
                "hit_rate_pct": round(float((b[f"fwd_{h}"] > 0).mean() * 100), 1) if len(b) else None,
                "small_sample": bool(len(b) < 30),
            })
        for f in FACTORS + ["score"]:
            ics = []
            for _, g in m.groupby("date"):
                if len(g) >= 20 and g[f].nunique() > 1:
                    ics.append(g[f].rank().corr(g[f"fwd_{h}"].rank()))
            ics = [x for x in ics if np.isfinite(x)]
            result["factors"].append({
                "horizon": h, "factor": f, "days": len(ics),
                "ic": round(float(np.mean(ics)), 3) if ics else None,
                "small_sample": len(ics) < 20,
            })
    return result
