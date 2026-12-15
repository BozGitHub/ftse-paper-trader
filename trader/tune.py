"""Work backwards from what actually happened to tune the weights - fairly.

For every day, it looks at the shares that rose most over the next 20 trading days
(the "actual top 10"), and searches for the weights that would have ranked those
shares highest. To check this isn't just fitting luck, the weights are tuned on one
year and then tested on the other year, which the tuning never saw.

    python -m trader.tune               # real data (run on GitHub)
    python -m trader.tune --synthetic
"""
from __future__ import annotations

import argparse
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, factors, universe
from .run import ROOT, Paths, _clean

TUNED = ["trend", "momentum", "elliott", "relative_strength", "volatility"]
STEPS = (-1.0, -0.5, 0.0, 0.5, 1.0)   # negative = that factor counts the other way round
H = 20
TOP = 5


def build(p: Paths, synthetic: bool, days: int):
    cfg = json.loads(p.config.read_text())
    uni = universe.load(p.universe)
    syms = [r["yahoo"] for r in uni]
    md = data.synthetic(syms, days=days + 300) if synthetic else data.download(syms, p.data, period="4y")
    ind = factors.indicators(md)
    all_days = md.dates
    dates = all_days[-days:]
    pos = {d: i for i, d in enumerate(all_days)}
    F, R, used = [], [], []
    for d in dates:
        if pos[d] + H >= len(all_days):
            break  # no 20-day result yet
        q = data.quality_check(md, d, syms, cfg["min_valid_tickers_pct"])
        if not q["ok"]:
            continue
        sc = factors.score_day(md, ind, d, q["valid"], {}, cfg["weights"], use_fundamentals=False)
        sc = sc.reindex(syms)
        fwd = md.close.loc[all_days[pos[d] + H]].reindex(syms) / md.close.loc[d].reindex(syms) - 1
        F.append(sc[TUNED].to_numpy(dtype=float))
        R.append(fwd.to_numpy(dtype=float))
        used.append(d)
    F = np.nan_to_num(np.array(F), nan=50.0) - 50.0       # centre each factor on 0
    R = np.array(R)
    return cfg, used, F, R


def evaluate(w: np.ndarray, F: np.ndarray, R: np.ndarray) -> dict:
    """How well these weights ranked what actually happened."""
    score = F @ w                                           # days x shares
    valid = np.isfinite(R)
    score = np.where(valid, score, -np.inf)
    excess = R - np.nanmean(R, axis=1, keepdims=True)
    top = np.argsort(-score, axis=1)[:, :TOP]
    top_excess = np.take_along_axis(excess, top, axis=1)
    # where did we rank the shares that actually turned out to be the top 10?
    our_rank = np.argsort(np.argsort(-score, axis=1), axis=1) + 1
    actual_top10 = np.argsort(-np.where(valid, R, -np.inf), axis=1)[:, :10]
    rank_of_winners = np.take_along_axis(our_rank, actual_top10, axis=1)
    n_valid = valid.sum(axis=1).mean()
    return {
        "top5_vs_avg_pct": round(float(np.nanmean(top_excess) * 100), 3),
        "top5_beat_avg_pct": round(float(np.nanmean(top_excess > 0) * 100), 1),
        "rank_of_actual_top10": round(float(rank_of_winners.mean()), 1),
        "random_rank": round(float((n_valid + 1) / 2), 1),
    }


def search(F, R):
    best, best_w = None, None
    for combo in itertools.product(STEPS, repeat=len(TUNED)):
        w = np.array(combo)
        if not w.any():
            continue
        res = evaluate(w, F, R)
        if best is None or res["top5_vs_avg_pct"] > best["top5_vs_avg_pct"]:
            best, best_w = res, w
    return best_w, best


def run(p: Paths, synthetic: bool, days: int) -> dict:
    cfg, used, F, R = build(p, synthetic, days)
    n = len(used)
    # gap of H days between the halves so the two periods' 20-day results don't overlap
    a = slice(0, n // 2 - H // 2)
    b = slice(n // 2 + H // 2, n)
    periods = {"year 1": a, "year 2": b}
    current = np.array([cfg["weights"].get(f, 0) for f in TUNED])
    out = {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "synthetic": synthetic,
           "factors": TUNED, "steps": STEPS, "periods": {}, "tests": []}
    for k, s in periods.items():
        out["periods"][k] = {"from": used[s][0].strftime("%Y-%m-%d"), "to": used[s][-1].strftime("%Y-%m-%d"),
                             "days": len(used[s])}
    for train, test in (("year 1", "year 2"), ("year 2", "year 1")):
        tr, te = periods[train], periods[test]
        w, fit = search(F[tr], R[tr])
        hindsight_w, hindsight = search(F[te], R[te])
        out["tests"].append({
            "tuned_on": train, "tested_on": test,
            "tuned_weights": dict(zip(TUNED, w.tolist())),
            "on_tuning_year": fit,
            "on_unseen_year": evaluate(w, F[te], R[te]),
            "current_weights_on_unseen_year": evaluate(current, F[te], R[te]),
            "best_possible_with_hindsight": hindsight,
            "hindsight_weights": dict(zip(TUNED, hindsight_w.tolist())),
        })
    allw, allfit = search(F, R)
    out["tuned_on_both_years"] = {"weights": dict(zip(TUNED, allw.tolist())), "result": allfit,
                                  "current_weights": evaluate(current, F, R)}
    (p.data / "tuning.json").write_text(json.dumps(_clean(out), indent=1, allow_nan=False, default=str))
    print(json.dumps(_clean(out), indent=1, default=str))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--days", type=int, default=500)
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args(argv)
    run(Paths(Path(a.root)), a.synthetic, a.days)


if __name__ == "__main__":
    main()
