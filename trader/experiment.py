"""Compare different weightings on past prices, side by side.

    python -m trader.experiment            # real data (run on GitHub)
    python -m trader.experiment --synthetic

Factor scores are worked out once per day, then each weighting is applied to them and
run through the same top-5 rules, costs and next-day-open fills as the live system.
Value/dividend is left out: past company figures aren't available for free, so it
can't be tested fairly.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis, data, factors, portfolio, universe
from .run import ROOT, Paths, _clean

# weights; a factor listed in "invert" counts the other way round (100 - score);
# "cfg" changes the portfolio rules for that variant only
WEIGHTINGS = {
    "Current mix": {"weights": {"trend": .25, "momentum": .25, "elliott": .20, "relative_strength": .15, "volatility": .05}},
    "Buy the dip": {"weights": {"trend": .25, "momentum": .25, "elliott": .20, "relative_strength": .15, "volatility": .05},
                    "invert": ["trend", "momentum", "relative_strength"]},
    "Elliott Wave led": {"weights": {"elliott": .50, "trend": .15, "momentum": .15, "relative_strength": .10, "volatility": .10}},
    "Steady shares": {"weights": {"volatility": .60, "trend": .20, "elliott": .20}},
    "Strong get stronger": {"weights": {"relative_strength": .60, "trend": .20, "momentum": .20}},
}

_NO_STEADY = {"trend": .25, "momentum": .25, "elliott": .20, "relative_strength": .15}
HOLDING = {
    "Current: 5 shares, 20-day review": {"weights": WEIGHTINGS["Current mix"]["weights"]},
    "No steadiness: 5 shares, 20-day": {"weights": _NO_STEADY},
    "No steadiness: 5 shares, 40-day": {"weights": _NO_STEADY, "cfg": {"hold_days": 40}},
    "No steadiness: 10 shares, 20-day": {"weights": _NO_STEADY, "cfg": {"top_n": 10, "keep_rank": 25}},
    "No steadiness: 10 shares, 40-day": {"weights": _NO_STEADY, "cfg": {"top_n": 10, "keep_rank": 25, "hold_days": 40}},
}

# Buy the biggest recent risers. mvN = rank (0-100) of the rise over the last N days.
MOVERS = {
    "Current mix (for comparison)": {"weights": WEIGHTINGS["Current mix"]["weights"]},
    "Top 5-day risers": {"weights": {"mv5": 1}},
    "Top 10-day risers": {"weights": {"mv10": 1}},
    "Top 20-day risers": {"weights": {"mv20": 1}},
    "Blend of 5/10/20-day risers": {"weights": {"mv5": 1, "mv10": 1, "mv20": 1}},
    "Top 5-day risers, 5-day review": {"weights": {"mv5": 1}, "cfg": {"hold_days": 5}},
    "Top 20-day risers, 5-day review": {"weights": {"mv20": 1}, "cfg": {"hold_days": 5}},
}

# How many shares to hold, and does the pot size matter? (spread over the FTSE 350)
_R20 = {"mv20": 1}
_BLEND = {"mv5": 1, "mv10": 1, "mv20": 1}
SIZE = {
    "Current score, 5 shares": {"weights": WEIGHTINGS["Current mix"]["weights"]},
    "20-day risers, 5 shares": {"weights": _R20},
    "20-day risers, 10 shares": {"weights": _R20, "cfg": {"top_n": 10, "keep_rank": 25, "max_per_sector": 3}},
    "20-day risers, 15 shares": {"weights": _R20, "cfg": {"top_n": 15, "keep_rank": 35, "max_per_sector": 3}},
    "Blend risers, 5 shares": {"weights": _BLEND},
    "Blend risers, 10 shares": {"weights": _BLEND, "cfg": {"top_n": 10, "keep_rank": 25, "max_per_sector": 3}},
    "Blend risers, 15 shares": {"weights": _BLEND, "cfg": {"top_n": 15, "keep_rank": 35, "max_per_sector": 3}},
    "20-day risers, 15 shares, £20k pot": {"weights": _R20, "cfg": {"top_n": 15, "keep_rank": 35, "max_per_sector": 3, "starting_cash_gbp": 20000}},
    "Blend risers, 15 shares, £20k pot": {"weights": _BLEND, "cfg": {"top_n": 15, "keep_rank": 35, "max_per_sector": 3, "starting_cash_gbp": 20000}},
}

# Current rules vs fewer trades, for the long (multi-period) test.
_LOW = {"take_profit_pct": 0, "stop_loss_pct": 0.20, "keep_rank": 20}
LONG = {
    "100": {
        "A current rules": {"weights": WEIGHTINGS["Current mix"]["weights"]},
        "A fewer trades": {"weights": WEIGHTINGS["Current mix"]["weights"], "cfg": _LOW},
    },
    "350": {
        "B current rules": {"weights": _BLEND, "cfg": {"spread_pct": 0.002}},
        "B fewer trades": {"weights": _BLEND, "cfg": {**_LOW, "spread_pct": 0.002}},
    },
}

SETS = {"weightings": WEIGHTINGS, "holding": HOLDING, "movers": MOVERS, "size": SIZE}


def combine(f: pd.DataFrame, spec: dict) -> pd.DataFrame:
    out = f.copy()
    total = 0
    for k, w in spec["weights"].items():
        col = 100 - f[k] if k in spec.get("invert", []) else f[k]
        total = total + w * col
    out["score"] = (total / sum(spec["weights"].values())).round(1)
    out["rank"] = out["score"].rank(ascending=False, method="first").astype(int)
    return out.sort_values("score", ascending=False)


def run(p: Paths, synthetic: bool, days: int, which: str = "holding", index: str = "100",
        spread: float | None = None, start: str | None = None, end: str | None = None) -> dict:
    variants = LONG[index] if which == "long" else SETS[which]
    cfg = json.loads(p.config.read_text())
    if spread is not None:
        cfg["spread_pct"] = spread
    _, _, index_symbol, fname = universe.INDEXES[index]
    uni = universe.load(p.data / fname)
    umap = {r["yahoo"]: r for r in uni}
    md = (data.synthetic(list(umap), days=days + 300) if synthetic
          else data.download(list(umap), p.data, period="max" if start else "4y", index_symbol=index_symbol))
    ind = factors.indicators(md)
    dates = md.dates[-days:]
    if start:
        dates = md.dates[(md.dates >= pd.Timestamp(start)) & (md.dates <= pd.Timestamp(end or "2100-01-01"))]

    daily = {}
    for d in dates:
        q = data.quality_check(md, d, list(umap), cfg["min_valid_tickers_pct"], listed_only=bool(start))
        if q["ok"]:
            daily[d] = factors.score_day(md, ind, d, q["valid"], {}, cfg["weights"], use_fundamentals=False)

    # recent-rise ranks for the "movers" tests (only uses prices up to each day)
    adj = ind["adj"]
    past = {k: adj.shift(k) for k in (5, 10, 20)}
    for d, f in daily.items():
        for k, sh in past.items():
            rise = (adj.loc[d] / sh.loc[d] - 1).reindex(f.index)
            f[f"mv{k}"] = (rise.rank(pct=True) * 100).fillna(50)

    halves = [(dates[0], dates[len(dates) // 2 - 1]), (dates[len(dates) // 2], dates[-1])]
    results = {}
    for name, spec in variants.items():
        vcfg = {**cfg, **spec.get("cfg", {})}
        state = portfolio.new_state(vcfg)
        hist, trades, rows = [], [], []
        for d in dates:
            sc = combine(daily[d], spec) if d in daily else None
            if sc is not None:
                rows.extend({"date": d.strftime("%Y-%m-%d"), "symbol": s, "score": r["score"],
                             **{f: r[f] for f in factors.FACTORS}} for s, r in sc.iterrows())
            out = portfolio.step(state, md, ind, d, umap, vcfg, sc)
            hist.append(out["history"])
            trades.extend(out["trades"])
        h = pd.DataFrame(hist).set_index("date")
        scored = analysis.forward_returns(pd.DataFrame(rows), md.close, md.index)
        picks = analysis.pick_results(trades, md, list(umap))
        fin = [x["finish"] for x in picks if x["finish"]]

        def period(a, b):
            a, b = a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d")
            seg = h.loc[a:b]
            before = h.loc[:a].iloc[:-1]
            start = before.iloc[-1] if len(before) else pd.Series(
                {"value": vcfg["starting_cash_gbp"], "avg_share_value": vcfg["starting_cash_gbp"],
                 "ftse_value": vcfg["starting_cash_gbp"]})
            sub = scored[(scored["date"] >= a) & (scored["date"] <= b)].dropna(subset=["fwd_20"])
            top = sub[sub["rank"] <= vcfg["top_n"]]
            pct = lambda col: round((seg[col].iloc[-1] / start[col] - 1) * 100, 2)  # noqa: E731
            return {
                "from": a, "to": b, "return_pct": pct("value"), "avg_share_pct": pct("avg_share_value"),
                "ftse_pct": pct("ftse_value"),
                "topn_vs_avg_20d_pct": round(float(top["xa_20"].mean() * 100), 2) if len(top) else None,
            }

        summ = analysis.summarise(scored)
        results[name] = {
            "spec": spec,
            "return_pct": round((h["value"].iloc[-1] / vcfg["starting_cash_gbp"] - 1) * 100, 2),
            "avg_share_pct": round((h["avg_share_value"].iloc[-1] / vcfg["starting_cash_gbp"] - 1) * 100, 2),
            "ftse_pct": round((h["ftse_value"].iloc[-1] / vcfg["starting_cash_gbp"] - 1) * 100, 2),
            "costs_pct_of_pot": round(state["costs_paid"] / vcfg["starting_cash_gbp"] * 100, 1),
            "max_drawdown_pct": round(float((h["value"] / h["value"].cummax() - 1).min() * 100), 2),
            "trades": len(trades), "costs": round(state["costs_paid"], 2),
            "picks": len(fin), "avg_finish": round(float(np.mean(fin)), 1) if fin else None,
            "rank_bands": [b for b in summ["rank_bands"] if b["horizon"] == 20],
            "years": [period(a, b) for a, b in halves],
            "history": h["value"].round(2).tolist(),
        }
        print(name, results[name]["return_pct"], results[name]["avg_finish"])

    # single-factor check: does each factor on its own rank shares well?
    base = pd.concat([daily[d].assign(date=d.strftime("%Y-%m-%d")).reset_index(names="symbol") for d in daily])
    fac = analysis.summarise(analysis.forward_returns(base, md.close, md.index))["factors"]
    out = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "synthetic": synthetic, "from": dates[0].strftime("%Y-%m-%d"), "to": dates[-1].strftime("%Y-%m-%d"),
        "dates": [d.strftime("%Y-%m-%d") for d in dates], "variants": results, "factor_ic": fac,
    }
    out["set"], out["index"], out["members"], out["spread_pct"] = which, index, len(umap), cfg["spread_pct"]
    suffix = ("" if index == "100" else f"_{index}") + (f"_{start[:4]}" if start else "")
    (p.data / f"experiments_{which}{suffix}.json").write_text(json.dumps(_clean(out), allow_nan=False, default=str))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--days", type=int, default=500)
    ap.add_argument("--set", default="holding", choices=list(SETS) + ["long"])
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--index", default="100", choices=list(universe.INDEXES))
    ap.add_argument("--spread", type=float, default=None, help="override the spread cost, e.g. 0.003")
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args(argv)
    run(Paths(Path(a.root)), a.synthetic, a.days, a.set, a.index, a.spread, a.start, a.end)


if __name__ == "__main__":
    main()
