"""Daily run. Usage:
    python -m trader.run                 # normal daily run (real data)
    python -m trader.run --backtest      # practice run over the past year
    python -m trader.run --synthetic     # made-up data, for testing only
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import analysis, data, factors, portfolio, universe

ROOT = Path(__file__).resolve().parent.parent
log = logging.getLogger("trader")


class Paths:
    def __init__(self, root: Path):
        self.root = root
        self.data = root / "data"
        self.docs = root / "docs"
        self.config = root / "config.json"
        self.universe = self.data / "universe.csv"
        self.state = self.data / "state.json"
        self.trades = self.data / "trades.csv"
        self.history = self.data / "history.csv"
        self.scores = self.data / "scores.csv"
        self.status = self.data / "status.json"
        self.fundamentals = self.data / "fundamentals.json"
        self.backtest = self.data / "backtest.json"
        self.dashboard = self.docs / "data.json"


def _append_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() and path.stat().st_size else pd.DataFrame()


def load_fundamentals(p: Paths, symbols: list[str], refresh: bool) -> dict:
    cache = json.loads(p.fundamentals.read_text()) if p.fundamentals.exists() else {}
    age_days = 999
    if cache.get("_updated"):
        age_days = (datetime.now(timezone.utc) - datetime.fromisoformat(cache["_updated"])).days
    if refresh and age_days >= 7:
        import yfinance as yf
        got = 0
        for sym in symbols:
            try:
                info = yf.Ticker(sym).info
                cache[sym] = {"pe": info.get("trailingPE"), "div_yield": info.get("dividendYield")}
                got += 1
            except Exception:
                pass
            time.sleep(0.2)
        if got:
            cache["_updated"] = datetime.now(timezone.utc).isoformat()
            p.fundamentals.write_text(json.dumps(cache, indent=1, sort_keys=True))
    return {k: v for k, v in cache.items() if not k.startswith("_")}


def score_rows(d, scores: pd.DataFrame, md) -> list[dict]:
    rows = []
    for sym, r in scores.iterrows():
        rows.append({"date": d.strftime("%Y-%m-%d"), "symbol": sym, "score": r["score"],
                     **{f: r[f] for f in factors.FACTORS},
                     "close": round(float(md.close.at[d, sym]), 4)})
    return rows


# ------------------------------------------------------------------ daily ---

def run_live(p: Paths, synthetic: bool = False) -> int:
    cfg = json.loads(p.config.read_text())
    msgs = []
    if synthetic:
        uni = universe.load(p.universe)
    else:
        uni, msg = universe.refresh_from_wikipedia(p.universe)
        msgs.append(msg)
    umap = {r["yahoo"]: r for r in uni}
    state = json.loads(p.state.read_text()) if p.state.exists() else portfolio.new_state(cfg)
    symbols = sorted(set(umap) | set(state["positions"]) | {o["symbol"] for o in state["pending"]})

    try:
        md = data.synthetic(symbols) if synthetic else data.download(symbols, p.data)
    except Exception as exc:
        return _write_failure(p, f"Could not download prices: {exc}", msgs)
    fundamentals = {} if synthetic else load_fundamentals(p, list(umap), refresh=True)
    ind = factors.indicators(md)

    last = pd.Timestamp(state["last_date"]) if state["last_date"] else None
    new_days = [d for d in md.dates if last is None or d > last]
    if last is None:
        new_days = new_days[-1:]  # first ever run: start today
    if not new_days:
        msgs.append("No new trading day since the last run (weekend or holiday).")

    latest_quality, last_scores = None, None
    for d in new_days:
        q = data.quality_check(md, d, list(umap), cfg["min_valid_tickers_pct"])
        latest_quality = q
        scores = None
        if q["ok"]:
            scores = factors.score_day(md, ind, d, q["valid"], fundamentals, cfg["weights"])
            _append_csv(p.scores, score_rows(d, scores, md))
        else:
            msgs.append(f"{d.date()}: data failed checks, no new trades decided.")
        out = portfolio.step(state, md, ind, d, umap, cfg, scores)
        _append_csv(p.trades, out["trades"])
        _append_csv(p.history, [out["history"]])
        msgs.extend(f"{d.date()}: {n}" for n in out["notes"])
        last_scores = scores

    p.state.write_text(json.dumps(state, indent=1, default=float))

    scores_df = _read_csv(p.scores)
    outcome = analysis.summarise(analysis.forward_returns(scores_df, md.close, md.index)) if len(scores_df) else {}
    latest = None
    if len(scores_df):
        ld = scores_df["date"].max()
        latest = scores_df[scores_df["date"] == ld].set_index("symbol")
        latest["rank"] = latest["score"].rank(ascending=False, method="first").astype(int)
        # attach today's wave labels if we scored today
        if new_days and latest_quality and latest_quality["ok"]:
            latest = latest.join(last_scores[["wave", "wave_dir", "wave_conf", "rsi"]], how="left")

    ok = latest_quality is None or latest_quality["ok"]
    status = {
        "ok": ok, "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "last_date": state["last_date"], "universe": len(umap),
        "valid": len(latest_quality["valid"]) if latest_quality else None,
        "problems": (latest_quality["problems"][:15] if latest_quality else []),
        "warnings": md.warnings[:15], "messages": msgs[-30:],
    }
    p.status.write_text(json.dumps(status, indent=1))
    build_dashboard(p, cfg, state, md, umap, latest, outcome, status)
    return 0 if ok else 1


def _write_failure(p: Paths, why: str, msgs: list) -> int:
    status = json.loads(p.status.read_text()) if p.status.exists() else {}
    status.update({"ok": False, "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "problems": [why], "messages": msgs})
    p.status.write_text(json.dumps(status, indent=1))
    if p.dashboard.exists():
        dash = json.loads(p.dashboard.read_text())
        dash["status"] = status
        p.dashboard.write_text(json.dumps(dash))
    return 1


# --------------------------------------------------------------- backtest ---

def run_backtest(p: Paths, synthetic: bool = False, days: int | None = None) -> dict:
    """Replay the past year with the same rules. Value/dividend data is only
    available for today, so it is left neutral here to avoid peeking ahead."""
    cfg = json.loads(p.config.read_text())
    uni = universe.load(p.universe)
    umap = {r["yahoo"]: r for r in uni}
    md = data.synthetic(list(umap)) if synthetic else data.download(list(umap), p.data)
    ind = factors.indicators(md)
    n = days or cfg["backtest_days"]
    state = portfolio.new_state(cfg)
    hist, trades, rows = [], [], []
    for d in md.dates[-n:]:
        q = data.quality_check(md, d, list(umap), cfg["min_valid_tickers_pct"])
        scores = None
        if q["ok"]:
            scores = factors.score_day(md, ind, d, q["valid"], {}, cfg["weights"], use_fundamentals=False)
            rows.extend(score_rows(d, scores, md))
        out = portfolio.step(state, md, ind, d, umap, cfg, scores)
        hist.append(out["history"])
        trades.extend(out["trades"])
    outcome = analysis.summarise(analysis.forward_returns(pd.DataFrame(rows), md.close, md.index))
    h = pd.DataFrame(hist)
    result = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "synthetic": synthetic,
        "history": hist, "trades": trades[-300:], "outcome": outcome,
        "picks": analysis.pick_results(trades, md, list(umap)),
        "summary": {
            "start": h["date"].iloc[0], "end": h["date"].iloc[-1],
            "final_value": float(h["value"].iloc[-1]),
            "return_pct": round((h["value"].iloc[-1] / cfg["starting_cash_gbp"] - 1) * 100, 2),
            "ftse_return_pct": round((h["ftse_value"].iloc[-1] / cfg["starting_cash_gbp"] - 1) * 100, 2),
            "avg_share_return_pct": round((h["avg_share_value"].iloc[-1] / cfg["starting_cash_gbp"] - 1) * 100, 2),
            "max_drawdown_pct": round(float((h["value"] / h["value"].cummax() - 1).min() * 100), 2),
            "trades": len(trades), "costs": round(state["costs_paid"], 2),
            "dividends": round(state["dividends_received"], 2),
        },
    }
    p.backtest.write_text(json.dumps(_clean(result), default=str, allow_nan=False))
    return result


# -------------------------------------------------------------- dashboard ---

def build_dashboard(p, cfg, state, md, umap, latest, outcome, status):
    d = pd.Timestamp(state["last_date"]) if state["last_date"] else None
    total, invested = portfolio.portfolio_value(state, md, d) if d is not None else (state["cash"], 0)
    hist = _read_csv(p.history)
    trades = _read_csv(p.trades)

    holdings, sectors = [], {}
    for sym, pos in state["positions"].items():
        px = pos.get("last_price", pos["entry_price"])
        value = pos["units"] * px
        pnl = value + pos.get("dividends", 0.0) - pos["cost_gbp"]
        sc = latest.loc[sym] if latest is not None and sym in latest.index else None
        holdings.append({
            "symbol": sym, "epic": umap.get(sym, {}).get("epic", sym), "name": pos["name"],
            "sector": pos["sector"], "industry": pos["industry"], "units": round(pos["units"], 3),
            "entry_date": pos["entry_date"], "entry_price": round(pos["entry_price"], 3),
            "price": round(px, 3), "value": round(value, 2), "pnl": round(pnl, 2),
            "pnl_pct": round(pnl / pos["cost_gbp"] * 100, 2),
            "score": None if sc is None else float(sc["score"]),
            "rank": None if sc is None or "rank" not in sc or pd.isna(sc.get("rank")) else int(sc["rank"]),
            "entry_rank": pos.get("entry_rank"),
            "review_from": pos.get("review_from", pos["entry_date"]),
            "wave": None if sc is None or "wave" not in sc or pd.isna(sc.get("wave")) else sc["wave"],
        })
        sectors[pos["industry"]] = sectors.get(pos["industry"], 0) + value

    ranking = []
    if latest is not None:
        for sym, r in latest.sort_values("score", ascending=False).iterrows():
            u = umap.get(sym, {})
            item = {"symbol": sym, "epic": u.get("epic", sym), "name": u.get("name", sym),
                    "sector": u.get("sector", ""), "industry": u.get("industry", ""),
                    "score": float(r["score"]), "price": float(r["close"]),
                    "held": sym in state["positions"]}
            for f in factors.FACTORS:
                item[f] = float(r[f])
            for k in ("wave", "wave_conf", "rsi"):
                if k in r and pd.notna(r[k]):
                    item[k] = r[k] if isinstance(r[k], str) else float(r[k])
            ranking.append(item)

    start = cfg["starting_cash_gbp"]
    ftse_val = float(hist["ftse_value"].iloc[-1]) if len(hist) else start
    avg_val = state.get("avg_share_value") or start
    dash = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": status,
        "summary": {
            "start_cash": start, "start_date": state["start_date"], "value": round(total, 2),
            "return_pct": round((total / start - 1) * 100, 2), "cash": round(state["cash"], 2),
            "invested": round(invested, 2), "ftse_value": round(ftse_val, 2),
            "ftse_return_pct": round((ftse_val / start - 1) * 100, 2),
            "avg_share_value": round(avg_val, 2),
            "avg_share_return_pct": round((avg_val / start - 1) * 100, 2),
            "dividends": round(state["dividends_received"], 2), "costs": round(state["costs_paid"], 2),
            "days": state["days_processed"], "holdings": len(state["positions"]),
        },
        "holdings": sorted(holdings, key=lambda h: -h["value"]),
        "pending": state["pending"],
        "sectors": {k: round(v, 2) for k, v in sorted(sectors.items(), key=lambda kv: -kv[1])},
        "history": hist.to_dict("records") if len(hist) else [],
        "trades": trades.iloc[::-1].head(300).to_dict("records") if len(trades) else [],
        "ranking": ranking,
        "outcome": outcome,
        "weights": cfg["weights"],
        "rules": {k: cfg.get(k) for k in ("top_n", "max_per_sector", "hold_days", "keep_rank",
                                          "stop_loss_pct", "take_profit_pct", "cash_buffer_pct",
                                          "stamp_duty_pct", "spread_pct", "commission_gbp")},
        "picks": analysis.pick_results(trades.to_dict("records") if len(trades) else [], md, list(umap))[:100],
    }
    if p.backtest.exists():
        bt = json.loads(p.backtest.read_text())
        dash["backtest"] = {k: bt.get(k) for k in ("summary", "history", "outcome", "synthetic", "generated", "picks")}
        dash["backtest"]["trades"] = bt["trades"][-60:][::-1]
    p.docs.mkdir(exist_ok=True)
    p.dashboard.write_text(json.dumps(_clean(dash), default=str, allow_nan=False))


def _clean(o):
    """Make data safe for JSON: NaN/inf become null, numpy types become plain numbers."""
    import math

    import numpy as np
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--synthetic", action="store_true", help="made-up data, for testing only")
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = Paths(Path(a.root))
    if a.backtest:
        r = run_backtest(p, synthetic=a.synthetic)
        print(json.dumps(r["summary"], indent=1))
        return 0
    code = run_live(p, synthetic=a.synthetic)
    print(json.dumps(json.loads(p.status.read_text()), indent=1))
    return code


if __name__ == "__main__":
    sys.exit(main())
