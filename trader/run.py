"""Daily run. Usage:
    python -m trader.run                 # normal daily run (real data)
    python -m trader.run --backtest      # practice run over the past year
    python -m trader.run --synthetic     # made-up data, for testing only
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import analysis, data, factors, market, portfolio, tracker, universe

ROOT = Path(__file__).resolve().parent.parent
log = logging.getLogger("trader")


INDEX_NAMES = {"100": "FTSE 100", "250": "FTSE 250", "350": "FTSE 350"}


class Paths:
    """Where things are kept. Portfolio "a" keeps the original locations
    (data/, docs/data.json); any other portfolio gets data/<id>/ and docs/data_<id>.json."""

    def __init__(self, root: Path, pid: str = "a", index: str = "100"):
        self.root = root
        self.data = root / "data"            # shared: universe lists, currencies, fundamentals
        self.docs = root / "docs"
        self.config = root / "config.json"
        self.universe = self.data / universe.INDEXES[index][3]
        self.pdir = self.data if pid == "a" else self.data / pid
        self.state = self.pdir / "state.json"
        self.trades = self.pdir / "trades.csv"
        self.history = self.pdir / "history.csv"
        self.scores = self.pdir / "scores.csv"
        self.status = self.pdir / "status.json"
        self.fundamentals = self.data / "fundamentals.json"
        self.backtest = self.pdir / "backtest.json"
        self.dashboard = self.docs / ("data.json" if pid == "a" else f"data_{pid}.json")


def portfolio_settings(base: dict, port: dict) -> dict:
    """The shared rules in config.json, with this portfolio's own changes on top."""
    cfg = {k: v for k, v in base.items() if k != "portfolios"}
    cfg.update({k: v for k, v in port.items() if k not in ("id", "name", "index", "pair_of")})
    cfg["portfolio"] = {"id": port["id"], "name": port["name"], "index": port.get("index", "100"),
                        "index_name": INDEX_NAMES[port.get("index", "100")]}
    if port.get("pair_of"):  # a copy that differs in one rule, compared on the dashboard
        cfg["portfolio"]["pair_of"] = port["pair_of"]
    return cfg


def portfolios(base: dict) -> list[dict]:
    return base.get("portfolios") or [{"id": "a", "name": "FTSE 100 · top 5 by score", "index": "100"}]


_downloads: dict = {}


def _prices(symbols: list[str], p: Paths, index: str) -> data.MarketData:
    """Portfolios on the same index share one download per run, so a pair that differs
    in one rule can't drift apart because Yahoo answered differently the second time."""
    key = (tuple(sorted(symbols)), index)
    if key not in _downloads:
        _downloads[key] = data.download(symbols, p.data, index_symbol=universe.INDEXES[index][2])
    return copy.deepcopy(_downloads[key])


def _load_universe(p: Paths, index: str, refresh: bool) -> tuple[list[dict], str]:
    if not refresh:
        return universe.load(p.universe), ""
    if index == "350":
        return universe.build_350(p.data)
    return universe.refresh_from_wikipedia(p.universe, index)


def _drop_unfinished_day(md: data.MarketData) -> tuple[data.MarketData, str | None]:
    """If run before the London close, today's prices are still moving: ignore them."""
    from zoneinfo import ZoneInfo

    now = datetime.now(ZoneInfo("Europe/London"))
    last = md.dates[-1] if len(md.dates) else None
    if last is not None and last.date() == now.date() and (now.hour, now.minute) < (16, 45):
        prev = md.dates[-2]
        return md.upto(prev), "Run before today's close: today's prices ignored."
    return md, None


def _append_csv(path: Path, rows: list[dict]) -> None:
    """Add rows to a CSV file. If the new rows have extra columns, the file is
    rewritten with the wider header so every line keeps the same layout."""
    if not rows:
        return
    df = pd.DataFrame(rows)
    if path.exists() and path.stat().st_size:
        old_cols = list(pd.read_csv(path, nrows=0).columns)
        if list(df.columns) != old_cols:
            old = pd.read_csv(path)
            cols = old_cols + [c for c in df.columns if c not in old_cols]
            pd.concat([old, df], ignore_index=True).reindex(columns=cols).to_csv(path, index=False)
            return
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
                     **{f"rise{k}": r.get(f"rise{k}") for k in (5, 10, 20)},
                     "close": round(float(md.close.at[d, sym]), 4)})
    return rows


# ------------------------------------------------------------------ daily ---

def run_live(p: Paths, synthetic: bool = False, cfg: dict | None = None) -> int:
    cfg = cfg or portfolio_settings(json.loads(p.config.read_text()), portfolios(json.loads(p.config.read_text()))[0])
    index = cfg["portfolio"]["index"]
    p.pdir.mkdir(parents=True, exist_ok=True)
    msgs = []
    uni, msg = _load_universe(p, index, refresh=not synthetic)
    if msg:
        msgs.append(msg)
    umap = {r["yahoo"]: r for r in uni}
    state = json.loads(p.state.read_text()) if p.state.exists() else portfolio.new_state(cfg)
    symbols = sorted(set(umap) | set(state["positions"]) | {o["symbol"] for o in state["pending"]})

    try:
        md = data.synthetic(symbols) if synthetic else _prices(symbols, p, index)
    except Exception as exc:
        return _write_failure(p, f"Could not download prices: {exc}", msgs)
    if not synthetic:
        md, note = _drop_unfinished_day(md)
        if note:
            msgs.append(note)
        earlier = _read_csv(p.scores)
        if len(earlier):
            saved = earlier.drop_duplicates(["date", "symbol"], keep="last").pivot(
                index="date", columns="symbol", values="close")
            saved.index = pd.to_datetime(saved.index)
            undone = data.undo_later_changes(md, saved.tail(60))
            if undone:
                msgs.append(f"Used the bot's own saved close where Yahoo's had changed: {', '.join(undone)}.")
    use_f = cfg.get("use_fundamentals", True) and not synthetic
    fundamentals = load_fundamentals(p, list(umap), refresh=True) if use_f else {}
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
            scores = factors.score_day(md, ind, d, q["valid"], fundamentals, cfg["weights"],
                                       use_fundamentals=use_f)
            _append_csv(p.scores, score_rows(d, scores, md))
        else:
            msgs.append(f"{d.date()}: data failed checks, no new trades decided.")
        out = portfolio.step(state, md, ind, d, umap, cfg, scores)
        _append_csv(p.trades, out["trades"])
        _append_csv(p.history, [out["history"]])
        msgs.extend(f"{d.date()}: {n}" for n in out["notes"])
        last_scores = scores

    scores_df = _read_csv(p.scores)
    if len(scores_df):
        _refresh_average_share(p, state, scores_df, md, cfg["starting_cash_gbp"])
    p.state.write_text(json.dumps(state, indent=1, default=float))

    outcome = analysis.summarise(analysis.forward_returns(scores_df, md.close, md.index)) if len(scores_df) else {}
    latest = None
    if len(scores_df):
        ld = scores_df["date"].max()
        latest = scores_df[scores_df["date"] == ld].set_index("symbol")
        latest["rank"] = latest["score"].rank(ascending=False, method="first").astype(int)
        earlier = scores_df[scores_df["date"] < ld]
        if len(earlier):  # where each share stood the trading day before
            before = (earlier[earlier["date"] == earlier["date"].max()]
                      .drop_duplicates("symbol", keep="last").set_index("symbol")["score"])
            latest["prev_rank"] = before.rank(ascending=False, method="first")
        # attach today's wave labels if we scored today
        if new_days and latest_quality and latest_quality["ok"]:
            latest = latest.join(last_scores[["wave", "wave_dir", "wave_conf", "rsi"]], how="left")

    ok = latest_quality is None or latest_quality["ok"]
    prev_status = json.loads(p.status.read_text()) if p.status.exists() else {}
    status = {
        "ok": ok, "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "last_date": state["last_date"], "universe": len(umap),
        "valid": len(latest_quality["valid"]) if latest_quality else prev_status.get("valid"),
        "problems": (latest_quality["problems"][:15] if latest_quality else prev_status.get("problems", [])),
        "warnings": md.warnings[:15], "messages": msgs[-30:],
    }
    p.status.write_text(json.dumps(status, indent=1))
    build_dashboard(p, cfg, state, md, umap, latest, outcome, status)
    return 0 if ok else 1


def _refresh_average_share(p: Paths, state: dict, scores_df: pd.DataFrame, md, start: float) -> None:
    """Redo the average-share line for every day so far. It is only a yardstick: cash,
    holdings and trades don't use it."""
    line = analysis.average_share_line(scores_df, md.dividends, start)
    hist = pd.read_csv(p.history)
    dates = pd.to_datetime(hist["date"])
    # a day whose data failed the checks has no scores: carry the day before
    hist["avg_share_value"] = line.reindex(line.index.union(dates)).ffill().reindex(dates).fillna(start).round(2).values
    hist.to_csv(p.history, index=False)
    state["avg_share_value"] = float(hist["avg_share_value"].iloc[-1])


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

def run_backtest(p: Paths, synthetic: bool = False, days: int | None = None, cfg: dict | None = None) -> dict:
    """Replay the past year with the same rules. Value/dividend data is only
    available for today, so it is left neutral here to avoid peeking ahead."""
    cfg = cfg or portfolio_settings(json.loads(p.config.read_text()), portfolios(json.loads(p.config.read_text()))[0])
    index = cfg["portfolio"]["index"]
    p.pdir.mkdir(parents=True, exist_ok=True)
    uni, _ = _load_universe(p, index, refresh=not synthetic and not p.universe.exists())
    umap = {r["yahoo"]: r for r in uni}
    md = data.synthetic(list(umap)) if synthetic else data.download(
        list(umap), p.data, index_symbol=universe.INDEXES[index][2])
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
        for sym, r in latest.sort_values("rank").iterrows():
            u = umap.get(sym, {})
            item = {"symbol": sym, "epic": u.get("epic", sym), "name": u.get("name", sym),
                    "sector": u.get("sector", ""), "industry": u.get("industry", ""),
                    "score": float(r["score"]), "price": float(r["close"]),
                    "held": sym in state["positions"]}
            if "prev_rank" in latest:  # None = wasn't ranked the day before
                item["prev_rank"] = None if pd.isna(r["prev_rank"]) else int(r["prev_rank"])
            for f in factors.FACTORS:
                item[f] = float(r[f])
            for k in ("wave", "wave_conf", "rsi", "rise5", "rise10", "rise20"):
                if k in r and pd.notna(r[k]):
                    item[k] = r[k] if isinstance(r[k], str) else float(r[k])
            ranking.append(item)

    start = cfg["starting_cash_gbp"]
    ftse_val = float(hist["ftse_value"].iloc[-1]) if len(hist) else start
    avg_val = state.get("avg_share_value") or start
    dash = {
        "portfolio": cfg.get("portfolio", {"id": "a", "name": "FTSE 100 · top 5 by score", "index_name": "FTSE 100"}),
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
        "today": analysis.day_moves(state["positions"], trades.to_dict("records") if len(trades) else [], md, d),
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
    ap.add_argument("--backtest", action="store_true", help="redo every portfolio's practice year")
    ap.add_argument("--backtest-missing", action="store_true", help="practice year only where there isn't one")
    ap.add_argument("--only", help="run just this portfolio id")
    ap.add_argument("--synthetic", action="store_true", help="made-up data, for testing only")
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    root = Path(a.root)
    base = json.loads((root / "config.json").read_text())
    ports = [x for x in portfolios(base) if not a.only or x["id"] == a.only]
    _downloads.clear()
    code, rc = 0, 0
    listing = []
    for port in ports:
        cfg = portfolio_settings(base, port)
        p = Paths(root, port["id"], port.get("index", "100"))
        listing.append({"id": port["id"], "name": port["name"], "file": p.dashboard.name})
        try:
            if a.backtest or a.backtest_missing:
                if cfg.get("tracker"):
                    continue  # nothing to practise: a tracker makes no choices
                if a.backtest or not p.backtest.exists():
                    res = run_backtest(p, synthetic=a.synthetic, cfg=cfg)
                    print(port["id"], "practice year:", json.dumps(res["summary"]))
                continue
            if cfg.get("tracker") and not a.synthetic:
                rc = tracker.run_live(p, cfg)
            elif cfg.get("tracker"):
                listing.pop()  # made-up data has no fund prices
                continue
            else:
                rc = run_live(p, synthetic=a.synthetic, cfg=cfg)
            print(port["id"], json.dumps(json.loads(p.status.read_text())))
        except Exception as exc:  # one portfolio failing must not stop the others
            logging.exception("Portfolio %s failed", port["id"])
            rc = _write_failure(p, f"Run failed: {exc.__class__.__name__}: {exc}", [])
        code = code or rc
    (root / "docs").mkdir(exist_ok=True)
    if not a.only:
        (root / "docs" / "portfolios.json").write_text(json.dumps(listing, indent=1))
        if not (a.backtest or a.backtest_missing or a.synthetic):
            try:
                print("market:", market.build(root / "data", root / "docs" / "market.json"))
            except Exception:  # display only: the page keeps the last good table
                logging.exception("Could not update the day's FTSE 350 table")
    return code


if __name__ == "__main__":
    sys.exit(main())
