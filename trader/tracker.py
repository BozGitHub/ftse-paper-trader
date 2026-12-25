"""A portfolio that picks nothing: it puts the whole pot into one index tracker fund
and leaves it there. It is the score that the picking portfolios have to beat.

Turned on for a portfolio by a "tracker" block in config.json. Prices, dividends,
costs and next-morning fills go through the same portfolio.step as the others.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from . import data, factors, portfolio

# Nothing is ever sold or reviewed, and there is no cash buffer. Dividends build up
# as cash.
RULES = {"top_n": 1, "max_per_sector": 1, "keep_rank": 1, "hold_days": 10 ** 6, "stop_loss_pct": 2.0,
         "take_profit_pct": 0, "cash_buffer_pct": 0.0, "weights": {}}


def _buy_signal(sym: str) -> pd.DataFrame:
    row = {"score": 100.0, "rank": 1, "wave": "", **{f: 0.0 for f in factors.FACTORS}}
    return pd.DataFrame([row], index=[sym])


def run_live(p, cfg: dict, md: data.MarketData | None = None) -> int:
    from . import run  # shared file helpers

    fund = cfg["tracker"]
    sym = fund["yahoo"]
    cfg = {**cfg, **RULES}
    p.pdir.mkdir(parents=True, exist_ok=True)
    state = json.loads(p.state.read_text()) if p.state.exists() else portfolio.new_state(cfg)
    msgs = []
    if md is None:
        try:
            md = data.download([sym], p.data)
        except Exception as exc:
            return run._write_failure(p, f"Could not download prices: {exc}", msgs)
        md, note = run._drop_unfinished_day(md)
        if note:
            msgs.append(note)
    if sym not in md.close.columns or md.close[sym].dropna().empty:
        return run._write_failure(p, f"{sym}: no price data for the tracker fund.", msgs)

    if state["last_date"]:
        days = [d for d in md.dates if d > pd.Timestamp(state["last_date"])]
    elif cfg.get("start_date"):
        days = [d for d in md.dates if d >= pd.Timestamp(cfg["start_date"])]
    else:
        days = list(md.dates[-1:])
    if not days:
        msgs.append("No new trading day since the last run (weekend or holiday).")

    universe = {sym: {**fund, "epic": sym.removesuffix(".L")}}
    for d in days:
        wants = not state["positions"] and not state["pending"]
        out = portfolio.step(state, md, {}, d, universe, cfg, _buy_signal(sym) if wants else None)
        for o in state["pending"]:
            o["reason"] = "Bought: the whole pot goes into the tracker"
        out["history"].pop("avg_share_value")  # there is no picking to compare
        run._append_csv(p.trades, out["trades"])
        run._append_csv(p.history, [out["history"]])
        msgs.extend(f"{d.date()}: {n}" for n in out["notes"])
        if pd.isna(md.close.at[d, sym]):
            msgs.append(f"{d.date()}: no tracker price, so the last known price was used.")

    p.state.write_text(json.dumps(state, indent=1, default=float))
    last = pd.Timestamp(state["last_date"])
    priced = pd.notna(md.close[sym].get(last))
    status = {"ok": True, "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "last_date": state["last_date"], "universe": 1, "valid": int(priced),
              "problems": [], "warnings": md.warnings[:15], "messages": msgs[-30:]}
    p.status.write_text(json.dumps(status, indent=1))
    state = {**state, "avg_share_value": None}
    run.build_dashboard(p, cfg, state, md, universe, None, {}, status)
    dash = json.loads(p.dashboard.read_text())
    dash["portfolio"]["kind"] = "tracker"
    dash["summary"]["avg_share_value"] = dash["summary"]["avg_share_return_pct"] = None
    dash["picks"] = []
    p.dashboard.write_text(json.dumps(dash))
    return 0
