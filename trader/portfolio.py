"""The pretend-money portfolio: one trading day at a time.

Order of events each trading day:
 1. Dividends go to shares held overnight (ex-dividend date).
 2. Orders decided yesterday are filled at today's OPENING price, with costs.
 3. Everything is valued at today's close.
 4. Today's scores are worked out from data up to today's close.
 5. New sell and buy orders are decided; they fill at tomorrow's open.
Deciding after the close and filling next morning means the system never trades
at a price it could not really have got.
"""
from __future__ import annotations

import math

import pandas as pd

from .factors import mover_reason, reason


def new_state(cfg: dict) -> dict:
    return {
        "starting_cash": cfg["starting_cash_gbp"], "cash": float(cfg["starting_cash_gbp"]),
        "start_date": None, "last_date": None, "positions": {}, "pending": [],
        "benchmark_units": None, "dividends_received": 0.0, "costs_paid": 0.0,
        "days_processed": 0,
    }


def _price(df: pd.DataFrame, sym: str, d) -> float | None:
    try:
        v = df.at[d, sym]
    except KeyError:
        return None
    return None if v is None or not math.isfinite(v) or v <= 0 else float(v)


def _last_close(md, sym, d) -> float | None:
    if sym not in md.close.columns:
        return None
    s = md.close[sym].loc[:d].dropna()
    return float(s.iloc[-1]) if len(s) else None


def portfolio_value(state, md, d) -> tuple[float, float]:
    invested = 0.0
    for sym, p in state["positions"].items():
        px = _last_close(md, sym, d) or p["entry_price"]
        invested += p["units"] * px
    return state["cash"] + invested, invested


def _trade_row(d, side, sym, p, units, price, gross, costs, why, cash_after):
    return {
        "date": d.strftime("%Y-%m-%d"), "side": side, "symbol": sym,
        "name": p.get("name", sym), "sector": p.get("sector", ""), "units": round(units, 4),
        "price": round(price, 4), "value_gbp": round(gross, 2), "costs_gbp": round(costs, 2),
        "reason": why, "cash_after": round(cash_after, 2),
    }


def step(state: dict, md, ind, date, universe: dict, cfg: dict, scores: pd.DataFrame | None) -> dict:
    """Run one trading day. `scores` is None when today's data failed quality checks:
    then existing orders are still filled and valued, but nothing new is decided."""
    d = pd.Timestamp(date)
    trades, notes = [], []
    if state["start_date"] is None:
        state["start_date"] = d.strftime("%Y-%m-%d")
        state["benchmark_units"] = state["starting_cash"] / float(md.index.loc[d])

    # 1. Dividends on shares held overnight.
    for sym, p in state["positions"].items():
        if sym in md.dividends.columns:
            dv = md.dividends.at[d, sym] if d in md.dividends.index else 0.0
            if dv and dv > 0:
                cash = p["units"] * float(dv)
                state["cash"] += cash
                state["dividends_received"] += cash
                p["dividends"] = p.get("dividends", 0.0) + cash
                notes.append(f"Dividend £{cash:.2f} from {p['name']}")

    # 2. Fill yesterday's orders at today's open. Sells first to free up cash.
    still_pending = []
    for order in sorted(state["pending"], key=lambda o: o["side"] != "SELL"):
        sym = order["symbol"]
        px = _price(md.open, sym, d)
        if px is None:  # no opening price recorded: use the close instead
            px = _price(md.close, sym, d)
        if px is None:
            order["age"] += 1
            if order["age"] <= cfg["pending_order_max_days"]:
                still_pending.append(order)
            else:
                notes.append(f"Cancelled {order['side']} {sym}: no price for {order['age']} days")
            continue
        if order["side"] == "SELL":
            p = state["positions"].pop(sym, None)
            if p is None:
                continue
            gross = p["units"] * px
            costs = gross * cfg["spread_pct"] + cfg["commission_gbp"]
            state["cash"] += gross - costs
            state["costs_paid"] += costs
            pnl = gross - costs - p["cost_gbp"] + p.get("dividends", 0.0)
            why = f"{order['reason']} (P/L £{pnl:+.2f})"
            trades.append(_trade_row(d, "SELL", sym, p, p["units"], px, gross, costs, why, state["cash"]))
        else:
            if sym in state["positions"]:
                continue
            amount = min(order["amount_gbp"], state["cash"] - cfg["commission_gbp"])
            if amount < cfg["min_trade_gbp"]:
                notes.append(f"Skipped buy of {sym}: not enough cash")
                continue
            # amount covers the shares plus stamp duty and spread
            per_share = px * (1 + cfg["spread_pct"] + cfg["stamp_duty_pct"])
            units = amount / per_share
            gross = units * px
            costs = amount - gross + cfg["commission_gbp"]
            state["cash"] -= amount + cfg["commission_gbp"]
            state["costs_paid"] += costs
            info = universe.get(sym, {})
            p = {
                "units": units, "entry_price": px, "entry_date": d.strftime("%Y-%m-%d"),
                "cost_gbp": amount + cfg["commission_gbp"], "name": info.get("name", sym),
                "sector": info.get("sector", "Unclassified"), "industry": info.get("industry", "Unclassified"),
                "peak": px, "dividends": 0.0, "entry_score": order.get("score"),
                "entry_rank": order.get("rank"),
            }
            state["positions"][sym] = p
            trades.append(_trade_row(d, "BUY", sym, p, units, px, gross, costs, order["reason"], state["cash"]))
    state["pending"] = still_pending

    # 3. Value at today's close.
    for sym, p in state["positions"].items():
        px = _last_close(md, sym, d)
        if px:
            p["last_price"] = px
            p["peak"] = max(p["peak"], px)
    total, invested = portfolio_value(state, md, d)
    bench = state["benchmark_units"] * float(md.index.loc[d])
    # "Average FTSE share": £ value of the same money spread equally over every
    # member, rebalanced daily. The fair yardstick for "did our picks beat the rest?"
    if state.get("avg_share_value") is None:
        state["avg_share_value"] = float(state["starting_cash"])
    else:
        pos = md.index.index.get_loc(d)
        if pos > 0:
            prev = md.index.index[pos - 1]
            members = [s for s in universe if s in md.adj.columns]
            r = (md.adj.loc[d, members] / md.adj.loc[prev, members] - 1).dropna()
            r = r[(r > -0.5) & (r < 1.0)]
            if len(r) >= 50:
                state["avg_share_value"] *= 1 + float(r.mean())

    # 4-5. Decide tomorrow's orders.
    if scores is not None:
        _decide(state, md, d, universe, cfg, scores, total, notes)

    state["last_date"] = d.strftime("%Y-%m-%d")
    state["days_processed"] += 1
    history = {
        "date": state["last_date"], "value": round(total, 2), "cash": round(state["cash"], 2),
        "invested": round(invested, 2), "ftse_value": round(bench, 2),
        "ftse_index": round(float(md.index.loc[d]), 2), "holdings": len(state["positions"]),
        "avg_share_value": round(state["avg_share_value"], 2),
    }
    return {"trades": trades, "history": history, "notes": notes}


def _held_days(md, since, d) -> int:
    return len(md.index.loc[pd.Timestamp(since):d]) - 1


def _decide(state, md, d, universe, cfg, scores, total, notes):
    """Top-N strategy: hold the N best-scored shares; review each one after
    `hold_days`; stop-loss and take-profit apply at any time."""
    pending_syms = {o["symbol"] for o in state["pending"]}
    held = state["positions"]
    cooldown = state.setdefault("cooldown", {})
    ranks = scores["rank"]
    sells = {}

    for sym, p in held.items():
        if sym in pending_syms:
            continue
        px = p.get("last_price", p["entry_price"])
        change = px / p["entry_price"] - 1
        if change <= -cfg["stop_loss_pct"]:
            sells[sym] = f"Stop-loss: down {-change:.0%}"
        elif cfg.get("take_profit_pct") and change >= cfg["take_profit_pct"]:
            sells[sym] = f"Take-profit: up {change:.0%}"
        elif sym not in universe:
            sells[sym] = "Left the FTSE 100"
        elif _held_days(md, p.get("review_from", p["entry_date"]), d) >= cfg["hold_days"] and sym in ranks:
            r = int(ranks[sym])
            if r <= cfg["keep_rank"]:
                p["review_from"] = d.strftime("%Y-%m-%d")
                notes.append(f"Review: keeping {p['name']} (now ranked #{r})")
            else:
                sells[sym] = f"{cfg['hold_days']}-day review: dropped to rank #{r}"

    expected_cash = state["cash"]
    for sym, why in sells.items():
        p = held[sym]
        expected_cash += p["units"] * p.get("last_price", p["entry_price"]) * (1 - cfg["spread_pct"]) - cfg["commission_gbp"]
        state["pending"].append({"side": "SELL", "symbol": sym, "reason": why,
                                 "created": d.strftime("%Y-%m-%d"), "age": 0})
        cooldown[sym] = d.strftime("%Y-%m-%d")

    staying = [s for s in held if s not in sells]
    buying = [o for o in state["pending"] if o["side"] == "BUY"]
    for o in buying:
        expected_cash -= o["amount_gbp"] + cfg["commission_gbp"]
    slots = cfg["top_n"] - len(staying) - len(buying)
    if slots <= 0:
        return

    per_sector = {}
    for s in staying + [o["symbol"] for o in buying]:
        sec = universe.get(s, held.get(s, {})).get("sector", "Unclassified")
        per_sector[sec] = per_sector.get(sec, 0) + 1

    # Each slot gets an equal share of the portfolio (less the cash buffer).
    target = total * (1 - cfg["cash_buffer_pct"]) / cfg["top_n"]
    for sym, row in scores.iterrows():
        if slots <= 0:
            break
        if sym in held or sym in pending_syms or sym not in universe:
            continue
        if row["score"] < cfg.get("min_buy_score", 0):
            break
        last_sold = cooldown.get(sym)
        if last_sold and _held_days(md, last_sold, d) < cfg["rebuy_cooldown_days"]:
            continue
        sec = universe[sym]["sector"]
        if per_sector.get(sec, 0) >= cfg["max_per_sector"]:
            continue
        amount = min(target, expected_cash - cfg["commission_gbp"])
        if amount < cfg["min_trade_gbp"]:
            notes.append("Not enough cash to fill an empty slot")
            break
        state["pending"].append({
            "side": "BUY", "symbol": sym, "amount_gbp": round(amount, 2), "score": float(row["score"]),
            "rank": int(row["rank"]),
            "reason": f"Bought: ranked #{int(row['rank'])}, "
                      + (mover_reason(row) if any(k.startswith("mv") for k in cfg["weights"]) else reason(row)),
            "created": d.strftime("%Y-%m-%d"), "age": 0,
        })
        per_sector[sec] = per_sector.get(sec, 0) + 1
        expected_cash -= amount + cfg["commission_gbp"]
        slots -= 1
