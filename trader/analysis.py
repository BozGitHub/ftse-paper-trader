"""Did high scores lead to gains? Checks scores against what prices did 5 and 20
trading days later. Only scores old enough to have a result are counted."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .factors import FACTORS

RANK_BANDS = [(1, 5, "Top 5"), (6, 10, "6-10"), (11, 20, "11-20"), (21, 50, "21-50"), (51, 999, "51-100")]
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
        out[f"xa_{h}"] = out[f"fwd_{h}"] - out.groupby("date")[f"fwd_{h}"].transform("mean")
    out["rank"] = out.groupby("date")["score"].rank(ascending=False, method="first")
    return out


def summarise(scored: pd.DataFrame) -> dict:
    result = {"bands": [], "rank_bands": [], "factors": [], "matured": {}}
    if scored.empty or "fwd_5" not in scored:
        return result
    for h in HORIZONS:
        m = scored.dropna(subset=[f"fwd_{h}"])
        result["matured"][str(h)] = {"rows": int(len(m)), "days": int(m["date"].nunique())}
        for lo, hi, label in RANK_BANDS:
            b = m[(m["rank"] >= lo) & (m["rank"] <= hi)]
            result["rank_bands"].append({
                "horizon": h, "band": label, "n": int(len(b)),
                "avg_return_pct": round(float(b[f"fwd_{h}"].mean() * 100), 2) if len(b) else None,
                "vs_avg_share_pct": round(float(b[f"xa_{h}"].mean() * 100), 2) if len(b) else None,
                "vs_ftse_pct": round(float(b[f"xs_{h}"].mean() * 100), 2) if len(b) else None,
                "beat_avg_pct": round(float((b[f"xa_{h}"] > 0).mean() * 100), 1) if len(b) else None,
                "small_sample": bool(len(b) < 30),
            })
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


def average_share_line(scores: pd.DataFrame, dividends: pd.DataFrame, start: float) -> pd.Series:
    """The "average share" yardstick: `start` pounds spread equally over every scored
    share, rebalanced daily, dividends included.

    Worked out from the closes saved each evening, not from a fresh download. Yahoo
    sometimes changes old prices afterwards (it did for 21 December 2026), and a wrong
    old price would book a rise or fall that never happened."""
    close = scores.drop_duplicates(["date", "symbol"], keep="last").pivot(index="date", columns="symbol", values="close")
    close.index = pd.to_datetime(close.index)
    close = close.sort_index().ffill()
    paid = (dividends.reindex(columns=close.columns).fillna(0.0).cumsum()
            .reindex(close.index, method="ffill").fillna(0.0).diff().fillna(0.0))
    r = (close + paid) / close.shift(1) - 1
    r = r[(r > -0.5) & (r < 1.0)]
    return start * (1 + r.mean(axis=1).fillna(0.0)).cumprod()


def day_moves(positions: dict, trades: list[dict], md, d) -> list[dict]:
    """How many pounds each share made or lost on day `d`, best first. Together they
    add up to the portfolio's change that day: price moves, dividends and costs."""
    if d is None or d not in md.index.index:
        return []
    day = d.strftime("%Y-%m-%d")
    before = md.index.index[md.index.index < d]

    def close(sym, when):
        s = md.close[sym].loc[:when].dropna() if sym in md.close.columns else []
        return float(s.iloc[-1]) if len(s) else None

    def dividend(sym):
        v = md.dividends.at[d, sym] if sym in md.dividends.columns else 0.0
        return float(v) if np.isfinite(v) else 0.0

    out = []
    for sym, p in positions.items():
        now = p.get("last_price", p["entry_price"])
        if p["entry_date"] == day:
            pounds = p["units"] * now - p["cost_gbp"]
        else:
            prev = close(sym, before[-1]) if len(before) else None
            if prev is None:
                continue
            pounds = p["units"] * (now - prev + dividend(sym))
        out.append({"symbol": sym, "name": p["name"], "pounds": round(pounds, 2)})
    for t in trades:
        if t["date"] == day and t["side"] == "SELL":
            prev = close(t["symbol"], before[-1]) if len(before) else None
            if prev is None:
                continue
            pounds = t["units"] * (t["price"] - prev + dividend(t["symbol"])) - t["costs_gbp"]
            out.append({"symbol": t["symbol"], "name": t["name"], "pounds": round(pounds, 2), "sold": True})
    return sorted(out, key=lambda x: -x["pounds"])


def pick_results(trades: list[dict], md, members: list[str]) -> list[dict]:
    """For every share we bought: its return while held, and where that return
    ranked among all FTSE 100 members over the same days (1 = best)."""
    out, open_buys = [], {}
    last = md.dates[-1]
    for t in sorted(trades, key=lambda t: t["date"]):
        if t["side"] == "BUY":
            open_buys[t["symbol"]] = t
        elif t["side"] == "SELL" and t["symbol"] in open_buys:
            out.append(_pick(open_buys.pop(t["symbol"]), t, md, members, last))
    for b in open_buys.values():
        out.append(_pick(b, None, md, members, last))
    return sorted(out, key=lambda r: r["bought"], reverse=True)


def _pick(buy, sell, md, members, last):
    d0 = pd.Timestamp(buy["date"])
    d1 = pd.Timestamp(sell["date"]) if sell else last
    p0 = md.open.loc[d0, [m for m in members if m in md.open.columns]] if d0 in md.open.index else None
    p1 = (md.open if sell else md.close).loc[d1] if d1 in md.close.index else None
    rec = {"symbol": buy["symbol"], "name": buy.get("name", buy["symbol"]), "bought": buy["date"],
           "sold": sell["date"] if sell else None, "open": sell is None,
           "reason_sold": sell["reason"] if sell else None, "return_pct": None, "finish": None, "of": None}
    if p0 is None or p1 is None:
        return rec
    rets = (p1.reindex(p0.index) / p0 - 1).dropna()
    sym = buy["symbol"]
    if sym in rets.index:
        rec["return_pct"] = round(float(rets[sym] * 100), 2)
        rec["finish"] = int((rets > rets[sym]).sum() + 1)
        rec["of"] = int(len(rets))
        rec["avg_share_pct"] = round(float(rets.mean() * 100), 2)
    return rec
