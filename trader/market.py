"""The day's league table: every FTSE 350 company, biggest riser to biggest faller.

For looking at only. Nothing here is used to score, buy or sell. Unlike the FTSE 350
portfolio's ranking it includes the investment trusts and other funds. Moves are from one closing
price to the next, in the currency the share is quoted in, before dividends, so they
match what newspapers and share price sites show.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, universe

log = logging.getLogger(__name__)

INDEX_350 = universe.INDEXES["350"][2]
INDEX_100 = universe.INDEXES["100"][2]
PERIODS = {"day": 1, "week": 5, "month": 20}


def members(data_dir: Path) -> list[dict]:
    """The stored FTSE 100 and FTSE 250 lists together, funds included. The portfolio
    runs have just refreshed them from Wikipedia."""
    out = {}
    for idx in ("100", "250"):
        for r in universe.load(data_dir / universe.INDEXES[idx][3]):
            fund = universe.tidy(r["sector"]) in universe.FUND_SECTORS
            out.setdefault(r["epic"], {**r, "index": idx, "fund": fund})
    return list(out.values())


def _finished_days(index: pd.Series) -> pd.DatetimeIndex:
    """Trading days, without today if the market hasn't closed yet."""
    days = index.dropna().index
    now = pd.Timestamp.now(tz="Europe/London")
    if len(days) and days[-1].date() == now.date() and (now.hour, now.minute) < (16, 45):
        days = days[:-1]
    return days


def table(close: pd.DataFrame, indexes: pd.DataFrame, rows: list[dict], currency: dict) -> dict:
    """Work out each share's move on the last finished day and put them in order."""
    days = _finished_days(indexes[INDEX_350])
    if len(days) < 2:
        raise RuntimeError("Not enough FTSE 350 days to work out a move.")
    close = close.reindex(days)

    def change(s: pd.Series, n: int) -> float | None:
        if len(s) <= n or pd.isna(s.iloc[-1]) or pd.isna(s.iloc[-1 - n]) or s.iloc[-1 - n] <= 0:
            return None
        return round(float(s.iloc[-1] / s.iloc[-1 - n] - 1) * 100, 2)

    shares, missing = [], []
    for r in rows:
        s = close[r["yahoo"]] if r["yahoo"] in close else pd.Series(np.nan, index=days)
        day = change(s, 1)
        # same limit as data.quality_check: a price that halves or doubles is suspect
        if day is None or not -50 <= day <= 100:
            missing.append(r["epic"])
            continue
        shares.append({"epic": r["epic"], "name": r["name"], "industry": "Funds" if r["fund"] else r["industry"],
                       "index": r["index"], "price": round(float(s.iloc[-1]), 4),
                       "currency": currency.get(r["yahoo"]),
                       **{k: change(s, n) for k, n in PERIODS.items()}})
    shares.sort(key=lambda x: (-x["day"], x["epic"]))
    return {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "date": days[-1].strftime("%Y-%m-%d"),
        "indexes": {k: change(indexes[sym].reindex(days), 1) if sym in indexes else None
                    for k, sym in (("100", INDEX_100), ("350", INDEX_350))},
        "shares": shares, "missing": sorted(missing),
    }


def price_history(close: pd.DataFrame, last_day: str, rows: list[dict], currency: dict) -> dict:
    """About six months of closing prices per share, for the chart behind each row.
    Kept in its own file because the page only loads it when a share is tapped."""
    close = close.loc[:last_day].dropna(how="all")
    return {"dates": [d.strftime("%Y-%m-%d") for d in close.index],
            "currency": {r["epic"]: currency.get(r["yahoo"]) for r in rows},
            "close": {r["epic"]: [None if pd.isna(v) else float(f"{v:.5g}") for v in close[r["yahoo"]]]
                      for r in rows if r["yahoo"] in close}}


def build(data_dir: Path, out: Path) -> str:
    """Download the closing prices and save the table for the dashboard."""
    import yfinance as yf

    rows = members(data_dir)
    symbols = [r["yahoo"] for r in rows]
    currency = data._load_currencies(symbols, data_dir / "currencies.json", [])
    raw = yf.download(symbols + [INDEX_350, INDEX_100], period="6mo", interval="1d",
                      auto_adjust=False, group_by="column", threads=True, progress=False)
    if raw is None or raw.empty:
        raise RuntimeError("No data returned from Yahoo Finance.")
    raw.index = pd.to_datetime(raw.index).tz_localize(None).normalize()
    close = raw["Close"]
    stocks = close.reindex(columns=[s for s in symbols if s in close])
    stocks = data.fix_pence_glitches(stocks * data.unit_shift_factors(stocks))
    result = table(stocks, close[[c for c in (INDEX_350, INDEX_100) if c in close]], rows, currency)

    # Keep the last good table rather than swap it for an older or half-empty one.
    if len(result["shares"]) < 0.9 * len(rows):
        raise RuntimeError(f"Only {len(result['shares'])} of {len(rows)} shares had a price.")
    if out.exists() and json.loads(out.read_text()).get("date", "") > result["date"]:
        return f"Prices only go to {result['date']}; kept the newer table."
    out.write_text(json.dumps(result, allow_nan=False))
    out.with_name("prices.json").write_text(json.dumps(price_history(stocks, result["date"], rows, currency), allow_nan=False))
    return f"{len(result['shares'])} shares in order for {result['date']}."
