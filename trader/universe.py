"""FTSE 100 constituents: a stored list, refreshed from Wikipedia when possible."""
from __future__ import annotations

import csv
import logging
from pathlib import Path

log = logging.getLogger(__name__)

INDUSTRY_OF_SECTOR = {
    "Investment Banking and Brokerage Services": "Financials",
    "Non-life Insurance": "Financials",
    "Life Insurance": "Financials",
    "Banks": "Financials",
    "Closed End Investments": "Financials",
    "Finance and Credit Services": "Financials",
    "Industrial Metals and Mining": "Basic Materials",
    "Precious Metals and Mining": "Basic Materials",
    "Chemicals": "Basic Materials",
    "Food Producers": "Consumer Staples",
    "Tobacco": "Consumer Staples",
    "Beverages": "Consumer Staples",
    "Personal Care, Drug and Grocery Stores": "Consumer Staples",
    "Pharmaceuticals and Biotechnology": "Health Care",
    "Medical Equipment and Services": "Health Care",
    "Software and Computer Services": "Technology",
    "Technology Hardware and Equipment": "Technology",
    "Telecommunications Service Providers": "Telecommunications",
    "Aerospace and Defense": "Industrials",
    "Construction and Materials": "Industrials",
    "General Industrials": "Industrials",
    "Industrial Support Services": "Industrials",
    "Electronic and Electrical Equipment": "Industrials",
    "Industrial Engineering": "Industrials",
    "Industrial Transportation": "Industrials",
    "Household Goods and Home Construction": "Consumer Discretionary",
    "Personal Goods": "Consumer Discretionary",
    "Consumer Services": "Consumer Discretionary",
    "Travel and Leisure": "Consumer Discretionary",
    "Leisure Goods": "Consumer Discretionary",
    "Retailers": "Consumer Discretionary",
    "Media": "Consumer Discretionary",
    "Automobiles and Parts": "Consumer Discretionary",
    "Non-Renewable Energy": "Energy",
    "Renewable Energy": "Energy",
    "Gas, Water and Multi-utilities": "Utilities",
    "Electricity": "Utilities",
    "Real Estate Investment Trusts": "Real Estate",
    "Real Estate Investment and Services": "Real Estate",
}

FIELDS = ["epic", "yahoo", "name", "sector", "industry"]

# Funds that hold other companies' shares rather than run a business.
FUND_SECTORS = {"investment trusts", "closed end investments", "equity investments",
                "collective investments", "hedge funds", "equity investment instruments"}

# Older or differently written sector names (as seen on Wikipedia's FTSE 250 page).
ALIASES = {
    "financial services": "Financials", "general financial": "Financials", "banking": "Financials",
    "nonlife insurance": "Financials", "life insurance": "Financials",
    "support services": "Industrials", "industrial goods and services": "Industrials",
    "construction and materials": "Industrials", "construction": "Industrials",
    "engineering and construction": "Industrials", "aerospace and defence": "Industrials",
    "aerospace and defense": "Industrials", "electronic and electrical equipment": "Industrials",
    "containers and packaging": "Industrials", "industrials": "Industrials",
    "industrial transportation": "Industrials",
    "travel and leisure": "Consumer Discretionary", "household goods and home construction": "Consumer Discretionary",
    "home construction": "Consumer Discretionary", "retail": "Consumer Discretionary",
    "retailers": "Consumer Discretionary", "consumer digital services": "Consumer Discretionary",
    "media": "Consumer Discretionary", "general retailers": "Consumer Discretionary",
    "oil and gas producers": "Energy", "oil, gas and coal": "Energy", "energy": "Energy",
    "alternative energy": "Energy",
    "software and computer services": "Technology", "technology": "Technology",
    "health care": "Health Care",
    "food and drug retailers": "Consumer Staples", "consumer staples": "Consumer Staples",
    "food, beverage and tobacco": "Consumer Staples", "food and drink": "Consumer Staples",
    "personal products": "Consumer Staples", "food producers": "Consumer Staples",
    "real estate investment and services": "Real Estate", "real estate": "Real Estate",
    "real estate investment trusts": "Real Estate",
    "telecomms": "Telecommunications", "telecommunications": "Telecommunications",
    "gas, water and multiutilities": "Utilities", "gas, water and multi-utilities": "Utilities",
    "basic resources": "Basic Materials", "chemicals": "Basic Materials",
}


def tidy(s: str) -> str:
    return " ".join((s or "").replace("&", "and").lower().split())


def industry_for(sector: str) -> str:
    if sector in INDUSTRY_OF_SECTOR:
        return INDUSTRY_OF_SECTOR[sector]
    t = tidy(sector)
    for k, v in INDUSTRY_OF_SECTOR.items():
        if tidy(k) == t:
            return v
    return ALIASES.get(t, "Unclassified")

INDEXES = {
    # name: (Wikipedia page, sensible member count range, Yahoo index symbol, file)
    "100": ("https://en.wikipedia.org/wiki/FTSE_100_Index", (95, 105), "^FTSE", "universe.csv"),
    "250": ("https://en.wikipedia.org/wiki/FTSE_250_Index", (235, 265), "^FTMC", "universe_250.csv"),
    "350": (None, (300, 365), "^FTLC", "universe_350.csv"),  # 100 + 250, funds left out
}


def build_350(data_dir: Path) -> tuple[list[dict], str]:
    """FTSE 350 = FTSE 100 + FTSE 250, without investment trusts and other funds."""
    rows, msgs = [], []
    for idx in ("100", "250"):
        r, m = refresh_from_wikipedia(data_dir / INDEXES[idx][3], idx)
        rows += r
        msgs.append(m)
    seen, out, funds = set(), [], 0
    for r in rows:
        if r["epic"] in seen:
            continue
        seen.add(r["epic"])
        if tidy(r["sector"]) in FUND_SECTORS:
            funds += 1
            continue
        r = dict(r, industry=industry_for(r["sector"]), sector=tidy(r["sector"]).capitalize())
        out.append(r)
    save(data_dir / INDEXES["350"][3], out)
    return out, " ".join(msgs) + f" FTSE 350 without {funds} funds: {len(out)} companies."


def normalise_sector(raw: str) -> str:
    s = (raw or "").strip()
    if s.startswith("Pharmaceuticals"):
        return "Pharmaceuticals and Biotechnology"
    return s


def yahoo_symbol(epic: str) -> str:
    return epic.strip().rstrip(".").replace(".", "-") + ".L"


def load(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def save(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in sorted(rows, key=lambda r: r["epic"]):
            w.writerow({k: r[k] for k in FIELDS})


def refresh_from_wikipedia(path: Path, index: str = "100") -> tuple[list[dict], str]:
    """Try to update the list. Keeps the stored list if anything looks wrong."""
    url, (lo, hi), _, _ = INDEXES[index]
    current = load(path) if path.exists() else []
    try:
        import io

        import pandas as pd
        import requests

        html = requests.get(
            url,
            headers={"User-Agent": "ftse-paper-trader (educational project)"},
            timeout=30,
        ).text
        tables = pd.read_html(io.StringIO(html))
        table = next(
            t for t in tables
            if {"Company", "Ticker"}.issubset({str(c) for c in t.columns}) and len(t) >= lo
        )
        sector_col = next((c for c in table.columns if "Sector" in str(c) or "Industry" in str(c)), None)
    except Exception as exc:  # network, layout change, etc.
        return current, f"Constituent refresh skipped ({exc.__class__.__name__}); using stored list."

    if not lo <= len(table) <= hi:
        return current, f"Constituent refresh rejected: {len(table)} rows looked wrong; using stored list."

    known = {r["epic"]: r for r in current}
    rows = []
    for _, t in table.iterrows():
        epic = str(t["Ticker"]).strip().rstrip(".")
        sector = normalise_sector(str(t[sector_col])) if sector_col is not None else ""
        if epic in known and not sector:
            sector = known[epic]["sector"]
        industry = industry_for(sector)
        rows.append({
            "epic": epic, "yahoo": yahoo_symbol(epic), "name": str(t["Company"]).strip(),
            "sector": sector or "Unclassified", "industry": industry,
        })

    added = sorted({r["epic"] for r in rows} - set(known))
    removed = sorted(set(known) - {r["epic"] for r in rows})
    if added or removed:
        save(path, rows)
        return rows, f"Constituents updated. Joined: {', '.join(added) or 'none'}. Left: {', '.join(removed) or 'none'}."
    return current, "Constituents unchanged."


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="100", choices=list(INDEXES))
    a = ap.parse_args()
    root = Path(__file__).resolve().parent.parent / "data"
    if a.index == "350":
        rows, msg = build_350(root)
    else:
        rows, msg = refresh_from_wikipedia(root / INDEXES[a.index][3], a.index)
    print(msg, len(rows), "members")
    unclassified = [r["epic"] for r in rows if r["industry"] == "Unclassified"]
    print("Unclassified:", unclassified)
    if not rows:
        raise SystemExit(1)
