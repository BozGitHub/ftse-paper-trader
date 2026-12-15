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


def refresh_from_wikipedia(path: Path) -> tuple[list[dict], str]:
    """Try to update the list. Keeps the stored list if anything looks wrong."""
    current = load(path)
    try:
        import io

        import pandas as pd
        import requests

        html = requests.get(
            "https://en.wikipedia.org/wiki/FTSE_100_Index",
            headers={"User-Agent": "ftse-paper-trader (educational project)"},
            timeout=30,
        ).text
        tables = pd.read_html(io.StringIO(html))
        table = next(
            t for t in tables
            if {"Company", "Ticker"}.issubset({str(c) for c in t.columns}) and len(t) >= 90
        )
        sector_col = next((c for c in table.columns if "Sector" in str(c) or "Industry" in str(c)), None)
    except Exception as exc:  # network, layout change, etc.
        return current, f"Constituent refresh skipped ({exc.__class__.__name__}); using stored list."

    if not 95 <= len(table) <= 105:
        return current, f"Constituent refresh rejected: {len(table)} rows looked wrong; using stored list."

    known = {r["epic"]: r for r in current}
    rows = []
    for _, t in table.iterrows():
        epic = str(t["Ticker"]).strip().rstrip(".")
        sector = normalise_sector(str(t[sector_col])) if sector_col is not None else ""
        if epic in known and not sector:
            sector = known[epic]["sector"]
        industry = INDUSTRY_OF_SECTOR.get(sector, "Unclassified")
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
