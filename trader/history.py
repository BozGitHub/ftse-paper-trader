"""Download the full daily price history Yahoo has for every FTSE 350 member
(investment trusts included), the main FTSE indexes and the pound's exchange rates.
One CSV per share, plus a summary list.

    python -m trader.history --out history
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from . import universe
from .data import unit_shift_factors

WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(10)), *(f"LPT{i}" for i in range(10))}

EXTRA = {
    "^FTSE": ("FTSE 100 index", "Index"),
    "^FTMC": ("FTSE 250 index", "Index"),
    "^FTLC": ("FTSE 350 index", "Index"),
    "GBPUSD=X": ("Pound to US dollar (daily)", "Currency"),
    "EURGBP=X": ("Euro to pound (daily)", "Currency"),
}

README = r"""UK share price and economic history
================================

Downloaded {date}. For personal research only.

Folders
-------
Shares\FTSE 100\, Shares\FTSE 250\
    One file per company, named by its London ticker (BP.csv, BT-A.csv ...).
    Columns: Date, Open, High, Low, Close, Adj Close, Volume, Dividends, Stock Splits
    Most London shares are priced in PENCE: divide by 100 for pounds. A few are in
    GBP, USD or EUR - see the currency column in summary.csv.
    "Adj Close" is adjusted for dividends and splits: use it to work out returns.
Indexes and currencies\
    FTSE 100, 250, 350 and All-Share indexes, and daily exchange rates.
UK economy\
    Bank of England rates.csv - base rate, SONIA, gilt yields (5, 10, 20 year),
        mortgage rates and approvals, sterling index, $ and EUR per pound (monthly).
    US rates and OECD confidence.csv - US interest rates and yields, UK consumer and
        business confidence, UK house prices, UK 10-year yield back to 1960 (monthly).
    Inflation (CPI, CPIH, RPI), GDP, unemployment, employment, wages, retail sales
        and government debt from the Office for National Statistics.
World markets\
    S&P 500, Nasdaq, DAX, Euro Stoxx 50, Nikkei, Hang Seng, VIX, US 10-year yield,
    US dollar index.
Commodities\
    Brent and WTI oil, natural gas, gold, silver, copper, Bitcoin.

summary.csv lists every company file: name, index, sector, currency, date range.
summary of economy and markets.csv explains every other file: units, how often it
is published and where it came from.

Things to know
--------------
- Only today's FTSE 350 members are included. Companies that were taken over or
  delisted are missing, so long-run results look better than reality.
- Older data (1990s and before) can have gaps or odd values. Yahoo's old records
  sometimes switch between pounds and pence (or slip by x10) for a while; those
  jumps have been detected and corrected, so every file uses one unit throughout.
- Princes Group is saved as PRN_.csv because Windows doesn't allow "PRN" as a name.

Updating
--------
Everything is refreshed every Saturday. Double-click "Update data.bat" to fetch
the latest copy. The two files in UK economy that come from the Bank of England
and the St Louis Fed are refreshed when you ask Claude to fetch them again.
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="history")
    a = ap.parse_args(argv)
    import yfinance as yf

    root = Path(__file__).resolve().parent.parent / "data"
    members = {}
    for idx, fname in (("FTSE 100", "universe.csv"), ("FTSE 250", "universe_250.csv")):
        for r in universe.load(root / fname):
            members.setdefault(r["yahoo"], {**r, "index": idx})
    out = Path(a.out)
    for sub in ("Shares/FTSE 100", "Shares/FTSE 250", "Indexes and currencies"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    symbols = list(members) + list(EXTRA)
    rows = []
    for i in range(0, len(symbols), 50):
        batch = symbols[i:i + 50]
        raw = yf.download(batch, period="max", interval="1d", auto_adjust=False, actions=True,
                          group_by="ticker", threads=True, progress=False)
        for sym in batch:
            try:
                df = raw[sym].dropna(how="all", subset=["Open", "High", "Low", "Close"])
            except KeyError:
                df = pd.DataFrame()
            if df.empty:
                rows.append({"file": "", "yahoo": sym, "name": members.get(sym, {}).get("name", EXTRA.get(sym, ("",))[0]),
                             "note": "no data from Yahoo"})
                continue
            df.index = pd.to_datetime(df.index).tz_localize(None).date
            df.index.name = "Date"
            cols = [c for c in ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"] if c in df]
            df = df[cols].copy()
            if sym not in EXTRA or sym.startswith("^"):
                # undo pounds/pence (and stray x10) switches in Yahoo's old data
                f = unit_shift_factors(df[["Close"]])["Close"]
                for c in ("Open", "High", "Low", "Close", "Adj Close", "Dividends"):
                    if c in df:
                        df[c] = df[c] * f
            if sym in EXTRA:
                name, kind = EXTRA[sym]
                fname = f"Indexes and currencies/{name}.csv"
                info = {"name": name, "index": kind, "sector": "", "epic": sym}
            else:
                info = members[sym]
                base = sym.removesuffix(".L")
                if base.upper() in WINDOWS_RESERVED:  # e.g. PRN can't be a file name on Windows
                    base += "_"
                fname = f"Shares/{info['index']}/{base}.csv"
            df.to_csv(out / fname, float_format="%.6g")
            cur = ""
            if sym not in EXTRA:
                try:
                    cur = yf.Ticker(sym).fast_info["currency"]
                except Exception:
                    pass
            rows.append({"file": fname, "yahoo": sym, "name": info["name"], "index": info["index"],
                         "sector": info.get("sector", ""), "currency": cur,
                         "first_date": str(df.index[0]), "last_date": str(df.index[-1]), "days": len(df)})
        time.sleep(1)
    summary = pd.DataFrame(rows).sort_values(["index", "name"])
    summary.to_csv(out / "summary.csv", index=False)
    (out / "README.txt").write_text(README.format(date=pd.Timestamp.utcnow().strftime("%d %B %Y")))
    got = summary["days"].notna().sum()
    print(f"{got} files written; earliest {summary['first_date'].min()}; {summary['days'].sum():.0f} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
