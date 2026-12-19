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

WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(10)), *(f"LPT{i}" for i in range(10))}

EXTRA = {
    "^FTSE": ("FTSE 100 index", "Index"),
    "^FTMC": ("FTSE 250 index", "Index"),
    "^FTLC": ("FTSE 350 index", "Index"),
    "GBPUSD=X": ("Pound to US dollar", "Currency"),
    "EURGBP=X": ("Euro to pound", "Currency"),
}

README = """UK share price history
======================

Downloaded from Yahoo Finance on {date}. For personal research only.

- One file per share, named by its London ticker (BP.csv, BT-A.csv ...).
  Index and exchange-rate files are in the "_indexes and fx" folder.
- Columns: Date, Open, High, Low, Close, Adj Close, Volume, Dividends, Stock Splits
- Prices are in the currency shown in summary.csv. Most London shares are quoted in
  PENCE (GBp): divide by 100 for pounds. A few are in GBP, USD or EUR.
- "Adj Close" is adjusted for dividends and splits; use it to work out returns.
- Only today's FTSE 350 members are included. Companies that were taken over or
  delisted aren't, so long-run results look better than reality.
- Older data (1990s) can have gaps or odd values.

summary.csv lists every file with its company name, index, sector, currency,
first and last date and number of days.

The "_economy and markets" folder has interest rates, gilt yields, inflation, GDP,
jobs, confidence, commodities, currencies and overseas markets, from the Bank of
England, the ONS, the St Louis Fed (FRED) and Yahoo. Its _summary.csv explains each
file, its units, how often it is published and where it came from.

The whole folder is refreshed every Saturday. Double-click "Update data.bat" to
fetch the latest copy.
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
    (out / "_indexes and fx").mkdir(parents=True, exist_ok=True)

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
            df = df[cols]
            if sym in EXTRA:
                name, kind = EXTRA[sym]
                fname = f"_indexes and fx/{sym.strip('^').replace('=X', '')}.csv"
                info = {"name": name, "index": kind, "sector": "", "epic": sym}
            else:
                info = members[sym]
                fname = sym.removesuffix(".L")
                if fname.upper() in WINDOWS_RESERVED:  # e.g. PRN can't be a file name on Windows
                    fname += "_"
                fname += ".csv"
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
