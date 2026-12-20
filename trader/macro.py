"""Economic and market history that moves UK shares: interest rates, gilt yields,
inflation, growth, jobs, confidence, commodities and overseas markets.

Each series is saved as Date,Value (or full daily prices for markets), plus a
summary list. Anything a source refuses is listed as missing, not guessed.

    python -m trader.macro --out history
"""
from __future__ import annotations

import argparse
import io
import time
from pathlib import Path

import pandas as pd
import requests

UA = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/131.0 Safari/537.36",
    "Accept": "text/csv,text/html,application/json;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-GB,en;q=0.9",
}


def _get(url: str, tries: int = 3, timeout: int = 90) -> requests.Response:
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, headers=UA, timeout=timeout)
            r.raise_for_status()
            return r
        except Exception as exc:
            last = exc
            time.sleep(3 * (i + 1))
    raise last

# Bank of England database (daily/monthly): code -> (file name, description, units)
BOE = {
    "IUDBEDR": ("Bank Rate", "Bank of England base rate", "% a year"),
    "IUDSOIA": ("SONIA", "Sterling overnight interest rate (SONIA)", "% a year"),
    "IUDSNPY": ("Gilt yield 5 year", "UK government 5-year nominal par yield", "%"),
    "IUDMNPY": ("Gilt yield 10 year", "UK government 10-year nominal par yield", "%"),
    "IUDLNPY": ("Gilt yield 20 year", "UK government 20-year nominal par yield", "%"),
    "IUMBV34": ("Mortgage rate 2yr fixed 75pc", "2-year fixed mortgage rate, 75% loan-to-value", "%"),
    "IUMTLMV": ("Mortgage rate standard variable", "Standard variable mortgage rate", "%"),
    "LPMVTVX": ("Mortgage approvals", "Number of mortgage approvals for house purchase", "number"),
}

# Office for National Statistics time series: (dataset path, code) -> (file, description, units)
ONS = {
    ("/economy/inflationandpriceindices/timeseries/d7g7/mm23", "D7G7"): ("Inflation CPI", "CPI annual inflation rate", "%"),
    ("/economy/inflationandpriceindices/timeseries/l55o/mm23", "L55O"): ("Inflation CPIH", "CPIH annual inflation rate", "%"),
    ("/economy/inflationandpriceindices/timeseries/czbh/mm23", "CZBH"): ("Inflation RPI", "RPI annual inflation rate", "%"),
    ("/economy/grossdomesticproductgdp/timeseries/ihyq/qna", "IHYQ"): ("GDP growth quarterly", "Real GDP growth, quarter on quarter", "%"),
    ("/economy/grossdomesticproductgdp/timeseries/ihyr/qna", "IHYR"): ("GDP growth annual", "Real GDP growth, year on year", "%"),
    ("/economy/grossdomesticproductgdp/timeseries/ecy2/mgdp", "ECY2"): ("GDP monthly index", "Monthly GDP index (2019=100)", "index"),
    ("/employmentandlabourmarket/peoplenotinwork/unemployment/timeseries/mgsx/lms", "MGSX"): ("Unemployment rate", "Unemployment rate, 16+", "%"),
    ("/employmentandlabourmarket/peopleinwork/employmentandemployeetypes/timeseries/lf24/lms", "LF24"): ("Employment rate", "Employment rate, 16-64", "%"),
    ("/employmentandlabourmarket/peopleinwork/earningsandworkinghours/timeseries/kac3/lms", "KAC3"): ("Wage growth", "Average weekly earnings growth, 3-month average yoy", "%"),
    ("/businessindustryandtrade/retailindustry/timeseries/j5ek/drsi", "J5EK"): ("Retail sales volume", "Retail sales volume index", "index"),
    ("/economy/governmentpublicsectorandtaxes/publicsectorfinance/timeseries/hf6x/pusf", "HF6X"): ("Public debt pct GDP", "Public sector net debt, % of GDP", "%"),
    ("/economy/inflationandpriceindices/timeseries/ghip/ppi", "GHIP"): ("Manufacturing input prices", "PPI input prices: materials and fuels bought by manufacturers (2015=100)", "index"),
    ("/economy/grossdomesticproductgdp/timeseries/cafu/qna", "CAFU"): ("Change in inventories", "Change in inventories incl. alignment adjustment, real terms (CVM), quarterly", "GBP m"),
}

# St Louis Fed (FRED) - free CSV, includes long OECD series for the UK and key US ones.
FRED = {
    "IRLTLT01GBM156N": ("UK long-term interest rate", "UK 10-year government bond yield, monthly (OECD)", "%"),
    "IR3TIB01GBM156N": ("UK 3-month interest rate", "UK 3-month interbank rate (OECD)", "%"),
    "GBRCPIALLMINMEI": ("UK CPI index OECD", "UK consumer price index (OECD)", "index"),
    "CSCICP03GBM665S": ("UK consumer confidence", "UK consumer confidence (OECD, 100 = average)", "index"),
    "BSCICP03GBM665S": ("UK business confidence", "UK business confidence (OECD, 100 = average)", "index"),
    "LRHUTTTTGBM156S": ("UK unemployment OECD", "UK unemployment rate (OECD, long history)", "%"),
    "DGS10": ("US 10-year yield", "US 10-year Treasury yield", "%"),
    "DGS2": ("US 2-year yield", "US 2-year Treasury yield", "%"),
    "FEDFUNDS": ("US interest rate", "US Federal funds rate", "%"),
    "T10Y2Y": ("US yield curve 10y-2y", "US 10-year minus 2-year yield", "% points"),
    "VIXCLS": ("VIX fear index", "US stock market volatility index (VIX)", "index"),
    "BAMLH0A0HYM2": ("US high-yield credit spread", "US junk bond spread over Treasuries", "% points"),
    "DCOILBRENTEU": ("Brent oil spot", "Brent crude oil spot price", "$ a barrel"),
    "UMCSENT": ("US consumer sentiment", "University of Michigan consumer sentiment", "index"),
    "CPIAUCSL": ("US CPI index", "US consumer price index", "index"),
}

# Yahoo Finance markets (full daily prices)
YAHOO = {
    "^FTAS": ("FTSE All-Share", "FTSE All-Share index"),
    "^GSPC": ("S&P 500", "US S&P 500 index"),
    "^IXIC": ("Nasdaq", "US Nasdaq Composite"),
    "^STOXX50E": ("Euro Stoxx 50", "Eurozone top 50 shares"),
    "^GDAXI": ("DAX", "German DAX index"),
    "^N225": ("Nikkei 225", "Japan Nikkei 225"),
    "^HSI": ("Hang Seng", "Hong Kong Hang Seng"),
    "^VIX": ("VIX", "US volatility (fear) index"),
    "^TNX": ("US 10-year yield (Yahoo)", "US 10-year Treasury yield x10"),
    "DX-Y.NYB": ("US dollar index", "US dollar against major currencies"),
    "BZ=F": ("Brent crude oil", "Brent crude oil futures, $ a barrel"),
    "CL=F": ("WTI crude oil", "US crude oil futures, $ a barrel"),
    "NG=F": ("Natural gas", "US natural gas futures"),
    "GC=F": ("Gold", "Gold futures, $ an ounce"),
    "SI=F": ("Silver", "Silver futures, $ an ounce"),
    "HG=F": ("Copper", "Copper futures, $ a pound"),
    "EURUSD=X": ("Euro to dollar", "Euro to US dollar"),
    "GBPJPY=X": ("Pound to yen", "Pound to Japanese yen"),
    "BTC-USD": ("Bitcoin", "Bitcoin in US dollars"),
}


def _boe(code: str) -> pd.DataFrame:
    url = ("https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp?csv.x=yes"
           f"&Datefrom=01/Jan/1950&Dateto=now&SeriesCodes={code}&CSVF=TN&UsingCodes=Y&VPD=Y&VFD=N")
    text = _get(url).text
    lines = text.splitlines()
    start = next((i for i, l in enumerate(lines) if l.upper().startswith("DATE")), None)
    if start is None:
        print("   BoE reply began:", text[:400].replace("\n", " | "))
        raise ValueError("Bank of England did not return a CSV")
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])))
    df = df.iloc[:, :2]
    df.columns = ["Date", "Value"]
    df["Date"] = pd.to_datetime(df["Date"], format="%d %b %Y")
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
    return df.dropna()


def _ons(path: str) -> pd.DataFrame:
    j = _get(f"https://www.ons.gov.uk{path}/data").json()
    for key, fmt in (("months", "%Y %b"), ("quarters", None), ("years", "%Y")):
        rows = j.get(key) or []
        if rows:
            break
    out = []
    for x in rows:
        d = x["date"]
        if key == "quarters":
            y, q = d.split(" Q")
            date = pd.Timestamp(int(y), 3 * int(q) - 2, 1)
        else:
            date = pd.to_datetime(d.title(), format=fmt)
        try:
            out.append((date, float(x["value"])))
        except (TypeError, ValueError):
            pass
    return pd.DataFrame(out, columns=["Date", "Value"])


def _fred(code: str) -> pd.DataFrame:
    r = _get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}", tries=1, timeout=45)
    df = pd.read_csv(io.StringIO(r.text))
    df.columns = ["Date", "Value"]
    df["Date"] = pd.to_datetime(df["Date"])
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
    return df.dropna()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="history")
    a = ap.parse_args(argv)
    root = Path(a.out)
    out = root
    for sub in ("UK economy", "World markets", "Commodities", "Indexes and currencies"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    summary = []

    def folder(source, code):
        if source == "ONS":
            return "UK economy"
        if code in ("^FTAS", "EURUSD=X", "GBPJPY=X"):
            return "Indexes and currencies"
        if code in ("BZ=F", "CL=F", "NG=F", "GC=F", "SI=F", "HG=F", "BTC-USD"):
            return "Commodities"
        return "World markets"

    def save(df, name, desc, units, source, code):
        if df is None or df.empty:
            raise ValueError("no rows")
        df = df.sort_values("Date")
        df["Date"] = pd.to_datetime(df["Date"]).dt.date
        rel = f"{folder(source, code)}/{name}.csv"
        df.to_csv(root / rel, index=False, float_format="%.6g")
        gaps = pd.Series(pd.to_datetime(df["Date"])).diff().dt.days.median()
        freq = "daily" if gaps <= 4 else "monthly" if gaps <= 40 else "quarterly" if gaps <= 100 else "yearly"
        summary.append({"file": rel, "description": desc, "units": units, "frequency": freq,
                        "source": source, "code": code, "first_date": str(df["Date"].iloc[0]),
                        "last_date": str(df["Date"].iloc[-1]), "rows": len(df)})

    def attempt(fn, name, desc, units, source, code):
        try:
            save(fn(), name, desc, units, source, code)
            print("ok  ", name)
        except Exception as exc:
            summary.append({"file": "", "description": desc, "source": source, "code": code,
                            "note": f"not available: {exc.__class__.__name__}"})
            print("FAIL", name, exc)
        time.sleep(0.5)

    # Bank of England and FRED refuse downloads from GitHub's servers; those come in
    # as the two "manual" files fetched through a normal browser (data/manual/).
    for (path, code), (name, desc, units) in ONS.items():
        attempt(lambda p=path: _ons(p), name, desc, units, "ONS", code)
    import yfinance as yf
    raw = yf.download(list(YAHOO), period="max", interval="1d", auto_adjust=False,
                      group_by="ticker", threads=True, progress=False)
    for sym, (name, desc) in YAHOO.items():
        def get(s=sym):
            df = raw[s].dropna(how="all", subset=["Open", "High", "Low", "Close"]).copy()
            df.index = pd.to_datetime(df.index).tz_localize(None)
            df = df[[c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df]]
            return df.reset_index(names="Date")
        attempt(get, name, desc, "price", "Yahoo Finance", sym)

    manual = Path(__file__).resolve().parent.parent / "data" / "manual"
    notes = {"Bank of England rates.csv": "Bank of England: base rate, SONIA, gilt yields, mortgage rates and approvals, sterling index, $ and EUR per pound",
             "US rates and OECD confidence.csv": "St Louis Fed (FRED): US interest rates and yields, UK consumer/business confidence (OECD), UK house prices (BIS), UK 10yr yield (OECD)"}
    import shutil
    for f in sorted(manual.glob("*.csv")) if manual.exists() else []:
        shutil.copy(f, root / "UK economy" / f.name)
        df = pd.read_csv(f)
        summary.append({"file": f"UK economy/{f.name}", "description": notes.get(f.name, ""), "units": "see column names",
                        "frequency": "monthly", "source": "fetched through a browser; ask Claude to refresh",
                        "code": "", "first_date": str(df.iloc[0, 0]), "last_date": str(df.iloc[-1, 0]), "rows": len(df)})
    pd.DataFrame(summary).to_csv(root / "summary of economy and markets.csv", index=False)
    ok = sum(1 for s in summary if s.get("file"))
    print(f"{ok} of {len(summary)} economic/market series saved")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
