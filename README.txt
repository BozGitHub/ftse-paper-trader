UK share price and economic history
================================

Downloaded 19 December 2026. For personal research only.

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
