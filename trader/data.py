"""Market data: download, convert everything to pounds (GBP), and check quality."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

INDEX_SYMBOL = "^FTSE"
FX_GBPUSD = "GBPUSD=X"  # US dollars per pound
FX_EURGBP = "EURGBP=X"  # pounds per euro


@dataclass
class MarketData:
    open: pd.DataFrame          # GBP, rows = dates, columns = Yahoo symbols
    close: pd.DataFrame         # GBP, actual traded close
    adj: pd.DataFrame           # GBP, dividend-adjusted close (used for signals)
    dividends: pd.DataFrame     # GBP per share on the ex-dividend date
    index: pd.Series            # FTSE 100 index level
    currency: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    def upto(self, date) -> "MarketData":
        """A copy that cannot see anything after `date` (guards against look-ahead)."""
        d = pd.Timestamp(date)
        return MarketData(
            self.open.loc[:d], self.close.loc[:d], self.adj.loc[:d],
            self.dividends.loc[:d], self.index.loc[:d], self.currency, list(self.warnings),
        )

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.index.dropna().index


# ---------------------------------------------------------------- cleaning ---

def unit_shift_factors(close: pd.DataFrame) -> pd.DataFrame:
    """Yahoo's long London histories sometimes switch units (pounds vs pence, or a
    stray x10) for a stretch of days or for good, often after a gap. Any jump of
    more than ~8x between consecutive prices is treated as a unit change: rounded
    to the nearest power of 10 and undone. The most recent prices are taken as
    correct. Returns the multiplier to apply to every price on every day."""
    out = pd.DataFrame(1.0, index=close.index, columns=close.columns)
    for sym in close.columns:
        s = close[sym]
        s = s[(s > 0) & s.notna()]
        if len(s) < 2:
            continue
        step = np.log10(s).diff()
        k = step.where(step.abs() > 0.9, 0.0).round()
        if not k.any():
            continue
        # a jump at day t means every day BEFORE t needs scaling by 10**k
        after = k[::-1].cumsum()[::-1].shift(-1).fillna(0.0)
        out.loc[s.index, sym] = 10.0 ** after
    # days with no price take the factor of the next priced day
    return out.where(close.notna()).bfill().fillna(1.0)


def fix_pence_glitches(df: pd.DataFrame) -> pd.DataFrame:
    """Yahoo occasionally reports a London price in pounds instead of pence (or the
    reverse) for a day. Spot values about 100x away from recent prices and rescale."""
    df = df.copy()
    ref = df.rolling(10, min_periods=3).median().shift(1)
    ratio = df / ref
    too_big = (ratio >= 60) & (ratio <= 160)
    too_small = (ratio >= 1 / 160) & (ratio <= 1 / 60)
    df[too_big] = df[too_big] / 100
    df[too_small] = df[too_small] * 100
    return df


def undo_later_changes(md: MarketData, saved: pd.DataFrame, limit: float = 0.01) -> list[str]:
    """Yahoo sometimes changes or loses a past day's close (it did for 21 December 2026).
    `saved` holds the closes as they were each evening (GBP, dates x symbols). Where a
    single day now disagrees with its saved close, put the saved one back.

    Two things must NOT be undone: a share split, which moves every earlier day by the
    same amount, and a genuine correction. So the day has to stand out from the days
    either side, and the saved close has to fit those neighbours better than Yahoo's."""
    notes = []
    for sym in saved.columns.intersection(md.close.columns):
        s = saved[sym].dropna()
        s = s[s.index.isin(md.close.index)]
        now = md.close[sym].reindex(s.index)
        ratio = now / s                                 # 1.0 = unchanged since that evening
        all_days = md.close[sym].dropna()
        for i, day in enumerate(s.index):
            near = [ratio.iloc[j] for j in (i - 1, i + 1) if 0 <= j < len(s) and pd.notna(ratio.iloc[j])]
            if not near or max(near) / min(near) - 1 > limit:
                continue
            scale = sum(near) / len(near)               # not 1.0 after a split
            fixed = s.iloc[i] * scale
            around = pd.concat([all_days.loc[:day - pd.Timedelta(days=1)].tail(1),
                                all_days.loc[day + pd.Timedelta(days=1):].head(1)])
            if pd.isna(now.iloc[i]):
                other = around.index[0]
                adj = fixed * md.adj.at[other, sym] / md.close.at[other, sym]
            else:
                if abs(now.iloc[i] / fixed - 1) <= limit:
                    continue
                gap = lambda p: abs(np.log(around / p)).mean()  # noqa: E731
                if gap(fixed) >= gap(now.iloc[i]):
                    continue
                adj = md.adj.at[day, sym] * fixed / now.iloc[i]
            md.close.at[day, sym] = fixed
            md.adj.at[day, sym] = adj
            notes.append(f"{sym} {day.date()}")
    return notes


def to_gbp(df: pd.DataFrame, currency: dict, fx: pd.DataFrame, warnings: list) -> pd.DataFrame:
    out = {}
    for sym in df.columns:
        cur = currency.get(sym)
        s = df[sym]
        if cur == "GBp" or cur == "GBX":
            out[sym] = s / 100.0
        elif cur == "GBP":
            out[sym] = s
        elif cur == "USD" and FX_GBPUSD in fx:
            out[sym] = s / fx[FX_GBPUSD].reindex(s.index).ffill()
        elif cur == "EUR" and FX_EURGBP in fx:
            out[sym] = s * fx[FX_EURGBP].reindex(s.index).ffill()
        else:
            # Fail closed: never guess a currency.
            warnings.append(f"{sym}: unsupported or unknown currency '{cur}', left out.")
    return pd.DataFrame(out, index=df.index)


# ------------------------------------------------------------- download ---

def _load_currencies(symbols: list[str], cache_path: Path, warnings: list) -> dict:
    import yfinance as yf

    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    for sym in symbols:
        if sym in cache:
            continue
        try:
            cache[sym] = yf.Ticker(sym).fast_info["currency"]
        except Exception as exc:
            warnings.append(f"{sym}: could not read currency ({exc.__class__.__name__}).")
    cache_path.write_text(json.dumps(cache, indent=1, sort_keys=True))
    return cache


def download(symbols: list[str], data_dir: Path, period: str = "2y", index_symbol: str = INDEX_SYMBOL) -> MarketData:
    import yfinance as yf

    warnings: list[str] = []
    currency = _load_currencies(symbols, data_dir / "currencies.json", warnings)
    raw = yf.download(
        symbols + list({index_symbol, INDEX_SYMBOL}) + [FX_GBPUSD, FX_EURGBP], period=period, interval="1d",
        auto_adjust=False, actions=True, group_by="column", threads=True, progress=False,
    )
    if raw is None or raw.empty:
        raise RuntimeError("No data returned from Yahoo Finance.")
    raw.index = pd.to_datetime(raw.index).tz_localize(None).normalize()

    def field_(name):
        if name in raw.columns.get_level_values(0):
            return raw[name]
        return pd.DataFrame(index=raw.index)

    close_all = field_("Close")
    fx = close_all[[c for c in (FX_GBPUSD, FX_EURGBP) if c in close_all]].ffill()
    index = close_all[index_symbol] if index_symbol in close_all else pd.Series(dtype=float)
    if index.dropna().empty and INDEX_SYMBOL in close_all:
        warnings.append(f"No data for {index_symbol}; using the FTSE 100 index instead.")
        index = close_all[INDEX_SYMBOL]
    stock_cols = [s for s in symbols if s in close_all.columns]
    missing = sorted(set(symbols) - set(stock_cols))
    if missing:
        warnings.append(f"No data at all for: {', '.join(missing)}.")

    def stocks(name):
        df = field_(name).reindex(columns=stock_cols)
        return df

    # Use only days when the London market traded (index has a value).
    days = index.dropna().index
    f = unit_shift_factors(stocks("Close"))
    o = fix_pence_glitches(stocks("Open") * f).reindex(days)
    c = fix_pence_glitches(stocks("Close") * f).reindex(days)
    a = fix_pence_glitches(stocks("Adj Close") * f).reindex(days)
    dv = (stocks("Dividends") * f).reindex(days).fillna(0.0)
    fx = fx.reindex(days).ffill()

    return MarketData(
        open=to_gbp(o, currency, fx, warnings),
        close=to_gbp(c, currency, fx, warnings),
        adj=to_gbp(a, currency, fx, []),
        dividends=to_gbp(dv, currency, fx, []).fillna(0.0),
        index=index.reindex(days),
        currency=currency,
        warnings=warnings,
    )


# --------------------------------------------------------------- quality ---

def quality_check(md: MarketData, date, symbols: list[str], min_pct: float, listed_only: bool = False) -> dict:
    """Decide which shares have trustworthy data for `date`, and whether the whole
    day is usable. A day that fails is not traded (fail closed)."""
    d = pd.Timestamp(date)
    problems, valid = [], []
    if d not in md.index.index or pd.isna(md.index.get(d)):
        return {"ok": False, "valid": [], "problems": ["No FTSE 100 index value for this date."], "fatal": True}

    for sym in symbols:
        if sym not in md.close.columns:
            problems.append(f"{sym}: no price data.")
            continue
        hist = md.close[sym].loc[:d].dropna()
        if d not in hist.index:
            problems.append(f"{sym}: no closing price today.")
            continue
        if len(hist) < 60:
            problems.append(f"{sym}: under 60 days of history.")
            continue
        price = hist.iloc[-1]
        prev = hist.iloc[-6:-1].median()
        if not np.isfinite(price) or price <= 0:
            problems.append(f"{sym}: impossible price {price}.")
            continue
        if prev > 0 and not (0.5 <= price / prev <= 2.0):
            problems.append(f"{sym}: price moved {price / prev:.1f}x in a day, treated as suspect.")
            continue
        valid.append(sym)

    denom = len(symbols)
    if listed_only:
        # For long back-tests: only count shares that were actually trading then.
        recent = md.close.loc[:d].tail(10)
        denom = int(recent.reindex(columns=[s for s in symbols if s in md.close.columns]).notna().any().sum())
    share = len(valid) / max(1, denom)
    ok = share >= min_pct
    if not ok:
        problems.insert(0, f"Only {len(valid)} of {denom} shares had good data (need {min_pct:.0%}).")
    return {"ok": ok, "valid": valid, "problems": problems, "fatal": not ok}


# ------------------------------------------------------------- synthetic ---

def synthetic(symbols: list[str], days: int = 520, seed: int = 7) -> MarketData:
    """Made-up prices for testing only. Each share drifts through trend regimes."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end="2026-12-14", periods=days)
    market = np.cumsum(rng.normal(0.0002, 0.009, days))
    close = {}
    for sym in symbols:
        beta = rng.uniform(0.5, 1.4)
        regime = np.repeat(rng.normal(0, 0.0015, days // 60 + 1), 60)[:days]
        idio = np.cumsum(rng.normal(0, 0.013, days) + regime)
        close[sym] = rng.uniform(1, 60) * np.exp(beta * market + idio)
    close = pd.DataFrame(close, index=dates)
    open_ = close.shift(1) * np.exp(rng.normal(0, 0.004, close.shape))
    open_.iloc[0] = close.iloc[0]
    divs = pd.DataFrame(0.0, index=dates, columns=symbols)
    for sym in symbols[::3]:
        for i in range(40, days, 125):
            divs.iloc[i, divs.columns.get_loc(sym)] = close[sym].iloc[i] * 0.02
    idx = pd.Series(7500 * np.exp(market), index=dates)
    return MarketData(open_, close, close.copy(), divs, idx, {s: "GBp" for s in symbols}, [])
