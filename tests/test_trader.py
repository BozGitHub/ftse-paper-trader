import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trader import analysis, data, due, elliott, factors, market, notify, portfolio, run, tracker, universe

ROOT = Path(__file__).resolve().parent.parent
CFG = json.loads((ROOT / "config.json").read_text())
UNI = universe.load(ROOT / "data" / "universe.csv")
UMAP = {r["yahoo"]: r for r in UNI}
SYMS = list(UMAP)


@pytest.fixture(scope="module")
def md():
    return data.synthetic(SYMS, days=400)


def test_universe_is_complete():
    assert len(UNI) == 100
    assert len({r["yahoo"] for r in UNI}) == 100
    # new joiners can lack a sector on Wikipedia; they're kept as "Unclassified"
    assert sum(r["industry"] == "Unclassified" for r in UNI) <= 3
    assert UMAP["BT-A.L"]["epic"] == "BT.A"


def test_no_look_ahead(md):
    """A score for day d must be identical whether or not later data exists."""
    d = md.dates[-60]
    full = factors.score_day(md, factors.indicators(md), d, SYMS, {}, CFG["weights"])
    cut_md = md.upto(d)
    cut = factors.score_day(cut_md, factors.indicators(cut_md), d, SYMS, {}, CFG["weights"])
    pd.testing.assert_frame_equal(full.sort_index(), cut.sort_index())


def test_currency_conversion_and_fail_closed():
    idx = pd.bdate_range("2026-01-01", periods=3)
    df = pd.DataFrame({"A.L": [250.0] * 3, "B.L": [10.0] * 3, "C.L": [5.0] * 3,
                       "D.L": [8.0] * 3, "E.L": [1.0] * 3}, index=idx)
    fx = pd.DataFrame({data.FX_GBPUSD: [1.25] * 3, data.FX_EURGBP: [0.85] * 3}, index=idx)
    cur = {"A.L": "GBp", "B.L": "GBP", "C.L": "USD", "D.L": "EUR", "E.L": "JPY"}
    warn = []
    out = data.to_gbp(df, cur, fx, warn)
    assert out["A.L"].iloc[0] == 2.5
    assert out["B.L"].iloc[0] == 10.0
    assert out["C.L"].iloc[0] == pytest.approx(4.0)
    assert out["D.L"].iloc[0] == pytest.approx(6.8)
    assert "E.L" not in out and any("E.L" in w for w in warn)


def test_pence_glitch_fixed():
    s = pd.DataFrame({"X.L": [500.0] * 12 + [5.0] + [500.0] * 3})
    fixed = data.fix_pence_glitches(s)
    assert fixed["X.L"].iloc[12] == 500.0


def test_quality_gate_fails_closed(md):
    d = md.dates[-1]
    broken = md.upto(d)
    broken.close = broken.close.copy()
    broken.close.loc[d, SYMS[:20]] = np.nan
    q = data.quality_check(broken, d, SYMS, CFG["min_valid_tickers_pct"])
    assert not q["ok"] and len(q["valid"]) == 80


def test_elliott_reads_wave_three():
    up = np.linspace(100, 130, 40)
    down = np.linspace(130, 112, 25)       # ~60% retracement: a textbook wave 2
    up2 = np.linspace(112, 140, 40)        # breaks above wave 1's top: wave 3
    pre = np.linspace(105, 100, 20)
    r = elliott.read_waves(np.concatenate([pre, up, down, up2]))
    assert r["wave"] == "Wave 3 up" and r["score"] >= 80


def test_portfolio_rules_hold_over_a_year(md):
    state = portfolio.new_state(CFG)
    ind = factors.indicators(md)
    prev_pending = []
    for d in md.dates[-250:]:
        q = data.quality_check(md, d, SYMS, CFG["min_valid_tickers_pct"])
        scores = factors.score_day(md, ind, d, q["valid"], {}, CFG["weights"]) if q["ok"] else None
        before_total, _ = portfolio.portfolio_value(state, md, d)
        out = portfolio.step(state, md, ind, d, UMAP, CFG, scores)
        assert state["cash"] >= -0.01, "cash went negative"
        for t in out["trades"]:
            # every fill happens at today's open, from an order made on an earlier day
            assert t["price"] == pytest.approx(md.open.at[d, t["symbol"]], abs=1e-4)
            assert t["symbol"] in {o["symbol"] for o in prev_pending}
            if t["side"] == "BUY":
                assert t["value_gbp"] <= before_total * (1 - CFG["cash_buffer_pct"]) / CFG["top_n"] * 1.1
        # never more than top_n holdings, never more than max_per_sector in one sector
        assert len(state["positions"]) <= CFG["top_n"]
        per_sec = {}
        for p in state["positions"].values():
            per_sec[p["sector"]] = per_sec.get(p["sector"], 0) + 1
        assert all(v <= CFG["max_per_sector"] for v in per_sec.values())
        # every buy order is for a share ranked near the top that day
        if scores is not None:
            for o in state["pending"]:
                if o["side"] == "BUY" and o["created"] == d.strftime("%Y-%m-%d"):
                    assert o["rank"] <= 20
        prev_pending = list(state["pending"])
    total, _ = portfolio.portfolio_value(state, md, md.dates[-1])
    assert total > 0 and state["days_processed"] == 250


def test_live_run_is_safe_to_repeat(tmp_path):
    (tmp_path / "data").mkdir()
    shutil.copy(ROOT / "config.json", tmp_path)
    shutil.copy(ROOT / "data" / "universe.csv", tmp_path / "data")
    p = run.Paths(tmp_path)
    assert run.run_live(p, synthetic=True) == 0
    first = json.loads(p.state.read_text())
    assert run.run_live(p, synthetic=True) == 0   # same day again: nothing new
    second = json.loads(p.state.read_text())
    assert first["pending"] == second["pending"] and second["days_processed"] == 1
    dash = json.loads(p.dashboard.read_text())
    assert len(dash["ranking"]) == 100 and dash["status"]["ok"]


def test_download_parses_yahoo_layout(tmp_path, monkeypatch):
    """Feed download() a frame shaped like yfinance's output (no network)."""
    import yfinance as yf

    syms = ["AAA.L", "BBB.L"]
    allsyms = syms + [data.INDEX_SYMBOL, data.FX_GBPUSD, data.FX_EURGBP]
    idx = pd.date_range("2026-01-05", periods=5, freq="B", tz="Europe/London")
    fields = ["Adj Close", "Close", "Dividends", "High", "Low", "Open", "Stock Splits", "Volume"]
    cols = pd.MultiIndex.from_product([fields, allsyms], names=["Price", "Ticker"])
    raw = pd.DataFrame(1.0, index=idx, columns=cols)
    raw[("Close", "AAA.L")] = 250.0
    raw[("Open", "AAA.L")] = 240.0
    raw[("Close", "BBB.L")] = 10.0
    raw[("Close", data.INDEX_SYMBOL)] = 8000.0
    raw[("Close", data.FX_GBPUSD)] = 1.25
    raw.loc[idx[2], ("Dividends", "AAA.L")] = 5.0
    raw["Dividends"] = raw["Dividends"].where(raw["Dividends"] == 5.0, 0.0)
    monkeypatch.setattr(yf, "download", lambda *a, **k: raw)

    class FakeTicker:
        def __init__(self, s):
            self.fast_info = {"currency": {"AAA.L": "GBp", "BBB.L": "USD"}[s]}
    monkeypatch.setattr(yf, "Ticker", FakeTicker)

    md = data.download(syms, tmp_path)
    assert md.close["AAA.L"].iloc[-1] == 2.5
    assert md.open["AAA.L"].iloc[-1] == 2.4
    assert md.close["BBB.L"].iloc[-1] == pytest.approx(8.0)
    assert md.dividends["AAA.L"].sum() == pytest.approx(0.05)
    assert len(md.dates) == 5 and md.index.iloc[-1] == 8000.0


def test_csv_append_handles_new_columns(tmp_path):
    f = tmp_path / "x.csv"
    run._append_csv(f, [{"a": 1, "close": 2}])
    run._append_csv(f, [{"a": 3, "new": 9, "close": 4}])
    df = pd.read_csv(f)
    assert list(df["a"]) == [1, 3] and list(df["close"]) == [2, 4] and df["new"].iloc[1] == 9


def test_unit_shift_after_gap_is_undone():
    idx = pd.bdate_range("2011-01-03", periods=8)
    s = pd.DataFrame({"X.L": [19.6, 19.4, 19.5, np.nan, 1062.0, 1120.0, 1060.0, 1070.0],
                      "Y.L": [100.0, 101, 1.02, 1.01, 102, 103, 104, 105]}, index=idx)
    f = data.unit_shift_factors(s)
    fixed = s * f
    assert fixed["X.L"].iloc[0] == pytest.approx(1960.0)       # pounds -> pence
    assert fixed["X.L"].iloc[-1] == 1070.0                      # latest prices untouched
    assert fixed["Y.L"].iloc[2] == pytest.approx(102.0)         # two-day x0.01 blip fixed
    assert fixed["Y.L"].iloc[0] == 100.0


def _market_inputs():
    idx = pd.bdate_range(end="2026-12-23", periods=30)
    close = pd.DataFrame({"UP.L": 100.0, "DOWN.L": 100.0, "FUND.L": 100.0, "GONE.L": 100.0, "ODD.L": 100.0}, index=idx)
    close.iloc[-1] = [105.0, 97.0, 101.0, np.nan, 300.0]
    levels = pd.DataFrame({market.INDEX_350: 5000.0, market.INDEX_100: 9000.0}, index=idx)
    levels.iloc[-1] = [5050.0, 8910.0]
    rows = [{"epic": c[:-2], "yahoo": c, "name": c, "sector": "x", "industry": "Energy", "index": "250",
             "fund": c == "FUND.L"} for c in close]
    return close, levels, rows


def test_market_table_runs_from_riser_to_faller():
    close, levels, rows = _market_inputs()
    t = market.table(close, levels, rows, {"UP.L": "GBp"})
    assert [(s["epic"], s["day"]) for s in t["shares"]] == [("UP", 5.0), ("FUND", 1.0), ("DOWN", -3.0)]
    assert t["missing"] == ["GONE", "ODD"]            # no price today / tripled in a day
    assert t["shares"][1]["industry"] == "Funds"
    assert t["date"] == "2026-12-23" and t["indexes"] == {"100": -1.0, "350": 1.0}


def test_market_table_covers_the_whole_index():
    rows = market.members(ROOT / "data")
    assert 330 <= len(rows) <= 365 and sum(r["index"] == "100" for r in rows) == 100
    assert any(r["fund"] for r in rows)


def test_market_build_keeps_the_newer_table(tmp_path, monkeypatch):
    import yfinance as yf

    close, levels, rows = _market_inputs()
    close["GONE.L"], close["ODD.L"] = 100.0, 100.0
    raw = pd.concat({"Close": pd.concat([close, levels], axis=1)}, axis=1)
    monkeypatch.setattr(market, "members", lambda d: rows)
    monkeypatch.setattr(data, "_load_currencies", lambda *a: {"UP.L": "GBp"})
    monkeypatch.setattr(yf, "download", lambda *a, **k: raw.copy())
    out = tmp_path / "market.json"
    market.build(tmp_path, out)
    assert json.loads(out.read_text())["date"] == "2026-12-23"
    prices = json.loads((tmp_path / "prices.json").read_text())
    assert prices["dates"][-1] == "2026-12-23" and prices["close"]["UP"][-2:] == [100.0, 105.0]
    assert prices["currency"]["UP"] == "GBp"
    out.write_text(json.dumps({"date": "2026-12-24"}))
    market.build(tmp_path, out)
    assert json.loads(out.read_text()) == {"date": "2026-12-24"}


def test_day_moves_add_up_to_the_portfolio_change(md):
    """Every day, the pounds per share must sum to the change in portfolio value,
    including days with buys, sells, costs and dividends."""
    state = portfolio.new_state(CFG)
    ind = factors.indicators(md)
    before, sells = None, 0
    for d in md.dates[-120:]:
        scores = factors.score_day(md, ind, d, SYMS, {}, CFG["weights"])
        out = portfolio.step(state, md, ind, d, UMAP, CFG, scores)
        value = out["history"]["value"]
        if before is not None:
            moves = analysis.day_moves(state["positions"], out["trades"], md, d)
            assert sum(m["pounds"] for m in moves) == pytest.approx(value - before, abs=0.10)
            sells += sum(m.get("sold", False) for m in moves)
        before = value
    assert sells > 0 and state["dividends_received"] > 0


def test_dashboard_shows_yesterdays_rank(tmp_path):
    (tmp_path / "data").mkdir()
    shutil.copy(ROOT / "config.json", tmp_path)
    shutil.copy(ROOT / "data" / "universe.csv", tmp_path / "data")
    p = run.Paths(tmp_path)
    run.run_live(p, synthetic=True)
    assert "prev_rank" not in json.loads(p.dashboard.read_text())["ranking"][0]
    # give it a day before, with the order turned upside down and one share missing
    s = pd.read_csv(p.scores)
    order = list(s.sort_values("score", ascending=False, kind="stable")["symbol"])
    old = s.assign(date="2026-12-11", score=[float(order.index(x)) for x in s["symbol"]])
    pd.concat([old[old["symbol"] != order[0]], s]).to_csv(p.scores, index=False)
    run.run_live(p, synthetic=True)
    r = json.loads(p.dashboard.read_text())["ranking"]
    assert [x["symbol"] for x in r] == order
    assert r[0]["prev_rank"] is None and r[1]["prev_rank"] == 99 and r[99]["prev_rank"] == 1


def test_tracker_buys_once_and_holds(tmp_path):
    base = json.loads((ROOT / "config.json").read_text())
    port = next(x for x in base["portfolios"] if x.get("tracker"))
    cfg = run.portfolio_settings(base, port)
    sym = port["tracker"]["yahoo"]
    idx = pd.bdate_range("2026-12-14", periods=8)
    px = pd.DataFrame({sym: [10.0, 10, 10, 10.2, np.nan, 5, 10.6, 11]}, index=idx)
    div = pd.DataFrame({sym: [0, 0, 0, 0.05, 0, 0, 0, 0.0]}, index=idx)
    md = data.MarketData(px, px, px, div, pd.Series(9000.0, index=idx), {sym: "GBp"})
    p = run.Paths(tmp_path, "c", "100")
    p.docs.mkdir()
    tracker.run_live(p, cfg, md.upto(idx[4]))
    tracker.run_live(p, cfg, md)
    tracker.run_live(p, cfg, md)               # repeat run changes nothing
    trades = pd.read_csv(p.trades)
    assert list(trades["side"]) == ["BUY"]     # even a 50% fall doesn't make it sell
    assert trades["date"].iloc[0] == "2026-12-16"
    units = 4999 / (10 * 1.0005)
    dash = json.loads(p.dashboard.read_text())
    assert dash["summary"]["value"] == pytest.approx(units * 11 + units * 0.05, abs=0.02)
    assert dash["summary"]["start_date"] == "2026-12-15" and dash["summary"]["days"] == 7
    assert dash["portfolio"]["kind"] == "tracker" and dash["picks"] == []
    assert notify.summary(tmp_path)[0]


def test_average_share_ignores_prices_changed_later():
    """Built from the closes saved each evening, with dividends added."""
    days = ["2026-12-18", "2026-12-21", "2026-12-22"]
    saved = pd.DataFrame([{"date": d, "symbol": s, "close": c} for s, cs in
                          {"A.L": [10.0, 11.0, 11.0], "B.L": [20.0, 20.0, 19.0]}.items() for d, c in zip(days, cs)])
    saved = pd.concat([saved, saved.iloc[:1]])          # a repeated row must not matter
    div = pd.DataFrame({"A.L": [0, 0, 0.0], "B.L": [0, 0, 1.0]}, index=pd.to_datetime(days))
    line = analysis.average_share_line(saved, div, 5000)
    assert list(line.round(2)) == [5000.0, 5250.0, 5250.0]


def test_later_price_changes_are_undone():
    idx = pd.bdate_range("2026-12-17", periods=6)
    saved = pd.DataFrame({"BAD.L": [10, 10.1, 10.2, 10.1, 10.0], "LOST.L": [5.0] * 5, "SPLIT.L": [8.0] * 5,
                          "FIXED.L": [4.0, 4.0, 7.0, 4.0, 4.0], "SAME.L": [3.0] * 5}, index=idx[:5])
    now = pd.DataFrame({"BAD.L": [10, 10.1, 15.0, 10.1, 10.0, 10.1],      # one old day changed
                        "LOST.L": [5, 5, 5, np.nan, 5, 5],                 # one old day lost
                        "SPLIT.L": [4.0] * 6,                              # 2-for-1 split since
                        "FIXED.L": [4.0] * 6,                              # Yahoo corrected a bad close
                        "SAME.L": [3.0] * 6}, index=idx)
    md = data.MarketData(now.copy(), now.copy(), now * 0.9, now * 0, pd.Series(1.0, index=idx))
    notes = data.undo_later_changes(md, saved)
    assert [n.split()[0] for n in notes] == ["BAD.L", "LOST.L"]
    assert md.close.at[idx[2], "BAD.L"] == pytest.approx(10.2) and md.adj.at[idx[2], "BAD.L"] == pytest.approx(9.18)
    assert md.close.at[idx[3], "LOST.L"] == 5.0 and md.adj.at[idx[3], "LOST.L"] == pytest.approx(4.5)
    pd.testing.assert_frame_equal(md.close[["SPLIT.L", "FIXED.L", "SAME.L"]], now[["SPLIT.L", "FIXED.L", "SAME.L"]])


def test_slow_copies_differ_only_in_the_review_gap():
    base = json.loads((ROOT / "config.json").read_text())
    ports = {x["id"]: x for x in base["portfolios"]}
    slow = [x for x in base["portfolios"] if x.get("pair_of")]
    assert len(slow) == 2
    for x in slow:
        mine, other = run.portfolio_settings(base, x), run.portfolio_settings(base, ports[x["pair_of"]])
        assert mine.pop("portfolio")["pair_of"] == x["pair_of"]
        other.pop("portfolio")
        assert (mine.pop("hold_days"), other.pop("hold_days")) == (120, 20)
        assert mine == other


def test_slow_copy_matches_until_the_first_review(md):
    ind = factors.indicators(md)
    values = {}
    for gap in (20, 120):
        cfg = {**CFG, "hold_days": gap, "stop_loss_pct": 0.9}
        state, values[gap] = portfolio.new_state(cfg), []
        for d in md.dates[-60:]:
            scores = factors.score_day(md, ind, d, SYMS, {}, cfg["weights"])
            values[gap].append(portfolio.step(state, md, ind, d, UMAP, cfg, scores)["history"]["value"])
    assert values[20][:22] == values[120][:22] and values[20] != values[120]


def test_a_pair_shares_one_download(tmp_path, monkeypatch, md):
    calls = []
    monkeypatch.setattr(data, "download", lambda *a, **k: calls.append(1) or md)
    run._downloads.clear()
    p = run.Paths(tmp_path)
    one = run._prices(["B.L", "A.L"], p, "100")
    one.close.iloc[-1] = 0.0                       # changing one copy must not touch the next
    two = run._prices(["A.L", "B.L"], p, "100")
    assert len(calls) == 1 and (two.close.iloc[-1] > 0).any()
    run._downloads.clear()


def test_evening_run_happens_once_and_after_the_close():
    from datetime import datetime

    def at(day, hh, mm=0, month=12):
        return datetime(2026, month, day, hh, mm, tzinfo=due.LONDON)

    done_tue = at(29, 17, 47)
    assert due.decide(at(30, 13), done_tue) == (False, 0)            # too early: leave it to a later start
    assert due.decide(at(30, 16, 45), done_tue) == (True, 3600)      # near enough: wait for 17:45
    assert due.decide(at(30, 19), done_tue) == (True, 0)
    assert due.decide(at(30, 19), at(30, 17, 47)) == (False, 0)      # already done tonight
    assert due.decide(at(31, 1), done_tue) == (True, 0)              # after midnight, last night's still missing
    assert due.decide(at(31, 1), at(30, 17, 47)) == (False, 0)
    assert due.decide(at(31, 19), at(31, 1, 8)) == (True, 0)         # last night's late run doesn't count as tonight's
    assert due.decide(at(26, 2), at(25, 17, 47)) == (False, 0)       # Saturday, Friday's is done
    assert due.decide(at(26, 2), at(24, 17, 47)) == (True, 0)        # Saturday, Friday's is missing
    assert due.decide(at(15, 16, 45, month=7), None) == (True, 3600)  # summer time
