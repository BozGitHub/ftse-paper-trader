# FTSE 100 Paper Trader

Practice share trading with **£5,000 of pretend money** across the FTSE 100. Every weekday
after the London market closes, GitHub runs the system for free. It scores all 100 shares,
decides what to buy and sell, and updates a phone dashboard. No real money or broker is involved.

> Learning project only. It's not investment advice, and simulated results usually look
> better than real trading would.

## How it decides

Each share gets a score from 0 to 100, made up of:

| Factor | Weight | What it looks at |
|---|---|---|
| Trend | 25% | Price vs its 50- and 200-day averages, and their direction |
| Momentum | 25% | RSI zone, MACD direction and whether it's improving |
| Elliott Wave | 20% | Automatic best guess of the wave position plus Fibonacci retracements (approximate) |
| Relative strength | 15% | 3- and 6-month performance vs the FTSE 100 |
| Value / dividend | 10% | Earnings yield and dividend yield vs other FTSE 100 shares |
| Steadiness | 5% | Calmer price history scores higher |

**Strategy: back the top 5, and test whether they beat the rest** (all in `config.json`):

- Hold the **5 highest-scoring shares**, about equal amounts each, keeping 5% in cash
- **At most 2 from any one sector**
- Each holding is **reviewed after 20 trading days**. It's kept if it's still ranked in the
  top 20, otherwise it's sold and replaced by the best-ranked share not already held.
- **Stop-loss:** sell if down 20% from the buy price. No take-profit: winners are left to run.
  (Chosen after a 2005-2026 back-test in which these "fewer trades" rules beat the
  original 10% stop / 20% take-profit / top-15 rules in every period for both portfolios.)
- A share that has just been sold can't be bought back for 10 trading days.
- Costs: 0.5% stamp duty on buys, 0.1% spread each way and £1 per trade. Dividends are paid
  into cash.
- **Decisions are made after the close and filled at the next day's opening price**, so the
  system never trades at a price it couldn't really have got.

**The test:** results are compared with the FTSE 100 index and with an *average FTSE share*
(the same money spread equally over all 100). Every pick is also ranked against all 100
shares over the days it was held. "Finished #12 of 100" means only 11 shares did better.
The Accuracy tab shows whether shares ranked 1–5 really do better than those ranked 6–10,
11–20 and so on.

**Safety checks:** if fewer than 90% of shares have good data, or the FTSE 100 figure is
missing, no new trades are decided that day and the dashboard shows a warning. Prices are
converted from pence (and dollars/euros where needed) to pounds, obvious pence/pound
glitches are fixed, a past close that Yahoo has since changed is put back to the one saved
that evening, and shares with an unknown currency are left out rather than guessed.
If a day's run is missed, the next run catches up day by day.

**Is it working?** Every day's scores are saved and checked 5 and 20 trading days later.
The Accuracy tab shows whether high scores led to better returns and which factors helped.
Use it to adjust the weights.

## Portfolios

`config.json` → `portfolios` lists the pretend portfolios run side by side, each with £5,000:

- **FTSE 100**: the 6-factor score above.
- **FTSE 350**: FTSE 100 + FTSE 250 companies (investment trusts and other funds
  left out). It buys the 5 that rose most, ranked on a blend of their 5-, 10- and 20-day rises.
  Same selling rules and costs, but with a 0.2% spread because smaller companies cost more
  to trade.
- **FTSE 100 slow** and **FTSE 350 slow**: the same rules as the two above, but each share is
  reviewed every 120 trading days instead of 20. They test whether swapping less often does
  better. They were made on 25 December 2026 as exact copies of the two originals, cash and
  holdings included. No review had happened yet, so a slow copy would have been identical up
  to then. The "Is going slower better?" card compares each pair.
- **FTSE 100 tracker**: puts the whole £5,000 into one real FTSE 100 fund (iShares Core
  FTSE 100, ticker ISF) and leaves it alone. It picks nothing, so it's the score the others
  have to beat. Costs are £1 plus a 0.05% spread, with no stamp duty because it's an Irish fund.
  Dividends go into cash. It was added on 24 December 2026 and backdated to 15 December, the
  day the FTSE 100 portfolio started, using the fund's actual prices.

Each portfolio can override any rule in `config.json`. The FTSE 100 portfolio (id `a`)
keeps its files in `data/`, the others in `data/<id>/` (`b` is FTSE 350, `c` is the tracker). The dashboard has a switch at the top.

## The day's FTSE 350 in order

The Rankings tab can list every FTSE 350 company from the day's biggest riser to its biggest
faller (tap a heading to sort by 5 or 20 days, or to flip it). It includes the investment
trusts that the FTSE 350 portfolio leaves out. It's for looking at only: it isn't used to buy or sell.
`trader/market.py` makes it at the end of each daily run and saves `docs/market.json`, plus six
months of closing prices in `docs/prices.json` for the chart that opens when a share is tapped.

## Layout

```
config.json              weights and rules
trader/                  the code (data, factors, elliott, portfolio, analysis, run)
data/universe.csv        FTSE 100 members (refreshed from Wikipedia each run, checked)
data/state.json          cash, holdings and orders waiting
data/trades.csv          every trade with its reason
data/history.csv         daily value vs FTSE 100
data/scores.csv          every day's scores (for the accuracy check)
data/backtest.json       practice run over the past year
docs/                    the dashboard (GitHub Pages)
```

## Running it

- **Automatically:** `.github/workflows/daily.yml` runs once each weekday evening, from 17:45 UK time. GitHub starts scheduled jobs hours late, so it asks every hour and `trader/due.py` lets one through.
- **By hand:** GitHub → Actions → *Daily paper trade* → *Run workflow*. Tick the box to
  redo the practice year.
- **Locally:** `pip install -r requirements.txt`, then `python -m trader.run`.
  Use `python -m pytest` to run the tests.

## Practice year caveats

The practice run uses today's FTSE 100 members over the past year. Companies that dropped
out are missing, which flatters the result. It also leaves value/dividend neutral because
past fundamentals aren't available for free.
