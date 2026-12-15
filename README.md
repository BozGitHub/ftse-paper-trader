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

**Rules** (all in `config.json`, so you can change any of them):

- Buy shares scoring 65 or more, best first, with up to 4 new buys a day
- Each position is 6–10% of the portfolio (higher score = bigger position)
- At most 25% in one sector, 40% in one industry, and 5% always kept in cash
- Sell if the score drops below 45 (after holding at least 5 days), if the price falls 12%
  from the buy price (stop-loss), or if the company leaves the FTSE 100
- Swap the weakest holding for a much better share (25+ points higher) after holding 15 days
- Costs: 0.5% stamp duty on buys, 0.1% spread each way and £1 per trade. Dividends are paid
  into cash.
- **Decisions are made after the close and filled at the next day's opening price**, so the
  system never trades at a price it couldn't really have got.

**Safety checks:** if fewer than 90% of shares have good data, or the FTSE 100 figure is
missing, no new trades are decided that day and the dashboard shows a warning. Prices are
converted from pence (and dollars/euros where needed) to pounds, obvious pence/pound
glitches are fixed, and shares with an unknown currency are left out rather than guessed.
If a day's run is missed, the next run catches up day by day.

**Is it working?** Every day's scores are saved and checked 5 and 20 trading days later.
The Accuracy tab shows whether high scores led to better returns and which factors helped.
Use it to adjust the weights.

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

- **Automatically:** `.github/workflows/daily.yml` runs at 17:20 UTC on weekdays.
- **By hand:** GitHub → Actions → *Daily paper trade* → *Run workflow*. Tick the box to
  redo the practice year.
- **Locally:** `pip install -r requirements.txt`, then `python -m trader.run`.
  Use `python -m pytest` to run the tests.

## Practice year caveats

The practice run uses today's FTSE 100 members over the past year. Companies that dropped
out are missing, which flatters the result. It also leaves value/dividend neutral because
past fundamentals aren't available for free.
