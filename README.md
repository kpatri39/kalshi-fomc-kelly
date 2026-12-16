# Sizing across correlated Kalshi FOMC contracts

Square Kettle round 2 take-home. Fair values for Kalshi's fed funds rate
contracts from fed funds futures, sized with naive vs. joint fractional Kelly,
backtested after fees.

## Result

**No reliable edge.** Kalshi's FOMC prices already reflect what fed funds
futures imply (Brier score on 139 quoted thresholds: Kalshi mid 0.0090 vs.
futures 0.0094). Tuned in-sample, the best weight on the futures fair value is
zero; the frozen out-of-sample result is −0.22% from a single trade.
**Joint vs. naive Kelly made no meaningful difference in the real data**,
because edges were small enough that the two rarely held more than one
position per meeting (1.14 orders per traded meeting, max 2). A synthetic
experiment shows where joint sizing does matter: aggressive (full) Kelly with
a noisy fair value, where naive Kelly stacks nested bets and can wipe out the
bankroll.

![Cumulative wealth](figures/wealth.png)

## How it works

| Step | File | What it does |
|---|---|---|
| 1 | `src/kalshi_data.py` | Pulls all settled `KXFED` / legacy `FED` meetings (43) and daily candles for every threshold contract, using the historical endpoints for markets settled before Kalshi's cutoff. Cached in `data/raw/`. |
| 2 | `src/futures_data.py` | Front-month fed funds futures (`ZQ=F`, Yahoo), plus `EFFR` and `DFEDTARU` (target upper bound) from FRED. |
| 3 | `src/fair_value.py` | Applies the inclusion rules, backs out the expected post-meeting rate from the futures averaging formula, and converts it into probabilities over 25bp outcomes and threshold fair values. |
| 4 | `src/sizing.py` | Naive per-threshold Kelly and joint Kelly over mutually exclusive rate outcomes, with fair-value uncertainty handled by shrinking toward Kalshi's implied distribution. |
| 5 | `src/backtest.py` | One entry per meeting, held to settlement, taker fees, whole contracts, $1,000 compounding. Tunes the shrinkage weight in-sample, reports out-of-sample. |
| 6 | `src/simulate.py` | Synthetic experiment (2,000 paired meetings) on when joint Kelly beats naive. |
| 7 | `src/report.py` | The chart above. |

Run in order from the project root:

```bash
pip install -r requirements.txt
python -m src.kalshi_data
python -m src.futures_data
python -m src.fair_value
python -m src.backtest
python -m src.simulate
python -m src.report
```

Outputs land in `data/processed/` (P&L by meeting: `bt_meetings.csv`; every
order: `bt_trades.csv`; full grid: `bt_grid.csv`; simulation: `sim_results.csv`).

## Key modeling choices

- **Kalshi lists thresholds, not brackets.** Each contract is "upper bound
  strictly above X%", so contracts are nested. Mutual exclusivity is put on the
  rate outcome (exactly one 25bp level happens), and each contract is a payoff
  vector over those outcomes.
- **Fair value from the front contract.** The month-M ZQ contract settles to
  that month's average EFFR: `avg = (d/N)·r_before + ((N−d)/N)·r_after`. The
  expected change is mapped to the upper bound assuming the EFFR-to-upper-bound
  spread is unchanged across the meeting, then split over the two nearest 25bp
  moves (FedWatch-style).
- **No look-ahead.** Everything is taken at the close of the last in-month
  futures trading day before entry (7 days before the meeting); EFFR only uses
  values published by then; trades execute at that close's ask (YES) or
  1 − bid (NO).

## Rules and sample

Fixed before any P&L was seen: entry 7 days before the meeting, Kelly fraction
0.25, first half of meetings in-sample, shrinkage weight chosen in-sample only.

Of 43 meetings, 19 are used (May 2022 – Dec 2026). Excluded: 11 late-month
meetings (less than 25% of the month after the decision, so the front contract
says little about it; expired next-month contracts aren't on Yahoo), 2 held on
the last day of a month (no post-meeting days at all), 8 with missing or stale
quotes (mostly the thin 2021–22 markets), and 3 on the first day of a month with
no in-month futures close before them.

Changes made after first looking at data (disclosed): quote carry-forward of up
to 5 days for Kalshi candle gaps and the early-month as-of rule (both made after
checking data coverage, before any P&L); the w = 0 baseline (added after seeing
that every in-sample weight lost money).

## Robustness check

Rerun with the late-month rule loosened from 25% to 10% of the month after the
decision (`--min-post-frac 0.10 --tag _robust`, same IS/OOS boundary). Six more
meetings become eligible, but four fail the quote rule, so two are added
(Jul 2022, Jul 2023, both in-sample). Conclusions are unchanged: Kalshi's mid
stays more accurate (Brier 0.0079 vs. 0.0085), in-sample losses grow with the
weight on futures (naive w = 1: −5.73%, joint: −6.35%), w = 0 is still selected,
and the out-of-sample result is identical (−0.22%).

```bash
python -m src.fair_value --min-post-frac 0.10 --tag _robust
python -m src.backtest --tag _robust --split-after 2024-06-30
```

## Limitations

- Fills assume the quoted price for the full size (no depth data).
- Taker fee `0.07·P·(1−P)` per contract, rounded up per order, for all years.
- Monotonicity cleanup of Kalshi quotes can let stale, illiquid strikes override
  a liquid one (the cause of the single w = 0 trade, Nov 2024).
- 19 meetings is a small sample; differences of this size are noise.