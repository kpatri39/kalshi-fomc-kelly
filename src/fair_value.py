"""
fair_value.py: futures-implied fair values for Kalshi FOMC threshold contracts.

Rules (fixed before looking at any backtest results):
  ENTRY    entry date = max(meeting - 7 days, 1st of the meeting month).
  AS-OF    every input is taken at the close of the "as-of day": the last
           in-month futures trading day before the entry date (so ZQ=F is the
           meeting-month contract). For early-month meetings with no such day,
           the as-of day is the first in-month trading day before the meeting,
           and entry moves to the day after it. EFFR uses only values dated
           before the as-of day, since FRED publishes with a one-day lag. We
           assume we trade at the Kalshi quote from that close; if a contract
           has no candle that day, its last quote within 5 days is carried
           forward.
  INCLUDE  a meeting is used only if
             (1) at least 25% of the month falls after the meeting,
                 (N - d) / N >= 0.25, so the contract carries real information
                 about the decision;
             (2) an in-month futures close exists before the meeting day;
             (3) Kalshi has bid and ask quotes on the thresholds at the current
                 upper bound U and at U - 0.25 (cut / hold / hike all priced).

Fair value:
  The month-M ZQ contract settles to the average EFFR over month M:
      avg = (d/N) * r_before + ((N - d)/N) * r_after
  so  r_after = (avg*N - d*r_before) / (N - d)  and  delta = r_after - r_before.
  Assume the EFFR-to-upper-bound spread is unchanged across the meeting, so
  delta is the expected change in the upper bound. Spread delta over the two
  nearest 25bp moves (FedWatch-style) to get a distribution over outcome levels
  U + 0.25k. A threshold "above X" has fair value P(level > X), strictly greater,
  per Kalshi's contract terms.

Outputs (data/processed/):
  fv_meetings.csv    one row per meeting: inputs, included or not, and why
  fv_thresholds.csv  one row per included meeting x threshold: quotes, FV, result
  fv_outcomes.csv    one row per included meeting x outcome level: FV prob, realized

Usage (from the project root):
    python -m src.fair_value                       # primary rules
    python -m src.fair_value --min-post-frac 0.10 --tag _robust
        # robustness check: looser late-month rule, outputs fv_*_robust.csv
"""
import argparse
import calendar
import math
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.futures_data import fred

PROC = Path("data/processed")
NY = ZoneInfo("America/New_York")
LEAD_DAYS = 7
MIN_POST_FRAC = 0.25
EFFR_AVG_DAYS = 3
MAX_STALE_DAYS = 5
STEP = 0.25
EPS = 1e-9


def ny_midnight_ts(d):
    """Unix timestamp of 00:00 New York time on date d."""
    return int(datetime.combine(d, time(0), NY).timestamp())


def outcome_probs(delta):
    """Spread an expected change (in %) over the two nearest 25bp moves.

    Returns {k: prob}, where the outcome level is U + 0.25k.
    E.g. delta = -0.15 -> {-1: 0.6, 0: 0.4}.
    """
    x = delta / STEP
    k0 = math.floor(x + EPS)
    frac = x - k0
    probs = {k0: 1 - frac}
    if frac > EPS:
        probs[k0 + 1] = frac
    return probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-post-frac", type=float, default=MIN_POST_FRAC,
                    help="minimum share of the month after the meeting (rule 1)")
    ap.add_argument("--tag", default="", help="suffix for output files")
    args = ap.parse_args()
    min_post = args.min_post_frac

    markets = pd.read_csv(PROC / "kalshi_markets.csv")
    candles = pd.read_csv(PROC / "kalshi_candles.csv")
    rates = pd.read_csv(PROC / "rates_daily.csv", parse_dates=["date"])
    rates["date"] = rates["date"].dt.date
    rates = rates.set_index("date").sort_index()
    effr = fred("EFFR").sort_index()
    upper = fred("DFEDTARU").sort_index()

    markets["strike"] = markets["strike"].round(2)
    candles["strike"] = candles["strike"].round(2)
    # Kalshi's last trading time is 1:55 PM ET on the meeting day.
    markets["meeting"] = (pd.to_datetime(markets["close_time"], utc=True)
                          .dt.tz_convert(NY).dt.date)
    meetings = markets.groupby("event")["meeting"].agg(lambda s: s.mode().iloc[0])
    candles_by_event = dict(tuple(candles.groupby("event")))

    mt_rows, th_rows, out_rows = [], [], []
    for ev, mdate in meetings.sort_values().items():
        N = calendar.monthrange(mdate.year, mdate.month)[1]
        d = mdate.day
        post = (N - d) / N
        entry = max(mdate - timedelta(days=LEAD_DAYS), mdate.replace(day=1))
        info = {"event": ev, "meeting": mdate, "entry": entry,
                "meeting_day": d, "days_in_month": N, "post_frac": round(post, 3)}

        # Rule 1: enough of the month after the meeting (and at least one day).
        if N - d < 1:
            mt_rows.append({**info, "included": False,
                            "reason": "meeting on last day of month"})
            continue
        if post < min_post:
            mt_rows.append({**info, "included": False,
                            "reason": f"post-meeting share of month < {min_post:.0%}"})
            continue

        # Rule 2: an in-month futures close strictly before the meeting day.
        # Normally the last one before entry; for early-month meetings, where
        # none exists before entry, fall back to the first in-month close.
        month_start = mdate.replace(day=1)
        zq_days = [t for t in rates.index if month_start <= t < mdate
                   and not np.isnan(rates.at[t, "zq_implied"])]
        if not zq_days:
            mt_rows.append({**info, "included": False,
                            "reason": "no in-month futures close before meeting"})
            continue
        before_entry = [t for t in zq_days if t < entry]
        asof = max(before_entry) if before_entry else min(zq_days)
        info["entry"] = max(entry, asof + timedelta(days=1))

        avg = rates.at[asof, "zq_implied"]
        r_before = effr[effr.index < asof].tail(EFFR_AVG_DAYS).mean()
        U = round(float(upper[upper.index <= asof].iloc[-1]), 2)
        r_after = (avg * N - d * r_before) / (N - d)
        delta = r_after - r_before
        probs = outcome_probs(delta)
        after = upper[upper.index > mdate]
        U_after = round(float(after.iloc[0]), 2) if len(after) else np.nan
        info.update(asof=asof, zq_implied=round(avg, 4), r_before=round(r_before, 4),
                    U_before=U, r_after=round(r_after, 4), delta=round(delta, 4),
                    U_after=U_after)

        # Rule 3: quotes at U and U - 0.25 on the as-of close.
        c = candles_by_event.get(ev, pd.DataFrame(columns=candles.columns))
        # Latest candle at or before the as-of close, per contract. Kalshi's
        # candle history has gaps on some days, so carry the last quote forward,
        # but no further back than MAX_STALE_DAYS.
        hi = ny_midnight_ts(asof + timedelta(days=1))
        q = c[(c["ts"] <= hi) & (c["ts"] > hi - MAX_STALE_DAYS * 86400)].sort_values("ts")
        q = q.groupby("ticker").last().reset_index()
        quoted = set(q.dropna(subset=["yes_bid", "yes_ask"])["strike"])
        info["n_quoted"] = len(quoted)
        if not {U, round(U - STEP, 2)} <= quoted:
            mt_rows.append({**info, "included": False,
                            "reason": "missing quotes at U or U-0.25"})
            continue
        mt_rows.append({**info, "included": True, "reason": ""})

        # Threshold rows: fair value P(level > strike), plus quotes and result.
        ev_mkts = markets[markets["event"] == ev][["ticker", "strike", "result"]]
        ev_q = q[["ticker", "ts", "yes_bid", "yes_ask", "volume", "open_interest"]]
        ev_q = ev_q.rename(columns={"ts": "quote_ts"})
        th = ev_mkts.merge(ev_q, on="ticker", how="left")
        th["fv"] = [sum(p for k, p in probs.items() if U + STEP * k > s + EPS)
                    for s in th["strike"]]
        th["result"] = (th["result"] == "yes").astype(int)
        th.insert(0, "event", ev)
        th.insert(1, "asof", asof)
        th_rows.append(th)

        # Outcome grid: every 25bp level spanning the thresholds and the FV mass.
        strikes = th["strike"]
        lo_lvl = min(strikes.min(), U + STEP * min(probs))
        hi_lvl = max(strikes.max() + STEP, U + STEP * max(probs))
        for lvl in np.arange(lo_lvl, hi_lvl + EPS, STEP):
            lvl = round(float(lvl), 2)
            k = round((lvl - U) / STEP)
            out_rows.append({"event": ev, "level": lvl, "p_fv": probs.get(k, 0.0),
                             "realized": int(abs(lvl - U_after) < EPS)})

    mt = pd.DataFrame(mt_rows)
    th = pd.concat(th_rows, ignore_index=True) if th_rows else pd.DataFrame()
    out = pd.DataFrame(out_rows)
    PROC.mkdir(parents=True, exist_ok=True)
    mt.to_csv(PROC / f"fv_meetings{args.tag}.csv", index=False)
    th.to_csv(PROC / f"fv_thresholds{args.tag}.csv", index=False)
    out.to_csv(PROC / f"fv_outcomes{args.tag}.csv", index=False)

    # ---- summary and sanity checks ----
    inc = mt[mt["included"]]
    print(f"{len(mt)} meetings, {len(inc)} included")
    print(mt.loc[~mt["included"], "reason"].value_counts().to_string(), "\n")

    # Kalshi results must agree with FRED's realized upper bound.
    chk = th.merge(mt[["event", "U_after"]], on="event")
    implied = (chk["U_after"] > chk["strike"] + EPS).astype(int)
    print(f"Result check: {(implied != chk['result']).sum()} of {len(chk)} "
          f"thresholds disagree with FRED's realized upper bound")

    # Accuracy: futures FV vs Kalshi mid, on thresholds with quotes.
    qd = th.dropna(subset=["yes_bid", "yes_ask"]).copy()
    qd["mid"] = (qd["yes_bid"] + qd["yes_ask"]) / 2
    print(f"Brier score, {len(qd)} quoted thresholds: "
          f"futures FV {((qd['fv'] - qd['result'])**2).mean():.4f} | "
          f"Kalshi mid {((qd['mid'] - qd['result'])**2).mean():.4f}")
    print(f"Mean |FV - mid|: {(qd['fv'] - qd['mid']).abs().mean():.4f}\n")

    cols = ["event", "meeting", "asof", "U_before", "delta", "U_after"]
    print(inc[cols].to_string(index=False))


if __name__ == "__main__":
    main()
