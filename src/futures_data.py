"""
futures_data.py: pull and cache the rate data used for fair value.

  ZQ=F      continuous front-month 30-day fed funds futures (Yahoo Finance).
            On any date in month M this is the month-M contract, which settles
            to 100 (average daily EFFR over month M). Yahoo does not keep
            expired individual contracts, so this is the only history available.
  EFFR      effective fed funds rate, daily (FRED).
  DFEDTARU  upper bound of the FOMC target range, daily (FRED). This is the
            rate Kalshi's KXFED / FED contracts settle on.

Raw downloads are cached under data/raw/rates/. A merged daily table is
written to data/processed/rates_daily.csv.

Note on timing: FRED publishes EFFR for day t on the morning of t+1. The
fair-value step must only use EFFR dated strictly before the entry date.

Usage (from the project root):
    python -m src.futures_data
    python -m src.futures_data --refresh   # ignore the cache and re-download
"""
import argparse
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

RAW = Path("data/raw/rates")
OUT = Path("data/processed")
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"


def fred(series_id, refresh=False):
    """Daily FRED series as a float Series indexed by date (missing values dropped)."""
    path = RAW / f"{series_id}.csv"
    if refresh or not path.exists():
        r = requests.get(FRED_URL.format(series_id), timeout=30)
        r.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(r.text)
    df = pd.read_csv(path)
    date_col = "observation_date" if "observation_date" in df.columns else "DATE"
    s = pd.to_numeric(df[series_id], errors="coerce")  # FRED uses "." for missing
    s.index = pd.to_datetime(df[date_col]).dt.date
    return s.dropna().rename(series_id.lower())


def zq_front(refresh=False):
    """Front-month ZQ close and implied average rate (100 - price), indexed by date."""
    path = RAW / "ZQ_front.csv"
    if refresh or not path.exists():
        df = yf.Ticker("ZQ=F").history(period="max", auto_adjust=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path)
    df = pd.read_csv(path)

    # Yahoo stamps futures with a timezone; keep the New York calendar date only.
    dates = pd.to_datetime(df["Date"], utc=True).dt.tz_convert("America/New_York").dt.date
    out = pd.DataFrame({"zq_close": df["Close"].values}, index=dates)
    out["zq_implied"] = 100 - out["zq_close"]
    return out[~out.index.duplicated(keep="last")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    zq = zq_front(args.refresh)
    effr = fred("EFFR", args.refresh)
    upper = fred("DFEDTARU", args.refresh)

    # One row per futures trading day. FRED values are attached as of that date,
    # forward-filled from earlier dates only, so no look-ahead is introduced here.
    daily = zq.copy()
    daily.index.name = "date"
    for s in (effr, upper):
        aligned = s.reindex(daily.index.union(s.index)).ffill()
        daily[s.name] = aligned.reindex(daily.index)
    daily = daily.sort_index()

    OUT.mkdir(parents=True, exist_ok=True)
    daily.to_csv(OUT / "rates_daily.csv")
    print(f"ZQ=F: {len(zq)} days ({zq.index.min()} to {zq.index.max()})")
    print(f"EFFR: {len(effr)} days, DFEDTARU: {len(upper)} days")

    # Sanity check: in a month with no rate change, the front contract's implied
    # rate should sit close to that month's average EFFR.
    lo, hi = pd.Timestamp("2023-10-01").date(), pd.Timestamp("2023-10-31").date()
    chk = daily.loc[(daily.index >= lo) & (daily.index <= hi)]
    print("\nSanity check, Oct 2023 (no rate change that month):")
    print(f"  mean ZQ implied: {chk['zq_implied'].mean():.4f}   "
          f"mean EFFR: {chk['effr'].mean():.4f}")
    print(f"\nSaved {OUT / 'rates_daily.csv'} ({len(daily)} rows)")


if __name__ == "__main__":
    main()