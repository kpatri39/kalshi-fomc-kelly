"""
kalshi_data.py: pull and cache Kalshi FOMC threshold-market data.

For every settled meeting in the KXFED / legacy FED series:
  1. list its threshold markets ("Will the upper bound be above X%?")
  2. pull daily candlesticks (YES bid / ask / last) for each market

Raw API responses are cached under data/raw/kalshi/, so reruns don't
re-download. Flattened tables are written to data/processed/.

Usage (from the project root):
    python -m src.kalshi_data              # all settled meetings
    python -m src.kalshi_data --limit 2    # quick test on the 2 most recent
"""
import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

BASE = "https://external-api.kalshi.com/trade-api/v2"
SERIES = "KXFED"  # /events with this series returns KXFED-* and legacy FED-* meetings
RAW = Path("data/raw/kalshi")
OUT = Path("data/processed")
SLEEP = 0.25      # polite delay between requests

session = requests.Session()


def get(path, params=None, retries=5):
    """GET with exponential backoff on rate limits / server errors. 404 -> None."""
    url = f"{BASE}{path}"
    for attempt in range(retries):
        r = session.get(url, params=params, timeout=30)
        time.sleep(SLEEP)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 404:
            return None
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
    raise RuntimeError(f"Failed after {retries} retries: {url} {params}")


def paginate(path, key, params):
    """Follow Kalshi's cursor pagination; return every item under `key`."""
    items, params = [], dict(params)
    while True:
        d = get(path, params) or {}
        items += d.get(key, [])
        cursor = d.get("cursor")
        if not cursor:
            return items
        params["cursor"] = cursor


def cached(path: Path, fetch):
    """Return cached JSON if present, otherwise fetch, save, and return it."""
    if path.exists():
        return json.loads(path.read_text())
    data = fetch()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return data


def to_ts(s):
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())


def strike_of(m):
    """Threshold in %. Prefer the API field; fall back to the ticker suffix (-T4.25)."""
    if m.get("floor_strike") is not None:
        return float(m["floor_strike"])
    match = re.search(r"-T(\d+(?:\.\d+)?)$", m["ticker"])
    return float(match.group(1)) if match else None


def px(candle, side):
    """Closing price of a candle block in dollars.

    Live tier uses `close_dollars`; historical tier uses `close`.
    Both are dollar strings (e.g. "0.0500" = 5 cents). None if no value.
    """
    b = candle.get(side) or {}
    for key in ("close_dollars", "close"):
        if b.get(key) is not None:
            return float(b[key])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="only the N most recent settled meetings (for testing)")
    args = ap.parse_args()

    cutoff = to_ts(get("/historical/cutoff")["market_settled_ts"])
    events = paginate("/events", "events", {"series_ticker": SERIES, "limit": 200})
    print(f"{len(events)} events listed; historical cutoff "
          f"{datetime.fromtimestamp(cutoff, timezone.utc):%Y-%m-%d}")

    market_rows, candle_rows, done = [], [], 0
    for ev in events:  # listed newest first
        et = ev["event_ticker"]
        markets = cached(RAW / "markets" / f"{et}.json", lambda: (
            paginate("/markets", "markets", {"event_ticker": et, "limit": 200})
            or paginate("/historical/markets", "markets", {"event_ticker": et, "limit": 200})
        ))

        # Skip future meetings (unsettled) and anything that came back empty.
        if not markets or any(m.get("result") not in ("yes", "no") for m in markets):
            continue

        n_candles = 0
        for m in markets:
            tk = m["ticker"]
            close_ts = to_ts(m["close_time"])
            open_ts = to_ts(m["open_time"]) if m.get("open_time") else close_ts - 400 * 86400

            # Markets that settled before the cutoff live in the historical tier.
            if close_ts < cutoff:
                path = f"/historical/markets/{tk}/candlesticks"
            else:
                path = f"/series/{SERIES}/markets/{tk}/candlesticks"
            params = {"start_ts": open_ts, "end_ts": close_ts, "period_interval": 1440}
            candles = cached(RAW / "candles" / f"{tk}.json",
                             lambda: (get(path, params) or {}).get("candlesticks", []))

            market_rows.append({
                "event": et, "ticker": tk, "strike": strike_of(m),
                "strike_type": m.get("strike_type"), "result": m["result"],
                "open_time": m.get("open_time"), "close_time": m["close_time"],
            })
            for c in candles:
                ts = c.get("end_period_ts")
                candle_rows.append({
                    "event": et, "ticker": tk, "strike": strike_of(m), "ts": ts,
                    "date": datetime.fromtimestamp(ts, timezone.utc).date() if ts else None,
                    "yes_bid": px(c, "yes_bid"), "yes_ask": px(c, "yes_ask"),
                    "last": px(c, "price"),
                    "volume": float(c.get("volume_fp") or c.get("volume") or 0),
                    "open_interest": float(c.get("open_interest_fp") or c.get("open_interest") or 0),
                })
            n_candles += len(candles)

        print(f"{et}: {len(markets)} markets, {n_candles} daily candles")
        done += 1
        if args.limit and done >= args.limit:
            break

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(market_rows).to_csv(OUT / "kalshi_markets.csv", index=False)
    pd.DataFrame(candle_rows).to_csv(OUT / "kalshi_candles.csv", index=False)
    print(f"Saved {len(market_rows)} markets and {len(candle_rows)} candles "
          f"for {done} settled meetings to {OUT}/")


if __name__ == "__main__":
    main()