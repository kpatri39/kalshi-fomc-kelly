"""
backtest.py: naive vs joint fractional Kelly across past FOMC meetings.

Rules (fixed in advance)
  Kelly fraction   0.25 for both methods.
  Split            included meetings in date order; first half in-sample (IS),
                   second half out-of-sample (OOS).
  Tuning           only the shrinkage weight w in W_GRID, chosen separately for
                   each method by total log growth on IS meetings, then frozen.
  Execution        one entry per meeting at the as-of close: buy at the ask
                   (YES) or 1 - bid (NO), whole contracts only, taker fee rounded
                   up to the cent per order, held to settlement. Each method
                   starts with $1,000 and compounds.
  Assumption       fills at the quoted price for the full size (no depth data).

Outputs (data/processed/):
  bt_grid.csv      IS and OOS results for every w, both methods
  bt_meetings.csv  P&L by meeting at each method's chosen w
  bt_trades.csv    every order placed at the chosen w

Usage (from the project root):
    python -m src.backtest                                  # primary
    python -m src.backtest --tag _robust --split-after 2024-06-30
        # robustness: reads fv_*_robust.csv, keeps the primary IS/OOS boundary
"""
import argparse

import numpy as np
import pandas as pd

from src.sizing import joint_kelly, meeting_inputs, naive_kelly, order_fee

PROC = "data/processed"
FRACTION = 0.25
W_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
START = 1000.0
METHODS = {"naive": naive_kelly, "joint": joint_kelly}


def run(events, method, w, th_all, out_all, log_trades=False):
    """Simulate one method at one w over a list of meetings."""
    wealth, rows, trades = START, [], []
    for ev in events:
        levels, _, _, p, sides, out = meeting_inputs(ev, w, th_all, out_all)
        realized = int(np.argmax(out["realized"].to_numpy()))
        f = METHODS[method](p, sides, FRACTION)
        spent = payout = fees = 0.0
        n_orders = 0
        for s, fi in zip(sides, f):
            if fi <= 0:
                continue
            n = int(fi * wealth // s["cost"])
            if n == 0:
                continue
            fee = float(order_fee(s["price"], n))
            pay = n * float(s["payoff"][realized])
            spent += n * s["price"] + fee
            payout += pay
            fees += fee
            n_orders += 1
            if log_trades:
                trades.append({"event": ev, "method": method, "w": w, "side": s["side"],
                               "strike": s["strike"], "price": s["price"], "contracts": n,
                               "fee": fee, "payout": pay})
        pnl = payout - spent
        rows.append({"event": ev, "method": method, "w": w, "start_wealth": round(wealth, 2),
                     "staked": round(spent, 2), "fees": round(fees, 2), "orders": n_orders,
                     "pnl": round(pnl, 2), "return": pnl / wealth})
        wealth += pnl
    return pd.DataFrame(rows), trades


def summarize(df):
    r = df["return"]
    return {"meetings": len(df), "traded": int((df["orders"] > 0).sum()),
            "total_return": float(np.prod(1 + r) - 1),
            "log_growth": float(np.log1p(r).sum()),
            "worst": float(r.min()), "fees": float(df["fees"].sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="suffix of fv_*/bt_* files")
    ap.add_argument("--split-after", default=None,
                    help="IS = meetings on or before this date (default: first half)")
    args = ap.parse_args()
    tag = args.tag

    th_all = pd.read_csv(f"{PROC}/fv_thresholds{tag}.csv")
    out_all = pd.read_csv(f"{PROC}/fv_outcomes{tag}.csv")
    mt = pd.read_csv(f"{PROC}/fv_meetings{tag}.csv", parse_dates=["meeting"])
    inc = mt[mt["included"]].sort_values("meeting")
    events = inc["event"].tolist()
    if args.split_after:
        n_is = int((inc["meeting"] <= pd.Timestamp(args.split_after)).sum())
    else:
        n_is = len(events) // 2
    is_ev, oos_ev = events[:n_is], events[n_is:]
    span = lambda evs: f"({evs[0]} .. {evs[-1]})" if evs else "(none)"
    print(f"{len(events)} meetings: IS {len(is_ev)} {span(is_ev)}, "
          f"OOS {len(oos_ev)} {span(oos_ev)}\n")
    if not is_ev or not oos_ev:
        raise SystemExit("Need at least one meeting on each side of the split.")

    grid = []
    for method in METHODS:
        for w in W_GRID:
            for split, evs in (("IS", is_ev), ("OOS", oos_ev)):
                df, _ = run(evs, method, w, th_all, out_all)
                grid.append({"method": method, "w": w, "split": split, **summarize(df)})
    grid = pd.DataFrame(grid)
    grid.to_csv(f"{PROC}/bt_grid{tag}.csv", index=False)
    show = grid.copy()
    for c in ("total_return", "worst"):
        show[c] = (show[c] * 100).round(2).astype(str) + "%"
    show["log_growth"] = show["log_growth"].round(4)
    show["fees"] = show["fees"].round(2)
    print("Grid (IS used for selection; OOS shown for transparency):")
    print(show.to_string(index=False), "\n")

    # Choose w per method on IS only, then report frozen OOS results.
    meetings, all_trades = [], []
    for method in METHODS:
        g = grid[(grid["method"] == method) & (grid["split"] == "IS")]
        w_star = float(g.loc[g["log_growth"].idxmax(), "w"])
        for split, evs in (("IS", is_ev), ("OOS", oos_ev)):
            df, tr = run(evs, method, w_star, th_all, out_all, log_trades=True)
            df.insert(0, "split", split)
            meetings.append(df)
            all_trades += tr
            s = summarize(df)
            print(f"{method:5s} w*={w_star:.2f} {split:3s}: total {s['total_return']*100:+.2f}%  "
                  f"log growth {s['log_growth']:+.4f}  worst {s['worst']*100:+.2f}%  "
                  f"traded {s['traded']}/{s['meetings']}  fees ${s['fees']:.2f}")

    meetings = pd.concat(meetings, ignore_index=True)
    meetings.to_csv(f"{PROC}/bt_meetings{tag}.csv", index=False)
    pd.DataFrame(all_trades).to_csv(f"{PROC}/bt_trades{tag}.csv", index=False)
    print(f"\nSaved bt_grid{tag}.csv, bt_meetings{tag}.csv, bt_trades{tag}.csv to {PROC}/")


if __name__ == "__main__":
    main()