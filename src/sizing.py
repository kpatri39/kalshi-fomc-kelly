"""
sizing.py: naive vs joint fractional Kelly for Kalshi FOMC threshold contracts.

Setup for one meeting
  Outcomes   the 25bp levels the upper bound can land on (exactly one happens).
  Contracts  each threshold "above X" can be bought two ways:
               YES at the ask           pays $1 if level > X
               NO  at 1 - (YES bid)     pays $1 if level <= X
             A side is tradable only if its price is strictly between 0 and 1.
  Cost       price + Kalshi taker fee, fee per contract = 0.07 * P * (1 - P)
             (order fees are rounded up to the cent in the backtest).

Probabilities (handling fair-value uncertainty by shrinkage)
  p_used = w * p_futures + (1 - w) * p_kalshi
  where p_kalshi is the outcome distribution implied by Kalshi mid prices.
  w = 1 trusts futures fully; w = 0 means "the market is right" (no trades).

Naive Kelly (baseline): each tradable side sized on its own as a binary bet,
  f = (q - c) / (1 - c) if positive, with q = P(side pays) and c = its cost.
  Ignores that the thresholds are nested. If the total exceeds the bankroll,
  everything is scaled down proportionally.

Joint Kelly: choose all positions together to maximise
  sum_over_outcomes p(outcome) * log(1 + sum_i f_i * R_i(outcome)),
  f_i >= 0, sum f_i <= 1, where R_i is the return per $1 on side i.
  Because every side's payoff is written out over the same outcomes, the
  nesting / correlation between thresholds is accounted for automatically.

Both methods use the same p_used and the same Kelly fraction, so the only
difference between them is joint vs. independent sizing.

Usage (from the project root): python -m src.sizing FED-24DEC   (demo, one meeting)
"""
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TAKER_FEE = 0.07
EPS = 1e-9


def fee_per_contract(price):
    return TAKER_FEE * price * (1 - price)


def order_fee(price, n):
    """Kalshi taker fee for an order of n contracts, rounded up to the cent."""
    return np.ceil(100 * TAKER_FEE * n * price * (1 - price) - EPS) / 100


def kalshi_implied_probs(levels, th):
    """Outcome distribution implied by Kalshi mids.

    A(s) = P(level > s) is read from each quoted threshold's mid; missing
    strikes are filled by linear interpolation (1 below the lowest quote,
    0 above the highest) and A is forced to be non-increasing. Then
    P(level = L_k) = A(L_{k-1}) - A(L_k), with A = 1 below the grid.
    """
    q = th.dropna(subset=["yes_bid", "yes_ask"])
    s = q["strike"].to_numpy()
    mid = ((q["yes_bid"] + q["yes_ask"]) / 2).to_numpy()
    order = np.argsort(s)
    A = np.interp(levels, s[order], mid[order], left=1.0, right=0.0)
    A = np.minimum.accumulate(np.clip(A, 0, 1))
    upper = np.concatenate([[1.0], A[:-1]])
    p = np.clip(upper - A, 0, None)
    return p / p.sum()


def build_sides(levels, th):
    """Every tradable side, with its cost and payoff vector over the outcome levels."""
    sides = []
    for _, r in th.iterrows():
        above = (levels > r["strike"] + EPS).astype(float)
        if pd.notna(r["yes_ask"]) and 0 < r["yes_ask"] < 1:
            p = float(r["yes_ask"])
            sides.append({"ticker": r["ticker"], "strike": r["strike"], "side": "YES",
                          "price": p, "cost": p + fee_per_contract(p), "payoff": above})
        if pd.notna(r["yes_bid"]) and 0 < r["yes_bid"] < 1:
            p = 1 - float(r["yes_bid"])
            sides.append({"ticker": r["ticker"], "strike": r["strike"], "side": "NO",
                          "price": p, "cost": p + fee_per_contract(p), "payoff": 1 - above})
    return sides


def returns_matrix(sides):
    """R[i, k] = return per $1 on side i if outcome k happens."""
    return np.array([s["payoff"] / s["cost"] - 1 for s in sides])


def naive_kelly(p, sides, fraction):
    f = np.zeros(len(sides))
    for i, s in enumerate(sides):
        q = float(p @ s["payoff"])
        c = s["cost"]
        if q > c:
            f[i] = (q - c) / (1 - c)
    f *= fraction
    if f.sum() > 1:
        f /= f.sum()
    return f


def joint_kelly(p, sides, fraction):
    if not sides:
        return np.zeros(0)
    R = returns_matrix(sides)
    n = len(sides)
    # Only sides with positive expected return can enter the optimum.
    if (R @ p).max() <= 0:
        return np.zeros(n)

    def neg_growth(f):
        W = np.maximum(1 + f @ R, 1e-12)
        return -float(p @ np.log(W))

    def grad(f):
        W = np.maximum(1 + f @ R, 1e-12)
        return -(R * (p / W)).sum(axis=1)

    res = minimize(neg_growth, np.zeros(n), jac=grad, method="SLSQP",
                   bounds=[(0, 1)] * n,
                   constraints=[{"type": "ineq", "fun": lambda f: 1 - f.sum(),
                                 "jac": lambda f: -np.ones(n)}],
                   options={"maxiter": 500, "ftol": 1e-12})
    f = np.clip(res.x, 0, None)
    f[f < 1e-6] = 0
    return fraction * f


def meeting_inputs(event, w, th_all, out_all):
    """Outcome levels, p_used, and tradable sides for one meeting."""
    th = th_all[th_all["event"] == event].sort_values("strike")
    out = out_all[out_all["event"] == event].sort_values("level")
    levels = out["level"].to_numpy()
    p_fut = out["p_fv"].to_numpy()
    p_kal = kalshi_implied_probs(levels, th)
    p_used = w * p_fut + (1 - w) * p_kal
    return levels, p_fut, p_kal, p_used / p_used.sum(), build_sides(levels, th), out


def main():
    event = sys.argv[1] if len(sys.argv) > 1 else None
    th_all = pd.read_csv("data/processed/fv_thresholds.csv")
    out_all = pd.read_csv("data/processed/fv_outcomes.csv")
    event = event or th_all["event"].iloc[0]
    w, fraction = 0.5, 0.25
    levels, p_fut, p_kal, p, sides, _ = meeting_inputs(event, w, th_all, out_all)

    print(f"{event}  (w = {w}, Kelly fraction = {fraction})")
    print(pd.DataFrame({"level": levels, "p_futures": p_fut.round(3),
                        "p_kalshi": p_kal.round(3), "p_used": p.round(3)}).to_string(index=False))
    fn, fj = naive_kelly(p, sides, fraction), joint_kelly(p, sides, fraction)
    rows = [{"side": f"{s['side']} >{s['strike']}", "price": s["price"],
             "P(pays)": round(float(p @ s["payoff"]), 3),
             "naive_f": round(a, 4), "joint_f": round(b, 4)}
            for s, a, b in zip(sides, fn, fj) if a > 0 or b > 0]
    print("\nNon-zero positions (fraction of bankroll):")
    print(pd.DataFrame(rows).to_string(index=False) if rows else "  none")
    print(f"\nTotal staked: naive {fn.sum():.3f} | joint {fj.sum():.3f}")


if __name__ == "__main__":
    main()