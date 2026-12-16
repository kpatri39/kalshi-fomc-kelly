"""
simulate.py: synthetic experiment on when joint Kelly beats naive Kelly.

Why: in the real backtest the two methods almost never held more than one
position per meeting, so the data could not test the brief's core question.
This experiment creates meetings where several nested thresholds are
mispriced at once, and measures how much the sizing method matters.

Model for one synthetic meeting (5 outcome levels, 4 "above X" thresholds):
  p_true  ~ Dirichlet(BASE)                 true outcome probabilities
  p_mkt   ~ Dirichlet(c_mkt * p_true)       market's (mis)pricing; smaller
                                            c_mkt = bigger mispricings
  p_hat   ~ Dirichlet(c_fv * p_true)        our noisy fair value; c_fv = inf
                                            means we know p_true exactly
  Quotes: threshold mid = P_mkt(level > X), +/- HALF_SPREAD, rounded outward
          to the cent; Kalshi taker fee as in sizing.py.
  Sizing: p_used = w * p_hat + (1 - w) * p_mkt, then naive or joint Kelly
          (the same functions as the real backtest).
  Outcome drawn from p_true; score = log(1 + realized return on bankroll),
  floored at log(1e-6) so a meeting that wipes out the bankroll counts as a
  very large (finite) loss. "ruin" counts meetings losing >= 95% of bankroll.

Both methods see identical draws in every meeting (common random numbers),
so the paired difference in log growth isolates the effect of joint sizing.

Usage (from the project root): python -m src.simulate
"""
import itertools

import numpy as np
import pandas as pd

from src.sizing import build_sides, joint_kelly, naive_kelly

SEED = 0
N_MEETINGS = 2000
BASE = np.array([0.5, 1.5, 3.0, 1.5, 0.5])   # most mass near "hold", like real FOMC
LEVELS = np.array([4.00, 4.25, 4.50, 4.75, 5.00])
STRIKES = LEVELS[:-1]                         # thresholds between adjacent levels
HALF_SPREAD = 0.01

C_MKT = [200, 50]                 # market mispricing: mild, large
C_FV = [np.inf, 200, 50]          # fair-value noise: none, mild, large
W = [0.5, 1.0]                    # shrinkage weight on our fair value
FRACTIONS = [0.25, 1.0]           # quarter Kelly and full Kelly


def dirichlet_around(rng, p, c):
    if np.isinf(c):
        return p.copy()
    return rng.dirichlet(c * p + 1e-3)


def quotes(p_mkt):
    """Threshold quotes from the market's distribution."""
    above = np.array([p_mkt[LEVELS > s + 1e-9].sum() for s in STRIKES])
    bid = np.floor((above - HALF_SPREAD) * 100) / 100
    ask = np.ceil((above + HALF_SPREAD) * 100) / 100
    return pd.DataFrame({"ticker": [f"T{s:.2f}" for s in STRIKES], "strike": STRIKES,
                         "yes_bid": np.where(bid > 0, bid, np.nan),
                         "yes_ask": np.where(ask < 1, ask, np.nan)})


def realized_return(f, sides, k):
    return float(sum(fi * (s["payoff"][k] / s["cost"] - 1) for fi, s in zip(f, sides)))


def main():
    rng = np.random.default_rng(SEED)
    # Draw every meeting once, then reuse the same draws in every scenario.
    p_true = rng.dirichlet(BASE, size=N_MEETINGS)
    outcome = np.array([rng.choice(len(LEVELS), p=p) for p in p_true])
    seeds = rng.integers(0, 2**31, size=N_MEETINGS)

    rows = []
    for c_mkt, c_fv, w, frac in itertools.product(C_MKT, C_FV, W, FRACTIONS):
        g = {"naive": [], "joint": []}
        stake = {"naive": [], "joint": []}
        ruin = {"naive": 0, "joint": 0}
        multi = 0
        for i in range(N_MEETINGS):
            r = np.random.default_rng(seeds[i])
            p_mkt = dirichlet_around(r, p_true[i], c_mkt)
            p_hat = dirichlet_around(r, p_true[i], c_fv)
            p_used = w * p_hat + (1 - w) * p_mkt
            p_used /= p_used.sum()
            sides = build_sides(LEVELS, quotes(p_mkt))
            for name, fn in (("naive", naive_kelly), ("joint", joint_kelly)):
                f = fn(p_used, sides, frac) if sides else np.zeros(0)
                ret = realized_return(f, sides, outcome[i])
                g[name].append(np.log(max(1 + ret, 1e-6)))
                ruin[name] += ret <= -0.95
                stake[name].append(f.sum())
                if name == "naive" and (f > 0).sum() >= 2:
                    multi += 1
        diff = np.array(g["joint"]) - np.array(g["naive"])
        rows.append({
            "mispricing": {200: "mild", 50: "large"}[c_mkt],
            "fv_noise": {np.inf: "none", 200: "mild", 50: "large"}[c_fv],
            "w": w, "kelly": frac,
            "naive_growth": np.mean(g["naive"]), "joint_growth": np.mean(g["joint"]),
            "diff": diff.mean(), "diff_se": diff.std(ddof=1) / np.sqrt(N_MEETINGS),
            "naive_stake": np.mean(stake["naive"]), "joint_stake": np.mean(stake["joint"]),
            "pct_multi_pos": multi / N_MEETINGS,
            "naive_ruin": ruin["naive"], "joint_ruin": ruin["joint"],
        })
        print(f"done: mispricing c={c_mkt}, fv c={c_fv}, w={w}, kelly={frac}")

    res = pd.DataFrame(rows)
    res.to_csv("data/processed/sim_results.csv", index=False)
    show = res.copy()
    for c in ("naive_growth", "joint_growth", "diff", "diff_se"):
        show[c] = (show[c] * 100).round(3)          # percent log growth per meeting
    for c in ("naive_stake", "joint_stake", "pct_multi_pos"):
        show[c] = show[c].round(3)
    show["t"] = (res["diff"] / res["diff_se"]).round(1)
    print("\nMean log growth per meeting, in % (diff = joint - naive, paired):")
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()