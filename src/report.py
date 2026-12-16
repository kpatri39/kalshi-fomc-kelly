"""
report.py: cumulative-wealth chart for the README.

Replays the backtest for a few shrinkage weights (w) and plots wealth across
all 19 meetings in date order, with the in-sample / out-of-sample boundary
marked. Solid lines are joint Kelly, dashed are naive Kelly.

Usage (from the project root): python -m src.report
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.backtest import START, run

PROC = "data/processed"
SHOW_W = [0.0, 0.5, 1.0]


def main():
    th_all = pd.read_csv(f"{PROC}/fv_thresholds.csv")
    out_all = pd.read_csv(f"{PROC}/fv_outcomes.csv")
    mt = pd.read_csv(f"{PROC}/fv_meetings.csv", parse_dates=["meeting"])
    inc = mt[mt["included"]].sort_values("meeting")
    events, n_is = inc["event"].tolist(), len(inc) // 2

    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = dict(zip(SHOW_W, ["tab:gray", "tab:blue", "tab:red"]))
    for w in SHOW_W:
        for method, style in (("joint", "-"), ("naive", "--")):
            df, _ = run(events, method, w, th_all, out_all)
            wealth = [START] + list(START + df["pnl"].cumsum())
            ax.plot(range(len(wealth)), wealth, style, color=colors[w],
                    label=f"{method}, w={w}")
    ax.axvline(n_is, color="black", lw=0.8)
    ax.text(n_is + 0.2, ax.get_ylim()[1], " out-of-sample", va="top", fontsize=9)
    ax.set_xticks(range(1, len(events) + 1))
    ax.set_xticklabels([e.split("-")[-1] for e in events], rotation=60, fontsize=8)
    ax.set_ylabel("Wealth ($, start $1,000)")
    ax.set_title("Kalshi FOMC thresholds: joint vs naive quarter-Kelly, after fees")
    ax.legend(fontsize=8, ncol=3, loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    Path("figures").mkdir(exist_ok=True)
    fig.savefig("figures/wealth.png", dpi=150)
    print("Saved figures/wealth.png")


if __name__ == "__main__":
    main()