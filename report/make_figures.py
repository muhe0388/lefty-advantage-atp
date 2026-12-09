"""Report figures 1-2 (run from the repository root: python report/make_figures.py).
The other report figures are the saved outputs of notebooks 03 and 04."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.dpi": 160, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
    "axes.edgecolor": "#999999", "axes.labelcolor": "#333333",
    "xtick.color": "#555555", "ytick.color": "#555555", "font.size": 10,
})
SURF_COL = {"Hard": "#257de0", "Clay": "#f47230", "Grass": "#00b894"}
OUT = "report/figures"

# Figure 1: lefty share of match appearances per season
m = pd.read_csv("data/processed/atp_matches_clean.csv")
app = pd.concat([m[["season", "winner_hand"]].set_axis(["season", "hand"], axis=1),
                 m[["season", "loser_hand"]].set_axis(["season", "hand"], axis=1)])
app = app[app.hand.isin(["L", "R"])]
share = app.groupby("season").hand.apply(lambda h: (h == "L").mean() * 100)
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(share.index, share.values, marker="o", lw=2, ms=7, color="#257de0", mec="white", mew=1.5)
ax.axhline(10, color="#666666", lw=1, ls="--")
ax.text(2015, 10.4, "≈10% of the general population", color="#666666", fontsize=9)
ax.set_ylim(0, 20); ax.set_xticks(share.index)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))
ax.set_ylabel("Lefty share of appearances")
plt.tight_layout(); plt.savefig(f"{OUT}/fig1_lefty_share.png"); plt.close()
print("overall lefty share of appearances: %.1f%%" % ((app.hand == "L").mean() * 100))

# Figure 2: raw vs equal-strength lefty win rate by surface
raw = pd.read_csv("results/raw_win_rates.csv", index_col=0)
adj = pd.read_csv("results/equal_strength_edge.csv", index_col=0)
fig, ax = plt.subplots(figsize=(7, 3.3))
surfs = ["Hard", "Clay", "Grass"]
for i, s in enumerate(surfs):
    c = SURF_COL[s]
    ax.vlines(i - 0.12, raw.loc[s, "95% CI low"], raw.loc[s, "95% CI high"], color=c, lw=2, alpha=0.45)
    ax.plot(i - 0.12, raw.loc[s, "lefty win %"], "s", ms=8, color=c, alpha=0.45, mec="white", mew=1.5)
    ax.vlines(i + 0.12, 100 * adj.loc[s, "95% CI low"], 100 * adj.loc[s, "95% CI high"], color=c, lw=2)
    ax.plot(i + 0.12, 100 * adj.loc[s, "lefty win prob at equal strength"], "o", ms=9, color=c, mec="white", mew=1.5)
ax.axhline(50, color="#666666", lw=1, ls="--")
ax.set_xticks(range(3), surfs); ax.set_xlim(-0.6, 2.6); ax.set_ylim(42, 58)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))
ax.set_ylabel("Lefty win rate vs righties")
ax.plot([], [], "s", color="#999999", alpha=0.6, label="Raw (no control)")
ax.plot([], [], "o", color="#555555", label="At equal strength (Elo + rank)")
ax.legend(frameon=False, loc="upper left", ncol=2)
ax.grid(axis="x", visible=False)
plt.tight_layout(); plt.savefig(f"{OUT}/fig2_win_rates.png"); plt.close()
print("saved figures 1-2")
