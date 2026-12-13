"""Figure: internal vs held-out-continent AUC (a) and per-continent gap (b) vs number of training events."""

import glob
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
BLUE, ORANGE, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#b4b2a9", "#1f1e1c", "#6b6a63"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False})

run = sorted(glob.glob(str(REPO / "experiments/*_m03_training_diversity")))[-1]
d = pd.read_csv(Path(run) / "fold_metrics.csv")
sizes = sorted(d.n_events.unique())
g = d.groupby("n_events")[["internal_auc", "transfer_auc"]].agg(["mean", "std"])

fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True)
for col, colour, label in [("internal_auc", BLUE, "Internal random split"),
                           ("transfer_auc", ORANGE, "Held-out continent")]:
    m, s = g[(col, "mean")], g[(col, "std")]
    a.fill_between(sizes, m - s, m + s, color=colour, alpha=0.15, lw=0)
    a.plot(sizes, m, color=colour, lw=2, marker="o", ms=5)
    a.annotate(label, (sizes[0], m.iloc[0]), xytext=(2, 14 if col == "internal_auc" else -18),
               textcoords="offset points", ha="left", color=INK)
a.set_ylabel("ROC-AUC (XGBoost, mean ± s.d.)")
a.set_title("(a) Internal vs transfer skill", loc="left", color=INK)

gap = d.groupby(["region", "n_events"]).gap.mean().unstack()
for region, row in gap.iterrows():
    eu = region == "Europe"
    b.plot(sizes, row.values, color=ORANGE if eu else GREY, lw=2 if eu else 1.2, marker="o", ms=5 if eu else 3,
           zorder=3 if eu else 2)
    nudge = {"Asia": 4, "Africa": -4}.get(region, 0)  # their end values almost coincide
    b.annotate(region, (sizes[-1], row.values[-1]), xytext=(5, nudge), textcoords="offset points",
               va="center", color=INK if eu else MUTED, fontsize=8)
b.axhline(0, color=MUTED, lw=0.8)
b.set_ylabel("Optimism gap (internal − transfer AUC)")
b.set_title("(b) Gap by held-out continent", loc="left", color=INK)

for ax in (a, b):
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes, [str(s) for s in sizes])
    ax.minorticks_off()
    ax.set_xlabel("Number of training flood events")
    ax.grid(axis="y", color="#e6e4dd", lw=0.6)
b.set_xlim(sizes[0] / 1.3, sizes[-1] * 3.2)  # room for the direct labels
for out in (REPO / "outputs/figures/m03_training_diversity", REPO / "outputs/figures/paper/fig5_training_diversity"):
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=600)
    fig.savefig(out.with_suffix(".pdf"))
