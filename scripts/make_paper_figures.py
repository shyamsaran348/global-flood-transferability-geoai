"""Publication figures (600 dpi PNG + PDF) built from the saved result tables in outputs/tables.

Figure numbers follow the manuscript (paper/manuscript/manuscript_src.md).
"""

import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

REPO = Path(__file__).resolve().parents[1]
T, OUT = REPO / "outputs/tables", REPO / "outputs/figures/paper"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"
INK, MUTED, GRID, LAND = "#1f1e1c", "#6b6a63", "#e6e4dd", "#ecebe6"
CAUSE_COLOURS = {"heavy/torrential rain": BLUE, "monsoon": AQUA, "tropical cyclone": ORANGE,
                 "snowmelt/ice": MAGENTA, "dam/levee failure": YELLOW}
CONTINENTS = ["Africa", "Asia", "Europe", "North America", "Oceania", "South America"]
BLUES = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#104281"])
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9,
                     "axes.titlelocation": "left", "legend.frameon": False, "axes.axisbelow": True})
land = gpd.read_file(REPO / "data/raw/naturalearth/ne_110m_land.geojson")


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=600)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def basemap(ax):
    land.plot(ax=ax, color=LAND, edgecolor="#cfcdc4", linewidth=0.3)
    ax.set_xlim(-180, 180), ax.set_ylim(-58, 80), ax.set_aspect("equal")
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_xlabel(""), ax.set_ylabel("")  # geopandas adds geodetic axis labels
    for s in ax.spines.values():
        s.set_visible(False)


ev = pd.read_csv(T / "m03_per_event_xgb.csv")
ev["cause"] = ev.cause_group.where(ev.cause_group.isin(CAUSE_COLOURS), "heavy/torrential rain")

# Figure 1: study events by flood mechanism + counts by continent
fig = plt.figure(figsize=(7.2, 3.4), constrained_layout=True)
gs = fig.add_gridspec(1, 2, width_ratios=[3.2, 1])
ax = fig.add_subplot(gs[0])
basemap(ax)
for cause, c in CAUSE_COLOURS.items():
    d = ev[ev.cause == cause]
    ax.scatter(d.lon, d.lat, s=6, color=c, edgecolor="white", linewidth=0.2, label=f"{cause} ({len(d)})", zorder=3)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=6.5, markerscale=1.6, handletextpad=0.2)
ax.set_title("(a) 879 study events by recorded flood mechanism")
ax2 = fig.add_subplot(gs[1])
n = ev.continent.value_counts().reindex(CONTINENTS[::-1])
ax2.barh(n.index, n.values, color=BLUE, height=0.6)
for y, v in enumerate(n.values):
    ax2.text(v + 5, y, str(v), va="center", fontsize=7)
ax2.set_xlabel("Events"), ax2.set_title("(b) Events by continent")
ax2.set_xlim(0, n.max() * 1.25), ax2.grid(axis="x", color=GRID, lw=0.6)
save(fig, "fig1_study_events")

# Figure 2: ROC-AUC by validation scheme
sm = pd.read_csv(T / "m03_scheme_metrics.csv")
order = ["random", "block_1deg", "block_2.5deg", "block_5deg", "block_10deg", "event_5fold", "country_5fold",
         "leave_one_continent_out"]
labels = ["Random pixels", "1° blocks", "2.5° blocks", "5° blocks", "10° blocks", "Unseen events",
          "Unseen countries", "Unseen continents"]
fig, ax = plt.subplots(figsize=(7.2, 3.0), constrained_layout=True)
x = np.arange(len(order))
for m, c, lab in [("xgb", BLUE, "XGBoost"), ("rf", AQUA, "Random forest"), ("lr", ORANGE, "Logistic regression")]:
    v = sm[sm.model == m].set_index("scheme").loc[order, "roc_auc"]
    ax.plot(x, v.values, color=c, lw=2, marker="o", ms=4, label=lab)
    ax.annotate(f"{v.iloc[-1]:.3f}", (x[-1], v.iloc[-1]), xytext=(5, 0), textcoords="offset points", va="center",
                fontsize=7, color=INK)
ax.axvspan(0.5, 4.5, color=GRID, alpha=0.5, lw=0)
ax.text(2.5, 0.948, "spatial blocks", ha="center", color=MUTED, fontsize=7)
ax.set_xticks(x, labels, rotation=20, ha="right")
ax.set_ylabel("ROC-AUC (mean of folds)"), ax.set_xlim(-0.3, len(order) - 0.3)
ax.grid(axis="y", color=GRID, lw=0.6), ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.45))
save(fig, "fig2_validation_schemes")

# Figure 3: continent swap matrix
sw = pd.read_csv(T / "m03_continent_swap_auc.csv", index_col=0).reindex(index=CONTINENTS, columns=CONTINENTS)
fig, ax = plt.subplots(figsize=(4.6, 3.8), constrained_layout=True)
im = ax.imshow(sw.values, cmap=BLUES, vmin=0.75, vmax=0.95)
for i in range(6):
    for j in range(6):
        v = sw.values[i, j]
        if np.isnan(v):
            ax.text(j, i, "–", ha="center", va="center", color=MUTED)
        else:
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.88 else INK)
short = ["Africa", "Asia", "Europe", "N. America", "Oceania", "S. America"]
ax.set_xticks(range(6), short, rotation=35, ha="right"), ax.set_yticks(range(6), short)
ax.set_xlabel("Test continent"), ax.set_ylabel("Training continent")
for s in ax.spines.values():
    s.set_visible(False)
fig.colorbar(im, ax=ax, shrink=0.8, label="ROC-AUC")
save(fig, "fig3_continent_swap")

# Figure 4: per-event ROC-AUC under event hold-out (map + distribution by mechanism)
fig = plt.figure(figsize=(7.2, 3.4), constrained_layout=True)
gs = fig.add_gridspec(1, 2, width_ratios=[3.2, 1.2])
ax = fig.add_subplot(gs[0])
basemap(ax)
d = ev.sort_values("roc_auc", ascending=False)  # weakest events drawn on top
rev = LinearSegmentedColormap.from_list("risk", ["#104281", "#86b6ef", "#f7c6a9", "#eb6834", "#a8340d"])
sc = ax.scatter(d.lon, d.lat, c=d.roc_auc, cmap=rev.reversed(), vmin=0.6, vmax=1.0, s=7, edgecolor="white",
                linewidth=0.2, zorder=3)
fig.colorbar(sc, ax=ax, orientation="horizontal", shrink=0.5, pad=0.02, label="Per-event ROC-AUC (unseen event)",
             extend="min")
ax.set_title("(a) Skill of event-held-out predictions")
ax2 = fig.add_subplot(gs[1])
causes = ["tropical cyclone", "monsoon", "heavy/torrential rain", "dam/levee failure", "snowmelt/ice"]
data = [ev.loc[ev.cause == c, "roc_auc"].values for c in causes]
bp = ax2.boxplot(data, orientation="horizontal", widths=0.55, patch_artist=True, showfliers=True,
                 flierprops=dict(marker="o", ms=2, mfc=MUTED, mec="none"), medianprops=dict(color=INK))
for patch, c in zip(bp["boxes"], causes):
    patch.set_facecolor(CAUSE_COLOURS[c]), patch.set_alpha(0.8), patch.set_edgecolor("none")
ax2.set_yticks(range(1, 6), [f"{c}\n(n = {len(v)})" for c, v in zip(causes, data)], fontsize=6.5)
ax2.set_xlabel("Per-event ROC-AUC"), ax2.set_title("(b) By flood mechanism")
ax2.grid(axis="x", color=GRID, lw=0.6)
save(fig, "fig4_per_event_skill")

# Figure 5: training diversity (its own script writes fig5_training_diversity.png/.pdf at 600 dpi)
subprocess.run([sys.executable, str(REPO / "scripts/fig_training_diversity.py")], check=True)

# Figure 6: conformal coverage on unseen continents and its recovery with local labels
fs = pd.read_csv(T / "m04_fewshot_curve.csv")
cov = pd.read_csv(T / "m04_coverage_by_continent.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)
k0 = cov[cov.conformal == "marginal"].set_index("region").reindex(CONTINENTS)
a.barh(short[::-1], k0.coverage.values[::-1], color=[ORANGE if r == "Europe" else BLUE for r in CONTINENTS[::-1]],
       height=0.6)
a.axvline(0.9, color=INK, lw=1, ls="--")
a.text(0.9, 5.65, "target 0.90", ha="center", fontsize=7, va="bottom")
for y, v in enumerate(k0.coverage.values[::-1]):
    a.text(v - 0.002, y, f"{v:.3f}", va="center", ha="right", fontsize=7, color="white")
a.set_ylim(-0.5, 6.1), a.set_xlim(0.78, 0.94), a.set_xlabel("Empirical coverage of 90% conformal sets")
a.set_title("(a) No target labels"), a.grid(axis="x", color=GRID, lw=0.6)
designs = [("pixels", "#b4b2a9", "same events as test (optimistic)", "--"),
           ("events_1", ORANGE, "1 other event", "-"), ("events_5", BLUE, "5 other events", "-")]
for d, c, lab, ls in designs:
    g = fs[fs.design == d].groupby("k_target").coverage
    mean, lo, hi = g.mean(), g.min(), g.max()
    b.fill_between(mean.index, lo, hi, color=c, alpha=0.15, lw=0)
    b.plot(mean.index, mean.values, color=c, lw=2, ls=ls, marker="o", ms=3.5, label=lab)
b.axhline(0.9, color=INK, lw=1, ls="--")
b.set_xticks([0, 25, 50, 100, 200]), b.set_xlabel("Labelled pixels from the unseen continent (k)")
b.set_ylabel("Coverage (mean; band = range of continents)", fontsize=7)
b.set_title("(b) Local recalibration by label source")
b.legend(fontsize=6.5, loc="lower left"), b.grid(axis="y", color=GRID, lw=0.6)
save(fig, "fig6_conformal_coverage")

# Figure 7: SHAP importance by continent and AOA
shp = pd.read_csv(T / "m05_shap_by_continent.csv", index_col=0)
top = shp["global"].sort_values(ascending=False).index[:10]
rel = shp.loc[top, CONTINENTS]
aoa = pd.read_csv(T / "m05_aoa.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.4), constrained_layout=True, gridspec_kw={"width_ratios": [1.35, 1]})
im = a.imshow(rel.values, cmap=BLUES, aspect="auto")
for i in range(rel.shape[0]):
    for j in range(rel.shape[1]):
        v = rel.values[i, j]
        a.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white" if v > 0.6 else INK)
a.set_xticks(range(6), short, rotation=35, ha="right"), a.set_yticks(range(len(top)), top)
for s in a.spines.values():
    s.set_visible(False)
a.set_title("(a) Mean |SHAP| (top 10 predictors)")
fig.colorbar(im, ax=a, shrink=0.7, label="mean |SHAP|")
w = 0.38
for k, (inside, c, lab) in enumerate([(True, BLUE, "inside AOA"), (False, ORANGE, "outside AOA")]):
    v = aoa[aoa.inside_aoa == inside].set_index("continent").reindex(CONTINENTS)
    b.barh(np.arange(6) + (w / 2 if inside else -w / 2), v.roc_auc.values, height=w, color=c, label=lab)
share = aoa[~aoa.inside_aoa].set_index("continent").reindex(CONTINENTS).share
b.set_yticks(range(6), [f"{s} ({p:.0%} out)" for s, p in zip(short, share)], fontsize=6.5)
b.set_xlim(0.75, 0.96), b.set_xlabel("ROC-AUC on the unseen continent")
b.set_title("(b) Area of applicability (AOA)")
b.legend(loc="upper center", bbox_to_anchor=(0.4, -0.16), ncol=2, fontsize=6.5)
b.grid(axis="x", color=GRID, lw=0.6), b.invert_yaxis()
save(fig, "fig7_explanation")
print("figures written to", OUT)
