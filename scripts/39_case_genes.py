"""Case analysis: for which genes does cross-state transfer beat prediction without T cell data, and why.

Task shown: Rest -> Stim48hr (cross-half design). For each knockdown we compare
  cross-state  gated model of 35_cross_state.py --crosshalf (uses the measured rest effect)
  no T cell    gated never-screened model of 28_gated_transfer.py (gate_full_noise; K562 + gene features)
and two measured quantities from the donor-pair data (target gene excluded, 200 largest genes):
  carry_r   r between the rest effect in donor pair a and the 48 h effect in pair b
  repro_r   r between the 48 h effect in pair a and in pair b (how reproducible the target effect is)
Writes results/tables/case_genes.csv, paper/figures/fig_case_genes.pdf/.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import os

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("CAP6545_DATA", Path.home() / "data" / "cap6545"))
PROC, RESULTS = DATA / "processed", ROOT / "results"
METRICS = RESULTS / "metrics"


def load_donor_halves():
    """Load the cached per-donor-pair log fold changes (script 21).

    Returns:
        Dict of donor pair -> DataFrame (rows: knockdowns, columns: genes.csv order).
    """
    z = np.load(PROC / "donor_halves.npz")
    return {p: pd.DataFrame(z[f"{p}__lfc"], index=z[f"{p}__obs"]) for p in z["pairs"]}


SRC, TGT = "Rest", "Stim48hr"
CASES = {
    "SAGA / Mediator\n(strong, carries over)": ["SUPT20H", "TADA1", "SGF29", "MED12"],
    "T cell signalling\n(features blind)": ["AHR", "PRKAR1A", "SIK3", "TRAF3"],
    "Mitochondria\n(core machinery)": ["ATP5PO", "LRPPRC", "MIPEP", "TFAM"],
    "Failures\n(effect changes)": ["RAC2", "MCAT", "COPRS", "SFXN1"],
}
SCATTER = ["SUPT20H", "AHR", "ATP5PO", "RAC2"]

# Load the knockdown table and gene index
perts = pd.read_csv(PROC / "selected_perturbations.csv", index_col="index")
genes = pd.read_csv(PROC / "genes.csv")
gid = dict(zip(genes.gene_name, genes.gene_id))
gcol = dict(zip(genes.gene_id, genes.col))

# Per-knockdown skill of the cross-state, feature-only and never-screened models
x = pd.read_csv(METRICS / "cross_state_crosshalf_per_knockdown.csv.gz",
                usecols=["target", "source", "model", "knockdown", "skill_mse", "gate"])
x = x[(x.target == TGT) & (x.source == SRC)]
cross = x[x.model == "gated"].groupby("knockdown").agg(cross=("skill_mse", "mean"), gate=("gate", "mean"))
feat = x[x.model == "features"].groupby("knockdown").skill_mse.mean().rename("features")
g = pd.read_csv(METRICS / "gated_std_per_knockdown.csv.gz", usecols=["model", "knockdown", "skill_mse"])
never = g[g.model == "gate_full_noise"].groupby("knockdown").skill_mse.mean().rename("never")
tab = cross.join(feat).join(never)
tab["gene"] = tab.index.map(perts.target_contrast_gene_name)
tab["n_down"] = tab.index.map(perts.n_downstream)

# Donor pairs and the six disjoint splits
H = load_donor_halves()
P = list(H)
SPLITS = [(P[0], P[5]), (P[5], P[0]), (P[1], P[4]), (P[4], P[1]), (P[2], P[3]), (P[3], P[2])]


def pair_effects(sym, a, b):
    """Source effect in pair a, target effect in pair b and target effect in pair a for gene sym.

    The target gene itself is zeroed and only the 200 genes with the largest source plus
    pair-a target effect are kept.

    Returns:
        (xs, xt, xr), each of length 200.
    """
    e = gid[sym]
    xs, xt, xr = (H[p].loc[f"{e}_{c}"].to_numpy().copy() for p, c in ((a, SRC), (b, TGT), (a, TGT)))
    for v in (xs, xt, xr):
        v[gcol[e]] = 0
    top = np.argsort(-(np.abs(xs) + np.abs(xr)))[:200]
    return xs[top], xt[top], xr[top]


def corr_stats(sym):
    """Mean over donor splits of (carry_r, repro_r) for gene sym.

    carry_r is r(source in pair a, target in pair b); repro_r is r(target in pair a, target in pair b).
    """
    out = []
    for a, b in SPLITS:
        xs, xt, xr = pair_effects(sym, a, b)
        out.append([np.corrcoef(xs, xt)[0, 1], np.corrcoef(xr, xt)[0, 1]])
    return np.mean(out, 0)


# Case table
rows = []
for case, gl in CASES.items():
    for s in gl:
        r = tab[tab.gene == s].iloc[0]
        c, rep = corr_stats(s)
        rows.append(dict(case=case.split("\n")[0], gene=s, n_down=int(r.n_down), cross_state=100 * r.cross,
                         no_tcell=100 * r.never, features_only=100 * r.features, gate=r.gate,
                         carry_r=c, repro_r=rep))
out = pd.DataFrame(rows)
out.round(3).to_csv(RESULTS / "tables" / "case_genes.csv", index=False)
print(out.round(2).to_string())

# overall comparison by strength (all knockdowns of this task)
for lo, hi in [(30, 300), (300, 1000), (1000, 1e9)]:
    s = tab[(tab.n_down >= lo) & (tab.n_down < hi)]
    print(f"{lo}-{hi}: n={len(s)} cross {100*s.cross.mean():.1f}  no T cell {100*s.never.mean():.1f}  "
          f"cross better in {100*(s.cross > s.never).mean():.0f}%")

# Figure, top row: source vs target effect for one example gene per case
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10})
fig = plt.figure(figsize=(10.5, 7))
gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.15], hspace=0.55, wspace=0.35)
for k, s in enumerate(SCATTER):
    ax = fig.add_subplot(gs[0, k])
    xs, xt, _ = pair_effects(s, *SPLITS[0])
    ax.scatter(xs, xt, s=6, alpha=0.6, color="#3b6ea5", lw=0)
    lim = np.percentile(np.abs(np.r_[xs, xt]), 99) * 1.1
    ax.plot([-lim, lim], [-lim, lim], color="0.6", lw=0.8, ls="--")
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    r = out[out.gene == s].iloc[0]
    fmt = lambda v: "0" if abs(v) < 0.5 else f"{v:+.0f}"
    ax.set_title(f"{s}\ncross-state {fmt(r.cross_state)}%, no T cell {fmt(r.no_tcell)}%", fontsize=9.5)
    ax.text(0.04, 0.93, f"r = {r.carry_r:.2f}", transform=ax.transAxes, fontsize=9)
    ax.set_xlabel("effect at rest (donors 1,2)")
    if k == 0:
        ax.set_ylabel("effect at 48 h (donors 3,4)")

# Figure, bottom row: skill per case gene
ax = fig.add_subplot(gs[1, :])
xpos, labels, centers = [], [], []
i = 0
for case, gl in CASES.items():
    start = i
    for s in gl:
        xpos.append(i); labels.append(s); i += 1
    centers.append(((start + i - 1) / 2, case)); i += 0.8
xpos = np.array(xpos)
ax.bar(xpos - 0.2, out.cross_state, 0.4, color="#3b6ea5", label="cross-state (measured rest effect)")
ax.bar(xpos + 0.2, out.no_tcell, 0.4, color="#d08c3a", label="no T cell data (K562 + gene features)")
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(xpos); ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9)
ax.set_ylabel("skill at 48 h (%)")
ymin = ax.get_ylim()[0]
for cx, case in centers:
    ax.text(cx, 79, case, ha="center", va="top", fontsize=9.5)
ax.set_ylim(min(ymin, -35), 82)
ax.legend(loc="lower left", fontsize=9, frameon=False)
for f in ["pdf", "png"]:
    fig.savefig(ROOT / "paper" / "figures" / f"fig_case_genes.{f}", dpi=200, bbox_inches="tight")
