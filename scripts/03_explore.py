"""Day 2: quick look at the processed matrices. Writes figures and results/data_summary.md.

Questions answered:
  1. How strong are the knockdown effects in each condition?
  2. How similar is the same knockdown across conditions (how T cell context matters)?
  3. How similar is a knockdown to the average knockdown (how hard the "mean" baseline is to beat)?
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tcellpert.config import PROC, RESULTS, FIGS, CONDITIONS

FIGS.mkdir(parents=True, exist_ok=True)
# Load readout genes, filter funnel and per-condition effect matrices
readout = pd.read_csv(PROC / "readout_genes.csv")["col"].to_numpy()
funnel = pd.read_csv(RESULTS / "filter_funnel.csv")
data = {}
for c in CONDITIONS:
    p = pd.read_csv(PROC / f"perts_{c}.csv")
    data[c] = (p, np.load(PROC / f"lfc_{c}.npy")[:, readout])


def rowcorr(a, b):
    """Row-wise Pearson correlation between matching rows of two 2D arrays."""
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1) + 1e-12)


# Panel 1: distribution of knockdown effect sizes
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for c in CONDITIONS:
    ax[0].hist(np.log10(data[c][0].n_downstream), bins=40, histtype="step", lw=1.5, label=c)
ax[0].set(xlabel="log10(# genes changed by the knockdown)", ylabel="knockdowns", title="Effect size per knockdown")
ax[0].legend()

# same knockdown in two conditions
pairs, cross = [("Rest", "Stim8hr"), ("Rest", "Stim48hr"), ("Stim8hr", "Stim48hr")], {}
for a, b in pairs:
    pa, xa = data[a]
    pb, xb = data[b]
    common = np.intersect1d(pa.target_contrast, pb.target_contrast)
    ia = pd.Series(range(len(pa)), index=pa.target_contrast).loc[common].to_numpy()
    ib = pd.Series(range(len(pb)), index=pb.target_contrast).loc[common].to_numpy()
    cross[f"{a} vs {b}"] = rowcorr(xa[ia], xb[ib])
ax[1].boxplot(list(cross.values()), tick_labels=[k.replace(" vs ", "\nvs\n") for k in cross], showfliers=False)
ax[1].set(ylabel="Pearson r (readout genes)", title="Same knockdown, different condition")

# leave-one-out mean baseline: correlation of each knockdown with the mean of all others
loo = {}
for c in CONDITIONS:
    x = data[c][1]
    mean_others = (x.sum(0, keepdims=True) - x) / (len(x) - 1)
    loo[c] = rowcorr(x, mean_others)
ax[2].boxplot(list(loo.values()), tick_labels=CONDITIONS, showfliers=False)
ax[2].set(ylabel="Pearson r (readout genes)", title="Knockdown vs mean of all other knockdowns")
fig.tight_layout()
fig.savefig(FIGS / "data_overview.png", dpi=150)

# Write the markdown summary
lines = ["# Data summary", "", "## Filter funnel", "", funnel.to_markdown(index=False), "",
         "## Matrices", "", "| Condition | Knockdowns | Readout genes | Median genes changed |", "|---|---|---|---|"]
for c in CONDITIONS:
    p, x = data[c]
    lines.append(f"| {c} | {len(p)} | {x.shape[1]} | {int(p.n_downstream.median())} |")
lines += ["", "## Same knockdown across conditions (median Pearson r, readout genes)", ""]
lines += [f"- {k}: {np.median(v):.3f} (n = {len(v)})" for k, v in cross.items()]
lines += ["", "## Leave-one-out mean baseline (median Pearson r)", ""]
lines += [f"- {c}: {np.median(v):.3f}" for c, v in loo.items()]
(RESULTS / "data_summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
