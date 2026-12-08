"""Limitation 4: test the State model (Arc Institute) on primary CD4+ T cells.

The released State transition models encode perturbations one-hot, so they cannot predict
knockdowns of genes absent from training (our main task). What they can do is predict
known perturbations in an unseen cell context. ST-HVG-Replogle "zero-shot Jurkat" was trained on
K562, RPE1 and HepG2 Perturb-seq and predicts the same CRISPRi knockdowns in Jurkat, a T cell
leukaemia line it never saw. We ask whether those predictions match our primary T cells,
compared with (a) the real Jurkat measurements, (b) our mean baseline and (c) our STRING
ridge model, all on the same knockdowns and genes.

Metrics per knockdown over shared readout genes (knocked-down gene excluded):
  r_all       Pearson r between prediction and our measured log fold change
  r_specific  Pearson r after subtracting, from prediction and truth, each source's average over
              the evaluated knockdowns (scale-free measure of knockdown-specific signal)
Writes results/tables/state_jurkat.csv, results/metrics/state_jurkat_per_knockdown.csv.gz,
results/figures/fig_state.png
"""
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from tcellpert.baselines import Mean
from tcellpert.config import CONDITIONS, FIGS, METRICS, N_FOLDS, PROC, RAW, RESULTS
from tcellpert.io import load_condition, load_folds
from tcellpert.models import FeatureModel

# Load State gene names
STATE = RAW / "state"
var = pickle.load(open(STATE / "var_dims.pkl", "rb"))
state_genes = np.array(var["gene_names"])


def de_matrix(path):
    """Read a State DE csv into a target x gene matrix of log2 fold changes (columns named by gene)."""
    d = pd.read_csv(path, usecols=["target", "feature", "fold_change"])
    d["lfc"] = np.log2(d.fold_change.clip(1e-3, 1e3))
    m = d.pivot(index="target", columns="feature", values="lfc")
    m.columns = state_genes[m.columns.to_numpy()]
    return m


# Load State predicted and real Jurkat effects
pred_j = de_matrix(STATE / "jurkat_pred_de.csv")
real_j = de_matrix(STATE / "jurkat_real_de.csv")
print(f"State zero-shot Jurkat: {pred_j.shape[0]} knockdowns x {pred_j.shape[1]} genes")

genes = pd.read_csv(PROC / "genes.csv")
fold_of = load_folds()


def pearson(a, b):
    """Pearson correlation of two vectors; 0 if either is constant."""
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


# Score every source per knockdown in each condition
rows = []
for cond in CONDITIONS:
    data = load_condition(cond)
    ro_names = genes.gene_name.to_numpy()[data.readout]
    shared = np.isin(ro_names, state_genes) & ~pd.Series(ro_names).duplicated().to_numpy()
    names = data.perts.target_contrast_gene_name.to_numpy()
    ok = np.isin(names, pred_j.index) & np.isin(names, real_j.index)
    idx = np.where(ok)[0]
    # out-of-fold predictions of our models for these knockdowns
    folds = data.perts.target_contrast.map(fold_of).to_numpy()
    oof = {"Mean (this dataset)": np.zeros_like(data.Y), "STRING ridge (this dataset)": np.zeros_like(data.Y)}
    for k in range(N_FOLDS):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        train, test = data.subset(tr), data.subset(te)
        oof["Mean (this dataset)"][te] = Mean().fit(train).predict(test.perts)
        oof["STRING ridge (this dataset)"][te] = FeatureModel("string", cond).fit(train).predict(test.perts)
    g = ro_names[shared]
    true = data.Y[idx][:, shared]
    sources = {
        "State zero-shot (Jurkat)": pred_j.loc[names[idx], g].to_numpy(),
        "Real Jurkat measurement": real_j.loc[names[idx], g].to_numpy(),
        **{k: v[idx][:, shared] for k, v in oof.items()},
    }
    tcol = {n: i for i, n in enumerate(g)}
    tpos = np.array([tcol.get(n, -1) for n in names[idx]])
    avg_true = true.mean(0)
    for sname, P in sources.items():
        P = np.nan_to_num(P)
        avg_p = P.mean(0)
        for i in range(len(idx)):
            keep = np.ones(len(g), dtype=bool)
            if tpos[i] >= 0:
                keep[tpos[i]] = False
            rows.append({"condition": cond, "source": sname, "knockdown": data.perts["index"].iloc[idx[i]],
                         "gene": names[idx[i]], "n_downstream": int(data.perts.n_downstream.iloc[idx[i]]),
                         "r_all": pearson(P[i, keep], true[i, keep]),
                         "r_specific": pearson((P[i] - avg_p)[keep], (true[i] - avg_true)[keep])})
    print(f"{cond}: {len(idx)} knockdowns in both State Jurkat and our data; {shared.sum()} shared readout genes")

# Summarize, test State against the other sources and write tables
per = pd.DataFrame(rows)
per.to_csv(METRICS / "state_jurkat_per_knockdown.csv.gz", index=False)
summ = per.groupby(["condition", "source"])[["r_all", "r_specific"]].mean().unstack(0)
order = ["Mean (this dataset)", "State zero-shot (Jurkat)", "Real Jurkat measurement", "STRING ridge (this dataset)"]
summ = summ.reindex(order)
tests = []
for cond in CONDITIONS:
    x = per[per.condition == cond].pivot(index="knockdown", columns="source", values="r_specific")
    for other in ["Real Jurkat measurement", "STRING ridge (this dataset)"]:
        d = x["State zero-shot (Jurkat)"] - x[other]
        tests.append({"condition": cond, "comparison": f"State vs {other}", "mean_diff": d.mean(),
                      "wilcoxon_p": wilcoxon(d).pvalue, "n": len(d)})
    tests.append({"condition": cond, "comparison": "State r_specific vs 0",
                  "mean_diff": x["State zero-shot (Jurkat)"].mean(),
                  "wilcoxon_p": wilcoxon(x["State zero-shot (Jurkat)"]).pvalue, "n": len(x)})
tests = pd.DataFrame(tests)
out = RESULTS / "tables"
summ.to_csv(out / "state_jurkat.csv")
tests.to_csv(out / "state_jurkat_tests.csv", index=False)
with pd.option_context("display.width", 200):
    print(summ.round(3))
    print(tests.round(4).to_string(index=False))

# Figure: mean r per source and condition
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
cols = ["#b8c4c6", "#e85d57", "#00a896", "#0b3c49"]
for ax, metric, lab in [(axes[0], "r_all", "Pearson r with primary T cell effect"),
                        (axes[1], "r_specific", "Knockdown-specific r")]:
    w = 0.8 / len(order)
    for i, s in enumerate(order):
        v = [per[(per.condition == c) & (per.source == s)][metric].mean() for c in CONDITIONS]
        e = [per[(per.condition == c) & (per.source == s)][metric].sem() for c in CONDITIONS]
        ax.bar(np.arange(3) + i * w, v, w, yerr=e, capsize=2, color=cols[i], label=s)
    ax.set_xticks(np.arange(3) + w * (len(order) - 1) / 2, ["Rest", "Stim 8 h", "Stim 48 h"])
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel(lab)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(FIGS / "fig_state.png", dpi=200)
