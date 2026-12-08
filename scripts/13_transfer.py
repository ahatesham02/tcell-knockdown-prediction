"""Rest -> activated transfer: predict a knockdown's effect in stimulated T cells.

Scenario: a gene has been screened in resting cells (cheap, abundant) and we want its
effect after 8 h or 48 h of activation. Evaluated on target genes kept in both Rest and
the target condition, with the same gene folds as everything else (training genes have
both conditions measured; test genes only contribute their Rest measurement as input).

Models (all predict the stimulated effect of the test gene):
  mean_stim        mean stimulated effect of training genes (ignores the Rest measurement)
  copy_rest        the gene's resting effect, unchanged
  shift_rest       mean_stim + (rest effect - mean rest effect)
  ridge_rest       ridge from the gene's resting effect (PCA, 100 comp.) to its stimulated deviation
  ridge_esmc       ridge from ESM C features only (as in week 1, trained in the stimulated condition)
  ridge_rest+esmc  stacked: ridge on ESM C fitted to the out-of-fold residual of ridge_rest

Also writes a ranking of state-specific knockdowns: genes whose stimulated effect is
least explained by their resting effect (low rest-stim correlation, strong effects).

Outputs: results/metrics/transfer_{per_knockdown.csv.gz,summary.csv},
         results/tables/state_specific_knockdowns.csv, results/figures/fig_transfer.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from tcellpert.config import FIGS, METRICS, N_FOLDS, PROC, RESULTS, TOP_K
from tcellpert.io import load_condition, load_folds
from tcellpert.metrics import evaluate, summarize
from tcellpert.models import FeatureSource

ALPHAS = np.logspace(0, 6, 13)


def ridge_fit_predict(Xtr, Rtr, Xte):
    """Standardize and clip features, fit RidgeCV on training rows, and predict test rows."""
    sc = StandardScaler().fit(Xtr)
    m = RidgeCV(alphas=ALPHAS).fit(np.clip(sc.transform(Xtr), -5, 5), Rtr)
    return m.predict(np.clip(sc.transform(Xte), -5, 5))


# Load Rest data and evaluate each stimulated target condition
fold_of = load_folds()
rest = load_condition("Rest")
genes = pd.read_csv(PROC / "genes.csv")
records, pairs = [], []
for target in ["Stim8hr", "Stim48hr"]:
    stim = load_condition(target)
    common = np.intersect1d(rest.perts.target_contrast, stim.perts.target_contrast)
    ir = pd.Series(range(len(rest.perts)), index=rest.perts.target_contrast).loc[common].to_numpy()
    is_ = pd.Series(range(len(stim.perts)), index=stim.perts.target_contrast).loc[common].to_numpy()
    R_rest, R_rest_full, Y = rest.Y[ir], rest.Y_full[ir], stim.Y[is_]
    perts = stim.perts.iloc[is_].reset_index(drop=True)
    tpos = stim.target_readout_pos()[is_]
    folds = perts.target_contrast.map(fold_of).to_numpy()
    esm = FeatureSource("esmc_mid", target)
    X_esm, has_esm = esm.transform(perts)
    print(f"{target}: {len(common)} genes kept in both Rest and {target}")

    # Fit and evaluate every model per gene fold
    for k in range(N_FOLDS):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        mean_stim, mean_rest = Y[tr].mean(0), R_rest[tr].mean(0)
        Rtr = Y[tr] - mean_stim
        pca = PCA(n_components=100, random_state=0).fit(R_rest_full[tr])
        Ztr, Zte = pca.transform(R_rest_full[tr]), pca.transform(R_rest_full[te])
        h_tr, h_te = has_esm[tr], has_esm[te]
        preds = {
            "mean_stim": np.tile(mean_stim, (len(te), 1)),
            "copy_rest": R_rest[te],
            "shift_rest": mean_stim + (R_rest[te] - mean_rest),
            "ridge_rest": mean_stim + ridge_fit_predict(Ztr, Rtr, Zte),
        }
        p = np.tile(mean_stim, (len(te), 1))
        p[h_te] += ridge_fit_predict(X_esm[tr][h_tr], Rtr[h_tr], X_esm[te][h_te])
        preds["ridge_esmc"] = p
        # stacked: ESM C explains what the rest-effect model leaves; the stage-1 fit on training
        # genes is out-of-fold (inner 5-fold) so stage 2 learns from honest residuals
        inner = np.arange(len(tr)) % 5
        oof = np.zeros_like(Rtr)
        for j in range(5):
            a, b = inner != j, inner == j
            oof[b] = ridge_fit_predict(Ztr[a], Rtr[a], Ztr[b])
        stage1_te = preds["ridge_rest"] - mean_stim
        p = preds["ridge_rest"].copy()
        p[h_te] = mean_stim + stage1_te[h_te] + ridge_fit_predict(X_esm[tr][h_tr], (Rtr - oof)[h_tr], X_esm[te][h_te])
        preds["ridge_rest+esmc"] = p
        for name, pred in preds.items():
            m = evaluate(pred, Y[te], mean_stim, tpos[te], TOP_K)
            m.insert(0, "knockdown", perts["index"].to_numpy()[te])
            m.insert(0, "fold", k)
            m.insert(0, "condition", target)
            m.insert(0, "model", name)
            records.append(m)

    # state specificity: correlation between a gene's rest and stimulated effect
    for i, g in enumerate(common):
        keep = np.ones(Y.shape[1], dtype=bool)
        if tpos[i] >= 0:
            keep[tpos[i]] = False
        a, b = R_rest[i, keep], Y[i, keep]
        pairs.append({"gene_id": g, "condition": target,
                      "rest_vs_stim_r": float(np.corrcoef(a, b)[0, 1]),
                      "n_downstream_rest": int(rest.perts.n_downstream.iloc[ir[i]]),
                      "n_downstream_stim": int(perts.n_downstream.iloc[i])})

# Summarize and write metrics
per = pd.concat(records, ignore_index=True)
summary = summarize(per)
per.to_csv(METRICS / "transfer_per_knockdown.csv.gz", index=False)
summary.to_csv(METRICS / "transfer_summary.csv", index=False)
cols = ["pearson_all", "pearson_topk", "pearson_resid", "skill_mse"]
for c in ["Stim8hr", "Stim48hr"]:
    s = summary[summary.condition == c].set_index("model")
    print(f"\n== Rest -> {c}")
    print(s[[f"{m}_mean" for m in cols]].sort_values("skill_mse_mean", ascending=False).round(4).to_string())

# state-specific knockdowns: strong in the stimulated condition, weakly related to rest effect
pairs = pd.DataFrame(pairs).merge(genes[["gene_id", "gene_name"]], on="gene_id")
(RESULTS / "tables").mkdir(parents=True, exist_ok=True)
strong = pairs[pairs.n_downstream_stim >= 100].sort_values("rest_vs_stim_r")
strong.to_csv(RESULTS / "tables" / "state_specific_knockdowns.csv", index=False)
print("\nMost state-specific strong knockdowns (lowest rest-vs-stim r):")
print(strong.head(15)[["gene_name", "condition", "rest_vs_stim_r", "n_downstream_rest", "n_downstream_stim"]]
      .round(3).to_string(index=False))

# Figure: transfer models per target condition
order = ["mean_stim", "copy_rest", "shift_rest", "ridge_esmc", "ridge_rest", "ridge_rest+esmc"]
labels = ["Mean (stim)", "Copy rest", "Rest + shift", "Ridge: ESM C", "Ridge: rest effect", "Ridge: rest + ESM C"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
for ax, metric, lab in [(axes[0], "pearson_all", "Pearson r (all readout genes)"),
                        (axes[1], "skill_mse", "MSE skill vs. mean (%)")]:
    w = 0.8 / len(order)
    for i, m in enumerate(order):
        s = summary[summary.model == m].set_index("condition").reindex(["Stim8hr", "Stim48hr"])
        sc = 100 if metric == "skill_mse" else 1
        ax.bar(np.arange(2) + i * w, sc * s[f"{metric}_mean"], w, yerr=sc * s[f"{metric}_std"], capsize=2,
               label=labels[i], color=plt.cm.viridis(i / (len(order) - 1)))
    ax.set_xticks(np.arange(2) + w * (len(order) - 1) / 2, ["Rest -> Stim 8 h", "Rest -> Stim 48 h"])
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel(lab)
if (summary.skill_mse_mean * 100).min() < -30:
    axes[1].set_ylim(bottom=-30)
    w = 0.8 / len(order)
    for i, m in enumerate(order):
        s = summary[summary.model == m].set_index("condition").reindex(["Stim8hr", "Stim48hr"])
        for j, v in enumerate(100 * s["skill_mse_mean"]):
            if v < -30:  # bar runs off the axis: print its value at the bottom
                axes[1].text(j + i * w, -28.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=8,
                             color="white", rotation=90)
handles, labs = axes[0].get_legend_handles_labels()
fig.legend(handles, labs, loc="lower center", ncol=6, fontsize=8.5, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(FIGS / "fig_transfer.png", dpi=200)
