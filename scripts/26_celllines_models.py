"""Measured effects in four other cell types as predictors, extra metrics, and donor checks.

Builds on script 24 (K562). Adds the essential-gene screens in RPE1 (Replogle 2022), Jurkat
and HepG2 (Nadig 2025; pseudobulked by script 25).

1. Features: PCA of each cell line's knockdown effects over its expressed genes (features/<line>.npz)
   and a combined `celllines` feature (each line's components standardised, zeros where the line
   lacks the gene, plus one indicator per line).
2. Similarity: Pearson r between the T cell effect and each cell line's effect for the same
   knockdown (shared expressed readout genes, target excluded), on knockdowns measured in all four
   lines, so the lines are compared on the same genes. Not noise-corrected (only K562 has a
   replicate screen); compare the lines with each other, not with script 24's corrected values.
3. Cross-validated models (same gene folds as everything else): ridge on each cell line, on all
   cell lines, and on cell lines + STRING, next to the mean, linear PCA, ESM C, STRING and the stacks
   (script 20, with and without K562 base models).
   Scored (a) on knockdowns measured in all four lines, (b) on knockdowns measured in at least one.
4. Extra metrics used by recent benchmarks (tcellpert.metrics.set_metrics): discrimination score and
   top-50 DE-gene overlap, computed from out-of-fold predictions within each test fold.
5. Donor-held-out check of the ridge models (train on one donor pair, score against the other
   pair, same gene folds; per-pair estimates cached by script 21).

Outputs: results/metrics/celllines_*.csv(.gz), results/tables/celllines_*.csv, celllines.tex,
         results/figures/fig_celllines.png (+ paper copies)
"""
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.decomposition import PCA

from tcellpert.baselines import Mean, RidgePCA
from tcellpert.celllines import LABEL, MIN_EXPR, load_effects
from tcellpert.config import CONDITIONS, FEATURES, FIGS, METRICS, N_FOLDS, PROC, PROJECT, RESULTS, TOP_K
from tcellpert.io import ConditionData, load_condition, load_donor_halves, load_folds
from tcellpert.metrics import evaluate, set_metrics, summarize
from tcellpert.models import FeatureModel

TABLES = RESULTS / "tables"
LINES = os.environ.get("CELLLINES", "k562,rpe1,jurkat,hepg2").split(",")  # override only for testing
COND_LABEL = {"Rest": "Rest", "Stim8hr": "Stim 8 h", "Stim48hr": "Stim 48 h"}

# ---------------------------------------------------------------------------
# 1. features
# ---------------------------------------------------------------------------
# Load each line's effects and save a PCA embedding per line
eff, ctrl = {}, {}
for line in LINES:
    eff[line], ctrl[line] = load_effects(line)
    expressed = ctrl[line].index[(ctrl[line] >= MIN_EXPR).to_numpy()]
    eff[line] = eff[line][expressed]
    if line != "k562":  # k562.npz is written by script 24 (128 components, genome-wide)
        k = min(64, len(eff[line]) - 1)
        emb = PCA(n_components=k, random_state=0).fit_transform(eff[line].to_numpy())
        np.savez(FEATURES / f"{line}.npz", emb=emb.astype(np.float32), gene_id=eff[line].index.to_numpy().astype(str))
    print(f"{LABEL[line]}: {len(eff[line])} targeted genes, {len(expressed)} expressed genes")

# Combine standardized per-line embeddings into one feature
blocks, union = [], sorted(set().union(*[set(eff[l].index) for l in LINES]))
for line in LINES:
    z = np.load(FEATURES / f"{line}.npz")
    E = pd.DataFrame(z["emb"][:, :64], index=z["gene_id"])
    E = (E - E.mean()) / E.std()
    B = E.reindex(union).fillna(0.0)
    B[f"has_{line}"] = np.isin(union, E.index).astype(np.float32)
    blocks.append(B)
comb = pd.concat(blocks, axis=1)
np.savez(FEATURES / "celllines.npz", emb=comb.to_numpy(dtype=np.float32), gene_id=np.array(union, dtype=str))
print(f"combined cell-line feature: {len(union)} genes x {comb.shape[1]} columns")

# ---------------------------------------------------------------------------
# 2. similarity on knockdowns measured in all four lines
# ---------------------------------------------------------------------------
def pearson(a, b):
    """Pearson correlation of two vectors; NaN if either is constant."""
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else np.nan


# Correlate T cell effects with each line's effect
genes = pd.read_csv(PROC / "genes.csv")
readout = pd.read_csv(PROC / "readout_genes.csv")
shared = readout.gene_id[np.logical_and.reduce([readout.gene_id.isin(eff[l].columns) for l in LINES])].to_numpy()
in_all = set.intersection(*[set(eff[l].index) for l in LINES])
in_any = set(union)
cols = genes.set_index("gene_id").loc[shared, "col"].to_numpy()
sim = []
for cond in CONDITIONS:
    d = load_condition(cond)
    for i, p in d.perts.iterrows():
        g = p.target_contrast
        if g not in in_all:
            continue
        keep = shared != g
        t = d.Y_full[i, cols][keep]
        for line in LINES:
            sim.append({"condition": cond, "knockdown": p["index"], "gene_id": g, "line": line,
                        "n_downstream": int(p.n_downstream), "r": pearson(t, eff[line].loc[g, shared].to_numpy()[keep])})
sim = pd.DataFrame(sim)
sim.to_csv(TABLES / "celllines_similarity.csv", index=False)
sim_tab = sim.groupby(["line", "condition"]).r.median().unstack()[CONDITIONS].reindex(LINES)
strong = sim[sim.n_downstream >= 100].groupby(["line", "condition"]).r.median().unstack()[CONDITIONS].reindex(LINES)
n_sim = sim.groupby("condition").knockdown.nunique()
print(f"\nMedian r with T cell effects ({len(shared)} shared readout genes; knockdowns in all 4 lines: "
      f"{n_sim.to_dict()}):\n{sim_tab.round(3).to_string()}\nstrong knockdowns (>=100 genes):\n{strong.round(3).to_string()}")
# Paired tests: Jurkat vs the other lines
x = sim.pivot_table(index=["condition", "knockdown"], columns="line", values="r")
if "jurkat" in LINES:
    sim_tests = pd.DataFrame([{"comparison": f"jurkat vs {o}", "median_diff": (x.jurkat - x[o]).median(),
                               "wilcoxon_p": wilcoxon(x.jurkat - x[o]).pvalue, "n": len(x)}
                              for o in LINES if o != "jurkat"])
    sim_tests.to_csv(TABLES / "celllines_similarity_tests.csv", index=False)
    print(sim_tests.to_string(index=False))
pd.concat({"all": sim_tab, "strong": strong}).to_csv(TABLES / "celllines_similarity_summary.csv")

# ---------------------------------------------------------------------------
# 3-4. cross-validated models with out-of-fold predictions
# ---------------------------------------------------------------------------
# Model specs, then CV per condition and fold
specs = {"mean": lambda c: Mean(), "ridge_pca": lambda c: RidgePCA(),
         "ridge:esmc_mid": lambda c: FeatureModel("esmc_mid", c), "ridge:string": lambda c: FeatureModel("string", c),
         **{f"ridge:{l}": (lambda c, l=l: FeatureModel(l, c)) for l in LINES},
         "ridge:celllines": lambda c: FeatureModel("celllines", c),
         "ridge:k562+string": lambda c: FeatureModel("k562+string", c),
         "ridge:celllines+string": lambda c: FeatureModel("celllines+string", c)}
fold_of = load_folds()
recs, srecs = [], []
for cond in CONDITIONS:
    data = load_condition(cond)
    folds = data.perts.target_contrast.map(fold_of).to_numpy()
    tpos = data.target_readout_pos()
    any_mask = data.perts.target_contrast.isin(in_any).to_numpy()
    for k in range(N_FOLDS):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        train, test = data.subset(tr), data.subset(te)
        mu = train.Y.mean(0)
        sub = any_mask[te]
        for name, make in specs.items():
            pred = make(cond).fit(train).predict(test.perts)
            m = evaluate(pred, test.Y, mu, tpos[te], TOP_K)
            m.insert(0, "knockdown", test.perts["index"].to_numpy())
            m.insert(0, "fold", k)
            m.insert(0, "condition", cond)
            m.insert(0, "model", name)
            recs.append(m)
            sm = set_metrics(pred[sub], test.Y[sub], mu, tpos[te][sub])
            sm.insert(0, "knockdown", test.perts["index"].to_numpy()[sub])
            sm.insert(0, "fold", k)
            sm.insert(0, "condition", cond)
            sm.insert(0, "model", name)
            srecs.append(sm)
    print(f"{cond}: CV done", flush=True)
# Add the earlier stacks and write per-knockdown metrics
per = pd.concat(recs, ignore_index=True)
stacks = pd.concat([pd.read_csv(METRICS / "improved_per_knockdown.csv.gz").query("model == 'stack_all_convex'")
                    .assign(model="stack"),
                    pd.read_csv(METRICS / "improved_k562_per_knockdown.csv.gz").query("model == 'stack_all_convex'")
                    .assign(model="stack+k562")])
per = pd.concat([per, stacks[per.columns]], ignore_index=True)
per.to_csv(METRICS / "celllines_per_knockdown.csv.gz", index=False)
kd_gene = pd.concat([pd.read_csv(PROC / f"perts_{c}.csv")[["index", "target_contrast"]] for c in CONDITIONS]) \
    .set_index("index").target_contrast
per["gene_id"] = per.knockdown.map(kd_gene)

models = ["mean", "ridge_pca", "ridge:esmc_mid", "ridge:string", "stack", "ridge:rpe1", "ridge:hepg2", "ridge:jurkat",
          "ridge:k562", "ridge:celllines", "ridge:k562+string", "ridge:celllines+string", "stack+k562"]
models = [m for m in models if m in specs or m.startswith("stack")]
labels = {"mean": "Mean", "ridge_pca": "Linear PCA", "ridge:esmc_mid": "ESM C", "ridge:string": "STRING",
          "stack": "Stack (previous)", "ridge:rpe1": "RPE1 effect", "ridge:hepg2": "HepG2 effect",
          "ridge:jurkat": "Jurkat effect", "ridge:k562": "K562 effect", "ridge:celllines": "All 4 cell lines",
          "ridge:k562+string": "K562 + STRING", "ridge:celllines+string": "4 cell lines + STRING",
          "stack+k562": "Stack + K562"}
# Summaries on knockdowns in all lines and in any line
out = []
for subset, genes_in in [("in all 4 lines", in_all), ("in any line", in_any)]:
    s = summarize(per[per.gene_id.isin(genes_in)])
    s.insert(0, "subset", subset)
    s["n"] = s.model.map(per[per.gene_id.isin(genes_in) & (per.model == "mean")].groupby("model").size()).fillna(
        per[per.gene_id.isin(genes_in) & (per.model == "mean")].shape[0])
    out.append(s)
summary = pd.concat(out)
summary.to_csv(METRICS / "celllines_summary.csv", index=False)
for subset in ["in all 4 lines", "in any line"]:
    t = summary[summary.subset == subset].pivot(index="model", columns="condition", values="skill_mse_mean")
    nkd = per[per.gene_id.isin(in_all if subset == "in all 4 lines" else in_any) & (per.model == "mean")].shape[0]
    print(f"\nMSE skill (%), knockdowns {subset} (n = {nkd}):")
    print((100 * t.reindex(models)[CONDITIONS]).round(2).rename(index=labels).to_string())

# Paired Wilcoxon tests between models
sig = []
for cond in CONDITIONS:
    x = per[(per.condition == cond) & per.gene_id.isin(in_any)].pivot(index="knockdown", columns="model", values="skill_mse")
    for a, b in [("ridge:celllines+string", "ridge:k562+string"), ("ridge:celllines+string", "stack+k562"),
                 ("stack+k562", "stack"), ("stack+k562", "ridge:k562+string")]:
        d = x[a] - x[b]
        sig.append({"condition": cond, "comparison": f"{a} vs {b}", "mean_diff_pct": 100 * d.mean(),
                    "wilcoxon_p": wilcoxon(d).pvalue, "n": len(d)})
    x = per[(per.condition == cond) & per.gene_id.isin(in_all)].pivot(index="knockdown", columns="model", values="skill_mse")
    for o in [f"ridge:{l}" for l in LINES if l != "jurkat" and "jurkat" in LINES]:
        d = x["ridge:jurkat"] - x[o]
        sig.append({"condition": cond, "comparison": f"ridge:jurkat vs {o} (in all 4)", "mean_diff_pct": 100 * d.mean(),
                    "wilcoxon_p": wilcoxon(d).pvalue, "n": len(d)})
sig = pd.DataFrame(sig)
sig.to_csv(TABLES / "celllines_tests.csv", index=False)
print(sig.round(5).to_string(index=False))

# Set-level metrics (discrimination, DE overlap)
sper = pd.concat(srecs, ignore_index=True)
sper.to_csv(METRICS / "celllines_setmetrics_per_knockdown.csv.gz", index=False)
smodels = [m for m in models if not m.startswith("stack")]
fm = sper.groupby(["condition", "model", "fold"])[["discrimination", "de_overlap"]].mean()
ssum = fm.groupby(["condition", "model"]).agg(["mean", "std"])
ssum.columns = [f"{a}_{b}" for a, b in ssum.columns]
ssum = ssum.reset_index()
ssum.to_csv(METRICS / "celllines_setmetrics_summary.csv", index=False)
print("\nDiscrimination score (lower is better, 0.5 = random) and top-50 DE overlap, knockdowns in any line:")
print(ssum.pivot(index="model", columns="condition", values="discrimination_mean").reindex(smodels)[CONDITIONS]
      .rename(index=labels).round(3).to_string())
print(ssum.pivot(index="model", columns="condition", values="de_overlap_mean").reindex(smodels)[CONDITIONS]
      .rename(index=labels).round(3).to_string())

if os.environ.get("SKIP_DONOR"):
    sys.exit(0)
# ---------------------------------------------------------------------------
# 5. donor-held-out ridge models
# ---------------------------------------------------------------------------
# Disjoint donor splits
halves = load_donor_halves()
pairs = list(halves)
donors = sorted({d for p in pairs for d in p.split("_")})
splits = []
for p in pairs:
    q = "_".join(sorted(set(donors) - set(p.split("_"))))
    if q in halves and (q, p) not in splits:
        splits.append((p, q))
readout_cols = readout["col"].to_numpy()
dspecs = {"mean": lambda c: Mean(), "ridge:string": lambda c: FeatureModel("string", c),
          "ridge:k562": lambda c: FeatureModel("k562", c), "ridge:k562+string": lambda c: FeatureModel("k562+string", c),
          "ridge:celllines+string": lambda c: FeatureModel("celllines+string", c)}
# Train on one donor half, score on the other, per fold
drec = []
for cond in CONDITIONS:
    perts = pd.read_csv(PROC / f"perts_{cond}.csv")
    for A, B in splits:
        keep = perts[perts["index"].isin(halves[A].index) & perts["index"].isin(halves[B].index)].reset_index(drop=True)
        folds = keep.target_contrast.map(fold_of).to_numpy()
        for trh, teh in [(A, B), (B, A)]:
            Yf = halves[trh].loc[keep["index"]].to_numpy()
            data = ConditionData(cond, keep, Yf, Yf[:, readout_cols], readout_cols)
            target = halves[teh].loc[keep["index"]].to_numpy()[:, readout_cols]
            tpos = data.target_readout_pos()
            for k in range(N_FOLDS):
                tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
                train = data.subset(tr)
                mu = train.Y.mean(0)
                for name, make in dspecs.items():
                    pred = make(cond).fit(train).predict(keep.iloc[te])
                    m = evaluate(pred, target[te], mu, tpos[te], TOP_K)
                    m.insert(0, "knockdown", keep["index"].to_numpy()[te])
                    m.insert(0, "fold", k)
                    m.insert(0, "split", f"{trh}->{teh}")
                    m.insert(0, "condition", cond)
                    m.insert(0, "model", name)
                    drec.append(m)
    print(f"{cond}: donor-held-out done", flush=True)
# Summaries and paired tests
dper = pd.concat(drec, ignore_index=True)
dper["gene_id"] = dper.knockdown.map(kd_gene)
dper.to_csv(METRICS / "celllines_donor_per_knockdown.csv.gz", index=False)
dsum = []
for subset, genes_in in [("all", None), ("in K562 screen", set(eff["k562"].index))]:
    x = dper if genes_in is None else dper[dper.gene_id.isin(genes_in)]
    s = x.groupby(["condition", "model", "split", "fold"]).skill_mse.mean().groupby(["condition", "model"]).agg(["mean", "std"])
    s = s.reset_index().assign(subset=subset)
    dsum.append(s)
dsum = pd.concat(dsum)
dsum.to_csv(TABLES / "celllines_donor_summary.csv", index=False)
dsig = []
for cond in CONDITIONS:
    x = dper[(dper.condition == cond) & dper.gene_id.isin(eff["k562"].index)].pivot_table(
        index=["split", "knockdown"], columns="model", values="skill_mse")
    for a, b in [("ridge:k562", "mean"), ("ridge:k562+string", "ridge:string"), ("ridge:celllines+string", "ridge:string")]:
        d = x[a] - x[b]
        dsig.append({"condition": cond, "comparison": f"{a} vs {b}", "mean_diff_pct": 100 * d.mean(),
                     "wilcoxon_p": wilcoxon(d).pvalue, "n": len(d)})
dsig = pd.DataFrame(dsig)
dsig.to_csv(TABLES / "celllines_donor_tests.csv", index=False)
print("\nDonor-held-out MSE skill (%):")
for subset in ["all", "in K562 screen"]:
    t = dsum[dsum.subset == subset].pivot(index="model", columns="condition", values="mean")[CONDITIONS] * 100
    print(f"-- {subset}\n" + t.reindex(list(dspecs)).rename(index=labels).round(2).to_string())
print(dsig.round(5).to_string(index=False))

# ---------------------------------------------------------------------------
# figure and LaTeX table
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw={"width_ratios": [0.9, 1.3, 1]})
# Panel a: similarity of each line to T cells
ax = axes[0]
w = 0.8 / len(LINES)
colors = {"k562": "#fd8d3c", "rpe1": "#9e9ac8", "jurkat": "#3182bd", "hepg2": "#74c476"}
for i, line in enumerate(LINES):
    ax.bar(np.arange(3) + i * w, sim_tab.loc[line], w, color=colors[line], label=LABEL[line])
ax.set_xticks(np.arange(3) + w * 1.5, [COND_LABEL[c] for c in CONDITIONS])
ax.set_ylabel("Median r with T cell effect")
ax.set_title("a  Which cell line looks most like T cells?", loc="left", fontsize=10)
ax.legend(fontsize=8, frameon=False)

# Panel b: CV skill of models with cell-line effects
ax = axes[1]
sub = summary[summary.subset == "in any line"]
pm = ["ridge:string", "stack", "ridge:k562", "ridge:celllines", "ridge:k562+string", "ridge:celllines+string", "stack+k562"]
w = 0.8 / len(pm)
for i, m in enumerate(pm):
    s = sub[sub.model == m].set_index("condition").reindex(CONDITIONS)
    ax.bar(np.arange(3) + i * w, 100 * s.skill_mse_mean, w, yerr=100 * s.skill_mse_std, capsize=2,
           color=plt.cm.viridis(i / (len(pm) - 1)), label=labels[m])
ax.set_xticks(np.arange(3) + w * (len(pm) - 1) / 2, [COND_LABEL[c] for c in CONDITIONS])
ax.axhline(0, color="k", lw=0.6)
ax.set_ylabel("MSE skill vs. mean (%)")
ax.set_title("b  Models with measured cell-line effects", loc="left", fontsize=10)
ax.legend(fontsize=7, ncol=2, frameon=False, loc="upper left")

# Panel c: donor-held-out skill
ax = axes[2]
dm = list(dspecs)
w = 0.8 / len(dm)
dk = dsum[dsum.subset == "in K562 screen"]
for i, m in enumerate(dm):
    s = dk[dk.model == m].set_index("condition").reindex(CONDITIONS)
    ax.bar(np.arange(3) + i * w, 100 * s["mean"], w, yerr=100 * s["std"], capsize=2,
           color=plt.cm.magma(0.15 + 0.7 * i / (len(dm) - 1)), label=labels[m])
ax.set_xticks(np.arange(3) + w * (len(dm) - 1) / 2, [COND_LABEL[c] for c in CONDITIONS])
ax.axhline(0, color="k", lw=0.6)
ax.set_ylabel("MSE skill vs. mean (%)")
ax.set_title("c  Held-out donors (genes in K562 screen)", loc="left", fontsize=10)
ax.legend(fontsize=7, frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(FIGS / "fig_celllines.png", dpi=200, bbox_inches="tight")

# LaTeX table
sk = summary[summary.subset == "in any line"].pivot(index="model", columns="condition", values="skill_mse_mean") * 100
disc = ssum.pivot(index="model", columns="condition", values="discrimination_mean")
ov = ssum.pivot(index="model", columns="condition", values="de_overlap_mean")
dk = dsum[dsum.subset == "in K562 screen"].pivot(index="model", columns="condition", values="mean") * 100
lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
         r" & \multicolumn{3}{c}{MSE skill (\%)} & Discrim. & DE overlap & \multicolumn{2}{c}{Held-out donors} \\",
         r"Model & Rest & 8\,h & 48\,h & (mean) & (mean) & 8\,h & 48\,h \\", r"\midrule"]
for m in ["mean", "ridge_pca", "ridge:esmc_mid", "ridge:string", "stack", "ridge:k562", "ridge:celllines",
          "ridge:k562+string", "ridge:celllines+string", "stack+k562"]:
    row = [labels[m]] + [f"{sk.loc[m, c]:+.2f}" for c in CONDITIONS]
    row += [f"{disc.loc[m].mean():.3f}", f"{ov.loc[m].mean():.3f}"] if m in disc.index else ["--", "--"]
    row += [f"{dk.loc[m, c]:+.2f}" for c in ["Stim8hr", "Stim48hr"]] if m in dk.index else ["--", "--"]
    lines.append(" & ".join(row) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(TABLES / "celllines.tex").write_text("\n".join(lines) + "\n")
# Copy figure and table into paper/
for src, dst in [(FIGS / "fig_celllines.png", PROJECT / "paper" / "figures"),
                 (TABLES / "celllines.tex", PROJECT / "paper" / "tables")]:
    shutil.copy(src, dst)
print("\nwrote fig_celllines.png and celllines.tex")
