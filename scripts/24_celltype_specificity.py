"""Week 8: which knockdown effects are unique to T cells?

Compares each primary CD4+ T cell knockdown with the same CRISPRi knockdown in K562, a
leukaemia cell line and the cell type most perturbation models are trained on
(Replogle et al., Cell 2022; figshare 20029387, pseudobulk files):
  raw/replogle2022/K562_gwps_raw_bulk_01.h5ad       genome-wide screen (~9,800 genes)
  raw/replogle2022/K562_essential_raw_bulk_01.h5ad  independent essential-gene screen, used as
                                                    a K562 replicate to measure K562 noise

K562 effects: each pseudobulk row (mean UMI per cell) is scaled to the median library size and
compared with the mean of the non-targeting rows: lfc = log2((x + 0.1) / (control + 0.1)).
Genes count as expressed in K562 if control >= 0.1 UMI per cell. If a gene has several
transcript-specific rows, the row with most changed genes (Anderson-Darling count) is used.

1. Similarity. Per knockdown, Pearson r between the T cell and K562 log fold changes over
   readout genes expressed in K562 (knocked-down gene excluded). Corrected for noise in both
   cell types: r / sqrt(rho_T * rho_K), where rho_T is the T cell reliability from independent
   donor halves (script 18) and rho_K the K562 reliability, r(genome-wide, essential screen).
   For genes outside the essential screen rho_K is the median rho_K of essential genes with a
   similar number of changed genes in K562. The same correction is applied to the T cell
   rest-vs-stimulated correlation on the same genes, so the two numbers are comparable.
2. Categories for knockdowns with a reproducible T cell effect (rho_T >= 0.2):
     target not expressed in K562   the gene is not detected in K562 (no K562 knockdown possible)
     no effect in K562              knockdown works in K562 (target < 70% of control) but the
                                    cells do not change (energy test p >= 0.05)
     rewired                        effect in both, reproducible in both, corrected r < 0.3
     shared                         effect in both, corrected r >= 0.3
     not testable                   K562 effect not reproducible or target not in the screen
3. Prediction. A measured K562 effect as a feature (ridge on its 128-d PCA), alone and with
   STRING, under the same gene folds as every other model; scored on knockdowns whose target
   was screened in K562, next to the mean, ESM C, STRING and the final stack (script 20).
4. Enrichment (GO BP, KEGG, Reactome): are T-cell-unique knockdowns (first three categories)
   over-represented in any gene set, relative to all reproducible knockdowns?

Outputs: features/k562.npz, results/tables/celltype_*.csv, results/tables/celltype.tex,
         results/metrics/celltype_*.csv(.gz), results/figures/fig_celltype.png (+ paper copies)
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import hypergeom, wilcoxon
from sklearn.decomposition import PCA

from tcellpert.baselines import Mean
from tcellpert.config import CONDITIONS, FEATURES, FIGS, METRICS, PROC, PROJECT, RAW, RESULTS
from tcellpert.cv import run_cv
from tcellpert.metrics import summarize
from tcellpert.models import FeatureModel

K562_DIR = RAW / "replogle2022"
TABLES = RESULTS / "tables"
PSEUDO, MIN_EXPR, N_PCA = 0.1, 0.1, 128
RHO_MIN, R_REWIRED = 0.2, 0.3
COND_LABEL = {"Rest": "Rest", "Stim8hr": "Stim 8 h", "Stim48hr": "Stim 48 h"}


# ---------------------------------------------------------------------------
# K562 effects
# ---------------------------------------------------------------------------
def load_k562(path):
    """Log fold change per targeted gene (rows: target gene_id, columns: measured gene_id)."""
    a = ad.read_h5ad(path)
    X = np.asarray(a.X, dtype=np.float64)
    X = X / X.sum(1, keepdims=True) * np.median(X.sum(1))
    names = a.obs.index.to_series()
    is_nt = names.str.contains("non-targeting").to_numpy()
    ctrl = X[is_nt].mean(0)
    lfc = np.log2((X + PSEUDO) / (ctrl + PSEUDO))
    meta = a.obs.reset_index()[["gene_transcript", "anderson_darling_counts", "energy_test_p_value",
                                "fold_expr", "num_cells_filtered"]].copy()
    meta["target_id"] = names.str.rsplit("_", n=1).str[-1].to_numpy()
    meta["row"] = np.arange(len(meta))
    meta = meta[~is_nt & meta.target_id.str.startswith("ENSG")]
    meta = meta.sort_values("anderson_darling_counts", ascending=False).drop_duplicates("target_id")
    eff = pd.DataFrame(lfc[meta.row.to_numpy()], index=meta.target_id.to_numpy(), columns=a.var.index)
    return eff, meta.set_index("target_id"), pd.Series(ctrl, index=a.var.index)


def pearson(a, b):
    """Pearson correlation of two vectors; NaN if either is constant."""
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else np.nan


# Load both K562 screens
gw, gw_meta, gw_ctrl = load_k562(K562_DIR / "K562_gwps_raw_bulk_01.h5ad")
es, es_meta, es_ctrl = load_k562(K562_DIR / "K562_essential_raw_bulk_01.h5ad")
expressed = gw_ctrl.index[(gw_ctrl >= MIN_EXPR).to_numpy()]
print(f"K562 genome-wide: {len(gw)} targeted genes, {len(expressed)} expressed genes; "
      f"essential screen: {len(es)} targeted genes")

# K562 pseudobulk effect as a gene feature for the prediction models
emb = PCA(n_components=N_PCA, random_state=0).fit_transform(gw[expressed].to_numpy())
np.savez(FEATURES / "k562.npz", emb=emb.astype(np.float32), gene_id=gw.index.to_numpy().astype(str))

# Readout genes shared with K562
genes = pd.read_csv(PROC / "genes.csv")
readout = pd.read_csv(PROC / "readout_genes.csv")
shared = readout.gene_id[readout.gene_id.isin(expressed)].to_numpy()
not_expr = readout[~readout.gene_id.isin(expressed)]
print(f"{len(shared)} of {len(readout)} readout genes are expressed in K562; not expressed include: "
      f"{', '.join(not_expr.head(12).gene_name)}")

# K562 reliability from the two independent screens, on the shared readout genes
both = gw.index.intersection(es.index)
sh2 = shared[np.isin(shared, es.columns)]  # readout genes measured in both K562 screens
rel_k = pd.DataFrame({"r_screens": [pearson(np.delete(gw.loc[g, sh2].to_numpy(), np.where(sh2 == g)[0]),
                                            np.delete(es.loc[g, sh2].to_numpy(), np.where(sh2 == g)[0]))
                                    for g in both]}, index=both)
rel_k["ad"] = gw_meta.loc[both, "anderson_darling_counts"]
rel_k["rho_k"] = rel_k.r_screens.clip(lower=0)
edges = np.unique(np.quantile(rel_k.ad, np.linspace(0, 1, 11)))
rel_k["bin"] = np.clip(np.searchsorted(edges, rel_k.ad, side="right") - 1, 0, len(edges) - 2)
bin_rho = rel_k.groupby("bin").rho_k.median()
gw_meta["bin"] = np.clip(np.searchsorted(edges, gw_meta.anderson_darling_counts, side="right") - 1, 0, len(edges) - 2)
gw_meta["rho_k"] = gw_meta.bin.map(bin_rho)
gw_meta.loc[rel_k.index, "rho_k"] = rel_k.rho_k
gw_meta["rho_k_source"] = np.where(gw_meta.index.isin(rel_k.index), "replicate screen", "imputed by strength")
print(f"K562 replicate r (genome-wide vs essential screen, {len(both)} genes): median {rel_k.r_screens.median():.2f}")
print(bin_rho.round(2).rename(lambda b: f"AD {edges[b]:.0f}-{edges[b + 1]:.0f}").to_string())

# T cell reliability from independent donor halves (script 18; Spearman-Brown rho = ceiling^2).
# Available for knockdowns changing >= 30 genes; guide-based reliabilities (script 14) are too
# low for this purpose (corrected rest-vs-stim r had median > 1).
rho_t = pd.read_csv(TABLES / "donor_reliability_per_knockdown.csv").set_index("knockdown").ceiling ** 2

# ---------------------------------------------------------------------------
# 1-2. similarity and categories
# ---------------------------------------------------------------------------
# Per knockdown: correlation of T cell and K562 effects
loaded = {}
rows = []
for cond in CONDITIONS:
    perts = pd.read_csv(PROC / f"perts_{cond}.csv")
    Y = np.load(PROC / f"lfc_{cond}.npy")
    cols = genes.set_index("gene_id").loc[shared, "col"].to_numpy()
    loaded[cond] = (perts.set_index("target_contrast"), Y)
    T = Y[:, cols]
    has = perts.target_contrast.isin(gw.index).to_numpy()
    K = np.full_like(T, np.nan)
    K[has] = gw.loc[perts.target_contrast[has], shared].to_numpy()
    mean_t, mean_k = T[has].mean(0), K[has].mean(0)
    for i, p in perts.iterrows():
        g = p.target_contrast
        keep = shared != g
        rec = {"condition": cond, "knockdown": p["index"], "gene_id": g, "gene_name": p.target_contrast_gene_name,
               "n_downstream": int(p.n_downstream), "rho_t": rho_t.get(p["index"], np.nan),
               "in_k562_screen": bool(has[i]), "expressed_in_k562": bool(gw_ctrl.get(g, 0) >= MIN_EXPR)}
        if has[i]:
            m = gw_meta.loc[g]
            rec.update({"k562_n_changed": int(m.anderson_darling_counts), "k562_energy_p": m.energy_test_p_value,
                        "k562_target_fold": m.fold_expr, "rho_k": m.rho_k, "rho_k_source": m.rho_k_source,
                        "r_t_k562": pearson(T[i, keep], K[i, keep]),
                        "r_t_k562_specific": pearson((T[i] - mean_t)[keep], (K[i] - mean_k)[keep])})
        rows.append(rec)
sim = pd.DataFrame(rows)
denom = np.sqrt(sim.rho_t * sim.rho_k)
sim["r_t_k562_corrected"] = (sim.r_t_k562 / denom).where(denom > 0)

# within T cells: rest vs stimulated on the same genes, with the same correction
pr, Yr = loaded["Rest"]
cols = genes.set_index("gene_id").loc[shared, "col"].to_numpy()
within = []
for cond in ["Stim8hr", "Stim48hr"]:
    ps, Ys = loaded[cond]
    for g in pr.index.intersection(ps.index):
        keep = shared != g
        a, b = Yr[pr.index.get_loc(g)][cols][keep], Ys[ps.index.get_loc(g)][cols][keep]
        ra, rb = rho_t.get(pr.loc[g, "index"], np.nan), rho_t.get(ps.loc[g, "index"], np.nan)
        within.append({"gene_id": g, "condition": cond, "r": pearson(a, b), "rho_a": ra, "rho_b": rb})
within = pd.DataFrame(within)
within["r_corrected"] = (within.r / np.sqrt(within.rho_a * within.rho_b)).where(within.rho_a * within.rho_b > 0)
within["reliable"] = (within.rho_a >= RHO_MIN) & (within.rho_b >= RHO_MIN)

# Assign each knockdown to a category
rel_t = sim.rho_t >= RHO_MIN
k_effect = sim.k562_energy_p < 0.05
k_works = sim.k562_target_fold < 0.7
sim["reliable_both"] = rel_t & (sim.rho_k >= RHO_MIN) & k_effect
sim["category"] = np.select(
    [~rel_t,
     ~sim.expressed_in_k562 & ~sim.in_k562_screen,
     sim.in_k562_screen & k_works & ~k_effect,
     sim.reliable_both & (sim.r_t_k562_corrected < R_REWIRED),
     sim.reliable_both],
    ["T cell effect not reproducible", "target not expressed in K562", "no effect in K562", "rewired", "shared"],
    "not testable")
sim.to_csv(TABLES / "celltype_similarity.csv", index=False)

# Count reproducible knockdowns per category
order = ["shared", "rewired", "no effect in K562", "target not expressed in K562", "not testable"]
cat = (sim[rel_t].groupby(["condition", "category"]).size().unstack(fill_value=0)
       .reindex(index=CONDITIONS, columns=order, fill_value=0))
print("\nReproducible T cell knockdowns by category:\n" + cat.to_string())

# Median corrected r per comparison
summary = []
for cond in CONDITIONS:
    s = sim[(sim.condition == cond) & sim.reliable_both]
    summary.append({"comparison": f"T cell ({COND_LABEL[cond]}) vs K562", "n": len(s),
                    "median_r": s.r_t_k562.median(), "median_r_corrected": s.r_t_k562_corrected.median(),
                    "frac_rewired": (s.r_t_k562_corrected < R_REWIRED).mean()})
for cond in ["Stim8hr", "Stim48hr"]:
    w = within[(within.condition == cond) & within.reliable]
    summary.append({"comparison": f"T cell Rest vs {COND_LABEL[cond]}", "n": len(w), "median_r": w.r.median(),
                    "median_r_corrected": w.r_corrected.median(), "frac_rewired": (w.r_corrected < R_REWIRED).mean()})
summary = pd.DataFrame(summary)
# paired test on genes testable in both comparisons: is K562 less similar than another T cell state?
tests = []
for cond in ["Stim8hr", "Stim48hr"]:
    a = sim[(sim.condition == cond) & sim.reliable_both].set_index("gene_id").r_t_k562_corrected
    w = within[(within.condition == cond) & within.reliable].set_index("gene_id").r_corrected
    common = a.index.intersection(w.index)
    if len(common) >= 10:
        tests.append({"condition": cond, "n": len(common), "median_k562": a[common].median(),
                      "median_rest": w[common].median(), "wilcoxon_p": wilcoxon(a[common] - w[common]).pvalue})
tests = pd.DataFrame(tests)
summary.to_csv(TABLES / "celltype_summary.csv", index=False)
tests.to_csv(TABLES / "celltype_tests.csv", index=False)
print("\n" + summary.round(3).to_string(index=False))
print("\nPaired (same genes): K562 vs resting T cells as predictor of the stimulated effect\n"
      + tests.to_string(index=False))

# Strongest T-cell-unique knockdowns
top = (sim[sim.category.isin(["rewired", "no effect in K562", "target not expressed in K562"])]
       .sort_values("n_downstream", ascending=False).drop_duplicates("gene_id"))
top.to_csv(TABLES / "celltype_unique.csv", index=False)
print("\nStrongest T-cell-unique knockdowns:")
print(top.head(20)[["gene_name", "condition", "n_downstream", "category", "k562_n_changed",
                    "r_t_k562_corrected"]].round(2).to_string(index=False))

# ---------------------------------------------------------------------------
# 3. prediction with the measured K562 effect as a feature
# ---------------------------------------------------------------------------
# Cross-validate models with K562 features and add the script 20 stack
specs = {"mean": lambda c: Mean(), "ridge:esmc_mid": lambda c: FeatureModel("esmc_mid", c),
         "ridge:string": lambda c: FeatureModel("string", c), "ridge:k562": lambda c: FeatureModel("k562", c),
         "ridge:k562+string": lambda c: FeatureModel("k562+string", c)}
per = run_cv(specs, CONDITIONS, verbose=False)
covered = sim.loc[sim.in_k562_screen, "knockdown"]
stack = pd.read_csv(METRICS / "improved_per_knockdown.csv.gz")
stack = stack[stack.model == "stack_all_convex"].assign(model="stack (script 20)")
per = pd.concat([per, stack[per.columns]], ignore_index=True)
per = per[per.knockdown.isin(covered)]
per.to_csv(METRICS / "celltype_transfer_per_knockdown.csv.gz", index=False)
pred = summarize(per)
pred.to_csv(METRICS / "celltype_transfer_summary.csv", index=False)
models = ["mean", "ridge:esmc_mid", "ridge:string", "stack (script 20)", "ridge:k562", "ridge:k562+string"]
labels = ["Mean", "Ridge: ESM C", "Ridge: STRING", "Stack (final model)", "Ridge: K562 effect",
          "Ridge: K562 + STRING"]
skill = pred.pivot(index="model", columns="condition", values="skill_mse_mean").reindex(models)[CONDITIONS] * 100
sd = pred.pivot(index="model", columns="condition", values="skill_mse_std").reindex(models)[CONDITIONS] * 100
print(f"\nMSE skill (%) on the {per.knockdown.nunique()} knockdowns whose target was screened in K562:")
print(skill.round(2).to_string())
# Paired Wilcoxon tests between models
sig = []
for cond in CONDITIONS:
    x = per[per.condition == cond].pivot(index="knockdown", columns="model", values="skill_mse")
    for a, b in [("ridge:k562", "mean"), ("ridge:k562", "ridge:string"), ("ridge:k562+string", "ridge:string"),
                 ("ridge:k562+string", "stack (script 20)")]:
        d = x[a] - x[b]
        sig.append({"condition": cond, "comparison": f"{a} vs {b}", "mean_diff_pct": 100 * d.mean(),
                    "wilcoxon_p": wilcoxon(d).pvalue, "n": len(d)})
sig = pd.DataFrame(sig)
sig.to_csv(TABLES / "celltype_transfer_tests.csv", index=False)
print(sig.to_string(index=False))

# ---------------------------------------------------------------------------
# 4. enrichment of T-cell-unique knockdowns
# ---------------------------------------------------------------------------
def read_gmt(path):
    """Read a GMT file into a dict of gene set name -> set of member gene symbols."""
    return {p[0]: {g for g in p[2:] if g} for p in (l.rstrip("\n").split("\t") for l in open(path))}


def bh(p):
    """Benjamini-Hochberg FDR-adjusted p-values, returned in input order."""
    p = np.asarray(p)
    o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * len(p) / (np.arange(len(p)) + 1))[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out


# Hypergeometric test of T-cell-unique genes in each gene set
universe = set(sim[rel_t].gene_name)
hits = set(top.gene_name)
enr = []
for lib in ["GO_Biological_Process_2023", "KEGG_2021_Human", "Reactome_2022"]:
    lr = []
    for name, members in read_gmt(RAW / "genesets" / f"{lib}.gmt").items():
        m = members & universe
        if not 5 <= len(m) <= 300:
            continue
        k = len(m & hits)
        lr.append({"library": lib, "gene_set": name, "n_testable": len(m), "n_unique": k,
                   "expected": len(m) * len(hits) / len(universe),
                   "p": hypergeom.sf(k - 1, len(universe), len(m), len(hits)) if k else 1.0,
                   "genes": ",".join(sorted(m & hits))})
    lr = pd.DataFrame(lr)
    lr["fdr"] = bh(lr.p)
    enr.append(lr)
enr = pd.concat(enr).sort_values("p")
enr.to_csv(TABLES / "enrichment_celltype_unique.csv", index=False)
print(f"\nEnrichment of {len(hits)} T-cell-unique genes among {len(universe)} reproducible knockdown genes:")
print(enr.head(12)[["library", "gene_set", "n_testable", "n_unique", "expected", "p", "fdr"]]
      .round(4).to_string(index=False))

# ---------------------------------------------------------------------------
# figure and LaTeX table
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1.1, 1, 1.25]})
# Panel a: corrected r, other T cell state vs K562
ax = axes[0]
groups = [("Rest vs\nStim 8 h", within[(within.condition == "Stim8hr") & within.reliable].r_corrected),
          ("Rest vs\nStim 48 h", within[(within.condition == "Stim48hr") & within.reliable].r_corrected)]
groups += [(f"{COND_LABEL[c]}\nvs K562", sim[(sim.condition == c) & sim.reliable_both].r_t_k562_corrected)
           for c in CONDITIONS]
vals = [g[1].clip(-0.5, 1.5).dropna().to_numpy() for g in groups]
bp = ax.boxplot(vals, tick_labels=[g[0] for g in groups], showfliers=False, patch_artist=True, widths=0.6)
for i, b in enumerate(bp["boxes"]):
    b.set_facecolor("#9ecae1" if i < 2 else "#fdae6b")
ax.axhline(R_REWIRED, color="k", ls="--", lw=0.8)
ax.set_ylabel("Noise-corrected r between effects")
ax.set_title("a  Same knockdown, other state vs other cell type", loc="left", fontsize=10)
ax.tick_params(axis="x", labelsize=8)

# Panel b: category fractions
ax = axes[1]
colors = ["#31a354", "#e6550d", "#fd8d3c", "#fdd0a2", "#d9d9d9"]
left = np.zeros(len(CONDITIONS))
frac = cat.div(cat.sum(axis=1), axis=0) * 100
for j, c in enumerate(order):
    ax.barh(range(len(CONDITIONS)), frac[c], left=left, color=colors[j], label=c)
    left += frac[c].to_numpy()
ax.set_yticks(range(len(CONDITIONS)), [COND_LABEL[c] for c in CONDITIONS])
ax.invert_yaxis()
ax.set_xlabel("% of reproducible T cell knockdowns")
ax.set_title("b  How do T cell effects look in K562?", loc="left", fontsize=10)
ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)

# Panel c: MSE skill per model
ax = axes[2]
w = 0.8 / len(models)
for i, m in enumerate(models):
    ax.bar(np.arange(3) + i * w, skill.loc[m], w, yerr=sd.loc[m], capsize=2, label=labels[i],
           color=plt.cm.viridis(i / (len(models) - 1)))
ax.set_xticks(np.arange(3) + w * (len(models) - 1) / 2, [COND_LABEL[c] for c in CONDITIONS])
ax.axhline(0, color="k", lw=0.6)
ax.set_ylabel("MSE skill vs. mean (%)")
ax.set_title("c  Measured K562 effect as a feature", loc="left", fontsize=10)
ax.legend(fontsize=7, ncol=2, frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(FIGS / "fig_celltype.png", dpi=200, bbox_inches="tight")

# LaTeX table: similarity summary and model skill
lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
         r"Comparison & $n$ & median $r$ & median $r_\mathrm{corr}$ & \% $r_\mathrm{corr}<0.3$ \\", r"\midrule"]
for x in summary.itertuples():
    lines.append(f"{x.comparison} & {x.n:,} & {x.median_r:.2f} & {x.median_r_corrected:.2f} & {100 * x.frac_rewired:.0f} \\\\")
lines += [r"\midrule", r"Model (MSE skill, \%) & & Rest & Stim 8\,h & Stim 48\,h \\", r"\midrule"]
for m, lab in zip(models, labels):
    lines.append(f"{lab} & & {skill.loc[m, 'Rest']:+.2f} & {skill.loc[m, 'Stim8hr']:+.2f} & {skill.loc[m, 'Stim48hr']:+.2f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(TABLES / "celltype.tex").write_text("\n".join(lines) + "\n")

# Copy figure and table into paper/
for src, dst in [(FIGS / "fig_celltype.png", PROJECT / "paper" / "figures"),
                 (TABLES / "celltype.tex", PROJECT / "paper" / "tables")]:
    shutil.copy(src, dst)
print("\nwrote fig_celltype.png, celltype.tex and tables")
