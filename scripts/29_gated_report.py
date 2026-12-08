"""Does the transferability gate improve on the current final model, and does it learn biology?

Reads the outputs of script 28 (cross-validation and donor-held-out) and writes
  results/tables/gated_summary.csv, gated_tests.csv, gated_gate_by_category.csv, gated_coef.csv, gated.tex
  results/figures/fig_gated.png (+ paper copies)

Tests (per condition, paired over test knockdowns, two-sided Wilcoxon signed-rank on MSE skill):
  proposed (gate_full_noise) vs current final (stack_k562), and the literature-free pair
  plus the split by whether the target was screened in K562.
Gate check: the gate is fitted without any T cell data of the test knockdown, so its value can be
compared with the noise-corrected categories of script 24 (shared / rewired / no effect in K562 / ...),
which do use the T cell data. A gate that learned transferability should be highest for "shared".
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

from tcellpert.config import CONDITIONS, FIGS, METRICS, RESULTS

T = RESULTS / "tables"
# --skillw: report the skill-weighted run (28 --skillw --std / --skillw --donor) and compare it with the
# earlier unweighted gated model, shown as "gate_plain"
SKILLW = "--skillw" in sys.argv
CVP, DNP = ("gated_skillw_std", "gated_skillw_donor") if SKILLW else ("gated", "gated_donor")
LAB = {"expert_features_all": "Stack, before K562", "stack_k562": "Stack + K562 (current final)",
       "stack_k562_litfree": "Stack + K562, literature-free", "gate_const": "Gate: constant",
       "gate_kd": "Gate: per knockdown", "gate_full": "Gate: knockdown x gene",
       "gate_full_noise": "Gated transfer (proposed)", "gate_full_noise_litfree": "Gated transfer, literature-free",
       "expert_k562": "K562 expert alone", "gate_plain": "Gated, unweighted training (earlier)",
       "stack_plain": "Stack + K562, unweighted training (earlier)"}
ORDER = list(LAB)
PAIRS = [("gate_full_noise", "stack_k562"), ("gate_full_noise_litfree", "stack_k562_litfree"),
         ("gate_full", "stack_k562"), ("gate_kd", "stack_k562"), ("gate_const", "stack_k562"),
         ("gate_full_noise", "gate_full"), ("gate_full_noise", "gate_plain"), ("stack_k562", "stack_plain")]
CL = {"Rest": "Rest", "Stim8hr": "8 h", "Stim48hr": "48 h"}

# Load CV and donor-held-out results
per = pd.read_csv(METRICS / f"{CVP}_per_knockdown.csv.gz")
sets = pd.read_csv(METRICS / f"{CVP}_setmetrics_per_knockdown.csv.gz")
gates = pd.read_csv(METRICS / f"{CVP}_gates.csv.gz")
donor_path = METRICS / f"{DNP}_per_knockdown.csv.gz"
donor = pd.read_csv(donor_path) if donor_path.exists() else None


def _plain(path, cols):
    """Load the earlier unweighted run's gate_full_noise and stack_k562 rows, renamed
    gate_plain and stack_plain, keeping only those of `cols` that exist.
    """
    old = pd.read_csv(path)
    old = old[old.model.isin(["gate_full_noise", "stack_k562"])]
    old["model"] = old.model.map({"gate_full_noise": "gate_plain", "stack_k562": "stack_plain"})
    return old[[c for c in cols if c in old.columns]]


if SKILLW:
    per = pd.concat([per, _plain(METRICS / "gated_per_knockdown.csv.gz", per.columns)], ignore_index=True)
    sets = pd.concat([sets, _plain(METRICS / "gated_setmetrics_per_knockdown.csv.gz", sets.columns)], ignore_index=True)
    if donor is not None:
        donor = pd.concat([donor, _plain(METRICS / "gated_donor_per_knockdown.csv.gz", donor.columns)], ignore_index=True)
sim = pd.read_csv(T / "celltype_similarity.csv")
in_k562 = set(sim.loc[sim.in_k562_screen, "gene_id"])
kd_gene = gates.drop_duplicates(["condition", "knockdown"]).set_index(["condition", "knockdown"]).gene_id


def fold_mean(df, by_extra=()):
    """Average skill_mse and pearson_resid within each fold (and any extra keys), then over folds, per model and condition."""
    keys = ["model", "condition", *by_extra, "fold"]
    return df.groupby(keys)[["skill_mse", "pearson_resid"]].mean().groupby(["model", "condition"]).mean()


# Summary per subset (all, screened or not screened in K562) and for the donor setting
per["has_k562"] = per.set_index(["condition", "knockdown"]).index.map(kd_gene).isin(in_k562)
rows = []
for subset, df in [("all", per), ("screened in K562", per[per.has_k562]), ("not screened in K562", per[~per.has_k562])]:
    fm = fold_mean(df)
    for (m, c), r in fm.iterrows():
        rows.append({"setting": "CV", "subset": subset, "model": m, "condition": c, "skill": 100 * r.skill_mse,
                     "r_resid": r.pearson_resid, "n": df[(df.model == m) & (df.condition == c)].shape[0]})
if donor is not None:
    fm = fold_mean(donor, ("split",))
    for (m, c), r in fm.iterrows():
        rows.append({"setting": "donor", "subset": "all", "model": m, "condition": c, "skill": 100 * r.skill_mse,
                     "r_resid": r.pearson_resid, "n": donor[(donor.model == m) & (donor.condition == c)].shape[0]})
sm = sets.groupby(["model", "condition", "fold"])[["discrimination", "de_overlap"]].mean().groupby(["model", "condition"]).mean()
summary = pd.DataFrame(rows)
summary = summary.merge(sm.reset_index().assign(setting="CV", subset="all"), how="left",
                        on=["setting", "subset", "model", "condition"])
summary.to_csv(T / "gated_summary.csv", index=False)
show = summary[(summary.setting == "CV") & (summary.subset == "all")].pivot(index="model", columns="condition", values="skill")[CONDITIONS]
print("CV MSE skill (%):\n" + show.reindex(ORDER).round(2).to_string())
for sub in ["screened in K562", "not screened in K562"]:
    s = summary[(summary.setting == "CV") & (summary.subset == sub)].pivot(index="model", columns="condition", values="skill")[CONDITIONS]
    print(f"\nCV, {sub}:\n" + s.reindex(ORDER).round(2).to_string())
if donor is not None:
    s = summary[summary.setting == "donor"].pivot(index="model", columns="condition", values="skill")[CONDITIONS]
    print("\nDonor-held-out MSE skill (%):\n" + s.reindex(ORDER).round(2).to_string())

# ---- share of the knockdown-specific noise ceiling (as in script 23)
rk = pd.read_csv(T / "donor_reliability_per_knockdown.csv")
mc = per.merge(rk[["knockdown", "condition", "ceiling_specific"]], on=["knockdown", "condition"])
ceil = (mc.groupby("model").pearson_resid.mean() / mc.groupby("model").ceiling_specific.mean()).rename("ceiling_share")
ceil.to_csv(T / "gated_ceiling_share.csv")
print("\nShare of the noise ceiling (r_resid / ceiling):\n" + ceil.reindex(ORDER).round(3).to_string())

# ---- paired tests
tests = []
for setting, df in [("CV", per), ("CV, screened in K562", per[per.has_k562]),
                    ("CV, not screened in K562", per[~per.has_k562])] + ([("donor", donor)] if donor is not None else []):
    key = ["condition", "knockdown", "fold"] + (["split"] if setting == "donor" else [])
    for a, b in PAIRS:
        x = df[df.model.isin([a, b])].pivot_table(index=key, columns="model", values="skill_mse")
        if a not in x or b not in x:
            continue
        for c in CONDITIONS:
            d = (x[a] - x[b]).xs(c, level="condition")
            fd = d.groupby(level="fold").mean()
            tests.append({"setting": setting, "model": a, "versus": b, "condition": c, "diff_pct": 100 * d.mean(),
                          "folds_better": f"{int((fd > 0).sum())}/{len(fd)}", "wilcoxon_p": wilcoxon(d).pvalue, "n": len(d)})
tests = pd.DataFrame(tests)
tests.to_csv(T / "gated_tests.csv", index=False)
print("\n" + tests[tests.model.isin(["gate_full_noise", "gate_full_noise_litfree"]) & (tests.versus != "gate_full")]
      .round(5).to_string(index=False))

# ---- does the gate track transferability?
g = gates.merge(sim[["condition", "knockdown", "category", "rho_t", "r_t_k562_corrected"]], on=["condition", "knockdown"], how="left")
g = g[g.gene_id.isin(in_k562)]
cats = ["shared", "rewired", "no effect in K562", "target not expressed in K562", "not testable"]
bycat = g.groupby(["category", "condition"]).gate.median().unstack()[CONDITIONS].reindex(cats)
bycat["n"] = g.groupby("category").size().reindex(cats)
bycat.to_csv(T / "gated_gate_by_category.csv")
print("\nMedian gate (share of the K562 expert) by category, knockdowns screened in K562:\n" + bycat.round(3).to_string())
uniq = ["rewired", "no effect in K562", "target not expressed in K562"]
gt = []
for c in CONDITIONS + ["all"]:
    gc = g if c == "all" else g[g.condition == c]
    a, b = gc[gc.category == "shared"].gate, gc[gc.category.isin(uniq)].gate
    rw = gc[gc.category == "rewired"].gate
    if len(a) and len(b):
        u = mannwhitneyu(a, b)
        v = mannwhitneyu(a, rw)  # fair test: both groups have a reproducible K562 effect
        gt.append({"condition": c, "auc_shared_vs_tcell_unique": u.statistic / (len(a) * len(b)), "p": u.pvalue,
                   "auc_shared_vs_rewired": v.statistic / (len(a) * len(rw)), "p_rewired": v.pvalue,
                   "n_shared": len(a), "n_unique": len(b), "n_rewired": len(rw)})
gt = pd.DataFrame(gt)
gt.to_csv(T / "gated_gate_tests.csv", index=False)
print(gt.round(4).to_string(index=False))
rel = g.dropna(subset=["r_t_k562_corrected"])
print(f"Spearman(gate, noise-corrected T-K562 r) = {rel.gate.corr(rel.r_t_k562_corrected, method='spearman'):.3f} (n={len(rel)})")

# ---- coefficients of the proposed gate (standardised inputs; mean over folds)
coef = pd.read_csv(T / f"{CVP}_coefficients.csv")
coef = coef[coef.model == "gate_full_noise"].groupby(["term", "condition"]).coef.mean().unstack()[CONDITIONS]
coef.to_csv(T / "gated_coef.csv")
print("\nGate coefficients (logit scale, standardised inputs):\n" + coef.round(3).to_string())

# ---- LaTeX table
M = (["stack_plain", "gate_plain"] if SKILLW else []) + ["expert_features_all", "stack_k562", "gate_const", "gate_kd",
     "gate_full", "gate_full_noise", "stack_k562_litfree", "gate_full_noise_litfree"]
cv = summary[(summary.setting == "CV") & (summary.subset == "all")].set_index(["model", "condition"])
dn = summary[summary.setting == "donor"].set_index(["model", "condition"]) if donor is not None else None
lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r"Model & Rest & 8\,h & 48\,h & $r_\mathrm{resid}$ & Discrim. & Donor-held-out \\", r"\midrule"]
for m in M:
    vals = [f"{cv.loc[(m, c), 'skill']:+.2f}" for c in CONDITIONS]
    rr = np.mean([cv.loc[(m, c), "r_resid"] for c in CONDITIONS])
    di = np.mean([cv.loc[(m, c), "discrimination"] for c in CONDITIONS])
    dh = f"{np.mean([dn.loc[(m, c), 'skill'] for c in CONDITIONS]):+.2f}" if dn is not None and (m, "Rest") in dn.index else "--"
    lab = LAB[m].replace("x gene", r"$\times$ gene")
    lines.append(" & ".join([lab] + vals + [f"{rr:.3f}", f"{di:.3f}", dh]) + r" \\")
    if m in ("gate_full_noise", "gate_plain"):
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}"]
(T / "gated.tex").write_text("\n".join(lines) + "\n")
print("\n" + "\n".join(lines))

# ---- figure
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={"width_ratios": [3, 2, 2]})
# Panel a: skill per model
ax = axes[0]
FM = ["expert_features_all", "stack_k562", "gate_kd", "gate_full", "gate_full_noise"]
COL = ["#9e9e9e", "#4c72b0", "#a6c8e0", "#e3a35b", "#c44e52"]
if SKILLW:
    FM = ["stack_plain", "gate_plain", "expert_features_all", "stack_k562", "gate_full_noise"]
    COL = ["#c9d6e8", "#efb7b9", "#9e9e9e", "#4c72b0", "#c44e52"]
w = 0.8 / len(FM)
for i, (m, col) in enumerate(zip(FM, COL)):
    v = [cv.loc[(m, c), "skill"] for c in CONDITIONS]
    ax.bar(np.arange(3) + i * w, v, w, color=col, label=LAB[m])
    if dn is not None:
        ax.scatter(np.arange(3) + i * w, [dn.loc[(m, c), "skill"] for c in CONDITIONS], color="k", s=10, zorder=3,
                   label="donor-held-out" if i == 0 else None)
ax.set_xticks(np.arange(3) + w * (len(FM) - 1) / 2, ["Rest", "Stim 8 h", "Stim 48 h"])
ax.axhline(0, color="k", lw=0.6)
ax.set_ylabel("MSE skill vs. mean (%)")
ax.legend(frameon=False, fontsize=7.5, ncol=2)
ax.set_title("a  Gated transfer vs. the current final model", fontsize=11, loc="left")
# Panel b: gate by category
ax = axes[1]
fc = [c for c in cats if (g.category == c).any()]
data = [g[g.category == c].gate.to_numpy() for c in fc]
ax.boxplot(data, orientation="horizontal", showfliers=False, widths=0.6)
ax.set_yticks(np.arange(1, len(fc) + 1), [f"{c} (n={len(d)})" for c, d in zip(fc, data)], fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("gate = weight on the K562 expert")
ax.set_title("b  Gate (no T cell data) vs. category", fontsize=11, loc="left")
# Panel c: gate coefficients
ax = axes[2]
cm = coef.drop(index="intercept").mean(axis=1).sort_values()
ax.barh(np.arange(len(cm)), cm.to_numpy(), color=["#c44e52" if v > 0 else "#4c72b0" for v in cm])
NICE = {"kd:agree_cos": "experts agree (cosine)", "kd:k562_ad": "K562: genes changed", "kd:rho_k": "K562: reproducible",
        "kd:has_k562": "screened in K562", "kd:essential": "essential gene", "kd:k562_energy": "K562: energy test",
        "kd:has_conservation": "in other cell lines", "kd:log_norm_a": "K562 expert: size", "kd:conservation": "conserved across lines",
        "kd:k562_ctrl": "K562: target expression", "kd:k562_fold": "K562: target left after knockdown",
        "kd:t_expr": "T cell: target expression", "kd:log_norm_b": "feature expert: size",
        "ro:log_sd": "gene: spread of response", "ro:t_expr": "gene: T cell expression", "ro:log_abs_mean": "gene: mean response",
        "ro:k562_ctrl": "gene: K562 expression", "ro:k562_expressed": "gene: expressed in K562"}
ax.set_yticks(np.arange(len(cm)), [NICE.get(t, t) for t in cm.index], fontsize=8)
ax.axvline(0, color="k", lw=0.6)
ax.set_xlabel("gate coefficient (logit, per SD)")
ax.set_title("c  What makes K562 trustworthy", fontsize=11, loc="left")
fig.tight_layout()
fig.savefig(FIGS / "fig_gated.png", dpi=200)
# Copy table and figure into paper/
paper = RESULTS.parent / "paper"
shutil.copy(T / "gated.tex", paper / "tables" / "gated.tex")
shutil.copy(FIGS / "fig_gated.png", paper / "figures" / "fig_gated.png")
