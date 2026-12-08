"""Do more knowledge sources and rewiring-aware gate inputs improve the gated model? (script 28 --know)

1. Single-feature ridge models for the new features (GO, Reactome/KEGG, language model) next to STRING
   and ESM C, same folds (results/metrics/knowledge_single_*).
2. 2 x 2 comparison from script 28 --know, cross-validation and held-out donors, with paired Wilcoxon
   tests over knockdowns, noise-ceiling share, discrimination.
3. Does the gate now separate shared from rewired K562 effects? AUC per gated variant.
Writes results/tables/knowledge_*.csv, knowledge.tex, results/figures/fig_knowledge.png (+ paper copies).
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
from tcellpert.cv import run_cv
from tcellpert.models import FeatureModel

T = RESULTS / "tables"
LAB = {"stack_k562": "Stack + K562", "stack_k562_know": "Stack + K562 + knowledge",
       "gate_full_noise": "Gated transfer", "gate_ctx": "Gated + rewiring inputs",
       "gate_know": "Gated + knowledge features", "gate_know_ctx": "Gated + both",
       "gate_full_noise_litfree": "Gated, literature-free", "gate_ctx_litfree": "Gated + rewiring inputs, literature-free"}
ORDER = list(LAB)

# ---- 1. single features
single_path = METRICS / "knowledge_single_per_knockdown.csv.gz"
if not single_path.exists():
    specs = {f"ridge:{n}": (lambda c, n=n: FeatureModel(n, c)) for n in ["string", "esmc_mid", "go", "pathways", "llm"]}
    run_cv(specs, CONDITIONS, verbose=False).to_csv(single_path, index=False)
single = pd.read_csv(single_path)
st = single.groupby(["model", "condition", "fold"])[["skill_mse", "pearson_resid"]].mean().groupby(["model", "condition"]).mean()
single_tab = (100 * st.skill_mse.unstack()[CONDITIONS]).round(2).join(st.pearson_resid.unstack()[CONDITIONS].mean(axis=1).rename("r_resid").round(3))
single_tab.to_csv(T / "knowledge_single.csv")
print("Single features, MSE skill (%):\n" + single_tab.to_string())

# ---- 2. 2 x 2 comparison
per = pd.read_csv(METRICS / "gated_know_per_knockdown.csv.gz")
sets = pd.read_csv(METRICS / "gated_know_setmetrics_per_knockdown.csv.gz")
dpath = METRICS / "gated_know_donor_per_knockdown.csv.gz"
donor = pd.read_csv(dpath) if dpath.exists() else None


def fold_mean(df, extra=()):
    """Average skill_mse and pearson_resid within each fold (and any extra keys), then over folds, per model and condition."""
    return df.groupby(["model", "condition", *extra, "fold"])[["skill_mse", "pearson_resid"]].mean().groupby(["model", "condition"]).mean()


# Summary row per model: CV skill, residual r, ceiling share, discrimination, donor skill
cv = fold_mean(per)
sm = sets.groupby(["model", "condition", "fold"])[["discrimination", "de_overlap"]].mean().groupby(["model", "condition"]).mean()
rk = pd.read_csv(T / "donor_reliability_per_knockdown.csv")
mc = per.merge(rk[["knockdown", "condition", "ceiling_specific"]], on=["knockdown", "condition"])
ceil = mc.groupby("model").pearson_resid.mean() / mc.groupby("model").ceiling_specific.mean()
dn = fold_mean(donor, ("split",)) if donor is not None else None
rows = []
for m in ORDER:
    r = {"model": m, **{c: 100 * cv.loc[(m, c), "skill_mse"] for c in CONDITIONS},
         "r_resid": np.mean([cv.loc[(m, c), "pearson_resid"] for c in CONDITIONS]),
         "ceiling_share": ceil[m], "discrimination": np.mean([sm.loc[(m, c), "discrimination"] for c in CONDITIONS])}
    if dn is not None:
        r.update({f"donor_{c}": 100 * dn.loc[(m, c), "skill_mse"] for c in CONDITIONS})
        r["donor_mean"] = np.mean([r[f"donor_{c}"] for c in CONDITIONS])
    rows.append(r)
summary = pd.DataFrame(rows)
summary.to_csv(T / "knowledge_summary.csv", index=False)
print("\n2 x 2 comparison:\n" + summary.round(3).to_string(index=False))

# Paired Wilcoxon tests between model pairs
PAIRS = [("gate_know_ctx", "gate_full_noise"), ("gate_know", "gate_full_noise"), ("gate_ctx", "gate_full_noise"),
         ("stack_k562_know", "stack_k562"), ("gate_know_ctx", "stack_k562_know"), ("gate_ctx_litfree", "gate_full_noise_litfree")]
tests = []
for setting, df in [("CV", per)] + ([("donor", donor)] if donor is not None else []):
    key = ["condition", "knockdown", "fold"] + (["split"] if setting == "donor" else [])
    for metric in ["skill_mse", "pearson_resid"]:
        for a, b in PAIRS:
            x = df[df.model.isin([a, b])].pivot_table(index=key, columns="model", values=metric)
            for c in CONDITIONS:
                d = (x[a] - x[b]).xs(c, level="condition")
                fd = d.groupby(level="fold").mean()
                tests.append({"setting": setting, "metric": metric, "model": a, "versus": b, "condition": c,
                              "diff": (100 if metric == "skill_mse" else 1) * d.mean(),
                              "folds_better": f"{int((fd > 0).sum())}/{len(fd)}", "wilcoxon_p": wilcoxon(d).pvalue})
tests = pd.DataFrame(tests)
tests.to_csv(T / "knowledge_tests.csv", index=False)
print("\n" + tests.round(5).to_string(index=False))

# ---- 3. gate vs category
gates = pd.read_csv(METRICS / "gated_know_gates.csv.gz")
sim = pd.read_csv(T / "celltype_similarity.csv")
g = gates.merge(sim[["condition", "knockdown", "category", "in_k562_screen"]], on=["condition", "knockdown"])
g = g[g.in_k562_screen]
auc = []
for m in [c.split(":", 1)[1] for c in gates.columns if c.startswith("gate:")]:
    a, b = g[g.category == "shared"][f"gate:{m}"], g[g.category == "rewired"][f"gate:{m}"]
    noeff = g[g.category == "no effect in K562"][f"gate:{m}"]
    u, v = mannwhitneyu(a, b), mannwhitneyu(a, noeff)
    auc.append({"model": m, "auc_shared_vs_rewired": u.statistic / (len(a) * len(b)), "p_rewired": u.pvalue,
                "auc_shared_vs_no_effect": v.statistic / (len(a) * len(noeff)),
                "median_shared": a.median(), "median_rewired": b.median(), "median_no_effect": noeff.median()})
auc = pd.DataFrame(auc)
auc.to_csv(T / "knowledge_gate_auc.csv", index=False)
print("\nGate vs category:\n" + auc.round(4).to_string(index=False))
# Coefficients of the rewiring inputs
coef = pd.read_csv(T / "gated_know_coefficients.csv")
cc = coef[coef.model.isin(["gate_ctx", "gate_know_ctx"]) & coef.term.str.contains("shift|immune|n_sets")]
cc = cc.groupby(["model", "term", "condition"]).coef.mean().unstack()[CONDITIONS]
cc.to_csv(T / "knowledge_ctx_coef.csv")
print("\nRewiring-input coefficients:\n" + cc.round(3).to_string())

# ---- LaTeX table
lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
         r"Model & Rest & 8\,h & 48\,h & $r_\mathrm{resid}$ & of ceiling & Discrim. & Donor-held-out \\", r"\midrule"]
for _, r in summary.iterrows():
    dh = f"{r.donor_mean:+.2f}" if "donor_mean" in r and pd.notna(r.get("donor_mean")) else "--"
    lines.append(" & ".join([LAB[r.model]] + [f"{r[c]:+.2f}" for c in CONDITIONS] +
                            [f"{r.r_resid:.3f}", f"{100 * r.ceiling_share:.0f}\\%", f"{r.discrimination:.3f}", dh]) + r" \\")
    if r.model in ("stack_k562_know", "gate_know_ctx"):
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}"]
(T / "knowledge.tex").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# ---- figure
fig, axes = plt.subplots(1, 3, figsize=(16, 4.4), gridspec_kw={"width_ratios": [2, 3, 2]})
# Panel a: single knowledge features
ax = axes[0]
names = {"ridge:string": "STRING", "ridge:pathways": "Reactome + KEGG", "ridge:esmc_mid": "ESM C", "ridge:go": "GO",
         "ridge:llm": "Language model"}
sv = single_tab[CONDITIONS].mean(axis=1).reindex(list(names))
ax.barh(np.arange(len(sv)), sv.to_numpy(), color=["#9e9e9e", "#c44e52", "#9e9e9e", "#e3a35b", "#e3a35b"])
ax.set_yticks(np.arange(len(sv)), [names[n] for n in sv.index])
ax.invert_yaxis()
ax.set_xlabel("MSE skill vs. mean (%), mean of states")
ax.set_title("a  New knowledge features alone", fontsize=11, loc="left")
# Panel b: stacks and gates with knowledge features or rewiring inputs
ax = axes[1]
M = ["stack_k562", "stack_k562_know", "gate_full_noise", "gate_ctx", "gate_know", "gate_know_ctx"]
COL = ["#4c72b0", "#8fb0d9", "#c44e52", "#e3a35b", "#55a868", "#2d6a3e"]
w = 0.8 / len(M)
s = summary.set_index("model")
for i, (m, col) in enumerate(zip(M, COL)):
    ax.bar(np.arange(3) + i * w, [s.loc[m, c] for c in CONDITIONS], w, color=col, label=LAB[m])
    if dn is not None:
        ax.scatter(np.arange(3) + i * w, [s.loc[m, f"donor_{c}"] for c in CONDITIONS], color="k", s=10, zorder=3,
                   label="donor-held-out" if i == 0 else None)
ax.set_xticks(np.arange(3) + w * (len(M) - 1) / 2, ["Rest", "Stim 8 h", "Stim 48 h"])
ax.set_ylabel("MSE skill vs. mean (%)")
ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper left")
ax.set_ylim(0, max(s[CONDITIONS].max()) * 1.35)
ax.set_title("b  Knowledge features vs. rewiring inputs", fontsize=11, loc="left")
# Panel c: gate AUC, shared vs rewired
ax = axes[2]
A = auc.set_index("model").reindex([m for m in ["gate_full_noise", "gate_ctx", "gate_know", "gate_know_ctx"]])
ax.bar(np.arange(len(A)), A.auc_shared_vs_rewired, color=["#c44e52", "#e3a35b", "#55a868", "#2d6a3e"])
ax.axhline(0.5, color="k", lw=0.6, ls="--")
ax.set_xticks(np.arange(len(A)), ["gated", "+rewiring", "+knowledge", "+both"], fontsize=9)
ax.set_ylim(0.4, 0.75)
ax.set_ylabel("AUC, shared vs. rewired")
ax.set_title("c  Can the gate spot rewiring?", fontsize=11, loc="left")
fig.tight_layout()
fig.savefig(FIGS / "fig_knowledge.png", dpi=200)
# Copy table and figure into paper/
paper = RESULTS.parent / "paper"
shutil.copy(T / "knowledge.tex", paper / "tables" / "knowledge.tex")
shutil.copy(FIGS / "fig_knowledge.png", paper / "figures" / "fig_knowledge.png")
