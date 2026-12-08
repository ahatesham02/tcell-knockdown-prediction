"""Joint K562 + T cell training (tcellpert.joint; script 28 --joint): does it help, and does it learn rewiring?

1. Joint models alone vs the same features in T cells only (ridge), by noise-corrected category of script 24.
2. Gated model and stack with vs without the joint models: cross-validation, held-out donors, paired tests.
3. How much is shared? Selected cell-type-specific scale s and the size of the shared, T-cell and K562 parts
   of the joint model fitted on all knockdowns of each condition.
Writes results/tables/joint_*.csv, joint.tex, results/figures/fig_joint.png (+ paper copies).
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
from scipy.stats import wilcoxon

from tcellpert.config import CONDITIONS, FIGS, METRICS, RESULTS
from tcellpert.io import load_condition
from tcellpert.joint import JointRidge

T = RESULTS / "tables"
LAB = {"stack_k562": "Stack + K562", "stack_k562_joint": "Stack + K562 + joint models",
       "gate_full_noise": "Gated transfer", "gate_joint": "Gated + joint models",
       "gate_full_noise_litfree": "Gated, literature-free", "gate_joint_litfree": "Gated + joint ESM C, literature-free",
       "cond:string": "Ridge: STRING (T cells only)", "cond:joint:string": "Joint: STRING (K562 + T cells)",
       "cond:esmc_mid": "Ridge: ESM C (T cells only)", "cond:joint:esmc_mid": "Joint: ESM C (K562 + T cells)"}
ORDER = list(LAB)

per = pd.read_csv(METRICS / "gated_joint_per_knockdown.csv.gz")
sets = pd.read_csv(METRICS / "gated_joint_setmetrics_per_knockdown.csv.gz")
dpath = METRICS / "gated_joint_donor_per_knockdown.csv.gz"
donor = pd.read_csv(dpath) if dpath.exists() else None


def fold_mean(df, extra=()):
    """Average skill_mse and pearson_resid within each fold (and any extra keys), then over folds, per model and condition."""
    return df.groupby(["model", "condition", *extra, "fold"])[["skill_mse", "pearson_resid"]].mean().groupby(["model", "condition"]).mean()


# Summary row per model
cv, dn = fold_mean(per), (fold_mean(donor, ("split",)) if donor is not None else None)
sm = sets.groupby(["model", "condition", "fold"]).discrimination.mean().groupby(["model", "condition"]).mean()
rk = pd.read_csv(T / "donor_reliability_per_knockdown.csv")
mc = per.merge(rk[["knockdown", "condition", "ceiling_specific"]], on=["knockdown", "condition"])
ceil = mc.groupby("model").pearson_resid.mean() / mc.groupby("model").ceiling_specific.mean()
rows = []
for m in ORDER:
    r = {"model": m, **{c: 100 * cv.loc[(m, c), "skill_mse"] for c in CONDITIONS},
         "r_resid": np.mean([cv.loc[(m, c), "pearson_resid"] for c in CONDITIONS]), "ceiling_share": ceil[m],
         "discrimination": np.mean([sm.loc[(m, c)] for c in CONDITIONS])}
    if dn is not None and (m, "Rest") in dn.index:
        r.update({f"donor_{c}": 100 * dn.loc[(m, c), "skill_mse"] for c in CONDITIONS})
        r["donor_mean"] = np.mean([r[f"donor_{c}"] for c in CONDITIONS])
    rows.append(r)
summary = pd.DataFrame(rows)
summary.to_csv(T / "joint_summary.csv", index=False)
print(summary.round(3).to_string(index=False))

# Paired Wilcoxon tests between model pairs
PAIRS = [("gate_joint", "gate_full_noise"), ("stack_k562_joint", "stack_k562"), ("gate_joint_litfree", "gate_full_noise_litfree"),
         ("cond:joint:string", "cond:string"), ("cond:joint:esmc_mid", "cond:esmc_mid")]
tests = []
for setting, df in [("CV", per)] + ([("donor", donor)] if donor is not None else []):
    key = ["condition", "knockdown", "fold"] + (["split"] if setting == "donor" else [])
    for metric in ["skill_mse", "pearson_resid"]:
        for a, b in PAIRS:
            x = df[df.model.isin([a, b])].pivot_table(index=key, columns="model", values=metric)
            if a not in x or b not in x:
                continue
            for c in CONDITIONS:
                d = (x[a] - x[b]).xs(c, level="condition")
                fd = d.groupby(level="fold").mean()
                tests.append({"setting": setting, "metric": metric, "model": a, "versus": b, "condition": c,
                              "diff": (100 if metric == "skill_mse" else 1) * d.mean(),
                              "folds_better": f"{int((fd > 0).sum())}/{len(fd)}", "wilcoxon_p": wilcoxon(d).pvalue})
tests = pd.DataFrame(tests)
tests.to_csv(T / "joint_tests.csv", index=False)
print("\n" + tests.round(5).to_string(index=False))

# ---- by category: joint vs T-cell-only ridge
sim = pd.read_csv(T / "celltype_similarity.csv")[["condition", "knockdown", "category"]]
m = per.merge(sim, on=["condition", "knockdown"], how="left")
cats = ["shared", "rewired", "no effect in K562", "target not expressed in K562", "not testable"]
bycat = []
for cat in cats:
    x = m[m.category == cat].pivot_table(index=["condition", "knockdown", "fold"], columns="model", values="pearson_resid")
    for a, b in [("cond:joint:string", "cond:string"), ("cond:joint:esmc_mid", "cond:esmc_mid"), ("gate_joint", "gate_full_noise")]:
        d = x[a] - x[b]
        bycat.append({"category": cat, "model": a, "versus": b, "r_model": x[a].mean(), "r_versus": x[b].mean(),
                      "diff": d.mean(), "wilcoxon_p": wilcoxon(d).pvalue, "n": len(d)})
bycat = pd.DataFrame(bycat)
bycat.to_csv(T / "joint_by_category.csv", index=False)
print("\nResidual r by category:\n" + bycat.round(4).to_string(index=False))

# ---- how much is shared?
parts = []
for c in CONDITIONS:
    d = load_condition(c)
    for spec in ["string", "esmc_mid"]:
        j = JointRidge(spec, c).fit(d)
        parts.append({"condition": c, "features": spec, "alpha": j.alpha, "s": j.s, **j.part_norms})
parts = pd.DataFrame(parts)
parts.to_csv(T / "joint_parts.csv", index=False)
print("\nShared vs cell-type-specific parts (all knockdowns):\n" + parts.round(3).to_string(index=False))

# ---- LaTeX table
lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
         r"Model & Rest & 8\,h & 48\,h & $r_\mathrm{resid}$ & of ceiling & Discrim. & Donor-held-out \\", r"\midrule"]
for _, r in summary.iterrows():
    dh = f"{r.donor_mean:+.2f}" if pd.notna(r.get("donor_mean", np.nan)) else "--"
    lines.append(" & ".join([LAB[r.model]] + [f"{r[c]:+.2f}" for c in CONDITIONS] +
                            [f"{r.r_resid:.3f}", f"{100 * r.ceiling_share:.0f}\\%", f"{r.discrimination:.3f}", dh]) + r" \\")
    if r.model in ("stack_k562_joint", "gate_joint", "gate_joint_litfree"):
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}"]
(T / "joint.tex").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# ---- figure
fig, axes = plt.subplots(1, 3, figsize=(16, 4.4), gridspec_kw={"width_ratios": [3, 3, 2]})
# Panel a: joint vs T-cell-only STRING ridge by category
ax = axes[0]
sub = bycat[bycat.model == "cond:joint:string"].set_index("category").reindex(cats)
x = np.arange(len(cats))
ax.bar(x - 0.2, sub.r_versus, 0.4, color="#9e9e9e", label="STRING ridge, T cells only")
ax.bar(x + 0.2, sub.r_model, 0.4, color="#c44e52", label="joint STRING model, K562 + T cells")
ax.set_xticks(x, [c.replace("target not expressed in K562", "not expr. in K562").replace("no effect in K562", "no K562 effect")
                  for c in cats], fontsize=8, rotation=15)
ax.set_ylabel("knockdown-specific r")
ax.legend(frameon=False, fontsize=8)
ax.set_title("a  Joint training by category", fontsize=11, loc="left")
# Panel b: stacks and gates with and without joint models
ax = axes[1]
M = ["stack_k562", "stack_k562_joint", "gate_full_noise", "gate_joint"]
COL = ["#4c72b0", "#8fb0d9", "#c44e52", "#2d6a3e"]
s = summary.set_index("model")
w = 0.8 / len(M)
for i, (mm, col) in enumerate(zip(M, COL)):
    ax.bar(np.arange(3) + i * w, [s.loc[mm, c] for c in CONDITIONS], w, color=col, label=LAB[mm])
    if "donor_Rest" in s.columns and pd.notna(s.loc[mm, "donor_Rest"]):
        ax.scatter(np.arange(3) + i * w, [s.loc[mm, f"donor_{c}"] for c in CONDITIONS], color="k", s=10, zorder=3,
                   label="donor-held-out" if i == 0 else None)
ax.set_xticks(np.arange(3) + w * (len(M) - 1) / 2, ["Rest", "Stim 8 h", "Stim 48 h"])
ax.set_ylabel("MSE skill vs. mean (%)")
ax.set_ylim(0, s.loc[M, CONDITIONS].to_numpy().max() * 1.35)
ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper left")
ax.set_title("b  Adding joint models to the best models", fontsize=11, loc="left")
# Panel c: size of shared and cell-type-specific model parts
ax = axes[2]
pp = parts[parts.features == "string"].set_index("condition")[["shared", "t_cell", "k562"]].reindex(CONDITIONS)
xx = np.arange(3)
for i, (col, lab, colr) in enumerate([("shared", "shared", "#4c72b0"), ("t_cell", "T-cell-specific", "#c44e52"), ("k562", "K562-specific", "#9e9e9e")]):
    ax.bar(xx + (i - 1) * 0.27, pp[col], 0.27, label=lab, color=colr)
ax.set_xticks(xx, ["Rest", "Stim 8 h", "Stim 48 h"])
ax.set_ylabel("size of model part (norm)")
ax.legend(frameon=False, fontsize=8)
ax.set_title("c  Little is shared (joint STRING)", fontsize=11, loc="left")
fig.tight_layout()
fig.savefig(FIGS / "fig_joint.png", dpi=200)
# Copy table and figure into paper/
paper = RESULTS.parent / "paper"
shutil.copy(T / "joint.tex", paper / "tables" / "joint.tex")
shutil.copy(FIGS / "fig_joint.png", paper / "figures" / "fig_joint.png")
