"""Final-report figure and tables for the improved models (scripts 20 and 22).

Outputs: results/figures/fig_final.png, results/tables/final_models.tex, ceiling_fraction.tex,
significance_final.csv; copies them into paper/.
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
from tcellpert.metrics import summarize

T = RESULTS / "tables"
# final stacks = without the GNN base (it adds nothing, and the donor-held-out run uses the same
# configuration); the standalone GNN row comes from the run that trained it
per = pd.read_csv(METRICS / "improved_per_knockdown.csv.gz")
gnn = pd.read_csv(METRICS / "improved_gnn_per_knockdown.csv.gz")
per = pd.concat([per, gnn[gnn.model == "gnn:litfree"]], ignore_index=True)
# stacks that also use the measured K562 effect (script 20 --extra k562, script 24 features)
K562_TAG = {"stack_all_convex": "stack_all_k562", "stack_litfree_convex": "stack_litfree_k562"}
k562_path = METRICS / "improved_k562_per_knockdown.csv.gz"
if k562_path.exists():
    pk = pd.read_csv(k562_path)
    pk = pk[pk.model.isin(K562_TAG)].assign(model=lambda d: d.model.map(K562_TAG))
    per = pd.concat([per, pk], ignore_index=True)
summary = summarize(per)
MODELS = [("cond:esmc_mid", "Ridge: ESM C", True), ("gnn:litfree", "GNN (literature-free)", True),
          ("stack_litfree_convex", "Stack, literature-free", True),
          ("stack_litfree_k562", "Stack, literature-free + K562", True), ("cond:string", "Ridge: STRING", False),
          ("stack_all_convex", "Stack, all features", False), ("stack_all_k562", "Stack, all features + K562", False)]
MODELS = [m for m in MODELS if m[0] in set(per.model)]
COLORS = {"cond:esmc_mid": "#f4a19c", "gnn:litfree": "#00a896", "stack_litfree_convex": "#e85d57",
          "cond:string": "#7b8a8c", "stack_all_convex": "#0b3c49", "stack_litfree_k562": "#b8322c",
          "stack_all_k562": "#028090"}

# ---- significance of the stacks against the previous best of the same kind
sig = []
for c in CONDITIONS:
    x = per[per.condition == c].pivot(index="knockdown", columns="model", values="skill_mse")
    for a, b in [("stack_all_convex", "cond:string"), ("stack_litfree_convex", "cond:esmc_mid"),
                 ("gnn:litfree", "mean"), ("gnn:litfree", "cond:esmc_mid"), ("stack_all_convex", "mean"),
                 ("stack_all_k562", "stack_all_convex"), ("stack_litfree_k562", "stack_litfree_convex"),
                 ("stack_litfree_k562", "stack_all_convex")]:
        if a not in x or b not in x:
            continue
        d = x[a] - x[b]
        sig.append({"condition": c, "model": a, "versus": b, "mean_diff_pct": 100 * d.mean(),
                    "frac_better": (d > 0).mean(), "wilcoxon_p": wilcoxon(d).pvalue})
pd.DataFrame(sig).to_csv(T / "significance_final.csv", index=False)

# ---- noise-ceiling fraction (4-donor knockdown-specific ceiling, knockdowns with donor data)
k = pd.read_csv(T / "donor_reliability_per_knockdown.csv")
m = per.merge(k[["knockdown", "condition", "ceiling_specific", "strength"]], on=["knockdown", "condition"])
cf = []
for mname, lab, _ in MODELS:
    g = m[m.model == mname]
    cf.append({"model": lab, "r_resid": g.pearson_resid.mean(), "ceiling": g.ceiling_specific.mean(),
               "fraction": g.pearson_resid.mean() / g.ceiling_specific.mean(),
               "fraction_1000": g[g.strength == "1000+"].pearson_resid.mean() / g[g.strength == "1000+"].ceiling_specific.mean()})
cf = pd.DataFrame(cf)
cf.to_csv(T / "ceiling_fraction_final.csv", index=False)

# ---- donor-held-out (if available)
donor_path = T / "donor_stack_summary.csv"
donor = pd.read_csv(donor_path) if donor_path.exists() else None
if donor is not None and (T / "donor_stack_k562_summary.csv").exists():
    dk = pd.read_csv(T / "donor_stack_k562_summary.csv")
    dk = dk[dk.model.isin(K562_TAG)].assign(model=lambda d: d.model.map(K562_TAG))
    donor = pd.concat([donor, dk], ignore_index=True)

# ---- tables
lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
         r"Model & Rest & 8\,h & 48\,h & $r_\mathrm{resid}$ (mean) & Donor-held-out (mean) & of ceiling \\", r"\midrule"]
for mname, lab, litfree in MODELS:
    s = summary[summary.model == mname].set_index("condition").reindex(CONDITIONS)
    dh = "--"
    if donor is not None and mname in set(donor.model):
        dh = f"{100 * donor[donor.model == mname].skill_mse_mean.mean():+.2f}"
    frac = cf[cf.model == lab].fraction.iloc[0]
    lines.append(" & ".join([lab + ("" if litfree else r"$^\dagger$")] +
                            [f"{100 * v:+.2f}" for v in s.skill_mse_mean] +
                            [f"{s.pearson_resid_mean.mean():.3f}", dh, f"{100 * frac:.0f}\\%"]) + r" \\")
    if mname == "stack_litfree_k562":
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}"]
(T / "final_models.tex").write_text("\n".join(lines) + "\n")

# ---- figure
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [3, 2]})
ax = axes[0]
w = 0.8 / len(MODELS)
for i, (mname, lab, _) in enumerate(MODELS):
    s = summary[summary.model == mname].set_index("condition").reindex(CONDITIONS)
    ax.bar(np.arange(3) + i * w, 100 * s.skill_mse_mean, w, yerr=100 * s.skill_mse_std, capsize=2,
           label=lab, color=COLORS[mname])
ax.set_xticks(np.arange(3) + w * (len(MODELS) - 1) / 2, ["Rest", "Stim 8 h", "Stim 48 h"])
ax.axhline(0, color="k", lw=0.6)
ax.set_ylabel("MSE skill vs. mean (%)")
ax.legend(frameon=False, fontsize=8, ncol=2)
ax.set_title("Improved models, 5-fold CV by gene", fontsize=11)
ax = axes[1]
y = np.arange(len(cf))
ax.barh(y, 100 * cf.fraction, color=[COLORS[mm] for mm, _, _ in MODELS])
ax.set_yticks(y, cf.model)
ax.invert_yaxis()
ax.set_xlabel("% of knockdown-specific noise ceiling captured")
ax.set_xlim(0, 100)
for yi, v in zip(y, cf.fraction):
    ax.text(100 * v + 1.5, yi, f"{100 * v:.0f}%", va="center", fontsize=9)
ax.set_title("Most reproducible signal is still missed", fontsize=11)
fig.tight_layout()
fig.savefig(FIGS / "fig_final.png", dpi=200)

paper = RESULTS.parent / "paper"
for f in T.glob("*.tex"):
    shutil.copy(f, paper / "tables" / f.name)
shutil.copy(FIGS / "fig_final.png", paper / "figures" / "fig_final.png")
print(cf.round(3).to_string(index=False))
print(pd.DataFrame(sig).round(4).to_string(index=False))
print(open(T / "final_models.tex").read())
