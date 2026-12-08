"""Figures and LaTeX tables for the limitation analyses (scripts 15-18); copies them into paper/.

Reads only saved results, so it runs in seconds.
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

from tcellpert.config import CONDITIONS, FIGS, METRICS, RESULTS

T = RESULTS / "tables"
COND = {"Rest": "Rest", "Stim8hr": "8\\,h", "Stim48hr": "48\\,h"}


def tex(path, header, rows, align):
    """Write a booktabs LaTeX tabular to the tables folder.

    Args:
        path: file name under results/tables.
        header: column labels.
        rows: list of rows, each a list of cell values.
        align: LaTeX column spec, e.g. "lrrr".
    """
    lines = [rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(map(str, r)) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (T / path).write_text("\n".join(lines) + "\n")


# ---- donor figure (matched ceilings)
cm = pd.read_csv(T / "donor_ceiling_matched.csv", index_col=0)
order_b = ["25-49", "50-99", "100-249", "250-999", "1000+"]
cb = cm.loc[[b for b in order_b if b in cm.index]]
hs = pd.read_csv(T / "donor_heldout_summary.csv")
st = pd.read_csv(T / "state_specific_donor.csv")
ok = st[st.reliable_both]
fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
x = np.arange(len(cb))
# Panel 1: noise ceilings and model r by knockdown strength
ax = axes[0]
ax.plot(x, cb.ceiling_half_r, "k--o", label="Ceiling, full effect")
ax.plot(x, cb.ceiling_half_r_resid, "k:s", label="Ceiling, knockdown-specific")
ax.plot(x, cb.r_Mean, "o-", color="#9aa5a7", label="Mean: r")
ax.plot(x, cb.r_STRING, "^-", color="#0b3c49", label="STRING: r")
ax.plot(x, cb.rres_STRING, "^--", color="#e85d57", label="STRING: residual r")
ax.set_xticks(x, cb.index, rotation=30)
ax.set_xlabel("# genes changed by the knockdown")
ax.set_ylabel("Pearson r with held-out donors' effect")
ax.legend(frameon=False, fontsize=8)
ax.set_title("Noise ceiling from independent donors", fontsize=11)
# Panel 2: donor-held-out MSE skill
ax = axes[1]
models = [("ridge_pca", "Linear PCA", "#9aa5a7"), ("ridge:esmc_mid", "ESM C", "#e85d57"),
          ("ridge:string_no_literature", "STRING (no literature)", "#00a896"), ("ridge:string", "STRING", "#0b3c49")]
w = 0.8 / len(models)
for i, (m, lab, c) in enumerate(models):
    v = hs[hs.model == m].set_index("condition").reindex(CONDITIONS)
    ax.bar(np.arange(3) + i * w, 100 * v.skill_mse_mean, w, yerr=100 * v.skill_mse_std, capsize=2, label=lab, color=c)
ax.set_xticks(np.arange(3) + w * (len(models) - 1) / 2, ["Rest", "Stim 8 h", "Stim 48 h"])
ax.axhline(0, color="k", lw=0.6)
ax.set_ylabel("MSE skill vs. mean (%)")
ax.legend(frameon=False, fontsize=8)
ax.set_title("Train on 2 donors, test on the other 2", fontsize=11)
# Panel 3: noise-corrected rest vs stimulated r
ax = axes[2]
ax.hist(ok.r_corrected.clip(-0.5, 1.5), bins=40, color="#028090")
ax.axvline(0.3, color="#e85d57", ls="--", label="state-specific (< 0.3)")
ax.axvline(ok.r_corrected.median(), color="k", lw=0.8, label=f"median {ok.r_corrected.median():.2f}")
ax.set_xlabel("Noise-corrected rest vs. stimulated r")
ax.set_ylabel("knockdowns")
ax.legend(frameon=False, fontsize=8)
ax.set_title("Effects are mostly shared across states", fontsize=11)
fig.tight_layout()
fig.savefig(FIGS / "fig_donor.png", dpi=200)

# ---- tables
# STRING evidence-channel ablation table
a = pd.read_csv(T / "string_ablation.csv", index_col=0)
cs = pd.read_csv(METRICS / "string_ablation_common_subset_summary.csv")
cs_mean = cs.groupby("model").skill_mse_mean.mean() * 100
names = {"all": "All channels", "textmining": "Text mining", "database": "Curated databases",
         "no_literature": "No literature (all but text mining and databases)",
         "experimental": "Experiments", "coexpression": "Co-expression"}
rows = []
for v in ["all", "textmining", "database", "no_literature", "experimental", "coexpression"]:
    r = a.loc[v]
    rows.append([names[v], f"{int(r.edges):,}", f"{100 * r.targets_embedded:.0f}\\%"] +
                [f"{r[f'skill_{c}']:+.2f}" for c in CONDITIONS] + [f"{cs_mean[f'ridge:string_{v}']:+.2f}"])
rows.append(["ESM C (no network)", "--", "100\\%"] +
            [f"{100 * v:+.2f}" for v in pd.read_csv(METRICS / "feature_models_esmc_summary.csv")
             .query("model == 'ridge:esmc_mid'").set_index("condition").reindex(CONDITIONS).skill_mse_mean] +
            [f"{cs_mean['ridge:esmc_mid']:+.2f}"])
tex("string_ablation.tex", ["STRING evidence", "Edges", "Targets", "Rest", "8\\,h", "48\\,h", "Common set"], rows, "lrrrrrr")

# State zero-shot Jurkat comparison table
sj = pd.read_csv(METRICS / "state_jurkat_per_knockdown.csv.gz")
order = ["Mean (this dataset)", "State zero-shot (Jurkat)", "Real Jurkat measurement", "STRING ridge (this dataset)"]
rows = []
for s in order:
    g = sj[sj.source == s].groupby("condition")
    rows.append([s] + [f"{g.r_all.mean()[c]:.3f}" for c in CONDITIONS] + [f"{g.r_specific.mean()[c]:.3f}" for c in CONDITIONS])
tex("state_jurkat.tex", ["Source", "$r$ Rest", "$r$ 8\\,h", "$r$ 48\\,h", "spec. Rest", "spec. 8\\,h", "spec. 48\\,h"], rows, "lrrrrrr")

# Donor-held-out skill table
rows = []
for m, lab in [("ridge_pca", "Linear PCA"), ("ridge:esmc_mid", "Ridge: ESM C"),
               ("ridge:string_no_literature", "Ridge: STRING, no literature"), ("ridge:string", "Ridge: STRING")]:
    v = hs[hs.model == m].set_index("condition").reindex(CONDITIONS)
    rows.append([lab] + [f"{100 * x:+.2f}" for x in v.skill_mse_mean] + [f"{x:.3f}" for x in v.pearson_resid_mean])
tex("donor_heldout.tex", ["Model", "skill Rest", "skill 8\\,h", "skill 48\\,h", "$r_\\mathrm{resid}$ Rest",
                          "$r_\\mathrm{resid}$ 8\\,h", "$r_\\mathrm{resid}$ 48\\,h"], rows, "lrrrrrr")

# Matched noise ceiling table
rows = []
for b, r in cm.loc[[i for i in order_b + ["all"] if i in cm.index]].iterrows():
    rows.append([b if b != "all" else "All", int(r.n), f"{r.ceiling_half_r:.2f}", f"{r.r_Mean:.3f}", f"{r.r_STRING:.3f}",
                 f"{r.ceiling_half_r_resid:.2f}", f"{r.rres_STRING:.3f}", f"{100 * r.frac_rres_STRING:.0f}\\%"])
tex("donor_ceiling.tex", ["Genes changed", "$n$", "Ceiling $r$", "Mean $r$", "STRING $r$", "Ceiling $r_\\mathrm{resid}$",
                          "STRING $r_\\mathrm{resid}$", "of ceiling"], rows, "lrrrrrrr")

# Top state-specific knockdowns table
top = ok.sort_values("r_corrected").head(12)
rows = [[x.gene_name, COND[x.condition], f"{x.r_cross_half:.3f}", f"{x.r_corrected:.2f}",
         f"{x.n_downstream_rest:,}", f"{x.n_downstream_stim:,}"] for x in top.itertuples()]
tex("state_specific_top.tex", ["Gene", "Stim.", "$r$ (cross-half)", "$r_\\mathrm{corr}$", "\\#genes rest", "\\#genes stim"],
    rows, "llrrrr")

# Significant gene set enrichment table
en = pd.read_csv(T / "enrichment_state_specific_donor.csv")
en = en[en.fdr_rank < 0.1].sort_values("p_rank")
lib = {"KEGG_2021_Human": "KEGG", "Reactome_2022": "Reactome", "GO_Biological_Process_2023": "GO BP"}
rows = []
for x in en.itertuples():
    gs = x.gene_set.split(" R-HSA")[0].split(" (GO:")[0]
    gs = gs if len(gs) < 48 else gs[:45] + "..."
    rows.append([lib[x.library], gs.replace("&", "\\&"), x.n_testable, f"{x.median_score_in:.2f}",
                 f"{x.fdr_rank:.3f}", str(x.top10_genes).replace("nan", "")])
tex("enrichment_top.tex", ["Library", "Gene set", "$n$", "Median $r_\\mathrm{corr}$", "FDR", "Genes in top 10\\%"],
    rows, "llrrrl")

# Copy tables and figures into paper/
paper = RESULTS.parent / "paper"
for f in T.glob("*.tex"):
    shutil.copy(f, paper / "tables" / f.name)
for f in FIGS.glob("*.png"):
    shutil.copy(f, paper / "figures" / f.name)
print("figures and tables written; copied to paper/")
