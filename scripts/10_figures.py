"""Paper figures and tables from the metric files.

Inputs : results/metrics/baselines_per_knockdown.csv.gz, feature_models*_per_knockdown.csv.gz
Outputs: results/figures/fig_main.png, fig_strength.png
         results/tables/main_table.tex, significance.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from tcellpert.config import CONDITIONS, FIGS, METRICS, PROC, RESULTS
from tcellpert.metrics import summarize

TABLES = RESULTS / "tables"
TABLES.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

# Load per-knockdown metrics and summarize per model and condition
base = pd.read_csv(METRICS / "baselines_per_knockdown.csv.gz")
feat = pd.concat([pd.read_csv(f) for f in sorted(METRICS.glob("feature_models*_per_knockdown.csv.gz"))])
feat = feat[feat.model != "mean"].drop_duplicates(["model", "condition", "knockdown"])
per = pd.concat([base, feat[feat.model != "ridge:pca"]], ignore_index=True)
summary = summarize(per)

# Display names for the models, in table order
pretty = {
    "zero": "Zero", "mean": "Mean", "ridge_pca": "Linear (PCA)", "knn_pca": "kNN (PCA)",
    "ridge:expr": "Ridge: expression",
    "ridge:scgpt_token": "Ridge: scGPT token", "ridge:scgpt_ctx": "Ridge: scGPT contextual",
    "ridge:esmc_last": "Ridge: ESM C (last)", "ridge:esmc_mid": "Ridge: ESM C (mid)",
    "ridge:esmc_mid+scgpt_ctx": "Ridge: ESM C + scGPT",
    "ridge:esmc_mid+scgpt_ctx+pca+expr": "Ridge: ESM C + scGPT + PCA + expr.",
    "ridge:string": "Ridge: STRING", "ridge:esmc_mid+string": "Ridge: ESM C + STRING",
    "ridge:esmc_mid+scgpt_ctx+string": "Ridge: ESM C + scGPT + STRING",
    "ridge:esmc_mid+scgpt_ctx+string+pca+expr": "Ridge: all features",
    "string_nbr": "STRING neighbours",
    "bilinear:esmc_mid|pca": "Bilinear: ESM C x PCA",
    "bilinear:esmc_mid+string|pca": "Bilinear: ESM C + STRING x PCA",
}
pretty.update({k.replace("ridge:", "mlp:"): v.replace("Ridge", "MLP") for k, v in list(pretty.items())
               if k.startswith("ridge:") and "string" not in k})
order = [m for m in pretty if m in set(summary.model)]

# ---- main tables (LaTeX): pearson_all, pearson_resid, skill per condition
def latex_table(summary, path):
    """Write a LaTeX table of r, residual r and MSE skill per condition for each model in `order`.

    The best value in each column is set in bold.
    """
    rows = []
    for m in order:
        r = [pretty[m]]
        for c in CONDITIONS:
            s = summary[(summary.model == m) & (summary.condition == c)].iloc[0]
            r += [f"{s.pearson_all_mean:.3f}", f"{s.pearson_resid_mean:.3f}", f"{100 * s.skill_mse_mean:+.2f}"]
        rows.append(r)
    best = {j: max(float(r[j]) for r in rows) for j in range(1, 10)}
    lines = [r"\begin{tabular}{l" + "rrr" * 3 + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{c}}}" for c in CONDITIONS) + r" \\",
             " & " + " & ".join([r"$r$", r"$r_\mathrm{resid}$", r"skill (\%)"] * 3) + r" \\", r"\midrule"]
    for r in rows:
        cells = [r[0]] + [rf"\textbf{{{v}}}" if float(v) == best[j] else v for j, v in enumerate(r[1:], 1)]
        lines.append(" & ".join(cells) + r" \\")
        if r[0] in ("kNN (PCA)", "Bilinear: ESM C + STRING x PCA"):
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


latex_table(summary, TABLES / "main_table.tex")
# Same table restricted to strong knockdowns (>= 100 genes changed)
strength_of = pd.concat([pd.read_csv(PROC / f"perts_{c}.csv")[["index", "n_downstream"]] for c in CONDITIONS])
strong_ids = set(strength_of[strength_of.n_downstream >= 100]["index"])
summary_strong = summarize(per[per.knockdown.isin(strong_ids)])
summary_strong.to_csv(TABLES / "summary_strong.csv", index=False)
latex_table(summary_strong, TABLES / "main_table_strong.tex")

# ---- paired Wilcoxon: each model vs mean, per condition, on per-knockdown skill
sig = []
for c in CONDITIONS:
    for m in order:
        if m == "mean":
            continue
        x = per[(per.model == m) & (per.condition == c)].set_index("knockdown").skill_mse
        stat = wilcoxon(x) if (x != 0).any() else None
        sig.append({"condition": c, "model": m, "median_skill": x.median(), "mean_skill": x.mean(),
                    "frac_better_than_mean": (x > 0).mean(), "wilcoxon_p": stat.pvalue if stat else np.nan})
sig = pd.DataFrame(sig)
# Holm-Bonferroni across all model x condition tests
p_sorted = sig.wilcoxon_p.fillna(1).sort_values()
m_tests = len(p_sorted)
holm = np.maximum.accumulate([(m_tests - i) * p for i, p in enumerate(p_sorted)]).clip(max=1)
sig["holm_p"] = pd.Series(holm, index=p_sorted.index)
sig.to_csv(TABLES / "significance.csv", index=False)

# ---- figure 1: knockdown-specific signal and skill, all knockdowns vs strong knockdowns
show = ["ridge_pca", "ridge:scgpt_ctx", "ridge:esmc_mid", "ridge:string", "ridge:esmc_mid+string",
        "ridge:esmc_mid+scgpt_ctx+string+pca+expr", "bilinear:esmc_mid|pca", "string_nbr"]
show = [m for m in show if m in set(summary.model)]
colors = {"ridge_pca": "#7f7f7f", "ridge:scgpt_ctx": "#3182bd", "ridge:esmc_mid": "#e6550d",
          "ridge:string": "#31a354", "ridge:esmc_mid+string": "#a1d99b",
          "ridge:esmc_mid+scgpt_ctx+string+pca+expr": "#54278f", "bilinear:esmc_mid|pca": "#fd8d3c",
          "string_nbr": "#c7e9c0"}
panels = [(summary, "pearson_resid", r"Residual Pearson $r$", "All knockdowns"),
          (summary, "skill_mse", "MSE skill vs. mean (%)", "All knockdowns"),
          (summary_strong, "skill_mse", "MSE skill vs. mean (%)", "Strong knockdowns (>=100 genes changed)")]
fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
w = 0.8 / len(show)
for ax, (summ, metric, label, title) in zip(axes, panels):
    scale = 100 if metric == "skill_mse" else 1
    for i, m in enumerate(show):
        s = summ[summ.model == m].set_index("condition").reindex(CONDITIONS)
        ax.bar(np.arange(3) + i * w, scale * s[f"{metric}_mean"], w, yerr=scale * s[f"{metric}_std"],
               capsize=1.5, label=pretty[m], color=colors[m])
    ax.set_xticks(np.arange(3) + w * (len(show) - 1) / 2, CONDITIONS)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel(label)
    ax.set_title(title, fontsize=10)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, frameon=False)
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(FIGS / "fig_main.png", dpi=200)

# ---- figure 2: performance vs knockdown strength (best feature model vs mean / linear PCA)
best_model = (summary[summary.model.str.contains(":")].groupby("model").skill_mse_mean.mean().idxmax())
strength = pd.concat([pd.read_csv(PROC / f"perts_{c}.csv")[["index", "n_downstream"]] for c in CONDITIONS])
per = per.merge(strength, left_on="knockdown", right_on="index", how="left")
bins = [10, 25, 50, 100, 250, 1000, 10000]
per["strength"] = pd.cut(per.n_downstream, bins, right=False,
                         labels=["10-24", "25-49", "50-99", "100-249", "250-999", "1000+"])
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, metric in zip(axes, ["pearson_all", "pearson_resid", "skill_mse"]):
    for m, style in [("mean", "o--"), ("ridge_pca", "s-"), ("ridge:esmc_mid", "d-"), (best_model, "^-")]:
        g = per[per.model == m].groupby("strength", observed=True)[metric].mean()
        scale = 100 if metric == "skill_mse" else 1
        ax.plot(range(len(g)), scale * g.to_numpy(), style, label=pretty.get(m, m))
    ax.set_xticks(range(len(bins) - 1), per.strength.cat.categories, rotation=30)
    ax.set_xlabel("# genes changed by the knockdown")
    ax.set_ylabel({"pearson_all": "Pearson r (all readout genes)",
                   "pearson_resid": "Residual Pearson r",
                   "skill_mse": "MSE skill vs. mean (%)"}[metric])
    ax.axhline(0, color="k", lw=0.5)
axes[0].legend(frameon=False)
fig.tight_layout()
strat = (per[per.model.isin(["mean", "ridge_pca", "ridge:esmc_mid", best_model])]
         .groupby(["model", "strength"], observed=True)[["pearson_all", "pearson_resid", "skill_mse"]].mean()
         .unstack(0).round(4))
strat.columns = [f"{metric}|{model}" for metric, model in strat.columns]
counts = per[per.model == "mean"].groupby("strength", observed=True).size().rename("n_knockdowns")
strat = strat.join(counts)
strat.to_csv(TABLES / "by_strength.csv")
print(strat.to_string())
fig.savefig(FIGS / "fig_strength.png", dpi=200)

# Print tables and significance results
print(open(TABLES / "main_table.tex").read())
print(open(TABLES / "main_table_strong.tex").read())
print(sig.sort_values(["condition", "mean_skill"], ascending=[True, False]).round(4).to_string(index=False))
print("best feature model:", best_model)

# copy figures and tables into paper/ so it compiles on its own (e.g. uploaded to Overleaf)
PAPER = RESULTS.parent / "paper"
for sub, src, pattern in [("figures", FIGS, "*.png"), ("tables", TABLES, "*.tex")]:
    (PAPER / sub).mkdir(parents=True, exist_ok=True)
    for f in src.glob(pattern):
        shutil.copy(f, PAPER / sub / f.name)
