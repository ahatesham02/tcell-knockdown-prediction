"""Noise ceiling and noise-corrected state specificity (limitations 1, 3 and 5).

Uses only the replicate agreement reported in the DE summary table:
  guide_correlation_all       Pearson r between the two guides' DE z-scores (all measured genes)
  donor_correlation_all_mean  mean r between disjoint donor pairs (fallback when no guide r)

Split-half r is turned into the reliability of the full (pooled) estimate with the
Spearman-Brown formula rho = 2r / (1 + r). A perfect predictor of the true effect would
correlate with the measured effect at most sqrt(rho): the noise ceiling.
Caveat: the replicate r is computed by the authors on z-scores over all 10,282 measured
genes, not on our log fold changes over the 2,000 readout genes, so the ceiling is approximate.

Outputs
  results/tables/reliability_by_strength.csv  ceiling vs. achieved accuracy per strength bin
  results/tables/reliable_subset.csv          model skill on knockdowns with reproducible effects
  results/tables/state_specific_validated.csv rest-vs-stim r corrected for noise in both states
  results/figures/fig_reliability.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from tcellpert.config import CONDITIONS, DE_TABLE, FIGS, METRICS, PROC, RESULTS
from tcellpert.metrics import summarize

TABLES = RESULTS / "tables"
MODELS = {"mean": "Mean", "ridge_pca": "Linear PCA", "ridge:esmc_mid": "ESM C", "ridge:string": "STRING"}

de = pd.read_csv(DE_TABLE).set_index("index")
split_r = de.guide_correlation_all.fillna(de.donor_correlation_all_mean)
source = np.where(de.guide_correlation_all.notna(), "guides",
                  np.where(de.donor_correlation_all_mean.notna(), "donors", "none"))
r = split_r.clip(lower=0)
rel = pd.DataFrame({"split_r": split_r, "source": source, "rho": 2 * r / (1 + r)}, index=de.index)
rel["ceiling"] = np.sqrt(rel.rho)

perts = pd.concat([pd.read_csv(PROC / f"perts_{c}.csv") for c in CONDITIONS])
perts = perts.join(rel, on="index")
print(f"reliability available for {perts.rho.notna().mean():.1%} of kept knockdowns "
      f"({(perts.source == 'guides').mean():.1%} from guides, {(perts.source == 'donors').mean():.1%} from donors)")

per = pd.concat([pd.read_csv(METRICS / f) for f in
                 ["baselines_per_knockdown.csv.gz", "feature_models_esmc_per_knockdown.csv.gz",
                  "feature_models_week2_per_knockdown.csv.gz"]])
per = per[per.model.isin(MODELS)].drop_duplicates(["model", "condition", "knockdown"])
per = per.merge(perts[["index", "n_downstream", "rho", "ceiling"]], left_on="knockdown", right_on="index")
bins = [10, 25, 50, 100, 250, 1000, 10**5]
labels = ["10-24", "25-49", "50-99", "100-249", "250-999", "1000+"]
per["strength"] = pd.cut(per.n_downstream, bins, right=False, labels=labels)

# ---- 1. ceiling vs achieved, by strength
rows = []
for b in labels:
    g = per[(per.strength == b) & per.ceiling.notna()]
    row = {"strength": b, "n_knockdowns": g.knockdown.nunique(),
           "median_split_r": float(perts[pd.cut(perts.n_downstream, bins, right=False, labels=labels) == b].split_r.median()),
           "ceiling_r": g.groupby("knockdown").ceiling.first().mean()}
    for m, name in MODELS.items():
        row[f"r_{name}"] = g[g.model == m].pearson_all.mean()
    row["fraction_of_ceiling_STRING"] = row["r_STRING"] / row["ceiling_r"]
    row["fraction_of_ceiling_Mean"] = row["r_Mean"] / row["ceiling_r"]
    rows.append(row)
by_strength = pd.DataFrame(rows)
TABLES.mkdir(parents=True, exist_ok=True)
by_strength.to_csv(TABLES / "reliability_by_strength.csv", index=False)
print("\nNoise ceiling vs achieved Pearson r (all readout genes):")
print(by_strength.round(3).to_string(index=False))

# does accuracy track reliability across individual knockdowns?
for m in ["mean", "ridge:string"]:
    g = per[(per.model == m) & per.ceiling.notna()]
    rho_s, p = spearmanr(g.ceiling, g.pearson_all)
    msg = f"{MODELS[m]:7s}: Spearman(ceiling, r) = {rho_s:.3f} (p={p:.1e})"
    if m != "mean":  # the mean model's skill is 0 by definition
        rho_k, pk = spearmanr(g.ceiling, g.skill_mse)
        msg += f"; Spearman(ceiling, skill) = {rho_k:.3f} (p={pk:.1e})"
    print(msg)

# ---- 2. skill on knockdowns with reproducible effects (reliability >= 0.4, i.e. split r >= 0.25)
rows = []
for name, mask in [("all with reliability", per.rho.notna()),
                   ("reliability >= 0.4", per.rho >= 0.4),
                   ("reliability < 0.4", per.rho < 0.4)]:
    s = summarize(per[mask])
    for m, lab in MODELS.items():
        x = s[s.model == m]
        rows.append({"subset": name, "model": lab,
                     "n": int(per[mask & (per.model == m)].shape[0]),
                     **{f"skill_{c}": 100 * float(x[x.condition == c].skill_mse_mean.iloc[0]) for c in CONDITIONS},
                     **{f"r_resid_{c}": float(x[x.condition == c].pearson_resid_mean.iloc[0]) for c in CONDITIONS}})
subset = pd.DataFrame(rows)
subset.to_csv(TABLES / "reliable_subset.csv", index=False)
print("\nMSE skill (%) by reproducibility of the measured effect:")
print(subset[["subset", "model", "n"] + [f"skill_{c}" for c in CONDITIONS]].round(2).to_string(index=False))

# ---- 3. noise-corrected state specificity
genes = pd.read_csv(PROC / "genes.csv")
state = pd.read_csv(TABLES / "state_specific_knockdowns.csv")
rel_by = perts.set_index(["target_contrast", "culture_condition"]).rho
state["rho_rest"] = [rel_by.get((g, "Rest"), np.nan) for g in state.gene_id]
state["rho_stim"] = [rel_by.get((g, c), np.nan) for g, c in zip(state.gene_id, state.condition)]
denom = np.sqrt(state.rho_rest * state.rho_stim)
state["rest_vs_stim_r_corrected"] = (state.rest_vs_stim_r / denom).where(denom > 0)
state["reliable_both"] = (state.rho_rest >= 0.2) & (state.rho_stim >= 0.2)
state["verdict"] = np.select(
    [~state.reliable_both, state.rest_vs_stim_r_corrected < 0.3],
    ["not testable: effect not reproducible in both states", "state-specific beyond noise"],
    "largely shared after noise correction")
state.to_csv(TABLES / "state_specific_validated.csv", index=False)
val = state[state.reliable_both & (state.rest_vs_stim_r_corrected < 0.3)]
cond = {"Stim8hr": "8\\,h", "Stim48hr": "48\\,h"}
lines = [r"\begin{tabular}{llrrrrr}", r"\toprule",
         r"Gene & Stim. & $r$ & $r_\mathrm{corr}$ & $\rho_\mathrm{rest}$ & \#genes rest & \#genes stim \\", r"\midrule"]
for x in val.itertuples():
    lines.append(f"{x.gene_name} & {cond[x.condition]} & {x.rest_vs_stim_r:.3f} & {x.rest_vs_stim_r_corrected:.2f} & "
                 f"{x.rho_rest:.2f} & {x.n_downstream_rest:,} & {x.n_downstream_stim:,} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(TABLES / "state_specific_top.tex").write_text("\n".join(lines) + "\n")
print("\nTop 10 state-specific candidates, corrected for noise in both states:")
print(state.head(10)[["gene_name", "condition", "rest_vs_stim_r", "rho_rest", "rho_stim",
                      "rest_vs_stim_r_corrected", "verdict"]].round(3).to_string(index=False))
ok = state[state.reliable_both]
print(f"\nStrong stimulated knockdowns reproducible in both states: {len(ok)}; "
      f"state-specific beyond noise (corrected r < 0.3): {(ok.rest_vs_stim_r_corrected < 0.3).sum()} "
      f"({(ok.rest_vs_stim_r_corrected < 0.3).mean():.1%}); median corrected r = {ok.rest_vs_stim_r_corrected.median():.2f}")

# ---- figure
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
x = np.arange(len(labels))
ax = axes[0]
ax.plot(x, by_strength.ceiling_r, "k--o", label="Noise ceiling (replicate agreement)")
for m, style in [("Mean", "o-"), ("Linear PCA", "s-"), ("ESM C", "d-"), ("STRING", "^-")]:
    ax.plot(x, by_strength[f"r_{m}"], style, label=m)
ax.set_xticks(x, labels, rotation=30)
ax.set_xlabel("# genes changed by the knockdown")
ax.set_ylabel("Pearson r with measured effect")
ax.legend(frameon=False, fontsize=9)
ax.set_title("Accuracy vs. the noise ceiling", fontsize=11)
ax = axes[1]
g = per[(per.model == "ridge:string") & per.ceiling.notna()]
qs = pd.qcut(g.ceiling, 10, duplicates="drop")
gg = g.groupby(qs, observed=True).agg(ceiling=("ceiling", "mean"), skill=("skill_mse", "mean"),
                                      r=("pearson_resid", "mean"))
ax.plot(gg.ceiling, 100 * gg.skill, "^-", color="C3", label="STRING skill (%)")
ax.axhline(0, color="k", lw=0.6)
ax.set_xlabel("Noise ceiling of the knockdown (decile mean)")
ax.set_ylabel("MSE skill vs. mean (%)")
ax2 = ax.twinx()
ax2.plot(gg.ceiling, gg.r, "o--", color="C0", label="STRING residual r")
ax2.set_ylabel("Residual Pearson r")
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=9, loc="upper left")
ax.set_title("More reproducible knockdowns are more predictable", fontsize=11)
fig.tight_layout()
fig.savefig(FIGS / "fig_reliability.png", dpi=200)
