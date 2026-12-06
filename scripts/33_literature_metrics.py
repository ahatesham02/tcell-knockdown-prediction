"""Score the gated-transfer cross-validation run with the metrics of the published literature.

Needs: 28_gated_transfer.py --std  (results/metrics/gated_std_*)
Writes: results/tables/literature_metrics_summary.csv, literature_metrics_tests.csv,
        paper/tables/literature_metrics.tex

Metrics (tcellpert.metrics.standard_metrics, on log fold changes, target gene excluded):
  pearson_delta        GEARS Fig. 2c, scGPT corr(delta), Ahlmann-Eltze Pearson delta
  pearson_delta_top20  scGPT (20 most-changed genes)
  mse_top20            GEARS headline metric
  l2_top1000           Ahlmann-Eltze 2025 main metric (1,000 most highly expressed genes)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
from scipy.stats import wilcoxon

from tcellpert.config import CONDITIONS, METRICS, RESULTS

ROOT = Path(__file__).resolve().parents[1]
M = {"no_change": "No change (control)", "mean": "Mean of training knockdowns",
     "cond:pca": "Linear PCA (Ahlmann-Eltze)", "cond:scgpt_ctx": "scGPT embedding + ridge",
     "cond:esmc_mid": "ESM C embedding + ridge", "cond:string": "STRING + ridge",
     "cond:k562": "K562 effect alone", "stack_k562": "Stack + K562", "gate_full_noise": "Gated transfer (ours)"}
COLS = ["pearson_delta", "pearson_delta_top20", "mse_top20", "l2_top1000", "mse_all", "skill_mse"]
HIGHER = {"pearson_delta", "pearson_delta_top20", "skill_mse"}

PFX = "gated_skillw_std" if "--skillw" in sys.argv else "gated_std"  # --skillw: skill-weighted run of script 28
s = pd.read_csv(METRICS / f"{PFX}_setmetrics_per_knockdown.csv.gz")
p = pd.read_csv(METRICS / f"{PFX}_per_knockdown.csv.gz")
s = s.merge(p[["model", "condition", "fold", "knockdown", "skill_mse"]], on=["model", "condition", "fold", "knockdown"])
s = s[s.model.isin(M)]

f = s.groupby(["model", "condition", "fold"])[COLS].mean().groupby(["model", "condition"]).mean().reset_index()
f["skill_mse"] *= 100
f["model"] = f.model.map(M)
f.to_csv(RESULTS / "tables" / "literature_metrics_summary.csv", index=False)

tests = []
for c in COLS:
    for cond in CONDITIONS:
        a = s[(s.model == "gate_full_noise") & (s.condition == cond)].set_index(["fold", "knockdown"])[c]
        b = s[(s.model == "stack_k562") & (s.condition == cond)].set_index(["fold", "knockdown"])[c].reindex(a.index)
        gain = (a - b) if c in HIGHER else (b - a)
        tests.append({"metric": c, "condition": cond, "gain": gain.mean(),
                      "folds_better": int((gain.groupby(level=0).mean() > 0).sum()), "p": wilcoxon(a, b).pvalue})
tests = pd.DataFrame(tests)
tests.to_csv(RESULTS / "tables" / "literature_metrics_tests.csv", index=False)
print(tests.to_string())

# LaTeX: rows = models, columns = metric x state
show = ["pearson_delta", "mse_top20", "l2_top1000"]
head = {"pearson_delta": r"Pearson $\Delta$ $\uparrow$", "mse_top20": r"MSE top 20 $\downarrow$",
        "l2_top1000": r"L2 top 1000 $\downarrow$"}
fmt = {"pearson_delta": "{:.3f}", "mse_top20": "{:.2f}", "l2_top1000": "{:.2f}"}
st = {"Rest": "R", "Stim8hr": "8h", "Stim48hr": "48h"}
piv = f.set_index(["model", "condition"])
lines = [r"\begin{tabular}{l" + "ccc" * len(show) + "}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{head[m]}}}" for m in show) + r" \\",
         " ".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(show))),
         "Model & " + " & ".join(st[c] for _ in show for c in CONDITIONS) + r" \\", r"\midrule"]
for key, name in M.items():
    cells = []
    for m in show:
        for c in CONDITIONS:
            v = fmt[m].format(piv.loc[(name, c), m])
            cells.append(rf"\textbf{{{v}}}" if key == "gate_full_noise" else v)
    lines.append(name + " & " + " & ".join(cells) + r" \\")
    if key == "no_change":
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}"]
(ROOT / "paper" / "tables" / "literature_metrics.tex").write_text("\n".join(lines) + "\n")
print("wrote paper/tables/literature_metrics.tex")
