"""Cross-state transfer (cross-half design) scored with several metrics.

Reads results/metrics/cross_state_crosshalf_per_knockdown.csv.gz (written by 35_cross_state.py --crosshalf),
averages each metric per task, donor split and fold, then over all nine tasks, and tests the gated model against
the source PCA baseline with a paired Wilcoxon test on per-knockdown values.
Writes results/tables/cross_state_metrics.csv and paper/tables/cross_state_metrics.tex
"""
from pathlib import Path
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
x = pd.read_csv(ROOT / "results/metrics/cross_state_crosshalf_per_knockdown.csv.gz")
MODELS = {"mean": "Mean of training knockdowns", "features": "Gene features + K562",
          "src": "Source PCA (ridge)", "xstate": "Expert A (carry-over)", "gated": "Gated model (ours)"}
MET = {"skill_mse": "MSE skill (\\%)", "pearson_resid": "Residual $r$", "pearson_delta": "Pearson $\\Delta$",
       "pearson_delta_top20": "Pearson $\\Delta$ top 20", "sign_acc_topk": "Direction acc.\\ top 20",
       "mse_top20": "MSE top 20"}
x = x[x.model.isin(MODELS)]
m = (x.groupby(["target", "source", "split", "fold", "model"])[list(MET)].mean()
       .groupby("model").mean().loc[list(MODELS)])
m["skill_mse"] *= 100
m.loc["mean", ["skill_mse", "pearson_resid"]] = 0.0
# wins and tests vs source PCA, matched per knockdown
key = ["target", "source", "split", "fold", "knockdown"]
w = x[x.model.isin(["gated", "src"])].pivot_table(index=key, columns="model", values=list(MET))
rows = {}
for k in MET:
    d = w[(k, "gated")] - w[(k, "src")]
    better = d < 0 if k == "mse_top20" else d > 0
    worse = d > 0 if k == "mse_top20" else d < 0
    rows[k] = (100 * better.mean(), 100 * worse.mean(), wilcoxon(d).pvalue)
print(m.round(3)); print(rows)
m.to_csv(ROOT / "results/tables/cross_state_metrics.csv")
fmt = {"skill_mse": "{:+.1f}", "pearson_resid": "{:.3f}", "pearson_delta": "{:.3f}",
       "pearson_delta_top20": "{:.3f}", "sign_acc_topk": "{:.3f}", "mse_top20": "{:.3f}"}
lines = ["\\begin{tabular}{l" + "r" * len(MET) + "}", "\\toprule",
         "Model & " + " & ".join(MET.values()) + " \\\\", "\\midrule"]
for k, name in MODELS.items():
    vals = [fmt[c].format(m.loc[k, c]) for c in MET]
    lines.append(name + " & " + " & ".join(vals) + " \\\\")
lines += ["\\midrule", "Gated vs source PCA, \\% better / worse & " +
          " & ".join(f"{rows[c][0]:.0f} / {rows[c][1]:.0f}" for c in MET) + " \\\\", "\\bottomrule", "\\end{tabular}"]
(ROOT / "paper/tables/cross_state_metrics.tex").write_text("\n".join(lines) + "\n")
