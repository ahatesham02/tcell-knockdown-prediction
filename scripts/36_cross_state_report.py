"""Tables, figure and tests for the cross-state transfer results.

Needs: 35_cross_state.py (default CV), --crosshalf (main) and --donor runs.
Writes: results/tables/cross_state_main.csv, results/tables/cross_state_tests.csv,
        paper/tables/cross_state.tex, paper/figures/fig_cross_state.pdf/.png

Main numbers come from the cross-half design (source effect from one donor pair, target effect, for training
and test, from the other pair), averaged over the six ordered pair splits and five gene folds. The
plain-CV numbers, in which source and target share donors, are shown for comparison only.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from tcellpert.config import METRICS, RESULTS

ROOT = Path(__file__).resolve().parents[1]
ST = {"Rest": "Rest", "Stim8hr": "8h", "Stim48hr": "48h"}
ORDER = [("Stim8hr", "Rest"), ("Stim48hr", "Rest"), ("Stim8hr+Stim48hr", "Rest"),
         ("Rest", "Stim8hr"), ("Stim48hr", "Stim8hr"), ("Rest+Stim48hr", "Stim8hr"),
         ("Rest", "Stim48hr"), ("Stim8hr", "Stim48hr"), ("Rest+Stim8hr", "Stim48hr")]


def task_name(src, tgt):
    """LaTeX label of a transfer task: short source state name(s), an arrow, and the target state."""
    return " + ".join(ST[s] for s in src.split("+")) + r" $\rightarrow$ " + ST[tgt]


# Load cross-half metrics, noise ceilings and the same-donor CV summary
per = pd.read_csv(METRICS / "cross_state_crosshalf_per_knockdown.csv.gz")
ceil = pd.read_csv(METRICS / "cross_state_crosshalf_ceiling.csv.gz")
cv = pd.read_csv(RESULTS / "tables" / "cross_state_summary.csv")

# skill per model: mean over knockdowns within (split, fold), then over folds and splits
sk = (per.groupby(["source", "target", "model", "split", "fold"]).skill_mse.mean()
      .groupby(["source", "target", "model", "split"]).mean())
by_split = sk.unstack("model") * 100
main = by_split.groupby(["source", "target"]).mean()
main["ceiling"] = 100 * ceil.groupby(["source", "target"]).ceiling.mean()
main["n"] = per[per.model == "mean"].groupby(["source", "target"]).knockdown.nunique()
main["cv_gated"] = cv.set_index(["source", "target", "model"]).skill_mse.unstack("model")["gated"]
main["cv_xstate"] = cv.set_index(["source", "target", "model"]).skill_mse.unstack("model")["xstate"]
main = main.loc[ORDER]
main.to_csv(RESULTS / "tables" / "cross_state_main.csv")

# tests: gated vs each comparison, paired over knockdown x split (fold implied by knockdown)
tests = []
key = ["source", "target", "split", "knockdown"]
piv = per.pivot_table(index=key, columns="model", values="skill_mse")
for (src, tgt), g in piv.groupby(level=["source", "target"]):
    for other in ["xstate", "xstate_1pair", "src", "stack", "features"]:
        d = g["gated"] - g[other]
        ss = by_split.loc[(src, tgt)]
        tests.append({"source": src, "target": tgt, "vs": other, "gain_pts": 100 * d.mean(),
                      "splits_better": int((ss["gated"] > ss[other]).sum()), "p": wilcoxon(g["gated"], g[other]).pvalue})
tests = pd.DataFrame(tests)
tests.to_csv(RESULTS / "tables" / "cross_state_tests.csv", index=False)
pd.set_option("display.width", 200)
print(main.round(2).to_string())
print(tests.round(4).to_string())
# Mean skill over single-source, two-source and all tasks
single = main.iloc[[0, 1, 3, 4, 6, 7]]
two = main.iloc[[2, 5, 8]]
for nm, part in [("single", single), ("two", two), ("all", main)]:
    print(nm, part[["features", "src", "xstate_1pair", "xstate", "stack", "gated", "ceiling", "cv_gated"]].mean().round(2).to_dict(),
          )

# LaTeX table
cols = [("string", "STRING"), ("features", "Feat.\\,+\\,K562"), ("src", "Source PCA"), ("xstate", "Expert A"),
        ("stack", "Stack"), ("gated", "Gated")]
lines = [r"\begin{tabular}{lr" + "r" * len(cols) + "rr}", r"\toprule",
         r"& & \multicolumn{" + str(len(cols)) + r"}{c}{Skill, source and target from different donors (\%)} & "
         r"Noise & Same donors \\",
         r"Task & $n$ & " + " & ".join(c[1] for c in cols) + r" & ceiling & (inflated) \\", r"\midrule"]
for i, ((src, tgt), r) in enumerate(main.iterrows()):
    if i in (3, 6):
        lines.append(r"\addlinespace")
    best = max(r[c] for c, _ in cols)
    cells = [(rf"\textbf{{{r[c]:+.1f}}}" if r[c] == best else f"{r[c]:+.1f}") for c, _ in cols]
    lines.append(f"{task_name(src, tgt)} & {int(r.n):,} & " + " & ".join(cells) +
                 f" & {r.ceiling:.1f} & {r.cv_gated:+.1f} \\\\")
lines.append(r"\midrule")
m = main.mean()
lines.append(r"Mean & & " + " & ".join(f"{m[c]:+.1f}" for c, _ in cols) +
             f" & {m.ceiling:.1f} & {m.cv_gated:+.1f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(ROOT / "paper" / "tables" / "cross_state.tex").write_text("\n".join(lines) + "\n")

# figure: (a) skill by model, averaged over tasks; (b) honest vs inflated per task
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 10})
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1, 1.35]})
names = [("string", "STRING"), ("features", "Features\n+ K562"), ("src", "Source\nPCA"),
         ("xstate", "Expert A\n(cross-state)"), ("gated", "Gated\n(ours)"), ("ceiling", "Noise\nceiling")]
vals = [main[c].mean() for c, _ in names]
cols_ = ["#A6AEB8", "#A6AEB8", "#5B7A99", "#1F3A5F", "#C0504D", "#FFFFFF"]
b = ax[0].bar(range(len(names)), vals, color=cols_, edgecolor=["none"] * 5 + ["#1F3A5F"], hatch=[None] * 5 + ["//"])
for i, v in enumerate(vals):
    ax[0].text(i, v + 0.3, f"{v:.1f}", ha="center", fontsize=9)
ax[0].set_xticks(range(len(names)), [n for _, n in names], fontsize=8.5)
ax[0].set_ylabel("MSE skill (%)")
ax[0].set_title("(a) Mean over nine transfer tasks", fontsize=10)
ax[0].spines[["top", "right"]].set_visible(False)
x = np.arange(len(main))
ax[1].bar(x - 0.2, main.cv_gated, 0.4, color="#E5C4C3", label="Same donors (inflated by shared noise)")
ax[1].bar(x + 0.2, main.gated, 0.4, color="#C0504D", label="Different donors (honest)")
ax[1].scatter(x + 0.2, main.ceiling, marker="_", s=200, color="#1F3A5F", zorder=3, label="Noise ceiling, different donors")
ax[1].set_xticks(x, [task_name(s, t).replace(r" $\rightarrow$ ", "→") for s, t in main.index], rotation=35,
                 ha="right", fontsize=8)
ax[1].set_ylabel("Gated model skill (%)")
ax[1].set_title("(b) Same-donor evaluation overstates transfer", fontsize=10)
ax[1].set_ylim(0, 44)
ax[1].legend(fontsize=8, frameon=False, loc="upper left", ncol=2)
ax[1].spines[["top", "right"]].set_visible(False)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(ROOT / "paper" / "figures" / f"fig_cross_state.{ext}", dpi=200)
print("wrote paper/tables/cross_state.tex and paper/figures/fig_cross_state.*")
