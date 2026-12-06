"""Day 3: score the simple baselines with 5-fold cross-validation in every condition.

Writes
  results/metrics/baselines_per_knockdown.csv.gz   one row per (model, condition, test knockdown)
  results/metrics/baselines_summary.csv            mean +/- SD over folds
  results/figures/baselines.png
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tcellpert.baselines import ALL
from tcellpert.config import CONDITIONS, FIGS, METRICS, N_FOLDS
from tcellpert.cv import run_cv
from tcellpert.metrics import summarize

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=list(ALL), choices=list(ALL))
ap.add_argument("--conditions", nargs="+", default=CONDITIONS, choices=CONDITIONS)
ap.add_argument("--layer", default="lfc", choices=["lfc", "z"], help="target: log fold change or z-score")
args = ap.parse_args()

per = run_cv({name: (lambda c, n=name: ALL[n]()) for name in args.models}, args.conditions, args.layer)
summary = summarize(per)
METRICS.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)
tag = "" if args.layer == "lfc" else f"_{args.layer}"
per.to_csv(METRICS / f"baselines{tag}_per_knockdown.csv.gz", index=False)
summary.to_csv(METRICS / f"baselines{tag}_summary.csv", index=False)

show = ["pearson_all", "pearson_topk", "pearson_resid", "skill_mse", "sign_acc_topk"]
print("\n" + summary[["condition", "model"] + [f"{s}_mean" for s in show]].round(3).to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)
order = [m for m in ALL if m in args.models]
for ax, metric in zip(axes, ["pearson_all", "pearson_topk", "skill_mse"]):
    w = 0.8 / len(order)
    for i, name in enumerate(order):
        s = summary[summary.model == name].set_index("condition").reindex(args.conditions)
        ax.bar(np.arange(len(args.conditions)) + i * w, s[f"{metric}_mean"], w,
               yerr=s[f"{metric}_std"], capsize=2, label=name)
    ax.set_xticks(np.arange(len(args.conditions)) + w * (len(order) - 1) / 2, args.conditions)
    ax.set_title(metric)
    ax.axhline(0, color="k", lw=0.5)
axes[0].legend(frameon=False)
fig.suptitle(f"Baselines, {N_FOLDS}-fold CV by target gene (target: {args.layer})")
fig.tight_layout()
fig.savefig(FIGS / f"baselines{tag}.png", dpi=150)
