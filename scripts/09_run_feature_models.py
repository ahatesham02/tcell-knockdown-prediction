"""Days 6-7: pretrained-feature models vs. baselines, same folds and metrics.

Each model describes a knockdown by features of its target gene (ESM C, scGPT,
baseline expression, training-data PCA) and predicts the deviation of the 2,000
readout genes from the mean knockdown, with ridge or an MLP.

Writes results/metrics/<tag>_per_knockdown.csv.gz and <tag>_summary.csv.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from tcellpert.baselines import Mean
from tcellpert.config import CONDITIONS, METRICS
from tcellpert.cv import run_cv
from tcellpert.metrics import summarize
from tcellpert.models import FeatureModel

DEFAULT = ["expr", "pca", "scgpt_token", "scgpt_ctx", "esmc_last", "esmc_mid",
           "esmc_mid+scgpt_ctx", "esmc_mid+scgpt_ctx+pca+expr"]

ap = argparse.ArgumentParser()
ap.add_argument("--features", nargs="+", default=DEFAULT)
ap.add_argument("--regressors", nargs="+", default=["ridge", "mlp"], choices=["ridge", "mlp"])
ap.add_argument("--conditions", nargs="+", default=CONDITIONS, choices=CONDITIONS)
ap.add_argument("--tag", default="feature_models")
ap.add_argument("--layer", default="lfc", choices=["lfc", "z"])
args = ap.parse_args()

factories = {"mean": lambda c: Mean()}
for reg in args.regressors:
    for spec in args.features:
        factories[f"{reg}:{spec}"] = (lambda c, s=spec, r=reg: FeatureModel(s, c, r))

per = run_cv(factories, args.conditions, args.layer)
summary = summarize(per)
METRICS.mkdir(parents=True, exist_ok=True)
per.to_csv(METRICS / f"{args.tag}_per_knockdown.csv.gz", index=False)
summary.to_csv(METRICS / f"{args.tag}_summary.csv", index=False)
cols = ["pearson_all", "pearson_topk", "pearson_resid", "skill_mse"]
with pd.option_context("display.width", 200):
    for c in args.conditions:
        s = summary[summary.condition == c].set_index("model")
        print(f"\n== {c}")
        print(s[[f"{m}_mean" for m in cols]].sort_values("skill_mse_mean", ascending=False).round(4).to_string())
