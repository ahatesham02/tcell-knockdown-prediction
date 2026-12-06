"""Week 2: STRING network features, network-neighbour model and bilinear models.

All ridge-based (MLPs underperformed in week 1). Same folds and metrics as before.
Writes results/metrics/feature_models_week2_{per_knockdown.csv.gz,summary.csv}, which
10_figures.py picks up together with the week-1 results.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from tcellpert.baselines import Mean
from tcellpert.config import CONDITIONS, METRICS
from tcellpert.cv import run_cv
from tcellpert.metrics import summarize
from tcellpert.models import BilinearModel, FeatureModel, NetworkNeighbors

factories = {
    "mean": lambda c: Mean(),
    "ridge:string": lambda c: FeatureModel("string", c),
    "ridge:esmc_mid+string": lambda c: FeatureModel("esmc_mid+string", c),
    "ridge:esmc_mid+scgpt_ctx+string": lambda c: FeatureModel("esmc_mid+scgpt_ctx+string", c),
    "ridge:esmc_mid+scgpt_ctx+string+pca+expr": lambda c: FeatureModel("esmc_mid+scgpt_ctx+string+pca+expr", c),
    "string_nbr": lambda c: NetworkNeighbors(c),
    "bilinear:esmc_mid|pca": lambda c: BilinearModel("esmc_mid", "pca", c),
    "bilinear:esmc_mid+string|pca": lambda c: BilinearModel("esmc_mid+string", "pca", c),
}
per = run_cv(factories, CONDITIONS)
summary = summarize(per)
per.to_csv(METRICS / "feature_models_week2_per_knockdown.csv.gz", index=False)
summary.to_csv(METRICS / "feature_models_week2_summary.csv", index=False)
cols = ["pearson_all", "pearson_resid", "skill_mse"]
for c in CONDITIONS:
    s = summary[summary.condition == c].set_index("model")
    print(f"\n== {c}")
    print(s[[f"{m}_mean" for m in cols]].sort_values("skill_mse_mean", ascending=False).round(4).to_string())
