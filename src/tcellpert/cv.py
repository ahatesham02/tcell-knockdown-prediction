"""Cross-validation runner shared by all experiments.

Every model sees exactly the same folds (results/splits/folds.csv, split by
knocked-down gene) and is scored with the same per-knockdown metrics.
A model is any object with fit(train: ConditionData) and predict(perts).
"""
import time

import numpy as np
import pandas as pd

from .config import N_FOLDS, TOP_K
from .io import load_condition, load_folds
from .metrics import evaluate


def run_cv(model_factories, conditions, layer="lfc", verbose=True):
    """model_factories: {name: callable(condition) -> unfitted model}."""
    fold_of = load_folds()
    records = []
    for cond in conditions:
        data = load_condition(cond, layer)
        folds = data.perts.target_contrast.map(fold_of).to_numpy()
        tpos = data.target_readout_pos()
        for k in range(N_FOLDS):
            tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
            train, test = data.subset(tr), data.subset(te)
            train_mean = train.Y.mean(0)
            for name, make in model_factories.items():
                t0 = time.time()
                pred = make(cond).fit(train).predict(test.perts)
                m = evaluate(pred, test.Y, train_mean, tpos[te], TOP_K)
                m.insert(0, "knockdown", test.perts["index"].to_numpy())
                m.insert(0, "fold", k)
                m.insert(0, "condition", cond)
                m.insert(0, "model", name)
                records.append(m)
                if verbose:
                    print(f"{cond:9s} fold {k} {name:22s} r_all={m.pearson_all.mean():.3f} "
                          f"skill={m.skill_mse.mean():+.4f} ({time.time() - t0:.1f}s)", flush=True)
    return pd.concat(records, ignore_index=True)
