"""Day 3: fix the 5-fold cross-validation split once, by knocked-down gene.

Writes results/splits/folds.csv (target gene -> fold). It is small, so it is kept
under version control and every model is scored on exactly the same folds.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from tcellpert.config import PROC, SPLITS, N_FOLDS, SEED, CONDITIONS
from tcellpert.splits import make_gene_folds

sel = pd.read_csv(PROC / "selected_perturbations.csv")
folds = make_gene_folds(sel, N_FOLDS, SEED)
SPLITS.mkdir(parents=True, exist_ok=True)
folds.to_csv(SPLITS / "folds.csv", index=False)

check = sel.merge(folds, on="target_contrast")
table = check.pivot_table(index="fold", columns="culture_condition", values="index", aggfunc="count")[CONDITIONS]
table["median n_downstream"] = check.groupby("fold").n_downstream.median()
print(f"{len(folds)} target genes in {N_FOLDS} folds (seed {SEED})")
print(table.to_string())
