"""Cross-validation folds split by knocked-down gene.

A target gene is in the same test fold in every condition, so no model ever sees
the test gene's knockdown in any condition. This also keeps folds valid for the
later rest -> activated transfer experiment.
"""
import numpy as np
import pandas as pd


def make_gene_folds(perts: pd.DataFrame, n_folds: int, seed: int) -> pd.DataFrame:
    """Assign each unique target gene to a fold, balancing by effect strength.

    Genes are sorted by their median number of downstream genes and dealt into
    folds in shuffled blocks, so every fold gets a similar mix of weak and strong
    knockdowns.
    """
    rng = np.random.default_rng(seed)
    strength = perts.groupby("target_contrast").n_downstream.median()
    genes = strength.sort_values(kind="stable").index.to_numpy()
    folds = np.empty(len(genes), dtype=int)
    for start in range(0, len(genes), n_folds):
        block = np.arange(start, min(start + n_folds, len(genes)))
        folds[block] = rng.permutation(n_folds)[: len(block)]
    return pd.DataFrame({"target_contrast": genes, "fold": folds}).sort_values("target_contrast")
