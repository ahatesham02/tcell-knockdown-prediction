"""Knockdown effects measured in other cell types, used as comparison data and as gene features.

Sources (all CRISPRi Perturb-seq with the same guide design):
  k562    Replogle et al. 2022, genome-wide screen   raw/replogle2022/K562_gwps_raw_bulk_01.h5ad
  rpe1    Replogle et al. 2022, essential genes      raw/replogle2022/rpe1_raw_bulk_01.h5ad
  jurkat  Nadig et al. 2025, essential genes         raw/nadig2025/jurkat_pseudobulk.npz (script 25)
  hepg2   Nadig et al. 2025, essential genes         raw/nadig2025/hepg2_pseudobulk.npz (script 25)

Every source is a pseudobulk matrix (mean UMI per cell for each guide target). Effects are
log2((x + 0.1) / (control + 0.1)) after scaling each profile to the median library size, with
control = mean of the non-targeting profiles; genes count as expressed if control >= 0.1.
"""
import numpy as np
import pandas as pd

from .config import RAW

PSEUDO, MIN_EXPR = 0.1, 0.1
SOURCES = {
    "k562": RAW / "replogle2022" / "K562_gwps_raw_bulk_01.h5ad",
    "rpe1": RAW / "replogle2022" / "rpe1_raw_bulk_01.h5ad",
    "jurkat": RAW / "nadig2025" / "jurkat_pseudobulk.npz",
    "hepg2": RAW / "nadig2025" / "hepg2_pseudobulk.npz",
}
LABEL = {"k562": "K562", "rpe1": "RPE1", "jurkat": "Jurkat", "hepg2": "HepG2"}


def effects_from_pseudobulk(X, names, var_ids, rank_by):
    """Log fold change per target gene.

    X        (profiles x genes) mean UMI per cell
    names    profile labels like '10023_ZC3H18_P1P2_ENSG00000158545' or '..._non-targeting'
    rank_by  per-profile score used to pick one profile when a gene has several (higher wins)
    Returns (effects DataFrame: target gene_id x measured gene_id, control expression Series).
    """
    X = np.asarray(X, dtype=np.float64)
    X = X / X.sum(1, keepdims=True) * np.median(X.sum(1))
    names = pd.Series(np.asarray(names, dtype=str))
    is_nt = names.str.contains("non-targeting").to_numpy()
    ctrl = X[is_nt].mean(0)
    lfc = np.log2((X + PSEUDO) / (ctrl + PSEUDO))
    meta = pd.DataFrame({"target_id": names.str.rsplit("_", n=1).str[-1], "score": np.asarray(rank_by),
                         "row": np.arange(len(names))})
    meta = meta[~is_nt & meta.target_id.str.startswith("ENSG").to_numpy()]
    meta = meta.sort_values("score", ascending=False).drop_duplicates("target_id")
    eff = pd.DataFrame(lfc[meta.row.to_numpy()], index=meta.target_id.to_numpy(), columns=np.asarray(var_ids, dtype=str))
    return eff, pd.Series(ctrl, index=eff.columns)


def load_effects(source):
    """(effects, control expression, profile metadata) for one source."""
    path = SOURCES[source]
    if path.suffix == ".h5ad":
        import anndata as ad
        a = ad.read_h5ad(path)
        rank = a.obs["anderson_darling_counts"].to_numpy()
        eff, ctrl = effects_from_pseudobulk(a.X, a.obs.index, a.var.index, rank)
        return eff, ctrl
    z = np.load(path)
    eff, ctrl = effects_from_pseudobulk(z["X"], z["names"], z["var_ids"], z["n_cells"])
    return eff, ctrl
