"""Reading the raw h5ad and loading the processed matrices."""
from dataclasses import dataclass

import h5py
import numpy as np
import pandas as pd

from .config import PROC, SPLITS

BLOCK = 2000  # rows read per h5py call


def read_column(group, name):
    """Read an AnnData obs/var column stored as plain strings or as a categorical."""
    item = group[name]
    if isinstance(item, h5py.Group):  # categorical: codes + categories
        cats = item["categories"]
        cats = cats.asstr()[:] if cats.dtype.kind in "OS" else cats[:]
        return np.asarray(cats)[item["codes"][:]]
    return item.asstr()[:] if item.dtype.kind in "OS" else item[:]


def read_rows(ds, rows):
    """Read selected rows of a dense 2-D dataset in blocks (rows must be sorted)."""
    if not isinstance(ds, h5py.Dataset):
        raise TypeError(f"{ds.name} is stored sparse; expected a dense layer")
    out = np.empty((len(rows), ds.shape[1]), dtype=np.float32)
    for start in range(0, ds.shape[0], BLOCK):
        stop = min(start + BLOCK, ds.shape[0])
        hit = (rows >= start) & (rows < stop)
        if hit.any():
            out[hit] = ds[start:stop][rows[hit] - start]
    return out


@dataclass
class ConditionData:
    """All knockdowns of one condition.

    perts    one row per knockdown (target_contrast, target_col, n_downstream, ...)
    Y_full   log2 fold change over all measured genes   (n_knockdowns x n_genes)
    Y        log2 fold change over the readout genes    (n_knockdowns x n_readout)
    readout  column indices of the readout genes in Y_full
    """
    condition: str
    perts: pd.DataFrame
    Y_full: np.ndarray
    Y: np.ndarray
    readout: np.ndarray

    def subset(self, idx):
        """Rows `idx` only (same readout genes)."""
        return ConditionData(self.condition, self.perts.iloc[idx].reset_index(drop=True),
                             self.Y_full[idx], self.Y[idx], self.readout)

    def target_readout_pos(self):
        """Position of each knockdown's own gene among the readout genes (-1 if absent)."""
        lookup = pd.Series(np.arange(len(self.readout)), index=self.readout)
        return self.perts.target_col.map(lookup).fillna(-1).astype(int).to_numpy()


def load_condition(cond, layer="lfc"):
    """Load the processed knockdown table and effect matrix of one condition as ConditionData.

    layer names the saved matrix (processed/<layer>_<cond>.npy), log fold change by default.
    """
    perts = pd.read_csv(PROC / f"perts_{cond}.csv")
    Y_full = np.load(PROC / f"{layer}_{cond}.npy")
    readout = pd.read_csv(PROC / "readout_genes.csv")["col"].to_numpy()
    return ConditionData(cond, perts, Y_full, Y_full[:, readout], readout)


def load_folds():
    """target gene -> fold, shared by all conditions and all models."""
    return pd.read_csv(SPLITS / "folds.csv").set_index("target_contrast")["fold"]


def load_donor_halves():
    """{donor pair: DataFrame (knockdown index x genes.csv columns)} of per-pair log fold changes.

    Reads processed/donor_halves.npz (script 21); falls back to the raw h5mu if it is present.
    """
    from .config import RAW
    cache = PROC / "donor_halves.npz"
    if cache.exists():
        z = np.load(cache)
        return {p: pd.DataFrame(z[f"{p}__lfc"], index=z[f"{p}__obs"]) for p in z["pairs"]}
    genes = pd.read_csv(PROC / "genes.csv")
    halves = {}
    with h5py.File(RAW / "GWCD4i.DE_stats.by_donors.h5mu", "r") as h:
        for p in h["mod"].keys():
            m = h["mod"][p]
            obs = read_column(m["obs"], m["obs"].attrs["_index"])
            var_ids = read_column(m["var"], m["var"].attrs["_index"])
            cols = pd.Series(np.arange(len(var_ids)), index=var_ids).reindex(genes.gene_id).to_numpy()
            X = np.nan_to_num(read_rows(m["layers/log_fc"], np.arange(len(obs))))
            full = np.zeros((len(obs), len(genes)), dtype=np.float32)
            ok = ~np.isnan(cols)  # genes.csv genes absent from this pair stay 0
            full[:, ok] = X[:, cols[ok].astype(int)]
            halves[p] = pd.DataFrame(full, index=obs)
    return halves
