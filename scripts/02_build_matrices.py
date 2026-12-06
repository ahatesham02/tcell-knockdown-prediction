"""Day 2: build the knockdown x gene effect matrices the models will learn from.

Reads only the needed layers of GWCD4i.DE_stats.h5ad with h5py (the full file is
~17 GB, too big to load with anndata on a 16 GB laptop) and writes, per condition:
  lfc_<cond>.npy   log2 fold change, knockdowns x measured genes (float32, NaN -> 0)
  z_<cond>.npy     DESeq2 z-score (logFC / SE), same shape
  sig_<cond>.npy   adj. p < FDR, same shape (bool)
  perts_<cond>.csv row metadata, incl. the column index of the knocked-down gene
plus genes.csv (all measured genes) and readout_genes.csv (the N_READOUT genes to predict).
"""
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tcellpert.config import DE_H5AD, PROC, CONDITIONS, N_READOUT, FDR
from tcellpert.io import read_column, read_rows

sel = pd.read_csv(PROC / "selected_perturbations.csv")

with h5py.File(DE_H5AD, "r") as h:
    obs_index = read_column(h["obs"], h["obs"].attrs["_index"])
    var = pd.DataFrame({
        "gene_id": read_column(h["var"], h["var"].attrs["_index"]),
        "gene_name": read_column(h["var"], "gene_name"),
    })
    print("layers:", list(h["layers"].keys()), "| obs", len(obs_index), "| var", len(var))
    pos = pd.Series(np.arange(len(obs_index)), index=obs_index)
    missing = set(sel["index"]) - set(pos.index)
    if missing:
        raise KeyError(f"{len(missing)} selected knockdowns not found in the h5ad, e.g. {list(missing)[:3]}")

    gene_col = pd.Series(np.arange(len(var)), index=var.gene_id)
    var.to_csv(PROC / "genes.csv", index_label="col")
    sig_count = np.zeros(len(var), dtype=np.int64)

    for cond in CONDITIONS:
        s = sel[sel.culture_condition == cond].copy()
        s["h5_row"] = pos.loc[s["index"]].to_numpy()
        s = s.sort_values("h5_row").reset_index(drop=True)
        rows = s["h5_row"].to_numpy()

        lfc = read_rows(h["layers/log_fc"], rows)
        z = read_rows(h["layers/zscore"], rows)
        padj = read_rows(h["layers/adj_p_value"], rows)
        sig = np.nan_to_num(padj, nan=1.0) < FDR
        nan_frac = np.isnan(lfc).mean()
        lfc, z = np.nan_to_num(lfc), np.nan_to_num(z)

        # column of the knocked-down gene (-1 if it is not among the measured genes);
        # metrics should ignore this column, since the on-target drop is trivial to predict
        s["target_col"] = s.target_contrast.map(gene_col).fillna(-1).astype(int)
        np.save(PROC / f"lfc_{cond}.npy", lfc)
        np.save(PROC / f"z_{cond}.npy", z)
        np.save(PROC / f"sig_{cond}.npy", sig)
        s.drop(columns="h5_row").to_csv(PROC / f"perts_{cond}.csv", index=False)

        sig_off = sig.copy()
        has_t = s.target_col.to_numpy() >= 0
        sig_off[np.where(has_t)[0], s.target_col.to_numpy()[has_t]] = False
        sig_count += sig_off.sum(0)
        print(f"{cond:9s} {lfc.shape[0]:5d} knockdowns x {lfc.shape[1]} genes | NaN {nan_frac:.2%} | "
              f"targets measured {has_t.mean():.1%} | median sig genes/knockdown {np.median(sig_off.sum(1)):.0f}")

# readout genes: the genes most often changed by the selected knockdowns, pooled over conditions,
# so every condition and every model predicts the same set of genes
var["n_sig_knockdowns"] = sig_count
readout = var.sort_values("n_sig_knockdowns", ascending=False).head(N_READOUT)
readout.to_csv(PROC / "readout_genes.csv", index_label="col")
print(f"\nReadout: {len(readout)} genes, each changed by >= {readout.n_sig_knockdowns.min()} knockdowns "
      f"(top: {', '.join(readout.gene_name.head(8))})")
