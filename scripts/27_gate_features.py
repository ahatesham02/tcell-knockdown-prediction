"""Gene-level inputs for the transferability gate (tcellpert.gated, script 28).

None of these use T cell knockdown data, so they can be used for test knockdowns without leakage.

Per target gene (knockdown side), from the K562 genome-wide screen and the essential screens:
  k562_ctrl       log1p expression of the target in K562 control cells
  k562_ad         log1p number of genes changed by the knockdown in K562 (Anderson-Darling count)
  k562_energy     -log10 energy-test p value of the K562 knockdown
  k562_fold       remaining target expression after the K562 knockdown (knockdown efficiency)
  rho_k           K562 reproducibility (genome-wide vs essential screen; imputed by strength, script 24)
  essential       target is in the RPE1 / Jurkat / HepG2 essential-gene screens
  conservation    mean Pearson r between the K562 effect and the RPE1 / Jurkat / HepG2 effect of the same
                  knockdown (shared expressed genes, target excluded): is the effect conserved across cell
                  lines? NaN when the target is only in K562
Per measured gene (readout side):
  k562_expressed  control expression in K562 >= 0.1 UMI per cell
  k562_ctrl       log1p control expression in K562

Writes features/gate_meta.npz (tables knockdown_* and readout_*)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import anndata as ad
import numpy as np
import pandas as pd

from tcellpert.celllines import MIN_EXPR, load_effects
from tcellpert.config import FEATURES, PROC, RAW, RESULTS

# Load effects in all four cell lines
eff, ctrl = {}, {}
for line in ["k562", "rpe1", "jurkat", "hepg2"]:
    eff[line], ctrl[line] = load_effects(line)
    print(f"{line}: {eff[line].shape}", flush=True)

# K562 knockdown metadata (strength, efficiency, reproducibility) written by script 24
sim = pd.read_csv(RESULTS / "tables" / "celltype_similarity.csv")
k = sim[sim.in_k562_screen].drop_duplicates("gene_id").set_index("gene_id")
kd = pd.DataFrame(index=eff["k562"].index)
kd["k562_ctrl"] = np.log1p(ctrl["k562"].reindex(kd.index).to_numpy())
kd["k562_ad"] = np.log1p(k.k562_n_changed.reindex(kd.index))
kd["k562_energy"] = -np.log10(k.k562_energy_p.reindex(kd.index).clip(lower=1e-5))
kd["k562_fold"] = k.k562_target_fold.reindex(kd.index).clip(0, 1.5)
kd["rho_k"] = k.rho_k.reindex(kd.index)

# genes screened in K562 but not among our T cell knockdowns have no row in script 24's table:
# recompute the strength fields for them from the raw K562 file
miss = kd.k562_ad.isna()
if miss.any():
    a = ad.read_h5ad(RAW / "replogle2022" / "K562_gwps_raw_bulk_01.h5ad", backed="r")
    obs = a.obs.copy()
    obs["target_id"] = obs.index.to_series().str.rsplit("_", n=1).str[-1]
    obs = obs.sort_values("anderson_darling_counts", ascending=False).drop_duplicates("target_id").set_index("target_id")
    idx = kd.index[miss]
    kd.loc[idx, "k562_ad"] = np.log1p(obs.anderson_darling_counts.reindex(idx))
    kd.loc[idx, "k562_energy"] = -np.log10(obs.energy_test_p_value.reindex(idx).clip(lower=1e-5))
    kd.loc[idx, "k562_fold"] = obs.fold_expr.reindex(idx).clip(0, 1.5)
    # reproducibility imputed by strength, as in script 24 (median rho_k per strength decile)
    ref = k.dropna(subset=["rho_k"])
    edges = np.unique(np.quantile(ref.k562_n_changed, np.linspace(0, 1, 11)))
    b = lambda x: np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    bin_rho = ref.assign(bin=b(ref.k562_n_changed)).groupby("bin").rho_k.median()
    kd.loc[idx, "rho_k"] = pd.Series(b(obs.anderson_darling_counts.reindex(idx).fillna(0)), index=idx).map(bin_rho)

# Essential gene flag: targeted in any of the essential-gene screens
essential = set().union(*[set(eff[l].index) for l in ["rpe1", "jurkat", "hepg2"]])
kd["essential"] = kd.index.isin(essential).astype(float)


def pearson(a, b):
    """Pearson correlation of two vectors; NaN if either is constant."""
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else np.nan


# Conservation: correlation of K562 and other-line effects per knockdown
cons = {}
for line in ["rpe1", "jurkat", "hepg2"]:
    genes_ok = ctrl["k562"].index[(ctrl["k562"] >= MIN_EXPR).to_numpy()]
    genes_ok = genes_ok[np.isin(genes_ok, ctrl[line].index[(ctrl[line] >= MIN_EXPR).to_numpy()])]
    both = eff["k562"].index.intersection(eff[line].index)
    K = eff["k562"].loc[both, genes_ok].to_numpy()
    L = eff[line].loc[both, genes_ok].to_numpy()
    r = []
    for i, g in enumerate(both):
        keep = genes_ok != g
        r.append(pearson(K[i, keep], L[i, keep]))
    cons[line] = pd.Series(r, index=both)
    print(f"K562 vs {line}: {len(both)} shared knockdowns, median r {np.nanmedian(r):.3f}", flush=True)
kd["conservation"] = pd.DataFrame(cons).reindex(kd.index).mean(axis=1)
print(kd.describe().T.round(3).to_string())

# Readout gene features
readout = pd.read_csv(PROC / "readout_genes.csv")
ro = pd.DataFrame(index=readout.gene_id.to_numpy())
c = ctrl["k562"].reindex(ro.index)
ro["k562_expressed"] = (c >= MIN_EXPR).astype(float).to_numpy()
ro["k562_ctrl"] = np.log1p(c.fillna(0)).to_numpy()
print(f"readout genes expressed in K562: {int(ro.k562_expressed.sum())} of {len(ro)}")

# Save
np.savez(FEATURES / "gate_meta.npz",
         knockdown_gene=kd.index.to_numpy().astype(str), knockdown_cols=np.array(kd.columns, dtype=str),
         knockdown=kd.to_numpy(dtype=np.float32),
         readout_gene=ro.index.to_numpy().astype(str), readout_cols=np.array(ro.columns, dtype=str),
         readout=ro.to_numpy(dtype=np.float32))
print(f"saved {FEATURES / 'gate_meta.npz'}")
