"""Pseudobulk the Jurkat and HepG2 essential-gene CRISPRi screens (Nadig et al., Nat Genet 2025).

GEO GSE264667 only provides single-cell files (Jurkat 8.7 GB, HepG2 5.2 GB; dense float32
cells x genes). This streams each file from GEO with HTTP range requests, in row blocks,
and keeps only the mean UMI per cell for every guide target, so the single-cell data is never
stored on disk. Uses a local copy instead if raw/nadig2025/GSE264667_<line>_raw_singlecell_01.h5ad exists.

Writes raw/nadig2025/<line>_pseudobulk.npz with X (targets x genes), names, var_ids, n_cells.
usage: 25_pseudobulk_celllines.py [jurkat] [hepg2]
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import h5py
import numpy as np
import scipy.sparse as sp

from tcellpert.config import RAW
from tcellpert.remote import RangeFile

GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE264nnn/GSE264667/suppl"
OUT = RAW / "nadig2025"
OUT.mkdir(parents=True, exist_ok=True)
BLOCK_ROWS = 4000


def obs_column(h, name):
    """obs column stored either as an old-style categorical (codes + obs/__categories) or plain."""
    codes = h["obs"][name][:]
    if "__categories" in h["obs"] and name in h["obs"]["__categories"]:
        cats = h["obs"]["__categories"][name].asstr()[:]
        return cats, codes
    vals = h["obs"][name].asstr()[:]
    cats, codes = np.unique(vals, return_inverse=True)
    return cats, codes


def var_ids(h):
    """Return the var (gene) index of an open h5ad file as strings."""
    idx = h["var"].attrs["_index"]
    return h["var"][idx].asstr()[:]


# Pseudobulk each cell line in blocks of cells, resuming from a checkpoint
for line in sys.argv[1:] or ["jurkat", "hepg2"]:
    if (OUT / f"{line}_pseudobulk.npz").exists():
        print(f"{line}: already done", flush=True)
        continue
    name = f"GSE264667_{line}_raw_singlecell_01.h5ad"
    local = OUT / name
    src = local if local.exists() else RangeFile(f"{GEO}/{name}", block=32 * 2**20, max_blocks=4)
    t0 = time.time()
    with h5py.File(src, "r") as h:
        cats, codes = obs_column(h, "gene_transcript")
        X = h["X"]
        n, g = X.shape
        part = OUT / f"{line}_partial.npz"
        sums, start = np.zeros((len(cats), g)), 0
        if part.exists():  # resume an interrupted run
            z = np.load(part)
            sums, start = z["sums"], int(z["next_row"])
            print(f"{line}: resuming at cell {start:,}", flush=True)
        for s in range(start, n, BLOCK_ROWS):
            e = min(s + BLOCK_ROWS, n)
            block = X[s:e]
            M = sp.csr_matrix((np.ones(e - s), (codes[s:e], np.arange(e - s))), shape=(len(cats), e - s))
            sums += M @ block
            if (s // BLOCK_ROWS) % 10 == 0:
                np.savez(part, sums=sums, next_row=e)
                print(f"{line}: {e:,}/{n:,} cells ({time.time() - t0:.0f}s)", flush=True)
        # Average per guide target and save
        counts = np.bincount(codes, minlength=len(cats))
        np.savez_compressed(OUT / f"{line}_pseudobulk.npz", X=(sums / np.maximum(counts, 1)[:, None]).astype(np.float32),
                            names=cats.astype(str), var_ids=var_ids(h).astype(str), n_cells=counts)
    part.unlink(missing_ok=True)
    print(f"{line}: {len(cats)} guide targets, {g} genes, {n:,} cells in {time.time() - t0:.0f}s", flush=True)
