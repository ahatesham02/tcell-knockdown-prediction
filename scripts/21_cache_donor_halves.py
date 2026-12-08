"""Cache the per-donor-pair log fold changes needed by scripts 18, 22 and 25.

GWCD4i.DE_stats.by_donors.h5mu (16.9 GB) holds DESeq2 estimates for each pair of the 4 donors,
with 6 dense float64 layers. Only `log_fc` is needed, and only for our kept knockdowns, so
this reads that layer directly from the public S3 bucket with HTTP range requests (~2.4 GB,
or from a local copy if raw/GWCD4i.DE_stats.by_donors.h5mu exists) and saves
processed/donor_halves.npz (float32, rows = our knockdowns, columns = genes.csv).
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import h5py
import numpy as np
import pandas as pd

from tcellpert.config import CONDITIONS, PROC, RAW, S3
from tcellpert.io import read_column
from tcellpert.remote import RangeFile

LOCAL = RAW / "GWCD4i.DE_stats.by_donors.h5mu"
URL = f"{S3}/GWCD4i.DE_stats.by_donors.h5mu"
genes = pd.read_csv(PROC / "genes.csv")
ours = set(pd.concat([pd.read_csv(PROC / f"perts_{c}.csv") for c in CONDITIONS])["index"])


def open_h5():
    """Open the donor-pair h5mu file, locally if present, otherwise through HTTP range requests to S3."""
    return h5py.File(LOCAL if LOCAL.exists() else RangeFile(URL, block=16 * 2**20, max_blocks=8), "r")


# List donor pairs
with open_h5() as h:
    pairs = list(h["mod"].keys())


def load(pair):
    """Read log_fc for our knockdowns from one donor pair.

    Returns:
        (pair, kept knockdown ids, float32 matrix with columns aligned to genes.csv,
        zeros for genes missing from the file).
    """
    with open_h5() as h:
        m = h["mod"][pair]
        obs = read_column(m["obs"], m["obs"].attrs["_index"])
        var_ids = read_column(m["var"], m["var"].attrs["_index"])
        rows = np.where(np.isin(obs, list(ours)))[0]
        cols = pd.Series(np.arange(len(var_ids)), index=var_ids).reindex(genes.gene_id).to_numpy()
        ds = m["layers/log_fc"]
        X = np.empty((len(rows), ds.shape[1]), dtype=np.float32)
        step = 500
        for s in range(0, ds.shape[0], step):  # contiguous layout: read whole row blocks
            hit = (rows >= s) & (rows < s + step)
            if hit.any():
                X[hit] = ds[s:s + step][rows[hit] - s]
    full = np.zeros((len(rows), len(genes)), dtype=np.float32)
    ok = ~np.isnan(cols)
    full[:, ok] = np.nan_to_num(X[:, cols[ok].astype(int)])
    print(f"{pair}: {len(rows)} of {len(obs)} knockdowns kept", flush=True)
    return pair, obs[rows], full


# Load all pairs in parallel and save
with ThreadPoolExecutor(len(pairs)) as ex:
    res = list(ex.map(load, pairs))
out = {}
for pair, obs, full in res:
    out[f"{pair}__obs"] = obs.astype(str)
    out[f"{pair}__lfc"] = full
np.savez_compressed(PROC / "donor_halves.npz", pairs=np.array(pairs), **out)
print("saved", PROC / "donor_halves.npz")
