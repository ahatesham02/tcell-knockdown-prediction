"""STRING v12 protein network restricted to the measured genes.

Maps STRING proteins to measured genes by preferred name, keeps edges with combined
score >= STRING_MIN_SCORE, and writes
  processed/string_adj.npz   sparse symmetric adjacency (10,282 x 10,282), weights = score / 1000
  features/string.npz        gene_id + 128-d spectral embedding of the normalised adjacency
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

from tcellpert.config import FEATURES, PROC, STRING_DIR, STRING_MIN_SCORE

DIM = 128

genes = pd.read_csv(PROC / "genes.csv")
info = pd.read_csv(STRING_DIR / "9606.protein.info.v12.0.txt.gz", sep="\t")
col_of = pd.Series(genes.col.to_numpy(), index=genes.gene_name)
col_of = col_of[~col_of.index.duplicated()]
prot2col = info.set_index("#string_protein_id").preferred_name.map(col_of).dropna().astype(int)

links = pd.read_csv(STRING_DIR / "9606.protein.links.v12.0.txt.gz", sep=" ")
links = links[links.combined_score >= STRING_MIN_SCORE]
a, b = links.protein1.map(prot2col), links.protein2.map(prot2col)
ok = a.notna() & b.notna() & (a != b)
n = len(genes)
A = sp.coo_matrix((links.combined_score[ok].to_numpy() / 1000.0, (a[ok].astype(int), b[ok].astype(int))), shape=(n, n)).tocsr()
A = A.maximum(A.T)  # links file lists both directions; keep symmetric
sp.save_npz(PROC / "string_adj.npz", A)
deg = np.asarray((A > 0).sum(1)).ravel()
print(f"STRING >= {STRING_MIN_SCORE}: {A.nnz // 2} edges among {n} measured genes; "
      f"{(deg > 0).mean():.1%} genes have >= 1 edge, median degree {np.median(deg[deg > 0]):.0f}")

# spectral embedding of the largest connected component: top eigenvectors of
# D^-1/2 (A + I) D^-1/2, scaled by eigenvalue. Small components would otherwise get their
# own indicator eigenvectors (eigenvalue 1), which become extreme outliers after scaling.
from scipy.sparse.csgraph import connected_components
_, comp = connected_components(A > 0, directed=False)
main = comp == np.bincount(comp).argmax()
print(f"largest connected component: {main.sum()} genes")
Ai = (A + sp.eye(n))[main][:, main]
d = np.asarray(Ai.sum(1)).ravel()
Dm = sp.diags(1 / np.sqrt(d))
vals, vecs = eigsh(Dm @ Ai @ Dm, k=DIM + 1, which="LA")
order = np.argsort(-vals)[1:]  # drop the trivial top eigenvector
emb = np.full((n, DIM), np.nan, dtype=np.float32)  # genes outside the main component: no feature
emb[main] = vecs[:, order] * vals[order]
FEATURES.mkdir(parents=True, exist_ok=True)
np.savez(FEATURES / "string.npz", gene_id=genes.gene_id.to_numpy().astype(str), emb=emb)
print(f"saved {DIM}-d spectral embedding (eigenvalues {vals[order][0]:.3f} .. {vals[order][-1]:.3f})")
