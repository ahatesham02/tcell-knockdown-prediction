"""STRING network helpers: map proteins to measured genes, build the adjacency, embed it."""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh

STRING_PRIOR = 0.041  # STRING's prior probability, removed before combining channels


def protein_to_col(info, genes):
    """STRING protein id -> column of the measured gene with the same preferred name."""
    col_of = pd.Series(genes.col.to_numpy(), index=genes.gene_name)
    col_of = col_of[~col_of.index.duplicated()]
    return info.set_index("#string_protein_id").preferred_name.map(col_of).dropna().astype(int)


def combine_channels(links, channels):
    """STRING's combined score from a subset of evidence channels (scores 0-1000 -> 0-1).

    Each channel score has the prior removed, channels are combined as independent evidence
    (1 - prod(1 - s)), and the prior is added back, following the STRING documentation.
    """
    p = STRING_PRIOR
    miss = np.ones(len(links))
    for ch in channels:
        s = links[ch].to_numpy() / 1000.0
        s_np = np.clip((s - p) / (1 - p), 0, 1)
        miss *= 1 - s_np
    comb = 1 - miss
    return comb + p * (1 - comb)


def adjacency(links, score, prot2col, n, min_score=0.4):
    """Symmetric sparse adjacency over measured genes, weights = score, edges with score >= min_score."""
    a, b = links.protein1.map(prot2col), links.protein2.map(prot2col)
    ok = a.notna().to_numpy() & b.notna().to_numpy() & (score >= min_score)
    ok &= (a != b).to_numpy()
    A = sp.coo_matrix((score[ok], (a[ok].astype(int), b[ok].astype(int))), shape=(n, n)).tocsr()
    return A.maximum(A.T)


def spectral_embedding(A, dim=128):
    """Top non-trivial eigenvectors of D^-1/2 (A + I) D^-1/2 on the largest connected component,
    scaled by eigenvalue; genes outside that component get NaN (no network information)."""
    n = A.shape[0]
    _, comp = connected_components(A > 0, directed=False)
    main = comp == np.bincount(comp).argmax()
    Ai = (A + sp.eye(n))[main][:, main]
    d = np.asarray(Ai.sum(1)).ravel()
    Dm = sp.diags(1 / np.sqrt(d))
    vals, vecs = eigsh(Dm @ Ai @ Dm, k=dim + 1, which="LA")
    order = np.argsort(-vals)[1:]
    emb = np.full((n, dim), np.nan, dtype=np.float32)
    emb[main] = vecs[:, order] * vals[order]
    return emb, int(main.sum())
