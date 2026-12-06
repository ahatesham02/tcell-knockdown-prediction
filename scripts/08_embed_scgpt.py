"""scGPT gene features: context-free token embeddings and T cell contextual embeddings.

1. Baseline expression per condition = median DESeq2 baseMean of each gene across all
   knockdown tests in that condition (saved: processed/baseline_expression.csv).
2. Token embeddings for every measured gene in the scGPT vocabulary.
3. Contextual embeddings per condition: scGPT reads the condition's binned baseline
   profile (random 1,199-gene contexts, 8 repetitions) and each gene's transformer
   output is averaged.
Output: features/scgpt.npz with gene_id, token, ctx_<cond> (rows NaN if not in vocab).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import h5py
import numpy as np
import pandas as pd
import torch

from tcellpert.config import CONDITIONS, DE_H5AD, FEATURES, PROC, SCGPT_DIR
from tcellpert.features.scgpt import bin_values, contextual_embeddings, load_scgpt, masked_value_r
from tcellpert.io import read_column, read_rows

device = "mps" if torch.backends.mps.is_available() else "cpu"
genes = pd.read_csv(PROC / "genes.csv")

base_path = PROC / "baseline_expression.csv"
if base_path.exists():
    base = pd.read_csv(base_path, index_col="gene_id")
else:
    with h5py.File(DE_H5AD, "r") as h:
        cond = read_column(h["obs"], "culture_condition")
        base = pd.DataFrame(index=genes.gene_id)
        for c in CONDITIONS:
            rows = np.where(cond == c)[0]
            base[c] = np.nanmedian(read_rows(h["layers/baseMean"], rows), 0)
            print(f"baseline {c}: {len(rows)} tests, median baseMean {np.median(base[c]):.1f}")
    base.to_csv(base_path)

model, vocab = load_scgpt(SCGPT_DIR, device)
cls_id = vocab["<cls>"]
tok_id = genes.gene_name.map(vocab)
in_vocab = tok_id.notna().to_numpy()
print(f"{in_vocab.sum()}/{len(genes)} measured genes in the scGPT vocabulary")

d = model.embedding.embedding_dim
out = {"gene_id": genes.gene_id.to_numpy().astype(str)}
with torch.no_grad():
    ids = torch.tensor(tok_id[in_vocab].astype(int).to_numpy(), device=device)
    token = np.full((len(genes), d), np.nan, dtype=np.float32)
    token[in_vocab] = model.gene_tokens(ids).cpu().numpy()
out["token"] = token

for c in CONDITIONS:
    expr = base[c].to_numpy()
    use = in_vocab & (expr > 0)
    ids = tok_id[use].astype(int).to_numpy()
    bins = bin_values(expr[use])
    r = masked_value_r(model, cls_id, ids, bins)
    ctx = np.full((len(genes), d), np.nan, dtype=np.float32)
    ctx[use] = contextual_embeddings(model, cls_id, ids, bins)
    out[f"ctx_{c}"] = ctx
    print(f"{c}: {use.sum()} expressed genes, masked-value r = {r:.3f}")

FEATURES.mkdir(parents=True, exist_ok=True)
np.savez(FEATURES / "scgpt.npz", **out)
print("saved", FEATURES / "scgpt.npz")
