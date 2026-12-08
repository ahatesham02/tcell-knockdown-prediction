"""More knowledge sources as gene features (after PRESAGE and GenePert) and rewiring-aware gate inputs.

Gene features for the 10,282 measured genes (features/<name>.npz, used by tcellpert.models):
  go        GO biological process 2023 membership (Enrichr library, sets of 5-500 genes),
            TF-IDF weighted, truncated SVD to 128 dimensions
  pathways  Reactome 2022 + KEGG 2021 membership, same construction
  llm       language-model gene embedding: hidden state of Qwen2.5-1.5B-Instruct (cached locally,
            released Sept 2024, before the T cell screen) for the prompt
            "The human gene <SYMBOL> encodes a protein whose function is", last token, layer 2/3 and
            last layer averaged, PCA to 128 dimensions. Like GenePT this encodes literature knowledge.
All three are literature-derived, so they are excluded from the literature-free models.

Rewiring-aware gate inputs per target gene (features/gate_context.npz; T cell control expression and
K562 control expression only, no T cell knockdown data):
  partner_shift    mean over the target's STRING partners (score >= 0.4) of
                   [percentile in T cells (mean of 3 states) - percentile in K562]; high = the target's
                   partners are active in T cells but not in K562, so its effect may be rewired
  pathway_shift    the same over all genes sharing a GO / Reactome / KEGG set with the target
  immune_frac      fraction of the target's gene sets that are immune / T cell sets
  n_sets           log1p number of gene sets containing the target (how well studied it is)
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer

from tcellpert.celllines import load_effects
from tcellpert.config import FEATURES, PROC, RAW

genes = pd.read_csv(PROC / "genes.csv")
sym2id = dict(zip(genes.gene_name, genes.gene_id))
N = len(genes)


def read_gmt(path):
    """Read a GMT file into a dict of gene set name -> list of member gene symbols."""
    sets = {}
    for line in open(path):
        parts = line.rstrip("\n").split("\t")
        sets[parts[0]] = [g for g in parts[2:] if g]
    return sets


def membership(libs, lo=5, hi=500):
    """Sparse gene x gene-set membership matrix from the given Enrichr libraries.

    Only sets with lo to hi members among genes.csv are kept (uses the global `pos` symbol index).

    Returns:
        (M, names): M of shape (n_genes, n_sets) and the kept set names.
    """
    sets = {}
    for lib in libs:
        sets.update(read_gmt(RAW / "genesets" / f"{lib}.gmt"))
    names, rows, cols = [], [], []
    for name, members in sets.items():
        idx = [pos[g] for g in members if g in pos]
        if lo <= len(idx) <= hi:
            rows += idx
            cols += [len(names)] * len(idx)
            names.append(name)
    M = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(N, len(names)))
    return M, names


# GO and pathway embeddings: TF-IDF on membership, then truncated SVD
pos = {g: i for i, g in enumerate(genes.gene_name)}
for fname, libs in [("go", ["GO_Biological_Process_2023"]), ("pathways", ["Reactome_2022", "KEGG_2021_Human"])]:
    M, names = membership(libs)
    has = np.asarray(M.sum(1)).ravel() > 0
    X = TfidfTransformer().fit_transform(M[has])
    emb = TruncatedSVD(n_components=128, random_state=0).fit_transform(X)
    np.savez(FEATURES / f"{fname}.npz", emb=emb.astype(np.float32), gene_id=genes.gene_id.to_numpy()[has].astype(str))
    print(f"{fname}: {len(names)} sets, {has.sum()} of {N} genes annotated", flush=True)

# ---- language-model gene embedding (skipped when features/llm.npz exists)
def llm_embedding(model="Qwen/Qwen2.5-1.5B-Instruct", batch=64):
    """Embed every gene with a local causal language model and save features/llm.npz.

    The last-token hidden state of a short gene prompt is averaged over the 2/3-depth and final
    layers, standardized and reduced to 128 PCA components.

    Args:
        model: Hugging Face model id (must be cached locally).
        batch: prompts per forward pass.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    tok.padding_side = "left"
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    lm = AutoModelForCausalLM.from_pretrained(model, local_files_only=True, dtype=torch.float16).to(dev).eval()
    L = lm.config.num_hidden_layers
    prompts = [f"The human gene {g} encodes a protein whose function is" for g in genes.gene_name]
    H = []
    with torch.no_grad():
        for s in range(0, N, batch):
            b = tok(prompts[s:s + batch], return_tensors="pt", padding=True).to(dev)
            out = lm(**b, output_hidden_states=True)
            h = (out.hidden_states[2 * L // 3][:, -1].float() + out.hidden_states[-1][:, -1].float()) / 2
            H.append(h.cpu().numpy())
    H = np.vstack(H)
    H = (H - H.mean(0)) / (H.std(0) + 1e-6)
    emb = PCA(n_components=128, random_state=0).fit_transform(H)
    np.savez(FEATURES / "llm.npz", emb=emb.astype(np.float32), gene_id=genes.gene_id.to_numpy().astype(str))
    print(f"llm: {N} genes embedded on {dev}", flush=True)


if (FEATURES / "llm.npz").exists():
    print("llm: features/llm.npz exists, skipped")
else:
    llm_embedding()

# ---- rewiring-aware gate inputs
# Expression shift of each gene: T cell minus K562 expression percentile
base = pd.read_csv(PROC / "baseline_expression.csv", index_col="gene_id").reindex(genes.gene_id)
t_pct = base.mean(axis=1).rank(pct=True).to_numpy()
_, k_ctrl = load_effects("k562")
k = k_ctrl.reindex(genes.gene_id).fillna(0.0)
k_pct = k.rank(pct=True).to_numpy().copy()
k_pct[(k == 0).to_numpy()] = 0.0  # not measured in K562: treated as not expressed
shift = t_pct - k_pct

# partner_shift: mean shift over STRING neighbours
A = sp.load_npz(PROC / "string_adj.npz").tocsr()
A.data[:] = 1.0
deg = np.asarray(A.sum(1)).ravel()
partner_shift = np.where(deg > 0, (A @ shift) / np.maximum(deg, 1), np.nan)

# pathway_shift, immune_frac and n_sets from gene set co-membership
M, names = membership(["GO_Biological_Process_2023", "Reactome_2022", "KEGG_2021_Human"])
C = (M @ M.T).tocsr()
C.setdiag(0)
C.eliminate_zeros()
C.data[:] = 1.0
nco = np.asarray(C.sum(1)).ravel()
pathway_shift = np.where(nco > 0, (C @ shift) / np.maximum(nco, 1), np.nan)
immune = re.compile(r"T cell|T-cell|TCR|lymphocyte|leukocyte|immune|interleukin|cytokine|IL-?\d|interferon|"
                    r"NF-kappa|antigen|MHC|chemokine|inflammat", re.I)
is_imm = np.array([bool(immune.search(n)) for n in names], dtype=float)
n_sets = np.asarray(M.sum(1)).ravel()
immune_frac = np.where(n_sets > 0, (M @ is_imm) / np.maximum(n_sets, 1), 0.0)
# Collect, print and save
ctx = pd.DataFrame({"partner_shift": partner_shift, "pathway_shift": pathway_shift,
                    "immune_frac": immune_frac, "n_sets": np.log1p(n_sets)}, index=genes.gene_id)
print(f"{int(is_imm.sum())} of {len(names)} gene sets are immune / T cell sets")
print(ctx.describe().T.round(3).to_string())
for g in ["CD3E", "LAT", "ZAP70", "PLCG1", "VAV1", "RPL5", "POLR2A"]:
    if g in sym2id:
        print(g, ctx.loc[sym2id[g]].round(3).to_dict())
np.savez(FEATURES / "gate_context.npz", gene_id=ctx.index.to_numpy().astype(str),
         cols=np.array(ctx.columns, dtype=str), X=ctx.to_numpy(dtype=np.float32))
print(f"saved {FEATURES / 'gate_context.npz'}")
