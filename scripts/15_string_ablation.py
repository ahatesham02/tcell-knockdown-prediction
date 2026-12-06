"""Limitation 2: is STRING's advantage just literature knowledge?

STRING scores combine evidence channels. Text mining and curated databases come from the
published literature (possibly including T cell studies); experiments, co-expression and
genomic context do not. We rebuild the network from channel subsets with STRING's own
combination rule, keep edges >= 0.4, embed each network the same way as 11_build_string.py,
and rerun ridge with the same folds.

Writes features/string_<variant>.npz, results/metrics/string_ablation_{per_knockdown.csv.gz,summary.csv},
results/tables/string_ablation.csv.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from tcellpert.baselines import Mean
from tcellpert.config import CONDITIONS, FEATURES, METRICS, PROC, RESULTS, STRING_DIR
from tcellpert.cv import run_cv
from tcellpert.features.string_net import adjacency, combine_channels, protein_to_col, spectral_embedding
from tcellpert.metrics import summarize
from tcellpert.models import FeatureModel

VARIANTS = {
    "all": ["neighborhood", "fusion", "cooccurence", "coexpression", "experimental", "database", "textmining"],
    "no_literature": ["neighborhood", "fusion", "cooccurence", "coexpression", "experimental"],
    "experimental": ["experimental"],
    "coexpression": ["coexpression"],
    "database": ["database"],
    "textmining": ["textmining"],
}

genes = pd.read_csv(PROC / "genes.csv")
info = pd.read_csv(STRING_DIR / "9606.protein.info.v12.0.txt.gz", sep="\t")
links = pd.read_csv(STRING_DIR / "9606.protein.links.detailed.v12.0.txt.gz", sep=" ")
prot2col = protein_to_col(info, genes)
sel = pd.read_csv(PROC / "selected_perturbations.csv")
target_cols = set(genes.set_index("gene_id").loc[sel.target_contrast.unique(), "col"])

rows = []
for name, chans in VARIANTS.items():
    score = combine_channels(links, chans)
    A = adjacency(links, score, prot2col, len(genes))
    emb, n_main = spectral_embedding(A)
    np.savez(FEATURES / f"string_{name}.npz", gene_id=genes.gene_id.to_numpy().astype(str), emb=emb)
    deg = np.asarray((A > 0).sum(1)).ravel()
    covered = np.isfinite(emb[:, 0])
    rows.append({"variant": name, "channels": "+".join(chans), "edges": A.nnz // 2,
                 "genes_with_edge": float((deg > 0).mean()), "main_component": n_main,
                 "targets_embedded": float(np.mean([covered[c] for c in target_cols]))})
    print(f"{name:14s} edges={A.nnz // 2:7d}  main component={n_main:5d}  "
          f"targets embedded={rows[-1]['targets_embedded']:.1%}", flush=True)
net = pd.DataFrame(rows)

factories = {"mean": lambda c: Mean()}
for name in VARIANTS:
    factories[f"ridge:string_{name}"] = (lambda c, n=name: FeatureModel(f"string_{n}", c))
per = run_cv(factories, CONDITIONS, verbose=False)
summary = summarize(per)
per.to_csv(METRICS / "string_ablation_per_knockdown.csv.gz", index=False)
summary.to_csv(METRICS / "string_ablation_summary.csv", index=False)

tab = summary[summary.model != "mean"].pivot(index="model", columns="condition", values="skill_mse_mean")[CONDITIONS] * 100
tab.columns = [f"skill_{c}" for c in CONDITIONS]
rr = summary[summary.model != "mean"].pivot(index="model", columns="condition", values="pearson_resid_mean")[CONDITIONS]
rr.columns = [f"r_resid_{c}" for c in CONDITIONS]
tab = tab.join(rr)
tab.index = [m.replace("ridge:string_", "") for m in tab.index]
out = net.set_index("variant").join(tab)
out.to_csv(RESULTS / "tables" / "string_ablation.csv")
print(out[["edges", "targets_embedded"] + list(tab.columns)].round(4).to_string())
