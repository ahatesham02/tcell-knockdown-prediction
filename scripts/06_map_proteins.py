"""Map every measured gene to one reviewed human UniProt protein sequence.

Match on the UniProt primary gene symbol; if absent, on a synonym that names exactly
one protein. When several reviewed entries share a primary symbol, keep the one
with an Ensembl cross-reference, then the longest.
Writes processed/gene_protein_map.csv.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from tcellpert.config import PROC, UNIPROT

u = pd.read_csv(UNIPROT, sep="\t").rename(columns={
    "Entry": "uniprot", "Gene Names (primary)": "symbol", "Gene Names (synonym)": "synonyms",
    "Ensembl": "ensembl", "Length": "length", "Sequence": "sequence"})
u["has_ensembl"] = u.ensembl.notna()
best = (u.dropna(subset=["symbol"])
         .sort_values(["has_ensembl", "length"], ascending=False)
         .drop_duplicates("symbol").set_index("symbol"))

syn = u.dropna(subset=["synonyms"]).assign(s=lambda d: d.synonyms.str.split()).explode("s")
syn = syn[~syn.s.isin(best.index)]
syn = syn[~syn.s.duplicated(keep=False)].set_index("s")

genes = pd.read_csv(PROC / "genes.csv")
rows = []
for _, g in genes.iterrows():
    if g.gene_name in best.index:
        hit, how = best.loc[g.gene_name], "primary"
    elif g.gene_name in syn.index:
        hit, how = syn.loc[g.gene_name], "synonym"
    else:
        rows.append({"col": g.col, "gene_id": g.gene_id, "gene_name": g.gene_name, "match": "none"})
        continue
    rows.append({"col": g.col, "gene_id": g.gene_id, "gene_name": g.gene_name, "match": how,
                 "uniprot": hit.uniprot, "length": hit.length, "sequence": hit.sequence})
m = pd.DataFrame(rows)
m.to_csv(PROC / "gene_protein_map.csv", index=False)
print(m.match.value_counts().to_string())
print("length: median", int(m.length.median()), "| > 2048 aa:", int((m.length > 2048).sum()))
