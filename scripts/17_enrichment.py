"""Limitation 5: which pathways do activation-specific knockdowns belong to?

Input: a table of testable knockdowns with a noise-corrected rest-vs-stimulated correlation
(lower = more activation-specific). Two tests per gene set (GO BP 2023, KEGG 2021,
Reactome 2022; Enrichr libraries, analysed locally):
  rank   one-sided Mann-Whitney U: are members' corrected correlations lower than non-members'?
  top10  hypergeometric over-representation among the 10% most activation-specific knockdowns
Background = the testable knockdowns only. Gene sets with 5-300 testable members.
Benjamini-Hochberg FDR within each library.

usage: 17_enrichment.py [table.csv] [score_column]
Writes results/tables/enrichment_<input stem>.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from scipy.stats import hypergeom, mannwhitneyu

from tcellpert.config import RAW, RESULTS

table = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS / "tables" / "state_specific_validated.csv"
score_col = sys.argv[2] if len(sys.argv) > 2 else "rest_vs_stim_r_corrected"
LIBS = ["GO_Biological_Process_2023", "KEGG_2021_Human", "Reactome_2022"]

# Load per-gene scores and define the top 10% set
d = pd.read_csv(table)
if "reliable_both" in d.columns:
    d = d[d.reliable_both]
d = d.dropna(subset=[score_col])
# one score per gene: the more activation-specific of its 8 h / 48 h values
d = d.sort_values(score_col).drop_duplicates("gene_name")
score = d.set_index("gene_name")[score_col]
universe = set(score.index)
top = set(score.nsmallest(max(10, int(round(0.1 * len(score))))).index)
print(f"{len(universe)} testable knockdown genes; top 10%: {len(top)} (score < {score.loc[list(top)].max():.2f})")


def read_gmt(path):
    """Read a GMT file into a dict of gene set name -> set of member gene symbols."""
    sets = {}
    for line in open(path):
        parts = line.rstrip("\n").split("\t")
        sets[parts[0]] = {g for g in parts[2:] if g}
    return sets


def bh(p):
    """Benjamini-Hochberg FDR-adjusted p-values, returned in input order."""
    p = np.asarray(p)
    o = np.argsort(p)
    q = p[o] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out


# Test every gene set of moderate size in each library
rows = []
for lib in LIBS:
    sets = read_gmt(RAW / "genesets" / f"{lib}.gmt")
    lib_rows = []
    for name, members in sets.items():
        m = members & universe
        if not 5 <= len(m) <= 300:
            continue
        inside, outside = score.loc[list(m)], score.drop(list(m))
        p_rank = mannwhitneyu(inside, outside, alternative="less").pvalue
        k = len(m & top)
        p_top = hypergeom.sf(k - 1, len(universe), len(m), len(top)) if k else 1.0
        lib_rows.append({"library": lib, "gene_set": name, "n_testable": len(m),
                         "median_score_in": inside.median(), "median_score_out": outside.median(),
                         "p_rank": p_rank, "n_in_top10": k, "p_top10": p_top,
                         "top10_genes": ",".join(sorted(m & top))})
    lr = pd.DataFrame(lib_rows)
    lr["fdr_rank"], lr["fdr_top10"] = bh(lr.p_rank), bh(lr.p_top10)
    rows.append(lr)
# Write and print results
res = pd.concat(rows).sort_values("p_rank")
out = RESULTS / "tables" / f"enrichment_{table.stem}.csv"
res.to_csv(out, index=False)
print(f"tested {len(res)} gene sets; FDR < 0.1 (rank): {(res.fdr_rank < 0.1).sum()}, (top10): {(res.fdr_top10 < 0.1).sum()}")
with pd.option_context("display.width", 220, "display.max_colwidth", 70):
    print(res.head(12)[["library", "gene_set", "n_testable", "median_score_in", "median_score_out",
                        "p_rank", "fdr_rank", "n_in_top10", "fdr_top10"]].round(4).to_string(index=False))
