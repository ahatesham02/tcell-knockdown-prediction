"""Day 1: choose which knockdowns (perturbation x condition) to model.

Keeps a knockdown if
  - the target gene itself was significantly knocked down (on-target, 10% FDR),
  - no cis/distal off-target flag was raised,
  - it changed at least MIN_DOWNSTREAM other genes.
Writes processed/selected_perturbations.csv and a per-step count table.
"""
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tcellpert.config import DE_TABLE, PROC, RESULTS, CONDITIONS, MIN_DOWNSTREAM

de = pd.read_csv(DE_TABLE)
steps = {
    "all tested": pd.Series(True, index=de.index),
    "on-target knockdown significant": de.ontarget_significant,
    "no off-target flags": ~de.neighboring_gene_KD & ~de.distal_offtarget_flag,
    f">= {MIN_DOWNSTREAM} downstream genes": de.n_downstream >= MIN_DOWNSTREAM,
}
mask = pd.Series(True, index=de.index)
rows = []
for name, m in steps.items():
    mask &= m
    counts = de[mask].culture_condition.value_counts().reindex(CONDITIONS, fill_value=0)
    rows.append({"filter step": name, **counts.to_dict(),
                 "unique target genes": de[mask].target_contrast.nunique()})
funnel = pd.DataFrame(rows)
print(funnel.to_string(index=False))

keep = de[mask].copy()
keep["n_conditions"] = keep.groupby("target_contrast").culture_condition.transform("nunique")
cols = ["index", "target_contrast", "target_contrast_gene_name", "culture_condition",
        "n_downstream", "n_up_genes", "n_down_genes", "ontarget_effect_size",
        "n_cells_target", "n_guides", "single_guide_estimate",
        "guide_correlation_all", "donor_correlation_all_mean", "n_conditions"]
PROC.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)
keep[cols].to_csv(PROC / "selected_perturbations.csv", index=False)
funnel.to_csv(RESULTS / "filter_funnel.csv", index=False)
print("\nTarget genes kept in 1/2/3 conditions:",
      keep.groupby("target_contrast").culture_condition.nunique().value_counts().sort_index().to_dict())
print(f"Saved {len(keep)} knockdowns to {PROC / 'selected_perturbations.csv'}")
