# Full pipeline and development log

The README lists only the scripts behind the main report. This page lists every script and the results recorded
while the project developed. Numbers here come from earlier stages of the work. The final numbers are in
`paper/main.pdf` and `paper/supplementary.pdf`.

## All scripts

| Step | Script | Output |
|---|---|---|
| 1 | `01_select_perturbations.py` | `processed/selected_perturbations.csv`, `results/filter_funnel.csv` |
| 2 | `02_build_matrices.py` | `processed/{lfc,z,sig}_<cond>.npy`, `perts_<cond>.csv`, `genes.csv`, `readout_genes.csv` |
| 3 | `03_explore.py` | `results/figures/data_overview.png`, `results/data_summary.md` |
| 4 | `04_make_splits.py` | `results/splits/folds.csv` |
| 5 | `05_run_baselines.py` | `results/metrics/baselines_*.csv`, `results/figures/baselines.png` |
| 6 | `06_map_proteins.py` | `processed/gene_protein_map.csv` (gene → UniProt sequence) |
| 7 | `07_embed_esmc.py` (`07_embed_esmc_loop.sh` for batched MPS runs) | `features/esmc600m.npz` (~2 h on an M4, resumable; proteins ≥1,907 aa need `--device cpu` on a 16 GB Mac) |
| 8 | `08_embed_scgpt.py` | `features/scgpt.npz`, `processed/baseline_expression.csv` |
| 9 | `09_run_feature_models.py` | `results/metrics/feature_models*_*.csv` |
| 10 | `10_figures.py` | `results/figures/fig_*.png`, `results/tables/*.tex` (also copied into `paper/`) |
| 11 | `11_build_string.py` | `processed/string_adj.npz`, `features/string.npz` (STRING v12, score ≥ 400) |
| 12 | `12_run_network_bilinear.py` | `results/metrics/feature_models_week2_*.csv` |
| 13 | `13_transfer.py` | `results/metrics/transfer_*.csv`, `results/tables/state_specific_knockdowns.csv`, `fig_transfer.png` |
| 14 | `14_reliability.py` | noise ceiling, reproducible-subset skill, noise-corrected state specificity (`results/tables/reliab*`, `state_specific_validated.csv`, `fig_reliability.png`) |
| 15 | `15_string_ablation.py` | STRING rebuilt from evidence channels (needs `9606.protein.links.detailed.v12.0.txt.gz`) |
| 16 | `16_state_jurkat.py` | State zero-shot Jurkat predictions vs. primary T cells (needs `raw/state/` from HF `arcinstitute/ST-HVG-Replogle`) |
| 17 | `17_enrichment.py` | pathway enrichment of activation-specific knockdowns (Enrichr GMT files in `raw/genesets/`) |
| 18 | `18_donor_level.py` | donor-held-out evaluation, noise ceiling, state specificity (reads the cache from step 21) |
| 19 | `19_week3_report.py` | figures and LaTeX tables for 15–18, copied into `paper/` |
| 20 | `20_improved_models.py` (`--gnn`, `--extra k562 --tag _k562`) | calibrated multi-condition stack, multi-task MLP, GNN; optional extra base models |
| 21 | `21_cache_donor_halves.py` | `processed/donor_halves.npz`: per-donor-pair log fold changes, read from S3 by range requests |
| 22 | `22_donor_stack.py` (`--extra k562 --tag _k562`) | stack trained on 2 donors, tested on the other 2 |
| 23 | `23_final_figures.py` | `fig_final.png`, `final_models.tex`, noise-ceiling fractions |
| 24 | `24_celltype_specificity.py` | T cells vs K562: similarity, T-cell-unique knockdowns, K562 effect as a feature (`features/k562.npz`, `results/tables/celltype_*`, `fig_celltype.png`; needs `raw/replogle2022/`) |
| 25 | `25_pseudobulk_celllines.py` | `raw/nadig2025/{jurkat,hepg2}_pseudobulk.npz`, streamed from GEO |
| 26 | `26_celllines_models.py` | 4 cell lines (K562, RPE1, Jurkat, HepG2): similarity, ridge models, discrimination / DE-overlap metrics, donor-held-out check (`celllines_*`, `fig_celllines.png`) |
| 27 | `27_gate_features.py` | `features/gate_meta.npz`: gene-level gate inputs from the cell-line screens (no T cell knockdown data) |
| 28 | `28_gated_transfer.py` | gated model vs the current final model, same folds and base models (`gated_*`); `--donor` for held-out donors (`gated_donor_*`) |
| 29 | `29_gated_report.py` | tests, gate vs cell-type categories, `gated.tex`, `fig_gated.png` |
| 30 | `30_knowledge_features.py` | `features/{go,pathways,llm}.npz` (GO, Reactome + KEGG, Qwen2.5-1.5B gene embeddings) and `features/gate_context.npz` (rewiring-aware gate inputs); uses only local files |
| 31 | `31_knowledge_report.py` | single-feature check, 2 x 2 comparison from `28_gated_transfer.py --know [--donor]` (`knowledge_*`, `fig_knowledge.png`) |
| 32 | `32_joint_report.py` | joint K562 + T cell training from `28_gated_transfer.py --joint [--donor]`: by-category check, shared vs specific parts (`joint_*`, `fig_joint.png`) |
| 33 | `33_literature_metrics.py` | GEARS / scGPT / Ahlmann-Eltze metrics for the never-screened models (`literature_metrics_*`) |
| 34 | `34_skill_ceiling.py` | skill ceiling set by measurement noise, from independent donor pairs (`skill_ceiling_by_strength.csv`) |
| 35 | `35_cross_state.py` (`--crosshalf`) | cross-state transfer: source PCA, expert A, stack, gated model (`cross_state_*`) |
| 36 | `36_cross_state_report.py` | `paper/tables/cross_state.tex`, `fig_cross_state.png` |
| 37 | `37_finetune_scgpt.py` | fine-tuned scGPT vs frozen encoder + head (GPU; `slurm/ft_scgpt.sbatch`) |
| 38 | `38_finetune_esmc.py` | fine-tuned ESM C vs frozen encoder + head (GPU; `slurm/ft_esmc.sbatch`) |
| 39 | `39_case_genes.py` | gene case study, rest -> 48 h (`case_genes.csv`, `fig_case_genes.png`) |
| 40 | `40_crossstate_metrics.py` | six-metric comparison of cross-state models (`cross_state_metrics.*`) |
| — | `slides/make_midterm_slides.py` | `slides/midterm_Ahatesham.pptx` (frozen copy in `midterm_final/`) |
| — | `slides/make_final_slides.py` | `slides/final_Ahatesham.pptx` |

Pretrained weights (in `~/data/cap6545/models`): ESM C 600M from Hugging Face `biohub/esmc-600m-2024-12`
(`data/weights/esmc_600m_2024_12_v0.pth`), scGPT whole-human from `s3://czi-scgenept-public/models/pretrained/scgpt`.
Protein sequences: UniProt reviewed human proteome (REST API, saved as `raw/uniprot/human_reviewed.tsv.gz`).

## Development log (results before the final report)

5-fold CV by target gene; skill = MSE improvement over the mean baseline (full tables in `results/tables/`).

| Model | Rest | Stim 8 h | Stim 48 h | Strong knockdowns (≥100 genes), mean of 3 conditions |
|---|---|---|---|---|
| Mean (baseline) | 0.00% | 0.00% | 0.00% | 0.00% |
| Linear PCA (Ahlmann-Eltze et al.) | +0.09% | −0.08% | −0.07% | +0.45% |
| Ridge: scGPT contextual | +0.23% | −0.19% | −0.21% | +0.50% |
| Ridge: ESM C 600M (layer 24) | +0.37% | +0.21% | +0.43% | +0.95% |
| **Ridge: STRING network embedding** | **+0.53%** | **+0.55%** | **+0.83%** | **+1.83%** |

- STRING beats the mean in all three states (Holm-adjusted p < 10⁻⁵); ESM C is second; scGPT helps only at rest; MLPs overfit.
- Gains grow with knockdown strength: STRING reaches +3.3% skill for knockdowns changing ≥1,000 genes.
- Rest → activated transfer: a ridge map from a gene's measured resting effect gives +23.8% (8 h) and +16.7% (48 h) skill.
- **Final model:** a calibrated stack of per-state and pooled ridge models: +0.85/+0.86/+1.12% skill
  (vs STRING +0.53/+0.55/+0.83%); literature-free stack +0.69/+0.61/+0.87%. On held-out donors the stack
  gives +0.46/+0.64/+0.91% vs STRING +0.12/+0.37/+0.60%. A literature-free GNN beats the mean but not ridge.
  The best model captures 22% of the reproducible knockdown-specific signal.
- Donor-held-out (train on 2 donors, test on the other 2): STRING +0.12/+0.37/+0.60%, ESM C +0.06/+0.14/+0.36%; linear PCA below the mean.
- Noise ceiling from independent donor halves: STRING captures only ~16% of the reproducible knockdown-specific signal (23% for the strongest knockdowns).
- STRING ablation: most of STRING's advantage comes from text mining and curated databases; ESM C is the best literature-free model.
- State (zero-shot Jurkat): weak but significant knockdown-specific signal for primary T cells, close to measured Jurkat, well below STRING.
- Effects are largely shared across states (noise-corrected median r = 0.60); the 5.6% that are activation-specific are enriched for oxidative phosphorylation (FDR 0.003) and Rac/WAVE actin regulators.
- T cells vs K562 (script 24, week 8): the same knockdown agrees much less between T cells and K562 (noise-corrected
  median r 0.29-0.33) than between T cell states (0.72-0.85 on the same genes). TCR genes (CD3E, LAT, ZAP70 not expressed in
  K562; PLCG1, VAV1, BCL10 no effect there) are T-cell-only; T-cell-unique knockdowns are enriched for MAPK, cytokine and
  IL-2 signalling. Yet the measured K562 effect is the best single feature (+0.86/+1.04/+1.33%), and **K562 + STRING ridge is
  the best model: +1.22/+1.44/+1.64%** vs the stack's +0.88/+0.98/+1.20% on the 4,314 knockdowns (88%) screened in K562.
- **Final model: stack + K562** (script 20 with K562 base models): **+1.14/+1.24/+1.50%** skill on all 4,903 knockdowns
  (previous stack +0.85/+0.86/+1.12%), **+0.66/+0.88/+1.16% on held-out donors** (previous +0.46/+0.64/+0.91%), 28% of the
  reproducible knockdown-specific signal (was 22%). The literature-free version (+1.03/+1.10/+1.35%) beats the old
  literature-based stack.
- Four cell lines (script 26): Jurkat, a T cell line, is *not* closer to primary T cells than K562 or RPE1; essential-gene
  screens (RPE1, Jurkat, HepG2) add little beyond the genome-wide K562 screen; all 4 lines + STRING ≈ K562 + STRING ≈ stack
  + K562. Discrimination score improves only from 0.50 to 0.47; top-50 DE-gene overlap barely separates any model from the
  mean (0.30 vs ≤ 0.31) because it rewards the shared response.
- **New method: transferability-gated transfer** (scripts 27-29, `tcellpert/gated.py`). Two experts (K562 effect vs
  gene features) mixed by a learned gate per knockdown, g = sigmoid(features of the gene that do not depend on T cells:
  K562 strength, reproducibility, essentiality, cross-line conservation, expert agreement). **+1.37/+1.42/+1.74%** skill vs
  +1.14/+1.24/+1.50% for stack + K562 (all 5 folds, p ≤ 5e-9); **held-out donors +0.82/+1.00/+1.31%** vs +0.66/+0.88/+1.16%
  (p < 1e-26); literature-free +1.28/+1.29/+1.63%. The gain is in calibration: residual r (0.127 vs 0.130) and the noise-ceiling
  share (28%) do not improve. Gate (no T cell data) is 0.82-0.87 for shared effects vs 0.17-0.20 for "no effect in K562",
  but separates shared from rewired only weakly (AUC 0.61). Gene-side gate inputs and noise weights add nothing.
- **More knowledge / rewiring inputs did not help** (scripts 30-31, after PRESAGE and GenePert). Reactome + KEGG
  membership is the 2nd-best single feature (+0.46/+0.37/+0.60%), GO moderate, a language-model gene embedding weak.
  Added to the gated model: +1.37/+1.47/+1.77% vs +1.37/+1.42/+1.74% (n.s.); held-out donors +0.81/+1.05/+1.30% vs
  +0.82/+1.00/+1.31%. Rewiring-aware gate inputs (T cell vs K562 activity of a gene's partners) get the expected sign but
  leave skill unchanged and shared-vs-rewired AUC at 0.61. The gated model of scripts 27-29 stays the final model.
- **Joint K562 + T cell training did not help** (`tcellpert/joint.py`, script 32; after large perturbation models).
  One ridge on ~7,800 K562 + T cell knockdowns with shared and cell-type-specific parts. The T-cell-specific part ends up
  larger than the shared part (little is shared); alone it matches T-cell-only ridge (STRING r 0.089 vs 0.086, lower skill);
  added to the gated model +1.38/+1.42/+1.74% vs +1.37/+1.42/+1.74% (held-out donors +0.83/+1.01/+1.31% vs
  +0.82/+1.00/+1.31%). The gated model stays the final model.
