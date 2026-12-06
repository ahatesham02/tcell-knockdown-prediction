# Predicting gene knockdown effects in T cells

CAP6545 (Machine Learning for Biomedical Data), Fall 2026, Ahatesham Bhuiyan.

Can pretrained models (ESM C, scGPT, STATE) predict how knocking down one gene changes the rest of the
transcriptome in primary human CD4+ T cells, and do they beat simple baselines?

## Final report (Dec 2026)

- Report (NAR style, 6 pages): `paper/main.pdf`, source `paper/main.tex`
- Supplementary Material (full methods and extra analyses): `paper/supplementary.pdf`
- Build: `cd paper && tectonic -X compile main.tex`

**Main task, cross-state transfer** (predict a knockdown's effect in one activation state from its measured effect
in another). It is scored in a noise-free cross-half design: source and target come from disjoint donor pairs.

| Model | MSE skill (mean of 9 tasks) |
|---|---|
| Gene features + K562 | +1.5% |
| Source PCA (ridge on source effect) | +6.2% |
| Expert A (per-gene carry-over, all donor pairings) | +7.4% |
| **Gated cross-state model** | **+7.6%** (about 39% of a perfect model's 19.4%) |
| Same model, same donors for input and answer | +27.7% (inflated by shared noise) |

Reproduce the main results:

```bash
python scripts/35_cross_state.py --crosshalf     # cross-state models (Table 1)
python scripts/36_cross_state_report.py          # table + figure
python scripts/39_case_genes.py                  # gene case study (Figure 2)
python scripts/40_crossstate_metrics.py          # six-metric comparison (Table 2)
```

## Data

Genome-scale CRISPRi Perturb-seq in primary human CD4+ T cells, 4 donors, 3 conditions (Rest, Stim8hr, Stim48hr)
([Zhu, Dann et al., Cell 2026](https://doi.org/10.1016/j.cell.2026.08.002); GEO GSE314342).
The processed DESeq2 results are not on GEO; they are in the paper's public S3 bucket, linked from the
[CZI Virtual Cells Platform](https://virtualcellmodels.cziscience.com/dataset/genome-scale-tcell-perturb-seq).

```bash
mkdir -p ~/data/cap6545/raw && cd ~/data/cap6545/raw
B=https://genome-scale-tcell-perturb-seq.s3.amazonaws.com/marson2025_data
curl -O $B/suppl_tables/DE_stats.suppl_table.csv
curl -C - -O $B/GWCD4i.DE_stats.h5ad          # 16.8 GB
```

K562 comparison (script 24): pseudobulk files of the Replogle et al. 2022 screens (figshare 20029387):

```bash
mkdir -p ~/data/cap6545/raw/replogle2022 && cd ~/data/cap6545/raw/replogle2022
curl -L -o K562_gwps_raw_bulk_01.h5ad https://ndownloader.figshare.com/files/35774443       # 375 MB
curl -L -o K562_essential_raw_bulk_01.h5ad https://ndownloader.figshare.com/files/35773070  # 80 MB
curl -L -o rpe1_raw_bulk_01.h5ad https://ndownloader.figshare.com/files/35775581            # 95 MB
```

Jurkat and HepG2 (Nadig et al. 2025, GEO GSE264667) exist only as single-cell files (8.7 + 5.2 GB);
`25_pseudobulk_celllines.py` streams them from GEO and keeps only per-target means, so nothing large is stored.
The per-donor-pair estimates (`GWCD4i.DE_stats.by_donors.h5mu`, 16.9 GB) are likewise read remotely by
`21_cache_donor_halves.py`, which saves only the needed `log_fc` rows (`processed/donor_halves.npz`, 0.8 GB).
Long runs (scripts 20, 22, 25) checkpoint to `results/metrics/_checkpoints/` and resume after an interruption;
delete that folder after changing inputs.

Data lives outside the repo in `~/data/cap6545` (override with `CAP6545_DATA`).

## Setup

The project has its own virtual environment, kept outside OneDrive (a venv has tens of
thousands of small files that would slow sync):

```bash
python3.12 -m venv ~/.venvs/cap6545
source ~/.venvs/cap6545/bin/activate
pip install -e ".[dev]"              # or, for the exact tested versions:
pip install -r requirements-lock.txt && pip install -e . --no-deps
pytest                               # unit tests + synthetic end-to-end check
```

Run every script with this environment active (or call `~/.venvs/cap6545/bin/python` directly).

## Repository layout

```text
Project/
├── src/tcellpert/          # importable package
│   ├── config.py           #   paths and settings
│   ├── io.py               #   h5ad reading, ConditionData loader
│   ├── splits.py           #   cross-validation folds by target gene
│   ├── metrics.py          #   per-knockdown metrics
│   ├── cv.py               #   shared cross-validation runner
│   ├── baselines.py        #   zero, mean, ridge_pca, knn_pca
│   ├── models.py           #   feature sources + ridge / MLP / bilinear / network models
│   ├── pooled.py           #   multi-condition ridge (gene-grouped CV) and multi-task MLP
│   ├── stacking.py         #   one outer fold of the calibrated stack
│   ├── gated.py            #   transferability-gated transfer (learned per-knockdown trust in K562)
│   ├── joint.py            #   joint K562 + T cell ridge with shared and cell-type-specific parts
│   ├── gnn.py              #   literature-free graph neural network
│   ├── celllines.py        #   knockdown effects in K562, RPE1, Jurkat, HepG2
│   ├── remote.py           #   HTTP range reads of large public HDF5 files
│   └── features/
│       ├── esmc.py         #   ESM C 600M loader (legacy weights) + protein embedding
│       └── scgpt.py        #   scGPT re-implementation: token + contextual gene embeddings
├── scripts/                # numbered pipeline steps
│   ├── 01_select_perturbations.py
│   ├── 02_build_matrices.py
│   ├── 03_explore.py
│   ├── 04_make_splits.py
│   ├── 05_run_baselines.py
│   ├── 06_map_proteins.py
│   ├── 07_embed_esmc.py
│   ├── 08_embed_scgpt.py
│   ├── 09_run_feature_models.py
│   ├── 10_figures.py
│   ├── 11_build_string.py
│   ├── 12_run_network_bilinear.py
│   ├── 13_transfer.py
│   ├── 14_reliability.py
│   ├── 15_string_ablation.py
│   ├── 16_state_jurkat.py
│   ├── 17_enrichment.py
│   ├── 18_donor_level.py
│   ├── 19_week3_report.py
│   ├── 20_improved_models.py
│   ├── 21_cache_donor_halves.py
│   ├── 22_donor_stack.py
│   ├── 23_final_figures.py
│   ├── 24_celltype_specificity.py
│   ├── 25_pseudobulk_celllines.py
│   ├── 26_celllines_models.py
│   ├── 27_gate_features.py
│   ├── 28_gated_transfer.py
│   ├── 29_gated_report.py
│   ├── 30_knowledge_features.py
│   ├── 31_knowledge_report.py
│   └── 32_joint_report.py
├── slides/                 # midterm and final decks (make_*_slides.py build them from results/)
├── midterm_final/          # frozen, read-only copy of the Oct 27 midterm deck and paper
├── requirements-lock.txt   # exact versions of the tested environment
├── paper/                  # LaTeX draft (main.tex, refs.bib); compile on Overleaf
├── tests/                  # pytest + synthetic data generator
├── results/
│   ├── splits/folds.csv    # fixed CV folds (tracked)
│   ├── metrics/            # metric tables
│   └── figures/
└── notebooks/
```

## Pipeline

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
| 34 | `34_skill_ceiling.py` | skill of a perfect model from independent donor pairs (`skill_ceiling_by_strength.csv`) |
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

## Design decisions

- **Knockdowns kept:** on-target knockdown significant (10% FDR), no off-target flag, >= 10 other genes changed.
  4,903 knockdowns (Rest 1,571, Stim8hr 1,674, Stim48hr 1,658) of 2,656 target genes.
- **Target:** log2 fold change of the 2,000 readout genes most often changed by those knockdowns (same set in every condition).
- **Split:** 5-fold CV by target gene, balanced by effect strength; a gene's knockdowns are in the same test fold in all
  conditions, so no model sees a test gene in any condition.
- **Metrics** (per test knockdown, skipping the knocked-down gene itself): Pearson r on all readout genes and on the
  top-20 changed genes, Pearson r after removing the training mean effect (`pearson_resid`, knockdown-specific signal;
  the mean baseline scores 0), MSE, MSE skill vs. the mean baseline (`skill_mse`, cannot be gamed by shrinking
  predictions; the zero model scores < 0), and sign accuracy on the top-20 genes. Reported as mean ± SD over folds.
- **Baselines:** `zero`, `mean`, `ridge_pca` (linear model on PCA gene embeddings, after Ahlmann-Eltze et al.,
  Nat Methods 2025), `knn_pca` (average of the 10 nearest training knockdowns in the same embedding).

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
- Report: `paper/main.pdf` (compiled with `tectonic -X compile main.tex` in `paper/`).
- Paper draft: `paper/main.tex` (self-contained; upload `paper/` to Overleaf). Midterm deck: `slides/midterm_Ahatesham.pptx`.

## License

Code is released under the MIT License (see `LICENSE`). The Perturb-seq data belong to their original authors and are not covered by this license.
