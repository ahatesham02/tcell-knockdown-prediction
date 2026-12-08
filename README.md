# Predicting gene knockdown effects in primary human T cells across activation states

CAP 6545 (Machine Learning for Biomedical Data), Fall 2026, Ahatesham Bhuiyan.

We predict how knocking down one gene changes the transcriptome of primary human CD4+ T cells. The main task is
cross-state transfer: predicting a knockdown's effect in one activation state (rest, 8 h or 48 h stimulation) from its
measured effect in another.

- Report: [`paper/main.pdf`](paper/main.pdf)
- Supplementary material: [`paper/supplementary.pdf`](paper/supplementary.pdf)
- Build: `cd paper && tectonic -X compile main.tex`

## Main result

Cross-state transfer, scored with input and answer taken from different donors (mean MSE skill over the nine
state pairs, relative to the mean of the training knockdowns):

| Model | MSE skill |
|---|---|
| Gene features + K562 effect | +1.5% |
| Ridge on the source effect | +6.2% |
| Expert A (per-gene carry-over) | +7.4% |
| **Gated cross-state model** | **+7.6%** (noise ceiling 19.4%) |
| Same model, same donors for input and answer | +27.7% (inflated by shared noise) |

## Data

Genome-scale CRISPRi Perturb-seq in primary human CD4+ T cells, 4 donors, 3 conditions
([Zhu, Dann et al., Cell 2026](https://doi.org/10.1016/j.cell.2026.08.002); GEO GSE314342). The processed DESeq2
results are in the authors' public S3 bucket:

```bash
mkdir -p ~/data/cap6545/raw && cd ~/data/cap6545/raw
B=https://genome-scale-tcell-perturb-seq.s3.amazonaws.com/marson2025_data
curl -O $B/suppl_tables/DE_stats.suppl_table.csv
curl -C - -O $B/GWCD4i.DE_stats.h5ad          # 16.8 GB
```

Cell-line screens for the K562 feature and the gate inputs: Replogle et al. 2022 pseudobulk (figshare 20029387),
plus Jurkat and HepG2 (Nadig et al. 2025, GEO GSE264667), which `25_pseudobulk_celllines.py` streams from GEO:

```bash
mkdir -p ~/data/cap6545/raw/replogle2022 && cd ~/data/cap6545/raw/replogle2022
curl -L -o K562_gwps_raw_bulk_01.h5ad https://ndownloader.figshare.com/files/35774443       # 375 MB
curl -L -o K562_essential_raw_bulk_01.h5ad https://ndownloader.figshare.com/files/35773070  # 80 MB
curl -L -o rpe1_raw_bulk_01.h5ad https://ndownloader.figshare.com/files/35775581            # 95 MB
```

Data live outside the repository in `~/data/cap6545` (override with `CAP6545_DATA`).

## Setup

```bash
python3.12 -m venv ~/.venvs/cap6545
source ~/.venvs/cap6545/bin/activate
pip install -r requirements-lock.txt && pip install -e . --no-deps
pytest
```

## Scripts behind the report

| Stage | Scripts | Used for |
|---|---|---|
| Data | `01_select_perturbations.py`, `02_build_matrices.py`, `03_explore.py`, `04_make_splits.py` | kept knockdowns, effect matrices, CV folds, Figure 1 |
| Donor pairs | `21_cache_donor_halves.py` | effects estimated from each donor pair separately |
| Gene features | `06_map_proteins.py`, `07_embed_esmc.py`, `08_embed_scgpt.py`, `11_build_string.py`, `24_celltype_specificity.py`, `25_pseudobulk_celllines.py`, `27_gate_features.py` | ESM C, scGPT, STRING and K562 features, gate inputs |
| Cross-state transfer | `35_cross_state.py --crosshalf`, `36_cross_state_report.py` | Table 1, Figure 2 |
| Case study | `39_case_genes.py` | Figure 3 |
| Six metrics | `40_crossstate_metrics.py` | Table 2 |
| Noise ceiling | `34_skill_ceiling.py` | noise ceiling |
| Never-screened genes | `28_gated_transfer.py`, `29_gated_report.py` | Table 3, Figure 4 |

Run them in the order shown. The remaining scripts produce the extra analyses in the supplementary material; all of
them, and the results recorded during development, are listed in
[`docs/development_log.md`](docs/development_log.md).

## Code layout

- `src/tcellpert/`: package (data loading, CV folds, metrics, baselines, feature models, gated model)
- `scripts/`: numbered pipeline steps
- `paper/`: report, supplementary, figures and tables
- `slides/`: final presentation
- `tests/`: unit tests and a synthetic end-to-end check

## License

Code is released under the MIT License (see `LICENSE`). The Perturb-seq data belong to their original authors and
are not covered by this license.
