"""Shared paths and settings. Data lives outside OneDrive so the large files don't sync."""
import os
from pathlib import Path

DATA = Path(os.environ.get("CAP6545_DATA", Path.home() / "data" / "cap6545"))
RAW = DATA / "raw"
PROC = DATA / "processed"
FEATURES = DATA / "features"
MODELS = DATA / "models"
UNIPROT = RAW / "uniprot" / "human_reviewed.tsv.gz"
ESMC_WEIGHTS = MODELS / "esmc" / "data" / "weights" / "esmc_600m_2024_12_v0.pth"
SCGPT_DIR = MODELS / "scgpt"
STRING_DIR = RAW / "string"
STRING_MIN_SCORE = 400  # STRING "medium confidence"

PROJECT = Path(__file__).resolve().parents[2]
RESULTS = Path(os.environ.get("CAP6545_RESULTS", PROJECT / "results"))
FIGS = RESULTS / "figures"
METRICS = RESULTS / "metrics"
SPLITS = RESULTS / "splits"

S3 = "https://genome-scale-tcell-perturb-seq.s3.amazonaws.com/marson2025_data"
DE_H5AD = RAW / "GWCD4i.DE_stats.h5ad"
DE_TABLE = RAW / "DE_stats.suppl_table.csv"

CONDITIONS = ["Rest", "Stim8hr", "Stim48hr"]
MIN_DOWNSTREAM = 10      # keep knockdowns that change at least this many other genes
N_READOUT = 2000         # number of measured genes the models predict
FDR = 0.10               # significance level used by the paper
N_FOLDS = 5
TOP_K = 20               # "top DE genes" used by the top-k metrics
SEED = 0

# Skill-weighted training (script 28 --skillw): every ridge, the MLP, the stacks and the gate weight each
# training knockdown by 1 / its own mean-baseline error, so the loss matches the per-knockdown MSE skill.
SKILL_WEIGHTS = os.environ.get("TCELLPERT_SKILLW") == "1"
SKILL_POWER = float(os.environ.get("TCELLPERT_SKILLW_POW", "1"))  # weights^power; 0.5 tempers the weighting
