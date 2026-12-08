"""Write a small synthetic processed dataset with the same files as the real pipeline.

Effects are low-rank: knocking down gene a changes gene j by u_a . u_j + noise, plus
a shared response common to all knockdowns. So the mean baseline gets the shared part
and the PCA models can recover knockdown-specific structure.
"""
import numpy as np
import pandas as pd


def write_synthetic(proc, n_genes=400, n_readout=200, n_targets=150, rank=5, seed=0):
    """Write genes.csv, readout_genes.csv, per-condition perts and lfc files, and selected_perturbations.csv.

    Args:
        proc: pathlib.Path of the processed-data folder to create.
        n_genes: number of measured genes; the first n_readout are readout genes.
        n_targets: knockdowns per condition (same targets in all three conditions).
        rank: dimension of the latent gene factors u.
        seed: random seed.
    """
    rng = np.random.default_rng(seed)
    proc.mkdir(parents=True, exist_ok=True)
    gene_ids = [f"ENSG{i:011d}" for i in range(n_genes)]
    u = rng.normal(size=(n_genes, rank))
    shared = rng.normal(scale=0.5, size=n_genes)
    targets = rng.choice(n_genes, n_targets, replace=False)
    pd.DataFrame({"gene_id": gene_ids, "gene_name": [f"G{i}" for i in range(n_genes)]}).to_csv(
        proc / "genes.csv", index_label="col")
    pd.DataFrame({"col": np.arange(n_readout)}).to_csv(proc / "readout_genes.csv", index=False)
    rows = []
    for cond in ["Rest", "Stim8hr", "Stim48hr"]:
        Y = u[targets] @ u.T * 0.3 + shared + rng.normal(scale=0.5, size=(n_targets, n_genes))
        Y[np.arange(n_targets), targets] = -3.0  # on-target knockdown
        perts = pd.DataFrame({
            "index": [f"{gene_ids[t]}_{cond}" for t in targets],
            "target_contrast": [gene_ids[t] for t in targets],
            "culture_condition": cond,
            "n_downstream": rng.integers(10, 500, n_targets),
            "target_col": targets,
        })
        perts.to_csv(proc / f"perts_{cond}.csv", index=False)
        np.save(proc / f"lfc_{cond}.npy", Y.astype(np.float32))
        rows.append(perts)
    pd.concat(rows).to_csv(proc / "selected_perturbations.csv", index=False)
