"""Embed every mapped protein with ESM C 600M (mean-pooled residues).

Saves the final layer and a middle layer (2/3 depth, often better for transfer),
checkpointing every 200 proteins so the run can be interrupted and resumed.
Output: features/esmc600m.npz with gene_id, last (n x 1152), mid (n x 1152).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch

from tcellpert.config import ESMC_WEIGHTS, FEATURES, PROC
from tcellpert.features.esmc import embed_sequence, load_esmc, masked_lm_accuracy

MID = 24  # hidden_states index: 0 = token embedding, 36 = last block

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
ap.add_argument("--max-proteins", type=int, default=0,
                help="stop after this many proteins (0 = all); MPS memory grows across many "
                     "sequence lengths, so long runs are done as a loop of fresh processes")
args = ap.parse_args()

# Load the gene-protein map
FEATURES.mkdir(parents=True, exist_ok=True)
out, part = FEATURES / "esmc600m.npz", FEATURES / "esmc600m.partial.npz"
m = pd.read_csv(PROC / "gene_protein_map.csv").dropna(subset=["sequence"])
# shortest first: fast early progress, and checkpoints are frequent
m = m.sort_values("length").reset_index(drop=True)

# Load ESM C and, on a fresh run, sanity check the weights
model, tok = load_esmc(ESMC_WEIGHTS, args.device)
if not part.exists():
    acc = masked_lm_accuracy(model, tok, m.sequence.sample(20, random_state=0).tolist())
    print(f"ESM C 600M on {args.device}; masked-LM accuracy on 20 proteins = {acc:.3f} (chance ~0.05)")
    if acc < 0.3:
        sys.exit("weights look wrong; aborting")

# Resume from a partial checkpoint if one exists
done = {}
if part.exists():
    z = np.load(part, allow_pickle=True)
    done = {g: (a, b) for g, a, b in zip(z["gene_id"], z["last"], z["mid"])}
    print(f"resuming: {len(done)} already embedded")


def save(path):
    """Write all embeddings collected so far (the global `done` dict) to an npz file at path."""
    ids = list(done)
    np.savez(path, gene_id=np.array(ids), last=np.stack([done[g][0] for g in ids]),
             mid=np.stack([done[g][1] for g in ids]))


# Embed the remaining proteins, checkpointing as we go
t0 = time.time()
todo = m[~m.gene_id.isin(done)]
if args.max_proteins:
    todo = todo.iloc[: args.max_proteins]
for i, r in enumerate(todo.itertuples(), 1):
    e = embed_sequence(model, tok, r.sequence, layers=(-1, MID))
    done[r.gene_id] = (e[-1].astype(np.float32), e[MID].astype(np.float32))
    if i % 200 == 0 or i == len(todo):
        save(part)
        rate = i / (time.time() - t0)
        print(f"{len(done)}/{len(m)}  {rate:.2f} proteins/s  ETA {(len(todo) - i) / rate / 60:.0f} min", flush=True)
    if args.device == "mps" and (i % 100 == 0 or len(r.sequence) > 1000):
        torch.mps.empty_cache()

# Save the final file, or the partial one if proteins remain
if len(done) < len(m):
    save(part)
    print(f"batch finished: {len(done)}/{len(m)} embedded; run again to continue")
    sys.exit(3)  # 3 = more to do
save(out)
part.unlink(missing_ok=True)
print(f"saved {out} ({len(done)} genes)")
