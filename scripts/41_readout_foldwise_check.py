"""Check how much the 2,000 readout genes change if they are selected from the training knockdowns of each fold only."""
import numpy as np, pandas as pd
from pathlib import Path
P = Path.home()/"data/cap6545/processed"
folds = pd.read_csv("results/splits/folds.csv").set_index("target_contrast").fold
ro = pd.read_csv(P/"readout_genes.csv", index_col="col")
full = set(ro.index)
cnt = {f: 0 for f in range(5)}
for c in ["Rest", "Stim8hr", "Stim48hr"]:
    sig = np.load(P/f"sig_{c}.npy"); s = pd.read_csv(P/f"perts_{c}.csv")
    t = s.target_col.to_numpy(); has = t >= 0
    sig[np.where(has)[0], t[has]] = False
    fo = s.target_contrast.map(folds).to_numpy()
    for f in range(5):
        cnt[f] = cnt[f] + sig[fo != f].sum(0)
for f in range(5):
    top = set(np.argsort(-cnt[f], kind="stable")[:2000])
    print(f"fold {f}: overlap with full-data readout {len(top & full)}/2000 ({len(top & full)/20:.1f}%)")
