"""Does the stacked model's gain replicate on held-out donors?

For each of the 3 disjoint donor splits and both directions, all models (base models and
stacks) are trained on one donor pair's DE estimates and scored against the other pair's
estimates for test genes (same gene folds). Restricted to the knockdowns with per-donor-pair
estimates in both halves.

Writes results/metrics/donor_stack_per_knockdown.csv.gz, results/tables/donor_stack_summary.csv
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from tcellpert.config import CONDITIONS, METRICS, N_FOLDS, PROC, RAW, RESULTS, TOP_K
from tcellpert.io import ConditionData, load_donor_halves, load_folds
from tcellpert.metrics import evaluate
from tcellpert.stacking import stack_fold

ap = argparse.ArgumentParser()
ap.add_argument("--no-mlp", action="store_true")
ap.add_argument("--extra", nargs="*", default=[], help="extra feature specs as base models, e.g. k562")
ap.add_argument("--tag", default="")
args = ap.parse_args()

genes = pd.read_csv(PROC / "genes.csv")
readout = pd.read_csv(PROC / "readout_genes.csv")["col"].to_numpy()
fold_of = load_folds()

halves = load_donor_halves()
pairs = list(halves)
donors = sorted({d for p in pairs for d in p.split("_")})
splits = []
for p in pairs:
    q = "_".join(sorted(set(donors) - set(p.split("_"))))
    if q in halves and (q, p) not in splits:
        splits.append((p, q))

perts_all = {c: pd.read_csv(PROC / f"perts_{c}.csv") for c in CONDITIONS}
records = []
CKPT = METRICS / "_checkpoints"
CKPT.mkdir(exist_ok=True)
for A, B in splits:
    keep = {c: perts_all[c][perts_all[c]["index"].isin(halves[A].index) & perts_all[c]["index"].isin(halves[B].index)]
            .reset_index(drop=True) for c in CONDITIONS}
    for trh, teh in [(A, B), (B, A)]:
        t0 = time.time()
        ck = CKPT / f"donor_stack{args.tag}_{trh}__{teh}.pkl"
        if ck.exists():  # resume
            records.append(pd.read_pickle(ck))
            print(f"{trh}->{teh} loaded from checkpoint", flush=True)
            continue
        n_rec = len(records)
        datas, targets = {}, {}
        for c in CONDITIONS:
            Yf = halves[trh].loc[keep[c]["index"]].to_numpy()
            datas[c] = ConditionData(c, keep[c], Yf, Yf[:, readout], readout)
            targets[c] = halves[teh].loc[keep[c]["index"]].to_numpy()[:, readout]
        gf = {c: keep[c].target_contrast.map(fold_of).to_numpy() for c in CONDITIONS}
        for k in range(N_FOLDS):
            tr = {c: np.where(gf[c] != k)[0] for c in CONDITIONS}
            te = {c: np.where(gf[c] == k)[0] for c in CONDITIONS}
            preds, _ = stack_fold(datas, tr, te, seed=k, use_mlp=not args.no_mlp, extra=args.extra)
            for c in CONDITIONS:
                mean = datas[c].Y[tr[c]].mean(0)
                tpos = datas[c].target_readout_pos()[te[c]]
                for name, dev in preds[c].items():
                    m = evaluate(mean + dev, targets[c][te[c]], mean, tpos, TOP_K)
                    m.insert(0, "knockdown", keep[c]["index"].to_numpy()[te[c]])
                    m.insert(0, "fold", k)
                    m.insert(0, "split", f"{trh}->{teh}")
                    m.insert(0, "condition", c)
                    m.insert(0, "model", name)
                    records.append(m)
        pd.concat(records[n_rec:]).to_pickle(ck)
        print(f"{trh}->{teh} done in {time.time() - t0:.0f}s", flush=True)

per = pd.concat(records, ignore_index=True)
per.to_csv(METRICS / f"donor_stack{args.tag}_per_knockdown.csv.gz", index=False)
s = per.groupby(["condition", "model", "split", "fold"])[["pearson_all", "pearson_resid", "skill_mse"]].mean()
s = s.groupby(["condition", "model"]).agg(["mean", "std"])
s.columns = [f"{a}_{b}" for a, b in s.columns]
s = s.reset_index()
s.to_csv(RESULTS / "tables" / f"donor_stack{args.tag}_summary.csv", index=False)
tab = (100 * s.pivot(index="model", columns="condition", values="skill_mse_mean")[CONDITIONS]).round(2)
tab = tab.join(s.pivot(index="model", columns="condition", values="pearson_resid_mean")[CONDITIONS].round(3), rsuffix="_rresid")
print(tab.sort_values("Rest", ascending=False).to_string())
