"""Improved models: multi-condition pooling + stacking (+ multi-task MLP and GNN base models).

Base models (each predicts the deviation from the condition's training mean):
  per-condition ridge on esmc_mid, string, scgpt_ctx, string_no_literature, pca
  pooled ridge (all states, gene-grouped penalty) on esmc_mid, string, scgpt_ctx, string_no_literature
  pooled multi-task MLP on esmc_mid + scgpt_ctx + string_no_literature
  (--gnn) literature-free graph neural network (tcellpert.gnn)
Stacks: non-negative weights per condition, fitted on inner 5-fold (gene-grouped) out-of-fold
predictions of the training genes only, each also in a "_convex" version (weights normalised
to sum to 1, which keeps the calibration of the final base models):
  stack_all       all base models
  stack_litfree   base models without literature-derived STRING
The fold logic lives in tcellpert.stacking (shared with 22_donor_stack.py).

Writes results/metrics/improved<tag>_{per_knockdown.csv.gz,summary.csv}, results/tables/stack_weights<tag>.csv
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from tcellpert.config import CONDITIONS, METRICS, N_FOLDS, RESULTS, TOP_K
from tcellpert.io import load_condition, load_folds
from tcellpert.metrics import evaluate, summarize
from tcellpert.stacking import stack_fold

ap = argparse.ArgumentParser()
ap.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
ap.add_argument("--no-mlp", action="store_true")
ap.add_argument("--gnn", action="store_true", help="add the literature-free GNN as a base model")
ap.add_argument("--tag", default="")
ap.add_argument("--extra", nargs="*", default=[], help="extra feature specs as base models, e.g. k562")
args = ap.parse_args()

datas = {c: load_condition(c) for c in CONDITIONS}
fold_of = load_folds()
gene_fold = {c: datas[c].perts.target_contrast.map(fold_of).to_numpy() for c in CONDITIONS}

records, weight_rows = [], []
CKPT = METRICS / "_checkpoints"
CKPT.mkdir(exist_ok=True)
for k in args.folds:
    t0 = time.time()
    ck = CKPT / f"improved{args.tag}_fold{k}.pkl"
    if ck.exists():  # resume: fold finished in an earlier, interrupted run
        r, w = pd.read_pickle(ck)
        records.append(r)
        weight_rows += w
        print(f"fold {k} loaded from checkpoint", flush=True)
        continue
    n_rec, n_w = len(records), len(weight_rows)
    tr = {c: np.where(gene_fold[c] != k)[0] for c in CONDITIONS}
    te = {c: np.where(gene_fold[c] == k)[0] for c in CONDITIONS}
    preds, weights = stack_fold(datas, tr, te, seed=k, use_mlp=not args.no_mlp, use_gnn=args.gnn, extra=args.extra)
    for c in CONDITIONS:
        d = datas[c]
        mean = d.Y[tr[c]].mean(0)
        test = d.subset(te[c])
        tpos = d.target_readout_pos()[te[c]]
        for name, dev in preds[c].items():
            m = evaluate(mean + dev, test.Y, mean, tpos, TOP_K)
            m.insert(0, "knockdown", test.perts["index"].to_numpy())
            m.insert(0, "fold", k)
            m.insert(0, "condition", c)
            m.insert(0, "model", name)
            records.append(m)
        for sname, w in weights[c].items():
            weight_rows += [{"fold": k, "condition": c, "stack": sname, "base": n, "weight": wi} for n, wi in w.items()]
    pd.to_pickle((pd.concat(records[n_rec:]), weight_rows[n_w:]), ck)
    cur = pd.concat(records)
    cur = cur[cur.fold == k].groupby(["model", "condition"]).skill_mse.mean().unstack()[CONDITIONS] * 100
    print(f"fold {k} done in {time.time() - t0:.0f}s\n"
          f"{cur.loc[['cond:string', 'cond:esmc_mid', 'stack_all_convex', 'stack_litfree_convex']].round(2)}", flush=True)

per = pd.concat(records, ignore_index=True)
summary = summarize(per)
tag = args.tag + ("" if args.folds == list(range(N_FOLDS)) else "_folds" + "".join(map(str, args.folds)))
per.to_csv(METRICS / f"improved{tag}_per_knockdown.csv.gz", index=False)
summary.to_csv(METRICS / f"improved{tag}_summary.csv", index=False)
wt = pd.DataFrame(weight_rows)
wt.groupby(["stack", "condition", "base"]).weight.mean().unstack(1).round(3).to_csv(RESULTS / "tables" / f"stack_weights{tag}.csv")
tab = (100 * summary.pivot(index="model", columns="condition", values="skill_mse_mean")[CONDITIONS]).round(2)
tab = tab.join(summary.pivot(index="model", columns="condition", values="pearson_resid_mean")[CONDITIONS].round(3), rsuffix="_rresid")
print("\nMSE skill (%) and residual r:")
print(tab.sort_values("Rest", ascending=False).to_string())
print("\nMean stack weights:")
print(wt.groupby(["stack", "base"]).weight.mean().unstack(0).round(3).to_string())
