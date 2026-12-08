"""Transferability-gated transfer model (tcellpert.gated) against the current final model.

Same gene folds, base models and inner stacking folds as script 20 with --extra k562, so every model
below sees exactly the same base predictions:
  stack_k562 / stack_k562_litfree         current final model (one global convex stack incl. K562 bases)
  expert_features_all                     stack without K562 bases (= the previous final model)
  expert_k562                             K562 bases only
  gate_const                              two experts, one mixing weight per condition
  gate_kd                                 gate depends on the knockdown
  gate_full                               gate depends on the knockdown and the measured gene
  gate_full_noise                         + noise-aware weights            (the proposed model)
  gate_full_noise_litfree                 same, literature-free feature expert

With --know (script 30 features), GO, Reactome/KEGG and language-model ridge models are added as base
models and the gate can use rewiring-aware inputs; a 2 x 2 design separates the two ideas:
  gate_full_noise   old base models, old gate inputs (the model above, reproduced)
  gate_ctx          old base models, + rewiring-aware gate inputs
  gate_know         + knowledge base models, old gate inputs
  gate_know_ctx     + knowledge base models, + rewiring-aware gate inputs
  stack_k562_know   global stack including the knowledge base models
  (the knowledge features are literature-derived, so literature-free models only gain the new gate inputs)

With --joint, joint K562 + T cell ridge models (tcellpert.joint) on STRING and ESM C are added to the
feature expert: gate_joint (and _litfree, ESM C joint model only) against gate_full_noise, and
stack_k562_joint against stack_k562; the joint models alone are scored too.

With --skillw every ridge (per state and pooled), the MLP, the stack weights and the gate are trained with
per-knockdown weights 1 / (that knockdown's mean-baseline error), the loss behind the reported MSE skill;
penalties are chosen by grouped CV on the same weighted error (outputs tagged _skillw).

usage: 28_gated_transfer.py [--know | --joint] [--skillw]            cross-validation (results/metrics/gated[_know]_*)
       28_gated_transfer.py [--know] --donor    train on one donor pair, score on the other
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if "--skillw" in sys.argv:  # must be set before tcellpert.config is imported
    os.environ["TCELLPERT_SKILLW"] = "1"
if "--skillw-pow" in sys.argv:
    os.environ["TCELLPERT_SKILLW_POW"] = sys.argv[sys.argv.index("--skillw-pow") + 1]

import numpy as np
import pandas as pd

from tcellpert.config import CONDITIONS, METRICS, N_FOLDS, PROC, RESULTS, TOP_K
from tcellpert.gated import _convex, gated_fold
from tcellpert.io import ConditionData, load_condition, load_donor_halves, load_folds
from tcellpert.metrics import evaluate, set_metrics, standard_metrics
from tcellpert.pooled import skill_weights
from tcellpert.stacking import LITERATURE, base_predictions

ap = argparse.ArgumentParser()
ap.add_argument("--donor", action="store_true")
ap.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
ap.add_argument("--know", action="store_true", help="add knowledge base models and rewiring-aware gate inputs")
ap.add_argument("--joint", action="store_true", help="add joint K562 + T cell models to the feature expert")
ap.add_argument("--std", action="store_true", help="also score with the literature metrics (GEARS, scGPT, Ahlmann-Eltze)")
ap.add_argument("--skillw", action="store_true", help="skill-weighted training of every base model, stack and gate")
ap.add_argument("--skillw-pow", type=float, default=1.0, help="raise the skill weights to this power (0.5 = tempered)")
args = ap.parse_args()

# Base model sets, gate variants and output tag for each mode
KNOW = ["go", "pathways", "llm"]
EXTRA = ["k562"] + (KNOW if args.know else [])
NEW_BASES = {f"{k}:{f}" for f in KNOW for k in ("cond", "pool")} if args.know else set()
LIT = LITERATURE | NEW_BASES
VARIANTS = None
if args.know:
    VARIANTS = {"gate_full_noise": ("all", "full", True, False, "old"),
                "gate_ctx": ("all", "full", True, True, "old"),
                "gate_know": ("all", "full", True, False, "new"),
                "gate_know_ctx": ("all", "full", True, True, "new"),
                "gate_full_noise_litfree": ("litfree", "full", True, False, "old"),
                "gate_ctx_litfree": ("litfree", "full", True, True, "old")}
JOINT = ["joint:string", "joint:esmc_mid"]
if args.joint:
    EXTRA = ["k562"] + JOINT
    NEW_BASES = {f"cond:{j}" for j in JOINT}
    LIT = LITERATURE | {"cond:joint:string"}
    VARIANTS = {"gate_full_noise": ("all", "full", True, False, "old"),
                "gate_joint": ("all", "full", True, False, "new"),
                "gate_full_noise_litfree": ("litfree", "full", True, False, "old"),
                "gate_joint_litfree": ("litfree", "full", True, False, "new")}
TAG = "_know" if args.know else ("_joint" if args.joint else "")
if args.skillw:
    TAG += "_skillw" + ("" if args.skillw_pow == 1 else f"{args.skillw_pow:g}".replace(".", ""))
if args.std:
    TAG += "_std"
    _base = pd.read_csv(PROC / "baseline_expression.csv").set_index("gene_id")

# Models to report
MAIN = ["mean", "expert_features_all", "stack_k562", "stack_k562_litfree", "gate_const", "gate_kd",
        "gate_full", "gate_full_noise", "gate_full_noise_litfree"]
if args.joint:
    MAIN = ["mean", "expert_features_all", "expert_features_all_new", "stack_k562", "stack_k562_joint",
            "stack_k562_litfree", *VARIANTS, "cond:string", "cond:esmc_mid", "cond:joint:string", "cond:joint:esmc_mid"]
elif args.know:
    MAIN = ["mean", "expert_features_all", "expert_features_all_new", "stack_k562", "stack_k562_know",
            "stack_k562_litfree", *VARIANTS]
fold_of = load_folds()
CKPT = METRICS / "_checkpoints"
CKPT.mkdir(exist_ok=True)


def run_fold(datas, targets, k, tag):
    """Fit everything for one gene fold; return per-knockdown metrics, set metrics, coefficients, gates."""
    gf = {c: datas[c].perts.target_contrast.map(fold_of).to_numpy() for c in CONDITIONS}
    tr = {c: np.where(gf[c] != k)[0] for c in CONDITIONS}
    te = {c: np.where(gf[c] == k)[0] for c in CONDITIONS}
    names, inner, test = base_predictions(datas, tr, te, seed=k, extra=EXTRA)
    gpred, coefs, gates = gated_fold(datas, names, inner, test, tr, te, LIT, VARIANTS, NEW_BASES)
    rec, srec, crec, grec = [], [], [], []
    for c in CONDITIONS:
        d = datas[c]
        _, R, P = inner[c]
        preds = dict(gpred[c])
        old = [n for n in names if n not in NEW_BASES]
        stacks = {"stack_k562": old, "stack_k562_litfree": [n for n in old if n not in LITERATURE]}
        if args.know:
            stacks["stack_k562_know"] = names
        if args.joint:
            stacks["stack_k562_joint"] = names
        order = inner[c][0]
        sw = skill_weights(R, d.target_readout_pos()[order]) if args.skillw else None
        for sname, members in stacks.items():
            w = _convex(P, R, members, sw)
            preds[sname] = sum(wi * test[c][n] for wi, n in zip(w, members))
        preds["mean"] = np.zeros((len(te[c]), d.Y.shape[1]), dtype=np.float32)
        mean = d.Y[tr[c]].mean(0)
        if args.std:
            preds["no_change"] = np.tile(-mean, (len(te[c]), 1))
            rgenes = pd.read_csv(PROC / "readout_genes.csv").gene_id.to_numpy()
            expr_rank = np.argsort(-_base.reindex(rgenes)[c].fillna(0).to_numpy())
        tpos = d.target_readout_pos()[te[c]]
        kd = d.perts["index"].to_numpy()[te[c]]
        extra_names = ["expert_k562", "expert_features_litfree"] + (["no_change"] + list(test[c]) if args.std else [])
        for name in dict.fromkeys(MAIN + extra_names):
            if name not in preds and name in test[c]:
                preds[name] = test[c][name]
            if name not in preds:
                continue
            m = evaluate(mean + preds[name], targets[c][te[c]], mean, tpos, TOP_K)
            sm = set_metrics(mean + preds[name], targets[c][te[c]], mean, tpos)
            if args.std:
                sm = pd.concat([sm, standard_metrics(mean + preds[name], targets[c][te[c]], tpos, expr_rank)], axis=1)
            for df in (m, sm):
                df.insert(0, "knockdown", kd)
                df.insert(0, "fold", k)
                df.insert(0, "condition", c)
                df.insert(0, "model", name)
            rec.append(m)
            srec.append(sm)
        for name, cf in coefs[c].items():
            crec += [{"fold": k, "condition": c, "model": name, "term": t, "coef": v} for t, v in cf.items()]
        gdf = pd.DataFrame({"condition": c, "fold": k, "knockdown": kd, "gene_id": d.perts.target_contrast.to_numpy()[te[c]]})
        gdf["gate"] = gates[c]["gate_know_ctx" if args.know else ("gate_joint" if args.joint else "gate_full_noise")]
        for name, g_ in gates[c].items():
            gdf[f"gate:{name}"] = g_
        grec.append(gdf)
    out = (pd.concat(rec), pd.concat(srec), pd.DataFrame(crec), pd.concat(grec))
    return out


def checkpointed(datas, targets, k, tag, split=None):
    """Run one fold with run_fold, caching the result as a pickle and reloading it if present.

    Args:
        split: if given, added as a column to every output table.

    Returns:
        The run_fold output tuple.
    """
    ck = CKPT / f"gated{TAG}{tag}_fold{k}.pkl"
    if ck.exists():
        print(f"{tag} fold {k} loaded from checkpoint", flush=True)
        return pd.read_pickle(ck)
    t0 = time.time()
    out = run_fold(datas, targets, k, tag)
    if split is not None:
        out = tuple(df.assign(split=split) for df in out)
    pd.to_pickle(out, ck)
    cur = out[0].groupby(["model", "condition"]).skill_mse.mean().unstack()[CONDITIONS] * 100
    print(f"{tag} fold {k} done in {time.time() - t0:.0f}s\n{cur.loc[MAIN].round(2)}", flush=True)
    return out


# Run all folds: standard CV, or train on one donor half and score on the other
results = []
if not args.donor:
    datas = {c: load_condition(c) for c in CONDITIONS}
    targets = {c: datas[c].Y for c in CONDITIONS}
    for k in args.folds:
        results.append(checkpointed(datas, targets, k, ""))
    prefix = "gated" + TAG
else:
    readout = pd.read_csv(PROC / "readout_genes.csv")["col"].to_numpy()
    halves = load_donor_halves()
    pairs = list(halves)
    donors = sorted({d for p in pairs for d in p.split("_")})
    splits = []
    for p in pairs:
        q = "_".join(sorted(set(donors) - set(p.split("_"))))
        if q in halves and (q, p) not in splits:
            splits.append((p, q))
    perts_all = {c: pd.read_csv(PROC / f"perts_{c}.csv") for c in CONDITIONS}
    for A, B in splits:
        keep = {c: perts_all[c][perts_all[c]["index"].isin(halves[A].index) & perts_all[c]["index"].isin(halves[B].index)]
                .reset_index(drop=True) for c in CONDITIONS}
        for trh, teh in [(A, B), (B, A)]:
            datas, targets = {}, {}
            for c in CONDITIONS:
                Yf = halves[trh].loc[keep[c]["index"]].to_numpy()
                datas[c] = ConditionData(c, keep[c], Yf, Yf[:, readout], readout)
                targets[c] = halves[teh].loc[keep[c]["index"]].to_numpy()[:, readout]
            for k in args.folds:
                results.append(checkpointed(datas, targets, k, f"_donor_{trh}__{teh}", split=f"{trh}->{teh}"))
    prefix = "gated" + TAG + "_donor"

# Concatenate folds, write outputs and print the summary
per, sets, coefs, gates = (pd.concat([r[i] for r in results], ignore_index=True) for i in range(4))
per.to_csv(METRICS / f"{prefix}_per_knockdown.csv.gz", index=False)
sets.to_csv(METRICS / f"{prefix}_setmetrics_per_knockdown.csv.gz", index=False)
coefs.to_csv(RESULTS / "tables" / f"{prefix}_coefficients.csv", index=False)
gates.to_csv(METRICS / f"{prefix}_gates.csv.gz", index=False)
by = ["model", "condition"] + (["split"] if args.donor else []) + ["fold"]
fm = per.groupby(by)[["skill_mse", "pearson_resid"]].mean().groupby(["model", "condition"]).mean()
tab = (100 * fm.skill_mse.unstack()[CONDITIONS]).round(2).join(fm.pearson_resid.unstack()[CONDITIONS].round(3), rsuffix="_rresid")
print(f"\n{prefix}: MSE skill (%) and residual r\n{tab.reindex([m for m in MAIN + ['expert_k562', 'expert_features_litfree'] if m in tab.index]).to_string()}")
