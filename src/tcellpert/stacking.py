"""One outer fold of the stacked multi-condition model (shared by scripts 20 and 22).

Base models predict the deviation from each condition's training mean; stacks combine them
with non-negative weights fitted on inner 5-fold (gene-grouped) out-of-fold predictions.
"""
import numpy as np
import pandas as pd

from .models import FeatureModel
from .pooled import PooledData, PooledMLP, PooledRidge, stack_weights

PER_COND = ["esmc_mid", "string", "scgpt_ctx", "string_no_literature", "pca"]
POOLED = ["esmc_mid", "string", "scgpt_ctx", "string_no_literature"]
MLP_SPEC = "esmc_mid+scgpt_ctx+string_no_literature"
LITERATURE = {"cond:string", "pool:string"}
GNN_CFG = dict(out_pca=64, hidden=128, dropout=0.5, wd=1e-2, mask_frac=0.5, lr=3e-3, patience=80, n_seeds=3)


def fit_bases(datas, train_idx, use_mlp=True, use_gnn=False, extra=()):
    """extra: additional feature specs (e.g. 'k562') added as per-condition and pooled ridge bases."""
    conds = list(datas)
    bases = {}
    for spec in PER_COND + list(extra):
        if spec.startswith("joint:"):  # joint K562 + T cell model (tcellpert.joint), per condition only
            from .joint import JointRidge
            ms = {c: JointRidge(spec[6:], c).fit(datas[c].subset(train_idx[c])) for c in conds}
        else:
            ms = {c: FeatureModel(spec, c).fit(datas[c].subset(train_idx[c])) for c in conds}
        bases[f"cond:{spec}"] = (lambda c, p, ms=ms: ms[c].predict(p) - ms[c].mean)
    for spec in POOLED + [e for e in extra if not e.startswith("joint:")]:
        bases[f"pool:{spec}"] = PooledRidge().fit(PooledData(datas, spec, train_idx)).predict
    if use_mlp:
        bases["pool_mlp:litfree"] = PooledMLP().fit(PooledData(datas, MLP_SPEC, train_idx)).predict
    if use_gnn:
        from .gnn import GNNModel
        bases["gnn:litfree"] = GNNModel(**GNN_CFG).fit({c: datas[c].subset(train_idx[c]) for c in conds}).predict
    return bases


def base_predictions(datas, tr, te, seed=0, use_mlp=True, use_gnn=False, extra=()):
    """Inner out-of-fold predictions of the training genes and test predictions of every base model.

    Returns names, {cond: (order, R, {name: oof pred})}, {cond: {name: test pred}}, where `order` lists
    the training rows in the order of the stacked out-of-fold rows and R their deviation from the mean.
    """
    conds = list(datas)
    train_genes = np.unique(np.concatenate([datas[c].perts.target_contrast.to_numpy()[tr[c]] for c in conds]))
    rng = np.random.default_rng(100 + seed)
    inner_of = pd.Series(rng.permutation(len(train_genes)) % 5, index=train_genes)
    oof = {c: {} for c in conds}
    for j in range(5):
        lab = {c: inner_of.loc[datas[c].perts.target_contrast.to_numpy()[tr[c]]].to_numpy() for c in conds}
        itr = {c: tr[c][lab[c] != j] for c in conds}
        iva = {c: tr[c][lab[c] == j] for c in conds}
        bases = fit_bases(datas, itr, use_mlp, use_gnn, extra)
        for c in conds:
            pv = datas[c].perts.iloc[iva[c]]
            for name, f in bases.items():
                oof[c].setdefault(name, {})[j] = (iva[c], f(c, pv))
    bases = fit_bases(datas, tr, use_mlp, use_gnn, extra)
    names = list(bases)
    inner, test = {}, {}
    for c in conds:
        d = datas[c]
        order = np.concatenate([oof[c][names[0]][j][0] for j in range(5)])
        R = d.Y[order] - d.Y[tr[c]].mean(0)
        inner[c] = (order, R, {n: np.vstack([oof[c][n][j][1] for j in range(5)]) for n in names})
        test[c] = {n: bases[n](c, d.perts.iloc[te[c]]) for n in names}
    return names, inner, test


def stack_fold(datas, tr, te, seed=0, use_mlp=True, use_gnn=False, extra=()):
    """Run one outer fold.

    datas      {cond: ConditionData} used for training (features and training targets)
    tr, te     {cond: row indices} of training and test knockdowns
    Returns {cond: {model_name: predicted deviation for te rows}}, {cond: {stack: weights}}.
    """
    names, inner, test = base_predictions(datas, tr, te, seed, use_mlp, use_gnn, extra)
    out, weights = {}, {}
    for c in datas:
        _, R, P = inner[c]
        test_pred = test[c]
        preds = dict(test_pred)
        weights[c] = {}
        for sname, members in {"stack_all": names, "stack_litfree": [n for n in names if n not in LITERATURE]}.items():
            w = stack_weights([P[n] for n in members], R)
            preds[sname] = sum(wi * test_pred[n] for wi, n in zip(w, members))
            wc = w / w.sum() if w.sum() > 0 else w
            preds[sname + "_convex"] = sum(wi * test_pred[n] for wi, n in zip(wc, members))
            weights[c][sname] = dict(zip(members, w))
        preds["mean"] = np.zeros((len(te[c]), datas[c].Y.shape[1]), dtype=np.float32)
        out[c] = preds
    return out, weights
