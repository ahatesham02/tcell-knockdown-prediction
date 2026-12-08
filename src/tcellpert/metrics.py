"""Per-knockdown evaluation metrics.

Every metric is computed per test knockdown over the readout genes, skipping the
knocked-down gene itself (its own drop is trivial and would inflate scores).

pearson_all      Pearson r between predicted and true log fold change, all readout genes
pearson_topk     same, restricted to the top-k genes by |true log fold change|
pearson_resid    Pearson r after subtracting the training-set mean effect from both;
                 measures knockdown-specific signal (the mean baseline scores 0 here)
mse              mean squared error, all readout genes
skill_mse        1 - MSE / MSE of the mean baseline; > 0 means better than predicting the
                 average knockdown. Unlike pearson_resid it cannot be gamed by shrinking
                 predictions toward zero (the zero model scores < 0 here)
sign_acc_topk    fraction of top-k genes whose direction (up/down) is predicted correctly
"""
import numpy as np
import pandas as pd

METRICS = ["pearson_all", "pearson_topk", "pearson_resid", "mse", "skill_mse", "sign_acc_topk"]


def _pearson(a, b):
    """Pearson r of two 1-D arrays; 0 when either is constant."""
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denom) if denom > 1e-12 else 0.0


def evaluate(pred, true, train_mean, target_pos, top_k=20):
    """Score each row of `pred` against `true`.

    pred, true   (n_knockdowns x n_readout)
    train_mean   (n_readout,) mean effect over the training knockdowns
    target_pos   (n_knockdowns,) column of the knocked-down gene in the readout, or -1
    Returns one row of metrics per knockdown.
    """
    rows = []
    for i in range(len(true)):
        keep = np.ones(true.shape[1], dtype=bool)
        if target_pos[i] >= 0:
            keep[target_pos[i]] = False
        p, t, m = pred[i, keep], true[i, keep], train_mean[keep]
        top = np.argsort(-np.abs(t))[:top_k]
        rows.append({
            "pearson_all": _pearson(p, t),
            "pearson_topk": _pearson(p[top], t[top]),
            "pearson_resid": _pearson(p - m, t - m),
            "mse": (mse := float(np.mean((p - t) ** 2))),
            "skill_mse": 1.0 - mse / max(float(np.mean((m - t) ** 2)), 1e-12),
            "sign_acc_topk": float(np.mean(np.sign(p[top]) == np.sign(t[top]))),
        })
    return pd.DataFrame(rows)


def summarize(per_knockdown: pd.DataFrame, by=("condition", "model")):
    """Mean of each metric per fold, then mean and SD across folds."""
    fold_means = per_knockdown.groupby(list(by) + ["fold"])[METRICS].mean()
    agg = fold_means.groupby(list(by)).agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    return agg.reset_index()


def set_metrics(pred, true, train_mean, target_pos, top_n=50):
    """Metrics that compare a knockdown with the other test knockdowns (as in recent benchmarks).

    discrimination  fraction of other test knockdowns whose true effect is closer (Euclidean, on
                    deviations from the training mean) to this knockdown's prediction than its own
                    true effect is; 0 = perfect, ~0.5 = cannot tell knockdowns apart
    de_overlap      overlap of the top_n genes ranked by |predicted| and by |true| log fold change
                    (raw effects, like differentially expressed gene overlap); the mean baseline
                    already scores well here because of the shared response
    Columns of the test knockdowns' own target genes are excluded.
    """
    keep = np.ones(true.shape[1], dtype=bool)
    keep[target_pos[target_pos >= 0]] = False
    P, T = (pred - train_mean)[:, keep], (true - train_mean)[:, keep]
    d = ((P ** 2).sum(1)[:, None] + (T ** 2).sum(1)[None, :] - 2 * P @ T.T)  # ||P_i - T_j||^2
    own = np.diag(d)
    n = len(T)
    disc = ((d < own[:, None]).sum(1)) / max(n - 1, 1)
    rp, rt = np.abs(pred[:, keep]), np.abs(true[:, keep])
    tp = np.argsort(-rp, 1)[:, :top_n]
    tt = np.argsort(-rt, 1)[:, :top_n]
    overlap = np.array([len(np.intersect1d(a, b)) / top_n for a, b in zip(tp, tt)])
    return pd.DataFrame({"discrimination": disc, "de_overlap": overlap})


STANDARD = ["pearson_delta", "pearson_delta_top20", "mse_top20", "l2_top1000", "mse_all"]


def standard_metrics(pred, true, target_pos, expr_rank, top_de=20, top_expr=1000):
    """Metrics used in the published perturbation-prediction literature, on log fold changes.

    pearson_delta        Pearson r of predicted vs true change from control, all readout genes
                         (GEARS Fig. 2c, scGPT corr(delta), Ahlmann-Eltze Pearson delta)
    pearson_delta_top20  same on the 20 genes with the largest |true change| (scGPT)
    mse_top20            MSE on those 20 genes (GEARS headline metric)
    l2_top1000           L2 distance over the 1,000 most highly expressed readout genes in controls
                         (Ahlmann-Eltze 2025 main metric; the shared control cancels in log space)
    mse_all              MSE over all readout genes
    expr_rank            readout column indices sorted by control expression, highest first
    The knocked-down gene itself is excluded.
    """
    rows = []
    for i in range(len(true)):
        keep = np.ones(true.shape[1], dtype=bool)
        if target_pos[i] >= 0:
            keep[target_pos[i]] = False
        p, t = pred[i], true[i]
        idx = np.where(keep)[0]
        top = idx[np.argsort(-np.abs(t[idx]))[:top_de]]
        hi = [j for j in expr_rank if keep[j]][:top_expr]
        rows.append({
            "pearson_delta": _pearson(p[idx], t[idx]),
            "pearson_delta_top20": _pearson(p[top], t[top]),
            "mse_top20": float(np.mean((p[top] - t[top]) ** 2)),
            "l2_top1000": float(np.sqrt(np.sum((p[hi] - t[hi]) ** 2))),
            "mse_all": float(np.mean((p[idx] - t[idx]) ** 2)),
        })
    return pd.DataFrame(rows)
