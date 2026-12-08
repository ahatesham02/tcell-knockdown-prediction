"""Cross-state transfer: predict a knockdown's effect in one T cell state from its measured effect in the
other state(s); K562 and gene features are compared and offered as extra inputs.

Scenario: a gene has been screened in T cells, but not in the state of interest (e.g. measured at rest,
wanted after 48 h of activation). Tasks: every source -> target pair of the three states, and both other
states -> target (genes kept in all three). Same gene folds as everywhere else: a test gene's TARGET-state
effect is hidden; its source-state effect, K562 effect and features are inputs.

Models (each predicts the deviation from the training mean of the target state):
  src       ridge on 100 principal components of the source effect(s) (the earlier rest -> activated model)
  xstate    proposed: per-gene scaling + cross-gene map. For each readout gene j, a ridge-shrunk regression of
            its target-state deviation on its own source-state deviation(s) (one coefficient per source and
            gene: how strongly that gene's response carries over), plus a ridge map from the source effects
            (100 PCs of all measured genes and the 2,000 readout genes) fitted to what the per-gene term leaves
  k562, string, esmc, scgpt   single-feature ridge models (no T cell data of the gene)
  features  convex stack of k562 + gene features (= the best possible without T cell data)
  stack     convex stack of features and xstate, and gated: features + g (xstate - features) with a
            per-knockdown gate g = sigmoid(a . z + c) (z: source strength, reproducibility, expert sizes and
            agreement), both fitted on inner out-of-fold predictions. In the half-data modes the source descriptors
            are computed from the training donor pair only (size and number of changed genes of its effect)

Evaluation modes. The source and target states are measured in the same four donors, so in the plain
cross-validation (default) a test gene's source effect and its target effect share donor and guide noise,
and part of the apparent skill is that shared noise.
--crosshalf (main, noise-free): for each ordered pair of disjoint donor pairs (a, b), test genes are
    predicted from their source effect in pair a and scored against their target effect in pair b, so no
    prediction shares measurement noise with its target. Training uses the training genes of all six
    directions (input and output always from disjoint pairs; see run_task_aug), with expert A strengthened
    (300 source PCs, penalty chosen over genes, rank-100 projection). --noaug keeps the earlier one-direction
    training. Also writes the noise ceiling (skill of the noise-free effect) against pair-b targets.
--donor: train on pair a (source and target), score test genes against pair b.

usage: 35_cross_state.py [--crosshalf | --donor]
Writes: results/metrics/cross_state[_donor]_per_knockdown.csv.gz, results/tables/cross_state[_donor]_summary.csv
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from tcellpert.config import CONDITIONS, METRICS, N_FOLDS, PROC, RESULTS, TOP_K
from tcellpert.io import load_condition, load_donor_halves, load_folds
from tcellpert.metrics import evaluate, standard_metrics
from tcellpert.models import FeatureSource

ap = argparse.ArgumentParser()
ap.add_argument("--donor", action="store_true")
ap.add_argument("--crosshalf", action="store_true")
ap.add_argument("--nometa", action="store_true", help="gate without source metadata (four-donor scalars)")
ap.add_argument("--noaug", action="store_true", help="crosshalf: train on one direction only (earlier design)")
ap.add_argument("--only", default=None, help="run one task, e.g. Stim8hr:Rest")
args = ap.parse_args()

ALPHAS = np.logspace(0, 6, 13)
FEATS = ["k562", "string", "esmc_mid", "scgpt_ctx"]
TASKS = [(t, [s]) for t in CONDITIONS for s in CONDITIONS if s != t] + \
        [(t, [s for s in CONDITIONS if s != t]) for t in CONDITIONS]


def ridge(Xtr, R, Xte):
    """Standardize and clip features, fit RidgeCV on training rows, and predict test rows."""
    sc = StandardScaler().fit(Xtr)
    m = RidgeCV(alphas=ALPHAS).fit(np.clip(sc.transform(Xtr), -5, 5), R)
    return m.predict(np.clip(sc.transform(Xte), -5, 5))


def diag_fit(Xs, R, lam=1.0):
    """Per readout gene j: R_ij ~ sum_s b_sj (X_s,ij - mean). Returns a predictor for new source rows."""
    xm = [X.mean(0) for X in Xs]
    Xc = [X - m for X, m in zip(Xs, xm)]
    S, G = len(Xs), R.shape[1]
    M, v = np.zeros((G, S, S)), np.zeros((G, S))
    for a in range(S):
        v[:, a] = (Xc[a] * R).sum(0)
        for b in range(S):
            M[:, a, b] = (Xc[a] * Xc[b]).sum(0) + (lam if a == b else 0)
    B = np.linalg.solve(M, v[..., None])[..., 0]
    return lambda Xn: sum((X - m) * B[:, a] for a, (X, m) in enumerate(zip(Xn, xm)))


def ridge_raw(Xtr, R, Xte):
    """RidgeCV on unscaled inputs with a wider penalty grid; returns predictions for Xte."""
    return RidgeCV(alphas=np.logspace(-1, 6, 15)).fit(Xtr, R).predict(Xte)


def _svd_fit(Z, R):
    """Center Z and R and take the thin SVD of Z.

    Returns:
        (Z mean, R mean, singular values, Vt, U^T (R - R mean)), enough to solve ridge for any penalty.
    """
    zm, rm = Z.mean(0), R.mean(0)
    U, s, Vt = np.linalg.svd(Z - zm, full_matrices=False)
    return zm, rm, s, Vt, U.T @ (R - rm)


def gridge(Z, R, Zte, groups, alphas=np.logspace(-1, 6, 15), k=5):
    """Ridge whose penalty is chosen by cross-validation over genes (groups), not rows: in the augmented
    training set each gene appears once per donor-pair direction, so leave-one-row-out would leak."""
    ug = np.unique(groups)
    fold_of_g = dict(zip(ug, np.random.RandomState(0).permutation(len(ug)) % k))
    f = np.array([fold_of_g[g] for g in groups])
    err = np.zeros(len(alphas))
    for j in range(k):
        zm, rm, s, Vt, UR = _svd_fit(Z[f != j], R[f != j])
        Zv = (Z[f == j] - zm) @ Vt.T
        for i, a in enumerate(alphas):
            err[i] += ((Zv @ ((s / (s ** 2 + a))[:, None] * UR) + rm - R[f == j]) ** 2).sum()
    a = alphas[err.argmin()]
    zm, rm, s, Vt, UR = _svd_fit(Z, R)
    return ((Zte - zm) @ Vt.T) @ ((s / (s ** 2 + a))[:, None] * UR) + rm


def convex(P, R, names):
    """Non-negative weights on stacked predictions, normalized to sum to one."""
    A = np.stack([P[n].ravel() for n in names], 1)
    w, _ = nnls(A, R.ravel())
    return w / w.sum() if w.sum() > 0 else np.ones(len(names)) / len(names)


def fit_gate(Z, S, F, R, wts, lam=1e-3):
    """Per-knockdown gate g = sigmoid(Z a + c) minimizing sum_i w_i ||R_i - F_i - g_i (S_i - F_i)||^2."""
    D, E = S - F, R - F
    dd, de = (D * D).sum(1), (D * E).sum(1)          # ||D_i||^2 and <D_i, E_i>
    n = len(Z)

    def f(theta):
        """Weighted gate loss plus L2 penalty on a, and its gradient with respect to theta = (a, c)."""
        a, c = theta[:-1], theta[-1]
        g = 1 / (1 + np.exp(-(Z @ a + c)))
        loss = (wts * (g * g * dd - 2 * g * de)).sum() / n + lam * (a @ a)
        dg = wts * (2 * g * dd - 2 * de) * g * (1 - g) / n
        return loss, np.r_[Z.T @ dg + 2 * lam * a, dg.sum()]

    th = minimize(f, np.zeros(Z.shape[1] + 1), jac=True, method="L-BFGS-B").x
    return th


def gate_inputs(srcmeta, S, F):
    """Standardization happens outside; columns describe the source measurement and the experts."""
    ns = np.linalg.norm(S, axis=1) + 1e-6
    nf = np.linalg.norm(F, axis=1) + 1e-6
    cos = (S * F).sum(1) / (ns * nf)
    return np.c_[srcmeta, np.log(ns), np.log(nf), cos]


def run_task(target, sources, Y, Ysrc_full, Ysrc, perts, tpos, Yeval, srcmeta, feats, folds, split=""):
    """Same-donor evaluation of one transfer task over the gene folds.

    Base experts (source PCA ridge "src", cross-state expert A "xstate", one ridge per gene
    feature) give inner out-of-fold predictions, which fit the convex stacking weights and the
    gate between expert A and the feature stack.

    Args:
        target, sources: target state and list of source states.
        Y: training targets (readout genes), one row per knockdown.
        Ysrc_full, Ysrc: per source state, effects on all genes and on readout genes.
        perts: knockdown table aligned to the rows.
        tpos: readout column of each knockdown's target gene (-1 if none).
        Yeval: targets used for scoring (differs from Y in donor mode).
        srcmeta: gate descriptors of the source measurement.
        feats: feature name -> (feature matrix, has-feature mask).
        folds: gene fold of each row.
        split: label stored in the output.

    Returns:
        Per-knockdown metrics for every model and fold.
    """
    rec = []
    for k in range(N_FOLDS):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        mu = Y[tr].mean(0)
        R = Y[tr] - mu

        def bases(itr, ite):
            """Fit all base experts on rows itr and predict rows ite.

            Returns:
                Dict of name -> prediction, as a deviation from the training mean.
            """
            out = {}
            Zs_tr, Zs_te = [], []
            for X in Ysrc_full:
                p = PCA(n_components=min(100, len(itr) - 1), random_state=0).fit(X[itr])
                Zs_tr.append(p.transform(X[itr]))
                Zs_te.append(p.transform(X[ite]))
            Ri = Y[itr] - Y[itr].mean(0)
            out["src"] = ridge(np.hstack(Zs_tr), Ri, np.hstack(Zs_te))
            f = diag_fit([X[itr] for X in Ysrc], Ri)
            d_tr, d_te = f([X[itr] for X in Ysrc]), f([X[ite] for X in Ysrc])
            Xa_tr = np.hstack(Zs_tr + [X[itr] for X in Ysrc])
            Xa_te = np.hstack(Zs_te + [X[ite] for X in Ysrc])
            out["xstate"] = d_te + ridge_raw(Xa_tr, Ri - d_tr, Xa_te)
            for name, (X, has) in feats.items():
                pr = np.zeros((len(ite), Y.shape[1]))
                h_tr, h_te = has[itr], has[ite]
                if h_tr.sum() > 20 and h_te.any():
                    pr[h_te] = ridge(X[itr][h_tr], (Y[itr] - Y[itr].mean(0))[h_tr], X[ite][h_te])
                out[name] = pr
            return out

        # inner out-of-fold predictions of the training genes
        inner = np.arange(len(tr)) % 5
        oof = None
        for j in range(5):
            a, b = tr[inner != j], tr[inner == j]
            bj = bases(a, b)
            if oof is None:
                oof = {n: np.zeros((len(tr), Y.shape[1])) for n in bj}
            for n, v in bj.items():
                oof[n][inner == j] = v
        test = bases(tr, te)
        names = list(test)
        fnames = [n for n in names if n not in ("src", "xstate")]
        wf, wa = convex(oof, R, fnames), convex(oof, R, fnames + ["xstate"])
        Ftr = sum(w * oof[n] for w, n in zip(wf, fnames))
        Fte = sum(w * test[n] for w, n in zip(wf, fnames))
        Ztr, Zte = gate_inputs(srcmeta[tr], oof["xstate"], Ftr), gate_inputs(srcmeta[te], test["xstate"], Fte)
        sc = StandardScaler().fit(Ztr)
        Ztr, Zte = np.clip(sc.transform(Ztr), -5, 5), np.clip(sc.transform(Zte), -5, 5)
        th = fit_gate(Ztr, oof["xstate"], Ftr, R, np.ones(len(tr)))
        g = 1 / (1 + np.exp(-(Zte @ th[:-1] + th[-1])))
        preds = {"mean": np.zeros_like(Fte), "src": test["src"], "xstate": test["xstate"], "k562": test["k562"],
                 "string": test["string"], "esmc": test["esmc_mid"], "scgpt": test["scgpt_ctx"], "features": Fte,
                 "stack": sum(w * test[n] for w, n in zip(wa, fnames + ["xstate"])),
                 "gated": Fte + g[:, None] * (test["xstate"] - Fte)}
        for name, pr in preds.items():
            m = evaluate(mu + pr, Yeval[te], mu, tpos[te], TOP_K)
            st = standard_metrics(mu + pr, Yeval[te], tpos[te], np.arange(Y.shape[1]))[
                ["pearson_delta", "pearson_delta_top20", "mse_top20"]]
            m = pd.concat([m, st], axis=1)
            m.insert(0, "knockdown", perts["index"].to_numpy()[te])
            m.insert(0, "gate", g if name == "gated" else np.nan)
            m.insert(0, "fold", k)
            m.insert(0, "split", split)
            m.insert(0, "model", name)
            m.insert(0, "source", "+".join(sources))
            m.insert(0, "target", target)
            rec.append(m)
    return pd.concat(rec, ignore_index=True)


def pair_meta(Xs):
    """Gate descriptors of a source measurement from one donor pair: size and number of changed genes."""
    return np.stack([np.log(np.linalg.norm(X[:, readout], axis=1) + 1e-6) for X in Xs] +
                    [np.log((np.abs(X[:, readout]) > 0.5).sum(1) + 1) for X in Xs], 1)


def run_task_aug(target, sources, XS, YT, perts, tpos, feats, folds, dirs, npc=300, rank=100):
    """Cross-half evaluation with all disjoint-pair directions used for training.

    XS[h]: list (one per source state) of source effects measured in donor pair h (all genes);
    YT[h]: target effects in pair h (readout genes). For a direction (a, b) the test genes are predicted
    from XS[a] and scored against YT[b]. Training rows are (XS[c], YT[d]) of the TRAINING genes for every
    direction (c, d) with c and d disjoint, so each row's input and output share no donors; test genes are
    never used. The training set is the same for all directions, so models are fitted once per fold.
    Expert A: per-gene carry-over + ridge on [npc source PCs, readout genes] (penalty chosen over genes),
    then projected onto the top `rank` principal directions of the training target effects.
    """
    S, G, nd = len(sources), YT[dirs[0][1]].shape[1], len(dirs)
    rec = []

    def bases(itr, ite):
        """Fit experts once on the stacked training directions of genes itr and predict genes ite.

        Returns:
            Dict mapping each direction (a, b) to name -> prediction, expressed as a deviation
            from the pair-b training mean.
        """
        Xtr = [np.vstack([XS[c][s][itr] for c, _ in dirs]) for s in range(S)]
        Ytr = np.vstack([YT[d][itr] for _, d in dirs])
        grp, m = np.tile(itr, nd), Ytr.mean(0)
        Rt = Ytr - m
        Xte = [np.vstack([XS[a][s][ite] for a, _ in dirs]) for s in range(S)]   # all directions' test rows
        pcs = [PCA(n_components=min(npc, len(itr) - 1), random_state=0).fit(X) for X in Xtr]
        P_tr = np.hstack([p.transform(X) for p, X in zip(pcs, Xtr)])
        P_te = np.hstack([p.transform(X) for p, X in zip(pcs, Xte)])
        f = diag_fit([X[:, readout] for X in Xtr], Rt)
        d_tr, d_te = f([X[:, readout] for X in Xtr]), f([X[:, readout] for X in Xte])
        Z_tr = np.hstack([P_tr] + [X[:, readout] for X in Xtr])
        Z_te = np.hstack([P_te] + [X[:, readout] for X in Xte])
        V = PCA(n_components=min(rank, len(itr) - 1), random_state=0).fit(Rt).components_
        xs = d_te + gridge(Z_tr, Rt - d_tr, Z_te, grp)
        allp = {"xstate": (xs @ V.T) @ V,
                "src": gridge(np.hstack([p.transform(X)[:, :100] for p, X in zip(pcs, Xtr)]), Rt,
                              np.hstack([p.transform(X)[:, :100] for p, X in zip(pcs, Xte)]), grp)}
        out = {}
        for j, (a, b) in enumerate(dirs):
            off = m - YT[b][itr].mean(0)        # express as deviation from the pair-b training mean
            out[(a, b)] = {n: v[j * len(ite):(j + 1) * len(ite)] + off for n, v in allp.items()}
        # feature models: the stacked training set repeats each gene once per pair, i.e. its mean target
        Ybar = sum(YT[h][itr] for h in YT) / len(YT)
        mb = Ybar.mean(0)
        for name, (X, has) in feats.items():
            pr = np.zeros((len(ite), G))
            h_tr, h_te = has[itr], has[ite]
            if h_tr.sum() > 20 and h_te.any():
                pr[h_te] = ridge(X[itr][h_tr], (Ybar - mb)[h_tr], X[ite][h_te])
            for a, b in dirs:
                out[(a, b)][name] = pr + mb - YT[b][itr].mean(0)
        return out

    for k in range(N_FOLDS):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        inner = np.arange(len(tr)) % 5
        oof = {}
        for j in range(5):
            bj = bases(tr[inner != j], tr[inner == j])
            for dkey, preds in bj.items():
                for n, v in preds.items():
                    oof.setdefault(dkey, {}).setdefault(n, np.zeros((len(tr), G)))[inner == j] = v
        test = bases(tr, te)
        names = list(test[dirs[0]])
        fnames = [n for n in names if n not in ("src", "xstate")]
        # stacking weights and gate: inner out-of-fold rows of all directions together
        O = {n: np.vstack([oof[d][n] for d in dirs]) for n in names}
        R = np.vstack([YT[b][tr] - YT[b][tr].mean(0) for _, b in dirs])
        Mtr = np.vstack([pair_meta([X[tr] for X in XS[a]]) for a, _ in dirs])
        wf, wa = convex(O, R, fnames), convex(O, R, fnames + ["xstate"])
        Ftr = sum(w * O[n] for w, n in zip(wf, fnames))
        Ztr = gate_inputs(Mtr, O["xstate"], Ftr)
        sc = StandardScaler().fit(Ztr)
        th = fit_gate(np.clip(sc.transform(Ztr), -5, 5), O["xstate"], Ftr, R, np.ones(len(R)))
        for a, b in dirs:
            T = test[(a, b)]
            mu = YT[b][tr].mean(0)
            Fte = sum(w * T[n] for w, n in zip(wf, fnames))
            Zte = np.clip(sc.transform(gate_inputs(pair_meta([X[te] for X in XS[a]]), T["xstate"], Fte)), -5, 5)
            g = 1 / (1 + np.exp(-(Zte @ th[:-1] + th[-1])))
            # ablation: the earlier expert A trained on this direction only (source a -> target b)
            Xa, Yb = [X[tr] for X in XS[a]], YT[b][tr] - mu
            p1 = [PCA(n_components=100, random_state=0).fit(X) for X in Xa]
            f1 = diag_fit([X[:, readout] for X in Xa], Yb)
            d1tr, d1te = f1([X[:, readout] for X in Xa]), f1([X[te][:, readout] for X in XS[a]])
            Z1tr = np.hstack([p.transform(X) for p, X in zip(p1, Xa)] + [X[:, readout] for X in Xa])
            Z1te = np.hstack([p.transform(X[te]) for p, X in zip(p1, XS[a])] + [X[te][:, readout] for X in XS[a]])
            preds = {"mean": np.zeros_like(Fte), "src": T["src"], "xstate": T["xstate"],
                     "xstate_1pair": d1te + ridge_raw(Z1tr, Yb - d1tr, Z1te), "k562": T["k562"],
                     "string": T["string"], "esmc": T["esmc_mid"], "scgpt": T["scgpt_ctx"], "features": Fte,
                     "stack": sum(w * T[n] for w, n in zip(wa, fnames + ["xstate"])),
                     "gated": Fte + g[:, None] * (T["xstate"] - Fte)}
            for name, pr in preds.items():
                mm = evaluate(mu + pr, YT[b][te], mu, tpos[te], TOP_K)
                st = standard_metrics(mu + pr, YT[b][te], tpos[te], np.arange(G))[
                    ["pearson_delta", "pearson_delta_top20", "mse_top20"]]
                mm = pd.concat([mm, st], axis=1)
                mm.insert(0, "knockdown", perts["index"].to_numpy()[te])
                mm.insert(0, "gate", g if name == "gated" else np.nan)
                mm.insert(0, "fold", k)
                mm.insert(0, "split", f"{a}->{b}")
                mm.insert(0, "model", name)
                mm.insert(0, "source", "+".join(sources))
                mm.insert(0, "target", target)
                rec.append(mm)
    return pd.concat(rec, ignore_index=True)


# Load conditions and, for the donor modes, the disjoint donor splits
fold_of = load_folds()
D = {c: load_condition(c) for c in CONDITIONS}
pos = {c: pd.Series(range(len(D[c].perts)), index=D[c].perts.target_contrast) for c in CONDITIONS}
readout = pd.read_csv(PROC / "readout_genes.csv")["col"].to_numpy()
HALVES = args.donor or args.crosshalf
ceil_rows = []
if HALVES:
    H = load_donor_halves()
    donors = sorted({d for p in H for d in p.split("_")})
    splits = []
    for p in H:
        q = "_".join(sorted(set(donors) - set(p.split("_"))))
        if q in H and (q, p) not in splits:
            splits.append((p, q))
    directions = [(a, b) for a, b in splits] + [(b, a) for a, b in splits]

# Run every transfer task
results = []
for target, sources in TASKS:
    if args.only and args.only != f"{target}:{'+'.join(sources)}":
        continue
    t0 = time.time()
    common = set(D[target].perts.target_contrast)
    for s_ in sources:
        common &= set(D[s_].perts.target_contrast)
    common = np.array(sorted(common))
    it = pos[target].loc[common].to_numpy()
    isrc = [pos[s_].loc[common].to_numpy() for s_ in sources]
    perts = D[target].perts.iloc[it].reset_index(drop=True)
    tpos = D[target].target_readout_pos()[it]
    folds = perts.target_contrast.map(fold_of).to_numpy()
    # Gate descriptors of the source measurement (four-donor scalars)
    meta = []
    for s_, ii in zip(sources, isrc):
        sp = D[s_].perts.iloc[ii]
        rel = sp.donor_correlation_all_mean.to_numpy()
        meta += [np.log10(sp.n_downstream.to_numpy()), np.nan_to_num(rel, nan=np.nanmedian(rel)), np.isnan(rel)]
    srcmeta = np.stack(meta, 1).astype(float)
    if args.nometa:
        srcmeta = srcmeta[:, :0]
    feats = {f: FeatureSource(f, target).transform(perts) for f in FEATS}
    if args.crosshalf and not args.noaug:
        idx_t = perts["index"].to_numpy()
        src_idx = [D[s_].perts["index"].to_numpy()[ii] for s_, ii in zip(sources, isrc)]
        ok = np.ones(len(idx_t), bool)      # knockdowns measured in every donor pair, target and sources
        for h in H:
            ok &= np.isin(idx_t, H[h].index)
            for si in src_idx:
                ok &= np.isin(si, H[h].index)
        sel = np.where(ok)[0]
        XS = {h: [H[h].loc[si[sel]].to_numpy() for si in src_idx] for h in H}
        YT = {h: H[h].loc[idx_t[sel]].to_numpy()[:, readout] for h in H}
        tp = tpos[sel]
        mk = np.ones_like(YT[directions[0][1]], bool)
        mk[np.where(tp >= 0)[0], tp[tp >= 0]] = False
        for a, b in directions:   # noise ceiling against pair-b targets: noise var of one half
            noise = ((YT[a] - YT[b]) ** 2 * mk).sum(1) / mk.sum(1) / 2
            base = ((YT[b] - YT[b].mean(0)) ** 2 * mk).sum(1) / mk.sum(1)
            ceil_rows.append(pd.DataFrame({"target": target, "source": "+".join(sources), "split": f"{a}->{b}",
                                           "knockdown": idx_t[sel], "ceiling": 1 - noise / base}))
        out = run_task_aug(target, sources, XS, YT, perts.iloc[sel].reset_index(drop=True), tp,
                           {f: (X[sel], h[sel]) for f, (X, h) in feats.items()}, folds[sel], directions)
        common = sel
    elif not HALVES:
        out = run_task(target, sources, D[target].Y[it], [D[s_].Y_full[ii] for s_, ii in zip(sources, isrc)],
                       [D[s_].Y[ii] for s_, ii in zip(sources, isrc)], perts, tpos, D[target].Y[it], srcmeta, feats, folds)
    else:
        parts = []
        for trh, teh in directions:
            ok = np.isin(perts["index"].to_numpy(), H[trh].index) & np.isin(perts["index"].to_numpy(), H[teh].index)
            src_idx = [D[s_].perts["index"].to_numpy()[ii] for s_, ii in zip(sources, isrc)]
            for si in src_idx:
                ok &= np.isin(si, H[trh].index)
            sel = np.where(ok)[0]
            kd = perts["index"].to_numpy()[sel]
            Yev = H[teh].loc[kd].to_numpy()[:, readout]
            Ytr = Yev if args.crosshalf else H[trh].loc[kd].to_numpy()[:, readout]
            Xs = [H[trh].loc[si[sel]].to_numpy() for si in src_idx]
            if args.crosshalf:   # noise ceiling against pair-b targets: noise var of one half
                Ya = H[trh].loc[kd].to_numpy()[:, readout]
                tp = tpos[sel]
                mk = np.ones_like(Yev, bool)
                mk[np.where(tp >= 0)[0], tp[tp >= 0]] = False
                noise = ((Ya - Yev) ** 2 * mk).sum(1) / mk.sum(1) / 2
                base = ((Yev - Yev.mean(0)) ** 2 * mk).sum(1) / mk.sum(1)
                ceil_rows.append(pd.DataFrame({"target": target, "source": "+".join(sources), "split": f"{trh}->{teh}",
                                               "knockdown": kd, "ceiling": 1 - noise / base}))
            fsel = {f: (X[sel], h[sel]) for f, (X, h) in feats.items()}
            # gate inputs from pair a only: four-donor scalars (strength, donor agreement) partly describe
            # pair b, so they would tell the gate whether pair b resembles pair a
            sm = np.stack([np.log(np.linalg.norm(X[:, readout], axis=1) + 1e-6) for X in Xs] +
                          [np.log((np.abs(X[:, readout]) > 0.5).sum(1) + 1) for X in Xs], 1)
            parts.append(run_task(target, sources, Ytr, Xs, [X[:, readout] for X in Xs], perts.iloc[sel].reset_index(drop=True), tpos[sel], Yev,
                                  sm, fsel, folds[sel], split=f"{trh}->{teh}"))
        out = pd.concat(parts, ignore_index=True)
    results.append(out)
    s = out.groupby("model").skill_mse.mean() * 100
    print(f"{'+'.join(sources):>16} -> {target:9s} n={len(common):4d} ({time.time() - t0:.0f}s)  " +
          "  ".join(f"{m} {s[m]:+.1f}" for m in ["features", "src", "xstate", "stack", "gated"]), flush=True)

# Combine tasks, then write metrics, noise ceiling and summary
per = pd.concat(results, ignore_index=True)
tag = "_donor" if args.donor else ("_crosshalf" if args.crosshalf else "")
if args.noaug:
    tag += "_1pair"
if args.nometa or args.only:
    tag += "_check"
if ceil_rows:
    cz = pd.concat(ceil_rows, ignore_index=True)
    cz.to_csv(METRICS / "cross_state_crosshalf_ceiling.csv.gz", index=False)
    print("noise ceiling vs pair-b targets (mean %):",
          (100 * cz.groupby(["source", "target"]).ceiling.mean()).round(1).to_dict())
per.to_csv(METRICS / f"cross_state{tag}_per_knockdown.csv.gz", index=False)
cols = ["skill_mse", "pearson_all", "pearson_resid", "pearson_delta_top20", "mse_top20"]
by = ["target", "source", "model"] + (["split"] if HALVES else []) + ["fold"]
summ = per.groupby(by)[cols].mean().groupby(["target", "source", "model"]).mean().reset_index()
summ["skill_mse"] *= 100
summ.to_csv(RESULTS / "tables" / f"cross_state{tag}_summary.csv", index=False)
pd.set_option("display.width", 220)
print(summ.pivot_table(index=["source", "target"], columns="model", values="skill_mse").round(1).to_string())
