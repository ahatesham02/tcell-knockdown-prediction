"""Joint training on K562 and T cell knockdowns, with shared and cell-type-specific parts.

After large perturbation models (Miladinovic et al. 2025), which condition on perturbation, readout
and context separately, and the "frustratingly easy" domain-adaptation trick (Daume 2007): every
knockdown is described by gene features f (e.g. STRING, ESM C), and the effect on measured gene j is
  T cell:  y_j = f . (w_shared_j + w_T_j)
  K562:    y_j = f . (w_shared_j + w_K_j)
fitted by one ridge regression on augmented features [f, s f, 0] (T rows) and [f, 0, s f] (K562 rows).
The penalty pulls everything into the shared part unless the cell types really differ, so w_T - w_K is
where rewiring is learned; s sets how cheap the cell-type-specific parts are.

  rows      T cell training knockdowns of one condition (deviation from the training mean) plus all
            K562 genome-wide knockdowns whose target has features. A test gene's K562 measurement is
            allowed (we already use it as a feature), so K562 rows are never held out.
  targets   measured genes expressed in K562 use both cell types; each K562 column is centred and scaled
            to the T cell column's spread. The other measured genes use T cell rows only.
  features  reduced to 128 principal components (fitted on all rows) for speed.
  tuning    ridge penalty and s chosen on 20% of the T cell training genes held out (grid 7 x 3).
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .config import PROC
from .models import FeatureSource

ALPHAS = np.logspace(1, 5, 7)
SCALES = (0.5, 1.0, 2.0)
N_PCA = 128
_K562 = {}


def k562_targets(readout_ids):
    """K562 effects on the readout genes expressed in K562 (targets x those genes), cached."""
    key = tuple(readout_ids)
    if key not in _K562:
        from .celllines import MIN_EXPR, load_effects
        eff, ctrl = load_effects("k562")
        expressed = set(ctrl.index[(ctrl >= MIN_EXPR).to_numpy()])
        cols = np.array([g in expressed and g in eff.columns for g in readout_ids])
        _K562[key] = (eff[np.asarray(readout_ids)[cols]].astype(np.float32), cols)
    return _K562[key]


def _solve_all(Z, Y, alphas):
    """Ridge coefficients for all alphas from one eigendecomposition of Z'Z (float64; Z has few columns).

    More stable than an SVD of Z, which failed to converge in float32 because of the all-zero blocks."""
    Z, Y = Z.astype(np.float64), Y.astype(np.float64)
    lam, V = np.linalg.eigh(Z.T @ Z)
    lam = np.clip(lam, 0, None)  # remove tiny negative eigenvalues from round-off
    # W = V diag(1 / (lam + a)) V' Z'Y for each alpha a
    VtZtY = V.T @ (Z.T @ Y)
    return [(V @ (VtZtY / (lam + a)[:, None])).astype(np.float32) for a in alphas]


class JointRidge:
    """Base model with the FeatureModel interface: fit(ConditionData), predict(perts) -> full prediction."""

    def __init__(self, spec, cond, seed=0):
        """Store the feature spec, condition name and the seed for the validation split."""
        self.spec, self.cond, self.seed = spec, cond, seed

    def _augment(self, X, ctx, s):
        """Augmented features [X, s X, 0] for T cell rows (ctx 0) and [X, 0, s X] for K562 rows (ctx 1).

        Args:
            X: (n, d) features.
            ctx: (n,) cell type per row, 0 = T cell, 1 = K562.
            s: scale of the cell-type-specific blocks.
        Returns:
            (n, 3 d) float32 array.
        """
        Z = np.zeros((len(X), 3 * X.shape[1]), dtype=np.float32)
        d = X.shape[1]
        Z[:, :d] = X
        Z[ctx == 0, d:2 * d] = s * X[ctx == 0]
        Z[ctx == 1, 2 * d:] = s * X[ctx == 1]
        return Z

    def fit(self, train):
        """Fit features, PCA and the joint ridge on T cell training rows plus K562 rows, tuning alpha and s."""
        self.mean = train.Y.mean(0)
        R = (train.Y - self.mean).astype(np.float32)
        genes = pd.read_csv(PROC / "genes.csv")
        rid = genes.gene_id.to_numpy()[train.readout]
        K, kcols = k562_targets(tuple(rid))
        self.src = FeatureSource(self.spec, self.cond).fit(train)
        Xt, has_t = self.src.transform(train.perts)
        Xk, has_k = self.src.transform(pd.DataFrame({"target_contrast": K.index.to_numpy()}))
        Xt, Rt = Xt[has_t], R[has_t]
        Kt = K.to_numpy()[has_k]
        Kt = (Kt - Kt.mean(0)) / (Kt.std(0) + 1e-6) * Rt[:, kcols].std(0)  # K562 columns on the T cell scale
        Xk = Xk[has_k]
        self.scaler = StandardScaler().fit(np.vstack([Xt, Xk]))
        A = np.clip(self.scaler.transform(np.vstack([Xt, Xk])), -5, 5)
        k = min(N_PCA, A.shape[1])
        self.pca = PCA(n_components=k, random_state=0).fit(A) if k < A.shape[1] else None
        P = self.pca.transform(A) if self.pca else A
        Pt, Pk = P[:len(Xt)], P[len(Xt):]
        self.kcols = kcols
        # tune alpha and s on held-out T cell training genes
        rng = np.random.default_rng(self.seed)
        g = train.perts.target_contrast.to_numpy()[has_t]
        ug = np.unique(g)
        val = np.isin(g, rng.choice(ug, size=max(1, len(ug) // 5), replace=False))
        best = (np.inf, None)
        for s in SCALES:
            Wj = self._fit_weights(Pt[~val], Rt[~val], Pk, Kt, s, ALPHAS)
            Zv = self._augment(Pt[val], np.zeros(val.sum(), int), s)
            for a, W in zip(ALPHAS, Wj):
                err = float(np.mean((Zv @ W - Rt[val]) ** 2))
                if err < best[0]:
                    best = (err, (a, s))
        self.alpha, self.s = best[1]
        self.W = self._fit_weights(Pt, Rt, Pk, Kt, self.s, [self.alpha])[0]
        # rewiring summary: size of the T-specific vs K562-specific parts relative to the shared part
        d = Pt.shape[1]
        self.part_norms = {n: float(np.linalg.norm(self.W[i * d:(i + 1) * d])) for i, n in enumerate(["shared", "t_cell", "k562"])}
        return self

    def _fit_weights(self, Pt, Rt, Pk, Kt, s, alphas):
        """Weights for every alpha: columns expressed in K562 from both cell types, others from T cells only."""
        Zt = self._augment(Pt, np.zeros(len(Pt), int), s)
        Zk = self._augment(Pk, np.ones(len(Pk), int), s)
        out = [np.zeros((Zt.shape[1], Rt.shape[1]), dtype=np.float32) for _ in alphas]
        Wb = _solve_all(np.vstack([Zt, Zk]), np.vstack([Rt[:, self.kcols], Kt]), alphas)
        Wt = _solve_all(Zt, Rt[:, ~self.kcols], alphas)
        for o, wb, wt in zip(out, Wb, Wt):
            o[:, self.kcols] = wb
            o[:, ~self.kcols] = wt
        return out

    def predict(self, perts):
        """Full prediction (training mean plus T cell part) per knockdown; the mean where features are missing."""
        X, has = self.src.transform(perts)
        out = np.tile(self.mean, (len(perts), 1)).astype(np.float32)
        if has.any():
            A = np.clip(self.scaler.transform(X[has]), -5, 5)
            P = self.pca.transform(A) if self.pca else A
            out[has] += self._augment(P, np.zeros(has.sum(), int), self.s) @ self.W
        return out
