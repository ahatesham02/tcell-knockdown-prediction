"""Multi-condition models: learn the feature -> effect map from all three T cell states at once.

Knockdown effects are largely shared across states (noise-corrected median r = 0.60), yet the
week-1/2 models learn each state from ~1,250 knockdowns. Here every model is fitted on the
training knockdowns of all states (about 3x the data), each state keeping its own mean, and
predicts the deviation from that state's mean. Folds are by gene, so a test gene is absent
from training in every state.

  PooledRidge     ridge on [gene features] for rows from all states; optional per-row
                  reliability weights (noisier knockdowns count less). The penalty is chosen by
                  5-fold CV grouped by gene: the same gene appears in up to three states with
                  identical features, so leave-one-row-out CV (RidgeCV's default) leaks and
                  picks far too weak a penalty
  stack_weights   non-negative weights combining several base models, fitted on inner-CV
                  (out-of-fold) predictions of the training genes
  PooledMLP       multi-task MLP: [PCA-reduced gene features, state one-hot] -> 2,000-gene
                  deviation, shared hidden layers, ensemble of seeds, early stopping
"""
import numpy as np
import torch
from scipy.optimize import nnls
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from torch import nn

from .config import SKILL_POWER, SKILL_WEIGHTS
from .models import FeatureSource

ALPHAS = np.logspace(0, 6, 13)


def skill_weights(R, tpos, q=0.05):
    """Per-knockdown weight 1 / (mean squared deviation from the mean over the readout genes, target excluded),
    floored at the q-quantile, so a weighted squared error equals the per-knockdown MSE skill loss."""
    # mask out each knockdown's own target gene among the readout genes
    M = np.ones(R.shape, dtype=bool)
    ok = tpos >= 0
    M[np.where(ok)[0], tpos[ok]] = False
    base = (np.where(M, R, 0.0) ** 2).sum(1) / M.sum(1)
    return (1.0 / np.maximum(base, np.quantile(base, q))) ** SKILL_POWER


class PooledData:
    """Rows of all conditions for one fold: features, residual targets, condition labels."""

    def __init__(self, datas, spec, idx_by_cond, weights_by_cond=None):
        """Stack the training rows of every condition.

        Args:
            datas: dict cond -> ConditionData.
            spec: feature spec passed to FeatureSource (fitted per condition).
            idx_by_cond: dict cond -> training row indices for this fold.
            weights_by_cond: optional dict cond -> per-knockdown weights (full length);
                defaults to skill weights if SKILL_WEIGHTS, else ones.

        Sets X (rows x d), R (rows x n_readout residuals from each condition's mean),
        C (condition index), W (row weights) and groups (target gene id, for grouped CV).
        Only knockdowns whose target has all features are kept.
        """
        self.spec, self.conds = spec, list(datas)
        X, R, C, W, G = [], [], [], [], []
        self.means, self.sources = {}, {}
        for ci, cond in enumerate(self.conds):
            d = datas[cond].subset(idx_by_cond[cond])
            self.means[cond] = d.Y.mean(0)
            src = FeatureSource(spec, cond).fit(d)
            self.sources[cond] = src
            x, has = src.transform(d.perts)
            X.append(x[has]); R.append(d.Y[has] - self.means[cond]); C.append(np.full(has.sum(), ci))
            if weights_by_cond is not None:
                w = weights_by_cond[cond][idx_by_cond[cond]]
            elif SKILL_WEIGHTS:
                w = skill_weights(d.Y - self.means[cond], d.target_readout_pos())
            else:
                w = np.ones(len(d.perts))
            W.append(w[has])
            G.append(d.perts.target_contrast.to_numpy()[has])
        self.X, self.R, self.C, self.W = np.vstack(X), np.vstack(R).astype(np.float32), np.concatenate(C), np.concatenate(W)
        self.groups = np.concatenate(G)

    def features(self, cond, perts):
        """Features and has-mask for `perts` using the condition's fitted FeatureSource."""
        return self.sources[cond].transform(perts)


def _ridge_solutions(X, R, alphas):
    """Ridge coefficients for every alpha from one SVD (X centred, R centred)."""
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    UtR = U.T @ R
    return [Vt.T @ ((s / (s ** 2 + a))[:, None] * UtR) for a in alphas]


def grouped_ridge(X, R, groups, alphas=ALPHAS, w=None, n_splits=5):
    """Pick alpha by grouped K-fold CV, refit on all rows; returns (coef, intercept, alpha)."""
    w = np.ones(len(X)) if w is None else np.asarray(w, dtype=float)
    sw = np.sqrt(w)[:, None]
    err = np.zeros(len(alphas))
    for tr, va in GroupKFold(n_splits=n_splits).split(X, R, groups):
        mx = np.average(X[tr], axis=0, weights=w[tr]); mr = np.average(R[tr], axis=0, weights=w[tr])
        coefs = _ridge_solutions((X[tr] - mx) * sw[tr], (R[tr] - mr) * sw[tr], alphas)
        for i, B in enumerate(coefs):
            err[i] += np.sum(w[va][:, None] * ((X[va] - mx) @ B + mr - R[va]) ** 2)
    best = alphas[int(np.argmin(err))]
    mx = np.average(X, axis=0, weights=w); mr = np.average(R, axis=0, weights=w)
    B = _ridge_solutions((X - mx) * sw, (R - mr) * sw, [best])[0]
    return B, mr - mx @ B, best


class PooledRidge:
    """Ridge fitted on rows from all conditions with alpha chosen by gene-grouped CV."""

    def __init__(self, weighted=None):
        """weighted: use PooledData row weights (default follows SKILL_WEIGHTS)."""
        self.weighted = SKILL_WEIGHTS if weighted is None else weighted

    def fit(self, pd_):
        """Standardise and clip features to +-5 SD, then fit grouped ridge on a PooledData; returns self."""
        self.pd = pd_
        self.scaler = StandardScaler().fit(pd_.X)
        Xs = np.clip(self.scaler.transform(pd_.X), -5, 5)
        self.B, self.b0, self.alpha = grouped_ridge(Xs, pd_.R, pd_.groups, w=pd_.W if self.weighted else None)
        return self

    def predict(self, cond, perts):
        """Return (n x n_readout) deviations from `cond`'s mean; zero where features are missing."""
        x, has = self.pd.features(cond, perts)
        out = np.zeros((len(perts), self.pd.R.shape[1]), dtype=np.float32)
        if has.any():
            out[has] = np.clip(self.scaler.transform(x[has]), -5, 5) @ self.B + self.b0
        return out  # deviation from the condition mean


def stack_weights(oof_preds, R, row_w=None):
    """Non-negative weights w (one per base model) minimising sum_i row_w_i ||R_i - sum_m w_m P_mi||^2."""
    s = np.ones(len(R)) if row_w is None else np.sqrt(np.asarray(row_w, dtype=float))
    # flatten each model's (rows x genes) predictions into one column of the NNLS design
    A = np.stack([(p * s[:, None]).ravel() for p in oof_preds], axis=1)
    w, _ = nnls(A, (R * s[:, None]).ravel())
    return w


class _Net(nn.Module):
    """Two-hidden-layer GELU MLP used by PooledMLP."""

    def __init__(self, d_in, d_out, hidden=512, dropout=0.3):
        """Build layers d_in -> hidden -> hidden -> d_out with 0.1 input dropout."""
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(0.1), nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d_out))

    def forward(self, x):
        """Map a (batch x d_in) tensor to (batch x d_out)."""
        return self.net(x)


class PooledMLP:
    """Multi-task MLP on [PCA gene features, condition one-hot] trained on all conditions."""

    def __init__(self, n_pca=256, n_seeds=3, max_epochs=300, patience=25, lr=1e-3, wd=1e-2):
        """Set PCA width, ensemble size and optimisation / early-stopping settings."""
        self.n_pca, self.n_seeds, self.max_epochs, self.patience, self.lr, self.wd = n_pca, n_seeds, max_epochs, patience, lr, wd

    def _inputs(self, x, c):
        """Build network inputs: scaled, clipped, PCA-reduced features plus condition one-hot.

        Args:
            x: (n x d) raw gene features.
            c: (n,) integer condition indices into self.pd.conds.

        Returns:
            float32 tensor of shape (n x (k + n_conds)).
        """
        z = self.pca.transform(np.clip(self.scaler.transform(x), -5, 5))
        z = z / self.z_scale
        onehot = np.eye(len(self.pd.conds))[c]
        return torch.tensor(np.hstack([z, onehot]), dtype=torch.float32)

    def fit(self, pd_):
        """Fit the input transform and train n_seeds networks with weighted MSE and early stopping; returns self."""
        self.pd = pd_
        self.scaler = StandardScaler().fit(pd_.X)
        Xs = np.clip(self.scaler.transform(pd_.X), -5, 5)
        self.pca = PCA(n_components=min(self.n_pca, Xs.shape[1], Xs.shape[0] - 1), random_state=0).fit(Xs)
        # rescale PCA scores to roughly unit SD so they are comparable to the one-hot columns
        self.z_scale = self.pca.transform(Xs).std(0).mean()
        Xt, Yt = self._inputs(pd_.X, pd_.C), torch.tensor(pd_.R)
        # row weights normalised to mean 1 so the loss scale does not depend on the weighting
        Wt = torch.tensor(pd_.W / pd_.W.mean(), dtype=torch.float32)[:, None]
        torch.set_num_threads(8)
        self.nets = []
        for seed in range(self.n_seeds):
            g = torch.Generator().manual_seed(seed)
            torch.manual_seed(seed)
            # validation split by gene (a gene's rows from all states go to the same side)
            ug = np.unique(pd_.groups)
            vg = set(ug[torch.randperm(len(ug), generator=g).numpy()[: int(0.1 * len(ug))]])
            isv = np.array([x in vg for x in pd_.groups])
            va, tr = np.where(isv)[0], np.where(~isv)[0]
            net = _Net(Xt.shape[1], Yt.shape[1])
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.wd)
            best, state, bad = np.inf, None, 0
            for _ in range(self.max_epochs):
                net.train()
                order = tr[torch.randperm(len(tr), generator=g).numpy()]
                for s in range(0, len(order), 128):
                    b = order[s:s + 128]
                    loss = (Wt[b] * (net(Xt[b]) - Yt[b]) ** 2).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
                net.eval()
                with torch.no_grad():
                    v = (Wt[va] * (net(Xt[va]) - Yt[va]) ** 2).mean().item()
                if v < best - 1e-7:
                    best, state, bad = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
            net.load_state_dict(state); net.eval()
            self.nets.append(net)
        return self

    def predict(self, cond, perts):
        """Return the ensemble-mean deviation from `cond`'s mean; zero where features are missing."""
        x, has = self.pd.features(cond, perts)
        out = np.zeros((len(perts), self.pd.R.shape[1]), dtype=np.float32)
        if has.any():
            ci = self.pd.conds.index(cond)
            inp = self._inputs(x[has], np.full(has.sum(), ci))
            with torch.no_grad():
                out[has] = np.mean([n(inp).numpy() for n in self.nets], 0)
        return out
