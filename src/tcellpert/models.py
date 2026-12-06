"""Knockdown-effect models that describe each knockdown by features of its target gene.

A feature source maps a target gene to a vector:
  esmc_last / esmc_mid   ESM C 600M protein embedding (final / 2/3-depth layer)
  scgpt_token            scGPT learned gene embedding (context-free)
  scgpt_ctx              scGPT contextual embedding in the same T cell condition
  expr                   baseline expression of the target gene in that condition (log1p, 1-d)
  pca                    the gene's PCA embedding from the training knockdowns (as in ridge_pca)
  string                 128-d spectral embedding of the STRING v12 network (score >= 400)
  k562                   128-d PCA of the same gene's measured knockdown effect in K562 cells
                         (Replogle et al. 2022 genome-wide screen; built by script 24)
  rpe1 / jurkat / hepg2  same for the essential-gene screens in RPE1, Jurkat, HepG2 (script 26)
  celllines              all four cell lines together; zeros (= average) where a line lacks the gene,
                         plus one indicator per line (script 26)
  go / pathways          128-d SVD of GO biological process / Reactome + KEGG membership (script 30)
  llm                    128-d language-model gene embedding (Qwen2.5-1.5B, script 30)
Sources can be concatenated, e.g. "esmc_mid+scgpt_ctx".

Two regressors map features to the 2,000-gene effect, both predicting the deviation
from the training mean (so "no information" falls back to the mean baseline):
  ridge   standardised features, ridge with alpha chosen by efficient leave-one-out CV
  mlp     2-layer MLP (PyTorch), dropout + weight decay, early stopping on 10% of the
          training genes; ensembles of seeds average out initialisation noise
A knockdown whose target has no features (e.g. no protein match) gets the mean.
"""
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from torch import nn

from .config import FEATURES, PROC, SKILL_WEIGHTS

_CACHE = {}


def _static_table(name, cond):
    key = (name, cond)
    if key in _CACHE:
        return _CACHE[key]
    if name.startswith("esmc_"):
        z = np.load(FEATURES / "esmc600m.npz")
        X = z["last" if name == "esmc_last" else "mid"]
        tab = pd.DataFrame(X, index=z["gene_id"])
    elif name.startswith("scgpt_"):
        z = np.load(FEATURES / "scgpt.npz")
        X = z["token"] if name == "scgpt_token" else z[f"ctx_{cond}"]
        tab = pd.DataFrame(X, index=z["gene_id"]).dropna()
    elif name in ("string", "k562", "rpe1", "jurkat", "hepg2", "celllines", "go", "pathways", "llm") or name.startswith("string_"):
        z = np.load(FEATURES / f"{name}.npz")
        tab = pd.DataFrame(z["emb"], index=z["gene_id"]).dropna()
    elif name == "expr":
        base = pd.read_csv(PROC / "baseline_expression.csv", index_col="gene_id")
        tab = np.log1p(base[[cond]])
    else:
        raise KeyError(name)
    _CACHE[key] = tab
    return tab


class FeatureSource:
    """Concatenation of named gene features; 'pca' is fitted on the training fold."""

    def __init__(self, spec, cond, n_pca=50):
        self.names, self.cond, self.n_pca = spec.split("+"), cond, n_pca

    def fit(self, train):
        if "pca" in self.names:
            k = min(self.n_pca, len(train.Y_full) - 1)
            emb = PCA(n_components=k, random_state=0).fit_transform(train.Y_full.T)
            genes = pd.read_csv(PROC / "genes.csv")
            self.pca_tab = pd.DataFrame(emb, index=genes.gene_id.to_numpy())
        return self

    def transform(self, perts):
        """Returns X (n x d) and a mask of knockdowns whose target has all features."""
        blocks, has = [], np.ones(len(perts), dtype=bool)
        for name in self.names:
            tab = self.pca_tab if name == "pca" else _static_table(name, self.cond)
            X = tab.reindex(perts.target_contrast.to_numpy()).to_numpy(dtype=np.float32)
            has &= ~np.isnan(X).any(1)
            blocks.append(X)
        X = np.nan_to_num(np.hstack(blocks))
        return X, has


class _MLP(nn.Module):
    def __init__(self, d_in, d_out, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(dropout / 2), nn.Linear(d_in, hidden), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, d_out))

    def forward(self, x):
        return self.net(x)


def _train_mlp(X, Y, seed, hidden=512, dropout=0.3, lr=1e-3, wd=1e-2, max_epochs=400,
               patience=30, batch=128, val_frac=0.1):
    g = torch.Generator().manual_seed(seed)
    n = len(X)
    perm = torch.randperm(n, generator=g).numpy()
    n_val = max(1, int(round(val_frac * n)))
    va, tr = perm[:n_val], perm[n_val:]
    Xt, Yt = torch.tensor(X), torch.tensor(Y)
    torch.manual_seed(seed)
    model = _MLP(X.shape[1], Y.shape[1], hidden, dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best, best_state, bad = np.inf, None, 0
    for epoch in range(max_epochs):
        model.train()
        order = tr[torch.randperm(len(tr), generator=g).numpy()]
        for s in range(0, len(order), batch):
            idx = order[s : s + batch]
            loss = ((model(Xt[idx]) - Yt[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = ((model(Xt[va]) - Yt[va]) ** 2).mean().item()
        if v < best - 1e-6:
            best, best_state, bad = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


class _Linear:
    def __init__(self, B, b0):
        self.B, self.b0 = B, b0

    def predict(self, X):
        return X @ self.B + self.b0


class FeatureModel:
    def __init__(self, spec, cond, regressor="ridge", n_seeds=3):
        self.source, self.regressor, self.n_seeds = FeatureSource(spec, cond), regressor, n_seeds

    CLIP = 5.0  # standardised features beyond +-5 SD are clipped (guards against outlier genes)

    def _scale(self, X):
        return np.clip(self.scaler.transform(X), -self.CLIP, self.CLIP).astype(np.float32)

    def fit(self, train):
        self.mean = train.Y.mean(0)
        self.source.fit(train)
        X, has = self.source.transform(train.perts)
        self.scaler = StandardScaler().fit(X[has])
        Xs = self._scale(X[has])
        R = (train.Y[has] - self.mean).astype(np.float32)
        if self.regressor == "ridge" and SKILL_WEIGHTS:
            from .pooled import grouped_ridge, skill_weights
            w = skill_weights(R, train.target_readout_pos()[has])
            B, b0, _ = grouped_ridge(Xs, R, train.perts.target_contrast.to_numpy()[has], w=w)
            self.est = _Linear(B.astype(np.float32), b0.astype(np.float32))
        elif self.regressor == "ridge":
            self.est = RidgeCV(alphas=np.logspace(0, 6, 13)).fit(Xs, R)
        else:
            torch.set_num_threads(8)
            self.est = [_train_mlp(Xs, R, seed) for seed in range(self.n_seeds)]
        return self

    def predict(self, perts):
        X, has = self.source.transform(perts)
        out = np.tile(self.mean, (len(perts), 1)).astype(np.float32)
        if has.any():
            Xs = self._scale(X[has])
            if self.regressor == "ridge":
                delta = self.est.predict(Xs)
            else:
                with torch.no_grad():
                    delta = np.mean([m(torch.tensor(Xs)).numpy() for m in self.est], 0)
            out[has] += delta
        return out


# ---------------------------------------------------------------------------
# Week 2: network neighbours and bilinear (target x readout) models
# ---------------------------------------------------------------------------

class NetworkNeighbors:
    """Predict a knockdown from the measured effects of its STRING neighbours.

    residual(a) = alpha * sum_b w_ab residual(b) / sum_b w_ab over training targets b adjacent
    to a (1-hop; 2-hop through the graph if a has no trained 1-hop neighbour). alpha shrinks
    the neighbour average toward the mean and is fitted by least squares on the training
    targets, each predicted from the other training targets (leave-one-out).
    """

    name = "string_nbr"

    def __init__(self, cond=None):
        import scipy.sparse as sp
        self.A = sp.load_npz(PROC / "string_adj.npz").tocsr()
        self.A2 = None

    def _neighbor_avg(self, cols, train_cols, R, exclude_self):
        W = self.A[cols][:, train_cols].toarray()
        if exclude_self:
            W[np.arange(len(cols)), np.arange(len(cols))] = 0.0
        miss = W.sum(1) == 0
        if miss.any():
            if self.A2 is None:
                self.A2 = (self.A @ self.A).tocsr()
            W2 = self.A2[cols[miss]][:, train_cols].toarray()
            if exclude_self:
                W2[np.arange(miss.sum()), np.where(miss)[0]] = 0.0
            W[miss] = W2
        s = W.sum(1, keepdims=True)
        has = s[:, 0] > 0
        out = np.zeros((len(cols), R.shape[1]), dtype=np.float32)
        out[has] = (W[has] @ R) / s[has]
        return out, has

    def fit(self, train):
        self.mean = train.Y.mean(0)
        self.train_cols = train.perts.target_col.to_numpy()
        self.R = (train.Y - self.mean).astype(np.float32)
        P, has = self._neighbor_avg(self.train_cols, self.train_cols, self.R, exclude_self=True)
        p, r = P[has].ravel(), self.R[has].ravel()
        self.alpha = float(max(0.0, (p @ r) / max(p @ p, 1e-12)))
        return self

    def predict(self, perts):
        cols = perts.target_col.to_numpy()
        P, has = self._neighbor_avg(cols, self.train_cols, self.R, exclude_self=False)
        out = np.tile(self.mean, (len(perts), 1)).astype(np.float32)
        out[has] += self.alpha * P[has]
        return out


class BilinearModel:
    """Two-sided ridge: residual(a, j) = f(a)^T W g(j).

    f = features of the knocked-down gene, g = features of readout gene j. Unlike plain
    ridge, which fits each readout gene separately, the coefficients of all 2,000 readout
    genes share the k-dimensional readout feature space, so genes with similar features
    respond similarly. Closed form via the SVDs of F and G:
        W = V_f diag(s_f / (s_f^2 + lam)) U_f^T  R  U_g diag(s_g / (s_g^2 + mu)) V_g^T
    lam and mu are chosen on 20% of the training targets held out. Features are centred
    but not standardised before the PCA reductions.
    """

    LAMS = np.logspace(0, 9, 19)
    MUS = np.logspace(-2, 3, 11)

    def __init__(self, target_spec, readout_spec, cond, k_target=256, k_readout=64, seed=0):
        self.fsrc = FeatureSource(target_spec, cond)
        self.gsrc = FeatureSource(readout_spec, cond)
        self.k_target, self.k_readout, self.seed = k_target, k_readout, seed

    @staticmethod
    def _reduce(X, k):
        X = StandardScaler().fit_transform(X)
        k = min(k, X.shape[0] - 1, X.shape[1])
        return PCA(n_components=k, random_state=0).fit(X) if k < X.shape[1] else None, X

    def _readout_features(self, train):
        genes = pd.read_csv(PROC / "genes.csv")
        ro = pd.DataFrame({"target_contrast": genes.gene_id.to_numpy()[train.readout]})
        self.gsrc.fit(train)
        G, has = self.gsrc.transform(ro)
        # centre only: standardising would give low-variance (noise) PCA components the same
        # weight as the leading ones and scramble the second PCA below
        G = StandardScaler(with_std=False).fit(G[has]).transform(G)
        G[~has] = 0.0  # readout genes without features sit at the feature mean
        k = min(self.k_readout, G.shape[1])
        return PCA(n_components=k, random_state=0).fit_transform(G) if k < G.shape[1] else G

    @staticmethod
    def _solve(F, R, G, lam, mu):
        Uf, sf, Vft = np.linalg.svd(F, full_matrices=False)
        Ug, sg, Vgt = np.linalg.svd(G, full_matrices=False)
        core = (Uf.T @ R @ Ug) * np.outer(sf / (sf ** 2 + lam), sg / (sg ** 2 + mu))
        return Vft.T @ core @ Vgt  # (d_f x d_g)

    def fit(self, train):
        self.mean = train.Y.mean(0)
        self.fsrc.fit(train)
        F, has = self.fsrc.transform(train.perts)
        self.scaler = StandardScaler(with_std=False).fit(F[has])  # centre only (see above)
        Fs = self.scaler.transform(F[has])
        k = min(self.k_target, Fs.shape[0] - 1, Fs.shape[1])
        self.pca = PCA(n_components=k, random_state=0).fit(Fs) if k < Fs.shape[1] else None
        Fr = self.pca.transform(Fs) if self.pca else Fs
        self.G = self._readout_features(train)
        R = train.Y[has] - self.mean
        # choose (lam, mu) on held-out training targets
        rng = np.random.default_rng(self.seed)
        val = rng.random(len(Fr)) < 0.2
        best = (np.inf, None)
        for lam in self.LAMS:
            for mu in self.MUS:
                W = self._solve(Fr[~val], R[~val], self.G, lam, mu)
                err = np.mean((Fr[val] @ W @ self.G.T - R[val]) ** 2)
                if err < best[0]:
                    best = (err, (lam, mu))
        self.lam, self.mu = best[1]
        self.W = self._solve(Fr, R, self.G, self.lam, self.mu)
        return self

    def predict(self, perts):
        F, has = self.fsrc.transform(perts)
        out = np.tile(self.mean, (len(perts), 1)).astype(np.float32)
        if has.any():
            Fs = self.scaler.transform(F[has])
            Fr = self.pca.transform(Fs) if self.pca else Fs
            out[has] += (Fr @ self.W @ self.G.T).astype(np.float32)
        return out
