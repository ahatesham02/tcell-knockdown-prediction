"""Graph neural network that propagates measured knockdown effects to unseen genes.

Nodes are all measured genes. Edges (literature-free by default): STRING without text
mining / curated databases, plus a k-nearest-neighbour graph of ESM C protein embeddings.

Node input for condition c:
  gene features   ESM C (PCA 64) + scGPT token (PCA 32), fixed, label-free
  label channel   the gene's measured knockdown effect in c (training targets only),
                  compressed to 64 PCA components of the training residuals, plus a flag
                  saying whether the label is visible
  condition       one-hot
Training: in every step a random 25% of training targets have their label hidden and the
loss is computed on them, so the network learns to infer a knockdown's effect from its
features and from neighbours' measured effects. 10% of training genes are held out (label
hidden) for early stopping. At test time all training labels are visible and test genes
(never labelled) are read out. A linear decoder maps node embeddings to the 2,000-gene
deviation from the condition mean; the graph layers and decoder are shared across
conditions (multi-task), with a per-condition output bias. Predictions are shrunk by one
factor per condition fitted on the validation genes (the network otherwise over-predicts the
magnitude of effects even when their direction is right).
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch import nn

from .config import FEATURES, PROC, STRING_DIR
from .features.string_net import adjacency, combine_channels, protein_to_col

_GRAPH_CACHE = {}


def gene_graph(kind="litfree", k_esm=10):
    """Normalised adjacency D^-1/2 (A + I) D^-1/2 over measured genes, as a torch sparse tensor."""
    if kind in _GRAPH_CACHE:
        return _GRAPH_CACHE[kind]
    genes = pd.read_csv(PROC / "genes.csv")
    n = len(genes)
    info = pd.read_csv(STRING_DIR / "9606.protein.info.v12.0.txt.gz", sep="\t")
    links = pd.read_csv(STRING_DIR / "9606.protein.links.detailed.v12.0.txt.gz", sep=" ")
    chans = (["neighborhood", "fusion", "cooccurence", "coexpression", "experimental"] if kind == "litfree" else
             ["neighborhood", "fusion", "cooccurence", "coexpression", "experimental", "database", "textmining"])
    A = adjacency(links, combine_channels(links, chans), protein_to_col(info, genes), n)
    # ESM C kNN graph (cosine), literature-free
    z = np.load(FEATURES / "esmc600m.npz")
    pos = pd.Series(np.arange(n), index=genes.gene_id).reindex(z["gene_id"]).to_numpy()
    E = z["mid"] / np.linalg.norm(z["mid"], axis=1, keepdims=True)
    with np.errstate(all="ignore"):
        S = E @ E.T
    np.fill_diagonal(S, -np.inf)
    nn_idx = np.argpartition(-S, k_esm, axis=1)[:, :k_esm]
    rows = np.repeat(pos, k_esm)
    cols = pos[nn_idx.ravel()]
    K = sp.coo_matrix((np.full(len(rows), 0.5), (rows, cols)), shape=(n, n)).tocsr()
    K = K.maximum(K.T)
    A = (A + K).tocsr()
    A = A + sp.eye(n)
    d = np.asarray(A.sum(1)).ravel()
    Dm = sp.diags(1 / np.sqrt(d))
    An = (Dm @ A @ Dm).tocoo()
    t = torch.sparse_coo_tensor(np.vstack([An.row, An.col]), An.data.astype(np.float32), (n, n)).coalesce()
    _GRAPH_CACHE[kind] = t
    return t


def node_features():
    """Label-free gene features for every measured gene: ESM C PCA-64 + scGPT token PCA-32."""
    genes = pd.read_csv(PROC / "genes.csv")
    n = len(genes)
    out = []
    for path, key, k in [(FEATURES / "esmc600m.npz", "mid", 64), (FEATURES / "scgpt.npz", "token", 32)]:
        z = np.load(path)
        X = pd.DataFrame(z[key], index=z["gene_id"]).reindex(genes.gene_id).to_numpy()
        ok = ~np.isnan(X).any(1)
        Z = np.zeros((n, k), dtype=np.float32)
        Z[ok] = PCA(n_components=k, random_state=0).fit_transform(StandardScaler().fit_transform(X[ok]))
        Z /= Z[ok].std() + 1e-8
        out += [Z, ok[:, None].astype(np.float32)]
    return np.hstack(out)


class _GNN(nn.Module):
    """Residual graph convolution network with a linear decoder and a per-condition output bias."""

    def __init__(self, d_in, d_out, n_cond, hidden=256, layers=2, dropout=0.2):
        """Build the input layer, `layers` propagation blocks and the decoder."""
        super().__init__()
        self.inp = nn.Linear(d_in, hidden)
        self.prop = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
        self.self_ = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.dec = nn.Linear(hidden, d_out)
        self.bias = nn.Parameter(torch.zeros(n_cond, d_out))

    def forward(self, A, x, cond, rows):
        """Predict deviations for selected nodes.

        Args:
            A: (n, n) normalised sparse adjacency.
            x: (n, d_in) node inputs.
            cond: condition index, selects the output bias.
            rows: node indices to read out.
        Returns:
            (len(rows), d_out) tensor.
        """
        h = torch.nn.functional.gelu(self.inp(x))
        for P, S, N in zip(self.prop, self.self_, self.norms):
            # neighbour message plus self transform, added residually and layer-normalised
            h = N(h + torch.nn.functional.gelu(P(torch.sparse.mm(A, self.drop(h))) + S(h)))
        return self.dec(self.drop(h[rows])) + self.bias[cond]


class GNNModel:
    """Multi-condition GNN; fit on per-condition training data, predict test deviations."""

    def __init__(self, graph="litfree", n_label=64, n_seeds=3, max_epochs=400, patience=40, lr=1e-3, wd=1e-3,
                 mask_frac=0.25, hidden=256, dropout=0.2, out_pca=None):
        """Store hyperparameters; out_pca=k predicts scores in a top-k PCA basis instead of all genes."""
        self.graph, self.n_label, self.n_seeds = graph, n_label, n_seeds
        self.hidden, self.dropout, self.out_pca = hidden, dropout, out_pca
        self.max_epochs, self.patience, self.lr, self.wd, self.mask_frac = max_epochs, patience, lr, wd, mask_frac

    def _inputs(self, ci, visible_rows, label_feats):
        """Node input matrix for condition index ci: gene features, label channel, visibility flag, one-hot.

        Args:
            ci: condition index.
            visible_rows: node indices whose labels are shown.
            label_feats: (len(visible_rows), n_label) scaled PCA label scores for those nodes.
        Returns:
            (n_nodes, d_in) float32 tensor.
        """
        n = self.base.shape[0]
        lab = np.zeros((n, self.n_label), dtype=np.float32)
        flag = np.zeros((n, 1), dtype=np.float32)
        lab[visible_rows] = label_feats
        flag[visible_rows] = 1.0
        onehot = np.zeros((n, len(self.conds)), dtype=np.float32)
        onehot[:, ci] = 1.0
        return torch.tensor(np.hstack([self.base, lab, flag, onehot]))

    def fit(self, train_by_cond):
        """train_by_cond: {cond: ConditionData restricted to training knockdowns}."""
        self.A = gene_graph(self.graph)
        self.base = node_features()
        self.conds = list(train_by_cond)
        self.means, self.pcas, self.tr = {}, {}, {}
        for c, d in train_by_cond.items():
            self.means[c] = d.Y.mean(0)
            R = d.Y - self.means[c]
            self.pcas[c] = PCA(n_components=self.n_label, random_state=0).fit(R)
            L = self.pcas[c].transform(R)
            self.L_scale = getattr(self, "L_scale", L.std())  # set once, from the first condition
            if self.out_pca:  # predict scores in the top-k PCA basis of the training residuals
                self.out_basis = getattr(self, "out_basis", {})
                pc = PCA(n_components=self.out_pca, random_state=0).fit(R)
                self.out_basis[c] = pc.components_.astype(np.float32)
                T = (R @ pc.components_.T).astype(np.float32)
            else:
                T = R.astype(np.float32)
            self.tr[c] = (d.perts.target_col.to_numpy(), T, (L / self.L_scale).astype(np.float32))
        genes_all = np.unique(np.concatenate([self.tr[c][0] for c in self.conds]))
        torch.set_num_threads(8)
        self.nets = []
        for seed in range(self.n_seeds):
            rng = np.random.default_rng(seed)
            torch.manual_seed(seed)
            val_genes = set(rng.choice(genes_all, int(0.1 * len(genes_all)), replace=False))
            net = _GNN(self.base.shape[1] + self.n_label + 1 + len(self.conds), next(iter(self.tr.values()))[1].shape[1],
                       len(self.conds), hidden=self.hidden, dropout=self.dropout)
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.wd)
            best, state, bad = np.inf, None, 0
            for epoch in range(self.max_epochs):
                net.train()
                opt.zero_grad()
                loss = 0.0
                for ci, c in enumerate(self.conds):
                    cols, R, L = self.tr[c]
                    is_val = np.array([g in val_genes for g in cols])
                    trn = np.where(~is_val)[0]
                    hide = rng.random(len(trn)) < self.mask_frac
                    vis = trn[~hide]
                    x = self._inputs(ci, cols[vis], L[vis])
                    tgt = trn[hide]
                    pred = net(self.A, x, ci, torch.tensor(cols[tgt]))
                    loss = loss + ((pred - torch.tensor(R[tgt])) ** 2).mean()
                loss.backward()
                opt.step()
                # validation: all non-validation training labels visible, predict validation genes
                net.eval()
                with torch.no_grad():
                    v = 0.0
                    for ci, c in enumerate(self.conds):
                        cols, R, L = self.tr[c]
                        is_val = np.array([g in val_genes for g in cols])
                        x = self._inputs(ci, cols[~is_val], L[~is_val])
                        p = net(self.A, x, ci, torch.tensor(cols[is_val]))
                        v += ((p - torch.tensor(R[is_val])) ** 2).mean().item()
                if v < best - 1e-7:
                    best, state, bad = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
            net.load_state_dict(state)
            net.eval()
            # calibration: one shrinkage factor per condition, fitted on the validation genes
            # (least squares of the true deviation on the predicted one, clipped to [0, 1])
            scale = {}
            with torch.no_grad():
                for ci, c in enumerate(self.conds):
                    cols, T, L = self.tr[c]
                    is_val = np.array([g in val_genes for g in cols])
                    x = self._inputs(ci, cols[~is_val], L[~is_val])
                    pv = net(self.A, x, ci, torch.tensor(cols[is_val])).numpy()
                    tv = T[is_val]
                    scale[c] = float(np.clip((pv * tv).sum() / max((pv * pv).sum(), 1e-12), 0, 1))
            self.nets.append((net, scale))
        return self

    def predict(self, cond, perts):
        """Deviation from the condition's training mean for the given knockdowns."""
        ci = self.conds.index(cond)
        cols_tr, _, L = self.tr[cond]
        x = self._inputs(ci, cols_tr, L)
        rows = torch.tensor(perts.target_col.to_numpy())
        with torch.no_grad():
            out = np.mean([s[cond] * n(self.A, x, ci, rows).numpy() for n, s in self.nets], 0)
        return out @ self.out_basis[cond] if self.out_pca else out
