"""Simple baselines that every pretrained model has to beat.

All models share one interface:
    model.fit(train: ConditionData-like slice)   -> self
    model.predict(perts_test: DataFrame)          -> (n_test x n_readout) array

`fit` receives the training knockdowns only (perts, Y_full, Y, readout), so nothing
about the test genes leaks in.

zero        predicts no change for every gene (sanity floor)
mean        predicts the average effect of all training knockdowns
ridge_pca   linear model in the spirit of Ahlmann-Eltze et al. (Nat Methods 2025):
            each gene is embedded by PCA of how it responds across the training
            knockdowns; a knockdown is described by its target gene's embedding,
            and ridge regression maps that to the effect on the readout genes
knn_pca     average effect of the k training knockdowns whose target genes are
            closest in the same embedding
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler


class Zero:
    """Predict no change (all zeros) for every readout gene."""

    name = "zero"

    def fit(self, train):
        """Record the number of readout genes; returns self."""
        self.n_out = train.Y.shape[1]
        return self

    def predict(self, perts):
        """Return an (n x n_readout) zero array."""
        return np.zeros((len(perts), self.n_out), dtype=np.float32)


class Mean:
    """Predict the average effect of all training knockdowns."""

    name = "mean"

    def fit(self, train):
        """Store the mean training effect per readout gene; returns self."""
        self.mean = train.Y.mean(0)
        return self

    def predict(self, perts):
        """Return the training mean repeated for each knockdown."""
        return np.tile(self.mean, (len(perts), 1))


class _GeneEmbedding:
    """PCA embedding of measured genes from their responses across training knockdowns."""

    def __init__(self, n_components=50):
        """n_components: number of PCA dimensions in the gene embedding."""
        self.n_components = n_components

    def fit_embedding(self, train):
        """Fit the gene embedding (n_genes x k) and the mean training effect."""
        k = min(self.n_components, len(train.Y_full) - 1)
        # rows = measured genes, columns = training knockdowns
        self.gene_emb = PCA(n_components=k, random_state=0).fit_transform(train.Y_full.T)
        self.mean = train.Y.mean(0)

    def features(self, perts):
        """Target-gene embedding per knockdown; `has` is False when the target is unmeasured."""
        cols = perts.target_col.to_numpy()
        has = cols >= 0
        X = np.zeros((len(perts), self.gene_emb.shape[1]), dtype=np.float32)
        X[has] = self.gene_emb[cols[has]]
        return X, has


class RidgePCA(_GeneEmbedding):
    """Ridge regression from the target gene's PCA embedding to the readout effects."""

    name = "ridge_pca"

    def fit(self, train):
        """Fit the embedding, scaler and RidgeCV on knockdowns with a measured target; returns self."""
        self.fit_embedding(train)
        X, has = self.features(train.perts)
        self.scaler = StandardScaler().fit(X[has])
        self.ridge = RidgeCV(alphas=np.logspace(-1, 5, 13)).fit(self.scaler.transform(X[has]), train.Y[has])
        return self

    def predict(self, perts):
        """Return ridge predictions; knockdowns with an unmeasured target get the training mean."""
        X, has = self.features(perts)
        out = np.tile(self.mean, (len(perts), 1))
        if has.any():
            out[has] = self.ridge.predict(self.scaler.transform(X[has]))
        return out


class KnnPCA(_GeneEmbedding):
    """Average effect of the k training knockdowns with the most similar target embeddings."""

    name = "knn_pca"

    def __init__(self, n_components=50, k=10):
        """n_components: embedding size; k: number of neighbours averaged."""
        super().__init__(n_components)
        self.k = k

    def fit(self, train):
        """Store unit-normalised training embeddings and their effects; returns self."""
        self.fit_embedding(train)
        X, has = self.features(train.perts)
        self.X_train = X[has] / (np.linalg.norm(X[has], axis=1, keepdims=True) + 1e-12)
        self.Y_train = train.Y[has]
        return self

    def predict(self, perts):
        """Return the mean effect of the k cosine-nearest training knockdowns (training mean if unmeasured)."""
        X, has = self.features(perts)
        out = np.tile(self.mean, (len(perts), 1))
        if has.any():
            Xn = X[has] / (np.linalg.norm(X[has], axis=1, keepdims=True) + 1e-12)
            # numpy 2.x + Apple Accelerate raises spurious matmul warnings; results are finite
            with np.errstate(all="ignore"):
                sim = Xn @ self.X_train.T  # cosine similarity
            nn = np.argsort(-sim, axis=1)[:, : self.k]
            out[has] = self.Y_train[nn].mean(1)
        return out


ALL = {m.name: m for m in [Zero, Mean, RidgePCA, KnnPCA]}
