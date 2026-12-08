"""Tests for the feature-based models on the synthetic dataset."""
import numpy as np

from synthetic import write_synthetic


def _load(tmp_path, monkeypatch):
    """Point the package at tmp_path, reload config-dependent modules and write synthetic data.

    Returns the reloaded (tcellpert.io, tcellpert.models) modules.
    """
    monkeypatch.setenv("CAP6545_DATA", str(tmp_path))
    import importlib
    import tcellpert.config as config
    importlib.reload(config)
    import tcellpert.io as io
    import tcellpert.models as models
    importlib.reload(io)
    importlib.reload(models)
    write_synthetic(tmp_path / "processed")
    return io, models


def test_feature_models_recover_signal(tmp_path, monkeypatch):
    """Ridge and MLP feature models on PCA features beat the mean baseline (skill > 0.05)."""
    io, models = _load(tmp_path, monkeypatch)
    from tcellpert.metrics import evaluate
    data = io.load_condition("Rest")
    idx = np.arange(len(data.perts))
    tr, te = idx[idx % 5 != 0], idx[idx % 5 == 0]
    train, test = data.subset(tr), data.subset(te)
    tpos = data.target_readout_pos()[te]
    for reg in ["ridge", "mlp"]:
        m = models.FeatureModel("pca", "Rest", reg, n_seeds=1).fit(train)
        pred = m.predict(test.perts)
        assert pred.shape == test.Y.shape
        skill = evaluate(pred, test.Y, train.Y.mean(0), tpos).skill_mse.mean()
        assert skill > 0.05, (reg, skill)


def test_missing_features_fall_back_to_mean(tmp_path, monkeypatch):
    """Knockdowns with no features are predicted as the training mean."""
    io, models = _load(tmp_path, monkeypatch)
    data = io.load_condition("Rest")
    train = data.subset(np.arange(100))
    m = models.FeatureModel("pca", "Rest", "ridge").fit(train)
    perts = data.perts.iloc[:3].copy()
    perts["target_contrast"] = "NOT_A_GENE"
    assert np.allclose(m.predict(perts), train.Y.mean(0))


def test_bilinear_model_recovers_signal(tmp_path, monkeypatch):
    """The bilinear model with PCA target and readout features beats the mean baseline."""
    io, models = _load(tmp_path, monkeypatch)
    from tcellpert.metrics import evaluate
    data = io.load_condition("Rest")
    idx = np.arange(len(data.perts))
    tr, te = idx[idx % 5 != 0], idx[idx % 5 == 0]
    train, test = data.subset(tr), data.subset(te)
    m = models.BilinearModel("pca", "pca", "Rest", k_target=20, k_readout=10).fit(train)
    pred = m.predict(test.perts)
    assert pred.shape == test.Y.shape
    assert evaluate(pred, test.Y, train.Y.mean(0), data.target_readout_pos()[te]).skill_mse.mean() > 0.05


def test_network_neighbors_uses_graph(tmp_path, monkeypatch):
    """NetworkNeighbors fits on a correlation-derived graph and returns the right shape."""
    io, models = _load(tmp_path, monkeypatch)
    import scipy.sparse as sp
    data = io.load_condition("Rest")
    n = 400
    # neighbours = genes with similar latent factors, mimicking a functional network
    from synthetic import write_synthetic  # noqa: F401  (data already written)
    Y = data.Y_full
    C = np.corrcoef(Y.T[:n]) if Y.shape[1] >= n else None
    A = sp.csr_matrix((np.abs(C) > 0.3).astype(float) - np.eye(n))
    sp.save_npz(tmp_path / "processed" / "string_adj.npz", A)
    idx = np.arange(len(data.perts))
    tr, te = idx[idx % 5 != 0], idx[idx % 5 == 0]
    m = models.NetworkNeighbors().fit(data.subset(tr))
    pred = m.predict(data.subset(te).perts)
    assert pred.shape == data.subset(te).Y.shape and m.alpha >= 0
