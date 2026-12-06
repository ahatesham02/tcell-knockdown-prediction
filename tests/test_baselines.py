import numpy as np

from synthetic import write_synthetic


def test_baselines_on_synthetic(tmp_path, monkeypatch):
    monkeypatch.setenv("CAP6545_DATA", str(tmp_path))
    import importlib
    import tcellpert.config as config
    importlib.reload(config)
    import tcellpert.io as io
    importlib.reload(io)
    from tcellpert.baselines import ALL
    from tcellpert.metrics import evaluate

    write_synthetic(tmp_path / "processed")
    data = io.load_condition("Rest")
    idx = np.arange(len(data.perts))
    tr, te = idx[idx % 5 != 0], idx[idx % 5 == 0]
    train, test = data.subset(tr), data.subset(te)
    tpos = data.target_readout_pos()[te]
    scores = {}
    for name, cls in ALL.items():
        pred = cls().fit(train).predict(test.perts)
        assert pred.shape == test.Y.shape
        scores[name] = evaluate(pred, test.Y, train.Y.mean(0), tpos).pearson_resid.mean()
    assert abs(scores["mean"]) < 1e-6
    assert scores["ridge_pca"] > 0.3, scores  # recovers the low-rank structure
