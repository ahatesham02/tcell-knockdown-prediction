"""Tests for the evaluation metrics, summaries and gene-level fold splits."""
import numpy as np
import pandas as pd

from tcellpert.metrics import evaluate, summarize
from tcellpert.splits import make_gene_folds


def test_perfect_prediction_scores_one():
    """Predicting the truth gives r = 1, MSE = 0 and full sign accuracy."""
    rng = np.random.default_rng(0)
    true = rng.normal(size=(5, 50))
    m = evaluate(true.copy(), true, true.mean(0), np.full(5, -1))
    assert np.allclose(m.pearson_all, 1) and np.allclose(m.mse, 0) and np.allclose(m.sign_acc_topk, 1)


def test_mean_prediction_has_zero_residual_correlation():
    """Predicting the training mean gives pearson_resid = 0."""
    rng = np.random.default_rng(1)
    true = rng.normal(size=(5, 50))
    mean = rng.normal(size=50)
    m = evaluate(np.tile(mean, (5, 1)), true, mean, np.full(5, -1))
    assert np.allclose(m.pearson_resid, 0)


def test_target_gene_is_ignored():
    """Errors on the knocked-down gene's own column do not affect the scores."""
    true = np.zeros((1, 30)); true[0, :29] = np.linspace(-1, 1, 29); true[0, 29] = -50
    pred = true.copy(); pred[0, 29] = 50  # wildly wrong only on the knocked-down gene
    m = evaluate(pred, true, np.zeros(30), np.array([29]))
    assert np.isclose(m.pearson_all[0], 1) and np.isclose(m.mse[0], 0)


def test_folds_split_by_gene_and_are_balanced():
    """Each target gene gets one fold and fold sizes differ by at most one."""
    perts = pd.DataFrame({"target_contrast": np.repeat([f"g{i}" for i in range(103)], 3),
                          "n_downstream": np.repeat(np.arange(103), 3)})
    folds = make_gene_folds(perts, 5, 0)
    assert folds.target_contrast.is_unique
    sizes = folds.fold.value_counts()
    assert sizes.max() - sizes.min() <= 1


def test_summarize_shapes():
    """summarize averages within folds, then across folds."""
    per = pd.DataFrame({"condition": "Rest", "model": "m", "fold": [0, 0, 1, 1],
                        **{k: [1.0, 2.0, 3.0, 4.0] for k in
                           ["pearson_all", "pearson_topk", "pearson_resid", "mse", "skill_mse",
                            "sign_acc_topk"]}})
    s = summarize(per)
    assert np.isclose(s.pearson_all_mean[0], 2.5)


def test_skill_is_zero_for_mean_and_negative_for_zero():
    """skill_mse is 0 for the mean baseline and negative for the all-zero prediction."""
    rng = np.random.default_rng(2)
    mean = rng.normal(size=50)
    true = mean + rng.normal(scale=0.5, size=(5, 50))
    m_mean = evaluate(np.tile(mean, (5, 1)), true, mean, np.full(5, -1))
    m_zero = evaluate(np.zeros((5, 50)), true, mean, np.full(5, -1))
    assert np.allclose(m_mean.skill_mse, 0) and (m_zero.skill_mse < 0).all()
