"""Tests for src/models modules (clustering and regression)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import Ridge, ElasticNetCV

from src.models.clustering import fit_kmeans, fit_gmm, select_gmm_components, assign_regimes
from src.models.regression import (
    fit_ridge,
    fit_elastic_net,
    fit_regime_random_forests,
    predict_returns,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_scores(n_obs: int = 100, n_components: int = 10, seed: int = 0) -> pd.DataFrame:
    np.random.seed(seed)
    dates = pd.date_range("1990-01-01", periods=n_obs, freq="ME")
    return pd.DataFrame(
        np.random.randn(n_obs, n_components),
        index=dates,
        columns=[f"PC{i + 1}" for i in range(n_components)],
    )


def _make_returns(n_obs: int = 100, n_assets: int = 5, seed: int = 1) -> pd.DataFrame:
    np.random.seed(seed)
    dates = pd.date_range("1990-01-01", periods=n_obs, freq="ME")
    return pd.DataFrame(
        np.random.randn(n_obs, n_assets) * 0.03,
        index=dates,
        columns=[f"ETF{i}" for i in range(n_assets)],
    )


# ---------------------------------------------------------------------------
# K-Means
# ---------------------------------------------------------------------------

class TestFitKmeans:
    def test_returns_kmeans(self):
        X = _make_scores()
        km = fit_kmeans(X, n_clusters=3)
        assert isinstance(km, KMeans)

    def test_label_count(self):
        X = _make_scores()
        km = fit_kmeans(X, n_clusters=4)
        assert len(np.unique(km.labels_)) <= 4

    def test_labels_length(self):
        X = _make_scores(n_obs=80)
        km = fit_kmeans(X)
        assert len(km.labels_) == 80


# ---------------------------------------------------------------------------
# GMM
# ---------------------------------------------------------------------------

class TestFitGmm:
    def test_returns_gmm(self):
        X = _make_scores()
        gmm = fit_gmm(X, n_components=3)
        assert isinstance(gmm, GaussianMixture)

    def test_predict_shape(self):
        X = _make_scores(n_obs=60)
        gmm = fit_gmm(X, n_components=3)
        labels = gmm.predict(X.values)
        assert labels.shape == (60,)

    def test_probabilities_sum_to_one(self):
        X = _make_scores(n_obs=50)
        gmm = fit_gmm(X, n_components=3)
        probs = gmm.predict_proba(X.values)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)


class TestSelectGmmComponents:
    def test_returns_gmm_and_scores_df(self):
        X = _make_scores()
        best, scores = select_gmm_components(X, min_components=2, max_components=5)
        assert isinstance(best, GaussianMixture)
        assert isinstance(scores, pd.DataFrame)

    def test_scores_columns(self):
        X = _make_scores()
        _, scores = select_gmm_components(X, min_components=2, max_components=4)
        assert set(scores.columns) == {"n_components", "aic", "bic"}

    def test_scores_row_count(self):
        X = _make_scores()
        _, scores = select_gmm_components(X, min_components=2, max_components=6)
        assert len(scores) == 5

    def test_aic_criterion(self):
        X = _make_scores()
        best_aic, scores = select_gmm_components(
            X, min_components=2, max_components=5, criterion="aic"
        )
        best_k = scores.loc[scores["aic"].idxmin(), "n_components"]
        assert best_aic.n_components == best_k


# ---------------------------------------------------------------------------
# assign_regimes
# ---------------------------------------------------------------------------

class TestAssignRegimes:
    def test_kmeans_regimes(self):
        X = _make_scores()
        km = fit_kmeans(X, n_clusters=3)
        regimes = assign_regimes(km, X)
        assert isinstance(regimes, pd.Series)
        assert len(regimes) == len(X)

    def test_gmm_regimes(self):
        X = _make_scores()
        gmm = fit_gmm(X, n_components=3)
        regimes = assign_regimes(gmm, X)
        assert isinstance(regimes, pd.Series)

    def test_index_preserved(self):
        X = _make_scores()
        km = fit_kmeans(X, n_clusters=3)
        regimes = assign_regimes(km, X)
        pd.testing.assert_index_equal(regimes.index, X.index)


# ---------------------------------------------------------------------------
# Ridge Regression
# ---------------------------------------------------------------------------

class TestFitRidge:
    def test_returns_ridge(self):
        X = _make_scores()
        y = _make_returns()
        model = fit_ridge(X, y)
        assert isinstance(model, Ridge)

    def test_predict_shape(self):
        X = _make_scores(n_obs=80)
        y = _make_returns(n_obs=80, n_assets=3)
        model = fit_ridge(X, y)
        preds = model.predict(X.values)
        assert preds.shape == (80, 3)


# ---------------------------------------------------------------------------
# Elastic Net
# ---------------------------------------------------------------------------

class TestFitElasticNet:
    def test_returns_elastic_net(self):
        X = _make_scores(n_obs=120)
        y = _make_returns(n_obs=120, n_assets=1).iloc[:, 0]
        model = fit_elastic_net(X, y, cv=3)
        assert isinstance(model, ElasticNetCV)

    def test_best_alpha_positive(self):
        X = _make_scores(n_obs=120)
        y = _make_returns(n_obs=120, n_assets=1).iloc[:, 0]
        model = fit_elastic_net(X, y, cv=3)
        assert model.alpha_ > 0


# ---------------------------------------------------------------------------
# Regime-Specific Random Forests
# ---------------------------------------------------------------------------

class TestFitRegimeRandomForests:
    def test_returns_dict_of_models(self):
        from sklearn.ensemble import RandomForestRegressor
        X = _make_scores(n_obs=200)
        y = _make_returns(n_obs=200)
        regimes = pd.Series(np.tile([0, 1, 2, 3], 50), index=X.index)
        models = fit_regime_random_forests(X, y, regimes, n_estimators=10)
        assert isinstance(models, dict)
        assert all(isinstance(v, RandomForestRegressor) for v in models.values())

    def test_one_model_per_regime(self):
        X = _make_scores(n_obs=200)
        y = _make_returns(n_obs=200)
        regimes = pd.Series(np.tile([0, 1, 2], 67)[:200], index=X.index)
        models = fit_regime_random_forests(X, y, regimes, n_estimators=10)
        assert set(models.keys()) == {0, 1, 2}


# ---------------------------------------------------------------------------
# predict_returns
# ---------------------------------------------------------------------------

class TestPredictReturns:
    def test_with_ridge_model(self):
        X = _make_scores()
        y = _make_returns()
        model = fit_ridge(X, y)
        regimes = pd.Series(np.zeros(len(X), dtype=int), index=X.index)
        preds = predict_returns(X, regimes, model)
        assert isinstance(preds, pd.DataFrame)
        assert len(preds) == len(X)

    def test_with_regime_models(self):
        X = _make_scores(n_obs=200)
        y = _make_returns(n_obs=200, n_assets=3)
        regimes = pd.Series(np.tile([0, 1, 2], 67)[:200], index=X.index)
        models = fit_regime_random_forests(X, y, regimes, n_estimators=10)
        preds = predict_returns(X, regimes, models)
        assert preds.shape == (200, 3)
