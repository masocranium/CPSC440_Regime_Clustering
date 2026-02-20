"""Smoke tests — verify that all public symbols are importable."""

import pytest


def test_import_clustering():
    from src.models.clustering import fit_kmeans, fit_gmm, select_gmm_components, assign_regimes
    assert callable(fit_kmeans)
    assert callable(fit_gmm)
    assert callable(select_gmm_components)
    assert callable(assign_regimes)


def test_import_regression():
    from src.models.regression import (
        fit_ridge, fit_elastic_net, fit_regime_random_forests, predict_returns
    )
    assert callable(fit_ridge)
    assert callable(fit_elastic_net)
    assert callable(fit_regime_random_forests)
    assert callable(predict_returns)


def test_clustering_raises_not_implemented():
    import numpy as np
    from src.models.clustering import fit_kmeans, fit_gmm, select_gmm_components, assign_regimes

    X = np.random.randn(20, 5)
    with pytest.raises(NotImplementedError):
        fit_kmeans(X)
    with pytest.raises(NotImplementedError):
        fit_gmm(X)
    with pytest.raises(NotImplementedError):
        select_gmm_components(X)


def test_regression_raises_not_implemented():
    import numpy as np
    from src.models.regression import fit_ridge, fit_elastic_net, fit_regime_random_forests

    X = np.random.randn(20, 5)
    y = np.random.randn(20)
    r = np.zeros(20, dtype=int)
    with pytest.raises(NotImplementedError):
        fit_ridge(X, y)
    with pytest.raises(NotImplementedError):
        fit_elastic_net(X, y)
    with pytest.raises(NotImplementedError):
        fit_regime_random_forests(X, y, r)
