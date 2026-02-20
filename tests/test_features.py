"""Tests for src/features modules (PCA and Sparse PCA)."""

import numpy as np
import pandas as pd
import pytest

from src.features.pca import fit_pca, transform_pca
from src.features.sparse_pca import fit_sparse_pca, transform_sparse_pca, component_loadings


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_feature_matrix(n_obs: int = 80, n_vars: int = 20, seed: int = 0) -> pd.DataFrame:
    np.random.seed(seed)
    dates = pd.date_range("1990-01-01", periods=n_obs, freq="ME")
    return pd.DataFrame(np.random.randn(n_obs, n_vars), index=dates,
                        columns=[f"V{i}" for i in range(n_vars)])


# ---------------------------------------------------------------------------
# Standard PCA
# ---------------------------------------------------------------------------

class TestFitPca:
    def test_returns_pca_and_scaler(self):
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
        X = _make_feature_matrix()
        pca, scaler = fit_pca(X, n_components=5)
        assert isinstance(pca, PCA)
        assert isinstance(scaler, StandardScaler)

    def test_n_components_integer(self):
        X = _make_feature_matrix()
        pca, _ = fit_pca(X, n_components=5)
        assert pca.n_components_ == 5

    def test_variance_fraction(self):
        X = _make_feature_matrix(n_obs=200, n_vars=20)
        pca, _ = fit_pca(X, n_components=0.90)
        assert sum(pca.explained_variance_ratio_) >= 0.89


class TestTransformPca:
    def test_output_shape(self):
        X = _make_feature_matrix()
        pca, scaler = fit_pca(X, n_components=5)
        result = transform_pca(X, pca, scaler)
        assert result.shape == (len(X), 5)

    def test_column_names(self):
        X = _make_feature_matrix()
        pca, scaler = fit_pca(X, n_components=3)
        result = transform_pca(X, pca, scaler)
        assert list(result.columns) == ["PC1", "PC2", "PC3"]

    def test_index_preserved(self):
        X = _make_feature_matrix()
        pca, scaler = fit_pca(X, n_components=3)
        result = transform_pca(X, pca, scaler)
        pd.testing.assert_index_equal(result.index, X.index)

    def test_numpy_input(self):
        X = _make_feature_matrix()
        pca, scaler = fit_pca(X, n_components=3)
        result = transform_pca(X.values, pca, scaler)
        assert result.shape[1] == 3


# ---------------------------------------------------------------------------
# Sparse PCA
# ---------------------------------------------------------------------------

class TestFitSparsePca:
    def test_returns_sparse_pca_and_scaler(self):
        from sklearn.decomposition import SparsePCA
        from sklearn.preprocessing import StandardScaler
        X = _make_feature_matrix()
        spca, scaler = fit_sparse_pca(X, n_components=3, alpha=2.0)
        assert isinstance(spca, SparsePCA)
        assert isinstance(scaler, StandardScaler)

    def test_n_components(self):
        X = _make_feature_matrix()
        spca, _ = fit_sparse_pca(X, n_components=4, alpha=2.0)
        assert spca.n_components == 4

    def test_sparse_loadings(self):
        """At least some loadings should be zero with a high alpha."""
        X = _make_feature_matrix(n_obs=80, n_vars=20)
        spca, _ = fit_sparse_pca(X, n_components=3, alpha=5.0)
        zero_fraction = (spca.components_ == 0).mean()
        assert zero_fraction > 0.0


class TestTransformSparsePca:
    def test_output_shape(self):
        X = _make_feature_matrix()
        spca, scaler = fit_sparse_pca(X, n_components=3, alpha=2.0)
        result = transform_sparse_pca(X, spca, scaler)
        assert result.shape == (len(X), 3)

    def test_column_names(self):
        X = _make_feature_matrix()
        spca, scaler = fit_sparse_pca(X, n_components=3, alpha=2.0)
        result = transform_sparse_pca(X, spca, scaler)
        assert list(result.columns) == ["SPC1", "SPC2", "SPC3"]

    def test_index_preserved(self):
        X = _make_feature_matrix()
        spca, scaler = fit_sparse_pca(X, n_components=3, alpha=2.0)
        result = transform_sparse_pca(X, spca, scaler)
        pd.testing.assert_index_equal(result.index, X.index)


class TestComponentLoadings:
    def test_shape(self):
        X = _make_feature_matrix()
        spca, _ = fit_sparse_pca(X, n_components=3, alpha=2.0)
        loadings = component_loadings(spca, X.columns.tolist())
        assert loadings.shape == (3, X.shape[1])

    def test_index_names(self):
        X = _make_feature_matrix()
        spca, _ = fit_sparse_pca(X, n_components=3, alpha=2.0)
        loadings = component_loadings(spca, X.columns.tolist())
        assert list(loadings.index) == ["SPC1", "SPC2", "SPC3"]
