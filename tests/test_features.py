"""Smoke tests — verify that all public symbols are importable."""

import pytest


def test_import_pca():
    from src.features.pca import fit_pca, transform_pca
    assert callable(fit_pca)
    assert callable(transform_pca)


def test_import_sparse_pca():
    from src.features.sparse_pca import fit_sparse_pca, transform_sparse_pca, component_loadings
    assert callable(fit_sparse_pca)
    assert callable(transform_sparse_pca)
    assert callable(component_loadings)


def test_import_autoencoder():
    from src.features.autoencoder import Autoencoder
    ae = Autoencoder(latent_dim=10)
    assert ae.latent_dim == 10


def test_functions_raise_not_implemented():
    import numpy as np
    from src.features.pca import fit_pca, transform_pca
    from src.features.sparse_pca import fit_sparse_pca
    from src.features.autoencoder import Autoencoder

    X = np.random.randn(20, 5)
    with pytest.raises(NotImplementedError):
        fit_pca(X)
    with pytest.raises(NotImplementedError):
        fit_sparse_pca(X)
    with pytest.raises(NotImplementedError):
        Autoencoder().fit(X)
