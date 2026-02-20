"""
Sparse PCA dimensionality reduction for FRED-MD features.

Sparse PCA adds an l1 penalty to the standard PCA objective, forcing
each component to load on only a small subset of the original FRED-MD
variables.  This makes the resulting components more interpretable:
a component that loads only on "Output & Income" variables is clearly
an activity factor, whereas a dense PCA component mixes every category.

Reference:
    Zou, H., Hastie, T., & Tibshirani, R. (2006). Sparse principal
    component analysis. Journal of Computational and Graphical
    Statistics, 15(2), 265-286.
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import SparsePCA
from sklearn.preprocessing import StandardScaler


def fit_sparse_pca(
    X: pd.DataFrame | np.ndarray,
    n_components: int = 61,
    alpha: float = 1.0,
    random_state: int = 42,
    n_jobs: int = -1,
) -> tuple[SparsePCA, StandardScaler]:
    """Fit Sparse PCA on the macro feature matrix.

    Parameters
    ----------
    X:
        Standardized FRED-MD feature matrix (T × p).
    n_components:
        Number of sparse components.  Defaults to 61 to match the paper.
    alpha:
        Sparsity-controlling regularization coefficient.  Larger values
        produce sparser (more interpretable) components.
    random_state:
        Random seed for reproducibility.
    n_jobs:
        Number of parallel jobs for the dictionary learning step.

    Returns
    -------
    sparse_pca : sklearn.decomposition.SparsePCA
        Fitted SparsePCA object.
    scaler : sklearn.preprocessing.StandardScaler
        Fitted scaler (kept for out-of-sample projection).
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(np.asarray(X))

    sparse_pca = SparsePCA(
        n_components=n_components,
        alpha=alpha,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    sparse_pca.fit(X_scaled)
    return sparse_pca, scaler


def transform_sparse_pca(
    X: pd.DataFrame | np.ndarray,
    sparse_pca: SparsePCA,
    scaler: StandardScaler,
    index: pd.Index | None = None,
) -> pd.DataFrame:
    """Project new data into the pre-fitted Sparse PCA space.

    Parameters
    ----------
    X:
        Feature matrix with the same columns as the training data.
    sparse_pca:
        Fitted :class:`sklearn.decomposition.SparsePCA` object.
    scaler:
        Fitted :class:`sklearn.preprocessing.StandardScaler` object.
    index:
        Optional DatetimeIndex to attach to the output DataFrame.

    Returns
    -------
    pd.DataFrame
        Sparse component scores (T × n_components).
    """
    X_scaled = scaler.transform(np.asarray(X))
    scores = sparse_pca.transform(X_scaled)
    columns = [f"SPC{i + 1}" for i in range(scores.shape[1])]
    if index is None and isinstance(X, pd.DataFrame):
        index = X.index
    return pd.DataFrame(scores, index=index, columns=columns)


def component_loadings(
    sparse_pca: SparsePCA,
    feature_names: list[str],
) -> pd.DataFrame:
    """Return the loading matrix as a tidy DataFrame.

    Parameters
    ----------
    sparse_pca:
        Fitted :class:`sklearn.decomposition.SparsePCA` object.
    feature_names:
        Original FRED-MD variable names (length p).

    Returns
    -------
    pd.DataFrame
        Shape (n_components × p) loadings matrix with interpretable
        column labels.  Zero entries indicate variables unused by that
        component.
    """
    components = pd.DataFrame(
        sparse_pca.components_,
        index=[f"SPC{i + 1}" for i in range(sparse_pca.n_components)],
        columns=feature_names,
    )
    return components
