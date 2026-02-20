"""
Standard PCA-based dimensionality reduction for FRED-MD features.

This module replicates the feature engineering approach in
Oliveira & Sandfelder (2025), who reduce the 127 FRED-MD variables
to 61 principal components before clustering.
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def fit_pca(
    X: pd.DataFrame | np.ndarray,
    n_components: int | float = 0.95,
    random_state: int = 42,
) -> tuple[PCA, StandardScaler]:
    """Fit a standard PCA on the macro feature matrix.

    Parameters
    ----------
    X:
        Standardized FRED-MD feature matrix (T × p).
    n_components:
        Number of components to keep, or a float in (0, 1) representing
        the fraction of variance to retain.  The paper uses 61 components.
    random_state:
        Random seed for reproducibility.

    Returns
    -------
    pca : sklearn.decomposition.PCA
        Fitted PCA object.
    scaler : sklearn.preprocessing.StandardScaler
        Fitted scaler (kept for out-of-sample projection).
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(np.asarray(X))

    pca = PCA(n_components=n_components, random_state=random_state)
    pca.fit(X_scaled)
    return pca, scaler


def transform_pca(
    X: pd.DataFrame | np.ndarray,
    pca: PCA,
    scaler: StandardScaler,
    index: pd.Index | None = None,
) -> pd.DataFrame:
    """Project new data into the pre-fitted PCA space.

    Parameters
    ----------
    X:
        Feature matrix with the same columns as the training data.
    pca:
        Fitted :class:`sklearn.decomposition.PCA` object.
    scaler:
        Fitted :class:`sklearn.preprocessing.StandardScaler` object.
    index:
        Optional DatetimeIndex to attach to the output DataFrame.

    Returns
    -------
    pd.DataFrame
        Principal component scores (T × n_components).
    """
    X_scaled = scaler.transform(np.asarray(X))
    scores = pca.transform(X_scaled)
    columns = [f"PC{i + 1}" for i in range(scores.shape[1])]
    if index is None and isinstance(X, pd.DataFrame):
        index = X.index
    return pd.DataFrame(scores, index=index, columns=columns)
