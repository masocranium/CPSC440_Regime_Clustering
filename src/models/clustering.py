"""
Clustering models for macroeconomic regime detection.

Baseline (paper replication)
-----------------------------
* K-Means Clustering with a fixed number of clusters.

Proposed enhancements
---------------------
* Gaussian Mixture Model (GMM) with AIC / BIC-based component selection.
  GMM provides *soft* (probabilistic) cluster assignments and the
  information criteria give a principled way to choose the number of
  regimes rather than fixing it by hand.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture


def fit_kmeans(
    X: pd.DataFrame | np.ndarray,
    n_clusters: int = 5,
    random_state: int = 42,
    n_init: int = 20,
) -> KMeans:
    """Fit K-Means clustering on dimensionality-reduced macro features.

    Parameters
    ----------
    X:
        Feature matrix of PCA (or Sparse PCA / Autoencoder) scores
        (T × n_components).
    n_clusters:
        Number of regimes.  The paper uses 5.
    random_state:
        Random seed for reproducibility.
    n_init:
        Number of random initialisations to try.

    Returns
    -------
    sklearn.cluster.KMeans
        Fitted KMeans object.  Use ``.labels_`` for training-set regime
        assignments and ``.predict(X)`` for out-of-sample assignment.
    """
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=n_init)
    km.fit(np.asarray(X))
    return km


def fit_gmm(
    X: pd.DataFrame | np.ndarray,
    n_components: int = 5,
    covariance_type: str = "full",
    random_state: int = 42,
    n_init: int = 5,
) -> GaussianMixture:
    """Fit a Gaussian Mixture Model on dimensionality-reduced macro features.

    Parameters
    ----------
    X:
        Feature matrix (T × n_components).
    n_components:
        Number of Gaussian components (regimes).
    covariance_type:
        One of ``"full"``, ``"tied"``, ``"diag"``, ``"spherical"``.
        ``"full"`` allows each component its own covariance matrix.
    random_state:
        Random seed for reproducibility.
    n_init:
        Number of initialisations.

    Returns
    -------
    sklearn.mixture.GaussianMixture
        Fitted GMM.  Use ``.predict(X)`` for hard assignments and
        ``.predict_proba(X)`` for soft (probabilistic) assignments.
    """
    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        random_state=random_state,
        n_init=n_init,
    )
    gmm.fit(np.asarray(X))
    return gmm


def select_gmm_components(
    X: pd.DataFrame | np.ndarray,
    min_components: int = 2,
    max_components: int = 10,
    criterion: str = "bic",
    covariance_type: str = "full",
    random_state: int = 42,
) -> tuple[GaussianMixture, pd.DataFrame]:
    """Select the optimal number of GMM components via AIC or BIC.

    Parameters
    ----------
    X:
        Feature matrix (T × n_components).
    min_components, max_components:
        Range of component counts to evaluate.
    criterion:
        Information criterion to minimise: ``"aic"`` or ``"bic"``.
    covariance_type:
        GMM covariance type.
    random_state:
        Random seed.

    Returns
    -------
    best_gmm : sklearn.mixture.GaussianMixture
        The fitted GMM with the lowest criterion value.
    scores : pd.DataFrame
        DataFrame with columns ``["n_components", "aic", "bic"]`` for
        every candidate model — useful for plotting the elbow curve.
    """
    X_arr = np.asarray(X)
    records = []
    best_score = np.inf
    best_gmm: GaussianMixture | None = None

    for k in range(min_components, max_components + 1):
        gmm = GaussianMixture(
            n_components=k,
            covariance_type=covariance_type,
            random_state=random_state,
            n_init=5,
        )
        gmm.fit(X_arr)
        aic = gmm.aic(X_arr)
        bic = gmm.bic(X_arr)
        records.append({"n_components": k, "aic": aic, "bic": bic})

        score = aic if criterion == "aic" else bic
        if score < best_score:
            best_score = score
            best_gmm = gmm

    scores = pd.DataFrame(records)
    return best_gmm, scores


def assign_regimes(
    model: KMeans | GaussianMixture,
    X: pd.DataFrame | np.ndarray,
    index: pd.Index | None = None,
) -> pd.Series:
    """Assign regime labels using a pre-fitted clustering model.

    Parameters
    ----------
    model:
        Fitted :class:`~sklearn.cluster.KMeans` or
        :class:`~sklearn.mixture.GaussianMixture`.
    X:
        Feature matrix (T × n_components).
    index:
        Optional DatetimeIndex for the returned Series.

    Returns
    -------
    pd.Series
        Integer regime labels (0-indexed).
    """
    labels = model.predict(np.asarray(X))
    if index is None and isinstance(X, pd.DataFrame):
        index = X.index
    return pd.Series(labels, index=index, name="regime", dtype=int)
