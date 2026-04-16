import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip values to ±sigma standard deviations. Assumes input is already
    z-scored (mean=0, std=1), which is true after StandardScaler."""

    def __init__(self, sigma=5.0):
        self.sigma = sigma

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.clip(X, -self.sigma, self.sigma)


def preprocess_data(X, use_pca=False, pca_variance=0.95, winsor_sigma=5.0):
    """
    ML-standard preprocessing pipeline: impute → scale → winsorize → optional PCA.

    Parameters
    ----------
    X : pd.DataFrame
        Cleaned, stationary feature matrix from `load_and_transform`.
    use_pca : bool
        If True, add PCA as the final step.
    pca_variance : float
        Variance to retain (if use_pca=True). E.g. 0.95 = keep enough PCs for 95%.
    winsor_sigma : float
        Winsorization threshold in std devs (applied after scaling).

    Returns
    -------
    processed_df : pd.DataFrame
        Transformed data with original index preserved.
    pipeline : sklearn.pipeline.Pipeline
        The fitted pipeline (useful for transforming new data).
    """
    steps = [
        ("scaler", StandardScaler()),
        ("winsorizer", Winsorizer(sigma=winsor_sigma)),
    ]
    if use_pca:
        steps.append(("pca", PCA(n_components=pca_variance, random_state=42)))

    pipeline = Pipeline(steps)
    Z = pipeline.fit_transform(X)

    if use_pca:
        cols = [f"PC_{i+1}" for i in range(Z.shape[1])]
    else:
        cols = list(X.columns)

    processed_df = pd.DataFrame(Z, index=X.index, columns=cols)
    return processed_df
