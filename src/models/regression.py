"""
Supervised regression models for mapping macro regimes to asset returns.

Baseline (paper replication)
-----------------------------
* Ridge Regression: maps regime-conditioned macro features to forward
  ETF returns.

Proposed enhancements
---------------------
* Elastic Net: combines l1 + l2 penalties for automatic feature selection
  among PCA / Sparse-PCA components.
* Regime-Specific Random Forests: trains a separate Random Forest for each
  detected regime, capturing non-linear return dynamics that vary across
  macro states.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, ElasticNetCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit


def fit_ridge(
    X: pd.DataFrame | np.ndarray,
    y: pd.DataFrame | np.ndarray,
    alpha: float = 1.0,
) -> Ridge:
    """Fit a Ridge regression model.

    This replicates the baseline supervised learning step from
    Oliveira & Sandfelder (2025), where regime-conditioned PCA scores
    are used to predict forward portfolio returns.

    Parameters
    ----------
    X:
        Feature matrix (T × n_features) — typically PCA scores or
        regime dummy variables concatenated with macro features.
    y:
        Target return matrix (T × n_assets) or vector (T,).
    alpha:
        Ridge regularisation strength.  Larger values shrink coefficients
        more aggressively.

    Returns
    -------
    sklearn.linear_model.Ridge
        Fitted Ridge model.
    """
    model = Ridge(alpha=alpha)
    model.fit(np.asarray(X), np.asarray(y))
    return model


def fit_elastic_net(
    X: pd.DataFrame | np.ndarray,
    y: pd.DataFrame | np.ndarray,
    l1_ratio: list[float] | None = None,
    cv: int = 5,
    random_state: int = 42,
) -> ElasticNetCV:
    """Fit an Elastic Net model with cross-validated hyperparameter selection.

    Elastic Net combines l1 (Lasso) and l2 (Ridge) penalties.  It performs
    automatic feature selection on the PCA components, discarding those that
    are noisy or irrelevant to future returns, while retaining the grouping
    benefit of Ridge.

    Parameters
    ----------
    X:
        Feature matrix (T × n_features).
    y:
        Target return vector (T,).  For multi-asset targets call this
        function once per asset column.
    l1_ratio:
        List of l1-to-l2 mixing ratios to search over.  A value of 1.0
        corresponds to pure Lasso; 0.0 to pure Ridge.
    cv:
        Number of cross-validation folds (uses :class:`TimeSeriesSplit`
        to respect temporal ordering).
    random_state:
        Random seed for reproducibility.

    Returns
    -------
    sklearn.linear_model.ElasticNetCV
        Fitted ElasticNetCV model with ``.alpha_`` and ``.l1_ratio_``
        attributes set to the best hyperparameters found.
    """
    l1_ratio = l1_ratio or [0.1, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0]
    tscv = TimeSeriesSplit(n_splits=cv)
    model = ElasticNetCV(
        l1_ratio=l1_ratio,
        cv=tscv,
        random_state=random_state,
        max_iter=5000,
    )
    model.fit(np.asarray(X), np.asarray(y).ravel())
    return model


def fit_regime_random_forests(
    X: pd.DataFrame | np.ndarray,
    y: pd.DataFrame | np.ndarray,
    regimes: pd.Series | np.ndarray,
    n_estimators: int = 200,
    max_depth: int | None = None,
    random_state: int = 42,
) -> dict[int, RandomForestRegressor]:
    """Train one Random Forest per detected regime.

    Each model captures the non-linear relationship between macro
    features and asset returns that is specific to a particular
    macroeconomic state (e.g., "Expansion", "Stagflationary Pressure").

    Parameters
    ----------
    X:
        Feature matrix (T × n_features).
    y:
        Target return matrix (T × n_assets) or vector (T,).
    regimes:
        Integer regime label for each observation (length T).
    n_estimators:
        Number of trees in each forest.
    max_depth:
        Maximum tree depth.  ``None`` means nodes are expanded until
        all leaves are pure or contain fewer than 2 samples.
    random_state:
        Random seed for reproducibility.

    Returns
    -------
    dict[int, RandomForestRegressor]
        Mapping from regime label to the fitted Random Forest for that
        regime.  Regimes with fewer than ``n_estimators`` observations
        fall back to a shallow forest (``max_depth=3``).
    """
    X_arr = np.asarray(X)
    y_arr = np.asarray(y)
    regime_arr = np.asarray(regimes).ravel()

    models: dict[int, RandomForestRegressor] = {}
    for label in np.unique(regime_arr):
        mask = regime_arr == label
        X_r, y_r = X_arr[mask], y_arr[mask]

        # Fall back to a shallower model when data are scarce.
        effective_depth = max_depth if mask.sum() >= 50 else 3
        rf = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=effective_depth,
            random_state=random_state,
            n_jobs=-1,
        )
        rf.fit(X_r, y_r)
        models[int(label)] = rf

    return models


def predict_returns(
    X: pd.DataFrame | np.ndarray,
    regimes: pd.Series | np.ndarray,
    models: dict[int, RandomForestRegressor] | Ridge | ElasticNetCV,
    index: pd.Index | None = None,
) -> pd.DataFrame:
    """Generate return predictions using a fitted model or regime-specific models.

    Parameters
    ----------
    X:
        Feature matrix (T × n_features).
    regimes:
        Integer regime labels (length T).  Only used when ``models`` is
        a ``dict`` of regime-specific models.
    models:
        Either a single ``Ridge`` / ``ElasticNetCV`` model (applied to
        all observations) or a ``dict`` mapping regime labels to
        ``RandomForestRegressor`` objects.
    index:
        Optional DatetimeIndex for the output DataFrame.

    Returns
    -------
    pd.DataFrame
        Predicted returns (T × n_assets).
    """
    X_arr = np.asarray(X)
    regime_arr = np.asarray(regimes).ravel()

    if isinstance(models, dict):
        preds = np.zeros((X_arr.shape[0], next(iter(models.values())).n_outputs_))
        for label, model in models.items():
            mask = regime_arr == label
            if mask.any():
                preds[mask] = model.predict(X_arr[mask])
    else:
        preds = models.predict(X_arr)

    if preds.ndim == 1:
        preds = preds.reshape(-1, 1)

    if index is None and isinstance(X, pd.DataFrame):
        index = X.index
    return pd.DataFrame(preds, index=index)
