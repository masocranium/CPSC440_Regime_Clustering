"""Model 2: PCA + Gaussian Mixture Model"""
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from copy import deepcopy


def fit_pca_gmm(Z, k_range=range(2, 7), random_state=42,
                covariance_type='full', n_init=5, max_iter=500):
    """
    Fit GMM on PCA-reduced data. Select k by BIC.
    Returns best model, all results.
    """
    results = {}
    for k in k_range:
        gmm = GaussianMixture(n_components=k, covariance_type=covariance_type,
                              n_init=n_init, max_iter=max_iter,
                              random_state=random_state)
        gmm.fit(Z.values)
        labels = gmm.predict(Z.values)
        probs = gmm.predict_proba(Z.values)
        sil = (silhouette_score(Z.values, labels)
               if len(np.unique(labels)) > 1 else float('nan'))
        results[k] = {
            'model': gmm,
            'labels': labels,
            'probabilities': probs,
            'silhouette': sil,
            'bic': gmm.bic(Z.values),
            'aic': gmm.aic(Z.values),
            'log_likelihood': gmm.score(Z.values) * len(Z),
            'converged': gmm.converged_,
            'n_iter': gmm.n_iter_,
        }

    best_k = min(results, key=lambda k: results[k]['bic'])
    return results[best_k], results


def get_regime_probabilities(model_result, Z):
    """Return regime probabilities as DataFrame."""
    probs = model_result['model'].predict_proba(Z.values)
    cols = [f'regime_{i}' for i in range(probs.shape[1])]
    return pd.DataFrame(probs, index=Z.index, columns=cols)


def predict_regimes(model_result, Z):
    labels = model_result['model'].predict(Z.values)
    return pd.Series(labels, index=Z.index, name='regime')


_ALLOWED_GMM_COV_TYPES = {"diag", "tied", "spherical", "full"}

def _normalize_covariance_types(value):
    if isinstance(value, str):
        cov_types = [value]
    elif isinstance(value, (list, tuple)):
        cov_types = list(value)
    else:
        raise ValueError(
            "gmm.covariance_type must be a string or a list of strings "
            f"(got {type(value).__name__})."
        )

    invalid = [c for c in cov_types if c not in _ALLOWED_GMM_COV_TYPES]
    if invalid:
        raise ValueError(
            f"Invalid GMM covariance_type value(s): {invalid}. "
            f"Allowed: {sorted(_ALLOWED_GMM_COV_TYPES)}"
        )

    # preserve order, remove duplicates
    seen = set()
    ordered_unique = []
    for c in cov_types:
        if c not in seen:
            ordered_unique.append(c)
            seen.add(c)
    return ordered_unique


def run_config(config, run_single_experiment):
    model_name = config["model"]["name"]

    if model_name == "gmm":
        gmm_params = deepcopy(config["model"].get("params", {}))
        cov_types = _normalize_covariance_types(gmm_params.get("covariance_type", "full"))

        # single value keeps prior behavior
        for cov_type in cov_types:
            run_cfg = deepcopy(config)
            run_cfg["model"]["params"] = deepcopy(gmm_params)
            run_cfg["model"]["params"]["covariance_type"] = cov_type

            # make run identity unique when sweeping covariance types
            base_run_name = run_cfg.get("run_name", "gmm")
            run_cfg["run_name"] = f"{base_run_name}__cov={cov_type}"

            # downstream code can build GaussianMixture safely with scalar covariance_type
            # Example builder path (if you instantiate here):
            # model = GaussianMixture(**run_cfg["model"]["params"])
            run_single_experiment(run_cfg)

        return

    run_single_experiment(config)
