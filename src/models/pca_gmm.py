"""Model 2: PCA + Gaussian Mixture Model"""
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score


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
