"""Model 1: PCA + K-Means (Baseline)"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def fit_pca_kmeans(Z, k_range=range(2, 7), random_state=42, n_init=20, max_iter=500):
    """
    Fit K-Means on PCA-reduced data for multiple k values.
    Returns best model (by silhouette), all results.
    """
    results = {}
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=n_init, max_iter=max_iter, random_state=random_state)
        labels = km.fit_predict(Z.values)
        sil = silhouette_score(Z.values, labels)
        results[k] = {
            'model': km,
            'labels': labels,
            'inertia': km.inertia_,
            'silhouette': sil,
            'centroids': km.cluster_centers_,
            'n_iter': km.n_iter_,
        }

    best_k = max(results, key=lambda k: results[k]['silhouette'])
    return results[best_k], results


def predict_regimes(model_result, Z):
    """Return regime labels as a Series aligned to Z's index."""
    labels = model_result['model'].predict(Z.values)
    return pd.Series(labels, index=Z.index, name='regime')
