"""Model 5: Kernel PCA + K-Means"""
import numpy as np
import pandas as pd
from sklearn.decomposition import KernelPCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, pairwise_distances


def fit_kernel_pca_kmeans(X, n_components_list=[5, 10, 15],
                          kernels=['rbf'], k_range=range(2, 7), 
                          n_init=20, max_iter=500,
                          random_state=42):
    """
    Kernel PCA + K-Means with grid search over n_components and kernels.
    If gamma is None, uses median heuristic for RBF.
    """
    # Median heuristic for RBF gamma
    dists = pairwise_distances(X.values, metric='sqeuclidean')
    median_gamma = 1.0 / np.median(dists[dists > 0])
    all_results = {}
    best_sil = -1
    best_config = None

    for kernel in kernels:
        for n_comp in n_components_list:
            gamma = median_gamma if kernel == 'rbf' else None
            try:
                kpca = KernelPCA(n_components=n_comp, kernel=kernel, gamma=gamma,
                                 random_state=random_state)
                Z = kpca.fit_transform(X.values)
            except Exception:
                continue

            Z_df = pd.DataFrame(Z, index=X.index,
                                columns=[f'KPC_{i+1}' for i in range(Z.shape[1])])

            for k in k_range:
                km = KMeans(n_clusters=k, n_init=n_init, max_iter=max_iter, random_state=random_state)
                labels = km.fit_predict(Z)
                sil = silhouette_score(Z, labels)

                config = (kernel, n_comp, k)
                all_results[config] = {
                    'model_kpca': kpca,
                    'model_km': km,
                    'labels': labels,
                    'Z': Z_df,
                    'silhouette': sil,
                    'kernel': kernel,
                    'n_components': n_comp,
                    'n_clusters': k,
                    'gamma': gamma,
                }

                if sil > best_sil:
                    best_sil = sil
                    best_config = config

    return all_results[best_config], all_results


def predict_regimes(model_result, X=None):
    labels = model_result['labels']
    Z = model_result['Z']
    return pd.Series(labels, index=Z.index, name='regime')
