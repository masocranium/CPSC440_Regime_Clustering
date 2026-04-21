"""Model 5: Kernel PCA + K-Means"""
import numpy as np
import pandas as pd
from sklearn.decomposition import KernelPCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, pairwise_distances


def _merge_short_regimes(labels, min_duration):
    """Merge regimes shorter than `min_duration` into the adjacent (longer) regime.

    Operates on the sequence of contiguous runs; each run shorter than
    `min_duration` is absorbed by whichever neighboring run is longer
    (or the only neighbor if at an endpoint).
    """
    labels = np.asarray(labels).copy()
    if min_duration is None or min_duration <= 1 or len(labels) == 0:
        return labels

    changed = True
    while changed:
        changed = False
        # Identify contiguous runs
        runs = []
        start = 0
        for i in range(1, len(labels)):
            if labels[i] != labels[i - 1]:
                runs.append((start, i - 1, labels[start]))
                start = i
        runs.append((start, len(labels) - 1, labels[start]))

        for idx, (s, e, lab) in enumerate(runs):
            if (e - s + 1) < min_duration:
                left_len = runs[idx - 1][1] - runs[idx - 1][0] + 1 if idx > 0 else -1
                right_len = runs[idx + 1][1] - runs[idx + 1][0] + 1 if idx + 1 < len(runs) else -1
                if left_len < 0 and right_len < 0:
                    continue
                if left_len >= right_len:
                    labels[s:e + 1] = runs[idx - 1][2]
                else:
                    labels[s:e + 1] = runs[idx + 1][2]
                changed = True
                break
    return labels


def fit_kernel_pca_kmeans(X, n_components_list=(5, 10, 15),
                          kernels=('rbf',), k_range=range(2, 7),
                          n_init=20, max_iter=500,
                          random_state=42,
                          gamma_strategy='median',
                          gamma_multipliers=(1.0,),
                          poly_degree=3,
                          min_regime_duration=None):
    """
    Kernel PCA + K-Means with grid search over (kernel, n_components, gamma, k).

    gamma_strategy:
      - 'median': use 1/median(pairwise sq-dist) for RBF (single candidate).
      - 'grid'  : multiply the median heuristic by each `gamma_multipliers`.
      Poly/sigmoid kernels ignore gamma_strategy and take gamma=None (sklearn default).

    min_regime_duration: optional post-processing that merges regimes shorter
    than this many observations into a neighbor, used to suppress flickering.
    """
    dists = pairwise_distances(X.values, metric='sqeuclidean')
    median_gamma = 1.0 / np.median(dists[dists > 0])
    if gamma_strategy == 'grid':
        rbf_gammas = [median_gamma * float(m) for m in gamma_multipliers]
    else:
        rbf_gammas = [median_gamma]

    all_results = {}
    best_sil = -1
    best_config = None

    for kernel in kernels:
        gamma_candidates = rbf_gammas if kernel == 'rbf' else [None]
        for gamma in gamma_candidates:
            for n_comp in n_components_list:
                try:
                    kpca_kwargs = dict(n_components=n_comp, kernel=kernel, gamma=gamma,
                                       random_state=random_state)
                    if kernel == 'poly':
                        kpca_kwargs['degree'] = poly_degree
                    kpca = KernelPCA(**kpca_kwargs)
                    Z = kpca.fit_transform(X.values)
                except Exception:
                    continue

                Z_df = pd.DataFrame(Z, index=X.index,
                                    columns=[f'KPC_{i+1}' for i in range(Z.shape[1])])

                for k in k_range:
                    km = KMeans(n_clusters=k, n_init=n_init, max_iter=max_iter,
                                random_state=random_state)
                    labels = km.fit_predict(Z)
                    if min_regime_duration:
                        labels = _merge_short_regimes(labels, int(min_regime_duration))
                    if len(np.unique(labels)) < 2:
                        continue
                    sil = silhouette_score(Z, labels)

                    config = (kernel, n_comp, gamma, k)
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
                        'poly_degree': poly_degree if kernel == 'poly' else None,
                    }

                    if sil > best_sil:
                        best_sil = sil
                        best_config = config

    if best_config is None:
        raise RuntimeError("KernelPCA + KMeans grid produced no valid configurations")

    return all_results[best_config], all_results


def predict_regimes(model_result, X=None):
    labels = model_result['labels']
    Z = model_result['Z']
    return pd.Series(labels, index=Z.index, name='regime')
