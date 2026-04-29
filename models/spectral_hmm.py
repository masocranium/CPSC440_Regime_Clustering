"""Model 6: SC-HMM (Spectral Clustering Hidden Markov Model)
Adapted from Zheng & Li (2021), Annals of Operations Research.
"""
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.linalg import eigh
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize, StandardScaler


def _compute_rolling_features(X, window_sizes=(5, 13),
                              stats=('mean', 'std', 'skew', 'kurt')):
    """Compute rolling window statistics for each feature.

    Parameters
    ----------
    X : pd.DataFrame
        Scaled feature matrix (rows = months, cols = macro indicators).
    window_sizes : iterable of int
        Rolling window lengths.
    stats : iterable of str
        Statistics to compute per window: 'mean', 'std', 'skew', 'kurt'.

    Returns
    -------
    pd.DataFrame
        Rolling features with NaN rows (from largest window) dropped.
        Index is the reduced DatetimeIndex.
    """
    stat_fn = {
        'mean': lambda r: r.mean(),
        'std': lambda r: r.std(),
        'skew': lambda r: r.skew(),
        'kurt': lambda r: r.kurt(),
        # Range/mean ratio guards against divide-by-zero when a window is flat.
        'min_max_ratio': lambda r: (r.max() - r.min()) / r.mean().abs().replace(0, np.nan),
    }

    parts = []
    for w in window_sizes:
        rolling = X.rolling(w)
        for s in stats:
            block = stat_fn[s](rolling)
            block.columns = [f"{col}_w{w}_{s}" for col in X.columns]
            parts.append(block)

    result = pd.concat(parts, axis=1)

    # Drop leading rows that lack a full window for the largest window size
    result = result.iloc[max(window_sizes) - 1:]

    # kurt/skew can produce NaN for near-constant windows; fill with 0
    result.fillna(0, inplace=True)

    return result


def _merge_short_regimes(labels, min_duration):
    """Absorb contiguous runs shorter than `min_duration` into the longer neighbor."""
    labels = np.asarray(labels).copy()
    if min_duration is None or min_duration <= 1 or len(labels) == 0:
        return labels
    changed = True
    while changed:
        changed = False
        runs = []
        start = 0
        for i in range(1, len(labels)):
            if labels[i] != labels[i - 1]:
                runs.append((start, i - 1, labels[start]))
                start = i
        runs.append((start, len(labels) - 1, labels[start]))
        for idx, (s, e, _) in enumerate(runs):
            if (e - s + 1) < min_duration:
                left_len = runs[idx - 1][1] - runs[idx - 1][0] + 1 if idx > 0 else -1
                right_len = runs[idx + 1][1] - runs[idx + 1][0] + 1 if idx + 1 < len(runs) else -1
                if left_len < 0 and right_len < 0:
                    continue
                labels[s:e + 1] = (runs[idx - 1][2] if left_len >= right_len else runs[idx + 1][2])
                changed = True
                break
    return labels


def _local_scaling_similarity(Z, local_scaling_k=7):
    """Compute local-scaling RBF similarity matrix (Zelnik-Manor & Perona 2004).

    W_ij = exp(-||z_i - z_j||^2 / (sigma_i * sigma_j))
    where sigma_i = distance from z_i to its K-th nearest neighbor.

    Parameters
    ----------
    Z : np.ndarray, shape (N, d)
        Feature matrix (PCA-reduced rolling features).
    local_scaling_k : int
        K-th nearest neighbor for local bandwidth.

    Returns
    -------
    np.ndarray, shape (N, N)
        Symmetric similarity matrix with zeros on diagonal.
    """
    D = squareform(pdist(Z, metric='euclidean'))
    N = D.shape[0]

    # sigma_i = distance to K-th nearest neighbor (excluding self)
    # Sort each row; index 0 is self (distance=0), index K is K-th neighbor
    sorted_dists = np.sort(D, axis=1)
    k_idx = min(local_scaling_k, N - 1)
    sigmas = sorted_dists[:, k_idx]

    # Guard against zero sigma (duplicate points)
    median_dist = np.median(D[D > 0]) if np.any(D > 0) else 1.0
    sigmas = np.maximum(sigmas, 1e-10 * median_dist)

    # W_ij = exp(-D_ij^2 / (sigma_i * sigma_j))
    sigma_outer = np.outer(sigmas, sigmas)
    W = np.exp(-D ** 2 / sigma_outer)

    # Zero diagonal (no self-similarity)
    np.fill_diagonal(W, 0.0)

    return W


def _laplacian_eigenvectors(W, max_k):
    """Compute eigenvectors of the random-walk Laplacian via the symmetric trick.

    Solves L_sym = I - D^{-1/2} W D^{-1/2} (symmetric), then converts
    eigenvectors to the random-walk basis via v_rw = D^{-1/2} v_sym.

    Parameters
    ----------
    W : np.ndarray, shape (N, N)
        Similarity matrix.
    max_k : int
        Number of eigenvectors to return.

    Returns
    -------
    all_eigenvalues : np.ndarray, shape (N,)
        Full spectrum sorted ascending (for eigengap analysis).
    V_rw : np.ndarray, shape (N, max_k)
        First max_k random-walk eigenvectors (UN-normalized rows).
    """
    N = W.shape[0]
    d = W.sum(axis=1)

    # D^{-1/2}, guarding against zero degree
    d_inv_sqrt = np.where(d > 0, 1.0 / np.sqrt(d), 0.0)

    # L_sym = I - D^{-1/2} W D^{-1/2}
    # Efficiently: (d_inv_sqrt_i * W_ij * d_inv_sqrt_j)
    W_norm = W * np.outer(d_inv_sqrt, d_inv_sqrt)
    L_sym = np.eye(N) - W_norm

    # Symmetric eigendecomposition (returns eigenvalues sorted ascending)
    all_eigenvalues, V_sym = eigh(L_sym)

    # Take first max_k eigenvectors (smallest eigenvalues)
    V_sym_k = V_sym[:, :max_k]

    # Convert to random-walk basis: v_rw = D^{-1/2} * v_sym
    V_rw = d_inv_sqrt[:, np.newaxis] * V_sym_k

    return all_eigenvalues, V_rw


def _estimate_hmm_params(labels, X_aligned):
    """Estimate HMM parameters empirically from spectral clustering labels.

    Parameters
    ----------
    labels : np.ndarray, shape (N,)
        Regime labels (0-indexed).
    X_aligned : pd.DataFrame
        Original scaled features aligned to the reduced index.

    Returns
    -------
    dict with keys 'transmat', 'startprob', 'means', 'covars'.
    """
    K = len(np.unique(labels))
    vals = X_aligned.values

    # Transition matrix: count consecutive transitions
    transmat = np.zeros((K, K))
    for t in range(len(labels) - 1):
        transmat[labels[t], labels[t + 1]] += 1

    # Normalize rows (uniform for regimes with no outgoing transitions)
    row_sums = transmat.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    transmat = transmat / row_sums

    # Start probabilities (one-hot from first observation)
    startprob = np.zeros(K)
    startprob[labels[0]] = 1.0

    # Conditional means and variances per regime
    means = np.zeros((K, vals.shape[1]))
    covars = np.zeros((K, vals.shape[1]))
    for k in range(K):
        mask = labels == k
        if mask.sum() > 0:
            means[k] = vals[mask].mean(axis=0)
            covars[k] = vals[mask].var(axis=0)

    return {
        'transmat': transmat,
        'startprob': startprob,
        'means': means,
        'covars': covars,
    }


def fit_spectral_hmm(X, window_sizes=(5, 13), stats=('mean', 'std', 'skew', 'kurt'),
                     pca_components=15, local_scaling_k=7,
                     temporal_weight_tau=None,
                     laplacian_type='random_walk',
                     n_eigenvectors=None,
                     eigengap_threshold=0.1,
                     min_regime_duration=None,
                     k_range=range(2, 7), random_state=42,
                     n_init_kmeans=20, max_iter_kmeans=500):
    """Fit SC-HMM on scaled feature data.

    Pipeline: rolling window features → standardize → PCA → local-scaling
    similarity → symmetric normalized Laplacian → eigenvectors → K-Means → HMM stats.

    Parameters
    ----------
    X : pd.DataFrame
        Scaled feature matrix from preprocess_data(use_pca=False).
    window_sizes : iterable of int
        Rolling window lengths for feature construction.
    stats : iterable of str
        Rolling statistics to compute.
    pca_components : int
        Number of PCA components before similarity computation.
    local_scaling_k : int
        K-th nearest neighbor for local bandwidth in similarity.
    k_range : iterable of int
        Number of regimes to try.
    random_state : int
        Random seed for PCA and K-Means.
    n_init_kmeans : int
        Number of K-Means random restarts.
    max_iter_kmeans : int
        Max iterations for K-Means.

    Returns
    -------
    (best_result, all_results) : tuple
        best_result: dict for the k with highest silhouette.
        all_results: dict keyed by k.
    """
    # Step 1: Rolling window features
    X_roll = _compute_rolling_features(X, window_sizes, stats)
    reduced_index = X_roll.index

    # Step 2: Standardize rolling features (critical — rolling stats span wildly
    # different scales, e.g. mean ~O(1) vs kurtosis ~O(10^5), which would make
    # PCA collapse to a single dominant component)
    scaler = StandardScaler()
    X_roll_scaled = scaler.fit_transform(X_roll.values)

    # Step 3: PCA reduction
    pca = PCA(n_components=pca_components, random_state=random_state)
    Z = pca.fit_transform(X_roll_scaled)
    Z_df = pd.DataFrame(Z, index=reduced_index,
                        columns=[f'SC_PC_{i+1}' for i in range(pca_components)])

    # Step 4: Local-scaling similarity, optionally tempered by time proximity.
    W = _local_scaling_similarity(Z, local_scaling_k)
    if temporal_weight_tau is not None and float(temporal_weight_tau) > 0:
        # Gaussian decay on index distance (months). Large tau => weak decay.
        t = np.arange(W.shape[0], dtype=float)
        dt = t[:, None] - t[None, :]
        T = np.exp(-(dt ** 2) / (2.0 * float(temporal_weight_tau) ** 2))
        W = W * T
        np.fill_diagonal(W, 0.0)

    # Step 5: Eigendecomposition. We compute enough eigenvectors to cover both
    # the eigengap heuristic and the largest candidate K.
    if laplacian_type != 'random_walk':
        # Only the symmetric-normalized Laplacian (converted to random-walk) is
        # implemented here. Accept the kwarg for config compatibility.
        pass
    max_k = max(k_range)
    eigen_cap = max(max_k, n_eigenvectors or 0, 10)
    all_eigenvalues, V_rw = _laplacian_eigenvectors(W, eigen_cap)

    # Optional eigengap heuristic: pick k where the gap in the first
    # `eigen_cap` eigenvalues first exceeds `eigengap_threshold`.
    eigengap_k = None
    if n_eigenvectors is None:
        gaps = np.diff(all_eigenvalues[:eigen_cap])
        for i, g in enumerate(gaps[1:], start=2):  # skip trivial gap[0]
            if g >= float(eigengap_threshold) and i in k_range:
                eigengap_k = i
                break

    # Step 6: K-Means on eigenvectors for each k, select by silhouette
    X_aligned = X.loc[reduced_index]

    results = {}
    for k in k_range:
        V_k = V_rw[:, :k]
        V_k_norm = normalize(V_k, norm='l2', axis=1)

        km = KMeans(n_clusters=k, n_init=n_init_kmeans,
                    max_iter=max_iter_kmeans, random_state=random_state)
        labels = km.fit_predict(V_k_norm)
        if min_regime_duration:
            labels = _merge_short_regimes(labels, int(min_regime_duration))
        sil = silhouette_score(V_k_norm, labels) if len(np.unique(labels)) > 1 else -1.0

        hmm_params = _estimate_hmm_params(labels, X_aligned)

        results[k] = {
            'labels': labels,
            'silhouette': sil,
            'n_clusters': k,
            'Z': Z_df,
            'eigenvalues': all_eigenvalues,
            'eigenvectors': V_k_norm,
            'model_pca': pca,
            'model_km': km,
            'transmat': hmm_params['transmat'],
            'startprob': hmm_params['startprob'],
            'means': hmm_params['means'],
            'covars': hmm_params['covars'],
        }

    # Prefer the eigengap-selected k when it falls inside k_range; otherwise
    # fall back to silhouette. This honors `n_eigenvectors: null` in configs.
    if eigengap_k is not None and eigengap_k in results:
        best_k = eigengap_k
    else:
        best_k = max(results, key=lambda k: results[k]['silhouette'])
    return results[best_k], results


def predict_regimes(model_result, X=None):
    """Return regime labels as a Series aligned to the reduced index."""
    labels = model_result['labels']
    index = model_result['Z'].index
    return pd.Series(labels, index=index, name='regime')


def get_eigengap(model_result, n_gaps=20):
    """Return eigengap values for the first n eigenvalues (for visualization)."""
    evals = model_result['eigenvalues']
    return np.diff(evals[:min(len(evals), n_gaps + 1)])
