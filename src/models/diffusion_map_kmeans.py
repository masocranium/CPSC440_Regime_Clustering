"""Model 8: Diffusion Map + K-Means.

Multi-step nonlinear graph embedding (Coifman & Lafon 2006). An RBF kernel on
pairwise Euclidean distances is anisotropy-corrected and normalized into a
Markov transition matrix P. Its eigendecomposition gives diffusion coordinates
Ψ_t(x_i) = λ_i^t · v_i, which are Euclidean in the "diffusion distance" sense
— neighbors connected by many high-probability paths land close.

K-Means on these coordinates recovers regimes that respect multi-step
connectivity of the macro state space rather than only immediate neighbors
(the 1-step view taken by Laplacian eigenmaps / SC-HMM). Complements PCA+KMeans
(linear variance) and KernelPCA+KMeans (1-step RKHS) with a genuinely multi-step
graph view.
"""
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, pairwise_distances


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


def _diffusion_coordinates(X, n_components, alpha, t, epsilon):
    """Return (coords, eigenvalues, epsilon_used) for the anisotropic diffusion map."""
    sq_dists = pairwise_distances(X, metric='sqeuclidean')

    # Median-heuristic bandwidth on squared distances when unspecified.
    if epsilon is None:
        positive = sq_dists[sq_dists > 0]
        epsilon = float(np.median(positive)) if positive.size else 1.0

    K = np.exp(-sq_dists / epsilon)

    # Anisotropy correction (Coifman & Lafon α): α=1 → Laplace-Beltrami,
    # α=0.5 → Fokker-Planck diffusion, α=0 → graph Laplacian.
    if alpha > 0:
        d_k = K.sum(axis=1)
        d_k = np.where(d_k > 0, d_k, 1.0)
        K_alpha = K / (np.outer(d_k, d_k) ** alpha)
    else:
        K_alpha = K

    # Symmetric conjugate P_sym = D^{-1/2} K_alpha D^{-1/2} shares eigenvalues
    # with P = D^{-1} K_alpha and is numerically stable for eigh.
    d_alpha = K_alpha.sum(axis=1)
    d_alpha = np.where(d_alpha > 0, d_alpha, 1.0)
    d_inv_sqrt = 1.0 / np.sqrt(d_alpha)
    P_sym = K_alpha * np.outer(d_inv_sqrt, d_inv_sqrt)
    P_sym = 0.5 * (P_sym + P_sym.T)

    eigenvalues, V_sym = eigh(P_sym)
    # eigh returns ascending; flip so index 0 is the trivial top eigenvalue.
    eigenvalues = eigenvalues[::-1]
    V_sym = V_sym[:, ::-1]

    # Right eigenvectors of P: ψ = D^{-1/2} v.
    V_rw = d_inv_sqrt[:, np.newaxis] * V_sym

    # Drop the trivial constant eigenvector (≈1) and diffuse the rest.
    psi = V_rw[:, 1:n_components + 1]
    lambdas = eigenvalues[1:n_components + 1]
    coords = psi * (lambdas ** t)

    return coords, eigenvalues, epsilon


def fit_diffusion_map_kmeans(X, n_components_list=(5, 10, 15),
                             alpha=1.0, t=1, epsilon=None,
                             k_range=range(2, 7), n_init=20, max_iter=500,
                             random_state=42, min_regime_duration=None):
    """Grid over (n_components, k). Select by silhouette on diffusion coordinates.

    Parameters
    ----------
    n_components_list : iterable of int
        Diffusion coordinate dimensions to try.
    alpha : float
        Anisotropy parameter. 1.0 → Laplace-Beltrami (default).
    t : int
        Diffusion time; scales each coordinate by λ_i^t.
    epsilon : float or None
        RBF bandwidth on squared distances. None → median heuristic.
    min_regime_duration : int or None
        Post-process K-Means labels by absorbing runs shorter than this.
    """
    sq_dists = pairwise_distances(X.values, metric='sqeuclidean')
    if epsilon is None:
        positive = sq_dists[sq_dists > 0]
        epsilon_used = float(np.median(positive)) if positive.size else 1.0
    else:
        epsilon_used = float(epsilon)

    # Compute the max needed eigenvectors once and slice for smaller n_components.
    max_nc = int(max(n_components_list))
    coords_full, eigenvalues, _ = _diffusion_coordinates(
        X.values, n_components=max_nc, alpha=alpha, t=t, epsilon=epsilon_used)

    all_results = {}
    best_sil = -np.inf
    best_config = None

    for n_comp in n_components_list:
        coords = coords_full[:, :n_comp]
        Z_df = pd.DataFrame(coords, index=X.index,
                            columns=[f'DC_{i + 1}' for i in range(n_comp)])

        for k in k_range:
            km = KMeans(n_clusters=k, n_init=n_init, max_iter=max_iter,
                        random_state=random_state)
            raw_labels = km.fit_predict(coords)
            labels = raw_labels
            if min_regime_duration:
                merged = _merge_short_regimes(raw_labels, int(min_regime_duration))
                # Diffusion map often puts crisis months in their own tiny
                # regimes; if merging would collapse everything to one label,
                # fall back to unmerged so the grid point remains usable.
                if len(np.unique(merged)) >= 2:
                    labels = merged
            if len(np.unique(labels)) < 2:
                continue
            sil = silhouette_score(coords, labels)

            config = (n_comp, k)
            all_results[config] = {
                'model_km': km,
                'labels': labels,
                'silhouette': sil,
                'n_clusters': k,
                'Z': Z_df,
                'eigenvalues': eigenvalues,
                'epsilon': epsilon_used,
                'alpha': alpha,
                't': t,
                'n_components': n_comp,
            }

            if sil > best_sil:
                best_sil = sil
                best_config = config

    if best_config is None:
        raise RuntimeError("DiffusionMap + KMeans grid produced no valid configurations")

    return all_results[best_config], all_results


def predict_regimes(model_result, X=None):
    labels = model_result['labels']
    Z = model_result['Z']
    return pd.Series(labels, index=Z.index, name='regime')
