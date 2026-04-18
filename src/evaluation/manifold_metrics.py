"""Layer 1 — Manifold Quality Metrics.

Trustworthiness, continuity, co-ranking Q_NX / R_NX / LCMC, plus
domain-specific temporal checks (smoothness, autocorrelation, NBER cluster
silhouette in the embedding space). All metrics compare the high-dimensional
preprocessed feature space X against a low-dimensional embedding Z.

See README Section 4.2. Implementations follow Lee & Verleysen (2009) and
Venna et al. (2010). Trustworthiness uses scikit-learn's reference
implementation; continuity is the dual measure computed here.
"""
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.manifold import trustworthiness as sk_trustworthiness
from sklearn.metrics import silhouette_score


def _rank_matrix(D):
    """Return per-row neighbour ranks (rank 0 is self).

    Ranks are 0-indexed so rank[i, j] = r means j is the r-th nearest
    neighbour of i (with i itself at rank 0).
    """
    N = D.shape[0]
    order = np.argsort(D, axis=1)
    ranks = np.empty_like(order)
    ranks[np.arange(N)[:, None], order] = np.arange(N)
    return ranks


def trustworthiness(X, Z, k=15):
    """Wrapper around sklearn.manifold.trustworthiness with array coercion."""
    X_np = X.values if hasattr(X, 'values') else np.asarray(X)
    Z_np = Z.values if hasattr(Z, 'values') else np.asarray(Z)
    return float(sk_trustworthiness(X_np, Z_np, n_neighbors=k))


def continuity(X, Z, k=15):
    """Dual of trustworthiness — penalises true neighbours pushed far away
    in the embedding. Formula from Venna & Kaski (2001).
    """
    X_np = X.values if hasattr(X, 'values') else np.asarray(X)
    Z_np = Z.values if hasattr(Z, 'values') else np.asarray(Z)

    D_high = squareform(pdist(X_np))
    D_low = squareform(pdist(Z_np))
    rank_high = _rank_matrix(D_high)
    rank_low = _rank_matrix(D_low)

    N = X_np.shape[0]
    penalty = 0.0
    for i in range(N):
        # True k-NN in high-dim (skip self at rank 0)
        true_nn = np.argsort(D_high[i])[1:k + 1]
        for j in true_nn:
            r_low = rank_low[i, j]
            if r_low > k:
                penalty += r_low - k

    norm = 2.0 / (N * k * (2 * N - 3 * k - 1)) if N > (3 * k + 1) / 2 else 0.0
    return float(1.0 - norm * penalty) if norm > 0 else float('nan')


def _coranking_matrix(X, Z):
    """Co-ranking matrix Q (Lee & Verleysen 2009).

    Q[k, l] = number of pairs (i, j) with high-dim rank k and low-dim rank l
    (1-indexed ranks, so size is (N-1) x (N-1)).
    """
    X_np = X.values if hasattr(X, 'values') else np.asarray(X)
    Z_np = Z.values if hasattr(Z, 'values') else np.asarray(Z)
    D_high = squareform(pdist(X_np))
    D_low = squareform(pdist(Z_np))
    rank_high = _rank_matrix(D_high)
    rank_low = _rank_matrix(D_low)
    N = X_np.shape[0]

    # Drop the self-rank (rank 0) — off-diagonal only
    mask = ~np.eye(N, dtype=bool)
    rh = rank_high[mask]  # 1..N-1
    rl = rank_low[mask]

    Q, _, _ = np.histogram2d(
        rh, rl,
        bins=[np.arange(1, N + 1), np.arange(1, N + 1)],
    )
    return Q


def q_nx_curve(X, Z, ks=(5, 10, 15, 20, 30, 50)):
    """Q_NX(K) — fraction of K-nearest neighbours preserved, for each K.

    Returns a dict {k: q_nx_value}.
    """
    Q = _coranking_matrix(X, Z)
    N = Q.shape[0] + 1  # co-ranking is (N-1) x (N-1)
    out = {}
    for k in ks:
        if k >= N - 1:
            out[int(k)] = float('nan')
            continue
        # Q_NX(K) = sum of Q[i<=K, j<=K] / (K * N)
        block = Q[:k, :k].sum()
        out[int(k)] = float(block / (k * N))
    return out


def r_nx_curve(X, Z, ks=(5, 10, 15, 20, 30, 50)):
    """R_NX(K) — Q_NX rescaled so 0 = random, 1 = perfect preservation.

    R_NX(K) = ((N-1) * Q_NX(K) - K) / (N - 1 - K)
    """
    q = q_nx_curve(X, Z, ks)
    X_np = X.values if hasattr(X, 'values') else np.asarray(X)
    N = X_np.shape[0]
    out = {}
    for k, qv in q.items():
        denom = (N - 1 - k)
        if denom <= 0 or np.isnan(qv):
            out[k] = float('nan')
        else:
            out[k] = float(((N - 1) * qv - k) / denom)
    return out


def lcmc_curve(X, Z, ks=(5, 10, 15, 20, 30, 50)):
    """LCMC(K) = Q_NX(K) - K/(N-1). Positive => above random baseline."""
    q = q_nx_curve(X, Z, ks)
    X_np = X.values if hasattr(X, 'values') else np.asarray(X)
    N = X_np.shape[0]
    return {k: float(v - k / (N - 1)) for k, v in q.items()}


def temporal_smoothness(Z):
    """Mean consecutive-step distance in embedding space.

    Lower = more temporally coherent trajectory. Invariant to permutations
    of rows would break this — we rely on the DataFrame index being
    monotonic increasing (true for FRED-MD).
    """
    Z_np = Z.values if hasattr(Z, 'values') else np.asarray(Z)
    diffs = np.diff(Z_np, axis=0)
    return float(np.mean(np.linalg.norm(diffs, axis=1)))


def temporal_autocorrelation(Z):
    """Mean lag-1 Pearson autocorrelation across embedding dimensions."""
    Z_np = Z.values if hasattr(Z, 'values') else np.asarray(Z)
    corrs = []
    for d in range(Z_np.shape[1]):
        col = Z_np[:, d]
        if col.std() < 1e-12:
            continue
        c = np.corrcoef(col[:-1], col[1:])[0, 1]
        if not np.isnan(c):
            corrs.append(c)
    return float(np.mean(corrs)) if corrs else float('nan')


def nber_embedding_silhouette(Z, nber_labels):
    """Silhouette of NBER recession/expansion labels in the embedding space.

    High => NBER states are already geometrically separated pre-clustering.
    """
    Z_np = Z.values if hasattr(Z, 'values') else np.asarray(Z)
    y = np.asarray(nber_labels)
    if len(np.unique(y)) < 2:
        return float('nan')
    return float(silhouette_score(Z_np, y))


def compute_all(X, Z, nber_labels=None, ks=(5, 10, 15, 20, 30, 50)):
    """Bundle every Layer 1 metric into a single dict for DB persistence.

    Returns
    -------
    dict keyed by metric name with scalar values; `q_nx`, `r_nx`, `lcmc`,
    `trustworthiness_curve`, `continuity_curve` hold the full k-sweep as
    nested dicts (persisted as JSON `metric_extra`).
    """
    Z_np = Z.values if hasattr(Z, 'values') else np.asarray(Z)
    X_np = X.values if hasattr(X, 'values') else np.asarray(X)

    # Align X to Z's index if X is a DataFrame with extra rows (e.g., SC-HMM)
    if hasattr(X, 'loc') and hasattr(Z, 'index'):
        X_np = X.loc[Z.index].values

    trust_curve = {int(k): trustworthiness(X_np, Z_np, k=k) for k in ks}
    cont_curve = {int(k): continuity(X_np, Z_np, k=k) for k in ks}
    q = q_nx_curve(X_np, Z_np, ks)
    r = r_nx_curve(X_np, Z_np, ks)
    lcmc = lcmc_curve(X_np, Z_np, ks)

    k_ref = 15 if 15 in trust_curve else list(trust_curve.keys())[len(trust_curve) // 2]

    out = {
        'trustworthiness': (trust_curve[k_ref], {'curve': trust_curve, 'k_ref': k_ref}),
        'continuity': (cont_curve[k_ref], {'curve': cont_curve, 'k_ref': k_ref}),
        'q_nx': (q[k_ref], {'curve': q, 'k_ref': k_ref}),
        'r_nx': (r[k_ref], {'curve': r, 'k_ref': k_ref}),
        'lcmc': (lcmc[k_ref], {'curve': lcmc, 'k_ref': k_ref}),
        'temporal_smoothness': (temporal_smoothness(Z_np), None),
        'temporal_autocorrelation': (temporal_autocorrelation(Z_np), None),
    }
    if nber_labels is not None:
        y_aligned = np.asarray(nber_labels)
        if len(y_aligned) == Z_np.shape[0]:
            out['nber_embedding_silhouette'] = (
                nber_embedding_silhouette(Z_np, y_aligned), None)
    return out
