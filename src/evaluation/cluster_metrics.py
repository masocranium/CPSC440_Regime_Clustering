"""Layer 2 — Cluster Validity Metrics.

Internal metrics (silhouette, Davies-Bouldin, Calinski-Harabasz) + external
metrics against one or more binary ground truths (NBER, OECD CLI Bry-Boschan).
ARI, AMI, V-measure / homogeneity / completeness, Fowlkes-Mallows. See README §4.3.

Because our models output multi-regime labels while ground truths are binary,
we also provide a majority-vote binarisation (map each regime to recession-like
vs. expansion-like based on GT overlap) for the external comparison.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    adjusted_mutual_info_score,
    v_measure_score,
    homogeneity_score,
    completeness_score,
    fowlkes_mallows_score,
)


def binarize_by_gt_majority(labels, gt):
    """Map each regime label to {0, 1} by relative ground-truth overlap.

    A regime is flagged "recession-like" if its GT-positive share is above
    the overall base rate (≈14% for NBER in FRED-MD 1959-2023). Using a fixed
    50% threshold would leave every regime unlabeled whenever no single
    cluster is majority-recession, which is common in practice.

    Parameters
    ----------
    labels : array-like of int, length N
        Multi-regime hard labels.
    gt : array-like of {0, 1}, length N
        Binary ground-truth indicator (NBER, OECD, ...) aligned to `labels`.

    Returns
    -------
    np.ndarray of {0, 1}
    """
    labels = np.asarray(labels)
    gt = np.asarray(gt)
    base_rate = gt.mean()
    binary = np.zeros_like(labels)
    for k in np.unique(labels):
        mask = labels == k
        if mask.sum() == 0:
            continue
        if gt[mask].mean() > base_rate:
            binary[mask] = 1
    return binary


# ---- Internal ----

def internal_metrics(Z, labels):
    """Silhouette, DBI, CHI on the embedding + labels pair."""
    Z_np = Z.values if hasattr(Z, 'values') else np.asarray(Z)
    labels = np.asarray(labels)

    if len(np.unique(labels)) < 2:
        return {
            'silhouette': float('nan'),
            'davies_bouldin': float('nan'),
            'calinski_harabasz': float('nan'),
        }

    return {
        'silhouette': float(silhouette_score(Z_np, labels)),
        'davies_bouldin': float(davies_bouldin_score(Z_np, labels)),
        'calinski_harabasz': float(calinski_harabasz_score(Z_np, labels)),
    }


# ---- External (vs. a binary ground truth: NBER or OECD CLI) ----

def external_metrics(labels, ground_truth, suffix='nber'):
    """Multi-class external agreement against a binary ground truth series.

    ARI/AMI/V-measure are permutation-invariant so a direct multi-vs-binary
    comparison is meaningful (they reward any partition that lines up with
    the ground-truth split even if our model has more regimes).

    `suffix` is appended to each metric name so NBER and OECD runs can coexist
    in `results_evaluation` (e.g., `ari_nber` vs `ari_oecd`).
    """
    labels = np.asarray(labels)
    gt = np.asarray(ground_truth)

    multi = {
        f'ari_{suffix}': float(adjusted_rand_score(gt, labels)),
        f'ami_{suffix}': float(adjusted_mutual_info_score(gt, labels)),
        f'v_measure_{suffix}': float(v_measure_score(gt, labels)),
        f'homogeneity_{suffix}': float(homogeneity_score(gt, labels)),
        f'completeness_{suffix}': float(completeness_score(gt, labels)),
        f'fowlkes_mallows_{suffix}': float(fowlkes_mallows_score(gt, labels)),
    }

    # Binarised variant: map each model cluster to ground-truth majority.
    binary = binarize_by_gt_majority(labels, gt)
    binary_metrics = {
        f'ari_{suffix}_binary': float(adjusted_rand_score(gt, binary)),
        f'ami_{suffix}_binary': float(adjusted_mutual_info_score(gt, binary)),
        f'v_measure_{suffix}_binary': float(v_measure_score(gt, binary)),
        f'fowlkes_mallows_{suffix}_binary': float(fowlkes_mallows_score(gt, binary)),
    }

    return {**multi, **binary_metrics}


def compute_all(Z, labels, nber_labels=None, oecd_labels=None):
    """Return {(layer, name): (value, extra)} for DB persistence.

    Internal metrics are computed once on (Z, labels). External metrics are
    emitted per-ground-truth with a `_nber` or `_oecd` suffix when the
    corresponding labels are provided and length-matched.
    """
    out = {}
    for name, value in internal_metrics(Z, labels).items():
        out[('cluster', name)] = (value, None)

    labels = np.asarray(labels)
    for gt_labels, suffix in ((nber_labels, 'nber'), (oecd_labels, 'oecd')):
        if gt_labels is None:
            continue
        gt = np.asarray(gt_labels)
        if len(gt) != len(labels):
            continue
        # Skip if the ground-truth series is degenerate or NaN-filled
        # (e.g., OECD fetch failed → all-NaN placeholder from data_loader).
        if np.all(np.isnan(gt.astype(float))) or len(np.unique(gt)) < 2:
            continue
        for name, value in external_metrics(labels, gt, suffix=suffix).items():
            out[('cluster', name)] = (value, None)
    return out
