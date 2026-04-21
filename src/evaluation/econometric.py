"""Layer 3 — Econometric Concordance Metrics.

QPS / LPS / Harding-Pagan concordance / turning-point analysis / regime
duration. See README Section 4.4.

All functions operate on monthly-aligned numpy arrays; convert DataFrames
first with `.values` / `.loc[idx]`.
"""
import numpy as np
import pandas as pd

from evaluation.cluster_metrics import binarize_by_gt_majority


# ---- Probability-based ----

def qps(p_recession, nber):
    """Quadratic Probability Score. Lower is better (0 = perfect).

    QPS = (2/T) Σ (p_t - R_t)^2,  range [0, 2].
    """
    p = np.asarray(p_recession, dtype=float)
    r = np.asarray(nber, dtype=float)
    
    # Check if probabilities are actually output instead of hard labels
    if np.all(np.isin(p, [0, 1])):
        return float('nan') # QPS is invalid for hard distance-assigned labels like KMeans
        
    return float(2.0 * np.mean((p - r) ** 2))


def lps(p_recession, nber, eps=1e-10):
    """Log Probability Score. Lower is better.

    LPS = -(1/T) Σ [R_t log p_t + (1-R_t) log (1-p_t)].
    """
    p = np.asarray(p_recession, dtype=float)
    if np.all(np.isin(p, [0, 1])):
        return float('nan') # LPS is invalid for hard distance-assigned labels
        
    p = np.clip(p, eps, 1.0 - eps)
    r = np.asarray(nber, dtype=float)
    return float(-np.mean(r * np.log(p) + (1 - r) * np.log(1 - p)))


def recession_probability_from_probs(probs, labels, nber):
    """Collapse K-regime posteriors down to P(recession) via majority
    mapping: regimes whose members mostly coincide with NBER recessions
    contribute their posterior mass; others contribute zero.
    """
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(labels)
    nber = np.asarray(nber)
    K = probs.shape[1]

    recession_flags = np.zeros(K, dtype=bool)
    for k in range(K):
        mask = labels == k
        if mask.sum() == 0:
            continue
        if nber[mask].mean() >= 0.5:
            recession_flags[k] = True

    if not recession_flags.any():
        return np.zeros(probs.shape[0])
    return probs[:, recession_flags].sum(axis=1)


# ---- Label-based ----

def harding_pagan_concordance(labels_binary, nber):
    """CI = fraction of months both series agree on the binary state.

    Both inputs must be {0, 1}-valued with identical length.
    """
    x = np.asarray(labels_binary, dtype=int)
    y = np.asarray(nber, dtype=int)
    return float(np.mean(x * y + (1 - x) * (1 - y)))


# ---- Turning points ----

def _turning_points(binary_series):
    """Return indices where the binary series transitions (0->1 or 1->0)."""
    s = np.asarray(binary_series, dtype=int)
    return np.where(np.diff(s) != 0)[0] + 1  # index of the new state


def turning_point_f1(labels_binary, nber, window=3):
    """Precision / recall / F1 for detected turning points within a ±window.

    A "hit" = our detected switch lies within ±window months of an NBER
    turning point. Matches are greedy by date order.

    Returns {'hits': h, 'misses': m, 'false_alarms': fa,
             'precision': p, 'recall': r, 'f1': f, 'mean_signed_lag': lag}.
    """
    pred_tp = _turning_points(labels_binary)
    true_tp = _turning_points(nber)

    matched_true = np.zeros(len(true_tp), dtype=bool)
    matched_pred = np.zeros(len(pred_tp), dtype=bool)
    lags = []

    for pi, p in enumerate(pred_tp):
        # Greedy: find nearest unmatched NBER turning point within window
        diffs = np.abs(true_tp - p)
        order = np.argsort(diffs)
        for ti in order:
            if matched_true[ti]:
                continue
            if diffs[ti] <= window:
                matched_true[ti] = True
                matched_pred[pi] = True
                lags.append(int(p - true_tp[ti]))  # positive = late
            break

    hits = int(matched_pred.sum())
    false_alarms = int(len(pred_tp) - hits)
    misses = int(len(true_tp) - matched_true.sum())

    precision = hits / len(pred_tp) if len(pred_tp) else float('nan')
    recall = hits / len(true_tp) if len(true_tp) else float('nan')
    if precision and recall and precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0
    mean_lag = float(np.mean(lags)) if lags else float('nan')

    return {
        'hits': hits, 'misses': misses, 'false_alarms': false_alarms,
        'precision': precision, 'recall': recall, 'f1': f1,
        'mean_signed_lag': mean_lag,
        'window': window,
    }


# ---- Duration / ergodicity ----

def regime_durations(labels):
    """Return a list of (label, duration_months) tuples for each contiguous run."""
    labels = np.asarray(labels)
    if len(labels) == 0:
        return []
    runs = []
    start = 0
    for i in range(1, len(labels)):
        if labels[i] != labels[i - 1]:
            runs.append((int(labels[start]), i - start))
            start = i
    runs.append((int(labels[start]), len(labels) - start))
    return runs


def duration_summary(labels):
    """Return mean/median/min/max duration per label + overall stats."""
    runs = regime_durations(labels)
    by_label = {}
    for lab, dur in runs:
        by_label.setdefault(lab, []).append(dur)
    summary = {int(k): {
        'n_runs': len(v),
        'mean_months': float(np.mean(v)),
        'median_months': float(np.median(v)),
        'min_months': int(np.min(v)),
        'max_months': int(np.max(v)),
    } for k, v in by_label.items()}
    all_durs = [d for _, d in runs]
    summary['overall'] = {
        'n_runs': len(runs),
        'mean_months': float(np.mean(all_durs)) if all_durs else float('nan'),
        'median_months': float(np.median(all_durs)) if all_durs else float('nan'),
    }
    return summary


# Post-1945 NBER baselines per README §4.4
NBER_BASELINE_RECESSION_MONTHS = 11.0
NBER_BASELINE_EXPANSION_MONTHS = 58.0


def duration_baseline_comparison(binary_labels):
    """Compare detected recession/expansion durations against NBER post-1945 baselines.

    `binary_labels` must already be binarised (1=recession, 0=expansion) — typically
    via `binarize_by_gt_majority`. Returns mean durations, baseline targets, and
    deviation ratios (model / baseline).
    """
    runs = regime_durations(binary_labels)
    rec_durs = [d for lab, d in runs if lab == 1]
    exp_durs = [d for lab, d in runs if lab == 0]

    rec_mean = float(np.mean(rec_durs)) if rec_durs else float('nan')
    exp_mean = float(np.mean(exp_durs)) if exp_durs else float('nan')

    return {
        'recession_mean_months': rec_mean,
        'expansion_mean_months': exp_mean,
        'recession_baseline_months': NBER_BASELINE_RECESSION_MONTHS,
        'expansion_baseline_months': NBER_BASELINE_EXPANSION_MONTHS,
        'recession_ratio': rec_mean / NBER_BASELINE_RECESSION_MONTHS if rec_durs else float('nan'),
        'expansion_ratio': exp_mean / NBER_BASELINE_EXPANSION_MONTHS if exp_durs else float('nan'),
        'n_recession_runs': len(rec_durs),
        'n_expansion_runs': len(exp_durs),
    }


# ---- Entry point ----

def _concordance_metrics_against(labels, gt, suffix, probs=None):
    """Compute Harding-Pagan CI, turning-point F1s (w∈{1,2,3}), and QPS/LPS
    (if `probs` supplied) against a single binary ground-truth `gt`. Returns
    (metrics_dict, binary) where `binary` is the GT-majority binarisation of
    `labels` — exposed so callers can reuse it for duration/ergodicity stats.
    """
    out = {}
    binary = binarize_by_gt_majority(labels, gt)

    out[('econ', f'harding_pagan_ci_{suffix}')] = (
        harding_pagan_concordance(binary, gt), None)

    for w in (1, 2, 3):
        tp = turning_point_f1(binary, gt, window=w)
        out[('econ', f'turning_point_f1_w{w}_{suffix}')] = (tp['f1'], tp)

    if probs is not None:
        p_rec = recession_probability_from_probs(probs, labels, gt)
        out[('econ', f'qps_{suffix}')] = (qps(p_rec, gt), None)
        out[('econ', f'lps_{suffix}')] = (lps(p_rec, gt), None)

    return out, binary


def compute_all(labels, nber_labels, probs=None, oecd_labels=None):
    """Return {(layer, name): (value, extra)} for DB persistence.

    Parameters
    ----------
    labels : array-like (N,)
        Hard regime labels from the model.
    nber_labels : array-like (N,)
        NBER binary indicator aligned to `labels`.
    probs : array-like (N, K) or None
        Model posterior probabilities, if available.
    oecd_labels : array-like (N,) or None
        OECD CLI Bry-Boschan binary indicator aligned to `labels`.
    """
    labels = np.asarray(labels)
    nber = np.asarray(nber_labels)
    out = {}

    probs_np = None
    if probs is not None and np.asarray(probs).ndim == 2 and np.asarray(probs).size > 0:
        probs_np = np.asarray(probs, dtype=float)

    nber_metrics, nber_binary = _concordance_metrics_against(
        labels, nber, 'nber', probs=probs_np)
    out.update(nber_metrics)

    durations = duration_summary(labels)
    nber_frequency = float(np.mean(nber))
    model_recession_frequency = float(np.mean(nber_binary))
    out[('econ', 'ergodic_recession_frequency')] = (
        model_recession_frequency, {'nber': nber_frequency})
    out[('econ', 'regime_duration_summary')] = (
        durations['overall']['mean_months'], durations)

    baseline = duration_baseline_comparison(nber_binary)
    out[('econ', 'duration_recession_mean_months')] = (
        baseline['recession_mean_months'], baseline)
    out[('econ', 'duration_expansion_mean_months')] = (
        baseline['expansion_mean_months'], None)
    out[('econ', 'duration_recession_ratio')] = (
        baseline['recession_ratio'], None)
    out[('econ', 'duration_expansion_ratio')] = (
        baseline['expansion_ratio'], None)

    if oecd_labels is not None:
        oecd = np.asarray(oecd_labels)
        if len(oecd) == len(labels) and not np.all(np.isnan(oecd.astype(float))) \
                and len(np.unique(oecd)) >= 2:
            oecd_metrics, _ = _concordance_metrics_against(
                labels, oecd, 'oecd', probs=probs_np)
            out.update(oecd_metrics)

    return out
