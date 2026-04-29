"""Layer 3.5 — Structural Break Validation.

Model-free change-point detection on FRED-MD PCs + key series (INDPRO, S&P 500),
then concordance of those breaks against the regime switches produced by a model.
See README Section 4.5.

Detection: PELT and Binary Segmentation on the first 5 PCs (Binseg is the
`ruptures` analogue of Bai-Perron — not literally Bai-Perron, but the closest
offline multi-break procedure in the package). CUSUM on INDPRO and S&P 500 in
their stationary (tcode-transformed) form.

Concordance: Hausdorff distance and a segmentation-indicator Rand index
between the detected structural breaks and the model's regime switches
(extracted via econometric._turning_points).

SADF / GSADF are intentionally out of scope — explosive-behaviour detection is
bubble-focused and adds a heavy dependency for limited regime-detection value.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

import ruptures as rpt

from evaluation.econometric import _turning_points


# ---- Detection ----

def _detect_pelt(series, pen=None, model='rbf'):
    """Run PELT on a 1-D series, return break indices (first index of each new segment).

    `pen` defaults to 3*log(N) (BIC-style). `ruptures.Pelt.predict` returns the
    end of each segment, with the final element = N. We drop that sentinel.
    """
    s = np.asarray(series, dtype=float).reshape(-1, 1)
    N = len(s)
    if np.std(s) < 1e-10:
        return np.array([], dtype=int)
    if pen is None:
        pen = 3.0 * np.log(max(N, 2))
    algo = rpt.Pelt(model=model, min_size=6, jump=1).fit(s)
    bkps = algo.predict(pen=pen)
    if bkps and bkps[-1] == N:
        bkps = bkps[:-1]
    return np.array(bkps, dtype=int)


def _detect_binseg(series, n_bkps=None, model='l2'):
    """Binary segmentation (Bai-Perron-style multi-break). Returns break indices."""
    s = np.asarray(series, dtype=float).reshape(-1, 1)
    N = len(s)
    if np.std(s) < 1e-10:
        return np.array([], dtype=int)
    if n_bkps is None:
        n_bkps = min(10, N // 30)
    n_bkps = max(1, n_bkps)
    algo = rpt.Binseg(model=model, min_size=6, jump=1).fit(s)
    bkps = algo.predict(n_bkps=n_bkps)
    if bkps and bkps[-1] == N:
        bkps = bkps[:-1]
    return np.array(bkps, dtype=int)


def cusum_breaks(series, alpha=0.05):
    """Cumulative-sum test for a break in the mean of a stationary series.

    Statistic: S_t = sum_{i=1}^t (x_i - xbar). Compare the running max-|S_t|
    against a Brownian-bridge-approximated 5% critical band
    c(alpha) * sigma * sqrt(N). We return every index where |S_t| crosses the
    band — these are indices of the first unstable observation after a stable
    regime, consistent with `_turning_points`.
    """
    s = np.asarray(series, dtype=float)
    N = len(s)
    if N < 20 or np.std(s) < 1e-10:
        return np.array([], dtype=int)

    resid = s - s.mean()
    S = np.cumsum(resid)
    sigma = s.std(ddof=1)
    # 5% critical value for the CUSUM of recursive residuals (Brown et al. 1975
    # / Harvey 1990); for OLS residuals with unknown mean this ≈ 1.358.
    crit = {0.01: 1.628, 0.05: 1.358, 0.10: 1.224}.get(alpha, 1.358)
    band = crit * sigma * np.sqrt(N)

    outside = np.abs(S) > band
    if not outside.any():
        return np.array([], dtype=int)

    # Report the first index of each contiguous "outside-the-band" run only.
    # CUSUM drift past the band is persistent, so a single break produces
    # one long run, not dozens of independent crossings.
    firsts = []
    in_run = False
    for t, out_t in enumerate(outside):
        if out_t and not in_run:
            firsts.append(t)
            in_run = True
        elif not out_t:
            in_run = False
    return np.array(firsts, dtype=int)


def _merge_nearby(breaks, tol=2):
    """Collapse breaks within ±tol indices into their midpoint (rounded)."""
    if len(breaks) == 0:
        return np.array([], dtype=int)
    b = np.sort(np.asarray(breaks, dtype=int))
    merged = [b[0]]
    for x in b[1:]:
        if x - merged[-1] <= tol:
            merged[-1] = (merged[-1] + x) // 2
        else:
            merged.append(x)
    return np.array(merged, dtype=int)


def detect_breaks_multivariate(X_ref, n_components=5, method='pelt',
                               random_state=42, tol=2, **kwargs):
    """Run the chosen detector on each of the first `n_components` PCs of X_ref,
    then union + merge breaks within ±tol months.

    Returns (break_indices, per_pc_dict) for introspection.
    """
    X = X_ref.values if hasattr(X_ref, 'values') else np.asarray(X_ref)
    n_components = min(n_components, X.shape[1])
    pca = PCA(n_components=n_components, random_state=random_state)
    Z = pca.fit_transform(X)

    per_pc = {}
    all_breaks = []
    for c in range(n_components):
        if method == 'pelt':
            b = _detect_pelt(Z[:, c], **kwargs)
        elif method == 'binseg':
            b = _detect_binseg(Z[:, c], **kwargs)
        else:
            raise ValueError(f"Unknown method: {method}")
        per_pc[c] = b.tolist()
        all_breaks.extend(b.tolist())

    merged = _merge_nearby(all_breaks, tol=tol)
    return merged, per_pc


# ---- Concordance ----

def hausdorff_distance(set_a, set_b):
    """Symmetric Hausdorff distance between two 1-D integer sets. Returns nan
    if either set is empty.
    """
    a = np.asarray(set_a, dtype=float)
    b = np.asarray(set_b, dtype=float)
    if len(a) == 0 or len(b) == 0:
        return float('nan')
    da = np.max(np.min(np.abs(a[:, None] - b[None, :]), axis=1))
    db = np.max(np.min(np.abs(b[:, None] - a[None, :]), axis=1))
    return float(max(da, db))


def break_concordance_rand(breaks_a, breaks_b, n):
    """Rand-style agreement between two segmentations of a length-N series.

    For each adjacent pair (t, t+1), each method classifies them as
    "same segment" or "different segment" (latter iff a break lies in
    (t, t+1]). Rand = fraction of pairs where both methods agree.
    """
    if n < 2:
        return float('nan')
    a = np.zeros(n, dtype=int)
    for i, bp in enumerate(sorted(int(x) for x in breaks_a), start=1):
        a[bp:] = i
    b = np.zeros(n, dtype=int)
    for i, bp in enumerate(sorted(int(x) for x in breaks_b), start=1):
        b[bp:] = i
    same_a = a[:-1] == a[1:]
    same_b = b[:-1] == b[1:]
    return float(np.mean(same_a == same_b))


def signed_mean_lag(model_breaks, true_breaks, tol=3):
    """Mean signed lag (positive = model late) over model breaks matched to
    their nearest true break within ±tol. Unmatched model breaks are skipped.
    """
    m = np.asarray(model_breaks, dtype=int)
    t = np.asarray(true_breaks, dtype=int)
    if len(m) == 0 or len(t) == 0:
        return float('nan')
    lags = []
    for mb in m:
        diffs = mb - t
        nearest = diffs[np.argmin(np.abs(diffs))]
        if abs(nearest) <= tol:
            lags.append(int(nearest))
    return float(np.mean(lags)) if lags else float('nan')


# ---- Entry point ----

def _indices_to_dates(indices, dates):
    if dates is None or len(indices) == 0:
        return [int(i) for i in indices]
    return [str(pd.Timestamp(dates[int(i)]).date()) for i in indices
            if 0 <= int(i) < len(dates)]


def compute_all(X_ref, labels, transformed=None, dates=None,
                n_components=5, tol=2):
    """Return {(layer, name): (value, extras)} for DB persistence.

    Parameters
    ----------
    X_ref : pd.DataFrame or np.ndarray, shape (N, d)
        Scaled (no-PCA) feature space, aligned to `dates`.
    labels : array-like, shape (N,)
        Hard regime labels from the model.
    transformed : pd.DataFrame or None
        Stationary FRED-MD (from load_and_transform). Used for CUSUM on
        INDPRO and 'S&P 500'. If None or columns missing, CUSUM is skipped.
    dates : pd.DatetimeIndex or None
        Used to annotate break indices with dates in the extras payload.
    n_components : int
        Number of PCs for multivariate detection.
    tol : int
        Merge tolerance (months) for nearby breaks.
    """
    labels = np.asarray(labels)
    N = len(labels)
    out = {}

    regime_switches = _turning_points(labels)

    # Multivariate PELT
    pelt_breaks, pelt_per_pc = detect_breaks_multivariate(
        X_ref, n_components=n_components, method='pelt', tol=tol)
    out[('structural', 'n_breaks_pelt')] = (
        int(len(pelt_breaks)),
        {'indices': pelt_breaks.tolist(),
         'dates': _indices_to_dates(pelt_breaks, dates),
         'per_pc': pelt_per_pc})

    # Multivariate Binseg (Bai-Perron analogue)
    binseg_breaks, binseg_per_pc = detect_breaks_multivariate(
        X_ref, n_components=n_components, method='binseg', tol=tol)
    out[('structural', 'n_breaks_binseg')] = (
        int(len(binseg_breaks)),
        {'indices': binseg_breaks.tolist(),
         'dates': _indices_to_dates(binseg_breaks, dates),
         'per_pc': binseg_per_pc,
         'note': 'Binseg is the ruptures analogue of Bai-Perron.'})

    # CUSUM on key series (aligned to `dates` if provided)
    for key, colname in [('indpro', 'INDPRO'), ('sp500', 'S&P 500')]:
        series = None
        if transformed is not None and colname in transformed.columns:
            s = transformed[colname]
            if dates is not None:
                try:
                    s = s.loc[dates]
                except KeyError:
                    s = s.reindex(dates)
            series = s.values
        if series is None or len(series) != N or np.isnan(series).all():
            out[('structural', f'n_breaks_cusum_{key}')] = (
                0, {'skipped': True, 'reason': f'{colname} unavailable or misaligned'})
            continue
        # NaNs can appear when reindexing; fill with the mean to neutralise.
        if np.isnan(series).any():
            series = np.where(np.isnan(series), np.nanmean(series), series)
        cb = cusum_breaks(series)
        out[('structural', f'n_breaks_cusum_{key}')] = (
            int(len(cb)),
            {'indices': cb.tolist(),
             'dates': _indices_to_dates(cb, dates)})

    # Concordance: PELT vs regime switches
    out[('structural', 'hausdorff_pelt_vs_regime')] = (
        hausdorff_distance(pelt_breaks, regime_switches), None)
    out[('structural', 'rand_pelt_vs_regime')] = (
        break_concordance_rand(pelt_breaks, regime_switches, N), None)
    out[('structural', 'mean_signed_lag_pelt')] = (
        signed_mean_lag(regime_switches, pelt_breaks, tol=3), None)

    # Concordance: Binseg vs regime switches
    out[('structural', 'hausdorff_binseg_vs_regime')] = (
        hausdorff_distance(binseg_breaks, regime_switches), None)
    out[('structural', 'rand_binseg_vs_regime')] = (
        break_concordance_rand(binseg_breaks, regime_switches, N), None)

    return out
