"""Post-hoc regime characterisation in original FRED-MD feature space (§6.5).

Projects cluster labels from each model's latent space back to the original
127-dim FRED-MD feature space and computes four diagnostics:

  1. Per-feature separation ratio S_i = (max_k x̄_i^(k) - min_k x̄_i^(k)) / mean_k σ_i^(k)
  2. Original-space silhouette — silhouette in 127-dim raw feature space
  3. Feature-group concentration — fraction of top-N features per FRED-MD group
  4. Contrast alignment — Spearman ρ between model and NBER centroid-difference vectors

Returns metrics compatible with the (layer, name) → (value, extra) convention
used by DBUtils.save_evaluation_metrics.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import silhouette_score

# FRED-MD group assignments per McCracken & Ng (2016) Appendix Table 1.
# Keys are the FRED-MD series codes as they appear in current.csv.
FRED_MD_GROUPS = {
    # Group 1 — Output and Income
    'RPI': 'Output', 'W875RX1': 'Output', 'DPCERA3M086SBEA': 'Output',
    'CMRMTSPLx': 'Output', 'RETAILx': 'Output', 'INDPRO': 'Output',
    'IPFPNSS': 'Output', 'IPFINAL': 'Output', 'IPCONGD': 'Output',
    'IPDCONGD': 'Output', 'IPNCONGD': 'Output', 'IPBUSEQ': 'Output',
    'IPMAT': 'Output', 'IPDMAT': 'Output', 'IPNMAT': 'Output',
    'IPMANSICS': 'Output', 'IPB51222S': 'Output', 'IPFUELS': 'Output',
    'CUMFNS': 'Output',
    # Group 2 — Labor Market
    'HWI': 'Labor', 'HWIURATIO': 'Labor',
    'CLF16OV': 'Labor', 'CE16OV': 'Labor', 'UNRATE': 'Labor',
    'UEMPMEAN': 'Labor', 'UEMPLT5': 'Labor', 'UEMP5TO14': 'Labor',
    'UEMP15OV': 'Labor', 'UEMP15T26': 'Labor', 'UEMP27OV': 'Labor',
    'CLAIMSx': 'Labor', 'PAYEMS': 'Labor', 'USGOOD': 'Labor',
    'CES1021000001': 'Labor', 'USCONS': 'Labor', 'MANEMP': 'Labor',
    'DMANEMP': 'Labor', 'NDMANEMP': 'Labor', 'SRVPRD': 'Labor',
    'USTPU': 'Labor', 'USWTRADE': 'Labor', 'USTRADE': 'Labor',
    'USFIRE': 'Labor', 'USGOVT': 'Labor', 'CES0600000007': 'Labor',
    'AWOTMAN': 'Labor', 'AWHMAN': 'Labor',
    'CES0600000008': 'Labor', 'CES2000000008': 'Labor', 'CES3000000008': 'Labor',
    # Group 3 — Housing
    'HOUST': 'Housing', 'HOUSTNE': 'Housing', 'HOUSTMW': 'Housing',
    'HOUSTS': 'Housing', 'HOUSTW': 'Housing', 'PERMIT': 'Housing',
    'PERMITNE': 'Housing', 'PERMITMW': 'Housing', 'PERMITS': 'Housing',
    'PERMITW': 'Housing',
    # Group 4 — Consumption, Orders, and Inventories
    'ACOGNO': 'Consumption', 'AMDMNOx': 'Consumption', 'ANDENOx': 'Consumption',
    'AMDMUOx': 'Consumption', 'BUSINVx': 'Consumption', 'ISRATIOx': 'Consumption',
    'UMCSENTx': 'Consumption',
    # Group 5 — Money and Credit
    'M1SL': 'Money', 'M2SL': 'Money', 'M2REAL': 'Money',
    'BOGMBASE': 'Money', 'TOTRESNS': 'Money', 'NONBORRES': 'Money',
    'BUSLOANS': 'Money', 'REALLN': 'Money', 'NONREVSL': 'Money',
    'CONSPI': 'Money', 'DTCOLNVHFNM': 'Money', 'DTCTHFNM': 'Money',
    'INVEST': 'Money',
    # Group 6 — Interest and Exchange Rates
    'FEDFUNDS': 'Rates', 'CP3Mx': 'Rates', 'TB3MS': 'Rates', 'TB6MS': 'Rates',
    'GS1': 'Rates', 'GS5': 'Rates', 'GS10': 'Rates',
    'AAA': 'Rates', 'BAA': 'Rates', 'COMPAPFFx': 'Rates',
    'TB3SMFFM': 'Rates', 'TB6SMFFM': 'Rates',
    'T1YFFM': 'Rates', 'T5YFFM': 'Rates', 'T10YFFM': 'Rates',
    'AAAFFM': 'Rates', 'BAAFFM': 'Rates',
    'TWEXAFEGSMTHx': 'Rates',
    'EXSZUSx': 'Rates', 'EXJPUSx': 'Rates', 'EXUSUKx': 'Rates', 'EXCAUSx': 'Rates',
    # Group 7 — Prices
    'WPSFD49207': 'Prices', 'WPSFD49502': 'Prices',
    'WPSID61': 'Prices', 'WPSID62': 'Prices',
    'OILPRICEx': 'Prices', 'PPICMM': 'Prices',
    'CPIAUCSL': 'Prices', 'CPIAPPSL': 'Prices', 'CPITRNSL': 'Prices',
    'CPIMEDSL': 'Prices', 'CUSR0000SAC': 'Prices', 'CUSR0000SAD': 'Prices',
    'CUSR0000SAS': 'Prices', 'CPIULFSL': 'Prices',
    'CUSR0000SA0L2': 'Prices', 'CUSR0000SA0L5': 'Prices',
    'PCEPI': 'Prices', 'DDURRG3M086SBEA': 'Prices',
    'DNDGRG3M086SBEA': 'Prices', 'DSERRG3M086SBEA': 'Prices',
    # Group 8 — Stock Market
    'S&P 500': 'Stocks', 'S&P div yield': 'Stocks', 'S&P PE ratio': 'Stocks',
    'VIXCLSx': 'Stocks',
}

# Canonical indicators used in the per-regime radar chart (Appendix C)
RADAR_INDICATORS = [
    'CPIAUCSL',    # CPI inflation
    'UNRATE',      # Unemployment rate
    'INDPRO',      # Industrial production
    'FEDFUNDS',    # Fed funds rate
    'UMCSENTx',    # Consumer sentiment
    'S&P 500',     # S&P 500
]


def _assign_group(col):
    return FRED_MD_GROUPS.get(col, 'Other')


# ---- Diagnostic 1: Per-feature separation ratio ----

def separation_ratio(X_raw, labels):
    """Compute per-feature separation ratio S_i for each FRED-MD feature.

    S_i = (max_k x̄_i^(k) − min_k x̄_i^(k)) / mean_k σ_i^(k)

    Numerator is the between-cluster spread; denominator is the average
    within-cluster std (+ 1e-8 for numerical stability). Features with large
    S_i are the primary discriminants for the model's regime definition.

    Parameters
    ----------
    X_raw : pd.DataFrame, shape (N, F)
        Pre-PCA scaled feature matrix (z-scored + winsorized).
    labels : array-like of int, shape (N,)
        Hard regime labels.

    Returns
    -------
    pd.Series, shape (F,), indexed by feature name.
    """
    X = X_raw.values if isinstance(X_raw, pd.DataFrame) else np.asarray(X_raw)
    labs = np.asarray(labels)
    unique_labels = np.unique(labs)

    cluster_means = []
    cluster_stds = []
    for k in unique_labels:
        mask = labs == k
        if mask.sum() == 0:
            continue
        cluster_means.append(X[mask].mean(axis=0))
        cluster_stds.append(X[mask].std(axis=0) + 1e-8)

    if len(cluster_means) < 2:
        zero = np.zeros(X.shape[1])
        if isinstance(X_raw, pd.DataFrame):
            return pd.Series(zero, index=X_raw.columns, name='separation_ratio')
        return zero

    means_arr = np.stack(cluster_means, axis=0)   # (K, F)
    stds_arr = np.stack(cluster_stds, axis=0)      # (K, F)

    numerator = means_arr.max(axis=0) - means_arr.min(axis=0)
    denominator = stds_arr.mean(axis=0)
    sr = numerator / denominator

    if isinstance(X_raw, pd.DataFrame):
        return pd.Series(sr, index=X_raw.columns, name='separation_ratio')
    return sr


# ---- Diagnostic 2: Original-space silhouette ----

def original_space_silhouette(X_raw, labels):
    """Silhouette score computed in the original 127-dim FRED-MD feature space.

    A high latent-space silhouette paired with a low original-space silhouette
    indicates that the model's clusters dissolve when projected back to
    economic coordinates — i.e., the regime structure exists only in the
    latent geometry, not in the underlying macro data.
    """
    X = X_raw.values if isinstance(X_raw, pd.DataFrame) else np.asarray(X_raw)
    labs = np.asarray(labels)
    unique = np.unique(labs)
    if len(unique) < 2:
        return float('nan')
    # Sub-sample for speed on large datasets (silhouette is O(N²))
    n = len(X)
    sample_size = min(n, 3000) if n > 3000 else None
    return float(silhouette_score(X, labs, metric='euclidean', sample_size=sample_size,
                                  random_state=42))


# ---- Diagnostic 3: Feature-group concentration ----

def feature_group_concentration(sr_series, top_n=20):
    """Fraction of top-N discriminating features belonging to each FRED-MD group.

    Parameters
    ----------
    sr_series : pd.Series
        Output of `separation_ratio`, indexed by feature name.
    top_n : int
        Number of top features to consider.

    Returns
    -------
    dict {group_name: fraction}, sorted by descending fraction.
    """
    top_features = sr_series.nlargest(top_n).index.tolist()
    counts = {}
    for feat in top_features:
        g = _assign_group(feat)
        counts[g] = counts.get(g, 0) + 1
    total = max(sum(counts.values()), 1)
    return {g: round(c / total, 4)
            for g, c in sorted(counts.items(), key=lambda x: -x[1])}


def dominant_group(concentration_dict):
    """Return the FRED-MD group with the highest concentration fraction."""
    if not concentration_dict:
        return 'N/A'
    return max(concentration_dict, key=concentration_dict.get)


# ---- Diagnostic 4: Contrast alignment ----

def contrast_alignment(X_raw, labels, nber_labels):
    """Spearman ρ between model contrast vector and NBER contrast vector.

    Model contrast: mean of recession-flagged months minus mean of expansion
    months in original feature space. Recession-flagged = months whose regime
    label has above-base-rate NBER overlap (same rule as binarize_by_gt_majority
    in cluster_metrics.py).

    NBER contrast: mean(X[NBER=1]) − mean(X[NBER=0]).

    A value near +1 means the model "uses" the same economic variables to
    define a recession as NBER does. Near −1 means the model inverts the
    economic signal. Near 0 means the model's regime definition is orthogonal
    to the conventional recession pattern.
    """
    X = X_raw.values if isinstance(X_raw, pd.DataFrame) else np.asarray(X_raw)
    labs = np.asarray(labels)
    nber = np.asarray(nber_labels)

    if nber.sum() == 0 or (nber == 0).sum() == 0:
        return float('nan')

    nber_contrast = X[nber == 1].mean(axis=0) - X[nber == 0].mean(axis=0)

    # Identify recession-like regime(s): above the NBER base rate
    base_rate = nber.mean()
    recession_mask = np.zeros(len(labs), dtype=bool)
    for k in np.unique(labs):
        mask = labs == k
        if mask.sum() == 0:
            continue
        if nber[mask].mean() > base_rate:
            recession_mask |= mask

    if recession_mask.sum() == 0 or (~recession_mask).sum() == 0:
        return float('nan')

    model_contrast = X[recession_mask].mean(axis=0) - X[~recession_mask].mean(axis=0)

    rho, _ = spearmanr(model_contrast, nber_contrast)
    return float(rho)


# ---- Per-regime centroid statistics (for radar chart / Appendix C) ----

def regime_centroids(X_raw, labels):
    """Per-regime mean in original feature space.

    Returns
    -------
    pd.DataFrame, shape (K, F), index = regime label (int), columns = features.
    """
    X = X_raw.values if isinstance(X_raw, pd.DataFrame) else np.asarray(X_raw)
    labs = np.asarray(labels)
    cols = list(X_raw.columns) if isinstance(X_raw, pd.DataFrame) else None
    rows = {}
    for k in sorted(np.unique(labs)):
        mask = labs == k
        rows[int(k)] = X[mask].mean(axis=0)
    df = pd.DataFrame(rows, index=cols).T if cols else pd.DataFrame(rows).T
    df.index.name = 'regime'
    return df


def radar_data(X_raw, labels, indicators=None):
    """Extract mean ± std of canonical indicators for each regime.

    Returns
    -------
    dict: {regime_label: {indicator: {'mean': float, 'std': float}}}
    """
    if indicators is None:
        indicators = RADAR_INDICATORS
    X_raw = X_raw.copy() if isinstance(X_raw, pd.DataFrame) else pd.DataFrame(X_raw)
    present = [col for col in indicators if col in X_raw.columns]
    labs = np.asarray(labels)
    out = {}
    for k in sorted(np.unique(labs)):
        mask = labs == k
        out[int(k)] = {
            col: {
                'mean': float(X_raw.loc[mask, col].mean()),
                'std': float(X_raw.loc[mask, col].std()),
            }
            for col in present
        }
    return out


# ---- Main entry point ----

def compute_all(X_raw, labels, nber_labels, top_n=20):
    """Run all four characterisation diagnostics.

    Compatible with the (layer, name) → (value, extra) convention used by
    DBUtils.save_evaluation_metrics. Non-numeric diagnostics (feature lists,
    group dicts) are stored in `extra` with value=None.

    Parameters
    ----------
    X_raw : pd.DataFrame, shape (N, F)
        Pre-PCA FRED-MD feature matrix (z-scored + winsorized, original columns).
    labels : array-like of int, shape (N,)
        Hard regime labels from the embedding.
    nber_labels : array-like of {0, 1}, shape (N,)
        NBER recession indicator aligned to X_raw.
    top_n : int
        Number of top-discriminating features for concentration analysis.

    Returns
    -------
    dict {(layer, name): (value, extra)}
        layer is always 'characterization'.
    """
    metrics = {}

    # Diagnostic 1: Separation ratio → top features + group concentration
    try:
        sr = separation_ratio(X_raw, labels)
        top_features = {feat: float(val) for feat, val in sr.nlargest(top_n).items()}
        conc = feature_group_concentration(sr, top_n=top_n)
        dom = dominant_group(conc)
        metrics[('characterization', 'top_features')] = (None, top_features)
        metrics[('characterization', 'feature_group_concentration')] = (None, conc)
        metrics[('characterization', 'dominant_group')] = (None, {'group': dom})
    except Exception as exc:
        print(f"[characterization] separation_ratio failed: {exc!r}")

    # Diagnostic 2: Original-space silhouette
    try:
        orig_sil = original_space_silhouette(X_raw, labels)
        metrics[('characterization', 'orig_space_silhouette')] = (orig_sil, None)
    except Exception as exc:
        print(f"[characterization] orig_space_silhouette failed: {exc!r}")

    # Diagnostic 3 is embedded in diagnostic 1 above (feature_group_concentration)

    # Diagnostic 4: Contrast alignment
    try:
        align = contrast_alignment(X_raw, labels, nber_labels)
        metrics[('characterization', 'contrast_alignment')] = (align, None)
    except Exception as exc:
        print(f"[characterization] contrast_alignment failed: {exc!r}")

    # Bonus: per-regime radar data for canonical indicators
    try:
        rd = radar_data(X_raw, labels)
        metrics[('characterization', 'radar_data')] = (None, rd)
    except Exception as exc:
        print(f"[characterization] radar_data failed: {exc!r}")

    return metrics
