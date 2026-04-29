import numpy as np
import pandas as pd
DROPS = ['ACOGNO', 'NONBORRES']
import os

def transform_series(x, tcode):
    if tcode == 1:
        return x
    elif tcode == 2:
        return x.diff()
    elif tcode == 3:
        return x.diff().diff()
    elif tcode == 4:
        return np.log(x.clip(lower=1e-10))
    elif tcode == 5:
        return np.log(x.clip(lower=1e-10)).diff()
    elif tcode == 6:
        return np.log(x.clip(lower=1e-10)).diff().diff()
    elif tcode == 7:
        return x.pct_change().diff()
    else:
        raise ValueError(f"Unknown tcode {tcode}")


def load_fred_md(filepath=None):
    """
    Load FRED-MD CSV. If filepath is None, uses the default cached path at
    ../data/fred_md/current.csv. Returns (data_df_with_datetime_index, tcodes_series).
    """
    if filepath is None:
        filepath = os.path.abspath(
            os.path.join(os.path.dirname(__file__), '..', 'data', 'fred_md', 'current.csv')
        )

    raw = pd.read_csv(filepath)

    # Row 0 is the transform codes; rows 1+ are actual observations
    tcodes = raw.iloc[0].drop('sasdate')
    data = raw.iloc[1:].copy()

    # Parse sasdate as datetime and set as index BEFORE numeric coercion,
    # otherwise to_numeric would turn the date strings into NaN
    data['sasdate'] = pd.to_datetime(data['sasdate'])
    data.set_index('sasdate', inplace=True)

    # Now safe to coerce every remaining column to numeric (non-numeric cells -> NaN)
    data = data.apply(pd.to_numeric, errors='coerce')

    return data, tcodes


def load_and_transform(filepath=None, max_missing_pct=0.05):
    """
    FRED-MD loading + stationarity cleaning pipeline:
      1. Load raw data + tcodes
      2. Drop known problematic series
      3. Apply stationarity transforms (per McCracken & Ng tcodes)
      4. Forward-fill up to 2 months
      5. Drop columns with >max_missing_pct missing
      6. Drop remaining rows with NaN

    Downstream normalization + winsorization is handled by preprocessor.preprocess_data.

    Returns: (cleaned_df, tcodes_used)
    """
    data, tcodes = load_fred_md(filepath)

    # Drop known problematic series
    for col in DROPS:
        if col in data.columns:
            data.drop(columns=col, inplace=True)
            tcodes.drop(col, inplace=True, errors='ignore')

    # Apply stationarity transforms
    # Added transformed_cols to avoid fragmented blocks in pandas that would otherwise have low performance
    transformed_cols = {}
    tcodes_used = {}
    for col in data.columns:
        tc = int(tcodes[col])
        transformed_cols[col] = transform_series(data[col], tc)
        tcodes_used[col] = tc
    transformed = pd.concat(transformed_cols, axis=1)

    # Forward fill up to 2 months
    transformed = transformed.ffill(limit=2)

    # Drop columns with >max_missing_pct missing
    missing_pct = transformed.isna().mean()

    keep_cols = missing_pct[missing_pct <= max_missing_pct].index.tolist()
    dropped_cols = [c for c in transformed.columns if c not in keep_cols]
    print(f"[data_loader] dropped {len(dropped_cols)} cols (>{max_missing_pct:.0%} missing): {dropped_cols}")
    transformed = transformed[keep_cols]
    tcodes_used = {k: v for k, v in tcodes_used.items() if k in keep_cols}

    # Drop rows with any remaining NaN
    transformed.dropna(inplace=True)

    return transformed, tcodes_used

def load_nber_recessions(normalized_df):
    """Return NBER recession indicator (1=recession, 0=expansion) aligned to the
    transformed data index. Fetches live USREC series from FRED, with a
    hardcoded fallback if the request fails.
    """
    # Fallback: hardcoded NBER recession periods (post-1959)
    recession_periods = [
        ('1960-04-01', '1961-02-01'),
        ('1969-12-01', '1970-11-01'),
        ('1973-11-01', '1975-03-01'),
        ('1980-01-01', '1980-07-01'),
        ('1981-07-01', '1982-11-01'),
        ('1990-07-01', '1991-03-01'),
        ('2001-03-01', '2001-11-01'),
        ('2007-12-01', '2009-06-01'),
        ('2020-02-01', '2020-04-01'),
    ]
    usrec = pd.Series(0, index=normalized_df.index, name='USREC')
    for start, end in recession_periods:
        mask = (usrec.index >= start) & (usrec.index <= end)
        usrec[mask] = 1
    return usrec.astype(int)


def build_multiclass_regime_labels(normalized_df):
    """4-class regime labels for supervised multi-class LDA.

    Classes:
      0 = Normal expansion       (default)
      1 = Recession              (NBER USREC)
      2 = Stagflation            (non-recession high-inflation periods)
      3 = Overheating            (non-recession low-unemployment / accelerating-growth periods)

    Stagflation and overheating periods are manually labeled per the approach
    in the project README (NBER + auxiliary macro indicators). When periods
    overlap, NBER recession takes precedence.
    """
    nber = load_nber_recessions(normalized_df)

    labels = pd.Series(0, index=normalized_df.index, name='regime4', dtype=int)
    labels[nber == 1] = 1

    stagflation_periods = [
        ('1975-04-01', '1979-12-01'),  # between the two 1970s recessions
        ('2021-04-01', '2023-06-01'),  # post-COVID inflation spike
    ]
    for start, end in stagflation_periods:
        mask = (labels.index >= start) & (labels.index <= end) & (labels == 0)
        labels[mask] = 2

    overheating_periods = [
        ('1997-01-01', '2000-12-01'),  # dot-com boom
        ('2005-01-01', '2007-11-01'),  # pre-GFC housing boom
    ]
    for start, end in overheating_periods:
        mask = (labels.index >= start) & (labels.index <= end) & (labels == 0)
        labels[mask] = 3

    return labels.astype(int)


# ---- OECD CLI + Bry-Boschan turning point extraction ----
#
# The Bry-Boschan (1971) algorithm dates peaks and troughs in a monthly
# economic series subject to three rules:
#   (a) Peaks/troughs are local extrema within a ±`window` month neighborhood.
#   (b) Peaks and troughs alternate — consecutive same-type extrema get filtered.
#   (c) Phase duration ≥ `min_phase` months, cycle duration ≥ `min_cycle` months.
# Applied to the OECD Composite Leading Indicator (`USALOLITONOSTSAM`), this
# yields an independent regime ground truth to compare against NBER dating.

OECD_CLI_FRED_ID = 'USALOLITONOSTSAM'
_OECD_CLI_CACHE = os.path.join(os.path.dirname(__file__), '..', 'data', 'oecd_cli.csv')
_OECD_CLI_MEMO = None  # in-process cache so evaluate_all doesn't re-parse per run


def _fetch_oecd_cli_from_fred(start='1959-01-01'):
    """Pull the OECD CLI for the US from FRED. Returns a monthly pd.Series
    indexed on the month-end. Requires `pandas_datareader`.
    """
    from pandas_datareader import data as pdr
    df = pdr.DataReader(OECD_CLI_FRED_ID, 'fred', start=start)
    s = df[OECD_CLI_FRED_ID].dropna()
    # FRED reports on month-start; align to month-end to match FRED-MD index.
    s.index = s.index + pd.offsets.MonthEnd(0)
    s.name = 'oecd_cli'
    return s


def _load_oecd_cli_cached(force_refresh=False):
    """Load OECD CLI from local cache if present; otherwise fetch + cache."""
    global _OECD_CLI_MEMO
    if not force_refresh and _OECD_CLI_MEMO is not None:
        return _OECD_CLI_MEMO
    if not force_refresh and os.path.exists(_OECD_CLI_CACHE):
        s = pd.read_csv(_OECD_CLI_CACHE, index_col=0, parse_dates=True)['oecd_cli']
        _OECD_CLI_MEMO = s
        return s
    os.makedirs(os.path.dirname(_OECD_CLI_CACHE), exist_ok=True)
    s = _fetch_oecd_cli_from_fred()
    s.to_frame().to_csv(_OECD_CLI_CACHE)
    _OECD_CLI_MEMO = s
    return s


def bry_boschan_turning_points(series, window=5, min_phase=5, min_cycle=15,
                               smoothing_window=12):
    """Bry-Boschan turning point dating for a monthly time series.

    Parameters
    ----------
    series : pd.Series
        Monthly series (e.g., OECD CLI). NaNs are dropped.
    window : int
        Half-width (months) for local-extremum identification. Bry-Boschan uses 5.
    min_phase : int
        Minimum phase length (peak-to-trough or trough-to-peak).
    min_cycle : int
        Minimum cycle length (peak-to-peak or trough-to-trough).
    smoothing_window : int
        Centered moving-average window applied before extrema search.

    Returns
    -------
    peaks, troughs : lists of pd.Timestamp
        Dates of detected turning points, alternating in time.
    """
    s = series.dropna().astype(float)
    if len(s) < window * 4:
        return [], []

    # Step 1 — smooth to suppress short-run noise.
    smoothed = s.rolling(smoothing_window, center=True, min_periods=1).mean()
    vals = smoothed.values

    # Step 2 — candidate extrema within ±window months.
    peaks_idx = []
    troughs_idx = []
    for i in range(window, len(vals) - window):
        neighborhood = vals[i - window:i + window + 1]
        if vals[i] == neighborhood.max() and vals[i] > vals[i - 1]:
            peaks_idx.append(i)
        elif vals[i] == neighborhood.min() and vals[i] < vals[i - 1]:
            troughs_idx.append(i)

    # Step 3 — enforce alternation. Merge consecutive same-type extrema,
    # keeping the more extreme one.
    events = sorted(
        [(i, 'P', vals[i]) for i in peaks_idx]
        + [(i, 'T', vals[i]) for i in troughs_idx],
        key=lambda x: x[0],
    )
    pruned = []
    for ev in events:
        if pruned and pruned[-1][1] == ev[1]:
            # Same type in a row — keep the higher peak / lower trough.
            if (ev[1] == 'P' and ev[2] > pruned[-1][2]) or \
               (ev[1] == 'T' and ev[2] < pruned[-1][2]):
                pruned[-1] = ev
        else:
            pruned.append(ev)

    # Step 4 — enforce minimum phase + cycle lengths. Drop pairs that fail.
    changed = True
    while changed and len(pruned) >= 2:
        changed = False
        for j in range(len(pruned) - 1):
            phase = pruned[j + 1][0] - pruned[j][0]
            if phase < min_phase:
                # Drop the less extreme of the two offending points.
                if (pruned[j][1] == 'P' and pruned[j][2] < pruned[j + 1][2]) or \
                   (pruned[j][1] == 'T' and pruned[j][2] > pruned[j + 1][2]):
                    del pruned[j]
                else:
                    del pruned[j + 1]
                changed = True
                break
        if changed:
            continue
        for j in range(len(pruned) - 2):
            if pruned[j][1] == pruned[j + 2][1]:
                cycle = pruned[j + 2][0] - pruned[j][0]
                if cycle < min_cycle:
                    # Drop the weaker of the two same-type extrema plus the
                    # intervening opposite extremum.
                    if (pruned[j][1] == 'P' and pruned[j][2] > pruned[j + 2][2]) or \
                       (pruned[j][1] == 'T' and pruned[j][2] < pruned[j + 2][2]):
                        del pruned[j + 1:j + 3]
                    else:
                        del pruned[j:j + 2]
                    changed = True
                    break

    peaks = [s.index[i] for i, t, _ in pruned if t == 'P']
    troughs = [s.index[i] for i, t, _ in pruned if t == 'T']
    return peaks, troughs


def turning_points_to_binary(index, peaks, troughs):
    """Convert peak/trough dates into a 1=contraction / 0=expansion series
    aligned to `index`. Contraction = peak → next trough (exclusive).
    """
    labels = pd.Series(0, index=index, name='oecd_regime', dtype=int)
    events = sorted([(p, 'P') for p in peaks] + [(t, 'T') for t in troughs])
    for date, kind in events:
        mask = labels.index >= date
        labels[mask] = 1 if kind == 'P' else 0
    return labels


def load_oecd_cli_regime(index, force_refresh=False):
    """Full pipeline: fetch OECD CLI → Bry-Boschan → binary regime labels
    aligned to `index`. Returns a pd.Series of {0, 1} (or NaN on fetch failure).
    """
    try:
        cli = _load_oecd_cli_cached(force_refresh=force_refresh)
    except Exception as exc:
        print(f"[data_loader] OECD CLI fetch failed ({exc!r}); "
              f"returning NaN-filled labels.")
        return pd.Series(np.nan, index=index, name='oecd_regime')

    peaks, troughs = bry_boschan_turning_points(cli)
    return turning_points_to_binary(index, peaks, troughs)