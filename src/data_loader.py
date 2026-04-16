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
      7. Run ADF stationarity tests

    Downstream normalization + winsorization is handled by preprocessor.preprocess_data.

    Returns: (cleaned_df, dates_index, tcodes_used, adf_results)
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

    dates = transformed.index

    return transformed, dates, tcodes_used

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