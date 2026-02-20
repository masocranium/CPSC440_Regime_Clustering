"""
FRED-MD data loading and preprocessing.

The FRED-MD dataset contains 127 monthly macroeconomic variables
published by the Federal Reserve Bank of St. Louis.

Reference:
    McCracken, M. W., & Ng, S. (2016). FRED-MD: A monthly database for
    macroeconomic research. Journal of Business & Economic Statistics,
    34(4), 574-589.
"""

import pandas as pd
import numpy as np
from pathlib import Path


FRED_MD_URL = "https://files.stlouisfed.org/files/htdocs/fred-md/monthly/current.csv"

# FRED-MD transformation codes:
#   1 = no transformation
#   2 = first difference
#   4 = log
#   5 = log first difference
#   6 = second difference of log
TRANSFORM_CODES = {
    1: lambda x: x,
    2: lambda x: x.diff(),
    4: lambda x: np.log(x),
    5: lambda x: np.log(x).diff(),
    6: lambda x: np.log(x).diff().diff(),
}


def load_fred_md(path: str | Path | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Load the FRED-MD dataset.

    Parameters
    ----------
    path:
        Path to a locally saved FRED-MD CSV file.  If ``None`` the
        current vintage is downloaded directly from the St. Louis Fed.

    Returns
    -------
    data : pd.DataFrame
        Raw monthly observations (rows) × variables (columns).
        Index is a ``pd.DatetimeIndex``.
    tcodes : pd.Series
        Transformation codes indexed by variable name.
    """
    if path is not None:
        raw = pd.read_csv(path, header=0, index_col=0, parse_dates=True)
    else:
        raw = pd.read_csv(FRED_MD_URL, header=0, index_col=0, parse_dates=True)

    # The first row of the FRED-MD file contains transformation codes.
    tcodes = raw.iloc[0].astype(int)
    data = raw.iloc[1:].copy().astype(float)
    data.index = pd.to_datetime(data.index)
    return data, tcodes


def preprocess_fred_md(
    data: pd.DataFrame,
    tcodes: pd.Series,
    start_date: str = "1959-01-01",
    end_date: str = "2023-12-31",
    drop_threshold: float = 0.1,
) -> pd.DataFrame:
    """Apply FRED-MD transformations and clean the dataset.

    Steps
    -----
    1. Apply variable-specific stationarity transformations.
    2. Drop variables with more than ``drop_threshold`` fraction of NaNs.
    3. Forward-fill then backfill remaining NaNs.
    4. Standardize each variable to zero mean and unit variance.
    5. Restrict to the requested date range.

    Parameters
    ----------
    data:
        Raw FRED-MD observations as returned by :func:`load_fred_md`.
    tcodes:
        Transformation codes as returned by :func:`load_fred_md`.
    start_date, end_date:
        ISO-8601 date strings defining the analysis window.
    drop_threshold:
        Variables whose fraction of NaN values exceeds this threshold
        (after transformation) are dropped entirely.

    Returns
    -------
    pd.DataFrame
        Transformed and standardized data restricted to *[start_date, end_date]*.
    """
    transformed: dict[str, pd.Series] = {}
    for col in data.columns:
        tcode = int(tcodes.get(col, 1))
        fn = TRANSFORM_CODES.get(tcode, TRANSFORM_CODES[1])
        transformed[col] = fn(data[col])

    df = pd.DataFrame(transformed, index=data.index)

    # Drop variables with too many missing values.
    missing_frac = df.isna().mean()
    df = df.loc[:, missing_frac <= drop_threshold]

    # Impute remaining NaNs.
    df = df.ffill().bfill()

    # Standardize.
    df = (df - df.mean()) / df.std()

    return df.loc[start_date:end_date]
