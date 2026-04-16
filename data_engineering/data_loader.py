import numpy as np
import pandas as pd

def transform_series(x, tcode):
    '''
    Transform the time series.

    Parameters:
    ______________________________
    x: pandas.Series
        Time series.

    tcode: int.
        Transformation code.
    '''

    if tcode == 1:
        return x
    elif tcode == 2:
        return x.diff()
    elif tcode == 3:
        return x.diff().diff()
    elif tcode == 4:
        return np.log(x)
    elif tcode == 5:
        return np.log(x).diff()
    elif tcode == 6:
        return np.log(x).diff().diff()
    elif tcode == 7:
        return x.pct_change()
    else:
        raise ValueError(f"unknown `tcode` {tcode}")

def load_and_transform_data(filepath):
    # a) import data
    fed_md_df = pd.read_csv(filepath)
    
    # b) apply transforms on each series

    # Drop the 'Transform:' row
    transform_codes = fed_md_df.iloc[0]
    data_df = fed_md_df.iloc[1:].copy()

    # Apply transforms
    for col in data_df.drop(columns=["sasdate"]).columns:
        tcode = int(transform_codes[col])
        data_df[col] = transform_series(data_df[col].astype(float), tcode)

    # Declare a new df that contains n training examples of stationary data
    X = data_df.copy()

    # Forward fill NaNs introduced by transformations
    X.ffill(inplace=True)
    
    return X
