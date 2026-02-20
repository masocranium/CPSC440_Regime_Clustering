"""
10-Sector ETF return data loading utilities.

The 10 sector ETFs tracked here correspond to the GICS sectors
and are used as the portfolio universe in the Oliveira & Sandfelder (2025)
replication.

Typical tickers
---------------
XLB  - Materials
XLC  - Communication Services
XLE  - Energy
XLF  - Financials
XLI  - Industrials
XLK  - Technology
XLP  - Consumer Staples
XLRE - Real Estate
XLU  - Utilities
XLV  - Health Care
XLY  - Consumer Discretionary
"""

import pandas as pd
import numpy as np
from pathlib import Path


SECTOR_ETF_TICKERS = ["XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY"]


def load_etf_returns(
    path: str | Path | None = None,
    tickers: list[str] | None = None,
    start_date: str = "1999-01-01",
    end_date: str = "2023-12-31",
    freq: str = "ME",
) -> pd.DataFrame:
    """Load monthly total returns for the 10-sector ETF portfolio.

    Parameters
    ----------
    path:
        Path to a CSV file with adjusted closing prices.  The file must
        have a ``DatetimeIndex`` and one column per ticker.  When
        ``None``, a placeholder DataFrame of zeros is returned so that
        the rest of the pipeline can be exercised without live data.
    tickers:
        Subset of tickers to include.  Defaults to
        :data:`SECTOR_ETF_TICKERS`.
    start_date, end_date:
        Date range for the returned series.
    freq:
        Pandas offset alias for resampling (``"ME"`` = month-end,
        ``"W"`` = weekly, etc.).

    Returns
    -------
    pd.DataFrame
        Monthly log-returns, rows = months, columns = tickers.
    """
    tickers = tickers or SECTOR_ETF_TICKERS

    if path is not None:
        prices = pd.read_csv(path, index_col=0, parse_dates=True)[tickers]
    else:
        # Placeholder: return a zero-return DataFrame.
        idx = pd.date_range(start=start_date, end=end_date, freq=freq)
        prices = pd.DataFrame(
            np.ones((len(idx), len(tickers))), index=idx, columns=tickers
        )
        return pd.DataFrame(
            np.zeros((len(idx), len(tickers))), index=idx, columns=tickers
        )

    monthly_prices = prices.resample(freq).last()
    log_returns = np.log(monthly_prices / monthly_prices.shift(1)).dropna()
    return log_returns.loc[start_date:end_date]
