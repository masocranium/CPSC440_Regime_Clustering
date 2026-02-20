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
    raise NotImplementedError
