"""
Portfolio performance evaluation metrics.

These metrics are used to compare the regime-conditioned strategy against
the baseline from Oliveira & Sandfelder (2025) and against a buy-and-hold
benchmark.

Metrics implemented
-------------------
* Annualized Sharpe Ratio
* Annualized Sortino Ratio
* Maximum Drawdown
* Calmar Ratio (annualized return / max drawdown)
* Summary helper that returns all metrics as a tidy dict
"""

import numpy as np
import pandas as pd


def sharpe_ratio(
    returns: pd.Series | np.ndarray,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 12,
) -> float:
    """Compute the annualized Sharpe Ratio.

    Parameters
    ----------
    returns:
        Series of periodic (e.g. monthly) portfolio returns.
    risk_free_rate:
        Periodic risk-free rate.  Defaults to zero.
    periods_per_year:
        Number of periods in a year (12 for monthly, 252 for daily).

    Returns
    -------
    float
        Annualized Sharpe Ratio.  Returns ``np.nan`` when the standard
        deviation of excess returns is zero.
    """
    raise NotImplementedError


def sortino_ratio(
    returns: pd.Series | np.ndarray,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 12,
) -> float:
    """Compute the annualized Sortino Ratio.

    The Sortino Ratio uses only the *downside* standard deviation in the
    denominator, penalizing negative returns without penalizing upside
    volatility.

    Parameters
    ----------
    returns:
        Series of periodic portfolio returns.
    risk_free_rate:
        Periodic risk-free rate.
    periods_per_year:
        Number of periods in a year.

    Returns
    -------
    float
        Annualized Sortino Ratio.  Returns ``np.nan`` when there are no
        negative excess returns.
    """
    raise NotImplementedError


def max_drawdown(returns: pd.Series | np.ndarray) -> float:
    """Compute the Maximum Drawdown (MDD).

    MDD is the largest peak-to-trough decline in the cumulative return
    series expressed as a positive fraction (e.g. 0.35 = 35 % drawdown).

    Parameters
    ----------
    returns:
        Series of periodic portfolio returns.

    Returns
    -------
    float
        Maximum drawdown in [0, 1].  Returns 0.0 for a constantly rising
        equity curve.
    """
    raise NotImplementedError


def calmar_ratio(
    returns: pd.Series | np.ndarray,
    periods_per_year: int = 12,
) -> float:
    """Compute the Calmar Ratio (annualized return / max drawdown).

    Parameters
    ----------
    returns:
        Series of periodic portfolio returns.
    periods_per_year:
        Number of periods in a year.

    Returns
    -------
    float
        Calmar Ratio.  Returns ``np.nan`` when max drawdown is zero.
    """
    raise NotImplementedError


def summarize_performance(
    returns: pd.Series | np.ndarray,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 12,
    label: str = "strategy",
) -> dict[str, float]:
    """Compute all performance metrics and return them as a dictionary.

    Parameters
    ----------
    returns:
        Series of periodic portfolio returns.
    risk_free_rate:
        Periodic risk-free rate.
    periods_per_year:
        Number of periods in a year.
    label:
        Human-readable name for this strategy (stored as ``"label"`` key).

    Returns
    -------
    dict
        Keys: ``"label"``, ``"annualized_return"``, ``"annualized_vol"``,
        ``"sharpe"``, ``"sortino"``, ``"max_drawdown"``, ``"calmar"``.
    """
    raise NotImplementedError
