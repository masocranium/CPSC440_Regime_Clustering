"""
Portfolio performance evaluation metrics.

These metrics are used to compare the regime-conditioned strategy against
the baseline from Oliveira & Sandfelder (2025) and against a buy-and-hold
benchmark.

Metrics implemented
-------------------
* Annualised Sharpe Ratio
* Annualised Sortino Ratio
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
        Annualised Sharpe Ratio.  Returns ``np.nan`` when the standard
        deviation of excess returns is zero.
    """
    r = np.asarray(returns, dtype=float)
    excess = r - risk_free_rate
    std = excess.std(ddof=1)
    if std == 0:
        return np.nan
    return float(excess.mean() / std * np.sqrt(periods_per_year))


def sortino_ratio(
    returns: pd.Series | np.ndarray,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 12,
) -> float:
    """Compute the annualized Sortino Ratio.

    The Sortino Ratio uses only the *downside* standard deviation in the
    denominator, penalising negative returns without penalising upside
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
        Annualised Sortino Ratio.  Returns ``np.nan`` when there are no
        negative excess returns.
    """
    r = np.asarray(returns, dtype=float)
    excess = r - risk_free_rate
    downside = excess[excess < 0]
    if len(downside) == 0:
        return np.nan
    downside_std = np.sqrt(np.mean(downside ** 2))
    if downside_std == 0:
        return np.nan
    return float(excess.mean() / downside_std * np.sqrt(periods_per_year))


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
    r = np.asarray(returns, dtype=float)
    cumulative = np.cumprod(1.0 + r)
    running_max = np.maximum.accumulate(cumulative)
    drawdowns = (running_max - cumulative) / running_max
    return float(drawdowns.max())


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
    r = np.asarray(returns, dtype=float)
    ann_return = float((1 + r.mean()) ** periods_per_year - 1)
    mdd = max_drawdown(r)
    if mdd == 0:
        return np.nan
    return ann_return / mdd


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
    r = np.asarray(returns, dtype=float)
    ann_return = float((1 + r.mean()) ** periods_per_year - 1)
    ann_vol = float(r.std(ddof=1) * np.sqrt(periods_per_year))

    return {
        "label": label,
        "annualized_return": ann_return,
        "annualized_vol": ann_vol,
        "sharpe": sharpe_ratio(r, risk_free_rate, periods_per_year),
        "sortino": sortino_ratio(r, risk_free_rate, periods_per_year),
        "max_drawdown": max_drawdown(r),
        "calmar": calmar_ratio(r, periods_per_year),
    }
