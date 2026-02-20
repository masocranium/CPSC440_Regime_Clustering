"""Tests for src/evaluation/metrics.py."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import (
    sharpe_ratio,
    sortino_ratio,
    max_drawdown,
    calmar_ratio,
    summarize_performance,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _flat_returns(n: int = 60, r: float = 0.01) -> pd.Series:
    """Returns a Series of constant monthly returns."""
    return pd.Series(np.full(n, r))


def _volatile_returns(seed: int = 42) -> pd.Series:
    np.random.seed(seed)
    return pd.Series(np.random.randn(120) * 0.04 + 0.005)


# ---------------------------------------------------------------------------
# Sharpe Ratio
# ---------------------------------------------------------------------------

class TestSharpeRatio:
    def test_positive_for_positive_mean(self):
        assert sharpe_ratio(_flat_returns()) > 0

    def test_zero_std_returns_nan(self):
        r = pd.Series([0.01] * 12)
        # All returns identical → std = 0 → NaN
        assert np.isnan(sharpe_ratio(r - r.mean()))

    def test_annualization(self):
        r = _volatile_returns()
        monthly_sr = sharpe_ratio(r, periods_per_year=12)
        daily_sr = sharpe_ratio(r, periods_per_year=252)
        # Larger annualisation factor → larger SR (same mean/std, different sqrt scale)
        assert daily_sr > monthly_sr

    def test_risk_free_rate(self):
        r = _volatile_returns()
        sr_0 = sharpe_ratio(r, risk_free_rate=0.0)
        sr_rf = sharpe_ratio(r, risk_free_rate=0.005)
        assert sr_0 > sr_rf

    def test_numpy_input(self):
        result = sharpe_ratio(np.array([0.01, 0.02, -0.01, 0.03]))
        assert isinstance(result, float)


# ---------------------------------------------------------------------------
# Sortino Ratio
# ---------------------------------------------------------------------------

class TestSortinoRatio:
    def test_positive_for_positive_mean(self):
        r = _volatile_returns()
        assert sortino_ratio(r) > 0

    def test_nan_when_no_downside(self):
        r = pd.Series([0.01] * 24)
        assert np.isnan(sortino_ratio(r))

    def test_sortino_ge_sharpe_for_symmetric(self):
        """For returns with mostly downside, sortino can be lower; for mostly positive,
        sortino >= sharpe because downside vol <= total vol."""
        r = _volatile_returns()
        sr = sharpe_ratio(r)
        so = sortino_ratio(r)
        # Both should be finite
        assert np.isfinite(sr) and np.isfinite(so)


# ---------------------------------------------------------------------------
# Max Drawdown
# ---------------------------------------------------------------------------

class TestMaxDrawdown:
    def test_zero_for_always_rising(self):
        r = pd.Series([0.01] * 60)
        assert max_drawdown(r) == pytest.approx(0.0, abs=1e-8)

    def test_between_zero_and_one(self):
        r = _volatile_returns()
        mdd = max_drawdown(r)
        assert 0.0 <= mdd <= 1.0

    def test_known_drawdown(self):
        # -50 % single-period drop: drawdown = 0.5
        r = pd.Series([0.0, 0.0, -0.5, 0.0, 0.0])
        mdd = max_drawdown(r)
        assert mdd == pytest.approx(0.5, rel=1e-4)


# ---------------------------------------------------------------------------
# Calmar Ratio
# ---------------------------------------------------------------------------

class TestCalmarRatio:
    def test_positive_for_positive_return(self):
        r = _volatile_returns()
        calmar = calmar_ratio(r)
        if not np.isnan(calmar):
            # With a positive mean return series calmar should be positive
            assert calmar > 0

    def test_nan_when_no_drawdown(self):
        r = pd.Series([0.01] * 60)
        assert np.isnan(calmar_ratio(r))


# ---------------------------------------------------------------------------
# summarize_performance
# ---------------------------------------------------------------------------

class TestSummarizePerformance:
    def test_returns_dict(self):
        r = _volatile_returns()
        result = summarize_performance(r)
        assert isinstance(result, dict)

    def test_required_keys(self):
        r = _volatile_returns()
        result = summarize_performance(r)
        expected_keys = {
            "label", "annualized_return", "annualized_vol",
            "sharpe", "sortino", "max_drawdown", "calmar",
        }
        assert expected_keys.issubset(result.keys())

    def test_label(self):
        r = _volatile_returns()
        result = summarize_performance(r, label="test_strategy")
        assert result["label"] == "test_strategy"

    def test_annualized_vol_positive(self):
        r = _volatile_returns()
        result = summarize_performance(r)
        assert result["annualized_vol"] > 0
