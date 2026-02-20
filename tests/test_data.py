"""Tests for src/data modules."""

import numpy as np
import pandas as pd
import pytest

from src.data.fred_md import preprocess_fred_md
from src.data.etf import load_etf_returns, SECTOR_ETF_TICKERS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_raw_fred(n_obs: int = 50, n_vars: int = 10) -> tuple[pd.DataFrame, pd.Series]:
    """Create a minimal synthetic FRED-MD-like dataset."""
    np.random.seed(0)
    dates = pd.date_range("1990-01-01", periods=n_obs, freq="ME")
    cols = [f"VAR{i}" for i in range(n_vars)]
    data = pd.DataFrame(
        np.abs(np.random.randn(n_obs, n_vars)) + 1.0,
        index=dates,
        columns=cols,
    )
    # Assign transformation codes: mix of 1 (level) and 5 (log diff)
    tcodes = pd.Series({c: (5 if i % 2 == 0 else 1) for i, c in enumerate(cols)})
    return data, tcodes


# ---------------------------------------------------------------------------
# preprocess_fred_md
# ---------------------------------------------------------------------------

class TestPreprocessFredMd:
    def test_output_shape(self):
        data, tcodes = _make_raw_fred(50, 10)
        result = preprocess_fred_md(
            data, tcodes, start_date="1990-01-01", end_date="1993-12-31"
        )
        assert isinstance(result, pd.DataFrame)
        assert result.shape[0] > 0
        assert result.shape[1] <= 10

    def test_no_nans_after_preprocessing(self):
        data, tcodes = _make_raw_fred(60, 10)
        result = preprocess_fred_md(
            data, tcodes, start_date="1990-01-01", end_date="1994-12-31"
        )
        assert not result.isna().any().any()

    def test_standardized_mean_close_to_zero(self):
        data, tcodes = _make_raw_fred(100, 10)
        result = preprocess_fred_md(
            data, tcodes, start_date="1990-01-01", end_date="1998-04-30"
        )
        assert (result.mean().abs() < 0.1).all()

    def test_date_range_respected(self):
        data, tcodes = _make_raw_fred(120, 10)
        result = preprocess_fred_md(
            data, tcodes, start_date="1993-01-01", end_date="1995-12-31"
        )
        assert result.index.min() >= pd.Timestamp("1993-01-01")
        assert result.index.max() <= pd.Timestamp("1995-12-31")

    def test_drop_high_missing_columns(self):
        data, tcodes = _make_raw_fred(50, 10)
        # Introduce heavy NaNs in one column
        data["VAR0"] = np.nan
        result = preprocess_fred_md(
            data, tcodes, start_date="1990-01-01", end_date="1993-12-31",
            drop_threshold=0.1,
        )
        assert "VAR0" not in result.columns


# ---------------------------------------------------------------------------
# load_etf_returns (placeholder mode — no file required)
# ---------------------------------------------------------------------------

class TestLoadEtfReturns:
    def test_placeholder_returns_zeros(self):
        result = load_etf_returns(path=None)
        assert isinstance(result, pd.DataFrame)
        assert (result == 0).all().all()

    def test_default_tickers(self):
        result = load_etf_returns(path=None)
        assert list(result.columns) == SECTOR_ETF_TICKERS

    def test_custom_tickers(self):
        result = load_etf_returns(path=None, tickers=["XLK", "XLF"])
        assert list(result.columns) == ["XLK", "XLF"]

    def test_date_range(self):
        result = load_etf_returns(
            path=None, start_date="2000-01-01", end_date="2005-12-31"
        )
        assert result.index.min() >= pd.Timestamp("2000-01-01")
        assert result.index.max() <= pd.Timestamp("2005-12-31")
