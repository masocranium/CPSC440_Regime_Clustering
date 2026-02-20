"""Smoke tests — verify that all public symbols are importable."""

import pytest


def test_import_fred_md():
    from src.data.fred_md import load_fred_md, preprocess_fred_md
    assert callable(load_fred_md)
    assert callable(preprocess_fred_md)


def test_import_etf():
    from src.data.etf import load_etf_returns, SECTOR_ETF_TICKERS
    assert callable(load_etf_returns)
    assert len(SECTOR_ETF_TICKERS) == 11


def test_functions_raise_not_implemented():
    from src.data.fred_md import load_fred_md, preprocess_fred_md
    from src.data.etf import load_etf_returns
    with pytest.raises(NotImplementedError):
        load_fred_md()
    with pytest.raises(NotImplementedError):
        load_etf_returns()
