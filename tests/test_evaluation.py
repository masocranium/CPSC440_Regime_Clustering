"""Smoke tests — verify that all public symbols are importable."""

import pytest


def test_import_metrics():
    from src.evaluation.metrics import (
        sharpe_ratio, sortino_ratio, max_drawdown, calmar_ratio, summarize_performance
    )
    assert callable(sharpe_ratio)
    assert callable(sortino_ratio)
    assert callable(max_drawdown)
    assert callable(calmar_ratio)
    assert callable(summarize_performance)


def test_metrics_raise_not_implemented():
    import numpy as np
    from src.evaluation.metrics import (
        sharpe_ratio, sortino_ratio, max_drawdown, calmar_ratio, summarize_performance
    )
    r = np.random.randn(60) * 0.03
    with pytest.raises(NotImplementedError):
        sharpe_ratio(r)
    with pytest.raises(NotImplementedError):
        sortino_ratio(r)
    with pytest.raises(NotImplementedError):
        max_drawdown(r)
    with pytest.raises(NotImplementedError):
        calmar_ratio(r)
    with pytest.raises(NotImplementedError):
        summarize_performance(r)
