from __future__ import annotations

import numpy as np

from fincore.performance.inference import (
    sharpe_confidence_interval,
    sharpe_standard_error,
    standard_error_of_mean,
)
from fincore.performance.returns import twr


def test_performance_inference_and_twr_ignore_infinities_without_runtime_warnings() -> None:
    sample = np.array([0.01, 0.02, -0.01, 0.015, np.inf, -np.inf, np.nan])
    assert np.isfinite(standard_error_of_mean(sample))
    assert np.isfinite(sharpe_standard_error(sample))
    lo, hi = sharpe_confidence_interval(sample)
    assert np.isfinite(lo) and np.isfinite(hi) and lo < hi

    assert np.isnan(sharpe_standard_error(sample, risk_free=np.nan))
    ci_nan = sharpe_confidence_interval(sample, z=np.nan)
    assert np.isnan(ci_nan[0]) and np.isnan(ci_nan[1])

    val = twr(np.array([0.10, -1.0, np.inf]))
    assert val == -1.0
