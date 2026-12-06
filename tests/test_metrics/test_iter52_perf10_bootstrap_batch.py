"""Iteration 52 PERF52-10 seed-deterministic 2D batch bootstrap parity tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats

from fincore.metrics.alpha_beta import alpha, beta
from fincore.metrics.drawdown import max_drawdown
from fincore.metrics.perf_stats import calc_bootstrap, perf_stats_bootstrap
from fincore.metrics.ratios import (
    calmar_ratio,
    omega_ratio,
    sharpe_ratio,
    sortino_ratio,
    stability_of_timeseries,
)
from fincore.metrics.returns import cum_returns_final
from fincore.metrics.risk import annual_volatility, tail_ratio, value_at_risk
from fincore.metrics.yearly import annual_return


def _reference_calc_bootstrap(
    func,
    returns: pd.Series,
    *,
    factor_returns: pd.Series | None = None,
    n_samples: int = 80,
    random_seed: int = 5210,
) -> np.ndarray:
    out = np.empty(n_samples)
    rng = np.random.RandomState(seed=random_seed)
    for i in range(n_samples):
        idx = rng.randint(len(returns), size=len(returns))
        r_i = returns.iloc[idx].reset_index(drop=True)
        if factor_returns is not None:
            f_i = factor_returns.iloc[idx].reset_index(drop=True)
            out[i] = func(r_i, f_i)
        else:
            out[i] = func(r_i)
    return out


@pytest.mark.parametrize(
    "func",
    (
        annual_return,
        cum_returns_final,
        annual_volatility,
        sharpe_ratio,
        calmar_ratio,
        stability_of_timeseries,
        max_drawdown,
        omega_ratio,
        sortino_ratio,
        scipy_stats.skew,
        scipy_stats.kurtosis,
        tail_ratio,
        value_at_risk,
    ),
)
def test_calc_bootstrap_2d_kernels_match_seeded_reference_loop(func) -> None:
    rng = np.random.default_rng(5210)
    idx = pd.bdate_range("2023-01-02", periods=120)
    rets = pd.Series(rng.normal(0.0005, 0.015, size=120), index=idx)
    rets.iloc[10] = np.nan  # ensure NaN handling parity across bootstrap draws

    actual = calc_bootstrap(func, rets, n_samples=300, random_seed=777)
    expected = _reference_calc_bootstrap(func, rets, n_samples=300, random_seed=777)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("func", (alpha, beta))
def test_calc_bootstrap_factor_2d_kernels_match_seeded_reference_loop(func) -> None:
    rng = np.random.default_rng(52101)
    idx = pd.bdate_range("2023-01-02", periods=120)
    rets = pd.Series(rng.normal(0.0005, 0.015, size=120), index=idx)
    bench = pd.Series(rng.normal(0.0003, 0.010, size=120), index=idx)
    rets.iloc[7] = np.nan

    actual = calc_bootstrap(func, rets, factor_returns=bench, n_samples=300, random_seed=888)
    expected = _reference_calc_bootstrap(func, rets, factor_returns=bench, n_samples=300, random_seed=888)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_custom_callable_and_perf_stats_bootstrap_end_to_end() -> None:
    rng = np.random.default_rng(52102)
    idx = pd.bdate_range("2022-01-03", periods=252)
    rets = pd.Series(rng.normal(0.0006, 0.012, size=252), index=idx)
    bench = pd.Series(rng.normal(0.0004, 0.009, size=252), index=idx)

    # Custom user callable must hit exact fallback
    custom_actual = calc_bootstrap(lambda s: float(s.median()), rets, n_samples=40, random_seed=99)
    custom_expected = _reference_calc_bootstrap(lambda s: float(s.median()), rets, n_samples=40, random_seed=99)
    np.testing.assert_allclose(custom_actual, custom_expected, rtol=1e-14, atol=1e-14)

    summary = perf_stats_bootstrap(rets, factor_returns=bench, return_stats=True)
    assert list(summary.columns) == ["mean", "median", "5%", "95%"]
    assert "Sharpe ratio" in summary.index
    assert "Alpha" in summary.index
    assert "Beta" in summary.index
