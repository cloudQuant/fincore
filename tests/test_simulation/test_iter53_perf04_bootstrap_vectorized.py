"""Iteration 53 PERF53-04 seeded bit-stream parity tests for simulation.bootstrap."""

from __future__ import annotations

import numpy as np
import pytest

from fincore.simulation.bootstrap import _get_statistic_fn, bootstrap, bootstrap_summary

pytestmark = [pytest.mark.unit, pytest.mark.p0]


@pytest.mark.parametrize("stat", ("mean", "std", "median", "sharpe", "sortino", "min", "max"))
def test_bootstrap_chunked_vectorized_matches_scalar_rng_stream_exactly(stat: str) -> None:
    rng_in = np.random.default_rng(5304)
    returns = rng_in.normal(0.0005, 0.018, 120)
    returns[5] = np.nan
    clean = returns[np.isfinite(returns)]
    fn = _get_statistic_fn(stat)

    n_samples = 700  # non-multiple of chunk size
    rng_ref = np.random.default_rng(999)
    expected = np.array([fn(rng_ref.choice(clean, size=len(clean), replace=True)) for _ in range(n_samples)])

    actual = bootstrap(returns, n_samples=n_samples, statistic=stat, seed=999)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)


def test_bootstrap_summary_seeded_matches_individual_bootstrap_runs() -> None:
    rng_in = np.random.default_rng(53041)
    returns = rng_in.normal(0.0008, 0.02, 252)
    summary = bootstrap_summary(returns, n_samples=1200, alpha=0.05, seed=2026)

    for stat in ("mean", "std", "sharpe", "sortino"):
        dist = bootstrap(returns, n_samples=1200, statistic=stat, seed=2026)
        finite = dist[np.isfinite(dist)]
        assert np.isclose(summary[stat]["se"], np.std(finite, ddof=1), rtol=1e-13, atol=1e-13)
        assert np.isclose(summary[stat]["ci_lower"], np.percentile(finite, 2.5), rtol=1e-13, atol=1e-13)
        assert np.isclose(summary[stat]["ci_upper"], np.percentile(finite, 97.5), rtol=1e-13, atol=1e-13)


def test_bootstrap_degenerate_single_observation_and_zero_variance() -> None:
    single = np.array([0.02])
    s_summary = bootstrap_summary(single, n_samples=50, seed=7)
    assert np.isclose(s_summary["mean"]["value"], 0.02)
    assert np.isnan(s_summary["sharpe"]["value"])
    assert np.isnan(s_summary["sortino"]["value"])

    const_pos = np.array([0.01, 0.01, 0.01])
    sharpe_dist = bootstrap(const_pos, n_samples=20, statistic="sharpe", seed=7)
    assert np.all(np.isposinf(sharpe_dist))
