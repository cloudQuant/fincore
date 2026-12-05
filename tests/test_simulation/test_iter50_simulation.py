from __future__ import annotations

import numpy as np

from fincore.simulation.bootstrap import _sharpe_statistic, _sortino_statistic, bootstrap_summary
from fincore.simulation.monte_carlo import MonteCarlo


def test_monte_carlo_var_and_cvar_respect_seed_and_drop_infinities() -> None:
    raw = np.array([0.01, -0.02, 0.015, -0.005, 0.02, np.inf, -np.inf, np.nan])
    mc = MonteCarlo(raw)
    assert mc.var(alpha=0.05, n_paths=500, horizon=30, seed=123) == mc.var(
        alpha=0.05, n_paths=500, horizon=30, seed=123
    )
    assert mc.cvar(alpha=0.05, n_paths=500, horizon=30, seed=123) == mc.cvar(
        alpha=0.05, n_paths=500, horizon=30, seed=123
    )


def test_bootstrap_summary_filters_nan_and_preserves_negative_zero_vol_sign() -> None:
    assert _sharpe_statistic(np.array([-0.01, -0.01, -0.01])) == -np.inf
    assert _sortino_statistic(np.array([-0.01, -0.01, -0.01])) == -np.inf

    summary = bootstrap_summary(np.array([0.01, 0.02, np.nan, -0.01, 0.015]), n_samples=100, seed=7)
    for metric in ("mean", "std", "sharpe", "sortino"):
        assert np.isfinite(summary[metric]["value"])
