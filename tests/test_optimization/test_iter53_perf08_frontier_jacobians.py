"""Iteration 53 PERF53-08 parity tests for analytical-Jacobian efficient_frontier."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import optimize as sp_opt

from fincore.optimization.frontier import efficient_frontier

pytestmark = [pytest.mark.unit, pytest.mark.p1]


def _finite_diff_frontier_vols(
    returns: pd.DataFrame, n_points: int, *, short_allowed: bool, max_weight: float
) -> tuple[float, float, np.ndarray]:
    mu = returns.mean().to_numpy(dtype=float) * 252.0
    cov = returns.cov().to_numpy(dtype=float) * 252.0
    n = len(mu)
    lb = -max_weight if short_allowed else 0.0
    bounds = [(lb, max_weight)] * n
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    w0 = np.ones(n) / n

    mv = sp_opt.minimize(
        lambda w: float(np.sqrt(w @ cov @ w)),
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=cons,
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    ms = sp_opt.minimize(
        lambda w: -(float(w @ mu) / float(np.sqrt(w @ cov @ w))),
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=cons,
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    mv_vol = float(np.sqrt(mv.x @ cov @ mv.x))
    ms_sharpe = float(ms.x @ mu) / float(np.sqrt(ms.x @ cov @ ms.x))

    # Max return endpoint
    w_max = np.full(n, lb, dtype=float)
    rem = 1.0 - float(np.sum(w_max))
    for idx in np.argsort(-mu, kind="stable"):
        alloc = min(max_weight - lb, rem)
        w_max[idx] += alloc
        rem -= alloc
        if rem <= 1e-14:
            break
    targets = np.linspace(float(mv.x @ mu), float(w_max @ mu), n_points)
    vols = np.empty(n_points)
    prev = mv.x
    for i, t in enumerate(targets):
        if i == 0:
            vols[i] = mv_vol
        elif i == n_points - 1:
            vols[i] = float(np.sqrt(w_max @ cov @ w_max))
        else:
            r_i = sp_opt.minimize(
                lambda w: float(np.sqrt(w @ cov @ w)),
                prev,
                method="SLSQP",
                bounds=bounds,
                constraints=[*cons, {"type": "eq", "fun": lambda w, tgt=t: float(w @ mu) - tgt}],
                options={"ftol": 1e-12, "maxiter": 1000},
            )
            vols[i] = float(np.sqrt(r_i.x @ cov @ r_i.x))
            prev = r_i.x
    return mv_vol, ms_sharpe, vols


@pytest.mark.parametrize(("short_allowed", "max_weight"), [(False, 1.0), (False, 0.35), (True, 0.8)])
def test_efficient_frontier_analytical_jacobians_match_finite_diff_solution(
    short_allowed: bool,
    max_weight: float,
) -> None:
    rng = np.random.default_rng(5308)
    dates = pd.bdate_range("2022-01-03", periods=252)
    cols = [f"A{i}" for i in range(10)]
    returns = pd.DataFrame(rng.normal(0.0004, 0.015, (252, 10)), index=dates, columns=cols)

    ef = efficient_frontier(returns, n_points=12, short_allowed=short_allowed, max_weight=max_weight)
    ref_mv_vol, ref_ms_sharpe, ref_vols = _finite_diff_frontier_vols(
        returns, 12, short_allowed=short_allowed, max_weight=max_weight
    )

    assert np.isclose(ef["min_variance"]["volatility"], ref_mv_vol, rtol=1e-7, atol=1e-9)
    assert np.isclose(ef["max_sharpe"]["sharpe"], ref_ms_sharpe, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(ef["frontier_volatilities"], ref_vols, rtol=1e-6, atol=1e-8)
