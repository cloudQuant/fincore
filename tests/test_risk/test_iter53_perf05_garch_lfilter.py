"""Iteration 53 PERF53-05 parity tests for scipy.signal.lfilter GARCH & GJR-GARCH recursion."""

from __future__ import annotations

import numpy as np
import pytest

from fincore.risk.garch import GARCH, GJRGARCH

pytestmark = [pytest.mark.unit, pytest.mark.p1]


def _legacy_garch_var(eps: np.ndarray, omega: float, alpha: float, beta: float) -> np.ndarray:
    t_len = len(eps)
    sigma2 = np.ones(t_len) * float(np.var(eps))
    for t in range(1, t_len):
        sigma2[t] = omega + alpha * eps[t - 1] ** 2 + beta * sigma2[t - 1]
    return sigma2


def _legacy_gjr_var(y: np.ndarray, omega: float, alpha: float, gamma: float, beta: float) -> np.ndarray:
    t_len = len(y)
    sigma2 = np.ones(t_len) * float(np.var(y))
    for t in range(1, t_len):
        ind = 1 if y[t - 1] < 0 else 0
        sigma2[t] = omega + alpha * y[t - 1] ** 2 + gamma * ind * y[t - 1] ** 2 + beta * sigma2[t - 1]
    return sigma2


def test_garch_and_gjrgarch_lfilter_recursion_and_fit_parity() -> None:
    rng = np.random.default_rng(5305)
    y = rng.normal(0.0002, 0.018, 800)

    garch_zero = GARCH(mean_model="zero")
    garch_const = GARCH(mean_model="constant")
    gjr = GJRGARCH()

    np.testing.assert_allclose(
        garch_zero._compute_conditional_var(y, 1e-5, 0.08, 0.89),
        _legacy_garch_var(y, 1e-5, 0.08, 0.89),
        rtol=1e-13,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        gjr._compute_conditional_var(y, 1e-5, 0.05, 0.07, 0.88),
        _legacy_gjr_var(y, 1e-5, 0.05, 0.07, 0.88),
        rtol=1e-13,
        atol=1e-15,
    )

    res_z = garch_zero.fit(y)
    res_c = garch_const.fit(y)
    res_g = gjr.fit(y)
    assert res_z.converged and np.isfinite(res_z.log_likelihood)
    assert res_c.converged and np.isfinite(res_c.log_likelihood)
    assert res_g.converged and np.isfinite(res_g.log_likelihood)
    np.testing.assert_allclose(
        res_z.conditional_var,
        _legacy_garch_var(y, res_z.params["omega"], res_z.params["alpha"], res_z.params["beta"]),
        rtol=1e-13,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        res_g.conditional_var,
        _legacy_gjr_var(y, res_g.params["omega"], res_g.params["alpha"], res_g.params["gamma"], res_g.params["beta"]),
        rtol=1e-13,
        atol=1e-15,
    )
