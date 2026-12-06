"""Iteration 52 PERF52-06 numerical parity and edge-case tests for rolling kernels."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from fincore.metrics.frequencies import MONTHLY
from fincore.metrics.ratios import down_capture, sortino_ratio, up_capture
from fincore.metrics.risk import annual_volatility
from fincore.metrics.rolling import (
    roll_annual_volatility,
    roll_down_capture,
    roll_sortino_ratio,
    roll_up_capture,
    roll_up_down_capture,
)


def test_roll_annual_volatility_and_sortino_parity_with_nans_and_zeros() -> None:
    rng = np.random.default_rng(5206)
    arr = rng.normal(0.0005, 0.015, size=320)
    arr[15:25] = np.nan  # partial / full NaN windows
    arr[60:80] = 0.02  # constant positive window -> zero vol, +inf sortino
    arr[110:130] = 0.0  # all-zero window -> zero vol, NaN sortino

    for window in (10, 20):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            exp_vol = np.asarray([annual_volatility(arr[i : i + window]) for i in range(len(arr) - window + 1)])
            exp_sortino = np.asarray(
                [
                    sortino_ratio(arr[i : i + window], required_return=0.0002, period=MONTHLY)
                    for i in range(len(arr) - window + 1)
                ]
            )

        act_vol = roll_annual_volatility(arr, window)
        np.testing.assert_allclose(act_vol, exp_vol, rtol=1e-12, atol=1e-12, equal_nan=True)

        out_buf = np.empty_like(exp_sortino)
        act_sortino = roll_sortino_ratio(arr, window, out=out_buf, required_return=0.0002, period=MONTHLY)
        assert act_sortino is out_buf
        np.testing.assert_allclose(act_sortino, exp_sortino, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_roll_capture_kernels_parity_including_nans_and_extreme_losses() -> None:
    rng = np.random.default_rng(52061)
    idx = pd.bdate_range("2022-01-03", periods=280)
    rets = pd.Series(rng.normal(0.0006, 0.014, size=280), index=idx)
    bench = pd.Series(rng.normal(0.0004, 0.011, size=280), index=idx)

    # Inject NaNs, all-positive/all-negative stretches, and a -100% bankruptcy point
    rets.iloc[12] = np.nan
    bench.iloc[25] = np.nan
    bench.iloc[50:75] = np.abs(bench.iloc[50:75]) + 0.001  # no down days
    rets.iloc[140] = -1.0  # triggers fallback window parity

    window = 20
    n = len(rets) - window + 1
    exp_up = pd.Series(
        [up_capture(rets.iloc[i : i + window], bench.iloc[i : i + window]) for i in range(n)],
        index=idx[window - 1 :],
    )
    exp_down = pd.Series(
        [down_capture(rets.iloc[i : i + window], bench.iloc[i : i + window]) for i in range(n)],
        index=idx[window - 1 :],
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        exp_ratio = exp_up / exp_down

    act_up = roll_up_capture(rets, bench, window=window)
    act_down = roll_down_capture(rets, bench, window=window)
    act_ratio = roll_up_down_capture(rets, bench, window=window)

    pd.testing.assert_series_equal(act_up, exp_up, check_exact=False, rtol=1e-12, atol=1e-12)
    pd.testing.assert_series_equal(act_down, exp_down, check_exact=False, rtol=1e-12, atol=1e-12)
    pd.testing.assert_series_equal(act_ratio, exp_ratio, check_exact=False, rtol=1e-12, atol=1e-12)

    # Also verify ndarray mode and short-input mode
    act_ratio_arr = roll_up_down_capture(rets.to_numpy(), bench.to_numpy(), window=window)
    assert isinstance(act_ratio_arr, np.ndarray)
    np.testing.assert_allclose(act_ratio_arr, exp_ratio.to_numpy(), rtol=1e-12, atol=1e-12, equal_nan=True)
    assert len(roll_up_down_capture(rets.iloc[:5], bench.iloc[:5], window=window)) == 0


def test_roll_annual_volatility_2d_and_deprecated_alpha_fallback() -> None:
    mat = np.array([[0.01, -0.02], [0.02, 0.01], [-0.01, 0.03], [0.00, -0.01]])
    res_2d = roll_annual_volatility(mat, window=3)
    assert res_2d.shape == (2, 2)

    with pytest.deprecated_call():
        res_dep = roll_annual_volatility(mat[:, 0], window=3, alpha_=2.0)
    np.testing.assert_allclose(res_dep, res_2d[:, 0], rtol=1e-12)
