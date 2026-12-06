from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fincore.attribution.brinson import BrinsonAttribution, brinson_cumulative, brinson_results


def test_brinson_calculate_aligns_permuted_weight_and_benchmark_columns() -> None:
    idx = pd.to_datetime(["2024-01-02", "2024-01-03"])
    returns = pd.DataFrame({"AAPL": [0.10, 0.05], "MSFT": [-0.02, 0.01]}, index=idx)
    weights_fwd = pd.DataFrame({"AAPL": [0.8, 0.8], "MSFT": [0.2, 0.2]}, index=idx)
    weights_rev = pd.DataFrame({"MSFT": [0.2, 0.2], "AAPL": [0.8, 0.8]}, index=idx[::-1])
    bench_rev = pd.DataFrame({"MSFT": [-0.01, 0.0], "AAPL": [0.04, 0.02]}, index=idx[::-1])
    bench_fwd = bench_rev.loc[idx, ["AAPL", "MSFT"]]

    expected = BrinsonAttribution().calculate(returns, benchmark_returns=bench_fwd, weights=weights_fwd)
    actual = BrinsonAttribution().calculate(returns, benchmark_returns=bench_rev, weights=weights_rev)
    pd.testing.assert_frame_equal(actual, expected)


def test_brinson_validates_empty_frames_missing_columns_and_mixed_1d_2d_inputs() -> None:
    with pytest.raises(ValueError, match="non-empty DataFrame"):
        BrinsonAttribution().calculate(pd.DataFrame())

    idx = pd.date_range("2024-01-02", periods=2)
    returns = pd.DataFrame({"AAPL": [0.01, 0.02], "MSFT": [0.0, 0.01]}, index=idx)
    with pytest.raises(ValueError, match="missing required asset columns"):
        BrinsonAttribution().calculate(returns, weights=pd.DataFrame({"AAPL": [1.0, 1.0]}, index=idx))

    rp_1d = np.array([0.02, 0.01])
    rb_2d = np.array([[0.01, 0.005]])
    wp = np.array([0.6, 0.4])
    wb = np.array([0.5, 0.5])
    res = brinson_results(rp_1d, rb_2d, wp, wb)
    assert len(res) == 1
    cum = brinson_cumulative(rp_1d, rb_2d, wp, wb)
    assert np.isclose(cum["total"], res["total"].iloc[0])

    with pytest.raises(ValueError, match="periods length"):
        brinson_results(np.zeros((2, 2)), np.zeros((2, 2)), np.full((2, 2), 0.5), np.full((2, 2), 0.5), periods=["p0"])
