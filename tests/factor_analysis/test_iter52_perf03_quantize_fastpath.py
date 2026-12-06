"""Iteration 52 PERF52-03 parity and regression tests for vectorized quantize_factor."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fincore.factor_analysis.data import _quantile_calculation, compute_forward_returns, quantize_factor


def _reference_quantize(
    factor_data: pd.DataFrame,
    *,
    quantiles: int | list[float] | None = 5,
    bins: int | list[float] | None = None,
    by_group: bool = False,
    no_raise: bool = False,
    zero_aware: bool = False,
) -> pd.Series:
    data = factor_data.copy(deep=True)
    data.index = data.index.set_names(("date", "asset"))
    groupers = [data.index.get_level_values("date")]
    if by_group:
        groupers.append(data["group"])
    res = data.groupby(groupers, observed=False, group_keys=False, sort=True)["factor"].apply(
        _quantile_calculation,
        quantiles=quantiles,
        bins=bins,
        zero_aware=zero_aware,
        no_raise=no_raise,
    )
    res.name = "factor_quantile"
    return res.dropna()


@pytest.mark.parametrize("by_group", (False, True))
@pytest.mark.parametrize("quantiles", (1, 2, 5, 10))
def test_vectorized_quantize_factor_matches_qcut_exact_values_index_and_dtype(
    by_group: bool,
    quantiles: int,
) -> None:
    rng = np.random.default_rng(5203)
    dates = pd.bdate_range("2024-01-02", periods=15, tz="UTC")
    assets = [f"A{i:02d}" for i in range(30)]
    index = pd.MultiIndex.from_product((dates, assets), names=("date", "asset"))

    dense = pd.DataFrame(
        {
            "factor": rng.normal(size=len(index)),
            "group": rng.choice(["G1", "G2", "G3"], size=len(index)),
        },
        index=index,
    )
    shuffled = dense.sample(frac=1.0, random_state=11)
    with_nans = dense.copy()
    with_nans.iloc[4:10, 0] = np.nan
    with_nans.iloc[25, 1] = None

    cat_unobserved = dense.copy()
    cat_unobserved["group"] = pd.Categorical(
        cat_unobserved["group"],
        categories=["G1", "G2", "G3", "G_EMPTY"],
    )

    for frame in (dense, shuffled, with_nans):
        actual = quantize_factor(frame, quantiles=quantiles, by_group=by_group)
        expected = _reference_quantize(frame, quantiles=quantiles, by_group=by_group)
        pd.testing.assert_series_equal(actual, expected, check_exact=True, check_dtype=True)

    actual_cat = quantize_factor(cat_unobserved, quantiles=quantiles, by_group=by_group, no_raise=True)
    expected_cat = _reference_quantize(cat_unobserved, quantiles=quantiles, by_group=by_group, no_raise=True)
    pd.testing.assert_series_equal(actual_cat, expected_cat, check_exact=True, check_dtype=True)


def test_quantize_factor_falls_back_cleanly_on_duplicate_edges_and_ties() -> None:
    dates = pd.bdate_range("2024-02-01", periods=3)
    assets = [f"A{i:02d}" for i in range(8)]
    index = pd.MultiIndex.from_product((dates, assets), names=("date", "asset"))
    # Degenerate tied cross-section triggers pd.qcut duplicate-edge handling
    tied = pd.DataFrame({"factor": [1.0] * 6 + [2.0, 3.0] + list(np.linspace(0.0, 1.0, 16))}, index=index)

    with pytest.raises(ValueError, match="Bin edges must be unique"):
        quantize_factor(tied, quantiles=4, no_raise=False)

    actual = quantize_factor(tied, quantiles=4, no_raise=True)
    expected = _reference_quantize(tied, quantiles=4, no_raise=True)
    pd.testing.assert_series_equal(actual, expected, check_exact=True, check_dtype=True)


def test_compute_forward_returns_period_label_vectorized_lookup() -> None:
    dates = pd.bdate_range("2024-03-01", periods=10)
    assets = ["AAPL", "MSFT"]
    factor_idx = pd.MultiIndex.from_product((dates[:6], assets), names=("date", "asset"))
    factor = pd.Series(np.arange(len(factor_idx), dtype=float), index=factor_idx)
    prices = pd.DataFrame(
        100.0 + np.arange(len(dates) * 2, dtype=float).reshape(len(dates), 2),
        index=dates,
        columns=assets,
    )
    fwd = compute_forward_returns(factor, prices, periods=(1, 3, 20))
    assert list(fwd.columns) == ["1D", "3D", "20D"]
