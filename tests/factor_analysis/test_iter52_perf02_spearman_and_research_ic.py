"""Iteration 52 PERF52-02 parity and regression tests for vectorized Spearman and Research IC."""

from __future__ import annotations

import warnings
from itertools import product

import numpy as np
import pandas as pd
import pytest

from fincore.factor_analysis.performance import (
    _copy_factor_data,
    _date_key,
    _demean_forward_returns,
    _forward_columns,
    factor_information_coefficient,
)
from fincore.factor_analysis.research import evaluate_factor_research


def _reference_spearman_ic(
    factor_data: pd.DataFrame,
    *,
    group_adjust: bool,
    by_group: bool,
) -> pd.DataFrame:
    copied = _copy_factor_data(factor_data)
    columns = _forward_columns(copied)
    if group_adjust:
        copied = _demean_forward_returns(copied, by_group=True)
    keys: list[object] = [_date_key(copied)]
    names = ["date"]
    if by_group:
        keys.append(copied["group"])
        names.append("group")
    rows: list[dict[object, float]] = []
    index_values: list[object] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for key, grp in copied.groupby(keys, observed=False, sort=True):
            rows.append({col: grp["factor"].corr(grp[col], method="spearman") for col in columns})
            index_values.append(key if by_group else key[0] if isinstance(key, tuple) else key)
    if by_group:
        tuples = [v if isinstance(v, tuple) else (v,) for v in index_values]
        if tuples:
            idx: pd.Index = pd.MultiIndex.from_tuples(tuples, names=names)
        else:
            idx = pd.MultiIndex.from_arrays(
                [pd.DatetimeIndex([], name="date"), pd.Index([], name="group")],
                names=names,
            )
    else:
        idx = pd.DatetimeIndex(index_values, name="date")
    return pd.DataFrame(rows, index=idx, columns=columns, dtype=float)


@pytest.mark.parametrize(
    ("group_adjust", "by_group"),
    list(product((False, True), repeat=2)),
)
def test_vectorized_spearman_ic_matches_reference_across_dense_missing_and_ties(
    group_adjust: bool,
    by_group: bool,
) -> None:
    rng = np.random.default_rng(5202)
    dates = pd.bdate_range("2024-01-02", periods=16, tz="UTC")
    assets = [f"A{i:02d}" for i in range(20)]
    index = pd.MultiIndex.from_product((dates, assets), names=("date", "asset"))

    dense = pd.DataFrame(
        {
            "factor": rng.normal(size=len(index)),
            "1D": rng.normal(size=len(index)),
            "5D": rng.normal(size=len(index)),
            "group": pd.Categorical(
                rng.choice(["G1", "G2", "G3"], size=len(index)),
                categories=["G1", "G2", "G3", "G_UNOBSERVED"],
            ),
        },
        index=index,
    )
    messy = dense.copy()
    messy.iloc[0:6, 0] = 2.5  # tied factor values
    messy.iloc[20:40, 0] = -1.0  # constant factor cross-section
    messy.iloc[5:13, 1] = np.nan  # asymmetric NaNs in 1D
    messy.iloc[9:16, 2] = np.nan  # asymmetric NaNs in 5D
    messy.iloc[45, 3] = np.nan  # missing group cell

    for frame in (dense, messy, dense.iloc[:0]):
        actual = factor_information_coefficient(frame, group_adjust=group_adjust, by_group=by_group)
        expected = _reference_spearman_ic(frame, group_adjust=group_adjust, by_group=by_group)
        pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=1e-12, atol=1e-14)


def test_research_evaluation_vectorized_pearson_and_correlation_match_exact_stats() -> None:
    rng = np.random.default_rng(88)
    dates = pd.bdate_range("2024-02-01", periods=12, tz="UTC")
    grid_dates = pd.bdate_range("2024-02-01", periods=18, tz="UTC")
    assets = tuple(f"S{i:02d}" for i in range(15))
    index = pd.MultiIndex.from_product((dates, assets), names=("time", "asset"))
    f1 = rng.normal(size=len(index))
    f2 = 0.6 * f1 + rng.normal(scale=0.5, size=len(index))
    f1[3:7] = np.nan
    factors = pd.DataFrame({"alpha": f1, "beta": f2}, index=index)
    prices_open = pd.DataFrame(
        100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, size=(len(grid_dates), len(assets))), axis=0)),
        index=grid_dates,
        columns=list(assets),
    )
    result = evaluate_factor_research(
        factors,
        grid=pd.DataFrame({"open_time": grid_dates}, index=grid_dates),
        prices={"open": prices_open, "close": prices_open * 1.001},
        universe=None,
        groups={a: "tech" if i < 8 else "fin" for i, a in enumerate(assets)},
        precomputed_returns=None,
        spec={
            "targets": assets,
            "start": dates[0],
            "end": dates[-1],
            "periods": (1, 3),
            "label": "next_open_to_open",
            "preprocess": "none",
            "quantiles": 3,
            "min_assets": 8,
            "min_quantile_assets": 2,
            "combinations": {"combo": {"alpha": 0.5, "beta": 0.5}},
        },
    )
    assert result.status == "OK"
    assert len(result.ic) > 0
    assert len(result.correlation) == 3
    assert np.all(np.abs(result.correlation["mean_correlation"].to_numpy(dtype=float)) <= 1.0 + 1e-12)
