"""Iteration 52 PERF52-01 parity and regression tests for vectorized weights and turnover."""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
import pytest

from fincore.factor_analysis.performance import _to_weights, factor_weights, quantile_turnover


def _reference_factor_weights(
    factor_data: pd.DataFrame,
    *,
    demeaned: bool,
    group_adjust: bool,
    equal_weight: bool,
) -> pd.Series:
    copied = factor_data.copy(deep=True)
    copied.index = copied.index.set_names(("date", "asset"))
    date_key = pd.DatetimeIndex(copied.index.get_level_values(0), name="date")
    keys: list[object] = [date_key]
    if group_adjust:
        keys.append(copied["group"])

    def _legacy_pass(values: pd.Series, group_keys: list[object], *, dm: bool, ew: bool) -> pd.Series:
        out = pd.Series(np.nan, index=values.index, name="factor", dtype=float)
        for _, grp in values.groupby(list(group_keys), observed=False, sort=True):
            out.loc[grp.index] = _to_weights(grp, demeaned=dm, equal_weight=ew)
        return out

    w = _legacy_pass(copied["factor"], keys, dm=demeaned, ew=equal_weight)
    if group_adjust:
        w = _legacy_pass(w, [date_key], dm=False, ew=False)
    w.name = "factor"
    return w


def _reference_quantile_turnover(quantile_factor: pd.Series, quantile: int, period: int) -> pd.Series:
    copied = quantile_factor.copy(deep=True)
    copied.index = copied.index.set_names(("date", "asset"))
    selected = copied[copied == quantile]
    if selected.empty:
        return pd.Series([], dtype=float, name=quantile)
    dates: list[object] = []
    names: list[set[object]] = []
    for date, grp in selected.groupby(level="date", observed=False, sort=True):
        dates.append(date)
        names.append(set(grp.index.get_level_values("asset")))
    selected_dates = pd.DatetimeIndex(dates, name="date")
    source_dates = pd.DatetimeIndex(copied.index.levels[0], name="date")
    index = source_dates if selected_dates.equals(source_dates) else selected_dates
    turnover = pd.Series(np.nan, index=index, name=quantile, dtype=float)
    for pos in range(period, len(names)):
        current = names[pos]
        turnover.iloc[pos] = len(current - names[pos - period]) / len(current) if current else np.nan
    return turnover


@pytest.mark.parametrize(
    ("demeaned", "group_adjust", "equal_weight"),
    list(product((False, True), repeat=3)),
)
def test_vectorized_factor_weights_matches_reference_across_all_modes(
    demeaned: bool,
    group_adjust: bool,
    equal_weight: bool,
) -> None:
    rng = np.random.default_rng(20261206)
    dates = pd.bdate_range("2024-01-02", periods=20, tz="UTC")
    assets = [f"A{i:02d}" for i in range(24)]
    index = pd.MultiIndex.from_product((dates, assets), names=("date", "asset"))
    df = pd.DataFrame(
        {
            "factor": rng.normal(size=len(index)),
            "1D": rng.normal(size=len(index)),
            "group": rng.choice(["G1", "G2", "G3", None], size=len(index)),
        },
        index=index,
    )
    # Include flat cross-sections, exact median ties, and missing factor values
    df.iloc[:24, 0] = 3.0
    df.iloc[24:32, 0] = np.nan

    actual = factor_weights(df, demeaned=demeaned, group_adjust=group_adjust, equal_weight=equal_weight)
    expected = _reference_factor_weights(
        df,
        demeaned=demeaned,
        group_adjust=group_adjust,
        equal_weight=equal_weight,
    )
    pd.testing.assert_series_equal(actual, expected, check_exact=False, rtol=1e-13, atol=1e-15)


def test_vectorized_quantile_turnover_matches_reference_for_dense_sparse_and_unsorted() -> None:
    rng = np.random.default_rng(77)
    dates = pd.bdate_range("2024-02-01", periods=18)
    assets = [f"S{i:02d}" for i in range(15)]
    index = pd.MultiIndex.from_product((dates, assets), names=("date", "asset"))
    qf = pd.Series(rng.integers(1, 6, size=len(index)), index=index, name="factor_quantile")

    # Sparse date where quantile 1 is absent, preserving unused MultiIndex date level
    qf_sparse = qf.copy()
    qf_sparse.loc[dates[4]] = 2

    # Unsorted MultiIndex with duplicate (date, asset) observation
    shuffled = qf.sample(frac=1.0, random_state=9)
    dup_series = pd.concat([shuffled, shuffled.iloc[:3]])

    for series in (qf, qf_sparse, dup_series):
        for q in (1, 3, 5, 99):
            for period in (1, 4):
                actual = quantile_turnover(series, q, period=period)
                expected = _reference_quantile_turnover(series, q, period=period)
                pd.testing.assert_series_equal(actual, expected, check_exact=True)
                assert getattr(actual.index, "freq", None) == getattr(expected.index, "freq", None)
