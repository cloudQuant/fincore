"""Iteration 53 PERF53-10 parity tests for perf_attrib deduplication and position concentration."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fincore.attribution import performance as perf_mod
from fincore.portfolio.positions import get_max_median_position_concentration, get_percent_alloc

pytestmark = [pytest.mark.unit, pytest.mark.p2]


def test_perf_attrib_computes_exposures_once_and_matches_core_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(5310)
    dates = pd.bdate_range("2023-01-02", periods=60, tz="UTC")
    tickers = [f"EQ{i:02d}" for i in range(15)]
    factors = ["F_MKT", "F_VAL", "F_MOM"]

    returns = pd.Series(rng.normal(0.0005, 0.014, len(dates)), index=dates, name="ret")
    pos_df = pd.DataFrame(rng.uniform(-5e4, 1e5, (len(dates), len(tickers))), index=dates, columns=tickers)
    pos_df["cash"] = 2e5
    fac_ret = pd.DataFrame(rng.normal(0.0002, 0.01, (len(dates), len(factors))), index=dates, columns=factors)
    mi = pd.MultiIndex.from_product((dates, tickers), names=("dt", "ticker"))
    fac_load = pd.DataFrame(rng.normal(0.0, 0.8, (len(mi), len(factors))), index=mi, columns=factors)

    calls = 0
    real_exp = perf_mod.compute_exposures_internal

    def spy_exp(*args: object, **kwargs: object) -> pd.DataFrame:
        nonlocal calls
        calls += 1
        return real_exp(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(perf_mod, "compute_exposures_internal", spy_exp)
    expos, attrib = perf_mod.perf_attrib(returns, pos_df, fac_ret, fac_load)
    assert calls == 1

    stacked_pos = perf_mod.normalize_and_stack_positions(pos_df, pos_in_dollars=True)
    ref_expos, ref_attrib = perf_mod.perf_attrib_core(returns, stacked_pos, fac_ret, fac_load)
    pd.testing.assert_frame_equal(expos, ref_expos, rtol=1e-13, atol=1e-15)
    pd.testing.assert_frame_equal(attrib, ref_attrib, rtol=1e-13, atol=1e-15)


def test_get_max_median_position_concentration_matches_pandas_where_including_all_long_or_short_rows() -> None:
    rng = np.random.default_rng(53101)
    idx = pd.bdate_range("2023-01-02", periods=80, tz="UTC")
    pos = pd.DataFrame(rng.uniform(-100.0, 150.0, (80, 12)), index=idx, columns=[f"A{i}" for i in range(12)])
    pos.iloc[5] = np.abs(pos.iloc[5]) + 10.0  # all-long row (no shorts)
    pos.iloc[12] = -np.abs(pos.iloc[12]) - 10.0  # all-short row
    pos["cash"] = 500.0
    pos.iloc[20] = 0.0  # zero total row

    actual = get_max_median_position_concentration(pos)

    expos = get_percent_alloc(pos).drop("cash", axis=1)
    longs = expos.where(expos > 0)
    shorts = expos.where(expos < 0)
    expected = pd.DataFrame(
        {
            "max_long": longs.max(axis=1),
            "median_long": longs.median(axis=1),
            "median_short": shorts.median(axis=1),
            "max_short": shorts.min(axis=1),
        }
    )
    pd.testing.assert_frame_equal(actual, expected, rtol=1e-13, atol=1e-15)
