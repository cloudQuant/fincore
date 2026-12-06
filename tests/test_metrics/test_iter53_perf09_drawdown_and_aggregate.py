"""Iteration 53 PERF53-09 parity tests for gen_drawdown_table, aggregate_returns, and consecutive_stats."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from fincore.metrics.consecutive import consecutive_stats
from fincore.metrics.drawdown import gen_drawdown_table, get_top_drawdowns
from fincore.metrics.returns import aggregate_returns, cum_returns, cum_returns_final

pytestmark = [pytest.mark.unit, pytest.mark.p2]


def test_gen_drawdown_table_matches_legacy_including_weekends_and_initial_loss() -> None:
    rng = np.random.default_rng(5309)
    # Include weekend dates and negative day-0 return
    dates = pd.date_range("2022-01-01", periods=500, freq="D", tz="UTC")
    vals = rng.normal(0.0005, 0.015, len(dates))
    vals[0] = -0.04
    returns = pd.Series(vals, index=dates)

    top_list = get_top_drawdowns(returns, top=8)
    tbl = gen_drawdown_table(returns, top=8)
    assert len(tbl) == 8
    assert tbl["Net drawdown in %"].dtype == object
    assert tbl["Duration"].dtype == object

    df_cum = cum_returns(returns, starting_value=1.0)
    for i, (p, v, r) in enumerate(top_list):
        if pd.isnull(r):
            assert pd.isna(tbl.loc[i, "Duration"])
            assert pd.isna(tbl.loc[i, "Recovery date"])
        else:
            expected_dur = len(pd.date_range(p, r, freq="B"))
            assert tbl.loc[i, "Duration"] == expected_dur
            assert tbl.loc[i, "Recovery date"] == pd.to_datetime(pd.Timestamp(r).strftime("%Y-%m-%d"))
        expected_dd = ((df_cum.loc[p] - df_cum.loc[v]) / df_cum.loc[p]) * 100.0
        assert np.isclose(float(tbl.loc[i, "Net drawdown in %"]), float(expected_dd), rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize(
    ("convert_to", "week_year"),
    [
        ("weekly", "calendar"),
        ("weekly", "iso"),
        ("monthly", "calendar"),
        ("quarterly", "calendar"),
        ("yearly", "calendar"),
    ],
)
def test_aggregate_returns_and_consecutive_match_groupby_apply_reference(
    convert_to: str,
    week_year: str,
) -> None:
    rng = np.random.default_rng(53091)
    idx = pd.date_range("2020-12-25", periods=800, freq="B", tz="UTC")
    vals = rng.normal(0.0004, 0.016, len(idx))
    vals[10] = np.nan
    returns = pd.Series(vals, index=idx, name="strat")

    actual = aggregate_returns(returns, convert_to=convert_to, week_year=week_year)
    if convert_to == "weekly":
        grp = (
            [lambda dt: dt.year, lambda dt: dt.isocalendar()[1]]
            if week_year == "calendar"
            else [lambda dt: dt.isocalendar().year, lambda dt: dt.isocalendar().week]
        )
    elif convert_to == "monthly":
        grp = [lambda dt: dt.year, lambda dt: dt.month]
    elif convert_to == "quarterly":
        grp = [lambda dt: dt.year, lambda dt: math.ceil(dt.month / 3.0)]
    else:
        grp = [lambda dt: dt.year]
    expected = returns.groupby(grp).apply(lambda s: float(cum_returns(s).iloc[-1]))
    pd.testing.assert_series_equal(actual, expected, rtol=1e-12, atol=1e-12)

    # Also test -1.0 total wipeout fallback and exact zero-return week in consecutive_stats
    wipe = returns.copy()
    wipe.iloc[25] = -1.0
    wipe_m = aggregate_returns(wipe, convert_to="monthly")
    wipe_ref = wipe.groupby([lambda dt: dt.year, lambda dt: dt.month]).apply(lambda s: float(cum_returns(s).iloc[-1]))
    pd.testing.assert_series_equal(wipe_m, wipe_ref, rtol=1e-12, atol=1e-12)

    cs = consecutive_stats(returns)
    w_ref = returns.resample("W").apply(cum_returns_final)
    m_ref = returns.resample("ME").apply(cum_returns_final)
    assert cs["max_consecutive_up_weeks"] == int(
        (w_ref > 0).groupby(((w_ref > 0) != (w_ref > 0).shift(1)).cumsum()).sum().max()
    )
    assert cs["max_consecutive_down_months"] == int(
        (m_ref < 0).groupby(((m_ref < 0) != (m_ref < 0).shift(1)).cumsum()).sum().max()
    )
