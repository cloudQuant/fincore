"""Iteration 53 PERF53-02 parity tests for grouped IC reuse and batch turnover/autocorrelation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fincore.factor_analysis import analysis, data, performance

pytestmark = [pytest.mark.unit, pytest.mark.p0]


def test_batch_turnover_and_rank_autocorrelation_match_scalar_kernels() -> None:
    rng = np.random.default_rng(5302)
    dates = pd.bdate_range("2024-02-01", periods=30, tz="UTC")
    price_dates = pd.bdate_range("2024-02-01", periods=40, tz="UTC")
    assets = [f"EQ{i:02d}" for i in range(25)]
    idx = pd.MultiIndex.from_product((dates, assets), names=("date", "asset"))
    raw = pd.Series(rng.normal(size=len(idx)), index=idx, name="factor")
    raw.iloc[3::17] = np.nan
    prices = pd.DataFrame(
        100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.016, (len(price_dates), len(assets))), axis=0)),
        index=price_dates,
        columns=assets,
    )
    clean = data.prepare_factor_data(raw, prices, quantiles=5, periods=(1, 5), max_loss=1.0).data
    # Drop quantile 5 on one specific date to test partial-date quantile turnover
    drop_q5 = (clean.index.get_level_values(0) == dates[7]) & (clean["factor_quantile"] == 5)
    clean = clean.loc[~drop_q5].copy()

    lags = (1, 3, 5)
    quantiles = (1, 2, 3, 4, 5)
    batch_turnover = performance._batch_positive_quantile_turnover_tables(clean["factor_quantile"], quantiles, lags)
    for lag in lags:
        expected_turnover = pd.DataFrame(
            {q: performance.quantile_turnover(clean["factor_quantile"], q, period=lag) for q in quantiles}
        )
        pd.testing.assert_frame_equal(batch_turnover[lag], expected_turnover, check_exact=True, check_freq=True)

    auto_table = analysis._rank_autocorrelation_table(clean, lags)
    ranks = clean["factor"].groupby(level="date", observed=False, sort=True).rank().unstack("asset")
    for lag in lags:
        legacy_corr = ranks.corrwith(ranks.shift(lag), axis=1).rename(lag)
        pd.testing.assert_series_equal(auto_table[lag], legacy_corr, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("group_neutral", (False, True))
def test_categorical_by_group_reuses_batch_ic_with_exact_parity(
    group_neutral: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(53020)
    dates = pd.bdate_range("2024-03-01", periods=18, tz="UTC")
    price_dates = pd.bdate_range("2024-03-01", periods=28, tz="UTC")
    assets = [f"A{i:02d}" for i in range(24)]
    groups = {a: f"Sec_{i % 4}" for i, a in enumerate(assets)}
    idx = pd.MultiIndex.from_product((dates, assets), names=("date", "asset"))
    raw = pd.Series(rng.normal(size=len(idx)), index=idx)
    prices = pd.DataFrame(
        100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.015, (len(price_dates), len(assets))), axis=0)),
        index=price_dates,
        columns=assets,
    )
    clean = data.prepare_factor_data(
        raw, prices, groupby=groups, quantiles=4, binning_by_group=True, periods=(1, 5), max_loss=1.0
    ).data
    assert isinstance(clean["group"].dtype, pd.CategoricalDtype)

    ic_calls = 0
    real_ic = performance.factor_information_coefficient

    def counting_ic(*args: object, **kwargs: object) -> pd.DataFrame:
        nonlocal ic_calls
        ic_calls += 1
        return real_ic(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(performance, "factor_information_coefficient", counting_ic)
    model = analysis.analyze_factor(
        clean,
        by_group=True,
        group_neutral=group_neutral,
        turnover_periods=(1, 3),
        include_portfolio_inputs=False,
    )
    # Without reuse across 4 groups, ic_calls would be 6 or 7; with batch reuse it is <= 4!
    assert ic_calls <= 4
    for grp, grp_model in model.grouped_results.items():
        sub = clean.loc[clean["group"] == grp]
        expected_ic = real_ic(sub)
        pd.testing.assert_frame_equal(grp_model.information_coefficient, expected_ic, check_exact=True)
