"""Iteration 52 PERF52-07 parity and edge-case tests for PIT materialization and Fama-MacBeth."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from fincore.factor_analysis.inference import fama_macbeth
from fincore.factor_analysis.pit import _validated_observation_ledger, materialize_pit_factor

if TYPE_CHECKING:
    from collections.abc import Hashable


def _reference_materialize_pit_factor(observations: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.Series:
    ledger = _validated_observation_ledger(observations, dates)
    index_entries: list[tuple[pd.Timestamp, Hashable]] = []
    values: list[float] = []
    for evaluation_date in dates:
        eligible = ledger.loc[(ledger["known_at"] <= evaluation_date) & (ledger["effective_from"] <= evaluation_date)]
        if eligible.empty:
            continue
        latest = (
            eligible.sort_values(["effective_from", "known_at", "as_of"], kind="stable")
            .groupby("asset", sort=False, observed=True)
            .tail(1)
        )
        latest = latest.loc[latest["in_universe"]]
        for asset, value in zip(latest["asset"].to_list(), latest["value"].to_list(), strict=True):
            index_entries.append((evaluation_date, asset))
            values.append(float(value))
    if not index_entries:
        idx = pd.MultiIndex.from_arrays(
            (pd.DatetimeIndex([], tz=dates.tz), pd.Index([], dtype=object)), names=("date", "asset")
        )
        return pd.Series([], index=idx, name="factor", dtype=float)
    return pd.Series(values, index=pd.MultiIndex.from_tuples(index_entries, names=("date", "asset")), name="factor")


def test_materialize_pit_factor_exact_parity_with_revisions_and_dropouts() -> None:
    rng = np.random.default_rng(5207)
    base_dates = pd.date_range("2024-01-01", periods=60, freq="D", tz="UTC")
    assets = [f"EQ_{i:02d}" for i in range(25)]
    rows = []
    seen = set()
    for _ in range(400):
        asset = str(rng.choice(assets))
        i_as = int(rng.integers(0, 50))
        i_kn = i_as + int(rng.integers(0, 4))
        i_ef = i_kn + int(rng.integers(0, 4))
        key = (asset, i_as, i_kn, i_ef)
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            {
                "asset": asset,
                "as_of": base_dates[i_as],
                "known_at": base_dates[i_kn],
                "effective_from": base_dates[i_ef],
                "value": float(rng.normal()),
                "in_universe": bool(rng.random() > 0.2),
            }
        )
    obs = pd.DataFrame(rows)
    eval_dates = pd.date_range("2024-01-05", periods=45, freq="B", tz="UTC")

    actual = materialize_pit_factor(obs, eval_dates)
    expected = _reference_materialize_pit_factor(obs, eval_dates)
    pd.testing.assert_series_equal(actual, expected, check_exact=True, check_index_type=True)


def test_fama_macbeth_vectorized_parity_with_missing_and_constant_rows() -> None:
    rng = np.random.default_rng(52071)
    dates = pd.date_range("2023-01-02", periods=80, freq="B")
    assets = [f"A{i:02d}" for i in range(30)]
    exposures = pd.DataFrame(rng.normal(size=(80, 30)), index=dates, columns=assets)
    returns = (
        0.002 + 0.85 * exposures + pd.DataFrame(rng.normal(scale=0.03, size=(80, 30)), index=dates, columns=assets)
    )

    # Inject NaNs, Inf, constant-exposure cross-section, and <2 valid cross-section
    returns.iloc[5, :10] = np.nan
    exposures.iloc[12, 3:15] = np.inf
    exposures.iloc[20, :] = 3.14  # zero cross-sectional variance -> skipped
    returns.iloc[33, 1:] = np.nan  # only 1 valid observation -> skipped

    # Reference via per-date lstsq
    alphas, betas = [], []
    for t in dates:
        y = returns.loc[t].to_numpy(dtype=float)
        x = exposures.loc[t].to_numpy(dtype=float)
        m = np.isfinite(y) & np.isfinite(x)
        if m.sum() < 2 or np.std(x[m]) < 1e-15:
            continue
        coef, _, _, _ = np.linalg.lstsq(np.column_stack((np.ones(m.sum()), x[m])), y[m], rcond=None)
        alphas.append(float(coef[0]))
        betas.append(float(coef[1]))

    res = fama_macbeth(returns, exposures, covariance="newey-west", newey_west_lags=3)
    assert res.attrs["n_cross_sections"] == len(betas)
    assert np.isclose(res.loc["intercept", "mean"], np.mean(alphas), rtol=1e-12, atol=1e-12)
    assert np.isclose(res.loc["exposure", "mean"], np.mean(betas), rtol=1e-12, atol=1e-12)
