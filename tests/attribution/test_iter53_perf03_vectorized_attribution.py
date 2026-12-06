"""Iteration 53 PERF53-03 parity tests for vectorized style and Brinson attribution."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fincore.attribution.brinson import (
    BrinsonAttribution,
    _carino_k,
    brinson_attribution,
    brinson_cumulative,
    brinson_results,
)
from fincore.attribution.style import analyze_performance_by_style, calculate_style_tilts, style_analysis

pytestmark = [pytest.mark.unit, pytest.mark.p0]


def _legacy_style_tilts(returns: pd.DataFrame, window: int = 252) -> pd.DataFrame:
    n_periods, n_assets = returns.shape
    effective_window = min(window, n_periods - 1)
    if effective_window < 2:
        return pd.DataFrame()
    assets = list(returns.columns)
    col_order: list[str] = []
    for suffixes in (("large", "small"), ("winner", "loser"), ("value", "growth"), ("high_vol", "low_vol")):
        for asset in assets:
            col_order.append(f"{asset}_{suffixes[0]}")
            col_order.append(f"{asset}_{suffixes[1]}")
    matrix = np.zeros((n_periods - effective_window, len(col_order)), dtype=float)
    n_a = len(assets)
    for row_idx, t in enumerate(range(effective_window, n_periods)):
        hist = returns.iloc[:t]
        size_ranks = hist.iloc[-1].rank(ascending=True).to_numpy(dtype=float)
        cum_s = (1 + hist.tail(window)).prod() - 1
        cum_vals = cum_s.to_numpy(dtype=float)
        value_ranks = cum_s.rank(ascending=True).to_numpy(dtype=float)
        vol_s = hist.tail(60).std()
        vol_vals = vol_s.to_numpy(dtype=float)
        vol_med = float(vol_s.median())
        for j in range(n_a):
            matrix[row_idx, 2 * j] = 1.0 if size_ranks[j] <= n_assets / 3 else 0.0
            matrix[row_idx, 2 * j + 1] = 1.0 if size_ranks[j] > 2 * n_assets / 3 else 0.0
            matrix[row_idx, 2 * n_a + 2 * j] = 1.0 if cum_vals[j] > 0 else 0.0
            matrix[row_idx, 2 * n_a + 2 * j + 1] = 1.0 if cum_vals[j] <= 0 else 0.0
            matrix[row_idx, 4 * n_a + 2 * j] = 1.0 if value_ranks[j] <= n_assets / 2 else 0.0
            matrix[row_idx, 4 * n_a + 2 * j + 1] = 1.0 if value_ranks[j] > n_assets / 2 else 0.0
            matrix[row_idx, 6 * n_a + 2 * j] = 1.0 if vol_vals[j] >= vol_med else 0.0
            matrix[row_idx, 6 * n_a + 2 * j + 1] = 1.0 if vol_vals[j] < vol_med else 0.0
    return pd.DataFrame(matrix, index=returns.index[effective_window:], columns=col_order)


def test_calculate_style_tilts_and_perf_by_style_match_legacy_with_ties_and_nans() -> None:
    rng = np.random.default_rng(5303)
    dates = pd.bdate_range("2023-01-02", periods=95)
    assets = [f"EQ{i}" for i in range(9)]
    arr = rng.normal(0.0004, 0.018, (len(dates), len(assets)))
    # Inject exact multiplicative zero-return tie (1.25 * 0.80 - 1 == 0) and NaN
    arr[10:30, 0] = 0.0
    arr[10, 0] = 0.25
    arr[11, 0] = -0.20
    arr[15, 2] = np.nan
    arr[:, 3] = arr[:, 4]  # exact cross-sectional tie across two assets
    returns = pd.DataFrame(arr, index=dates, columns=assets)

    tilts = calculate_style_tilts(returns, window=20)
    expected = _legacy_style_tilts(returns, window=20)
    pd.testing.assert_frame_equal(tilts, expected, check_exact=True)

    style_res = style_analysis(returns)
    assert isinstance(style_res.style_summary, dict)
    assert set(style_res.style_summary) == set(style_res.returns_by_style.index)

    perf = analyze_performance_by_style(returns, style_res.exposures)
    assert perf.index.name == "Period"
    assert list(perf.columns) == [f"{c}_return" for c in style_res.exposures.columns]
    for idx, col in enumerate(style_res.exposures.columns):
        w = style_res.exposures[col].reindex(assets, fill_value=0.0).fillna(0.0)
        tot = float(w.sum())
        expected_col = (returns.mul(w / tot, axis=1)).sum(axis=1).to_numpy() if tot > 0 else np.zeros(len(returns))
        np.testing.assert_allclose(perf.iloc[:, idx].to_numpy(), expected_col, rtol=1e-12, atol=1e-12)


def test_brinson_vectorized_suite_matches_scalar_per_period_reference() -> None:
    rng = np.random.default_rng(53031)
    dates = pd.bdate_range("2023-01-02", periods=120)
    assets = [f"A{i}" for i in range(12)]
    sec_map = {"Tech": assets[:4], "Fin": assets[4:8], "Health": assets[8:]}
    ret = pd.DataFrame(rng.normal(0.0005, 0.015, (len(dates), len(assets))), index=dates, columns=assets)
    bench = pd.DataFrame(rng.normal(0.0003, 0.012, (len(dates), len(assets))), index=dates, columns=assets)
    raw_w = rng.uniform(0.01, 0.2, (len(dates), len(assets)))
    weights = pd.DataFrame(raw_w / raw_w.sum(axis=1, keepdims=True), index=dates, columns=assets)

    ba = BrinsonAttribution(sec_map)
    calc_df = ba.calculate(ret, benchmark_returns=bench, weights=weights)

    sec_r = pd.DataFrame({s: ret[cols].mean(axis=1) for s, cols in sec_map.items()})
    sec_b = pd.DataFrame({s: bench[cols].mean(axis=1) for s, cols in sec_map.items()})
    sec_w = pd.DataFrame({s: weights[cols].sum(axis=1) for s, cols in sec_map.items()})
    wb = np.full_like(sec_w.to_numpy(), 1.0 / len(sec_map))

    ref_rows = [brinson_attribution(sec_r.iloc[t], sec_b.iloc[t], sec_w.iloc[t], wb[t]) for t in range(len(dates))]
    ref_df = pd.DataFrame(
        {
            "period": np.arange(len(dates), dtype=np.int64),
            "allocation": [r["allocation"] for r in ref_rows],
            "selection": [r["selection"] for r in ref_rows],
            "interaction": [r["interaction"] for r in ref_rows],
            "total": [r["total"] for r in ref_rows],
        }
    )
    pd.testing.assert_frame_equal(calc_df, ref_df, rtol=1e-12, atol=1e-12)

    # Also test exact equality branch in Carino linking (rp == rb on a period)
    sec_r_eq = sec_r.to_numpy(copy=True)
    sec_b_eq = sec_b.to_numpy(copy=True)
    sec_w_eq = sec_w.to_numpy(copy=True)
    sec_r_eq[5] = sec_b_eq[5]
    wb[5] = sec_w_eq[5]
    res_df = brinson_results(sec_r_eq, sec_b_eq, sec_w_eq, wb)
    assert len(res_df) == len(dates)

    cum = brinson_cumulative(sec_r_eq, sec_b_eq, sec_w_eq, wb)
    rp_p = np.sum(sec_w_eq * sec_r_eq, axis=1)
    rb_p = np.sum(wb * sec_b_eq, axis=1)
    k_ref = np.array([_carino_k(float(a), float(b)) for a, b in zip(rp_p, rb_p, strict=True)])
    rp_cum = float(np.prod(1.0 + rp_p) - 1.0)
    rb_cum = float(np.prod(1.0 + rb_p) - 1.0)
    scale_ref = k_ref / _carino_k(rp_cum, rb_cum)
    assert np.isclose(cum["allocation"], np.sum(scale_ref * res_df["allocation"].to_numpy()), rtol=1e-12, atol=1e-12)
    assert np.isclose(cum["total"], rp_cum - rb_cum, rtol=1e-10, atol=1e-12)
