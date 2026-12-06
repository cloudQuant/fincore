from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from fincore.attribution.style import (
    calculate_regression_attribution,
    calculate_style_tilts,
    style_analysis,
)


def test_style_analysis_handles_disjoint_metadata_and_rejects_empty_returns() -> None:
    with pytest.raises(ValueError, match="non-empty DataFrame"):
        style_analysis(pd.DataFrame())

    rets = pd.DataFrame(
        {"AAPL": [0.01, -0.01, 0.02, 0.005], "MSFT": [0.005, 0.01, -0.005, 0.015]},
        index=pd.date_range("2024-01-02", periods=4),
    )
    res = style_analysis(
        rets,
        market_caps=pd.Series({"UNMAPPED": 1e10}),
        value_scores=pd.Series({"UNMAPPED": 1.5}),
    )
    assert "equal_weight" in res.exposures.columns
    assert "value" in res.exposures.columns


def test_calculate_style_tilts_preserves_duplicate_dates_without_fragmentation_warnings() -> None:
    dup_idx = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-04", "2024-01-05"])
    rng = np.random.default_rng(7)
    cols = {f"A{i}": rng.normal(0.0, 0.01, len(dup_idx)) for i in range(15)}
    rets = pd.DataFrame(cols, index=dup_idx)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tilts = calculate_style_tilts(rets, window=2)
    assert len(tilts) == 3
    assert list(tilts.index) == list(dup_idx[2:])
    assert not [w for w in caught if "fragmented" in str(w.message)]


def test_calculate_regression_attribution_ignores_infinite_observations() -> None:
    idx = pd.date_range("2024-01-02", periods=6)
    port = pd.Series([0.01, 0.02, np.inf, -0.01, 0.015, 0.005], index=idx)
    styles = pd.DataFrame({"val": [0.01, 0.015, 0.02, -0.005, 0.01, 0.005]}, index=idx)
    exposures = pd.DataFrame({"val": [1.0]})

    out = calculate_regression_attribution(port, style_returns=styles, style_exposures=exposures)
    assert np.isfinite(out["val"])
    assert np.isfinite(out["residual"])
