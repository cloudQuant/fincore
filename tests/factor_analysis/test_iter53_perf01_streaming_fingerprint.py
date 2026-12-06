"""Iteration 53 PERF53-01 parity and streaming-path tests for fingerprint_value."""

from __future__ import annotations

from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from fincore.factor_analysis import analysis, data, models

pytestmark = [pytest.mark.unit, pytest.mark.p0]


def test_categorical_series_and_dataframe_stream_byte_identically_to_legacy() -> None:
    dates = pd.bdate_range("2024-01-02", periods=30, tz="UTC")
    assets = [f"EQ{i:02d}" for i in range(16)]
    idx = pd.MultiIndex.from_product((dates, assets), names=("date", "asset"))
    rng = np.random.default_rng(20261206)

    for cats in (
        ["Sec_A", "Sec_B", "Sec_C"],
        [10, 20, 30],
        pd.date_range("2024-01-01", periods=3, tz="UTC"),
    ):
        codes = rng.integers(-1, 3, size=len(idx))
        cat_col = pd.Categorical.from_codes(codes, categories=cats, ordered=False)
        df = pd.DataFrame(
            {
                "factor": rng.normal(size=len(idx)),
                "group": cat_col,
                "factor_quantile": rng.integers(1, 6, size=len(idx)),
            },
            index=idx,
        )
        expected = sha256(models._fingerprint_bytes(df)).hexdigest()
        writer = models._FingerprintDigestWriter(sha256())
        # Must stream cleanly without raising _FingerprintNotStreamable
        encoded_len = models._stream_fingerprint(df, writer)
        writer.finish()
        assert encoded_len == len(models._fingerprint_bytes(df))
        assert writer._digest.hexdigest() == expected
        assert models.fingerprint_value(df) == expected


def test_analyze_factor_by_group_with_portfolio_inputs_streams_and_matches_legacy() -> None:
    rng = np.random.default_rng(101)
    dates = pd.bdate_range("2023-06-01", periods=25, tz="UTC")
    price_dates = pd.bdate_range("2023-06-01", periods=35, tz="UTC")
    assets = [f"A{i:02d}" for i in range(20)]
    m_idx = pd.MultiIndex.from_product((dates, assets), names=("date", "asset"))
    raw = pd.Series(rng.normal(size=len(m_idx)), index=m_idx, name="factor")
    prices = pd.DataFrame(
        100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.015, (len(price_dates), len(assets))), axis=0)),
        index=price_dates,
        columns=assets,
    )
    groups = {a: f"G{i % 4}" for i, a in enumerate(assets)}
    clean = data.prepare_factor_data(
        raw, prices, groupby=groups, quantiles=4, binning_by_group=True, periods=(1, 5), max_loss=1.0
    ).data

    model = analysis.analyze_factor(
        clean,
        long_short=True,
        group_neutral=True,
        by_group=True,
        periods=("1D", "5D"),
        turnover_periods=(1, 2),
        include_portfolio_inputs=True,
    )
    # Streaming FactorAnalysisModel directly must succeed and match legacy _fingerprint_bytes
    expected = sha256(models._fingerprint_bytes(model)).hexdigest()
    writer = models._FingerprintDigestWriter(sha256())
    models._stream_fingerprint(model, writer)
    writer.finish()
    assert writer._digest.hexdigest() == expected
    assert models.fingerprint_value(model) == expected


def test_integer_tuple_bounded_lut_and_wide_range_match_legacy_across_dtypes() -> None:
    rng = np.random.default_rng(5301)
    cases = [
        rng.integers(-1, 12, size=500, dtype=np.int8),
        rng.integers(0, 250, size=2048, dtype=np.uint16),
        np.array([np.iinfo(np.int64).min, -999999999999, -1, 0, 1, np.iinfo(np.int64).max] * 30, dtype=np.int64),
        np.array([0, 1, 42, np.iinfo(np.uint64).max] * 30, dtype=np.uint64),
    ]
    for arr in cases:
        s = pd.Series(arr, name="ints")
        expected = sha256(models._fingerprint_bytes(s)).hexdigest()
        assert models.fingerprint_value(s) == expected
