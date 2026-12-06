"""Iteration 52 PERF52-09 parity and validation tests for make_transaction_frame, perf_stats, and build_portfolio_report."""

from __future__ import annotations

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from fincore.exceptions import ValidationError
from fincore.metrics.perf_stats import perf_stats
from fincore.portfolio.transactions import TRANSACTION_COLUMNS, make_transaction_frame, map_transaction
from fincore.report.portfolio.compute import build_portfolio_report


def test_make_transaction_frame_fastpath_matches_record_mapper_and_preserves_validation() -> None:
    rng = np.random.default_rng(5209)
    base_dts = pd.date_range("2024-01-02 09:30", periods=150, freq="30min", tz="UTC")
    # Shuffled timestamps with ties to exercise stable sort parity
    chosen_dts = rng.choice(base_dts, size=300)
    raw_df = pd.DataFrame(
        {
            "dt": chosen_dts,
            "sid": rng.integers(1, 10, size=300),
            "symbol": rng.choice(["AAPL", "MSFT", "GOOG"], size=300),
            "amount": rng.choice([-200, -50, 50, 150], size=300),
            "price": rng.uniform(15.0, 250.0, size=300),
            "order_id": [f"oid-{i}" for i in range(300)],
            "commission": [None if i % 7 == 0 else 0.5 for i in range(300)],
        },
        index=np.arange(1000, 1300),
    )

    actual = make_transaction_frame(raw_df)
    records = raw_df.to_dict(orient="records")
    expected = pd.DataFrame([map_transaction(r) for r in records], columns=TRANSACTION_COLUMNS)
    expected = expected.sort_values("dt", kind="stable")
    expected.index = pd.DatetimeIndex(expected["dt"], name=None)

    pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=1e-14, atol=1e-14)

    # Validation fallbacks: bool, Decimal, non-finite, nested dict sid
    bad_bool = raw_df.iloc[:2].copy()
    bad_bool["amount"] = [True, False]
    with pytest.raises(ValidationError, match="amount"):
        make_transaction_frame(bad_bool)

    bad_dec = raw_df.iloc[:2].copy()
    bad_dec["price"] = pd.Series([Decimal("10.5"), Decimal("11.0")], dtype=object, index=bad_dec.index)
    with pytest.raises(ValidationError, match="price"):
        make_transaction_frame(bad_dec)

    bad_inf = raw_df.iloc[:2].copy()
    bad_inf.iloc[1, bad_inf.columns.get_loc("price")] = np.inf
    with pytest.raises(ValidationError, match="price"):
        make_transaction_frame(bad_inf)

    nested_df = pd.DataFrame(
        {
            "dt": [pd.Timestamp("2024-01-02", tz="UTC")],
            "sid": [{"sid": 99, "symbol": "NVDA"}],
            "amount": [10],
            "price": [500.0],
            "order_id": ["o1"],
            "commission": [1.0],
        }
    )
    nested_res = make_transaction_frame(nested_df)
    assert nested_res["sid"].iloc[0] == 99
    assert nested_res["symbol"].iloc[0] == "NVDA"


def test_perf_stats_and_portfolio_report_shared_moments_match_individual_metrics() -> None:
    rng = np.random.default_rng(52091)
    dates = pd.bdate_range("2022-01-03", periods=400, tz="UTC")
    rets = pd.Series(rng.normal(0.0005, 0.012, size=400), index=dates, name="strat")
    bench = pd.Series(rng.normal(0.0003, 0.010, size=400), index=dates, name="bench")

    ps = perf_stats(rets, factor_returns=bench)
    rep = build_portfolio_report(rets, benchmark_returns=bench, rolling_window=63)
    perf_sec = rep.section("performance")

    assert perf_sec.metrics["annual_return"] == pytest.approx(float(ps["Annual return"]), rel=1e-13, abs=1e-13)
    assert perf_sec.metrics["cumulative_return"] == pytest.approx(float(ps["Cumulative returns"]), rel=1e-13, abs=1e-13)
    assert perf_sec.metrics["annual_volatility"] == pytest.approx(float(ps["Annual volatility"]), rel=1e-13, abs=1e-13)
    assert perf_sec.metrics["sharpe_ratio"] == pytest.approx(float(ps["Sharpe ratio"]), rel=1e-13, abs=1e-13)
    assert perf_sec.metrics["calmar_ratio"] == pytest.approx(float(ps["Calmar ratio"]), rel=1e-13, abs=1e-13)
    assert perf_sec.metrics["tail_ratio"] == pytest.approx(float(ps["Tail ratio"]), rel=1e-13, abs=1e-13)
    assert perf_sec.metrics["value_at_risk"] == pytest.approx(float(ps["Daily value at risk"]), rel=1e-13, abs=1e-13)
