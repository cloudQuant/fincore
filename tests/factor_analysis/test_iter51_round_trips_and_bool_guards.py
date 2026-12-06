"""Iteration 51 OCR51-10 regression tests for round-trip closing batching and bool guards."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from fincore.factor_analysis.analysis import analyze_factor
from fincore.factor_analysis.calendar import backshift_returns_series
from fincore.factor_analysis.data import (
    compute_forward_returns,
    prepare_factor_data,
    prepare_factor_data_by_horizon,
    quantize_factor,
)
from fincore.factor_analysis.performance import (
    average_cumulative_return_by_quantile,
    common_start_returns,
    factor_rank_autocorrelation,
    quantile_turnover,
)
from fincore.portfolio.round_trips import add_closing_transactions


def _sample_factor_and_prices() -> tuple[pd.Series, pd.DataFrame]:
    dates = pd.date_range("2024-01-02", periods=8, freq="B")
    assets = ["AAPL", "MSFT", "GOOG", "AMZN"]
    index = pd.MultiIndex.from_product([dates[:5], assets], names=["date", "asset"])
    rng = np.random.default_rng(42)
    factor = pd.Series(rng.normal(size=len(index)), index=index, name="factor")
    prices = pd.DataFrame(
        100.0 + np.cumsum(rng.normal(0.1, 1.0, size=(len(dates), len(assets))), axis=0),
        index=dates,
        columns=assets,
    )
    return factor, prices


def test_add_closing_transactions_batches_open_positions_accurately() -> None:
    dates = pd.date_range("2024-01-02", periods=3, freq="D")
    symbols = [f"SYM{i:03d}" for i in range(25)]
    pos_data: dict[str, list[float]] = {sym: [100.0, 120.0, float(100 + i)] for i, sym in enumerate(symbols)}
    pos_data["ZERO"] = [50.0, 50.0, 0.0]
    pos_data["TINY"] = [10.0, 10.0, 10.0]
    pos_data["cash"] = [1000.0, 900.0, 800.0]
    positions = pd.DataFrame(pos_data, index=dates)

    txn_rows = [{"symbol": sym, "amount": float(i + 1), "price": 100.0} for i, sym in enumerate(symbols)]
    txn_rows.append({"symbol": "ZERO", "amount": 5.0, "price": 10.0})
    txn_rows.append({"symbol": "ZERO", "amount": -5.0, "price": 10.0})
    txn_rows.append({"symbol": "TINY", "amount": 1e-8, "price": 10.0})
    txn_index = pd.DatetimeIndex([dates[0]] * len(txn_rows), name="dt")
    transactions = pd.DataFrame(txn_rows, index=txn_index)

    closed = add_closing_transactions(positions, transactions)
    closing_slice = closed.loc[dates[-1] + pd.Timedelta(seconds=1)]
    assert len(closing_slice) == 25
    assert list(closing_slice["symbol"]) == symbols
    expected_amounts = [-float(i + 1) for i in range(25)]
    expected_prices = [float(100 + i) / float(i + 1) for i in range(25)]
    np.testing.assert_allclose(closing_slice["amount"].to_numpy(), expected_amounts)
    np.testing.assert_allclose(closing_slice["price"].to_numpy(), expected_prices)


def test_add_closing_transactions_handles_empty_transactions_with_open_positions() -> None:
    dates = pd.date_range("2024-01-02", periods=2, freq="D")
    positions = pd.DataFrame({"AAPL": [100.0, 110.0]}, index=dates)
    empty_txns = pd.DataFrame(
        columns=["symbol", "amount", "price"],
        index=pd.DatetimeIndex([], name="dt"),
    )
    closed = add_closing_transactions(positions, empty_txns)
    assert closed.empty


def test_factor_data_functions_reject_boolean_numeric_parameters() -> None:
    factor, prices = _sample_factor_and_prices()
    bad_bool: Any = True

    with pytest.raises(ValueError, match="periods must contain positive integers"):
        compute_forward_returns(factor, prices, periods=(bad_bool,))

    with pytest.raises(ValueError, match="filter_zscore must be a finite number or None"):
        compute_forward_returns(factor, prices, periods=(1,), filter_zscore=bad_bool)

    prepared = prepare_factor_data(factor, prices, periods=(1,), quantiles=2)

    with pytest.raises(ValueError, match="zero_aware should only be True when quantiles or bins is an integer"):
        quantize_factor(prepared.data[["factor"]], quantiles=bad_bool, zero_aware=True)

    with pytest.raises(ValueError, match="quantiles and bins must not be booleans"):
        quantize_factor(prepared.data[["factor"]], quantiles=bad_bool, zero_aware=False)

    with pytest.raises(ValueError, match="max_loss must be a number between 0 and 1"):
        prepare_factor_data(factor, prices, periods=(1,), quantiles=2, max_loss=bad_bool)

    with pytest.raises(ValueError, match="max_loss must be a number between 0 and 1"):
        prepare_factor_data_by_horizon(factor, prices, periods=(1,), quantiles=2, max_loss=bad_bool)


def test_factor_calendar_performance_and_analysis_reject_boolean_lags_and_windows() -> None:
    factor, prices = _sample_factor_and_prices()
    prepared = prepare_factor_data(factor, prices, periods=(1,), quantiles=2)
    returns = prices.pct_change().fillna(0.0)
    bad_bool: Any = True

    with pytest.raises(ValueError, match="N must be a positive integer"):
        backshift_returns_series(prepared.data["1D"], N=bad_bool)

    with pytest.raises(ValueError, match="period must be a positive integer"):
        quantile_turnover(prepared.data["factor_quantile"], quantile=1, period=bad_bool)

    with pytest.raises(ValueError, match="period must be a positive integer"):
        factor_rank_autocorrelation(prepared.data, period=bad_bool)

    with pytest.raises(ValueError, match="before and after must be non-negative integers"):
        common_start_returns(prepared.data["factor_quantile"], returns, before=bad_bool, after=1)

    with pytest.raises(ValueError, match="before and after must be non-negative integers"):
        average_cumulative_return_by_quantile(
            prepared.data,
            returns,
            periods_before=bad_bool,
            periods_after=1,
        )

    with pytest.raises(TypeError, match="event_before must be an int or None"):
        analyze_factor(
            prepared.data,
            event_returns=returns,
            event_before=bad_bool,
            event_after=1,
        )

    from fincore.factor_analysis.analysis import _event_model

    with pytest.raises(ValueError, match="event_before and event_after must be non-negative integers"):
        _event_model(
            prepared.data,
            returns,
            event_before=bad_bool,
            event_after=1,
            long_short=True,
            group_neutral=False,
            by_group=False,
        )

    with pytest.raises(TypeError, match="portfolio_capital must be a number or None"):
        analyze_factor(prepared.data, portfolio_capital=bad_bool)
