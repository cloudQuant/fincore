from __future__ import annotations

import warnings

import pandas as pd
import pytest

from fincore.exceptions import InputContractError
from fincore.factor_analysis.calendar import add_custom_calendar_timedelta, infer_trading_calendar
from fincore.portfolio.positions import (
    extract_pos,
    get_max_median_position_concentration,
    get_top_long_short_abs,
    gross_lev,
)
from fincore.portfolio.transactions import daily_txns_with_bar_data, get_turnover
from fincore.report.portfolio.compute import build_portfolio_report


def test_positions_and_transactions_do_not_mutate_inputs_and_tolerate_missing_cash() -> None:
    idx = pd.date_range("2024-01-02", periods=3, freq="D", name="orig_idx")
    raw_pos = pd.DataFrame(
        {"sid": ["A", "A", "A"], "amount": [10, 12, 11], "last_sale_price": [5.0, 5.0, 5.0]}, index=idx
    )
    cash = pd.Series([100.0, 90.0, 95.0], index=idx, name="caller_cash")
    extracted = extract_pos(raw_pos, cash)
    assert cash.name == "caller_cash"
    assert "cash" in extracted.columns

    no_cash_pos = pd.DataFrame({"A": [100.0, 110.0, 105.0], "B": [-50.0, -40.0, -45.0]}, index=idx)
    top_long, top_short, top_abs = get_top_long_short_abs(no_cash_pos, top=2)
    assert "A" in top_long.index and "B" in top_short.index and len(top_abs) == 2
    conc = get_max_median_position_concentration(no_cash_pos)
    assert not conc.empty
    lev = gross_lev(no_cash_pos)
    assert len(lev) == 3

    txns = pd.DataFrame(
        {"symbol": ["A"], "amount": [2.0], "price": [5.0]}, index=pd.DatetimeIndex([idx[0]], name="my_dt")
    )
    market_data = {
        "price": pd.DataFrame({"A": [5.0, 5.0, 5.0]}, index=idx),
        "volume": pd.DataFrame({"A": [100.0, 100.0, 100.0]}, index=idx),
    }
    _ = daily_txns_with_bar_data(txns, market_data)
    assert txns.index.name == "my_dt"
    turnover = get_turnover(no_cash_pos, txns)
    assert len(turnover) == 3 and turnover.iloc[0] > 0


def test_build_portfolio_report_raises_input_contract_error_on_tz_mismatch() -> None:
    naive_idx = pd.date_range("2024-01-02", periods=5, freq="B")
    utc_idx = pd.date_range("2024-01-02", periods=5, freq="B", tz="UTC")
    returns = pd.Series([0.01, -0.005, 0.002, 0.004, -0.001], index=naive_idx)
    bench = pd.Series([0.005, -0.002, 0.001, 0.003, 0.0], index=utc_idx)

    with pytest.raises(InputContractError) as exc_info:
        build_portfolio_report(returns, benchmark_returns=bench, rolling_window=2)
    assert exc_info.value.parameter == "benchmark_returns"


def test_calendar_utc_addition_and_inference_emit_zero_warnings() -> None:
    dates = pd.bdate_range("2024-01-02", periods=10, tz="UTC")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cal = infer_trading_calendar(dates[:5], dates[5:])
        shifted = add_custom_calendar_timedelta(dates, pd.Timedelta("2D"), cal)
    assert len(shifted) == len(dates)
    assert shifted.tz == dates.tz
    assert not caught
