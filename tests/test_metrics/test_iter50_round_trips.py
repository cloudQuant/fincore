from __future__ import annotations

import numpy as np
import pandas as pd

from fincore.portfolio.round_trips import add_closing_transactions, extract_round_trips, groupby_consecutive


def test_empty_transactions_return_empty_frames_cleanly() -> None:
    empty_txn = pd.DataFrame(
        columns=["symbol", "amount", "price"],
        index=pd.DatetimeIndex([], name="dt", tz="UTC"),
    )
    grouped = groupby_consecutive(empty_txn)
    assert grouped.empty
    rt = extract_round_trips(empty_txn)
    assert rt.empty


def test_zero_amount_fill_does_not_corrupt_short_round_trip_open_dt() -> None:
    idx = pd.to_datetime(
        [
            "2024-01-02 09:30:00.123456",
            "2024-01-03 10:15:00.654321",
            "2024-01-04 14:45:00.999999",
        ]
    ).tz_localize("America/New_York")
    txns = pd.DataFrame(
        {
            "symbol": ["AAPL", "AAPL", "AAPL"],
            "amount": [0.0, -10.0, 10.0],
            "price": [100.0, 110.0, 100.0],
        },
        index=idx,
    )
    pv_idx = pd.date_range("2024-01-02", periods=3, freq="D", tz="America/New_York")
    pv = pd.Series([10000.0, 10000.0, 10100.0], index=pv_idx)

    rt = extract_round_trips(txns, portfolio_value=pv)
    assert len(rt) == 1
    assert rt["open_dt"].iloc[0] == idx[1]
    assert bool(rt["long"].iloc[0]) is False
    assert np.isclose(rt["pnl"].iloc[0], 100.0)
    assert np.isclose(rt["returns"].iloc[0], 100.0 / 10100.0)


def test_add_closing_transactions_supports_positions_without_cash_column() -> None:
    idx = pd.date_range("2024-01-02", periods=2, freq="D")
    positions = pd.DataFrame({"AAPL": [1000.0, 1100.0]}, index=idx)
    txns = pd.DataFrame(
        {"symbol": ["AAPL"], "amount": [10.0], "price": [100.0]},
        index=[idx[0]],
    )
    closed = add_closing_transactions(positions, txns)
    assert len(closed) == 2
    assert np.isclose(closed["amount"].iloc[-1], -10.0)
    assert np.isclose(closed["price"].iloc[-1], 110.0)
