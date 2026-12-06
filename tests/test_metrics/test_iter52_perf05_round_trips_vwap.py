"""Iteration 52 PERF52-05 parity and regression tests for vectorized groupby_consecutive."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from fincore.portfolio.round_trips import _DEFAULT_MAX_DELTA, extract_round_trips, groupby_consecutive


def _reference_groupby_consecutive(txn: pd.DataFrame, max_delta: pd.Timedelta = _DEFAULT_MAX_DELTA) -> pd.DataFrame:
    def vwap(transaction: pd.DataFrame) -> float:
        if transaction.amount.sum() == 0:
            warnings.warn("Zero transacted shares, setting vwap to nan.", stacklevel=3)
            return np.nan
        return float((transaction.amount * transaction.price).sum() / transaction.amount.sum())

    if txn.empty:
        empty_idx = pd.DatetimeIndex([], name="dt", tz=getattr(txn.index, "tz", None))
        return pd.DataFrame(columns=["amount", "symbol", "price"], index=empty_idx)

    out = []
    for _sym, t in txn.groupby("symbol"):
        t = t.sort_index().copy()
        t.index.name = "dt"
        t.index = pd.to_datetime(t.index)
        t = t.reset_index()
        t["order_sign"] = np.sign(t.amount)
        t["block_dir"] = (t.order_sign.shift(1) != t.order_sign).astype(int).cumsum()
        t["block_time"] = ((t.dt - t.dt.shift(1)) > max_delta).astype(int).cumsum()
        grouped_price = t.groupby(["block_dir", "block_time"])[["amount", "price"]].apply(vwap)
        grouped_price.name = "price"
        grouped_rest = t.groupby(["block_dir", "block_time"]).agg({"amount": "sum", "symbol": "first", "dt": "first"})
        out.append(grouped_rest.join(grouped_price))
    return pd.concat(out).set_index("dt")


@pytest.mark.parametrize("sorted_index", (True, False))
@pytest.mark.parametrize("int_amounts", (False, True))
def test_vectorized_groupby_consecutive_matches_reference(
    sorted_index: bool,
    int_amounts: bool,
) -> None:
    rng = np.random.default_rng(5205)
    base_dates = pd.date_range("2024-01-02 09:30", periods=400, freq="45min", tz="UTC")
    chosen_dates = np.sort(rng.choice(base_dates, size=600)) if sorted_index else rng.choice(base_dates, size=600)
    amounts = rng.choice([-300, -100, 0, 100, 200], size=600)
    if not int_amounts:
        amounts = amounts.astype(float)
    txns = pd.DataFrame(
        {
            "amount": amounts,
            "symbol": rng.choice(["AAPL", "MSFT", "GOOG", "NVDA"], size=600),
            "price": rng.uniform(25.0, 400.0, size=600),
        },
        index=pd.DatetimeIndex(chosen_dates),
    )

    with warnings.catch_warnings(record=True) as w_act:
        warnings.simplefilter("always")
        actual = groupby_consecutive(txns)
    with warnings.catch_warnings(record=True) as w_exp:
        warnings.simplefilter("always")
        expected = _reference_groupby_consecutive(txns)

    assert len(w_act) == len(w_exp)
    pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=1e-13, atol=1e-13)


def test_vectorized_groupby_consecutive_handles_nan_amounts_and_prices() -> None:
    dates = pd.date_range("2024-02-01 09:30", periods=6, freq="1h")
    txns = pd.DataFrame(
        {
            "amount": [10.0, 5.0, np.nan, -10.0, -5.0, 20.0],
            "symbol": ["AAPL", "AAPL", "AAPL", "AAPL", "AAPL", np.nan],
            "price": [100.0, np.nan, 102.0, 105.0, 110.0, 99.0],
        },
        index=dates,
    )
    with warnings.catch_warnings(record=True) as w_act:
        warnings.simplefilter("always")
        actual = groupby_consecutive(txns)
    with warnings.catch_warnings(record=True) as w_exp:
        warnings.simplefilter("always")
        expected = _reference_groupby_consecutive(txns)

    assert len(w_act) == len(w_exp)
    pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=1e-13, atol=1e-13)


def test_extract_round_trips_end_to_end_with_vectorized_groupby() -> None:
    dates = pd.date_range("2024-03-01 10:00", periods=6, freq="2h")
    txns = pd.DataFrame(
        {
            "amount": [50, 50, -60, -40, -30, 30],
            "symbol": ["AAPL"] * 4 + ["MSFT"] * 2,
            "price": [100.0, 102.0, 105.0, 107.0, 200.0, 195.0],
        },
        index=dates,
    )
    rts = extract_round_trips(txns)
    assert len(rts) == 2
    assert set(rts["symbol"]) == {"AAPL", "MSFT"}
    # AAPL: buy 100 @ 101.0, sell 100 @ 105.8 -> PnL = 480.0
    aapl_pnl = float(rts.loc[rts["symbol"] == "AAPL", "pnl"].iloc[0])
    assert aapl_pnl == pytest.approx(480.0)
