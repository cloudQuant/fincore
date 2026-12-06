"""Iteration 53 PERF53-06 exact parity tests for cursor FIFO extract_round_trips and gen_round_trip_stats."""

from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd
import pytest

from fincore.portfolio._presentation import RETURN_STATS
from fincore.portfolio.round_trips import extract_round_trips, gen_round_trip_stats, groupby_consecutive

pytestmark = [pytest.mark.unit, pytest.mark.p1]


def _legacy_extract_round_trips(transactions: pd.DataFrame, portfolio_value: pd.Series | None = None) -> pd.DataFrame:
    txns = groupby_consecutive(transactions)
    rows = []
    for sym, trans_sym in txns.groupby("symbol"):
        trans_sym = trans_sym.sort_index()
        qty_stack: deque[tuple[float, float, object]] = deque()
        for row in trans_sym.itertuples():
            dt = row.Index
            if pd.isna(row.amount) or row.amount == 0 or pd.isna(row.price) or row.price < 0:
                continue
            signed_price = row.price * np.sign(row.amount)
            remaining = abs(row.amount)
            if len(qty_stack) == 0 or np.copysign(1, qty_stack[-1][0]) == np.copysign(1, row.amount):
                qty_stack.append((signed_price, remaining, dt))
            else:
                pnl = 0.0
                invested = 0.0
                first_open_dt = None
                while (
                    remaining > 0
                    and len(qty_stack) > 0
                    and np.copysign(1, qty_stack[0][0]) != np.copysign(1, signed_price)
                ):
                    prev_price, prev_qty, prev_dt = qty_stack[0]
                    if first_open_dt is None:
                        first_open_dt = prev_dt
                    matched = min(remaining, prev_qty)
                    pnl += -(signed_price + prev_price) * matched
                    invested += abs(prev_price) * matched
                    remaining -= matched
                    if matched == prev_qty:
                        qty_stack.popleft()
                    else:
                        qty_stack[0] = (prev_price, prev_qty - matched, prev_dt)
                if first_open_dt is not None:
                    rows.append(
                        {
                            "pnl": pnl,
                            "open_dt": first_open_dt,
                            "close_dt": dt,
                            "long": signed_price < 0,
                            "rt_returns": pnl / invested if invested != 0 else 0,
                            "symbol": sym,
                        }
                    )
                if remaining > 0:
                    qty_stack.append((signed_price, remaining, dt))
    rt = pd.DataFrame(rows)
    if len(rt) == 0:
        return rt
    rt["duration"] = rt["close_dt"].sub(rt["open_dt"])
    if portfolio_value is not None:
        pv_dates = pd.to_datetime(portfolio_value.index).floor("D")
        pv = pd.DataFrame({"portfolio_value": portfolio_value.to_numpy()}, index=pv_dates).groupby(level=0).last()
        pv.index.name = "date"
        rt_dates = pd.to_datetime(rt["close_dt"]).dt.floor("D")
        if pv.index.tz is not None:
            rt_dates = (
                rt_dates.dt.tz_localize(pv.index.tz) if rt_dates.dt.tz is None else rt_dates.dt.tz_convert(pv.index.tz)
            )
        elif rt_dates.dt.tz is not None:
            rt_dates = rt_dates.dt.tz_localize(None)
        rt["date"] = rt_dates
        tmp = rt.join(pv, on="date")
        rt["returns"] = tmp.pnl / tmp.portfolio_value
        rt = rt.drop("date", axis="columns")
    return rt


def test_extract_round_trips_and_stats_exact_parity_with_crossings_and_zero_price() -> None:
    rng = np.random.default_rng(5306)
    n_txns = 1500
    dts = pd.date_range("2022-01-03 09:30", periods=n_txns, freq="4h", tz="UTC")
    syms = rng.choice(["AAPL", "MSFT", "NVDA", "GOOG", "ONLY_WIN"], size=n_txns)
    amts = rng.choice([-300, -100, -50, 50, 100, 250], size=n_txns).astype(float)
    prices = rng.uniform(50.0, 250.0, size=n_txns)
    prices[12] = 0.0  # zero price signed -0.0 crossing test
    txns = pd.DataFrame({"amount": amts, "price": prices, "symbol": syms}, index=dts)

    pv_idx = pd.date_range("2022-01-01", periods=400, freq="D", tz="UTC")
    pv = pd.Series(1_000_000.0 + np.cumsum(rng.normal(500.0, 5000.0, len(pv_idx))), index=pv_idx)

    actual = extract_round_trips(txns, portfolio_value=pv)
    expected = _legacy_extract_round_trips(txns, portfolio_value=pv)
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)

    stats = gen_round_trip_stats(actual)
    grouped = actual.groupby("symbol")["returns"]
    custom_res = pd.DataFrame({k: grouped.apply(v) for k, v in RETURN_STATS.items() if callable(v)})
    builtin_res = grouped.agg([v for v in RETURN_STATS.values() if not callable(v)])
    expected_symbols = pd.concat([custom_res, builtin_res], axis=1).T
    pd.testing.assert_frame_equal(stats["symbols"], expected_symbols, rtol=1e-13, atol=1e-15)
