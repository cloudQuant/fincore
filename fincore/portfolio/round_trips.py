#
# Copyright 2016 Quantopian, Inc.
# Copyright 2025 CloudQuant Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Round-trip trade metrics."""

import logging
import math

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "add_closing_transactions",
    "agg_all_long_short",
    "apply_sector_mappings_to_round_trips",
    "extract_round_trips",
    "gen_round_trip_stats",
    "groupby_consecutive",
]

_DEFAULT_MAX_DELTA = pd.Timedelta("8h")


def agg_all_long_short(
    round_trips: pd.DataFrame,
    col: str,
    stats_dict: dict,
    group_aware_stats: dict | None = None,
) -> pd.DataFrame:
    """Aggregate statistics for long and short round trips.

    Computes statistics separately for long trades, short trades, and
    all trades combined.

    Parameters
    ----------
    round_trips : pd.DataFrame
        DataFrame with one row per round-trip trade.
    col : str
        Column name to compute statistics on (e.g., 'pnl', 'duration').
    stats_dict : dict
        Dictionary mapping statistic names to functions or method names.
    group_aware_stats : dict, optional
        Optional dict of stats that receive (data, group) instead of just data.
        Used when stats need full group context (e.g. open_dt/close_dt for
        calendar span). Applied only when col has matching data.

    Returns
    -------
    pd.DataFrame
        DataFrame with statistics for 'All trades', 'long', and 'short'.
    """
    stats_all = []
    stats_long_short = []
    group_aware = group_aware_stats or {}

    for kind, group in round_trips.groupby("long"):
        label = "long" if kind else "short"

        stat = {}
        data = group[col]

        for name, func in stats_dict.items():
            try:
                if callable(func):
                    stat[name] = func(data)
                elif isinstance(func, str):
                    # Handle string method names like 'mean', 'sum', etc.
                    stat[name] = getattr(data, func)()
                else:
                    stat[name] = np.nan
            except (ValueError, TypeError, ZeroDivisionError, AttributeError) as e:
                logger.debug("round_trip stat %s failed for %s: %s", name, label, e)
                stat[name] = np.nan

        for name, func in group_aware.items():
            try:
                if callable(func):
                    stat[name] = func(data, group)
                else:
                    stat[name] = np.nan
            except (ValueError, TypeError, ZeroDivisionError, AttributeError) as e:
                logger.debug("round_trip group stat %s failed for %s: %s", name, label, e)
                stat[name] = np.nan

        stat_series = pd.Series(stat, name=label)
        stats_long_short.append(stat_series)

    # Compute 'All' statistics
    all_data = round_trips[col]
    all_stat = {}
    for name, func in stats_dict.items():
        try:
            if callable(func):
                all_stat[name] = func(all_data)
            elif isinstance(func, str):
                all_stat[name] = getattr(all_data, func)()
            else:
                all_stat[name] = np.nan
        except (ValueError, TypeError, ZeroDivisionError, AttributeError) as e:
            logger.debug("round_trip stat %s failed for All trades: %s", name, e)
            all_stat[name] = np.nan

    for name, func in group_aware.items():
        try:
            if callable(func):
                all_stat[name] = func(all_data, round_trips)
            else:
                all_stat[name] = np.nan
        except (ValueError, TypeError, ZeroDivisionError, AttributeError) as e:
            logger.debug("round_trip group stat %s failed for All trades: %s", name, e)
            all_stat[name] = np.nan

    all_series = pd.Series(all_stat, name="All trades")
    stats_all.append(all_series)

    # Combine into DataFrame
    df_long_short = pd.concat(stats_long_short, axis=1).T if stats_long_short else pd.DataFrame()

    df_all = pd.concat(stats_all, axis=1).T

    return pd.concat([df_all, df_long_short], axis=0)


def groupby_consecutive(txn, max_delta=_DEFAULT_MAX_DELTA):
    """Merge transactions of the same direction separated by less than max_delta time duration.

    Parameters
    ----------
    txn : pd.DataFrame
        Prices and amounts of executed round_trips. One row per trade.
    max_delta : pandas.Timedelta (optional)
        Merge transactions in the same direction separated by less
        than max_delta time duration.

    Returns
    -------
    transactions : pd.DataFrame
    """
    import warnings

    if txn.empty:
        empty_idx = pd.DatetimeIndex([], name="dt", tz=getattr(txn.index, "tz", None))
        return pd.DataFrame(columns=["amount", "symbol", "price"], index=empty_idx)

    valid_sym = txn["symbol"].notna()
    work = txn if bool(valid_sym.all()) else txn.loc[valid_sym]
    if work.empty:
        empty_idx = pd.DatetimeIndex([], name="dt", tz=getattr(txn.index, "tz", None))
        return pd.DataFrame(columns=["amount", "symbol", "price"], index=empty_idx)

    if work.index.is_monotonic_increasing:
        sym_codes, _ = pd.factorize(work["symbol"], sort=True)
        order = np.argsort(sym_codes, kind="mergesort")
        work_sorted = work.iloc[order]
        sorted_sym_codes = sym_codes[order]
        same_sym = np.empty(len(work_sorted), dtype=bool)
        same_sym[0] = False
        same_sym[1:] = sorted_sym_codes[1:] == sorted_sym_codes[:-1]
    else:
        parts = [t.sort_index() for _, t in work.groupby("symbol", sort=True)]
        work_sorted = pd.concat(parts)
        sym_codes, _ = pd.factorize(work_sorted["symbol"], sort=False)
        same_sym = np.empty(len(work_sorted), dtype=bool)
        same_sym[0] = False
        same_sym[1:] = sym_codes[1:] == sym_codes[:-1]

    dt_idx = pd.to_datetime(work_sorted.index)
    dt_ser = pd.Series(dt_idx)
    time_break = ((dt_ser - dt_ser.shift(1)) > max_delta).to_numpy(dtype=bool)

    amt_col = work_sorted["amount"]
    price_f = work_sorted["price"].to_numpy(dtype=np.float64, copy=False)

    if amt_col.dtype.kind in ("i", "u"):
        amt_i = amt_col.to_numpy(copy=False)
        amt_f = amt_i.astype(np.float64)
        order_sign = np.sign(amt_i)
        dir_break = np.empty(len(work_sorted), dtype=bool)
        dir_break[0] = True
        dir_break[1:] = order_sign[1:] != order_sign[:-1]
        new_block = (~same_sym) | dir_break | time_break
        starts = np.flatnonzero(new_block)
        amt_sum = np.add.reduceat(amt_i, starts)
        amt_sum_f = amt_sum.astype(np.float64)
    else:
        amt_f = amt_col.to_numpy(dtype=np.float64, copy=False)
        order_sign = np.sign(amt_f)
        dir_break = np.empty(len(work_sorted), dtype=bool)
        dir_break[0] = True
        dir_break[1:] = order_sign[1:] != order_sign[:-1]
        new_block = (~same_sym) | dir_break | time_break
        starts = np.flatnonzero(new_block)
        amt_clean = np.where(np.isnan(amt_f), 0.0, amt_f)
        amt_sum = np.add.reduceat(amt_clean, starts)
        amt_sum_f = amt_sum

    notional = amt_f * price_f
    if np.isnan(notional).any():
        notional = np.where(np.isnan(notional), 0.0, notional)
    notional_sum = np.add.reduceat(notional, starts)

    zero_mask = amt_sum_f == 0.0
    n_zero = int(np.count_nonzero(zero_mask))
    for _ in range(n_zero):
        warnings.warn("Zero transacted shares, setting vwap to nan.", stacklevel=2)

    with np.errstate(divide="ignore", invalid="ignore"):
        vwap_vals = np.where(zero_mask, np.nan, notional_sum / amt_sum_f)

    out_idx = pd.DatetimeIndex(dt_idx[starts], name="dt")
    return pd.DataFrame(
        {
            "amount": amt_sum,
            "symbol": work_sorted["symbol"].iloc[starts].array,
            "price": vwap_vals,
        },
        index=out_idx,
    )


def extract_round_trips(transactions, portfolio_value=None):
    """Group transactions into "round trips".

    First, transactions are grouped by day and directionality. Then, long and short
    transactions are matched to create round-trip round_trips for which
    PnL, duration and returns are computed. Crossings where a position
    changes from long to short and vice versa are handled correctly.

    Under the hood, we reconstruct the individual shares in a
    portfolio over time and match round_trips in a FIFO order.

    The FIFO queue stores one node per transaction block (price,
    quantity, dt) rather than one node per share, so cost scales with
    the transaction row count, never with the share amount.  This
    contract is locked by ``tests/benchmarks/test_round_trip_scaling.py``
    and ``scripts/run_round_trip_benchmarks.py``.

    Parameters
    ----------
    transactions : pd.DataFrame
        Prices and amounts of executed round_trips. One row per trade.

    portfolio_value : pd.Series (optional)
        Portfolio value (all net assets including cash) over time.

    Returns
    -------
    round_trips : pd.DataFrame:
        DataFrame with one row per round trip.
    """
    import warnings

    transactions = groupby_consecutive(transactions)
    if transactions.empty:
        return pd.DataFrame()

    sym_arr = transactions["symbol"].to_numpy(copy=False)
    dt_asi8 = pd.to_datetime(transactions.index).asi8
    if len(sym_arr) > 1:
        same_sym = sym_arr[1:] == sym_arr[:-1]
        seen_breaks = int(np.count_nonzero(~same_sym)) + 1
        if seen_breaks != transactions["symbol"].nunique(dropna=False) or bool(
            np.any(same_sym & (dt_asi8[1:] < dt_asi8[:-1]))
        ):
            transactions = pd.concat([t.sort_index() for _, t in transactions.groupby("symbol", sort=True)])

    sym_list = transactions["symbol"].tolist()
    amt_list = transactions["amount"].tolist()
    price_list = transactions["price"].tolist()
    dt_list = list(transactions.index)

    out_pnl: list[float] = []
    out_open_dt: list[object] = []
    out_close_dt: list[object] = []
    out_long: list[bool] = []
    out_rt_ret: list[float] = []
    out_sym: list[object] = []

    stack_p: list[float] = []
    stack_q: list[float] = []
    stack_dt: list[object] = []
    head = 0
    sentinel = object()
    cur_sym: object = sentinel
    copysign = math.copysign
    isnan = math.isnan

    for sym, amt, price, dt in zip(sym_list, amt_list, price_list, dt_list, strict=False):
        if sym != cur_sym:
            cur_sym = sym
            stack_p.clear()
            stack_q.clear()
            stack_dt.clear()
            head = 0

        if (
            amt is None
            or amt is pd.NA
            or (isinstance(amt, float) and isnan(amt))
            or amt == 0
            or price is None
            or price is pd.NA
            or (isinstance(price, float) and isnan(price))
        ):
            continue
        if price < 0:
            warnings.warn("Negative price detected, ignoring for round-trip.", stacklevel=2)
            continue

        amt_f = float(amt)
        price_f = float(price)
        amt_sign = 1.0 if amt_f > 0.0 else -1.0
        signed_price = price_f * amt_sign
        remaining = abs(amt_f)
        if head >= len(stack_p) or copysign(1.0, stack_p[-1]) == amt_sign:
            stack_p.append(signed_price)
            stack_q.append(remaining)
            stack_dt.append(dt)
        else:
            pnl = 0.0
            invested = 0.0
            first_open_dt = None
            sp_sign = copysign(1.0, signed_price)
            n_stack = len(stack_p)
            while remaining > 0.0 and head < n_stack and copysign(1.0, stack_p[head]) != sp_sign:
                prev_price = stack_p[head]
                prev_qty = stack_q[head]
                prev_dt = stack_dt[head]
                if first_open_dt is None:
                    first_open_dt = prev_dt
                if remaining >= prev_qty:
                    matched = prev_qty
                    pnl += -(signed_price + prev_price) * matched
                    invested += abs(prev_price) * matched
                    remaining -= matched
                    head += 1
                else:
                    matched = remaining
                    pnl += -(signed_price + prev_price) * matched
                    invested += abs(prev_price) * matched
                    stack_q[head] = prev_qty - matched
                    remaining = 0.0

            if head >= len(stack_p):
                stack_p.clear()
                stack_q.clear()
                stack_dt.clear()
                head = 0

            if first_open_dt is not None:
                out_pnl.append(pnl)
                out_open_dt.append(first_open_dt)
                out_close_dt.append(dt)
                out_long.append(signed_price < 0.0)
                out_rt_ret.append(pnl / invested if invested != 0.0 else 0.0)
                out_sym.append(sym)

            if remaining > 0.0:
                stack_p.append(signed_price)
                stack_q.append(remaining)
                stack_dt.append(dt)

    if not out_pnl:
        return pd.DataFrame()

    roundtrips = pd.DataFrame(
        {
            "pnl": out_pnl,
            "open_dt": out_open_dt,
            "close_dt": out_close_dt,
            "long": out_long,
            "rt_returns": out_rt_ret,
            "symbol": out_sym,
        }
    )
    roundtrips["duration"] = roundtrips["close_dt"].sub(roundtrips["open_dt"])

    if portfolio_value is not None:
        pv_dates = pd.to_datetime(portfolio_value.index).floor("D")
        pv_s = pd.Series(portfolio_value.to_numpy(), index=pv_dates).groupby(level=0).last()

        rt_dates = pd.to_datetime(roundtrips["close_dt"]).dt.floor("D")
        pv_tz = pv_s.index.tz
        rt_tz = rt_dates.dt.tz
        if pv_tz is not None:
            rt_dates = rt_dates.dt.tz_localize(pv_tz) if rt_tz is None else rt_dates.dt.tz_convert(pv_tz)
        elif rt_tz is not None:
            rt_dates = rt_dates.dt.tz_localize(None)

        aligned_pv = pv_s.reindex(rt_dates).to_numpy(dtype=float)
        roundtrips["returns"] = roundtrips["pnl"].to_numpy(dtype=float) / aligned_pv

    return roundtrips


def add_closing_transactions(positions, transactions):
    """Append transactions that close out all positions at the end of the timespan.

    Utilizes pricing information in the positions DataFrame to determine closing price.

    Parameters
    ----------
    positions : pd.DataFrame
        The positions that the strategy takes over time.
    transactions : pd.DataFrame
        Prices and amounts of executed round_trips. One row per trade.

    Returns
    -------
    pd.DataFrame
        Transactions with closing transactions appended.
    """
    closed_txns = transactions[["symbol", "amount", "price"]]
    if positions.empty:
        return closed_txns[closed_txns.amount != 0]

    pos_at_end = positions.drop("cash", axis=1, errors="ignore").iloc[-1]
    open_pos = pos_at_end.replace(0, np.nan).dropna()
    if open_pos.empty:
        return closed_txns[closed_txns.amount != 0]
    # Add closing transactions one second after the close to be sure
    # they don't conflict with other transactions executed at that time.
    end_dt = open_pos.name + pd.Timedelta(seconds=1)
    symbol_amounts = (
        transactions.groupby("symbol", sort=False)["amount"].sum() if not transactions.empty else pd.Series(dtype=float)
    )
    closing_rows: list[dict[str, object]] = []

    for sym, ending_val in open_pos.items():
        ending_amount = float(symbol_amounts.get(sym, 0.0))

        if abs(ending_amount) < 1e-6:
            continue

        ending_price = ending_val / ending_amount
        closing_rows.append(
            {
                "symbol": sym,
                "amount": -ending_amount,
                "price": ending_price,
            }
        )

    if closing_rows:
        closing_df = pd.DataFrame(closing_rows, index=[end_dt] * len(closing_rows))
        closed_txns = pd.concat([closed_txns, closing_df], ignore_index=False)

    return closed_txns[closed_txns.amount != 0]


def apply_sector_mappings_to_round_trips(round_trips, sector_mappings):
    """Translate round trip symbols to sectors.

    Parameters
    ----------
    round_trips : pd.DataFrame
        DataFrame with one row per-round-trip trade.
    sector_mappings : dict or pd.Series
        Mapping from symbol to sector.

    Returns
    -------
    pd.DataFrame
        A copy of round_trips with an additional 'sector' column.
    """
    round_trips = round_trips.copy()

    if "symbol" in round_trips.columns:
        round_trips["sector"] = round_trips["symbol"].map(sector_mappings)

    return round_trips


def gen_round_trip_stats(round_trips: pd.DataFrame) -> dict:
    """Generate various round-trip statistics.

    Parameters
    ----------
    round_trips : pd.DataFrame
        DataFrame with one row per-round-trip trade.

    Returns
    -------
    dict
        A dictionary where each value is a pandas DataFrame containing
        various round-trip statistics.
    """
    from ._presentation import (
        DURATION_STATS,
        DURATION_STATS_GROUP,
        PNL_STATS,
        RETURN_STATS,
        SUMMARY_STATS,
    )

    if len(round_trips) == 0:
        return {
            "pnl": pd.DataFrame(),
            "summary": pd.DataFrame(),
            "duration": pd.DataFrame(),
            "returns": pd.DataFrame(),
            "symbols": pd.DataFrame(),
        }

    # Check if 'returns' column exists, if not use 'rt_returns'
    returns_col = "returns" if "returns" in round_trips.columns else "rt_returns"

    all_agg = round_trips.groupby("symbol")[returns_col].agg(["mean", "median", "max", "min"])
    pos_sub = round_trips.loc[round_trips[returns_col] > 0]
    neg_sub = round_trips.loc[round_trips[returns_col] < 0]
    pos_agg = (
        pos_sub.groupby("symbol")[returns_col].agg(["mean", "median"]).reindex(all_agg.index)
        if not pos_sub.empty
        else pd.DataFrame(np.nan, index=all_agg.index, columns=["mean", "median"])
    )
    neg_agg = (
        neg_sub.groupby("symbol")[returns_col].agg(["mean", "median"]).reindex(all_agg.index)
        if not neg_sub.empty
        else pd.DataFrame(np.nan, index=all_agg.index, columns=["mean", "median"])
    )
    symbols_stats = pd.DataFrame(
        {
            "Avg returns all round_trips": all_agg["mean"],
            "Avg returns winning": pos_agg["mean"],
            "Avg returns losing": neg_agg["mean"],
            "Median returns all round_trips": all_agg["median"],
            "Median returns winning": pos_agg["median"],
            "Median returns losing": neg_agg["median"],
            "max": all_agg["max"],
            "min": all_agg["min"],
        },
        index=all_agg.index,
    ).T

    return {
        "pnl": agg_all_long_short(round_trips, "pnl", PNL_STATS),
        "summary": agg_all_long_short(round_trips, "pnl", SUMMARY_STATS),
        "duration": agg_all_long_short(round_trips, "duration", DURATION_STATS, group_aware_stats=DURATION_STATS_GROUP),
        "returns": agg_all_long_short(round_trips, returns_col, RETURN_STATS),
        "symbols": symbols_stats,
    }
