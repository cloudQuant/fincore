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

"""Drawdown-related metrics."""

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd

from fincore.metrics._numeric import nanmin
from fincore.metrics.returns import cum_returns as _cum_returns

__all__ = [
    "gen_drawdown_table",
    "get_all_drawdowns",
    "get_all_drawdowns_detailed",
    "get_max_drawdown",
    "get_max_drawdown_period",
    "get_max_drawdown_underwater",
    "get_top_drawdowns",
    "max_drawdown",
    "max_drawdown_days",
    "max_drawdown_months",
    "max_drawdown_recovery_days",
    "max_drawdown_recovery_months",
    "max_drawdown_recovery_weeks",
    "max_drawdown_weeks",
    "second_max_drawdown",
    "second_max_drawdown_days",
    "second_max_drawdown_recovery_days",
    "third_max_drawdown",
    "third_max_drawdown_days",
    "third_max_drawdown_recovery_days",
]


def max_drawdown(
    returns: pd.Series | pd.DataFrame | np.ndarray,
    out: np.ndarray | None = None,
) -> float | np.ndarray | pd.Series:
    """Determine the maximum drawdown of a return series.

    Maximum drawdown is defined as the minimum (most negative) percentage
    drop from a running maximum of cumulative returns.

    Parameters
    ----------
    returns : array-like or pd.Series or pd.DataFrame
        Non-cumulative simple returns.
    out : np.ndarray, optional
        pre-allocated output array. If provided, the result is
        written in-place into this array.

    Returns
    -------
    float or np.ndarray or pd.Series
        Maximum drawdown. For 1D input a scalar is returned; for 2D input
        one value is returned per column.
    """
    allocated_output = out is None
    if allocated_output:
        out = np.empty(returns.shape[1:])

    returns_1d = returns.ndim == 1

    if len(returns) < 1:
        assert out is not None  # for type checking
        out[()] = np.nan  # type: ignore[index]
        if returns_1d:
            return cast("float | np.ndarray | pd.Series", out.item())
        return out

    returns_array = np.asanyarray(returns)

    cumulative = np.empty(
        (returns.shape[0] + 1, *returns.shape[1:]),
        dtype="float64",
    )
    cumulative[0] = start = 100
    _cum_returns(returns_array, starting_value=start, out=cumulative[1:])

    max_return = np.fmax.accumulate(cumulative, axis=0)

    nanmin((cumulative - max_return) / max_return, axis=0, out=out)
    assert out is not None  # for type checking
    if returns_1d:
        return cast("float | np.ndarray | pd.Series", out.item())
    if allocated_output and isinstance(returns, pd.DataFrame):
        return pd.Series(out)

    return out


def _identify_drawdown_periods(
    returns: pd.Series | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool] | None:
    """Identify distinct drawdown periods in a return series.

    Shared helper used by :func:`get_all_drawdowns` and
    :func:`get_all_drawdowns_detailed` to avoid duplicating the
    cumulative-return / rolling-max / transition-detection logic.

    Parameters
    ----------
    returns : array-like or pd.Series
        Non-cumulative returns.

    Returns
    -------
    tuple or None
        ``(dd_vals, starts, ends, ends_in_dd)`` where *dd_vals* is the
        drawdown array, *starts*/*ends* are index arrays of period
        boundaries, and *ends_in_dd* indicates whether the series ends
        while still in drawdown.  Returns ``None`` when there are no
        drawdown periods.
    """
    if len(returns) < 1:
        return None

    if not isinstance(returns, pd.Series):
        returns = pd.Series(returns)

    cum_ret = cast("pd.Series", _cum_returns(returns, starting_value=100))
    rolling_max = cum_ret.expanding().max()
    drawdown = (cum_ret - rolling_max) / rolling_max

    dd_vals = drawdown.to_numpy(dtype=float, copy=False)
    is_dd = dd_vals < 0

    if not is_dd.any():
        return None

    shifted = np.empty_like(is_dd)
    shifted[0] = False
    shifted[1:] = is_dd[:-1]
    starts = np.where(is_dd & ~shifted)[0]
    ends = np.where(~is_dd & shifted)[0]

    ends_in_dd = len(ends) < len(starts)
    if ends_in_dd:
        ends = np.append(ends, len(dd_vals))

    return dd_vals, starts, ends, ends_in_dd


def get_all_drawdowns(returns: pd.Series | np.ndarray) -> list[float]:
    """Extract all distinct drawdown values from a return series.

    Parameters
    ----------
    returns : array-like or pd.Series
        Non-cumulative returns.

    Returns
    -------
    list of float
        List of drawdown magnitudes (negative values) for each distinct
        drawdown period.
    """
    result = _identify_drawdown_periods(returns)
    if result is None:
        return []

    dd_vals, starts, ends, _ends_in_dd = result
    return [float(dd_vals[s:e].min()) for s, e in zip(starts, ends, strict=False)]


def get_all_drawdowns_detailed(returns: pd.Series | np.ndarray) -> list[dict]:
    """Extract detailed information about all drawdown periods.

    Parameters
    ----------
    returns : array-like or pd.Series
        Non-cumulative returns.

    Returns
    -------
    list of dict
        List of dictionaries with keys 'value', 'duration', 'recovery_duration'
        for each distinct drawdown period.
    """
    result = _identify_drawdown_periods(returns)
    if result is None:
        return []

    dd_vals, starts, ends, ends_in_dd = result

    drawdown_periods = []
    for k, (s, e) in enumerate(zip(starts, ends, strict=False)):
        segment = dd_vals[s:e]
        trough_offset = int(np.argmin(segment))
        trough_idx = s + trough_offset
        value = float(segment[trough_offset])
        duration = trough_idx - s
        recovery_duration = None if ends_in_dd and k == len(starts) - 1 else e - trough_idx
        drawdown_periods.append(
            {
                "value": value,
                "duration": duration,
                "recovery_duration": recovery_duration,
            }
        )

    return drawdown_periods


def get_max_drawdown(
    returns: pd.Series,
) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """Determine the maximum drawdown of a strategy.

    Parameters
    ----------
    returns : pd.Series
        Daily returns of the strategy, noncumulative.

    Returns
    -------
    peak : datetime
        The date of the peak before the maximum drawdown.
    valley : datetime
        The date of the trough (maximum drawdown).
    recovery : datetime
        The date of recovery or NaT if not recovered.
    """
    returns = returns.copy()
    df_cum = cast("pd.Series", _cum_returns(returns, 1.0))
    running_max = pd.Series(np.maximum.accumulate(df_cum.to_numpy()), index=df_cum.index)
    underwater = df_cum / running_max - 1
    return get_max_drawdown_underwater(underwater)


def _get_max_drawdown_positions(underwater: pd.Series) -> tuple[int, int, int | None] | None:
    """Return peak, valley, and recovery positions for one drawdown."""
    if underwater.min() >= 0:
        return None

    values = underwater.to_numpy()
    valley_position = int(underwater.argmin())
    peak_candidates = np.flatnonzero(values[: valley_position + 1] == 0)
    peak_position = int(peak_candidates[-1]) if len(peak_candidates) else 0
    recovery_candidates = np.flatnonzero(values[valley_position:] == 0)
    recovery_position = valley_position + int(recovery_candidates[0]) if len(recovery_candidates) else None
    return peak_position, valley_position, recovery_position


def get_max_drawdown_underwater(
    underwater: pd.Series,
) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """Determines peak, valley, and recovery dates given an underwater returns.

    Parameters
    ----------
    underwater : pd.Series
        Underwater returns (cumulative returns minus rolling max).

    Returns
    -------
    peak : datetime
        The date of the peak before the maximum drawdown.
    valley : datetime
        The date of the trough (maximum drawdown).
    recovery : datetime
        The date of recovery or NaT if not recovered.
    """
    positions = _get_max_drawdown_positions(underwater)
    if positions is None:
        return cast("tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]", (pd.NaT, pd.NaT, pd.NaT))

    peak_position, valley_position, recovery_position = positions
    peak = underwater.index[peak_position]
    valley = underwater.index[valley_position]
    recovery = pd.NaT if recovery_position is None else underwater.index[recovery_position]

    return cast("tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]", (peak, valley, recovery))


def _top_drawdowns_with_positions(
    df_cum: pd.Series,
    top: int,
) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, int, int]]:
    if len(df_cum) == 0 or top <= 0:
        return []
    cum_arr = df_cum.to_numpy(dtype=float, copy=False)
    running_max_arr = np.maximum.accumulate(cum_arr)
    with np.errstate(divide="ignore", invalid="ignore"):
        uw_vals = cum_arr / running_max_arr - 1.0

    if not np.isfinite(uw_vals).all():
        underwater = pd.Series(uw_vals, index=df_cum.index)
        fallback_out: list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, int, int]] = []
        for _ in range(top):
            positions = _get_max_drawdown_positions(underwater)
            if positions is None:
                break
            peak_pos, valley_pos, rec_pos = positions
            peak = underwater.index[peak_pos]
            valley = underwater.index[valley_pos]
            recovery = pd.NaT if rec_pos is None else underwater.index[rec_pos]
            if rec_pos is not None:
                underwater = pd.concat([underwater.iloc[: peak_pos + 1], underwater.iloc[rec_pos:]])
            else:
                underwater = underwater.iloc[: peak_pos + 1]
            fallback_out.append(
                cast("tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, int, int]", (peak, valley, recovery, -1, -1))
            )
            if len(underwater) == 0:
                break
        return fallback_out

    orig_pos = np.arange(len(uw_vals), dtype=np.intp)
    idx_obj = df_cum.index
    out: list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, int, int]] = []
    for _ in range(top):
        if len(uw_vals) == 0:
            break
        v_idx = int(np.argmin(uw_vals))
        if uw_vals[v_idx] >= 0.0:
            break
        peak_cands = np.flatnonzero(uw_vals[: v_idx + 1] == 0.0)
        p_idx = int(peak_cands[-1]) if len(peak_cands) else 0
        rec_cands = np.flatnonzero(uw_vals[v_idx:] == 0.0)
        r_idx = v_idx + int(rec_cands[0]) if len(rec_cands) else None

        p_orig = int(orig_pos[p_idx])
        v_orig = int(orig_pos[v_idx])
        peak = idx_obj[p_orig]
        valley = idx_obj[v_orig]
        recovery = pd.NaT if r_idx is None else idx_obj[int(orig_pos[r_idx])]
        out.append(
            cast("tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, int, int]", (peak, valley, recovery, p_orig, v_orig))
        )

        if r_idx is not None:
            uw_vals = np.concatenate((uw_vals[: p_idx + 1], uw_vals[r_idx:]))
            orig_pos = np.concatenate((orig_pos[: p_idx + 1], orig_pos[r_idx:]))
        else:
            uw_vals = uw_vals[: p_idx + 1]
            orig_pos = orig_pos[: p_idx + 1]
    return out


def get_top_drawdowns(
    returns: pd.Series,
    top: int = 10,
) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    """Find top drawdowns, sorted by severity.

    Parameters
    ----------
    returns : pd.Series
        Daily returns of the strategy, noncumulative.
    top : int, optional
        The amount of top drawdowns to find (default 10).

    Returns
    -------
    drawdowns : list
        List of (peak, valley, recovery) tuples.
    """
    if len(returns) == 0 or top <= 0:
        return []
    df_cum = cast("pd.Series", _cum_returns(returns, starting_value=1.0))
    return [(p, v, r) for p, v, r, _, _ in _top_drawdowns_with_positions(df_cum, top=top)]


def _inclusive_business_days(peak: object, recovery: object) -> int:
    p_ts = pd.Timestamp(cast("pd.Timestamp", peak))
    r_ts = pd.Timestamp(cast("pd.Timestamp", recovery))
    if r_ts >= p_ts and (p_ts.hour, p_ts.minute, p_ts.second, p_ts.microsecond, p_ts.nanosecond) == (
        r_ts.hour,
        r_ts.minute,
        r_ts.second,
        r_ts.microsecond,
        r_ts.nanosecond,
    ):
        p_naive = p_ts.tz_localize(None) if p_ts.tzinfo is not None else p_ts
        r_naive = r_ts.tz_localize(None) if r_ts.tzinfo is not None else r_ts
        d0 = p_naive.asm8.astype("datetime64[D]")
        d1 = r_naive.asm8.astype("datetime64[D]") + np.timedelta64(1, "D")
        return int(np.busday_count(d0, d1))
    return len(pd.date_range(p_ts, r_ts, freq="B"))


def _ymd_str(value: object) -> str:
    ts = pd.Timestamp(cast("pd.Timestamp", value))
    return f"{ts.year:04d}-{ts.month:02d}-{ts.day:02d}"


def gen_drawdown_table(returns: pd.Series, top: int = 10) -> pd.DataFrame:
    """Place top drawdowns in a table.

    Parameters
    ----------
    returns : pd.Series
        Daily returns of the strategy, noncumulative.
    top : int, optional
        The amount of top drawdowns to find (default 10).

    Returns
    -------
    df_drawdowns : pd.DataFrame
        Information about top drawdowns.
    """
    df_cum = cast("pd.Series", _cum_returns(returns, starting_value=1.0))
    dd_with_pos = _top_drawdowns_with_positions(df_cum, top=top)
    cum_arr = df_cum.to_numpy(dtype=float, copy=False)
    unique_idx = not df_cum.index.has_duplicates

    net_dd: list[object] = [np.nan] * top
    peak_strs: list[object] = [np.nan] * top
    valley_strs: list[object] = [np.nan] * top
    rec_strs: list[object] = [np.nan] * top
    durations: list[object] = [np.nan] * top

    for i, (peak, valley, recovery, p_orig, v_orig) in enumerate(dd_with_pos):
        peak_strs[i] = _ymd_str(peak)
        valley_strs[i] = _ymd_str(valley)
        if pd.isnull(recovery):
            durations[i] = np.nan
            rec_strs[i] = recovery
        else:
            durations[i] = _inclusive_business_days(peak, recovery)
            rec_strs[i] = _ymd_str(recovery)

        if unique_idx and p_orig >= 0:
            p_val = cum_arr[p_orig]
            v_val = cum_arr[v_orig]
            net_dd[i] = ((p_val - v_val) / p_val) * 100.0
        else:
            net_dd[i] = ((df_cum.loc[peak] - df_cum.loc[valley]) / df_cum.loc[peak]) * 100  # type: ignore[union-attr]

    rng_idx = range(top)
    return pd.DataFrame(
        {
            "Net drawdown in %": pd.Series(net_dd, index=rng_idx, dtype=object),
            "Peak date": pd.to_datetime(pd.Series(peak_strs, index=rng_idx, dtype=object), format="%Y-%m-%d"),
            "Valley date": pd.to_datetime(pd.Series(valley_strs, index=rng_idx, dtype=object), format="%Y-%m-%d"),
            "Recovery date": pd.to_datetime(pd.Series(rec_strs, index=rng_idx, dtype=object), format="%Y-%m-%d"),
            "Duration": pd.Series(durations, index=rng_idx, dtype=object),
        },
        index=list(rng_idx),
    )


def get_max_drawdown_period(
    returns: pd.Series,
) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    """Get the start and end dates of the maximum drawdown period.

    Parameters
    ----------
    returns : pd.Series
        Non-cumulative returns indexed by date.

    Returns
    -------
    (pd.Timestamp, pd.Timestamp)
        Tuple ``(start_date, end_date)`` of the maximum drawdown period,
        or ``(None, None)`` if it cannot be determined.
    """
    if len(returns) < 1:
        return None, None

    cum_ret = _cum_returns(returns, starting_value=1)

    if not isinstance(cum_ret, pd.Series):
        return None, None

    # Calculate rolling maximum
    rolling_max = cum_ret.expanding().max()  # type: ignore[union-attr]

    # Calculate drawdown
    drawdown = cum_ret / rolling_max - 1

    # Find the end date of maximum drawdown
    end_date = drawdown.idxmin()

    # Find the start date of maximum drawdown (previous peak).
    # pandas-stubs restrict .loc slices to integer bounds; datetime label
    # slices are valid at runtime.
    start_date = cum_ret.loc[:end_date].idxmax()  # type: ignore[misc]

    return cast("tuple[pd.Timestamp | None, pd.Timestamp | None]", (start_date, end_date))


def max_drawdown_days(returns: pd.Series | np.ndarray) -> int | float:
    """Calculate the duration of the maximum drawdown in days.

    Parameters
    ----------
    returns : pd.Series or array-like
        Non-cumulative returns indexed by date or position.

    Returns
    -------
    int or float
        Number of days (or periods) between the peak and trough of the
        maximum drawdown, or ``NaN`` if it cannot be determined.
    """
    if len(returns) < 1:
        return np.nan

    if not isinstance(returns, pd.Series):
        returns = pd.Series(returns)

    cum_ret = cast("pd.Series", _cum_returns(returns, starting_value=100))
    rolling_max = cum_ret.expanding().max()  # type: ignore[union-attr]

    drawdown = cum_ret / rolling_max - 1
    end_idx = drawdown.idxmin()
    # pandas-stubs restrict .loc slices to integer bounds; label slices are
    # valid at runtime.
    start_idx = cum_ret.loc[:end_idx].idxmax()  # type: ignore[misc]

    if isinstance(returns.index, pd.DatetimeIndex):
        end_ts = cast("pd.Timestamp", end_idx)
        start_ts = cast("pd.Timestamp", start_idx)
        return cast("int", (end_ts - start_ts).days)
    start_pos = cast("int", returns.index.get_loc(start_idx))
    end_pos = cast("int", returns.index.get_loc(end_idx))
    return end_pos - start_pos


def max_drawdown_weeks(returns: pd.Series | np.ndarray) -> float:
    """Calculate the duration of the maximum drawdown in weeks.

    Parameters
    ----------
    returns : pd.Series or array-like
        Non-cumulative returns indexed by date or position.

    Returns
    -------
    float
        Number of weeks between the peak and trough of the maximum
        drawdown, or ``NaN`` if it cannot be determined.
    """
    days = max_drawdown_days(returns)
    if np.isnan(days):
        return np.nan
    return days / 7


def max_drawdown_months(returns: pd.Series | np.ndarray) -> float:
    """Calculate the duration of the maximum drawdown in months.

    Parameters
    ----------
    returns : pd.Series or array-like
        Non-cumulative returns indexed by date or position.

    Returns
    -------
    float
        Number of months between the peak and trough of the maximum
        drawdown, or ``NaN`` if it cannot be determined.
    """
    days = max_drawdown_days(returns)
    if np.isnan(days):
        return np.nan
    return days / 30


def max_drawdown_recovery_days(returns: pd.Series | np.ndarray) -> int | float:
    """Calculate the recovery time from maximum drawdown in days.

    This computes the number of days (or periods) from the trough of the
    maximum drawdown until the portfolio value recovers to the previous
    peak.

    Parameters
    ----------
    returns : pd.Series or array-like
        Non-cumulative returns indexed by date or position.

    Returns
    -------
    int or float
        Number of days (or periods) from the trough to recovery, or
        ``NaN`` if recovery does not occur or cannot be determined.
    """
    if len(returns) < 1:
        return np.nan

    cum_ret = _cum_returns(returns, starting_value=1)

    if not isinstance(cum_ret, pd.Series):
        return np.nan

    rolling_max = cum_ret.expanding().max()
    drawdown = cum_ret / rolling_max - 1

    max_dd_date = cast("pd.Timestamp", drawdown.idxmin())
    # pandas-stubs restrict .loc slices to integer bounds; label slices are
    # valid at runtime.
    post_dd_data = cum_ret.loc[max_dd_date:]  # type: ignore[misc]
    recovery_level = rolling_max.loc[max_dd_date]

    recovery_mask = post_dd_data >= recovery_level
    if recovery_mask.any():
        recovery_date = cast("pd.Timestamp", post_dd_data[recovery_mask].index[0])
        elapsed = recovery_date - max_dd_date
        if hasattr(elapsed, "days"):
            return cast("int", elapsed.days)
        # Non-datetime indexes produce plain integer label differences.
        return int(cast("int", elapsed))
    return np.nan


def max_drawdown_recovery_weeks(returns: pd.Series | np.ndarray) -> float:
    """Calculate the recovery time from maximum drawdown in weeks.

    Parameters
    ----------
    returns : pd.Series or array-like
        Non-cumulative returns indexed by date or position.

    Returns
    -------
    float
        Number of weeks from the trough to recovery, or ``NaN`` if
        recovery does not occur or cannot be determined.
    """
    days = max_drawdown_recovery_days(returns)
    if np.isnan(days):
        return np.nan
    return days / 7


def max_drawdown_recovery_months(returns: pd.Series | np.ndarray) -> float:
    """Calculate the recovery time from maximum drawdown in months.

    Parameters
    ----------
    returns : pd.Series or array-like
        Non-cumulative returns indexed by date or position.

    Returns
    -------
    float
        Number of months from the trough to recovery, or ``NaN`` if
        recovery does not occur or cannot be determined.
    """
    days = max_drawdown_recovery_days(returns)
    if np.isnan(days):
        return np.nan
    return days / 30


def second_max_drawdown(returns: pd.Series | np.ndarray) -> float:
    """Determine the second-largest drawdown of a strategy.

    This identifies all distinct drawdown periods and returns the
    second-most severe (second-most negative) drawdown.

    Parameters
    ----------
    returns : array-like or pd.Series
        Non-cumulative strategy returns.

    Returns
    -------
    float
        Second-largest drawdown, or ``NaN`` if there are fewer than two
        drawdown periods.
    """
    drawdown_periods = get_all_drawdowns(returns)

    if len(drawdown_periods) < 2:
        return np.nan

    sorted_drawdowns = np.sort(drawdown_periods)
    return cast("float", sorted_drawdowns[1])


def third_max_drawdown(returns: pd.Series | np.ndarray) -> float:
    """Determine the third-largest drawdown of a strategy.

    This identifies all distinct drawdown periods and returns the
    third-most severe (third-most negative) drawdown.

    Parameters
    ----------
    returns : array-like or pd.Series
        Non-cumulative strategy returns.

    Returns
    -------
    float
        Third-largest drawdown, or ``NaN`` if there are fewer than three
        drawdown periods.
    """
    drawdown_periods = get_all_drawdowns(returns)

    if len(drawdown_periods) < 3:
        return np.nan

    sorted_drawdowns = np.sort(drawdown_periods)
    return cast("float", sorted_drawdowns[2])


def second_max_drawdown_days(returns: pd.Series | np.ndarray) -> int | float:
    """Calculate the duration of the second maximum drawdown in days.

    Parameters
    ----------
    returns : pd.Series or array-like
        Non-cumulative returns indexed by date or position.

    Returns
    -------
    int or float
        Number of days (or periods) between the peak and trough of the
        second-largest drawdown, or ``NaN`` if there are fewer than two
        drawdown periods.
    """
    drawdown_periods = get_all_drawdowns_detailed(returns)

    if len(drawdown_periods) < 2:
        return np.nan

    sorted_drawdowns = sorted(drawdown_periods, key=lambda x: x["value"])
    return cast("int | float", sorted_drawdowns[1]["duration"])


def second_max_drawdown_recovery_days(returns: pd.Series | np.ndarray) -> int | float:
    """Calculate the recovery time from the second maximum drawdown in days.

    Parameters
    ----------
    returns : pd.Series or array-like
        Non-cumulative returns indexed by date or position.

    Returns
    -------
    int or float
        Number of days from the trough to recovery for the second-largest
        drawdown, or ``NaN`` if recovery does not occur or there are fewer
        than two drawdown periods.
    """
    drawdown_periods = get_all_drawdowns_detailed(returns)

    if len(drawdown_periods) < 2:
        return np.nan

    sorted_drawdowns = sorted(drawdown_periods, key=lambda x: x["value"])
    recovery_duration = sorted_drawdowns[1]["recovery_duration"]
    return recovery_duration if recovery_duration is not None else np.nan


def third_max_drawdown_days(returns: pd.Series | np.ndarray) -> int | float:
    """Calculate the duration of the third maximum drawdown in days.

    Parameters
    ----------
    returns : pd.Series or array-like
        Non-cumulative returns indexed by date or position.

    Returns
    -------
    int or float
        Number of days (or periods) between the peak and trough of the
        third-largest drawdown, or ``NaN`` if there are fewer than three
        drawdown periods.
    """
    drawdown_periods = get_all_drawdowns_detailed(returns)

    if len(drawdown_periods) < 3:
        return np.nan

    sorted_drawdowns = sorted(drawdown_periods, key=lambda x: x["value"])
    return cast("int | float", sorted_drawdowns[2]["duration"])


def third_max_drawdown_recovery_days(returns: pd.Series | np.ndarray) -> int | float:
    """Calculate the recovery time from the third maximum drawdown in days.

    Parameters
    ----------
    returns : pd.Series or array-like
        Non-cumulative returns indexed by date or position.

    Returns
    -------
    int or float
        Number of days from the trough to recovery for the third-largest
        drawdown, or ``NaN`` if recovery does not occur or there are fewer
        than three drawdown periods.
    """
    drawdown_periods = get_all_drawdowns_detailed(returns)

    if len(drawdown_periods) < 3:
        return np.nan

    sorted_drawdowns = sorted(drawdown_periods, key=lambda x: x["value"])
    recovery_duration = sorted_drawdowns[2]["recovery_duration"]
    return recovery_duration if recovery_duration is not None else np.nan
