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

"""Rolling-window metrics."""

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd

from fincore.metrics.basic import annualization_factor
from fincore.metrics.frequencies import DAILY
from fincore.metrics.ratios import down_capture, sortino_ratio, up_capture
from fincore.metrics.risk import annual_volatility
from fincore.runtime.time_series import AlignmentPolicy, align_binary_metric_inputs

from ._rolling_moments import roll_alpha_beta_vectorized, roll_max_drawdown_chunked

__all__ = [
    "roll_alpha",
    "roll_alpha_aligned",
    "roll_alpha_beta",
    "roll_alpha_beta_aligned",
    "roll_annual_volatility",
    "roll_beta",
    "roll_beta_aligned",
    "roll_down_capture",
    "roll_max_drawdown",
    "roll_sharpe_ratio",
    "roll_sortino_ratio",
    "roll_up_capture",
    "roll_up_down_capture",
    "rolling_beta",
    "rolling_regression",
    "rolling_sharpe",
    "rolling_volatility",
]


def _write_rolling_out(result, out: np.ndarray | None):
    if out is None:
        return result
    out[...] = np.asarray(result)
    return out


def _sliding_window_sum_1d(values: np.ndarray, window: int) -> np.ndarray:
    """Compute O(T) sliding-window sums via two-way block scans without subtraction."""
    n = len(values)
    n_out = n - window + 1
    if window == 1:
        return values[:n_out].copy()
    n_blocks = (n + window - 1) // window
    padded = np.zeros(n_blocks * window, dtype=values.dtype)
    padded[:n] = values
    blocks = padded.reshape(n_blocks, window)
    pref = np.cumsum(blocks, axis=1).ravel()[:n]
    suff = np.cumsum(blocks[:, ::-1], axis=1)[:, ::-1].ravel()[:n]
    out = suff[:n_out].copy()
    mask = (np.arange(n_out) % window) != 0
    out[mask] += pref[window - 1 :][mask]
    return out


def roll_alpha_aligned(lhs, rhs, window, out=None, **kwargs):
    """Empyrical-compatible aligned rolling alpha kernel."""

    return _write_rolling_out(roll_alpha(lhs, rhs, window, **kwargs), out)


def roll_beta_aligned(lhs, rhs, window, out=None, **kwargs):
    """Empyrical-compatible aligned rolling beta kernel."""

    return _write_rolling_out(roll_beta(lhs, rhs, window, **kwargs), out)


def roll_alpha_beta_aligned(lhs, rhs, window, out=None, **kwargs):
    """Empyrical-compatible aligned rolling alpha/beta kernel."""

    return _write_rolling_out(roll_alpha_beta(lhs, rhs, window, **kwargs), out)


def roll_annual_volatility(arr, window, out=None, **kwargs):
    """Calculate annual volatility for each complete rolling window."""

    values = np.asanyarray(arr)
    n_total = len(values)
    if (
        values.ndim == 1
        and window >= 2
        and n_total >= window
        and "alpha_" not in kwargs
        and kwargs.keys() <= {"period", "volatility_power", "annualization"}
    ):
        vals_f = np.asarray(values, dtype=np.float64)
        if not np.isinf(vals_f).any():
            period = kwargs.get("period", DAILY)
            volatility_power = kwargs.get("volatility_power", 2.0)
            annualization = kwargs.get("annualization")
            ann_factor = annualization_factor(period, annualization)
            scale = float(ann_factor ** (1.0 / volatility_power))
            rolling_std = (
                pd.Series(vals_f).rolling(window, min_periods=2).std(ddof=1).to_numpy(dtype=np.float64)[window - 1 :]
            )
            return _write_rolling_out(rolling_std * scale, out)

    result = np.asarray(
        [annual_volatility(values[index : index + window], **kwargs) for index in range(n_total - window + 1)]
    )
    return _write_rolling_out(result, out)


def roll_sortino_ratio(arr, window, out=None, **kwargs):
    """Calculate the Sortino ratio for each complete rolling window."""

    values = np.asanyarray(arr)
    n_total = len(values)
    if (
        values.ndim == 1
        and window >= 2
        and n_total >= window
        and kwargs.keys() <= {"required_return", "period", "annualization"}
    ):
        required_return = kwargs.get("required_return", 0)
        req_arr = np.asarray(required_return)
        if req_arr.ndim == 0:
            req_val = float(req_arr.item())
            if not np.isfinite(req_val):
                return _write_rolling_out(np.full(n_total - window + 1, np.nan, dtype=np.float64), out)
            vals_f = np.asarray(values, dtype=np.float64)
            if not np.isinf(vals_f).any():
                adj = vals_f - req_val
                valid = ~np.isnan(adj)
                adj_clean = np.where(valid, adj, 0.0)
                down_clean = np.where(valid & (adj < 0.0), adj, 0.0)
                ann_factor = float(annualization_factor(kwargs.get("period", DAILY), kwargs.get("annualization")))

                cnt = _sliding_window_sum_1d(valid.astype(np.int64), window)
                w_sum = _sliding_window_sum_1d(adj_clean, window)
                w_dsq = _sliding_window_sum_1d(down_clean * down_clean, window)

                with np.errstate(divide="ignore", invalid="ignore"):
                    avg_ann = (w_sum / cnt) * ann_factor
                    down_ann = np.sqrt(w_dsq / cnt) * np.sqrt(ann_factor)
                    fast_res = np.where(cnt > 0, avg_ann / down_ann, np.nan)
                return _write_rolling_out(fast_res, out)

    result = np.asarray(
        [sortino_ratio(values[index : index + window], **kwargs) for index in range(n_total - window + 1)]
    )
    return _write_rolling_out(result, out)


def roll_alpha(
    returns: pd.Series | np.ndarray,
    factor_returns: pd.Series | np.ndarray,
    window: int = 252,
    risk_free: float = 0.0,
    period: str = DAILY,
    annualization: float | None = None,
    *,
    alignment: AlignmentPolicy = "inner",
    normalize_tz: str | None = None,
) -> pd.Series | np.ndarray:
    """Calculate rolling alpha over a specified window.

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Non-cumulative returns of the strategy.
    factor_returns : pd.Series or np.ndarray
        Non-cumulative benchmark returns to calculate alpha against.
    window : int, optional
        Length of the rolling window (default 252).
    risk_free : float, optional
        Risk-free rate (default 0.0).
    period : str, optional
        Frequency of the returns (default 'daily').
    annualization : int, optional
        Factor to convert period returns to yearly returns.

    Returns
    -------
    pd.Series or np.ndarray
        Rolling alpha values.
    """
    returns_aligned, factor_aligned = align_binary_metric_inputs(
        returns, factor_returns, alignment=alignment, normalize_tz=normalize_tz
    )

    is_series = isinstance(returns_aligned, pd.Series)

    if len(returns_aligned) < window:
        if isinstance(returns_aligned, pd.Series):
            if isinstance(returns_aligned.index, pd.DatetimeIndex):
                return pd.Series([], dtype=float, index=returns_aligned.index[:0])
            return pd.Series([], dtype=float)
        return np.array([], dtype=float)

    if not is_series:
        returns_aligned = pd.Series(returns_aligned)
        factor_aligned = pd.Series(factor_aligned)

    assert isinstance(returns_aligned, pd.Series) and isinstance(factor_aligned, pd.Series)
    ann_factor = annualization_factor(period, annualization)
    alpha, _beta = roll_alpha_beta_vectorized(
        returns_aligned, factor_aligned, window, risk_free=risk_free, ann_factor=ann_factor
    )

    if is_series:
        return pd.Series(alpha, index=returns_aligned.index[window - 1 :])
    return alpha


def roll_beta(
    returns: pd.Series | np.ndarray,
    factor_returns: pd.Series | np.ndarray,
    window: int = 252,
    risk_free: float = 0.0,
    period: str = DAILY,
    annualization: float | None = None,
    *,
    alignment: AlignmentPolicy = "inner",
    normalize_tz: str | None = None,
) -> pd.Series | np.ndarray:
    """Calculate rolling beta over a specified window.

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Non-cumulative returns of the strategy.
    factor_returns : pd.Series or np.ndarray
        Non-cumulative benchmark returns to calculate beta against.
    window : int, optional
        Length of the rolling window (default 252).
    risk_free : float, optional
        Risk-free rate (default 0.0).
    period : str, optional
        Frequency of the returns (default 'daily').
    annualization : int, optional
        Factor to convert period returns to yearly returns.

    Returns
    -------
    pd.Series or np.ndarray
        Rolling beta values.
    """
    returns_aligned, factor_aligned = align_binary_metric_inputs(
        returns, factor_returns, alignment=alignment, normalize_tz=normalize_tz
    )

    is_series = isinstance(returns_aligned, pd.Series)

    if len(returns_aligned) < window:
        if isinstance(returns_aligned, pd.Series):
            if isinstance(returns_aligned.index, pd.DatetimeIndex):
                return pd.Series([], dtype=float, index=returns_aligned.index[:0])
            return pd.Series([], dtype=float)
        return np.array([], dtype=float)

    if not is_series:
        returns_aligned = pd.Series(returns_aligned)
        factor_aligned = pd.Series(factor_aligned)

    assert isinstance(returns_aligned, pd.Series) and isinstance(factor_aligned, pd.Series)
    ret_adj = returns_aligned - risk_free
    fac_adj = factor_aligned - risk_free
    rolling_cov = ret_adj.rolling(window).cov(fac_adj)
    rolling_var = fac_adj.rolling(window).var()
    with np.errstate(divide="ignore", invalid="ignore"):
        result = rolling_cov / rolling_var
    result = result.iloc[window - 1 :]

    if is_series:
        return result
    return result.to_numpy()


def roll_alpha_beta(
    returns: pd.Series | np.ndarray,
    factor_returns: pd.Series | np.ndarray,
    window: int = 252,
    risk_free: float = 0.0,
    period: str = DAILY,
    annualization: float | None = None,
    *,
    alignment: AlignmentPolicy = "inner",
    normalize_tz: str | None = None,
) -> pd.DataFrame | np.ndarray:
    """Calculate rolling alpha and beta over a specified window.

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Non-cumulative returns of the strategy.
    factor_returns : pd.Series or np.ndarray
        Non-cumulative benchmark returns to calculate alpha and beta against.
    window : int, optional
        Length of the rolling window (default 252).
    risk_free : float, optional
        Risk-free rate (default 0.0).
    period : str, optional
        Frequency of the returns (default 'daily').
    annualization : int, optional
        Factor to convert period returns to yearly returns.

    Returns
    -------
    pd.DataFrame or np.ndarray
        Rolling alpha and beta values with columns ['alpha', 'beta'].
    """
    returns_aligned, factor_aligned = align_binary_metric_inputs(
        returns, factor_returns, alignment=alignment, normalize_tz=normalize_tz
    )

    is_series = isinstance(returns_aligned, pd.Series)

    if len(returns_aligned) < window:
        if isinstance(returns_aligned, pd.Series):
            if isinstance(returns_aligned.index, pd.DatetimeIndex):
                return pd.DataFrame(columns=["alpha", "beta"], index=returns_aligned.index[:0])
            return pd.DataFrame(columns=["alpha", "beta"])
        return pd.DataFrame(columns=["alpha", "beta"])

    if not is_series:
        returns_aligned = pd.Series(returns_aligned)
        factor_aligned = pd.Series(factor_aligned)

    assert isinstance(returns_aligned, pd.Series) and isinstance(factor_aligned, pd.Series)
    ann_factor = annualization_factor(period, annualization)
    out_alpha, out_beta = roll_alpha_beta_vectorized(
        returns_aligned, factor_aligned, window, risk_free=risk_free, ann_factor=ann_factor
    )

    idx = returns_aligned.index[window - 1 :]
    if is_series:
        return pd.DataFrame({"alpha": out_alpha, "beta": out_beta}, index=idx)
    return pd.DataFrame({"alpha": out_alpha, "beta": out_beta})


def roll_sharpe_ratio(
    returns: pd.Series | np.ndarray,
    window: int = 252,
    risk_free: float = 0.0,
    period: str = DAILY,
    annualization: float | None = None,
) -> pd.Series | np.ndarray:
    """Calculate rolling Sharpe ratio over a specified window.

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Non-cumulative returns of the strategy.
    window : int, optional
        Length of the rolling window (default 252).
    risk_free : float, optional
        Risk-free rate (default 0.0).
    period : str, optional
        Frequency of the returns (default 'daily').
    annualization : int, optional
        Factor to convert period returns to yearly returns.

    Returns
    -------
    pd.Series or np.ndarray
        Rolling Sharpe ratio values.
    """
    is_series = isinstance(returns, pd.Series)

    if len(returns) < window:
        if isinstance(returns, pd.Series):
            if isinstance(returns.index, pd.DatetimeIndex):
                return pd.Series([], dtype=float, index=returns.index[:0])
            return pd.Series([], dtype=float)
        return np.array([], dtype=float)

    if not is_series:
        returns = pd.Series(returns)

    assert isinstance(returns, pd.Series)
    ann_factor = annualization_factor(period, annualization)
    sqrt_ann = cast("float", np.sqrt(ann_factor))

    ret_adj = returns - risk_free
    rolling_mean = ret_adj.rolling(window, min_periods=1).mean()
    rolling_std = ret_adj.rolling(window, min_periods=1).std(ddof=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        result = (rolling_mean / rolling_std) * sqrt_ann

    result = result.iloc[window - 1 :]

    if is_series:
        return result
    return result.to_numpy()


def roll_max_drawdown(
    returns: pd.Series | np.ndarray,
    window: int = 252,
) -> pd.Series | np.ndarray:
    """Calculate rolling maximum drawdown over a specified window.

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Non-cumulative returns of the strategy.
    window : int, optional
        Length of the rolling window (default 252).

    Returns
    -------
    pd.Series or np.ndarray
        Rolling maximum drawdown values.
    """
    if len(returns) < window:
        if isinstance(returns, pd.Series):
            if isinstance(returns.index, pd.DatetimeIndex):
                return pd.Series([], dtype=float, index=returns.index[:0])
            return pd.Series([], dtype=float)
        return np.array([], dtype=float)

    ret_arr = np.asanyarray(returns, dtype=np.float64)

    # Bounded-memory chunked kernel: peak scratch memory is
    # O(block_rows * window) instead of O(n * window), with results
    # bit-identical to the legacy full-matrix implementation.
    out = roll_max_drawdown_chunked(ret_arr, window)

    if isinstance(returns, pd.Series):
        return pd.Series(out, index=returns.index[window - 1 :])
    return out


def _vectorized_capture_array(
    returns_aligned: pd.Series,
    factor_aligned: pd.Series,
    window: int,
    *,
    want_up: bool,
    want_down: bool,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Compute rolling up and/or down capture arrays in O(T) via two-way block scans."""
    r_arr = returns_aligned.to_numpy(dtype=np.float64, copy=False)
    f_arr = factor_aligned.to_numpy(dtype=np.float64, copy=False)
    ann_factor = float(annualization_factor(DAILY, None))

    bad = np.isinf(r_arr) | np.isinf(f_arr) | (r_arr <= -1.0) | (f_arr <= -1.0)
    bad_win_idx = np.flatnonzero(_sliding_window_sum_1d(bad.astype(np.int64), window) > 0)

    def _eval_side(cond_mask: np.ndarray, scalar_fn) -> np.ndarray:
        safe_r = cond_mask & ~bad & ~np.isnan(r_arr)
        safe_f = cond_mask & ~bad
        log_r = np.log1p(np.where(safe_r, r_arr, 0.0))
        log_f = np.log1p(np.where(safe_f, f_arr, 0.0))

        cnt = _sliding_window_sum_1d(cond_mask.astype(np.int64), window)
        sum_lr = _sliding_window_sum_1d(log_r, window)
        sum_lf = _sliding_window_sum_1d(log_f, window)

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            inv_years = np.where(cnt > 0, ann_factor / cnt, np.nan)
            strat_ann = np.expm1(sum_lr * inv_years)
            bench_ann = np.expm1(sum_lf * inv_years)
            out_arr = np.where((cnt > 0) & (bench_ann != 0.0), strat_ann / bench_ann, np.nan)

        for i in bad_win_idx:
            out_arr[i] = scalar_fn(returns_aligned.iloc[i : i + window], factor_aligned.iloc[i : i + window])
        return out_arr

    up_out = _eval_side(f_arr > 0.0, up_capture) if want_up else None
    down_out = _eval_side(f_arr < 0.0, down_capture) if want_down else None
    return up_out, down_out


def roll_up_capture(
    returns: pd.Series | np.ndarray,
    factor_returns: pd.Series | np.ndarray,
    window: int = 252,
    *,
    alignment: AlignmentPolicy = "inner",
    normalize_tz: str | None = None,
) -> pd.Series | np.ndarray:
    """Calculate rolling up capture over a specified window.

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Non-cumulative returns of the strategy.
    factor_returns : pd.Series or np.ndarray
        Non-cumulative benchmark returns.
    window : int, optional
        Length of the rolling window (default 252).

    Returns
    -------
    pd.Series or np.ndarray
        Rolling up capture values.
    """
    returns_aligned, factor_aligned = align_binary_metric_inputs(
        returns, factor_returns, alignment=alignment, normalize_tz=normalize_tz
    )

    is_series = isinstance(returns_aligned, pd.Series)

    if len(returns_aligned) < window:
        if isinstance(returns_aligned, pd.Series):
            if isinstance(returns_aligned.index, pd.DatetimeIndex):
                return pd.Series([], dtype=float, index=returns_aligned.index[:0])
            return pd.Series([], dtype=float)
        return np.array([], dtype=float)

    if not is_series:
        returns_aligned = pd.Series(returns_aligned)
        factor_aligned = pd.Series(factor_aligned)

    assert isinstance(returns_aligned, pd.Series) and isinstance(factor_aligned, pd.Series)
    up_out, _ = _vectorized_capture_array(returns_aligned, factor_aligned, window, want_up=True, want_down=False)
    assert up_out is not None

    if is_series:
        return pd.Series(up_out, index=returns_aligned.index[window - 1 :])
    return up_out


def roll_down_capture(
    returns: pd.Series | np.ndarray,
    factor_returns: pd.Series | np.ndarray,
    window: int = 252,
    *,
    alignment: AlignmentPolicy = "inner",
    normalize_tz: str | None = None,
) -> pd.Series | np.ndarray:
    """Calculate rolling down capture over a specified window.

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Non-cumulative returns of the strategy.
    factor_returns : pd.Series or np.ndarray
        Non-cumulative benchmark returns.
    window : int, optional
        Length of the rolling window (default 252).

    Returns
    -------
    pd.Series or np.ndarray
        Rolling down capture values.
    """
    returns_aligned, factor_aligned = align_binary_metric_inputs(
        returns, factor_returns, alignment=alignment, normalize_tz=normalize_tz
    )

    is_series = isinstance(returns_aligned, pd.Series)

    if len(returns_aligned) < window:
        if isinstance(returns_aligned, pd.Series):
            if isinstance(returns_aligned.index, pd.DatetimeIndex):
                return pd.Series([], dtype=float, index=returns_aligned.index[:0])
            return pd.Series([], dtype=float)
        return np.array([], dtype=float)

    if not is_series:
        returns_aligned = pd.Series(returns_aligned)
        factor_aligned = pd.Series(factor_aligned)

    assert isinstance(returns_aligned, pd.Series) and isinstance(factor_aligned, pd.Series)
    _, down_out = _vectorized_capture_array(returns_aligned, factor_aligned, window, want_up=False, want_down=True)
    assert down_out is not None

    if is_series:
        return pd.Series(down_out, index=returns_aligned.index[window - 1 :])
    return down_out


def roll_up_down_capture(
    returns: pd.Series | np.ndarray,
    factor_returns: pd.Series | np.ndarray,
    window: int = 252,
    *,
    alignment: AlignmentPolicy = "inner",
    normalize_tz: str | None = None,
) -> pd.Series | np.ndarray:
    """Calculate rolling up/down capture ratio over a specified window.

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Non-cumulative returns of the strategy.
    factor_returns : pd.Series or np.ndarray
        Non-cumulative benchmark returns.
    window : int, optional
        Length of the rolling window (default 252).

    Returns
    -------
    pd.Series or np.ndarray
        Rolling up/down capture ratio values.
    """
    returns_aligned, factor_aligned = align_binary_metric_inputs(
        returns, factor_returns, alignment=alignment, normalize_tz=normalize_tz
    )

    is_series = isinstance(returns_aligned, pd.Series)

    if len(returns_aligned) < window:
        if isinstance(returns_aligned, pd.Series):
            if isinstance(returns_aligned.index, pd.DatetimeIndex):
                return pd.Series([], dtype=float, index=returns_aligned.index[:0])
            return pd.Series([], dtype=float)
        return np.array([], dtype=float)

    if not is_series:
        returns_aligned = pd.Series(returns_aligned)
        factor_aligned = pd.Series(factor_aligned)

    assert isinstance(returns_aligned, pd.Series) and isinstance(factor_aligned, pd.Series)
    up_out, down_out = _vectorized_capture_array(returns_aligned, factor_aligned, window, want_up=True, want_down=True)
    assert up_out is not None and down_out is not None

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_out = up_out / down_out

    if is_series:
        return pd.Series(ratio_out, index=returns_aligned.index[window - 1 :])
    return ratio_out


def rolling_volatility(
    returns: pd.Series,
    rolling_vol_window: int,
    period: str = DAILY,
    annualization: float | None = None,
) -> pd.Series:
    """Determine the rolling volatility of a strategy.

    Parameters
    ----------
    returns : pd.Series
        Non-cumulative returns of the strategy.
    rolling_vol_window : int
        Length of the rolling window.
    period : str, optional
        Frequency of the returns (default 'daily').
    annualization : float, optional
        Custom annualization factor.

    Returns
    -------
    pd.Series
        Rolling volatility, annualized.
    """
    ann_factor = annualization_factor(period, annualization)
    sqrt_ann = cast("float", np.sqrt(ann_factor))
    return returns.rolling(window=rolling_vol_window).std() * sqrt_ann


def rolling_sharpe(
    returns: pd.Series,
    rolling_sharpe_window: int,
    period: str = DAILY,
    annualization: float | None = None,
) -> pd.Series:
    """Determine the rolling Sharpe ratio of a strategy.

    Parameters
    ----------
    returns : pd.Series
        Non-cumulative returns of the strategy.
    rolling_sharpe_window : int
        Length of the rolling window.
    period : str, optional
        Frequency of the returns (default 'daily').
    annualization : float, optional
        Custom annualization factor.

    Returns
    -------
    pd.Series
        Rolling Sharpe ratio, annualized.
    """
    ann_factor = annualization_factor(period, annualization)
    rolling_mean = returns.rolling(window=rolling_sharpe_window).mean()
    rolling_std = returns.rolling(window=rolling_sharpe_window).std()

    with np.errstate(divide="ignore", invalid="ignore"):
        return rolling_mean / rolling_std * cast("float", np.sqrt(ann_factor))


def rolling_beta(
    returns: pd.Series,
    factor_returns: pd.Series | pd.DataFrame,
    rolling_window: int = 126,
) -> pd.Series | pd.DataFrame:
    """Calculate rolling beta.

    Parameters
    ----------
    returns : pd.Series
        Daily returns of the strategy, noncumulative.
    factor_returns : pd.Series or pd.DataFrame
        Daily noncumulative returns of the benchmark factor.
    rolling_window : int, optional
        The size of the rolling window, in days (default 126).

    Returns
    -------
    pd.Series
        Rolling beta.
    """
    if factor_returns.ndim > 1:

        def column_beta(factor_col: pd.Series, rolling_window: int = rolling_window) -> pd.Series:
            # A single factor column always produces a Series beta curve.
            return cast("pd.Series", rolling_beta(returns, factor_col, rolling_window))

        return factor_returns.apply(column_beta, rolling_window=rolling_window)
    returns_aligned, factor_aligned = returns.align(factor_returns, join="inner")
    rolling_cov = returns_aligned.rolling(rolling_window).cov(factor_aligned)
    rolling_var = factor_aligned.rolling(rolling_window).var()
    with np.errstate(divide="ignore", invalid="ignore"):
        return rolling_cov / rolling_var


def rolling_regression(
    returns: pd.Series | np.ndarray,
    factor_returns: pd.Series | np.ndarray,
    rolling_window: int = 126,
    *,
    alignment: AlignmentPolicy = "inner",
    normalize_tz: str | None = None,
) -> pd.DataFrame:
    """Calculate rolling regression alpha and beta.

    Note: The alpha returned here is the **non-annualized** (daily-frequency)
    regression intercept, unlike ``roll_alpha`` which returns annualized alpha.
    To annualize, multiply by the appropriate annualization factor
    (e.g. 252 for daily data).

    Parameters
    ----------
    returns : pd.Series
        Daily returns of the strategy, noncumulative.
    factor_returns : pd.Series
        Daily returns of the benchmark factor.
    rolling_window : int, optional
        Length of the rolling window (default 126).

    Returns
    -------
    pd.DataFrame
        Rolling alpha (non-annualized) and beta values with columns
        ['alpha', 'beta'].
    """
    returns_aligned, factor_aligned = align_binary_metric_inputs(
        returns, factor_returns, alignment=alignment, normalize_tz=normalize_tz
    )

    if len(returns_aligned) < rolling_window:
        return pd.DataFrame(columns=["alpha", "beta"])

    if not isinstance(returns_aligned, pd.Series):
        returns_aligned = pd.Series(returns_aligned)
        factor_aligned = pd.Series(factor_aligned)

    assert isinstance(returns_aligned, pd.Series) and isinstance(factor_aligned, pd.Series)
    rolling_cov = returns_aligned.rolling(rolling_window).cov(factor_aligned)
    rolling_var = factor_aligned.rolling(rolling_window).var()
    with np.errstate(divide="ignore", invalid="ignore"):
        rolling_beta_vals = rolling_cov / rolling_var
    rolling_mean_ret = returns_aligned.rolling(rolling_window).mean()
    rolling_mean_fac = factor_aligned.rolling(rolling_window).mean()
    rolling_alpha_vals = rolling_mean_ret - rolling_beta_vals * rolling_mean_fac

    result = pd.DataFrame({"alpha": rolling_alpha_vals, "beta": rolling_beta_vals})
    return result.dropna()
