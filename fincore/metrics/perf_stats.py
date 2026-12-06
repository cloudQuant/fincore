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

"""Performance statistics (summary tables, bootstrap stats, etc.)."""

from __future__ import annotations

import warnings
from collections import OrderedDict
from typing import Any, Callable

import numpy as np
import pandas as pd

from fincore.metrics._numeric import nanmean, nanstd
from fincore.metrics.basic import annualization_factor
from fincore.metrics.drawdown import max_drawdown
from fincore.metrics.frequencies import DAILY
from fincore.metrics.ratios import calmar_ratio, omega_ratio, sharpe_ratio, sortino_ratio, stability_of_timeseries
from fincore.metrics.returns import cum_returns_final
from fincore.metrics.risk import annual_volatility, tail_ratio, value_at_risk
from fincore.metrics.stats import kurtosis, skewness
from fincore.metrics.yearly import annual_return

__all__ = [
    "calc_bootstrap",
    "calc_distribution_stats",
    "perf_stats",
    "perf_stats_bootstrap",
]

_BOOTSTRAP_BLOCK_SIZE = 256

_DEFAULT_SIMPLE_STAT_FUNCS = (
    "annual_return",
    "cum_returns_final",
    "annual_volatility",
    "sharpe_ratio",
    "calmar_ratio",
    "stability_of_timeseries",
    "max_drawdown",
    "omega_ratio",
    "sortino_ratio",
    "stats.skew",
    "stats.kurtosis",
    "tail_ratio",
    "value_at_risk",
)
_DEFAULT_FACTOR_STAT_FUNCS = ("alpha", "beta")
_DEFAULT_STAT_FUNC_NAMES = {
    "annual_return": "Annual return",
    "cum_returns_final": "Cumulative returns",
    "annual_volatility": "Annual volatility",
    "sharpe_ratio": "Sharpe ratio",
    "calmar_ratio": "Calmar ratio",
    "stability_of_timeseries": "Stability",
    "max_drawdown": "Max drawdown",
    "omega_ratio": "Omega ratio",
    "sortino_ratio": "Sortino ratio",
    "skew": "Skew",
    "kurtosis": "Kurtosis",
    "tail_ratio": "Tail ratio",
    "common_sense_ratio": "Common sense ratio",
    "value_at_risk": "Daily value at risk",
    "alpha": "Alpha",
    "beta": "Beta",
}

_SIMPLE_STAT_FUNCS = _DEFAULT_SIMPLE_STAT_FUNCS
_FACTOR_STAT_FUNCS = _DEFAULT_FACTOR_STAT_FUNCS
_STAT_FUNC_NAMES = dict(_DEFAULT_STAT_FUNC_NAMES)


def perf_stats(
    returns: pd.Series,
    factor_returns: pd.Series | None = None,
    positions: pd.DataFrame | None = None,
    transactions: pd.DataFrame | None = None,
    turnover_denom: str = "AGB",
    period: str = DAILY,
) -> pd.Series:
    """Calculate various performance metrics of a strategy.

    Parameters
    ----------
    returns : pd.Series
        Daily returns of the strategy, noncumulative.
    factor_returns : pd.Series, optional
        Daily noncumulative returns of the benchmark factor to which betas are
        computed. Usually a benchmark such as market returns.
    positions : pd.DataFrame, optional
        Daily net position values.
    transactions : pd.DataFrame, optional
        Prices and amounts of executed trades. One row per trade.
    turnover_denom : str, optional
        Either 'AGB' or 'portfolio_value', default 'AGB'.
    period : str, optional
        Frequency of the input data (for example ``DAILY``).

    Returns
    -------
    pd.Series
        Performance metrics.
    """
    stats = OrderedDict()

    # Pre-compute shared intermediate results once instead of re-scanning per ratio
    mdd = max_drawdown(returns)
    cum_ret = cum_returns_final(returns, starting_value=0)
    ann_factor = annualization_factor(period, None)
    if len(returns) < 1:
        ann_ret: Any = np.nan
    else:
        ending_val = cum_ret + 1.0
        ann_ret = -1.0 if ending_val <= 0 else float(ending_val ** (1.0 / (len(returns) / ann_factor)) - 1.0)

    returns_arr = np.asanyarray(returns)
    std_ret = nanstd(returns_arr, ddof=1, axis=0)
    mean_ret = nanmean(returns_arr, axis=0)
    sqrt_ann = np.sqrt(ann_factor)

    if isinstance(mdd, (int, float, np.floating)) and mdd < 0:
        calmar_val = ann_ret / abs(float(mdd))
        calmar_val = np.nan if np.isinf(calmar_val) else calmar_val
    else:
        calmar_val = calmar_ratio(returns, period=period) if not isinstance(mdd, (int, float, np.floating)) else np.nan

    if returns_arr.ndim == 1 and len(returns_arr) >= 1 and bool(np.isfinite(returns_arr).all()):
        p5, p95 = np.percentile(returns_arr, [5.0, 95.0])
        var_val = float(p5)
        tail_val = np.nan if abs(p5) == 0.0 else float(abs(p95) / abs(p5))
    else:
        tail_val = tail_ratio(returns)
        var_val = value_at_risk(returns)

    stats["Annual return"] = ann_ret
    stats["Cumulative returns"] = cum_ret
    stats["Annual volatility"] = std_ret * sqrt_ann
    with np.errstate(divide="ignore", invalid="ignore"):
        stats["Sharpe ratio"] = (mean_ret / std_ret) * sqrt_ann if len(returns) >= 2 else np.nan
    stats["Calmar ratio"] = calmar_val
    stats["Stability"] = stability_of_timeseries(returns)
    stats["Max drawdown"] = mdd
    stats["Omega ratio"] = omega_ratio(returns)
    stats["Sortino ratio"] = sortino_ratio(returns, period=period)
    stats["Skew"] = skewness(returns)
    stats["Kurtosis"] = kurtosis(returns)
    stats["Tail ratio"] = tail_val
    stats["Daily value at risk"] = var_val

    if factor_returns is not None:
        from fincore.metrics.alpha_beta import alpha_beta

        ab = alpha_beta(returns, factor_returns)
        stats["Alpha"] = ab[0]
        stats["Beta"] = ab[1]

    return pd.Series(stats)


def _partition_percentiles_axis0(arr: np.ndarray, qs: tuple[float, ...]) -> list[np.ndarray]:
    """Compute linear-interpolated percentiles along axis=0 via O(N) np.partition on finite arrays."""
    n = arr.shape[0]
    kth_set: set[int] = set()
    bounds: list[tuple[int, int, float]] = []
    for q in qs:
        pos = (q / 100.0) * (n - 1)
        lo = int(np.floor(pos))
        hi = int(np.ceil(pos))
        kth_set.add(lo)
        kth_set.add(hi)
        bounds.append((lo, hi, pos - lo))
    part = np.partition(arr, sorted(kth_set), axis=0)
    return [part[lo] + frac * (part[hi] - part[lo]) for lo, hi, frac in bounds]


def _calmar_2d(r: np.ndarray) -> np.ndarray:
    mdd = np.asarray(max_drawdown(r), dtype=float)
    ar = np.asarray(annual_return(r), dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(mdd < 0.0, ar / np.abs(mdd), np.nan)
    res[np.isinf(res)] = np.nan
    return res


def _var_2d(r: np.ndarray) -> np.ndarray:
    finite_cols = np.isfinite(r).all(axis=0)
    res = np.full(r.shape[1], np.nan, dtype=float)
    if finite_cols.any():
        (res[finite_cols],) = _partition_percentiles_axis0(r[:, finite_cols], (5.0,))
    return res


def _tail_2d(r: np.ndarray) -> np.ndarray:
    has_nonfinite = ~np.isfinite(r).all(axis=0)
    res = np.empty(r.shape[1], dtype=float)
    clean_cols = ~has_nonfinite
    if clean_cols.any():
        p5, p95 = _partition_percentiles_axis0(r[:, clean_cols], (5.0, 95.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            res[clean_cols] = np.where(np.abs(p5) == 0.0, np.nan, np.abs(p95) / np.abs(p5))
    for col in np.flatnonzero(has_nonfinite):
        res[col] = tail_ratio(r[:, col])
    return res


def _omega_2d(r: np.ndarray) -> np.ndarray:
    if r.shape[0] < 2:
        return np.full(r.shape[1], np.nan, dtype=float)
    numer = np.nansum(np.where(r > 0.0, r, 0.0), axis=0)
    denom = -np.nansum(np.where(r < 0.0, r, 0.0), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denom > 0.0, numer / denom, np.nan)


def _stability_2d(r: np.ndarray) -> np.ndarray:
    n_rows, n_cols = r.shape
    if n_rows < 2:
        return np.full(n_cols, np.nan, dtype=float)
    bad_col = np.isnan(r).any(axis=0) | np.isinf(r).any(axis=0) | (r <= -1.0).any(axis=0)
    res = np.empty(n_cols, dtype=float)
    good_col = ~bad_col
    if good_col.any():
        cum_log = np.cumsum(np.log1p(r[:, good_col]), axis=0)
        t = np.arange(n_rows, dtype=float)
        tc = t - (n_rows - 1) * 0.5
        vt = float(tc @ tc)
        ym = cum_log.mean(axis=0)
        yc = cum_log - ym[None, :]
        vy = np.einsum("ij,ij->j", yc, yc)
        cov = tc @ yc
        with np.errstate(divide="ignore", invalid="ignore"):
            res[good_col] = np.where(vy > 0.0, (cov * cov) / (vt * vy), 0.0)
    for col in np.flatnonzero(bad_col):
        res[col] = stability_of_timeseries(r[:, col])
    return res


def _skew_2d(r: np.ndarray) -> np.ndarray:
    from scipy import stats as scipy_stats

    if r.shape[0] < 1:
        return np.full(r.shape[1], np.nan, dtype=float)
    m = r.mean(axis=0)
    d = r - m[None, :]
    d2 = d * d
    m2 = d2.mean(axis=0)
    m3 = (d2 * d).mean(axis=0)
    eps = np.finfo(np.float64).eps
    degen = (~np.isfinite(m2)) | (m2 <= (eps * np.abs(m)) ** 2) | (m2 == 0.0)
    res = np.empty(r.shape[1], dtype=float)
    ok = ~degen
    if ok.any():
        res[ok] = m3[ok] / np.power(m2[ok], 1.5)
    for col in np.flatnonzero(degen):
        res[col] = float(scipy_stats.skew(r[:, col]))
    return res


def _kurtosis_2d(r: np.ndarray) -> np.ndarray:
    from scipy import stats as scipy_stats

    if r.shape[0] < 1:
        return np.full(r.shape[1], np.nan, dtype=float)
    m = r.mean(axis=0)
    d = r - m[None, :]
    d2 = d * d
    m2 = d2.mean(axis=0)
    m4 = (d2 * d2).mean(axis=0)
    eps = np.finfo(np.float64).eps
    degen = (~np.isfinite(m2)) | (m2 <= (eps * np.abs(m)) ** 2) | (m2 == 0.0)
    res = np.empty(r.shape[1], dtype=float)
    ok = ~degen
    if ok.any():
        res[ok] = m4[ok] / (m2[ok] * m2[ok]) - 3.0
    for col in np.flatnonzero(degen):
        res[col] = float(scipy_stats.kurtosis(r[:, col]))
    return res


def _resolve_2d_bootstrap_kernel(func: Callable[..., Any], *, has_factor: bool) -> Callable[..., np.ndarray] | None:
    if has_factor:
        from fincore.metrics.alpha_beta import alpha, alpha_aligned, beta, beta_aligned

        if func is alpha:
            return lambda r, f: np.asarray(alpha_aligned(r, f), dtype=float)
        if func is beta:
            return lambda r, f: np.asarray(beta_aligned(r, f), dtype=float)
        return None

    if func is annual_return:
        return lambda r: np.asarray(annual_return(r), dtype=float)
    if func is cum_returns_final:
        return lambda r: np.asarray(cum_returns_final(r), dtype=float)
    if func is annual_volatility:
        return lambda r: np.asarray(annual_volatility(r), dtype=float)
    if func is sharpe_ratio:
        return lambda r: np.asarray(sharpe_ratio(r), dtype=float)
    if func is max_drawdown:
        return lambda r: np.asarray(max_drawdown(r), dtype=float)
    if func is calmar_ratio:
        return _calmar_2d
    if func is sortino_ratio:
        return lambda r: np.asarray(sortino_ratio(r), dtype=float)
    if func is value_at_risk:
        return _var_2d
    if func is tail_ratio:
        return _tail_2d
    if func is omega_ratio:
        return _omega_2d
    if func is stability_of_timeseries:
        return _stability_2d

    from scipy import stats as scipy_stats

    if func is scipy_stats.skew:
        return _skew_2d
    if func is scipy_stats.kurtosis:
        return _kurtosis_2d
    return None


def _fused_perf_stats_bootstrap(
    returns: pd.Series | np.ndarray,
    factor_returns: pd.Series | np.ndarray | None,
    *,
    n_samples: int = 1000,
) -> pd.DataFrame:
    """Evaluate all built-in bootstrap summary metrics in one fused pass per resampled block."""
    from fincore.metrics.alpha_beta import alpha_aligned, beta_aligned

    ret_arr = np.asarray(returns, dtype=np.float64)
    fac_arr = np.asarray(factor_returns, dtype=np.float64) if factor_returns is not None else None
    n_obs = len(ret_arr)
    ann_factor = float(annualization_factor(DAILY, None))
    inv_years = ann_factor / n_obs

    metric_names = [
        "Annual return",
        "Cumulative returns",
        "Annual volatility",
        "Sharpe ratio",
        "Calmar ratio",
        "Stability",
        "Max drawdown",
        "Omega ratio",
        "Sortino ratio",
        "Skew",
        "Kurtosis",
        "Tail ratio",
        "Daily value at risk",
    ]
    if fac_arr is not None:
        metric_names.extend(["Alpha", "Beta"])

    buffers = {name: np.empty(n_samples, dtype=np.float64) for name in metric_names}
    rng = np.random.RandomState(seed=None)

    for start in range(0, n_samples, _BOOTSTRAP_BLOCK_SIZE):
        b = min(_BOOTSTRAP_BLOCK_SIZE, n_samples - start)
        sl = slice(start, start + b)
        idx_mat = rng.randint(n_obs, size=(b, n_obs)).T
        r_block = ret_arr[idx_mat]

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Degrees of freedom <= 0 for slice", RuntimeWarning)
            warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)

            end_val = np.nanprod(r_block + 1.0, axis=0)
            cum_ret = end_val - 1.0
            ann_ret = np.where(end_val <= 0.0, -1.0, np.power(np.maximum(end_val, 0.0), inv_years) - 1.0)
            ann_ret = np.where(np.isnan(end_val), np.nan, ann_ret)
            mdd = np.asarray(max_drawdown(r_block), dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                calmar = np.where(mdd < 0.0, ann_ret / np.abs(mdd), np.nan)
            calmar[np.isinf(calmar)] = np.nan

            vol = np.asarray(annual_volatility(r_block), dtype=float)
            sr = np.asarray(sharpe_ratio(r_block), dtype=float)
            stab = _stability_2d(r_block)
            omega = _omega_2d(r_block)
            sortino = np.asarray(sortino_ratio(r_block), dtype=float)
            sk = _skew_2d(r_block)
            kt = _kurtosis_2d(r_block)

            all_finite = np.isfinite(r_block).all(axis=0)
            if all_finite.all():
                p5, p95 = _partition_percentiles_axis0(r_block, (5.0, 95.0))
                var_v = p5
                with np.errstate(divide="ignore", invalid="ignore"):
                    tail_v = np.where(np.abs(p5) == 0.0, np.nan, np.abs(p95) / np.abs(p5))
            else:
                var_v = _var_2d(r_block)
                tail_v = _tail_2d(r_block)

            buffers["Annual return"][sl] = ann_ret
            buffers["Cumulative returns"][sl] = cum_ret
            buffers["Annual volatility"][sl] = vol
            buffers["Sharpe ratio"][sl] = sr
            buffers["Calmar ratio"][sl] = calmar
            buffers["Stability"][sl] = stab
            buffers["Max drawdown"][sl] = mdd
            buffers["Omega ratio"][sl] = omega
            buffers["Sortino ratio"][sl] = sortino
            buffers["Skew"][sl] = sk
            buffers["Kurtosis"][sl] = kt
            buffers["Tail ratio"][sl] = tail_v
            buffers["Daily value at risk"][sl] = var_v

            if fac_arr is not None:
                f_block = fac_arr[idx_mat]
                beta_v = np.asarray(beta_aligned(r_block, f_block), dtype=float)
                alpha_v = np.asarray(alpha_aligned(r_block, f_block, _beta=beta_v), dtype=float)
                buffers["Alpha"][sl] = alpha_v
                buffers["Beta"][sl] = beta_v

    return pd.DataFrame(buffers)


def perf_stats_bootstrap(returns, factor_returns=None, return_stats=True, **_kwargs):
    """Calculate various bootstrapped performance metrics of a strategy.

    Parameters
    ----------
    returns : pd.Series
        Daily returns of the strategy, noncumulative.
    factor_returns : pd.Series, optional
        Daily noncumulative returns of the benchmark factor to which betas are
        computed. Usually a benchmark such as market returns.
    return_stats : bool, optional
        If True, returns a DataFrame of mean, median, 5 and 95 percentiles
        for each perf metric.
        If False, return a DataFrame with the bootstrap samples for
        each perf metric.

    Returns
    -------
    pd.DataFrame
        if return_stats is True:
        - Distributional statistics of bootstrapped sampling
        distribution of performance metrics.
        If return_stats is False:
        - Bootstrap samples for each performance metric.
    """
    can_fuse = (
        calc_bootstrap is _DEFAULT_CALC_BOOTSTRAP
        and _SIMPLE_STAT_FUNCS == _DEFAULT_SIMPLE_STAT_FUNCS
        and _FACTOR_STAT_FUNCS == _DEFAULT_FACTOR_STAT_FUNCS
        and _STAT_FUNC_NAMES == _DEFAULT_STAT_FUNC_NAMES
        and isinstance(returns, (pd.Series, np.ndarray))
        and len(returns) >= 1
        and (
            factor_returns is None
            or (isinstance(factor_returns, (pd.Series, np.ndarray)) and len(factor_returns) >= len(returns))
        )
    )
    if can_fuse:
        bootstrap_df = _fused_perf_stats_bootstrap(returns, factor_returns, n_samples=1000)
        if return_stats:
            stats_df = bootstrap_df.apply(calc_distribution_stats)
            return stats_df.T[["mean", "median", "5%", "95%"]]
        return bootstrap_df

    from scipy import stats as scipy_stats

    from fincore.metrics.alpha_beta import alpha, beta
    from fincore.metrics.ratios import omega_ratio, stability_of_timeseries
    from fincore.metrics.risk import tail_ratio, value_at_risk

    bootstrap_values = OrderedDict()

    def _resolve_stat_func(stat_entry):
        """Apply same resolution logic as in perf_stats for bootstrap case."""
        if callable(stat_entry):
            stat_func = stat_entry
            stat_key = getattr(stat_entry, "__name__", str(stat_entry))
            return stat_func, stat_key

        if isinstance(stat_entry, str):
            if stat_entry.startswith("stats."):
                func_name = stat_entry.split(".", 1)[1]
                stat_func = getattr(scipy_stats, func_name)
                return stat_func, func_name

            # Map to local functions
            func_map = {
                "annual_return": annual_return,
                "cum_returns_final": cum_returns_final,
                "annual_volatility": annual_volatility,
                "sharpe_ratio": sharpe_ratio,
                "calmar_ratio": calmar_ratio,
                "stability_of_timeseries": stability_of_timeseries,
                "max_drawdown": max_drawdown,
                "omega_ratio": omega_ratio,
                "sortino_ratio": sortino_ratio,
                "tail_ratio": tail_ratio,
                "value_at_risk": value_at_risk,
                "alpha": alpha,
                "beta": beta,
            }
            stat_func = func_map.get(stat_entry)
            if stat_func is not None:
                return stat_func, stat_entry

        return stat_entry, str(stat_entry)

    # Bootstrap for simple statistics
    for entry in _SIMPLE_STAT_FUNCS:
        stat_func, stat_key = _resolve_stat_func(entry)
        if stat_func is None:
            continue
        stat_name = _STAT_FUNC_NAMES.get(stat_key, stat_key)
        bootstrap_values[stat_name] = calc_bootstrap(stat_func, returns)

    # Bootstrap for factor-based statistics, if provided
    if factor_returns is not None:
        for entry in _FACTOR_STAT_FUNCS:
            stat_func, stat_key = _resolve_stat_func(entry)
            if stat_func is None:
                continue
            stat_name = _STAT_FUNC_NAMES.get(stat_key, stat_key)
            bootstrap_values[stat_name] = calc_bootstrap(stat_func, returns, factor_returns=factor_returns)

    bootstrap_values = pd.DataFrame(bootstrap_values)

    if return_stats:
        stats_df = bootstrap_values.apply(calc_distribution_stats)
        return stats_df.T[["mean", "median", "5%", "95%"]]
    return bootstrap_values


def calc_bootstrap(func, returns, *args, **kwargs):
    """Perform a bootstrap analysis on a user-defined function returning a summary statistic.

    Parameters
    ----------
    func : callable
        Function that either takes a single array (commonly ``returns``)
        or two arrays (for example ``returns`` and ``factor_returns``) and
        returns a single summary value.
    returns : pd.Series
        Daily returns of the strategy, noncumulative.
    kwargs : dict, optional
        Additional keyword arguments forwarded to ``func``. For
        factor-based statistics this often includes ``factor_returns``.
        ``n_samples`` (default 1000) controls the number of bootstrap
        samples and ``random_seed`` (default ``None``) seeds the generator.

    Returns
    -------
    numpy.ndarray
        Bootstrapped sampling distribution of passed in func.
    """
    n_samples = kwargs.pop("n_samples", 1000)
    random_seed = kwargs.pop("random_seed", None)
    out = np.empty(n_samples)

    factor_returns = kwargs.pop("factor_returns", None)
    rng = np.random.RandomState(seed=random_seed)

    if n_samples == 0:
        return out

    n_obs = len(returns)
    can_batch = (
        not args
        and not kwargs
        and n_obs >= 1
        and isinstance(returns, (pd.Series, np.ndarray))
        and (
            factor_returns is None
            or (isinstance(factor_returns, (pd.Series, np.ndarray)) and len(factor_returns) >= n_obs)
        )
    )
    batch_kernel = _resolve_2d_bootstrap_kernel(func, has_factor=factor_returns is not None) if can_batch else None

    if batch_kernel is not None:
        ret_arr = np.asarray(returns, dtype=np.float64)
        fac_arr = np.asarray(factor_returns, dtype=np.float64) if factor_returns is not None else None
        for start in range(0, n_samples, _BOOTSTRAP_BLOCK_SIZE):
            b = min(_BOOTSTRAP_BLOCK_SIZE, n_samples - start)
            idx_mat = rng.randint(n_obs, size=(b, n_obs)).T
            r_block = ret_arr[idx_mat]
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", "Degrees of freedom <= 0 for slice", RuntimeWarning)
                warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
                if fac_arr is not None:
                    out[start : start + b] = batch_kernel(r_block, fac_arr[idx_mat])
                else:
                    out[start : start + b] = batch_kernel(r_block)
        return out

    for i in range(n_samples):
        idx = rng.randint(n_obs, size=n_obs)
        returns_i = returns.iloc[idx].reset_index(drop=True)
        if factor_returns is not None:
            factor_returns_i = factor_returns.iloc[idx].reset_index(drop=True)
            out[i] = func(returns_i, factor_returns_i, *args, **kwargs)
        else:
            out[i] = func(returns_i, *args, **kwargs)

    return out


_DEFAULT_CALC_BOOTSTRAP = calc_bootstrap


def calc_distribution_stats(x: np.ndarray | pd.Series) -> pd.Series:
    """Calculate various summary statistics of data.

    Parameters
    ----------
    x : numpy.ndarray or pandas.Series
        Array to compute summary statistics for.

    Returns
    -------
    pandas.Series
        Series containing mean, median, std, as well as 5, 25, 75 and
        95 percentiles of passed in values.
    """
    p75, p25 = np.percentile(x, [75, 25])
    return pd.Series(
        {
            "mean": np.mean(x),
            "median": np.median(x),
            "std": np.std(x),
            "5%": np.percentile(x, 5),
            "25%": p25,
            "75%": p75,
            "95%": np.percentile(x, 95),
            "IQR": p75 - p25,
        }
    )
