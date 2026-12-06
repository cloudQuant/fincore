"""Bootstrap methods for statistical inference.

Provides non-parametric statistical inference using resampling techniques.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd

__all__ = ["bootstrap", "bootstrap_ci", "bootstrap_summary"]

_SQRT_252 = float(np.sqrt(252.0))


def _compute_chunk_builtin_stat(samples: np.ndarray, name: str) -> np.ndarray:
    """Evaluate one built-in bootstrap statistic across a 2D ``(chunk, n)`` sample block."""
    take, n = samples.shape
    if name == "mean":
        return np.asarray(samples.mean(axis=1), dtype=float)
    if name == "std":
        return np.asarray(samples.std(axis=1, ddof=1), dtype=float) if n >= 2 else np.full(take, np.nan, dtype=float)
    if name == "median":
        return np.asarray(np.median(samples, axis=1), dtype=float)
    if name == "min":
        return np.asarray(np.min(samples, axis=1), dtype=float)
    if name == "max":
        return np.asarray(np.max(samples, axis=1), dtype=float)
    if name == "sharpe":
        if n < 2:
            return np.full(take, np.nan, dtype=float)
        m = samples.mean(axis=1)
        s = samples.std(axis=1, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.asarray(
                np.where(
                    s == 0.0,
                    np.where(m == 0.0, np.nan, np.where(m > 0.0, np.inf, -np.inf)),
                    m / s * _SQRT_252,
                ),
                dtype=float,
            )
    if name == "sortino":
        if n < 2:
            return np.full(take, np.nan, dtype=float)
        m = samples.mean(axis=1)
        downside = np.minimum(samples, 0.0)
        ds = downside.std(axis=1, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.asarray(
                np.where(
                    ds == 0.0,
                    np.where(m == 0.0, np.nan, np.where(m > 0.0, np.inf, -np.inf)),
                    m / ds * _SQRT_252,
                ),
                dtype=float,
            )
    raise ValueError(f"Unknown statistic '{name}'.")


def bootstrap(
    returns: pd.Series | np.ndarray,
    n_samples: int = 10000,
    statistic: str | Callable = "mean",
    seed: int | None = None,
) -> np.ndarray:
    """Bootstrap resampling for statistical inference.

    Resamples the returns with replacement and computes a statistic
    on each resample to build its distribution.

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Input returns data.
    n_samples : int, default 10000
        Number of bootstrap resamples.
    statistic : str or callable, default "mean"
        Statistic to compute. Can be:
        - String: 'mean', 'std', 'sharpe', 'median'
        - Callable: Custom function taking array and returning scalar
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray, shape (n_samples,)
        Bootstrap distribution of the statistic.
    """
    arr = np.asarray(returns, dtype=float)
    arr = arr[np.isfinite(arr)]

    if len(arr) == 0:
        raise ValueError("Cannot bootstrap empty returns")

    if isinstance(statistic, str):
        _get_statistic_fn(statistic)
        if n_samples <= 0:
            return np.zeros(0, dtype=float)
        rng = np.random.default_rng(seed)
        n = len(arr)
        boot_stats = np.empty(n_samples, dtype=float)
        chunk_rows = max(1, min(512, max(64, 262_144 // max(n, 1))))
        for start in range(0, n_samples, chunk_rows):
            take = min(chunk_rows, n_samples - start)
            samples = rng.choice(arr, size=(take, n), replace=True)
            boot_stats[start : start + take] = _compute_chunk_builtin_stat(samples, statistic)
        return boot_stats

    rng = np.random.default_rng(seed)
    boot_stats = np.zeros(n_samples, dtype=float)
    n = len(arr)
    for i in range(n_samples):
        sample = rng.choice(arr, size=n, replace=True)
        boot_stats[i] = statistic(sample)

    return boot_stats


def bootstrap_ci(
    returns: pd.Series | np.ndarray,
    n_samples: int = 10000,
    alpha: float = 0.05,
    statistic: str | Callable = "mean",
    method: str = "percentile",
    seed: int | None = None,
) -> tuple[float, float]:
    """Calculate bootstrap confidence interval."""
    if not (0 < alpha < 1):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    boot_stats = bootstrap(
        returns=returns,
        n_samples=n_samples,
        statistic=statistic,
        seed=seed,
    )

    if method == "percentile":
        lower = np.percentile(boot_stats, alpha / 2 * 100)
        upper = np.percentile(boot_stats, (1 - alpha / 2) * 100)
    else:
        raise ValueError(f"Method '{method}' not implemented. Use 'percentile'.")

    return float(lower), float(upper)


def _get_statistic_fn(name: str) -> Callable[[np.ndarray], float]:
    """Map statistic name to function."""
    statistics = {
        "mean": lambda x: float(np.mean(x)),
        "std": lambda x: float(np.std(x, ddof=1)) if len(x) >= 2 else np.nan,
        "median": lambda x: float(np.median(x)),
        "sharpe": _sharpe_statistic,
        "sortino": _sortino_statistic,
        "min": lambda x: float(np.min(x)),
        "max": lambda x: float(np.max(x)),
    }

    if name not in statistics:
        available = ", ".join(statistics.keys())
        raise ValueError(f"Unknown statistic '{name}'. Available: {available}")

    return statistics[name]


def _sharpe_statistic(returns: np.ndarray) -> float:
    """Calculate Sharpe ratio for bootstrap."""
    if len(returns) < 2:
        return np.nan
    mean = np.mean(returns)
    std = np.std(returns, ddof=1)
    if std == 0:
        return np.nan if mean == 0 else (np.inf if mean > 0 else -np.inf)
    return float(mean / std * _SQRT_252)


def _sortino_statistic(returns: np.ndarray) -> float:
    """Calculate Sortino ratio for bootstrap."""
    if len(returns) < 2:
        return np.nan
    mean = np.mean(returns)

    downside = returns.copy()
    downside[downside > 0] = 0
    downside_std = np.std(downside, ddof=1)

    if downside_std == 0:
        return np.nan if mean == 0 else (np.inf if mean > 0 else -np.inf)
    return float(mean / downside_std * _SQRT_252)


def bootstrap_summary(
    returns: pd.Series | np.ndarray,
    n_samples: int = 10000,
    alpha: float = 0.05,
    seed: int | None = None,
) -> dict:
    """Compute comprehensive bootstrap statistics summary."""
    if not (0 < alpha < 1):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    returns_arr = np.asarray(returns, dtype=float)
    returns_arr = returns_arr[np.isfinite(returns_arr)]
    if len(returns_arr) == 0:
        raise ValueError("Cannot bootstrap empty returns")

    stat_names = ("mean", "std", "sharpe", "sortino")
    if n_samples <= 0:
        dists = {k: np.zeros(0, dtype=float) for k in stat_names}
    else:
        n = len(returns_arr)
        rng = np.random.default_rng(seed)
        mean_dist = np.empty(n_samples, dtype=float)
        std_dist = np.empty(n_samples, dtype=float)
        sharpe_dist = np.empty(n_samples, dtype=float)
        sortino_dist = np.empty(n_samples, dtype=float)
        chunk_rows = max(1, min(512, max(64, 262_144 // max(n, 1))))
        for start in range(0, n_samples, chunk_rows):
            take = min(chunk_rows, n_samples - start)
            samples = rng.choice(returns_arr, size=(take, n), replace=True)
            m = samples.mean(axis=1)
            mean_dist[start : start + take] = m
            if n < 2:
                std_dist[start : start + take] = np.nan
                sharpe_dist[start : start + take] = np.nan
                sortino_dist[start : start + take] = np.nan
            else:
                s = samples.std(axis=1, ddof=1)
                std_dist[start : start + take] = s
                downside = np.minimum(samples, 0.0)
                ds = downside.std(axis=1, ddof=1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    sharpe_dist[start : start + take] = np.where(
                        s == 0.0,
                        np.where(m == 0.0, np.nan, np.where(m > 0.0, np.inf, -np.inf)),
                        m / s * _SQRT_252,
                    )
                    sortino_dist[start : start + take] = np.where(
                        ds == 0.0,
                        np.where(m == 0.0, np.nan, np.where(m > 0.0, np.inf, -np.inf)),
                        m / ds * _SQRT_252,
                    )
        dists = {
            "mean": mean_dist,
            "std": std_dist,
            "sharpe": sharpe_dist,
            "sortino": sortino_dist,
        }

    result = {}
    low_q = alpha / 2 * 100
    high_q = (1 - alpha / 2) * 100
    for stat_name in stat_names:
        boot_dist = dists[stat_name]
        finite_boot = boot_dist[np.isfinite(boot_dist)]
        se = float(np.std(finite_boot, ddof=1)) if len(finite_boot) >= 2 else np.nan
        if len(finite_boot) > 0:
            ci_lower_arr, ci_upper_arr = np.percentile(finite_boot, [low_q, high_q])
            ci_lower = float(ci_lower_arr)
            ci_upper = float(ci_upper_arr)
        else:
            ci_lower = np.nan
            ci_upper = np.nan
        result[stat_name] = {
            "value": float(_get_statistic_fn(stat_name)(returns_arr)),
            "se": se,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
        }

    return result
