"""Brinson attribution analysis for portfolio performance.

Decomposes portfolio excess returns into:
- Allocation effect: returns from overweighting/underweighting sectors
- Selection effect: returns from stock selection within sectors
- Interaction effect: returns from interaction of allocation and selection
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["BrinsonAttribution", "brinson_attribution", "brinson_cumulative", "brinson_results"]


def brinson_attribution(
    portfolio_returns: pd.Series | np.ndarray,
    benchmark_returns: pd.Series | np.ndarray,
    portfolio_weights: pd.Series | np.ndarray | pd.DataFrame,
    benchmark_weights: pd.Series | np.ndarray | pd.DataFrame,
) -> dict[str, float]:
    """Calculate Brinson attribution for a single period.

    Parameters
    ----------
    portfolio_returns : pd.Series or np.ndarray
        Portfolio returns for the period.
    benchmark_returns : pd.Series or np.ndarray
        Benchmark returns for the period.
    portfolio_weights : pd.DataFrame
        Portfolio weights by sector/asset for the period.
        benchmark_weights : pd.DataFrame
        Benchmark weights by sector/asset for the period.

    Returns
    -------
    dict
        Dictionary with attribution breakdown:
        - 'allocation': Allocation effect
        - 'selection': Selection effect
        - 'interaction': Interaction effect
        - 'total': Total active return
        - 'portfolio_return': Portfolio return
        - 'benchmark_return': Benchmark return

    Examples
    --------
    >>> import pandas as pd
    >>> import numpy as np
    >>> portfolio_returns = np.array([0.05, 0.03, -0.02, 0.04])
    >>> benchmark_returns = np.array([0.03, 0.02, -0.01, 0.03])
    >>> portfolio_weights = pd.DataFrame({
    ...     'Sector_A': [0.4, 0.3, 0.2, 0.1],
    ...     'Sector_B': [0.3, 0.3, 0.3, 0.1],
    ... })
    >>> benchmark_weights = pd.DataFrame({
    ...     'Sector_A': [0.5, 0.3, 0.1, 0.1],
    ...     'Sector_B': [0.3, 0.3, 0.3, 0.1],
    ... })
    >>> result = brinson_attribution(
    ...     portfolio_returns, benchmark_returns,
    ...     portfolio_weights, benchmark_weights
    ... )
    >>> print(f"Allocation: {result['allocation']:.2%}")
    """
    rp = np.asarray(portfolio_returns, dtype=float).reshape(-1)
    rb = np.asarray(benchmark_returns, dtype=float).reshape(-1)
    wp = np.asarray(portfolio_weights, dtype=float).reshape(-1)
    wb = np.asarray(benchmark_weights, dtype=float).reshape(-1)

    if not (rp.shape == rb.shape == wp.shape == wb.shape):
        raise ValueError(
            "portfolio_returns, benchmark_returns, portfolio_weights, and benchmark_weights must have the same shape."
        )

    # Portfolio / benchmark returns for the period.
    portfolio_return = float(np.sum(wp * rp))
    benchmark_return = float(np.sum(wb * rb))
    active_return = portfolio_return - benchmark_return

    # BHB: allocation = (wp-wb)*rb, selection = wb*(rp-rb), interaction = (wp-wb)*(rp-rb)
    allocation_effect = float(np.sum((wp - wb) * rb))
    selection_effect = float(np.sum(wb * (rp - rb)))
    interaction_effect = float(np.sum((wp - wb) * (rp - rb)))
    total = allocation_effect + selection_effect + interaction_effect

    result: dict[str, float] = {
        "allocation": allocation_effect,
        "selection": selection_effect,
        "interaction": interaction_effect,
        "total": total,
        "portfolio_return": portfolio_return,
        "benchmark_return": benchmark_return,
    }

    if not np.isclose(total, active_return, rtol=1e-10, atol=1e-12):
        result["residual"] = float(active_return - total)

    return result


def brinson_results(
    portfolio_returns: pd.Series | np.ndarray,
    benchmark_returns: pd.Series | np.ndarray,
    portfolio_weights: pd.DataFrame | np.ndarray,
    benchmark_weights: pd.DataFrame | np.ndarray,
    periods: list[str] | None = None,
) -> pd.DataFrame:
    """Calculate Brinson attribution over multiple periods.

    Parameters
    ----------
    portfolio_returns : pd.Series or np.ndarray
        Portfolio returns (T periods).
    benchmark_returns : pd.Series or np.ndarray
        Benchmark returns (T periods).
    portfolio_weights : pd.DataFrame
        Portfolio weights for each period (T x sectors).
    benchmark_weights : pd.DataFrame
        Benchmark weights for each period (T x sectors).
    periods : list of str, optional
        Period labels. If None, uses integer indices.

    Returns
    -------
    pd.DataFrame
        DataFrame with attribution results for each period.
        Columns: period, allocation, selection, interaction, total, portfolio_return, benchmark_return
    """
    # Convert to arrays
    rp = np.asarray(portfolio_returns, dtype=float)
    rb = np.asarray(benchmark_returns, dtype=float)
    wp = np.asarray(portfolio_weights, dtype=float)
    wb = np.asarray(benchmark_weights, dtype=float)

    # Single period: (n_sectors,) arrays.
    if rp.ndim == 1:
        rp = rp[None, :]
    if rb.ndim == 1:
        rb = rb[None, :]

    if wp.ndim == 1:
        wp = np.tile(wp, (rp.shape[0], 1))
    if wb.ndim == 1:
        wb = np.tile(wb, (rp.shape[0], 1))

    if not (rp.shape == rb.shape == wp.shape == wb.shape):
        raise ValueError("portfolio_returns, benchmark_returns, and weights must have consistent shapes.")

    n_periods = rp.shape[0]

    if periods is None:
        periods = [str(i) for i in range(n_periods)]
    elif len(periods) != n_periods:
        raise ValueError(f"periods length ({len(periods)}) must match number of periods ({n_periods}).")

    results = []

    for t in range(n_periods):
        attr = brinson_attribution(rp[t], rb[t], wp[t], wb[t])

        results.append(
            {
                "period": periods[t],
                "allocation": attr["allocation"],
                "selection": attr["selection"],
                "interaction": attr["interaction"],
                "total": attr["total"],
                "portfolio_return": attr["portfolio_return"],
                "benchmark_return": attr["benchmark_return"],
            }
        )

    return pd.DataFrame(results)


def _carino_k(rp: float, rb: float) -> float:
    """Return a numerically stable Carino linking constant.

    Algebraically, the log-return difference is
    ``log1p((rp - rb) / (1 + rb))``.  Evaluating that expression avoids the
    catastrophic cancellation caused by subtracting two nearly equal logs.
    The equality branch is the analytic limit, not a tolerance-based shortcut,
    so distinguishable close returns still use the stable difference formula.
    """
    if rp == rb:
        return 1.0 / (1.0 + rp)
    return float(np.log1p((rp - rb) / (1.0 + rb)) / (rp - rb))


def _validate_finite(values: np.ndarray, *, label: str) -> None:
    """Reject non-finite component data before aggregate calculation."""
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{label} must be finite.")


def _validate_carino_period_returns(values: np.ndarray, *, label: str) -> None:
    """Validate the aggregate returns used by Carino's log transform."""
    if not np.all(np.isfinite(values)) or np.any(values <= -1.0):
        raise ValueError(f"{label} must be finite and greater than -1 for Carino linking.")


def brinson_cumulative(
    portfolio_returns: pd.Series | np.ndarray,
    benchmark_returns: pd.Series | np.ndarray,
    portfolio_weights: pd.DataFrame | np.ndarray,
    benchmark_weights: pd.DataFrame | np.ndarray,
) -> dict[str, float]:
    """Calculate cumulative Brinson attribution using Carino geometric linking.

    Multi-period attribution must compound geometrically.  The arithmetic
    per-period effects are scaled by the Carino period constants
    ``k_t = [ln(1+r^p_t) - ln(1+r^b_t)] / (r^p_t - r^b_t)`` and the global
    constant ``K = [ln(1+R_p) - ln(1+R_b)] / (R_p-R_b)``, where ``R_p`` and
    ``R_b`` are the compounded portfolio and benchmark returns.  Each effect
    is linked as ``sum_t (k_t / K) * effect_t``.  The returned effects
    therefore directly reconcile to the standard BHB cumulative active
    return ``R_p - R_b``.

    Parameters
    ----------
    portfolio_returns : pd.Series or np.ndarray
        Portfolio returns (T periods x N sectors).
    benchmark_returns : pd.Series or np.ndarray
        Benchmark returns.
    portfolio_weights : pd.DataFrame
        Portfolio weights (T x N).
    benchmark_weights : pd.DataFrame
        Benchmark weights (T x N).

    Returns
    -------
    dict
        Cumulative (Carino-linked) attribution breakdown.
    """
    rp = np.asarray(portfolio_returns, dtype=float)
    rb = np.asarray(benchmark_returns, dtype=float)
    wp = np.asarray(portfolio_weights, dtype=float)
    wb = np.asarray(benchmark_weights, dtype=float)

    if rp.ndim == 1:
        rp = rp[None, :]
    if rb.ndim == 1:
        rb = rb[None, :]
    if wp.ndim == 1:
        wp = np.tile(wp, (rp.shape[0], 1))
    if wb.ndim == 1:
        wb = np.tile(wb, (rp.shape[0], 1))

    if not (rp.shape == rb.shape == wp.shape == wb.shape):
        raise ValueError("portfolio_returns, benchmark_returns, and weights must have consistent shapes.")

    _validate_finite(rp, label="portfolio and benchmark returns")
    _validate_finite(rb, label="portfolio and benchmark returns")
    _validate_finite(wp, label="portfolio and benchmark weights")
    _validate_finite(wb, label="portfolio and benchmark weights")

    portfolio_period = np.sum(wp * rp, axis=1)
    benchmark_period = np.sum(wb * rb, axis=1)
    _validate_carino_period_returns(portfolio_period, label="portfolio and benchmark period returns")
    _validate_carino_period_returns(benchmark_period, label="portfolio and benchmark period returns")

    n_periods = rp.shape[0]
    allocation = np.empty(n_periods)
    selection = np.empty(n_periods)
    interaction = np.empty(n_periods)
    for t in range(n_periods):
        attr = brinson_attribution(rp[t], rb[t], wp[t], wb[t])
        allocation[t] = float(attr["allocation"])
        selection[t] = float(attr["selection"])
        interaction[t] = float(attr["interaction"])

    portfolio_cum = float(np.prod(1.0 + portfolio_period) - 1.0)
    benchmark_cum = float(np.prod(1.0 + benchmark_period) - 1.0)
    _validate_carino_period_returns(
        np.array([portfolio_cum, benchmark_cum]), label="cumulative portfolio and benchmark returns"
    )

    k = np.array([_carino_k(a, b) for a, b in zip(portfolio_period, benchmark_period, strict=True)])
    global_k = _carino_k(portfolio_cum, benchmark_cum)
    linked_scale = k / global_k
    alloc_cum = float(np.sum(linked_scale * allocation))
    sel_cum = float(np.sum(linked_scale * selection))
    inter_cum = float(np.sum(linked_scale * interaction))

    return {
        "allocation": alloc_cum,
        "selection": sel_cum,
        "interaction": inter_cum,
        "total": alloc_cum + sel_cum + inter_cum,
        "portfolio_cumulative": portfolio_cum,
        "benchmark_cumulative": benchmark_cum,
    }


class BrinsonAttribution:
    """Brinson attribution calculator with sector mapping support.

    Provides convenient interface for multi-period Brinson attribution
    with sector/asset classification.
    """

    def __init__(
        self,
        sector_mapping: dict[str, list[str]] | None = None,
    ):
        """Initialize Brinson attribution calculator.

        Parameters
        ----------
        sector_mapping : dict, optional
            Mapping from sector name to a list of asset column names.
            Example: {'Technology': ['AAPL', 'MSFT'], 'Financial': ['JPM']}
        """
        self.sector_mapping = sector_mapping or {}

    def calculate(
        self,
        returns: pd.DataFrame,
        benchmark_returns: pd.DataFrame | None = None,
        weights: pd.DataFrame | None = None,
        method: str = "brinson",
    ) -> pd.DataFrame:
        """Calculate Brinson attribution for returns DataFrame.

        Parameters
        ----------
        returns : pd.DataFrame
            Asset returns (T x N assets).
            Columns should be asset names.
        benchmark_returns : pd.DataFrame, optional
            Benchmark returns. If None, uses equal-weighted benchmark.
        weights : pd.DataFrame, optional
            Portfolio weights. If None, uses equal weights.
        method : str, default "brinson"
            Attribution method. ``"brinson"`` and the historical
            ``"brinson_hood"`` alias both select the standard
            Brinson--Hood--Beebower (BHB) arithmetic decomposition.

        Returns
        -------
        pd.DataFrame
            Attribution results by period.
        """
        if method not in {"brinson", "brinson_hood"}:
            raise ValueError("Unknown attribution method. Use: 'brinson' or 'brinson_hood'.")
        if not isinstance(returns, pd.DataFrame) or returns.empty or returns.shape[1] == 0:
            raise ValueError("returns must be a non-empty DataFrame with at least one asset column.")
        if returns.columns.has_duplicates:
            raise ValueError("returns must not contain duplicate asset columns.")

        # Apply sector mapping if provided; otherwise align columns explicitly
        if self.sector_mapping:
            base_index = returns.index
            returns = self._apply_sector_mapping(returns, agg="mean")

            if benchmark_returns is not None:
                benchmark_returns = self._align_frame_index(benchmark_returns, base_index, label="benchmark_returns")
                benchmark_returns = self._apply_sector_mapping(benchmark_returns, agg="mean")

            if weights is not None:
                weights = self._align_frame_index(weights, base_index, label="weights")
                weights = self._apply_sector_mapping(weights, agg="sum")
        else:
            if benchmark_returns is not None:
                benchmark_returns = self._align_frame(benchmark_returns, returns, label="benchmark_returns")
            if weights is not None:
                weights = self._align_frame(weights, returns, label="weights")

        # Use equal weights if not provided
        if weights is None:
            n = returns.shape[1]
            weights_array = np.ones(n) / n
            weights = pd.DataFrame(
                np.tile(weights_array, (returns.shape[0], 1)),
                columns=returns.columns,
                index=returns.index,
            )

        if benchmark_returns is None:
            benchmark_returns = returns

        # Equal-weight benchmark weights unless explicitly supported in the future.
        n_bench = returns.shape[1]
        bench_weights = np.ones(n_bench) / n_bench
        benchmark_weights = pd.DataFrame(
            np.tile(bench_weights, (returns.shape[0], 1)),
            columns=returns.columns,
            index=returns.index,
        )

        # Calculate attribution for each period
        results = []

        for t in range(returns.shape[0]):
            attr = brinson_attribution(
                returns.iloc[t].to_numpy(dtype=float),
                benchmark_returns.iloc[t].to_numpy(dtype=float),
                weights.iloc[t].to_numpy(dtype=float),
                benchmark_weights.iloc[t].to_numpy(dtype=float),
            )

            results.append(
                {
                    "period": t,
                    "allocation": attr["allocation"],
                    "selection": attr["selection"],
                    "interaction": attr["interaction"],
                    "total": attr["total"],
                }
            )

        return pd.DataFrame(results)

    @staticmethod
    def _align_frame_index(df: pd.DataFrame, target_index: pd.Index, *, label: str) -> pd.DataFrame:
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"{label} must be a pandas DataFrame.")
        if df.columns.has_duplicates:
            raise ValueError(f"{label} must not contain duplicate columns.")
        if df.index.equals(target_index):
            return df
        if df.index.has_duplicates or not target_index.isin(df.index).all():
            raise ValueError(f"{label} index must cover returns index without duplicates.")
        return df.loc[target_index]

    @classmethod
    def _align_frame(cls, df: pd.DataFrame, reference: pd.DataFrame, *, label: str) -> pd.DataFrame:
        aligned_idx = cls._align_frame_index(df, reference.index, label=label)
        missing = [col for col in reference.columns if col not in aligned_idx.columns]
        if missing:
            raise ValueError(f"{label} is missing required asset columns: {missing!r}")
        return aligned_idx.loc[:, reference.columns]

    def _apply_sector_mapping(
        self,
        df: pd.DataFrame,
        *,
        agg: str,
    ) -> pd.DataFrame:
        """Apply sector mapping to aggregate by sector."""
        if agg not in {"sum", "mean"}:
            raise ValueError("agg must be 'sum' or 'mean'.")

        sector_series: list[pd.Series] = []
        sector_names: list[str] = []

        for sector, assets in self.sector_mapping.items():
            if not assets:
                raise ValueError(f"Sector '{sector}' must map to at least one asset.")
            missing = [asset for asset in assets if asset not in df.columns]
            if missing:
                raise ValueError(f"Sector '{sector}' references assets not in DataFrame: {missing}")
            sector_df = df[assets]
            sector_s = sector_df.sum(axis=1) if agg == "sum" else sector_df.mean(axis=1)
            sector_series.append(sector_s)
            sector_names.append(sector)

        out = pd.concat(sector_series, axis=1)
        out.columns = sector_names
        return out

    def __repr__(self) -> str:
        sectors = list(self.sector_mapping.keys()) if self.sector_mapping else []
        return f"BrinsonAttribution({len(sectors)} sectors)"
