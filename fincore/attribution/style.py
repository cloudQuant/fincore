"""Style analysis for portfolio returns.

Analyzes portfolio returns by style characteristics:
- Size (large-cap, mid-cap, small-cap)
- Value (value, growth)
    Momentum (winner, loser)
    Volatility (high, low)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Hashable

__all__ = [
    "StyleFactorProvider",
    "StyleResult",
    "analyze_performance_by_style",
    "calculate_regression_attribution",
    "calculate_style_tilts",
    "fetch_style_factors",
    "style_analysis",
]


class StyleResult:
    """Container for style analysis results."""

    def __init__(
        self,
        exposures: pd.DataFrame,
        returns_by_style: pd.DataFrame,
        overall_returns: pd.Series,
    ):
        """Initialize style result.

        Parameters
        ----------
        exposures : pd.DataFrame
            Style exposures (N assets x S styles).
        returns_by_style : pd.DataFrame
            Returns for each style (styles x 1).
        overall_returns : pd.Series
            Overall portfolio returns.
        """
        self.exposures = exposures
        self.returns_by_style = returns_by_style
        self.overall_returns = overall_returns

    @property
    def style_summary(self) -> dict[str, float]:
        """Get summary of style returns."""
        if isinstance(self.returns_by_style, pd.Series):
            return {str(style): float(val) for style, val in self.returns_by_style.items()}

        if "style" in self.returns_by_style.columns:
            return {
                style: float(ret)
                for style, ret in zip(
                    self.returns_by_style["style"].tolist(),
                    self.returns_by_style["return"].to_numpy(dtype=float, copy=False).tolist(),
                    strict=False,
                )
            }

        if (
            type(self.returns_by_style) is pd.DataFrame
            and not self.returns_by_style.index.has_duplicates
            and not self.returns_by_style.empty
        ):
            if "return" in self.returns_by_style.columns:
                col_s = self.returns_by_style["return"]
                return dict(zip(col_s.index.tolist(), col_s.to_numpy(dtype=float, copy=False).tolist(), strict=False))
            if self.returns_by_style.shape[1] > 0:
                col_s = self.returns_by_style.iloc[:, 0]
                return dict(zip(col_s.index.tolist(), col_s.to_numpy(dtype=float, copy=False).tolist(), strict=False))

        summary: dict[str, float] = {}
        for style in self.returns_by_style.index:
            val = self.returns_by_style.loc[style]
            if isinstance(val, pd.DataFrame):
                if val.empty:
                    scalar: float = 0.0
                elif "return" in val.columns:
                    scalar = float(val["return"].iloc[0])
                else:
                    scalar = float(cast("float", val.iloc[0, 0]))
            elif isinstance(val, pd.Series):
                if len(val) == 0:
                    scalar = 0.0
                elif "return" in val.index:
                    scalar = float(val["return"])
                else:
                    scalar = float(val.iloc[0])
            else:
                scalar = float(val)
            summary[style] = float(scalar)

        return summary

    def __contains__(self, key: str) -> bool:
        """Support ``key in result`` syntax."""
        return key in self._as_dict()

    def __getitem__(self, key: str):
        """Support ``result[key]`` syntax."""
        return self._as_dict()[key]

    def _as_dict(self) -> dict:
        """Internal dict representation."""
        return {
            "exposures": self.exposures,
            "returns_by_style": self.returns_by_style,
            "overall_returns": self.overall_returns,
            "style_summary": self.style_summary,
        }

    def to_dict(self) -> dict:
        """Convert results to dictionary."""
        return {
            "exposures": self.exposures.to_dict(),
            "returns_by_style": self.returns_by_style.to_dict(),
            "overall_returns": self.overall_returns.to_dict(),
        }


def style_analysis(
    returns: pd.DataFrame,
    market_caps: pd.Series | None = None,
    book_to_price: pd.Series | None = None,
    momentum_window: int = 252,
    size_quantiles: list[float] | None = None,
    value_scores: pd.Series | None = None,
) -> StyleResult:
    """Perform comprehensive style analysis on portfolio returns.

    Parameters
    ----------
    returns : pd.DataFrame
        Asset returns (T x N). Columns should be asset names.
    market_caps : pd.Series, optional
        Market capitalizations for size classification.
        If None, market_cap weighted returns used.
    book_to_price : pd.Series, optional
        Book-to-price ratios for value classification.
        If None, assumes all equity.
    momentum_window : int, default 252
        Lookback period for momentum calculation.
    size_quantiles : list of float, default [0.5, 0.5]
        Quantiles for size classification.
    value_scores : pd.Series, optional
        Fundamental value scores for value classification.
        If provided, used instead of book_to_price.

    Returns
    -------
    StyleResult
        Style analysis results with exposures and returns by style.
    """
    if not isinstance(returns, pd.DataFrame) or returns.empty or returns.shape[1] == 0:
        raise ValueError("returns must be a non-empty DataFrame with at least one asset column.")

    if size_quantiles is None:
        size_quantiles = [0.5, 0.5]

    # exposures_data maps style_name -> {asset -> weight}
    exposures_data: dict[str, dict[Hashable, float]] = {}
    assets = list(returns.columns)

    def _add_style(style: str, raw: pd.Series) -> None:
        # Normalize weights for this style (sum to 1 when possible).
        w = raw.reindex(assets).fillna(0.0).astype(float).clip(lower=0.0)
        total = float(w.sum())
        if total > 0:
            w = w / total
        exposures_data[style] = w.to_dict()

    # 1. Size Classification
    aligned_caps = market_caps.reindex(assets).dropna() if market_caps is not None else pd.Series(dtype=float)
    if not aligned_caps.empty:
        size_exposure = _calculate_size_exposure(aligned_caps, size_quantiles)
        for style in size_exposure.columns:
            _add_style(style, size_exposure[style])
    else:
        # Equal weight size exposure
        _add_style("equal_weight", pd.Series(1.0, index=assets))

    # 2. Momentum Classification - simplified
    # Use recent returns to classify momentum
    recent_returns = returns.tail(min(momentum_window, len(returns)))
    cumulative_returns = (1.0 + recent_returns).prod() - 1.0
    mom_threshold = cumulative_returns.median()
    _add_style("winner", (cumulative_returns >= mom_threshold).astype(float))
    _add_style("loser", (cumulative_returns < mom_threshold).astype(float))

    # 3. Value Classification
    aligned_scores = value_scores.reindex(assets).dropna() if value_scores is not None else pd.Series(dtype=float)
    if not aligned_scores.empty:
        value_exposure = _value_from_scores(aligned_scores)
        for style in value_exposure.columns:
            _add_style(style, value_exposure[style])
    elif value_scores is None and book_to_price is not None:
        # Use B/P as value proxy: higher B/P tends to indicate "value".
        bp = book_to_price.reindex(assets).astype(float)
        threshold = bp.median()
        _add_style("value", (bp >= threshold).astype(float))
        _add_style("growth", (bp < threshold).astype(float))
    else:
        # Equal weight value exposure
        _add_style("value", pd.Series(1.0, index=assets))
        _add_style("growth", pd.Series(1.0, index=assets))

    # 4. Volatility Classification
    rolling_vol = returns.rolling(window=60, min_periods=20).std(ddof=0)
    vol_median = rolling_vol.median()
    vol_at_end = rolling_vol.iloc[-1]
    high_mask = (vol_at_end >= vol_median).astype(float)
    low_mask = (vol_at_end < vol_median).astype(float)
    _add_style("high", high_mask)
    _add_style("low", low_mask)

    # Build exposures DataFrame
    all_exposures = pd.DataFrame.from_dict(exposures_data, orient="columns").reindex(index=assets).fillna(0.0)

    # Calculate returns by style via single matrix multiplication
    w_mat = all_exposures.reindex(index=assets, fill_value=0.0).to_numpy(dtype=float, copy=True)
    w_mat = np.where(np.isnan(w_mat), 0.0, w_mat)
    totals = w_mat.sum(axis=0)
    pos_totals = totals > 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        w_norm = np.where(pos_totals[None, :], w_mat / totals[None, :], 0.0)
    r_clean = np.nan_to_num(returns.to_numpy(dtype=float, copy=False), nan=0.0)
    style_means = (r_clean @ w_norm).mean(axis=0)
    returns_by_style = {
        style: (float(style_means[idx]) if pos_totals[idx] else np.nan)
        for idx, style in enumerate(all_exposures.columns)
    }

    # Overall portfolio returns (equal-weighted)
    overall_returns = pd.Series(r_clean.mean(axis=1), index=returns.index)

    # Convert returns_by_style dict to DataFrame
    returns_by_style_df = pd.DataFrame(list(returns_by_style.items()), columns=["style", "return"])
    returns_by_style_df = returns_by_style_df.set_index("style")

    return StyleResult(
        exposures=all_exposures,
        returns_by_style=returns_by_style_df,
        overall_returns=overall_returns,
    )


def _calculate_size_exposure(
    market_caps: pd.Series,
    quantiles: list[float],
) -> pd.DataFrame:
    """Calculate size factor exposures based on market cap quantiles.

    Parameters
    ----------
    market_caps : pd.Series
        Market capitalizations (N assets).
    quantiles : list of float
        Quantile thresholds [e.g., 0.3, 0.7].

    Returns
    -------
    pd.DataFrame
        Binary exposure matrix (N x categories).
        Columns: small, mid, large (using first two quantiles).
    """
    if len(quantiles) < 2 or not all(0 <= q <= 1 for q in quantiles[:2]):
        raise ValueError(f"quantiles must have at least 2 elements in [0, 1]; got quantiles={quantiles}")
    exposures = pd.DataFrame(index=market_caps.index)

    exposures["large"] = (market_caps >= np.percentile(market_caps, quantiles[1] * 100)).astype(int)
    exposures["mid"] = (
        (market_caps >= np.percentile(market_caps, quantiles[0] * 100))
        & (market_caps < np.percentile(market_caps, quantiles[1] * 100))
    ).astype(int)
    exposures["small"] = (market_caps < np.percentile(market_caps, quantiles[0] * 100)).astype(int)

    return exposures


def _calculate_momentum(
    returns: pd.DataFrame,
    window: int,
) -> pd.DataFrame:
    """Calculate momentum signal for each asset.

    Parameters
    ----------
    returns : pd.DataFrame
        Asset returns (T x N).
    window : int
        Lookback window.

    Returns
    -------
    pd.DataFrame
        Momentum scores (1 if positive, 0 if negative).
    """
    # Geometric cumulative returns over the full history.
    cum_returns = (1.0 + returns).cumprod()

    # Momentum: relative change over the trailing window.
    momentum = cum_returns / cum_returns.shift(window) - 1.0

    # Current momentum signal
    current_momentum = momentum.iloc[-1]

    return (current_momentum > 0).astype(int).to_frame().T


def _exposure_from_lookback(
    data: pd.DataFrame,
    periods: int,
    direction: str = "positive",
) -> pd.DataFrame:
    """Calculate exposure weights based on past performance.

    Parameters
    ----------
    data : pd.DataFrame
        Performance data (T x N).
    periods : int
        Number of lookback periods.
    direction : str, default "positive"
        'positive': high performers get 1, low get 0
        'negative': low performers get 1, high get 0

    Returns
    -------
    pd.DataFrame
        Binary exposure matrix.
    """
    # Calculate cumulative performance over periods
    cum_data = (1 + data).cumsum()

    # Performance over lookback periods
    if direction == "positive":
        # Top performers get 1
        lookback_perf = cum_data.shift(periods).iloc[-1]
        exposure = (cum_data.iloc[-1] >= lookback_perf).astype(int).to_frame().T
    else:
        # Bottom performers get 1
        lookback_perf = cum_data.shift(periods).iloc[-1]
        exposure = (cum_data.iloc[-1] <= lookback_perf).astype(int).to_frame().T

    return exposure


def _value_from_scores(book_to_price: pd.Series) -> pd.DataFrame:
    """Calculate value exposure from generic value scores.

    Parameters
    ----------
    book_to_price : pd.Series
        Value scores for each asset (higher -> more "value"-like).

    Returns
    -------
    pd.DataFrame
        Binary exposure matrix (N x 2): value, growth.
    """
    scores = book_to_price.astype(float)
    threshold = scores.median()
    exposures = pd.DataFrame(index=scores.index)
    exposures["value"] = (scores >= threshold).astype(int)
    exposures["growth"] = (scores < threshold).astype(int)
    return exposures


def calculate_style_tilts(
    returns: pd.DataFrame,
    factor_returns: pd.DataFrame | None = None,
    window: int = 252,
) -> pd.DataFrame:
    """Calculate rolling style exposures (size, value, momentum).

    Parameters
    ----------
    returns : pd.DataFrame
        Asset returns (T x N).
    factor_returns : pd.DataFrame, optional
        Factor returns for calculating style relative to factor.
        If None, uses cross-sectional ranking.
    window : int, default 252
        Rolling window size.

    Returns
    -------
    pd.DataFrame
        Time series of style exposures for each asset.
        Index: dates, Columns: {asset}_{style} format.
    """
    n_periods, n_assets = returns.shape

    # Clamp window to available data (need at least 2 periods beyond window)
    effective_window = min(window, n_periods - 1)
    if effective_window < 2:
        return pd.DataFrame()

    n_out = n_periods - effective_window
    assets = list(returns.columns)
    col_order: list[str] = []
    for suffixes in (("large", "small"), ("winner", "loser"), ("value", "growth"), ("high_vol", "low_vol")):
        for asset in assets:
            col_order.append(f"{asset}_{suffixes[0]}")
            col_order.append(f"{asset}_{suffixes[1]}")

    matrix = np.zeros((n_out, len(col_order)), dtype=float)
    n_a = len(assets)

    size_ranks_2d = (
        returns.iloc[effective_window - 1 : n_periods - 1].rank(axis=1, ascending=True).to_numpy(dtype=float)
    )

    r_arr = returns.to_numpy(dtype=float, copy=False)
    nan_mask = np.isnan(r_arr)
    one_plus = np.where(nan_mask, 1.0, 1.0 + r_arr)
    t_arr = np.arange(effective_window, n_periods)
    if window > 0 and np.all(np.isfinite(one_plus)) and np.all(one_plus > 0.0):
        log_op = np.where(nan_mask, 0.0, np.log1p(np.where(nan_mask, 0.0, r_arr)))
        csum = np.vstack((np.zeros((1, n_a), dtype=float), np.cumsum(log_op, axis=0)))
        s_arr = np.maximum(0, t_arr - window)
        cum_vals_2d = np.expm1(csum[t_arr] - csum[s_arr])
        near_zero = np.any(np.abs(cum_vals_2d) <= 1e-11, axis=1)
        if n_a >= 2:
            sorted_cum = np.sort(cum_vals_2d, axis=1)
            near_tie = np.any(np.diff(sorted_cum, axis=1) <= 1e-11, axis=1)
            fix_rows = np.flatnonzero(near_zero | near_tie)
        else:
            fix_rows = np.flatnonzero(near_zero)
        for fix_i in fix_rows:
            f_idx = int(fix_i)
            ti = int(t_arr[f_idx])
            si = max(0, ti - window)
            cum_vals_2d[f_idx] = np.prod(one_plus[si:ti], axis=0) - 1.0
    else:
        cum_vals_2d = np.empty((n_out, n_a), dtype=float)
        for idx_i, ti_val in enumerate(t_arr):
            mom_slice = returns.iloc[: int(ti_val)].tail(window)
            cum_vals_2d[idx_i] = ((1.0 + mom_slice).prod() - 1.0).to_numpy(dtype=float)

    value_ranks_2d = pd.DataFrame(cum_vals_2d).rank(axis=1, ascending=True).to_numpy(dtype=float)

    vol_std_df = returns.rolling(window=60, min_periods=2).std().iloc[effective_window - 1 : n_periods - 1]
    vol_vals_2d = vol_std_df.to_numpy(dtype=float, copy=True)
    with np.errstate(invalid="ignore"):
        vol_medians = vol_std_df.median(axis=1).to_numpy(dtype=float, copy=True)[:, None]
        n_valid_vol = np.isfinite(vol_vals_2d).sum(axis=1)
        near_med = np.sum(np.abs(vol_vals_2d - vol_medians) <= 1e-11, axis=1) > (n_valid_vol % 2)
    for med_i in np.flatnonzero(near_med):
        m_idx = int(med_i)
        ti = int(t_arr[m_idx])
        s_std = returns.iloc[max(0, ti - 60) : ti].std()
        vol_vals_2d[m_idx] = s_std.to_numpy(dtype=float)
        vol_medians[m_idx, 0] = float(s_std.median())

    with np.errstate(invalid="ignore"):
        matrix[:, 0 : 2 * n_a : 2] = (size_ranks_2d <= n_assets / 3).astype(float)
        matrix[:, 1 : 2 * n_a : 2] = (size_ranks_2d > 2 * n_assets / 3).astype(float)
        matrix[:, 2 * n_a : 4 * n_a : 2] = (cum_vals_2d > 0).astype(float)
        matrix[:, 2 * n_a + 1 : 4 * n_a : 2] = (cum_vals_2d <= 0).astype(float)
        matrix[:, 4 * n_a : 6 * n_a : 2] = (value_ranks_2d <= n_assets / 2).astype(float)
        matrix[:, 4 * n_a + 1 : 6 * n_a : 2] = (value_ranks_2d > n_assets / 2).astype(float)
        matrix[:, 6 * n_a : 8 * n_a : 2] = (vol_vals_2d >= vol_medians).astype(float)
        matrix[:, 6 * n_a + 1 : 8 * n_a : 2] = (vol_vals_2d < vol_medians).astype(float)

    return pd.DataFrame(matrix, index=returns.index[effective_window:], columns=col_order)


def _size_rank_to_exposure(ranks: pd.Series) -> pd.DataFrame:
    """Convert size ranks to binary exposures."""
    exposure = pd.DataFrame(index=ranks.index)

    exposure["large"] = (ranks <= 2 / 3).astype(int)  # Top 33%
    exposure["small"] = (ranks > 1 / 3).astype(int) & (ranks <= 2 / 3).astype(int)  # Middle 34%

    return exposure.T


def calculate_regression_attribution(
    portfolio_returns: pd.Series | pd.DataFrame,
    style_returns: pd.DataFrame | None = None,
    style_exposures: pd.DataFrame | None = None,
) -> dict[str, float]:
    """Attribute portfolio returns using style exposures.

    If ``style_returns`` and ``style_exposures`` are not provided, they are
    derived automatically by running :func:`style_analysis` on
    ``portfolio_returns`` (which must be a DataFrame of asset returns in
    that case).

    Parameters
    ----------
    portfolio_returns : pd.Series or pd.DataFrame
        Portfolio returns (Series) or asset returns (DataFrame).
        If DataFrame and ``style_returns``/``style_exposures`` are None,
        a style analysis is run automatically.
    style_returns : pd.DataFrame, optional
        Returns for each style factor (T x S).
    style_exposures : pd.DataFrame, optional
        Style exposures (N x S) or (T x S).

    Returns
    -------
    dict
        Attribution by style factor, including 'residual'.
    """
    # Auto-derive from DataFrame if style data not provided
    if style_returns is None or style_exposures is None:
        if isinstance(portfolio_returns, pd.DataFrame):
            result = style_analysis(portfolio_returns)
            style_exposures = result.exposures
            # Build style return series from the exposures + asset returns
            _asset_returns = portfolio_returns
            _style_ret_dict = {}
            for style in style_exposures.columns:
                weights = style_exposures[style].reindex(_asset_returns.columns, fill_value=0).astype(float)
                total = float(weights.sum())
                if total > 0:
                    weights = weights / total
                _style_ret_dict[style] = (_asset_returns.mul(weights, axis=1)).sum(axis=1)
            style_returns = pd.DataFrame(_style_ret_dict)
            # Compute equal-weighted portfolio returns
            port_ret = _asset_returns.mean(axis=1)
        else:
            raise TypeError(
                "When style_returns/style_exposures are not provided, "
                "portfolio_returns must be a DataFrame of asset returns."
            )
    else:
        port_ret = portfolio_returns if isinstance(portfolio_returns, pd.Series) else portfolio_returns.mean(axis=1)

    port_arr = np.asarray(port_ret, dtype=float)
    finite_port = port_arr[np.isfinite(port_arr)]
    portfolio_return = float(np.mean(finite_port)) if len(finite_port) > 0 else float("nan")
    attributions = {}

    for style in style_returns.columns:
        if style_exposures is not None and style not in style_exposures.columns:
            continue

        # Align lengths
        common_idx = port_ret.index.intersection(style_returns[style].index)
        if len(common_idx) < 3:
            attributions[style] = 0.0
            continue

        pr = np.asarray(port_ret.loc[common_idx], dtype=float)
        sr = np.asarray(style_returns[style].loc[common_idx], dtype=float)
        valid_mask = np.isfinite(pr) & np.isfinite(sr)
        if valid_mask.sum() < 3:
            attributions[style] = 0.0
            continue

        pr_valid = pr[valid_mask]
        sr_valid = sr[valid_mask]

        if np.std(sr_valid) < 1e-15:
            style_beta = 0.0
        else:
            with np.errstate(invalid="ignore", divide="ignore"):
                cov = float(np.cov(pr_valid, sr_valid, ddof=1)[0, 1])
                var = float(np.var(sr_valid, ddof=1))
            style_beta = cov / var if np.isfinite(cov) and np.isfinite(var) and var > 0 else 0.0

        # Average style return * beta as contribution
        avg_style_ret = float(np.mean(sr_valid))
        style_contribution = style_beta * avg_style_ret

        attributions[style] = style_contribution

    total_attributed = sum(attributions.values())
    attributions["residual"] = portfolio_return - total_attributed

    return attributions


def analyze_performance_by_style(
    returns: pd.DataFrame,
    style_exposures: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Analyze performance metrics grouped by style.

    If ``style_exposures`` is not provided, it is derived automatically
    by running :func:`style_analysis`.

    Parameters
    ----------
    returns : pd.DataFrame
        Asset returns (T x N).
    style_exposures : pd.DataFrame, optional
        Style exposures (N x S).  If None, derived from ``style_analysis``.

    Returns
    -------
    pd.DataFrame
        Performance metrics by style (columns: ``{style}_return``).
    """
    if returns.empty:
        return pd.DataFrame()

    if style_exposures is None:
        result = style_analysis(returns)
        style_exposures = result.exposures

    if style_exposures.empty:
        return pd.DataFrame()

    # style_exposures is (N assets x S styles) — static exposures
    w_mat = style_exposures.reindex(index=returns.columns, fill_value=0.0).to_numpy(dtype=float, copy=True)
    w_mat = np.where(np.isnan(w_mat), 0.0, w_mat)
    totals = w_mat.sum(axis=0)
    pos_totals = totals > 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        w_norm = np.where(pos_totals[None, :], w_mat / totals[None, :], 0.0)
    r_mat = np.nan_to_num(returns.to_numpy(dtype=float, copy=False), nan=0.0)
    perf_mat = r_mat @ w_norm
    col_names = [f"{style}_return" for style in style_exposures.columns]
    return pd.DataFrame(
        perf_mat,
        index=pd.Index(np.arange(len(returns), dtype=np.int64), name="Period"),
        columns=col_names,
    )


class StyleFactorProvider(Protocol):
    """Protocol for style factor data providers.

    A provider callable that takes tickers, factor names and a library name,
    and returns a DataFrame of style factor data.
    """

    def __call__(self, tickers: list[str], factors: list[str] | None, library: str) -> pd.DataFrame:
        """Fetch style factor data."""


def fetch_style_factors(
    tickers: list[str],
    factors: list[str] | None = None,
    library: str = "us",
    *,
    provider: StyleFactorProvider,
) -> pd.DataFrame:
    """Fetch style factor data.

    The caller owns provider selection and any caching policy. This boundary
    deliberately keeps no process-global provider or cache state.

    Parameters
    ----------
    tickers : list of str
        Asset tickers.
    factors : list of str, default ["size", "value", "momentum"]
        Style factors to fetch.
    library : str, default "us"
        Data source library. Options: 'us', 'chinese'.
    provider : StyleFactorProvider
        Explicit offline or online data provider for this request.

    Returns
    -------
    pd.DataFrame
        Factor data with MultiIndex (date, factor).

    """
    df = provider(tickers, factors, library)
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Style factor provider must return a pandas DataFrame")
    return df.copy(deep=True)
