"""Standalone pre-cleaned factor-performance kernels.

The API in this module is profile-free. Its canonical outputs are consumed
directly by factor workflows and reports. The information-coefficient family
is kept independently characterized so it can be reused without importing
optional plotting dependencies.
"""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from fincore.factor_analysis.calendar import get_forward_returns_columns

if TYPE_CHECKING:
    from collections.abc import Hashable


def _validate_factor_data(factor_data: pd.DataFrame) -> None:
    """Validate a pre-cleaned two-level factor table without copying."""

    if not isinstance(factor_data, pd.DataFrame):
        raise TypeError("factor_data must be a pandas DataFrame")
    if not isinstance(factor_data.index, pd.MultiIndex) or factor_data.index.nlevels != 2:
        raise ValueError("factor_data must use a two-level (date, asset) MultiIndex")
    if "factor" not in factor_data.columns:
        raise ValueError("factor_data must contain a 'factor' column")


def _copy_factor_data(factor_data: pd.DataFrame) -> pd.DataFrame:
    """Validate and deep-copy a pre-cleaned two-level factor table."""

    _validate_factor_data(factor_data)
    copied = factor_data.copy(deep=True)
    copied.index = copied.index.set_names(("date", "asset"))
    return copied


def _forward_columns(factor_data: pd.DataFrame) -> pd.Index:
    """Return the canonical forward-return columns without reading facade fixtures."""

    return get_forward_returns_columns(factor_data.columns)


def _date_key(factor_data: pd.DataFrame) -> pd.DatetimeIndex:
    """Use the first MultiIndex level as a named, stable date grouping key."""

    return pd.DatetimeIndex(factor_data.index.get_level_values(0), name="date")


def _demean_forward_returns(factor_data: pd.DataFrame, *, by_group: bool = False) -> pd.DataFrame:
    """Demean each forward period by date, optionally within group.

    This intentionally mirrors only the numerical transformation needed by
    Task 4.  It returns a fresh frame and never changes caller-owned data.
    """

    copied = _copy_factor_data(factor_data)
    columns = _forward_columns(copied)
    if not len(columns):
        return copied
    keys: list[object] = [_date_key(copied)]
    if by_group:
        if "group" not in copied.columns:
            raise ValueError("factor_data must contain a 'group' column when group_adjust=True")
        keys.append(copied["group"])
    means = copied.groupby(keys, observed=False, sort=True)[list(columns)].transform("mean")
    # Pandas 3 refuses an in-place float assignment into an int64 column.
    # Replace each forward-return column after an explicit float projection so
    # group adjustment remains non-mutating and valid for pinned integer data.
    demeaned = copied.loc[:, columns].astype(float).subtract(means.astype(float))
    for column in columns:
        copied[column] = demeaned[column]
    return copied


def factor_information_coefficient(
    factor_data: pd.DataFrame,
    group_adjust: bool = False,
    by_group: bool = False,
) -> pd.DataFrame:
    """Compute per-date Spearman IC values for every forward-return period."""

    copied = _copy_factor_data(factor_data)
    columns = _forward_columns(copied)
    if group_adjust:
        copied = _demean_forward_returns(copied, by_group=True)
    if by_group and "group" not in copied.columns:
        raise ValueError("factor_data must contain a 'group' column when by_group=True")

    keys: list[object] = [_date_key(copied)]
    names = ["date"]
    if by_group:
        keys.append(copied["group"])
        names.append("group")

    group_sizes = copied.groupby(keys, observed=False, sort=True).size()
    out_index: pd.Index
    if by_group:
        tuples: list[tuple[Any, ...]] = [value if isinstance(value, tuple) else (value,) for value in group_sizes.index]
        if tuples:
            out_index = pd.MultiIndex.from_tuples(tuples, names=names)
        else:
            out_index = pd.MultiIndex.from_arrays(
                [pd.DatetimeIndex([], name="date"), pd.Index([], name="group")],
                names=names,
            )
    else:
        raw_idx = [value[0] if isinstance(value, tuple) else value for value in group_sizes.index]
        out_index = pd.DatetimeIndex(raw_idx, name="date")

    if len(columns) == 0 or len(out_index) == 0:
        return pd.DataFrame(index=out_index, columns=columns, dtype=float)

    col_list = list(columns)
    factor_s = copied["factor"].astype(float)
    ret_df = copied.loc[:, col_list].astype(float)
    has_missing = bool(factor_s.isna().any() or ret_df.isna().any().any())
    if by_group and copied["group"].isna().any():
        has_missing = True

    def _normalize_group_index(idx: pd.Index) -> pd.Index:
        if not by_group and not isinstance(idx, pd.DatetimeIndex):
            return pd.DatetimeIndex([v[0] if isinstance(v, tuple) else v for v in idx], name="date")
        if by_group and not isinstance(idx, pd.MultiIndex):
            tup = [v if isinstance(v, tuple) else (v,) for v in idx]
            return pd.MultiIndex.from_tuples(tup, names=names) if tup else out_index[:0]
        return idx

    if not has_missing:
        work = ret_df.copy()
        f_col = "__fincore_factor__"
        while f_col in work.columns:
            f_col += "_"
        work[f_col] = factor_s
        ranked = work.groupby(keys, observed=True, sort=False).rank(method="average")
        centered = ranked - ranked.groupby(keys, observed=True, sort=False).transform("mean")
        f_c = centered[f_col].to_numpy(dtype=float)
        r_c = centered[col_list].to_numpy(dtype=float)
        prod_df = pd.DataFrame(f_c[:, None] * r_c, index=copied.index, columns=columns)
        r_sq_df = pd.DataFrame(r_c * r_c, index=copied.index, columns=columns)
        f_sq_s = pd.Series(f_c * f_c, index=copied.index)

        num = prod_df.groupby(keys, observed=True, sort=True).sum()
        den_r = r_sq_df.groupby(keys, observed=True, sort=True).sum()
        den_f = f_sq_s.groupby(keys, observed=True, sort=True).sum()
        cnt = f_sq_s.groupby(keys, observed=True, sort=True).size()

        with np.errstate(divide="ignore", invalid="ignore"):
            denom = np.sqrt(den_r.mul(den_f, axis=0))
            corr = num.div(denom)
        corr = corr.where((cnt >= 2).to_numpy()[:, None] & (denom > 0.0))
        corr.index = _normalize_group_index(corr.index)
        return corr.reindex(out_index).astype(float)

    out_cols: dict[object, pd.Series] = {}
    for col in col_list:
        r_s = ret_df[col]
        valid = factor_s.notna() & r_s.notna()
        if by_group:
            valid = valid & copied["group"].notna()
        pair = pd.DataFrame({"f": factor_s.where(valid), "r": r_s.where(valid)}, index=copied.index)
        ranked = pair.groupby(keys, observed=True, sort=False).rank(method="average")
        centered = ranked - ranked.groupby(keys, observed=True, sort=False).transform("mean")
        fc = centered["f"].to_numpy(dtype=float)
        rc = centered["r"].to_numpy(dtype=float)
        stats_df = pd.DataFrame(
            {"p": fc * rc, "fs": fc * fc, "rs": rc * rc, "v": valid.astype(int).to_numpy()},
            index=copied.index,
        )
        agg = stats_df.groupby(keys, observed=True, sort=True).sum(min_count=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = np.sqrt(agg["fs"] * agg["rs"])
            c_series = agg["p"] / denom
        c_series = c_series.where((agg["v"] >= 2) & (denom > 0.0))
        c_series.index = _normalize_group_index(c_series.index)
        out_cols[col] = c_series.reindex(out_index)
    return pd.DataFrame(out_cols, index=out_index, columns=columns, dtype=float)


def mean_information_coefficient(
    factor_data: pd.DataFrame,
    group_adjust: bool = False,
    by_group: bool = False,
    by_time: str | None = None,
) -> pd.Series | pd.DataFrame:
    """Aggregate IC by optional time and group dimensions."""

    information = factor_information_coefficient(
        factor_data,
        group_adjust=group_adjust,
        by_group=by_group,
    )
    if by_time is None and not by_group:
        return information.mean()
    if by_time is None:
        return information.groupby(level="group", observed=False, sort=True).mean()

    frequency = "ME" if by_time == "M" else by_time
    if by_group:
        grouped = information.reset_index().set_index("date")
        return grouped.groupby([pd.Grouper(freq=frequency), "group"], observed=False, sort=True).mean()
    return information.groupby(pd.Grouper(freq=frequency), observed=False, sort=True).mean()


def _to_weights(values: pd.Series, *, demeaned: bool, equal_weight: bool) -> pd.Series:
    """Compute one gross-normalized weight vector without changing ``values``."""

    weights = values.astype(float).copy(deep=True)
    if equal_weight:
        if demeaned:
            weights = weights - weights.median()
        negative = weights < 0
        positive = weights > 0
        weights.loc[negative] = -1.0
        weights.loc[positive] = 1.0
        if demeaned:
            if negative.any():
                weights.loc[negative] = weights.loc[negative] / negative.sum()
            if positive.any():
                weights.loc[positive] = weights.loc[positive] / positive.sum()
    elif demeaned:
        weights = weights - weights.mean()
    gross = weights.abs().sum(skipna=True)
    if gross == 0 or pd.isna(gross):
        return weights * np.nan
    return weights / gross


def _apply_groupwise_weights(
    values: pd.Series,
    keys: list[object],
    *,
    demeaned: bool,
    equal_weight: bool,
) -> pd.Series:
    """Apply the reviewed weight transformation once per date/group bucket."""

    if values.empty:
        return pd.Series(np.nan, index=values.index, name="factor", dtype=float)
    weights = values.astype(float).copy(deep=True)
    grouped = weights.groupby(list(keys), observed=False, sort=False)
    if equal_weight:
        if demeaned:
            weights = weights - grouped.transform("median")
        negative = weights < 0
        positive = weights > 0
        signed = pd.Series(np.where(weights.isna(), np.nan, 0.0), index=weights.index, dtype=float)
        if demeaned:
            neg_cnt = negative.astype(float).groupby(list(keys), observed=False, sort=False).transform("sum")
            pos_cnt = positive.astype(float).groupby(list(keys), observed=False, sort=False).transform("sum")
            signed = signed.mask(negative, -1.0 / neg_cnt).mask(positive, 1.0 / pos_cnt)
        else:
            signed = signed.mask(negative, -1.0).mask(positive, 1.0)
        weights = signed
    elif demeaned:
        weights = weights - grouped.transform("mean")
    gross = weights.abs().groupby(list(keys), observed=False, sort=False).transform("sum")
    result = weights / gross.where(gross > 0.0)
    result.name = "factor"
    return result


def factor_weights(
    factor_data: pd.DataFrame,
    demeaned: bool = True,
    group_adjust: bool = False,
    equal_weight: bool = False,
) -> pd.Series:
    """Build date-wise factor weights with optional group-neutral normalization."""

    copied = _copy_factor_data(factor_data)
    date_key = _date_key(copied)
    keys: list[object] = [date_key]
    if group_adjust:
        if "group" not in copied.columns:
            raise ValueError("factor_data must contain a 'group' column when group_adjust=True")
        keys.append(copied["group"])
    weights = _apply_groupwise_weights(
        copied["factor"],
        keys,
        demeaned=demeaned,
        equal_weight=equal_weight,
    )
    if group_adjust:
        weights = _apply_groupwise_weights(
            weights,
            [date_key],
            demeaned=False,
            equal_weight=False,
        )
    weights.name = "factor"
    return weights


def factor_returns(
    factor_data: pd.DataFrame,
    demeaned: bool = True,
    group_adjust: bool = False,
    equal_weight: bool = False,
    by_asset: bool = False,
    weights: pd.Series | None = None,
) -> pd.DataFrame:
    """Compute weighted forward returns, optionally retaining individual assets.

    The aggregate path deliberately uses pandas' default sum projection: an
    all-missing weighted period becomes ``0.0`` for the date, matching the
    pinned strict surface and keeping the enhanced kernel profile-free.
    """

    _validate_factor_data(factor_data)
    columns = _forward_columns(factor_data)
    if weights is None:
        copied = _copy_factor_data(factor_data)
        weights = factor_weights(
            copied,
            demeaned=demeaned,
            group_adjust=group_adjust,
            equal_weight=equal_weight,
        )
        base = copied.loc[:, columns]
    else:
        base = factor_data.loc[:, columns]
        if base.index.names != ["date", "asset"]:
            base = base.copy(deep=False)
            base.index = base.index.set_names(("date", "asset"))
    weighted = base.multiply(weights, axis=0)
    if by_asset:
        return weighted
    return weighted.groupby(level="date", observed=False, sort=True).sum()


def factor_alpha_beta(
    factor_data: pd.DataFrame,
    returns: pd.DataFrame | pd.Series | None = None,
    demeaned: bool = True,
    group_adjust: bool = False,
    equal_weight: bool = False,
) -> pd.DataFrame:
    """Estimate annualized intercept and market beta from factor returns.

    The enhanced kernel uses a small NumPy least-squares projection.  The
    strict facade separately verifies the optional statsmodels boundary before
    delegating here, so importing this module remains optional-dependency free.
    """

    copied = _copy_factor_data(factor_data)
    columns = _forward_columns(copied)
    if returns is None:
        returns_frame = factor_returns(
            copied,
            demeaned=demeaned,
            group_adjust=group_adjust,
            equal_weight=equal_weight,
        )
    elif isinstance(returns, pd.Series):
        if len(columns) != 1:
            raise ValueError("a Series returns input requires exactly one forward-return column")
        returns_frame = returns.copy(deep=True).to_frame(columns[0])
    elif isinstance(returns, pd.DataFrame):
        returns_frame = returns.copy(deep=True)
    else:
        raise TypeError("returns must be a pandas Series, DataFrame, or None")

    universe = copied.groupby(level="date", observed=False, sort=True)[list(columns)].mean()
    universe = universe.reindex(returns_frame.index)
    result: dict[object, list[float]] = {}
    for period in returns_frame.columns:
        if period not in universe.columns:
            raise ValueError(f"returns column {period!r} is not a forward-return column")
        market = universe[period].to_numpy(dtype=float, copy=False)
        portfolio = returns_frame[period].to_numpy(dtype=float, copy=False)
        valid = np.isfinite(market) & np.isfinite(portfolio)
        if valid.sum() < 2:
            result[period] = [np.nan, np.nan]
            continue
        design = np.column_stack((np.ones(valid.sum()), market[valid]))
        intercept, beta = np.linalg.lstsq(design, portfolio[valid], rcond=None)[0]
        try:
            period_delta = pd.Timedelta(period)
            annualization = pd.Timedelta("252D") / period_delta
            annual_alpha = (1.0 + intercept) ** annualization - 1.0
        except (TypeError, ValueError, ZeroDivisionError):
            annual_alpha = np.nan
        result[period] = [float(annual_alpha), float(beta)]
    return pd.DataFrame(result, index=pd.Index(["Ann. alpha", "beta"]))


def _turnover_from_presence(
    present: np.ndarray,
    index: pd.DatetimeIndex,
    quantile: Hashable,
    period: int,
) -> pd.Series:
    turnover_vals = np.full(len(index), np.nan, dtype=float)
    if len(index) > period:
        curr = present[period:]
        prev = present[:-period]
        curr_cnt = curr.sum(axis=1)
        new_cnt = (curr & ~prev).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            turnover_vals[period:] = np.where(curr_cnt > 0, new_cnt / curr_cnt, np.nan)
    return pd.Series(turnover_vals, index=index, name=quantile, dtype=float)


def quantile_turnover(quantile_factor: pd.Series, quantile: int, period: int = 1) -> pd.Series:
    """Return the fraction of names newly entering one quantile per date."""

    if not isinstance(quantile_factor, pd.Series):
        raise TypeError("quantile_factor must be a pandas Series")
    if not isinstance(quantile_factor.index, pd.MultiIndex) or quantile_factor.index.nlevels != 2:
        raise ValueError("quantile_factor must use a two-level (date, asset) MultiIndex")
    if isinstance(period, bool) or not isinstance(period, int) or period <= 0:
        raise ValueError("period must be a positive integer")
    q_mask = np.asarray(quantile_factor == quantile, dtype=bool)
    if not q_mask.any():
        return pd.Series([], dtype=float, name=quantile)
    multi_index = cast("pd.MultiIndex", quantile_factor.index)
    sel_dates_raw = pd.DatetimeIndex(multi_index.get_level_values(0)[q_mask])
    valid_mask = ~sel_dates_raw.isna()
    if not valid_mask.any():
        return pd.Series([], dtype=float, name=quantile)
    sel_assets_all = multi_index.get_level_values(1)[q_mask]
    if not valid_mask.all():
        sel_dates_raw = sel_dates_raw[valid_mask]
        asset_vals = sel_assets_all[valid_mask]
    else:
        asset_vals = sel_assets_all
    selected_dates = pd.DatetimeIndex(sel_dates_raw.unique(), name="date").sort_values()
    # ``groupby`` materializes scalar timestamps and loses the source level's
    # frequency.  When this quantile is represented on every source date, use
    # that public MultiIndex level directly, matching the pinned Series index
    # metadata for Day and BusinessDay calendars.
    source_dates = pd.DatetimeIndex(multi_index.levels[0], name="date")
    index = source_dates if selected_dates.equals(source_dates) else selected_dates

    row_dates = selected_dates.get_indexer(sel_dates_raw)
    asset_codes, uniques = pd.factorize(asset_vals, sort=False)
    present = np.zeros((len(index), len(uniques)), dtype=bool)
    present[row_dates, asset_codes] = True
    return _turnover_from_presence(present, index, quantile, period)


def _batch_positive_quantile_turnover_tables(
    quantile_factor: pd.Series,
    quantiles: tuple[Hashable, ...],
    lags: tuple[int, ...],
) -> dict[int, pd.DataFrame]:
    """Compute turnover DataFrames across all positive lags from one index scan."""

    if not quantiles:
        return {lag: pd.DataFrame() for lag in lags}
    multi_index = cast("pd.MultiIndex", quantile_factor.index)
    source_dates = pd.DatetimeIndex(multi_index.levels[0], name="date")
    d_codes = multi_index.codes[0]
    a_codes = multi_index.codes[1]
    if (
        not source_dates.is_monotonic_increasing
        or source_dates.hasnans
        or (len(d_codes) and (int(np.min(d_codes)) < 0 or int(np.min(a_codes)) < 0))
    ):
        return {
            lag: pd.DataFrame({q: quantile_turnover(quantile_factor, cast("int", q), period=lag) for q in quantiles})
            for lag in lags
        }

    n_dates = len(source_dates)
    n_assets = len(multi_index.levels[1])
    cols_by_lag: dict[int, dict[Hashable, pd.Series]] = {lag: {} for lag in lags}
    q_arr = quantile_factor._values
    for q in quantiles:
        q_mask = np.asarray(q_arr == q, dtype=bool)
        if not q_mask.any():
            empty_s = pd.Series([], dtype=float, name=q)
            for lag in lags:
                cols_by_lag[lag][q] = empty_s.copy()
            continue
        qd = d_codes[q_mask]
        qa = a_codes[q_mask]
        date_has_q = np.zeros(n_dates, dtype=bool)
        date_has_q[qd] = True
        if date_has_q.all():
            q_index = source_dates
            present = np.zeros((n_dates, n_assets), dtype=bool)
            present[qd, qa] = True
        else:
            active_d = np.flatnonzero(date_has_q)
            q_index = pd.DatetimeIndex(source_dates.take(active_d), name="date")
            remap = np.empty(n_dates, dtype=np.intp)
            remap[active_d] = np.arange(len(active_d), dtype=np.intp)
            present = np.zeros((len(active_d), n_assets), dtype=bool)
            present[remap[qd], qa] = True
        for lag in lags:
            cols_by_lag[lag][q] = _turnover_from_presence(present, q_index, q, lag)
    return {lag: pd.DataFrame(cols_by_lag[lag]) for lag in lags}


def _rowwise_lag_pearson(mat: np.ndarray, index: pd.Index, period: int) -> pd.Series:
    """Vectorized row-wise Pearson correlation between ``mat[period:]`` and ``mat[:-period]``."""

    n_rows = mat.shape[0]
    out = np.full(n_rows, np.nan, dtype=float)
    if n_rows > period and mat.shape[1] >= 2:
        x = mat[period:]
        y = mat[:-period]
        valid = np.isfinite(x) & np.isfinite(y)
        cnt = valid.sum(axis=1)
        xv = np.where(valid, x, 0.0)
        yv = np.where(valid, y, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            mx = xv.sum(axis=1) / cnt
            my = yv.sum(axis=1) / cnt
            dx = np.where(valid, x - mx[:, None], 0.0)
            dy = np.where(valid, y - my[:, None], 0.0)
            denom = np.sqrt((dx * dx).sum(axis=1) * (dy * dy).sum(axis=1))
            corr = np.where((cnt >= 2) & (denom > 0.0), (dx * dy).sum(axis=1) / denom, np.nan)
        out[period:] = np.where(np.isnan(corr), np.nan, np.clip(corr, -1.0, 1.0))
    return pd.Series(out, index=index, name=period, dtype=float)


def _ranks_by_asset_frame(factor_data: pd.DataFrame) -> pd.DataFrame:
    _validate_factor_data(factor_data)
    factor_s = factor_data["factor"].copy(deep=False)
    factor_s.index = factor_data.index.set_names(("date", "asset"))
    ranks = factor_s.groupby(level="date", observed=False, sort=True).rank()
    return ranks.unstack("asset")


def factor_rank_autocorrelation(factor_data: pd.DataFrame, period: int = 1) -> pd.Series:
    """Compute cross-sectional rank autocorrelation after a date-period shift."""

    if isinstance(period, bool) or not isinstance(period, int) or period <= 0:
        raise ValueError("period must be a positive integer")
    by_asset = _ranks_by_asset_frame(factor_data)
    return _rowwise_lag_pearson(by_asset.to_numpy(dtype=float, copy=False), by_asset.index, period)


def cumulative_returns(returns: pd.Series | pd.DataFrame | np.ndarray) -> pd.Series | pd.DataFrame | np.ndarray:
    """Compound simple returns from one, treating missing observations as zero.

    This is the local, profile-free equivalent of the pinned Alphalens
    ``empyrical.cum_returns(..., starting_value=1)`` boundary.  It must not
    use fincore's validation-wrapped metric dispatcher because legacy factor
    return streams intentionally allow missing observations.
    """

    if isinstance(returns, pd.Series):
        return (returns.copy(deep=True).fillna(0.0) + 1.0).cumprod()
    if isinstance(returns, pd.DataFrame):
        return (returns.copy(deep=True).fillna(0.0) + 1.0).cumprod()
    source = np.array(returns, copy=True)
    source[np.isnan(source)] = 0.0
    return cast("np.ndarray", np.cumprod(source + 1.0, axis=0))


def _mean_return_by_quantile_per_date(
    factor_data: pd.DataFrame,
    *,
    by_group: bool,
    demeaned: bool,
    group_adjust: bool,
) -> pd.DataFrame:
    """Build the canonical per-date mean/std/count table once for reuse."""
    _validate_factor_data(factor_data)
    if "factor_quantile" not in factor_data.columns:
        raise ValueError("factor_data must contain a 'factor_quantile' column")
    if by_group and "group" not in factor_data.columns:
        raise ValueError("factor_data must contain a 'group' column when by_group=True")
    if group_adjust:
        copied = _demean_forward_returns(factor_data, by_group=True)
    elif demeaned:
        copied = _demean_forward_returns(factor_data, by_group=False)
    else:
        copied = _copy_factor_data(factor_data)
    columns = _forward_columns(copied)
    groupers: list[object] = [copied["factor_quantile"], _date_key(copied)]
    if by_group:
        groupers.append(copied["group"])
    return copied.groupby(groupers, observed=False, sort=True)[list(columns)].agg(["mean", "std", "count"])


def _mean_return_by_quantile_per_date_views(
    per_date: pd.DataFrame,
    *,
    by_group: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Project both existing aggregate and per-date views from one exact table."""
    per_date_mean = per_date.xs("mean", axis=1, level=1)
    mean_by_date = cast("pd.DataFrame", per_date_mean)
    standard_error_by_date = cast(
        "pd.DataFrame",
        per_date.xs("std", axis=1, level=1) / np.sqrt(per_date.xs("count", axis=1, level=1)),
    )
    mean_returns, standard_error = _aggregate_mean_return_by_quantile(per_date_mean, by_group=by_group)
    return mean_returns, standard_error, mean_by_date, standard_error_by_date


def _aggregate_mean_return_by_quantile(
    per_date_mean: pd.DataFrame,
    *,
    by_group: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep the source two-stage aggregate over per-date means unchanged."""
    aggregate_keys: list[object] = [per_date_mean.index.get_level_values("factor_quantile")]
    if by_group:
        aggregate_keys.append(per_date_mean.index.get_level_values("group"))
    aggregate = per_date_mean.groupby(aggregate_keys, observed=False, sort=True).agg(["mean", "std", "count"])
    mean_returns = cast("pd.DataFrame", aggregate.xs("mean", axis=1, level=1))
    standard_error = cast(
        "pd.DataFrame",
        aggregate.xs("std", axis=1, level=1) / np.sqrt(aggregate.xs("count", axis=1, level=1)),
    )
    return mean_returns, standard_error


def _mean_return_by_quantile_views(
    factor_data: pd.DataFrame,
    *,
    by_group: bool,
    demeaned: bool,
    group_adjust: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute report aggregate and date views from one matching grouping."""
    per_date = _mean_return_by_quantile_per_date(
        factor_data,
        by_group=by_group,
        demeaned=demeaned,
        group_adjust=group_adjust,
    )
    return _mean_return_by_quantile_per_date_views(per_date, by_group=by_group)


def mean_return_by_quantile(
    factor_data: pd.DataFrame,
    by_date: bool = False,
    by_group: bool = False,
    demeaned: bool = True,
    group_adjust: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return mean forward returns and standard errors by factor quantile."""

    per_date = _mean_return_by_quantile_per_date(
        factor_data,
        by_group=by_group,
        demeaned=demeaned,
        group_adjust=group_adjust,
    )
    if by_date:
        per_date_mean = per_date.xs("mean", axis=1, level=1)
        mean_returns = cast("pd.DataFrame", per_date_mean)
        standard_error = cast(
            "pd.DataFrame",
            per_date.xs("std", axis=1, level=1) / np.sqrt(per_date.xs("count", axis=1, level=1)),
        )
        return mean_returns, standard_error
    per_date_mean = per_date.xs("mean", axis=1, level=1)
    return _aggregate_mean_return_by_quantile(per_date_mean, by_group=by_group)


def compute_mean_returns_spread(
    mean_returns: pd.DataFrame,
    upper_quant: int,
    lower_quant: int,
    std_err: pd.DataFrame | None = None,
) -> tuple[pd.Series | pd.DataFrame, pd.Series | pd.DataFrame | None]:
    """Compute the upper-minus-lower quantile mean-return spread and error."""

    if not isinstance(mean_returns, pd.DataFrame):
        raise TypeError("mean_returns must be a pandas DataFrame")

    def _quantile_slice(frame: pd.DataFrame, quantile: int) -> pd.Series | pd.DataFrame:
        if isinstance(frame.index, pd.MultiIndex):
            if "factor_quantile" not in frame.index.names:
                raise ValueError("a MultiIndex mean_returns input must contain a 'factor_quantile' level")
            return frame.xs(quantile, level="factor_quantile")
        if frame.index.name != "factor_quantile":
            raise ValueError("mean_returns must use a 'factor_quantile' index")
        return frame.loc[quantile]

    difference = _quantile_slice(mean_returns, upper_quant) - _quantile_slice(mean_returns, lower_quant)
    if std_err is None:
        return difference, None
    if not isinstance(std_err, pd.DataFrame):
        raise TypeError("std_err must be a pandas DataFrame or None")
    upper_error = _quantile_slice(std_err, upper_quant)
    lower_error = _quantile_slice(std_err, lower_quant)
    return difference, cast("pd.Series | pd.DataFrame", (upper_error**2 + lower_error**2) ** 0.5)


def _event_factor_copy(factor: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Validate/copy an event factor object carrying a two-level date/asset index."""

    if not isinstance(factor, (pd.Series, pd.DataFrame)):
        raise TypeError("factor must be a pandas Series or DataFrame")
    if not isinstance(factor.index, pd.MultiIndex) or factor.index.nlevels != 2:
        raise ValueError("factor must use a two-level (date, asset) MultiIndex")
    copied = factor.copy(deep=True)
    copied.index = copied.index.set_names(("date", "asset"))
    return copied


def _event_assets_at(factor: pd.Series | pd.DataFrame, timestamp: object) -> pd.Index:
    """Get the asset universe for one timestamp without ``.loc`` shape assumptions."""

    dates = factor.index.get_level_values("date")
    assets = factor.index.get_level_values("asset")
    return cast("pd.Index", pd.Index(assets[dates == timestamp]).unique())


def _common_start_returns(
    factor: pd.Series | pd.DataFrame,
    returns: pd.DataFrame,
    before: int,
    after: int,
    cumulative: bool = False,
    mean_by_date: bool = False,
    demean_by: pd.Series | pd.DataFrame | None = None,
    _allow_legacy_event_windows: bool = False,
) -> pd.DataFrame:
    """Internal event-window implementation with an opt-in legacy grammar."""

    if _allow_legacy_event_windows:
        try:
            before = operator.index(before)
            after = operator.index(after)
        except TypeError as error:
            raise ValueError("before and after must be non-negative integers") from error
    elif (
        isinstance(before, bool)
        or isinstance(after, bool)
        or not isinstance(before, int)
        or not isinstance(after, int)
        or before < 0
        or after < 0
    ):
        raise ValueError("before and after must be non-negative integers")
    factor_copy = _event_factor_copy(factor)
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("returns must be a pandas DataFrame")
    returns_copy = returns.copy(deep=True)
    returns_copy.index = pd.DatetimeIndex(returns_copy.index, name="date")
    if returns_copy.index.has_duplicates:
        raise ValueError("returns index must be unique")
    if not cumulative:
        returns_copy = pd.DataFrame(
            {column: cumulative_returns(returns_copy[column]) for column in returns_copy.columns},
            index=returns_copy.index,
        )
    demean_copy = _event_factor_copy(demean_by) if demean_by is not None else None
    windows: list[pd.Series | pd.DataFrame] = []
    for timestamp, group in factor_copy.groupby(level="date", observed=False, sort=True):
        try:
            day_zero = returns_copy.index.get_loc(timestamp)
        except KeyError:
            continue
        if not isinstance(day_zero, (int, np.integer)):
            raise ValueError("returns index must map each factor date to one row")
        start = max(int(day_zero) - before, 0)
        stop = min(int(day_zero) + after + 1, len(returns_copy.index))
        event_assets = pd.Index(group.index.get_level_values("asset")).unique()
        demean_assets = _event_assets_at(demean_copy, timestamp) if demean_copy is not None else pd.Index([])
        all_assets = event_assets.append(demean_assets.difference(event_assets))
        missing = all_assets.difference(returns_copy.columns)
        if not missing.empty:
            raise ValueError(f"returns do not contain factor assets: {list(missing)!r}")
        window = returns_copy.iloc[start:stop].loc[:, all_assets].copy()
        window.index = pd.RangeIndex(start - int(day_zero), stop - int(day_zero))
        if demean_copy is not None:
            if demean_assets.empty:
                raise ValueError("demean_by has no assets at a factor event date")
            mean = window.loc[:, demean_assets].mean(axis=1)
            window = window.loc[:, event_assets].sub(mean, axis=0)
        else:
            window = window.loc[:, event_assets]
        windows.append(window.mean(axis=1) if mean_by_date else window)
    if not windows:
        return pd.DataFrame(index=pd.RangeIndex(-before, after + 1))
    # Older pandas sorted the union of unequal event windows during concat.
    # Make that source-visible integer-offset order explicit under pandas 3.
    return pd.concat(windows, axis=1).sort_index()


def common_start_returns(
    factor: pd.Series | pd.DataFrame,
    returns: pd.DataFrame,
    before: int,
    after: int,
    cumulative: bool = False,
    mean_by_date: bool = False,
    demean_by: pd.Series | pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Align return windows around each factor date on a shared integer offset index."""

    return _common_start_returns(
        factor,
        returns,
        before,
        after,
        cumulative=cumulative,
        mean_by_date=mean_by_date,
        demean_by=demean_by,
    )


def _average_event_window(
    event_factor: pd.Series,
    returns: pd.DataFrame,
    before: int,
    after: int,
    demean_by: pd.Series | None,
    *,
    _allow_legacy_event_windows: bool = False,
) -> pd.DataFrame:
    """Return the event-window mean/std pair for one quantile/group slice."""

    aligned = _common_start_returns(
        event_factor,
        returns,
        before,
        after,
        cumulative=True,
        mean_by_date=True,
        demean_by=demean_by,
        _allow_legacy_event_windows=_allow_legacy_event_windows,
    )
    aligned = aligned.replace([np.inf, -np.inf], np.nan)
    return pd.DataFrame({"mean": aligned.mean(axis=1), "std": aligned.std(axis=1)}).T


def _average_cumulative_return_by_quantile(
    factor_data: pd.DataFrame,
    returns: pd.DataFrame,
    periods_before: int = 10,
    periods_after: int = 15,
    demeaned: bool = True,
    group_adjust: bool = False,
    by_group: bool = False,
    _allow_legacy_event_windows: bool = False,
) -> pd.DataFrame:
    """Average cumulative event returns for each factor quantile (and group)."""

    if _allow_legacy_event_windows:
        try:
            periods_before = operator.index(periods_before)
            periods_after = operator.index(periods_after)
        except TypeError as error:
            raise ValueError("before and after must be non-negative integers") from error
    elif (
        isinstance(periods_before, bool)
        or isinstance(periods_after, bool)
        or not isinstance(periods_before, int)
        or not isinstance(periods_after, int)
        or periods_before < 0
        or periods_after < 0
    ):
        raise ValueError("before and after must be non-negative integers")
    data = _event_factor_copy(factor_data)
    if not isinstance(data, pd.DataFrame) or "factor_quantile" not in data.columns:
        raise ValueError("factor_data must contain a 'factor_quantile' column")
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("returns must be a pandas DataFrame")
    if (group_adjust or by_group) and "group" not in data.columns:
        raise ValueError("factor_data must contain a 'group' column for group analytics")
    quantiles = sorted(data["factor_quantile"].dropna().unique())

    def _demean_source(group_data: pd.DataFrame) -> pd.Series | None:
        if group_adjust:
            return group_data["factor_quantile"]
        if demeaned:
            return data["factor_quantile"]
        return None

    if by_group:
        group_rows: list[pd.Series] = []
        group_row_index: list[tuple[object, str, object]] = []
        for group, group_data in data.groupby("group", observed=False, sort=True):
            for quantile in sorted(group_data["factor_quantile"].dropna().unique()):
                event = _average_event_window(
                    group_data.loc[group_data["factor_quantile"] == quantile, "factor_quantile"],
                    returns,
                    periods_before,
                    periods_after,
                    _demean_source(group_data),
                    _allow_legacy_event_windows=_allow_legacy_event_windows,
                )
                for statistic in ("mean", "std"):
                    group_rows.append(cast("pd.Series", event.loc[statistic]))
                    group_row_index.append((cast("object", quantile), statistic, cast("object", group)))
        index = pd.MultiIndex.from_tuples(group_row_index, names=("factor_quantile", None, "group"))
        return pd.DataFrame(group_rows, index=index)

    rows: list[pd.Series] = []
    row_index: list[tuple[object, str]] = []
    for quantile in quantiles:
        event_factor = data.loc[data["factor_quantile"] == quantile, "factor_quantile"]
        if group_adjust:
            group_events: list[pd.DataFrame] = []
            for _, group_data in data.groupby("group", observed=False, sort=True):
                selected = group_data.loc[group_data["factor_quantile"] == quantile, "factor_quantile"]
                if not selected.empty:
                    group_events.append(
                        _common_start_returns(
                            selected,
                            returns,
                            periods_before,
                            periods_after,
                            cumulative=True,
                            mean_by_date=True,
                            demean_by=group_data["factor_quantile"],
                            _allow_legacy_event_windows=_allow_legacy_event_windows,
                        )
                    )
            aligned = pd.concat(group_events, axis=1) if group_events else pd.DataFrame()
            event = pd.DataFrame({"mean": aligned.mean(axis=1), "std": aligned.std(axis=1)}).T
        else:
            event = _average_event_window(
                event_factor,
                returns,
                periods_before,
                periods_after,
                data["factor_quantile"] if demeaned else None,
                _allow_legacy_event_windows=_allow_legacy_event_windows,
            )
        for statistic in ("mean", "std"):
            rows.append(cast("pd.Series", event.loc[statistic]))
            row_index.append((cast("object", quantile), statistic))
    index = pd.MultiIndex.from_tuples(row_index, names=("factor_quantile", None))
    return pd.DataFrame(rows, index=index)


def average_cumulative_return_by_quantile(
    factor_data: pd.DataFrame,
    returns: pd.DataFrame,
    periods_before: int = 10,
    periods_after: int = 15,
    demeaned: bool = True,
    group_adjust: bool = False,
    by_group: bool = False,
) -> pd.DataFrame:
    """Average cumulative event returns for each factor quantile (and group)."""

    return _average_cumulative_return_by_quantile(
        factor_data,
        returns,
        periods_before=periods_before,
        periods_after=periods_after,
        demeaned=demeaned,
        group_adjust=group_adjust,
        by_group=by_group,
    )


__all__ = [
    "average_cumulative_return_by_quantile",
    "common_start_returns",
    "compute_mean_returns_spread",
    "cumulative_returns",
    "factor_alpha_beta",
    "factor_information_coefficient",
    "factor_rank_autocorrelation",
    "factor_returns",
    "factor_weights",
    "mean_information_coefficient",
    "mean_return_by_quantile",
    "quantile_turnover",
]
