"""Iteration 52 PERF52-08 snapshot_pandas fastpath and by_group assembly parity tests."""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest

from fincore.factor_analysis import analysis, data, models


def _sample_clean_factor_data(*, categorical_group: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(5208)
    dates = pd.bdate_range("2024-01-02", periods=15, tz="UTC")
    assets = tuple(f"EQ{i:02d}" for i in range(18))
    idx = pd.MultiIndex.from_product((dates, assets), names=("date", "asset"))
    factor = pd.Series(rng.normal(size=len(idx)), index=idx, name="factor")
    returns = pd.DataFrame(
        {
            "1D": rng.normal(scale=0.015, size=len(idx)),
            "5D": rng.normal(scale=0.030, size=len(idx)),
        },
        index=idx,
    )
    groups_map = {a: ("G0" if i < 6 else "G1" if i < 12 else "G2") for i, a in enumerate(assets)}
    prepared = data.prepare_factor_data_from_forward_returns(
        factor,
        returns,
        groupby=groups_map,
        quantiles=3,
        max_loss=1.0,
    )
    df = prepared.data.copy(deep=True)
    # Remove one group on a single date to exercise sparse group-date alignment
    drop_mask = (df.index.get_level_values("date") == dates[3]) & (df["group"] == "G2")
    df = df.loc[~drop_mask].copy(deep=True)
    if categorical_group:
        df["group"] = pd.Categorical(df["group"], categories=["G0", "G1", "G2", "UNOBSERVED"])
    return df


def test_snapshot_pandas_fastpath_skips_pickle_for_numeric_tables_and_falls_back_for_objects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = _sample_clean_factor_data()
    pickle_calls = 0
    real_dumps = pickle.dumps

    def spy_dumps(obj: object, *args: object, **kwargs: object) -> bytes:
        nonlocal pickle_calls
        pickle_calls += 1
        return real_dumps(obj, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pickle, "dumps", spy_dumps)
    snap = models.snapshot_pandas(df)
    assert pickle_calls == 0
    assert snap is not df
    snap.iloc[0, 0] = 99999.0
    assert df.iloc[0, 0] != 99999.0

    # Object-dtype cells must still route through pickle deep-copy and reject unpickleable cells
    mutable_cell = [1, 2, 3]
    obj_df = pd.DataFrame({"cell": pd.Series([mutable_cell], dtype=object)})
    obj_snap = models.snapshot_pandas(obj_df)
    assert pickle_calls == 1
    obj_snap.iloc[0, 0].append(4)
    assert mutable_cell == [1, 2, 3]

    unpickleable_df = pd.DataFrame({"bad": pd.Series([lambda x: x], dtype=object)})
    with pytest.raises(TypeError, match="pickleable"):
        models.snapshot_pandas(unpickleable_df)


@pytest.mark.parametrize("categorical_group", (False, True))
@pytest.mark.parametrize("group_neutral", (False, True))
def test_analyze_factor_by_group_fingerprint_matches_legacy_pickle_and_unshared_ic(
    categorical_group: bool,
    group_neutral: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = _sample_clean_factor_data(categorical_group=categorical_group)
    fast_model = analysis.analyze_factor(
        df,
        by_group=True,
        group_neutral=group_neutral,
        periods=("1D", "5D"),
        turnover_periods=(1, 2),
        include_portfolio_inputs=False,
    )

    # Compare against forced pickle snapshot_pandas and unshared _group_analysis
    monkeypatch.setattr(models, "_can_fast_copy_pandas", lambda _v: False)
    orig_group_analysis = analysis._group_analysis

    def unshared_group_analysis(factor_data, group, **kwargs):
        kwargs.pop("group_data", None)
        kwargs.pop("precomputed_ic", None)
        return orig_group_analysis(factor_data, group, **kwargs)

    monkeypatch.setattr(analysis, "_group_analysis", unshared_group_analysis)
    ref_model = analysis.analyze_factor(
        df,
        by_group=True,
        group_neutral=group_neutral,
        periods=("1D", "5D"),
        turnover_periods=(1, 2),
        include_portfolio_inputs=False,
    )

    assert fast_model.result_fingerprint == ref_model.result_fingerprint
    for grp in fast_model.grouped_results:
        pd.testing.assert_frame_equal(
            fast_model.grouped_results[grp].information_coefficient,
            ref_model.grouped_results[grp].information_coefficient,
            check_exact=True,
        )
        pd.testing.assert_frame_equal(
            fast_model.grouped_results[grp].factor_returns,
            ref_model.grouped_results[grp].factor_returns,
            check_exact=True,
        )
