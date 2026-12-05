"""Focused contracts for the public research-evaluation entry point."""

from __future__ import annotations

import io
import json
import sys

import numpy as np
import pandas as pd
import pytest

from fincore.factor_analysis import research

ASSETS = tuple(f"A{index:02d}" for index in range(12))
DATES = pd.bdate_range("2024-01-02", periods=8, tz="UTC")


def _panel_values(n_dates: int = 8, n_assets: int = 12) -> np.ndarray:
    assets = np.linspace(-0.05, 0.05, n_assets)
    sessions = np.linspace(-0.01, 0.01, n_dates)
    return assets[None, :] + sessions[:, None]


def _panel(n_dates: int = 8, n_assets: int = 12) -> dict[str, object]:
    dates = pd.bdate_range("2024-01-02", periods=n_dates, tz="UTC")
    assets = tuple(f"A{index:02d}" for index in range(n_assets))
    grid = pd.bdate_range(dates[0], periods=n_dates + 2, tz="UTC")
    values = _panel_values(n_dates, n_assets)
    opens = pd.DataFrame(index=grid, columns=list(assets), dtype=float)
    for position, asset in enumerate(assets):
        path = np.empty(len(grid), dtype=float)
        path[0] = 100.0
        path[1] = 100.0
        for session in range(n_dates):
            path[session + 2] = path[session + 1] * (1.0 + values[session, position])
        opens[asset] = path
    closes = opens * 0.97
    index = pd.MultiIndex.from_product((dates, assets), names=("time", "asset"))
    return {
        "dates": dates,
        "assets": assets,
        "grid": grid,
        "grid_frame": pd.DataFrame({"open_time": grid}, index=grid),
        "open": opens,
        "close": closes,
        "index": index,
        "values": values,
    }


def _factor(panel: dict[str, object], name: str = "momentum", direction: int = 1) -> pd.DataFrame:
    values = np.asarray(panel["values"], dtype=float) * float(direction)
    series = pd.Series(values.reshape(-1), index=panel["index"], name=name)
    return series.to_frame()


def _spec(panel: dict[str, object], **overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "targets": panel["assets"],
        "start": panel["dates"][0],
        "end": panel["dates"][-1],
        "periods": (1,),
        "preprocess": "none",
        "min_assets": 10,
        "quantiles": 5,
        "stability_lags": (1,),
    }
    values.update(overrides)
    return values


def _inputs(
    panel: dict[str, object],
    spec: dict[str, object],
    *,
    universe: pd.DataFrame | None = None,
    prices: dict[str, pd.DataFrame] | None = None,
    precomputed_returns: pd.DataFrame | None = None,
    groups: dict[object, object] | None = None,
) -> dict[str, object]:
    return {
        "grid": panel["grid_frame"],
        "prices": prices if prices is not None else {"open": panel["open"], "close": panel["close"]},
        "universe": universe,
        "groups": groups,
        "precomputed_returns": precomputed_returns,
        "spec": spec,
    }


def _legacy_long_table_oracle(
    factors: pd.DataFrame,
    precomputed_returns: pd.DataFrame,
    groups: dict[object, object],
    labels: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reproduce the pre-G2b per-block DataFrame plus concat assembly."""

    panel = factors.sort_index()
    panel_index = panel.index
    row_times = pd.DatetimeIndex(panel_index.get_level_values("time"))
    row_assets = pd.Index(panel_index.get_level_values("asset"))
    label_parts = []
    for label in labels:
        label_values = precomputed_returns[label].reindex(panel_index).to_numpy(dtype=float)
        label_parts.append(
            pd.DataFrame({"time": row_times, "asset": row_assets, "period": label, "value": label_values})
        )

    signal_parts = []
    for name in panel.columns:
        adjusted = panel[name].to_numpy(dtype=float) * 1.0
        signal_parts.append(
            pd.DataFrame(
                {
                    "time": row_times,
                    "asset": row_assets,
                    "factor": name,
                    "direction": 1,
                    "value": adjusted,
                    "processed_value": adjusted.copy(),
                    "preprocess": "none",
                    "group": pd.Series(
                        np.array([groups[asset] for asset in row_assets], dtype=object),
                        dtype=object,
                    ),
                }
            )
        )

    return (
        pd.concat(label_parts, ignore_index=True),
        pd.concat(signal_parts, ignore_index=True),
    )


def _mean_ic(result: research.ResearchEvaluationResult, factor: str = "momentum") -> float:
    rows = result.ic_summary[result.ic_summary["factor"] == factor]
    return float(rows["mean_ic"].iloc[0])


def test_capabilities_expose_the_required_contract() -> None:
    capabilities = research.research_capabilities()

    assert capabilities["api_version"] == "1.0"
    assert capabilities["result_schema_version"] == 1
    assert capabilities["evaluation_config_schema_version"] == 1
    assert capabilities["python_min"] == "3.11"
    assert capabilities["entrypoint"] == "fincore.factor_analysis.research.evaluate_factor_research"
    assert capabilities["spec"] == "fincore.factor_analysis.research.ResearchEvaluationSpec"
    assert capabilities["normalizer"] == "fincore.factor_analysis.research.normalize_research_evaluation_spec"
    assert capabilities["labels"] == ("close_to_close", "next_open_to_open", "precomputed")
    assert capabilities["preprocess"] == ("cross_section_rank", "cross_section_zscore", "none")
    assert capabilities["metrics"] == (
        "pearson_ic",
        "spearman_ic",
        "icir",
        "quantile_returns",
        "spread",
        "rank_autocorrelation",
        "quantile_turnover",
        "factor_correlation",
        "paired_comparison",
    )
    assert capabilities["result_tables"] == (
        "signals",
        "labels",
        "ic",
        "ic_summary",
        "quantile_returns",
        "turnover",
        "spreads",
        "stability",
        "correlation",
        "comparisons",
        "coverage",
        "diagnostics",
    )
    assert capabilities["export_formats"] == ("json", "csv")
    assert isinstance(capabilities["charts_supported"], bool)


def test_normalize_spec_applies_documented_defaults() -> None:
    spec = research.normalize_research_evaluation_spec(
        {"targets": ["AAA", "BBB"], "start": "2024-01-02", "end": "2024-03-01"}
    )

    assert isinstance(spec, research.ResearchEvaluationSpec)
    assert spec.targets == ("AAA", "BBB")
    assert spec.start == pd.Timestamp("2024-01-02", tz="UTC")
    assert spec.end == pd.Timestamp("2024-03-01", tz="UTC")
    assert spec.snapshot_id == "unspecified"
    assert spec.price_basis == "unspecified"
    assert spec.calendar_id == "unspecified"
    assert spec.frequency == "unspecified"
    assert spec.source_timezone == "UTC"
    assert spec.feed_time_kind == "close_time"
    assert spec.periods == (1, 5, 20)
    assert spec.label == "next_open_to_open"
    assert spec.precomputed_entry == "next_open"
    assert spec.quantiles == 5
    assert spec.min_assets == 10
    assert spec.min_quantile_assets == 1
    assert spec.preprocess == "cross_section_rank"
    assert spec.max_loss == 1.0
    assert spec.stability_lags == (1, 5, 20)
    assert dict(spec.direction_overrides) == {}
    assert dict(spec.combinations) == {}
    assert dict(spec.comparisons) == {}
    assert dict(spec.segments) == {}


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"label": "forward_return"}, "unsupported_label"),
        ({"preprocess": "winsorize"}, "unsupported_preprocess"),
        ({"targets": ()}, "spec_field_empty"),
        ({"targets": ("AAA", "AAA")}, "spec_field_duplicate"),
        ({"start": "2024-04-01"}, "spec_window"),
        ({"unexpected": 1}, "unknown_spec_field"),
        ({"direction_overrides": {"momentum": 0}}, "spec_field_value"),
        ({"periods": (1, 1)}, "spec_field_duplicate"),
    ],
)
def test_normalize_spec_rejects_invalid_values(overrides: dict[str, object], code: str) -> None:
    payload: dict[str, object] = {
        "targets": ("AAA", "BBB"),
        "start": "2024-01-02",
        "end": "2024-03-01",
    }
    payload.update(overrides)

    with pytest.raises(research.ConfigError) as excinfo:
        research.normalize_research_evaluation_spec(payload)

    assert excinfo.value.code == code
    assert excinfo.value.report is not None


def test_forward_return_labels_match_hand_computed_values() -> None:
    dates = pd.bdate_range("2024-01-02", periods=4, tz="UTC")
    grid = pd.DataFrame({"open_time": dates}, index=dates)
    opens = pd.DataFrame({"X": [100.0, 100.0, 110.0, 121.0]}, index=dates)
    closes = pd.DataFrame({"X": [10.0, 11.0, 12.1, 13.31]}, index=dates)
    index = pd.MultiIndex.from_product((dates, ["X"]), names=("time", "asset"))
    factors = pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0]}, index=index)

    def labels_for(label: str) -> dict[tuple[pd.Timestamp, str], float]:
        result = research.evaluate_factor_research(
            factors,
            grid=grid,
            prices={"open": opens, "close": closes},
            universe=None,
            groups=None,
            precomputed_returns=None,
            spec={
                "targets": ("X",),
                "start": dates[0],
                "end": dates[-1],
                "periods": (1, 2),
                "label": label,
                "preprocess": "none",
                "quantiles": 2,
                "min_assets": 1,
                "min_quantile_assets": 1,
                "stability_lags": (),
            },
        )
        rows = result.labels.set_index(["time", "period"])["value"]
        return {(time, period): float(value) for (time, period), value in rows.items()}

    next_open = labels_for("next_open_to_open")
    close_to_close = labels_for("close_to_close")

    # h=1 enters at the next open: t0 uses open[2]/open[1]-1.
    assert next_open[(dates[0], "1D")] == pytest.approx(0.10)
    assert next_open[(dates[0], "2D")] == pytest.approx(0.21)
    assert next_open[(dates[1], "1D")] == pytest.approx(0.10)
    assert np.isnan(next_open[(dates[1], "2D")])
    # h=2 closes at t+2: t0 = 110/100-1 and t1 = 121/110-1.
    assert close_to_close[(dates[0], "1D")] == pytest.approx(0.10)
    assert close_to_close[(dates[2], "1D")] == pytest.approx(0.10)
    assert close_to_close[(dates[1], "2D")] == pytest.approx(0.21)
    assert np.isnan(close_to_close[(dates[3], "1D")])


def test_perfect_predictor_scores_unit_ic_with_monotone_quantiles() -> None:
    panel = _panel()
    result = research.evaluate_factor_research(_factor(panel), **_inputs(panel, _spec(panel)))

    assert result.status == "OK"
    assert np.allclose(result.ic["ic"].to_numpy(dtype=float), 1.0, atol=1e-9)
    assert np.allclose(result.ic["rank_ic"].to_numpy(dtype=float), 1.0, atol=1e-9)
    assert (result.ic["n_assets"] == 12).all()
    assert float(result.ic_summary["mean_ic"].iloc[0]) == pytest.approx(1.0, abs=1e-9)
    assert int(result.ic_summary["n_dates"].iloc[0]) == 8
    assert float(result.stability["mean_rank_autocorrelation"].iloc[0]) == pytest.approx(1.0, abs=1e-9)

    coverage = result.coverage.iloc[0]
    assert coverage["factor"] == "momentum"
    assert coverage["kind"] == "factor"
    assert int(coverage["input_cells"]) == 8 * 12
    assert int(coverage["finite_cells"]) == 8 * 12
    assert int(coverage["label_cells"]) == 8 * 12
    assert int(coverage["evaluable_cells"]) == 8 * 12
    assert coverage["status"] == "OK"

    assert (result.spreads["spread"] > 0.0).all()
    profile = result.quantile_returns.groupby("quantile", observed=False)["mean_return"].mean()
    assert profile.index.is_monotonic_increasing
    assert profile.is_monotonic_increasing
    assert float(profile.iloc[-1] - profile.iloc[0]) == pytest.approx(float(result.spreads["spread"].mean()), abs=1e-9)


def test_negative_direction_flips_the_information_coefficient() -> None:
    panel = _panel()
    factors = _factor(panel)
    factors.attrs["factor_directions"] = {"momentum": -1}

    result = research.evaluate_factor_research(factors, **_inputs(panel, _spec(panel)))

    assert _mean_ic(result) == pytest.approx(-1.0, abs=1e-9)
    assert set(result.signals["direction"]) == {-1}
    assert result.signals["value"].to_numpy(dtype=float) == pytest.approx(
        -np.asarray(panel["values"], dtype=float).reshape(-1)
    )


def test_direction_override_takes_precedence() -> None:
    panel = _panel()
    factors = _factor(panel)
    factors.attrs["factor_directions"] = {"momentum": -1}
    spec = _spec(panel, direction_overrides={"momentum": 1})

    result = research.evaluate_factor_research(factors, **_inputs(panel, spec))

    assert _mean_ic(result) == pytest.approx(1.0, abs=1e-9)
    assert set(result.signals["direction"]) == {1}


def test_universe_false_rows_are_excluded_from_ic_and_counts() -> None:
    panel = _panel()
    universe = pd.DataFrame(True, index=panel["dates"], columns=list(panel["assets"]))
    universe[["A00", "A01"]] = False

    result = research.evaluate_factor_research(_factor(panel), **_inputs(panel, _spec(panel), universe=universe))

    assert result.status == "OK"
    assert (result.ic["n_assets"] == 10).all()
    assert _mean_ic(result) == pytest.approx(1.0, abs=1e-9)
    coverage = result.coverage.iloc[0]
    assert int(coverage["input_cells"]) == 8 * 10
    assert int(coverage["finite_cells"]) == 8 * 10
    assert int(coverage["evaluable_cells"]) == 8 * 10
    assert len(result.signals) == 8 * 10


def test_all_nan_factor_is_unevaluable_with_diagnostics_not_an_exception() -> None:
    panel = _panel()
    factors = pd.DataFrame(
        {"broken": np.nan},
        index=panel["index"],
    )

    result = research.evaluate_factor_research(factors, **_inputs(panel, _spec(panel)))

    assert result.status == "UNEVALUABLE"
    assert result.ic.empty
    assert int(result.ic_summary["n_dates"].iloc[0]) == 0
    assert np.isnan(float(result.ic_summary["mean_ic"].iloc[0]))
    assert result.coverage["status"].tolist() == ["UNEVALUABLE"]
    assert int(result.coverage["finite_cells"].iloc[0]) == 0
    assert "no_finite_factor" in set(result.diagnostics["code"])


def test_mixed_factors_report_partial_status() -> None:
    panel = _panel()
    good = _factor(panel)
    broken = pd.DataFrame({"broken": np.nan}, index=panel["index"])
    factors = pd.concat([good, broken], axis=1)

    result = research.evaluate_factor_research(factors, **_inputs(panel, _spec(panel)))

    assert result.status == "PARTIAL"
    assert dict(zip(result.coverage["factor"], result.coverage["status"], strict=True)) == {
        "momentum": "OK",
        "broken": "UNEVALUABLE",
    }


def test_rejects_duplicate_keys_and_non_utc_indexes() -> None:
    panel = _panel()
    factors = _factor(panel)
    duplicated = pd.concat([factors, factors.iloc[[0]]])
    with pytest.raises(research.DataQualityError) as excinfo:
        research.evaluate_factor_research(duplicated, **_inputs(panel, _spec(panel)))
    assert excinfo.value.code == "factors_duplicate_keys"

    naive = factors.copy()
    naive.index = pd.MultiIndex.from_arrays(
        (pd.DatetimeIndex(naive.index.get_level_values(0)).tz_localize(None), naive.index.get_level_values(1)),
        names=("time", "asset"),
    )
    with pytest.raises(research.DataQualityError) as excinfo:
        research.evaluate_factor_research(naive, **_inputs(panel, _spec(panel)))
    assert excinfo.value.code == "factors_timezone"


def test_validate_factors_accepts_repeated_assets() -> None:
    dates = pd.date_range("2024-01-02", periods=4, tz="UTC")
    index = pd.MultiIndex.from_arrays(
        (dates, ("B", "A", "B", "A")),
        names=("time", "asset"),
    )
    factors = pd.DataFrame({"momentum": (1.0, 2.0, 3.0, 4.0)}, index=index)
    spec = research.normalize_research_evaluation_spec({"targets": ("A", "B"), "start": dates[0], "end": dates[-1]})

    validated = research._validate_factors(factors, spec)

    assert validated.index.get_level_values("asset").tolist() == ["B", "A", "B", "A"]


def test_validate_factors_ignores_unused_multiindex_levels() -> None:
    dates = pd.date_range("2024-01-02", periods=3, tz="UTC")
    index = pd.MultiIndex(
        levels=[dates, pd.Index(("A", "B", "UNUSED"))],
        codes=[[0, 1, 2], [0, 1, 0]],
        names=("time", "asset"),
    )
    factors = pd.DataFrame({"momentum": (1.0, 2.0, 3.0)}, index=index)
    spec = research.normalize_research_evaluation_spec(
        {"targets": ("A", "UNUSED"), "start": dates[0], "end": dates[-1]}
    )

    with pytest.raises(research.DatasetError) as excinfo:
        research._validate_factors(factors, spec)

    assert excinfo.value.code == "factors_missing_targets"
    assert excinfo.value.report == {"missing": ["UNUSED"]}


def test_validate_factors_preserves_missing_target_order() -> None:
    dates = pd.date_range("2024-01-02", periods=2, tz="UTC")
    index = pd.MultiIndex.from_arrays(
        (dates, ("B", "A")),
        names=("time", "asset"),
    )
    factors = pd.DataFrame({"momentum": (1.0, 2.0)}, index=index)
    spec = research.normalize_research_evaluation_spec(
        {
            "targets": ("MISSING_Z", "B", "MISSING_A", "A"),
            "start": dates[0],
            "end": dates[-1],
        }
    )

    with pytest.raises(research.DatasetError) as excinfo:
        research._validate_factors(factors, spec)

    assert excinfo.value.code == "factors_missing_targets"
    assert excinfo.value.report == {"missing": ["MISSING_Z", "MISSING_A"]}


def test_rejects_missing_prices_and_missing_targets() -> None:
    panel = _panel()
    factors = _factor(panel)
    absent_prices = _inputs(panel, _spec(panel))
    absent_prices["prices"] = None
    with pytest.raises(research.ConfigError) as excinfo:
        research.evaluate_factor_research(factors, **absent_prices)
    assert excinfo.value.code == "missing_prices"

    with pytest.raises(research.DatasetError) as excinfo:
        research.evaluate_factor_research(
            factors,
            **_inputs(panel, _spec(panel, targets=(*panel["assets"], "MISSING"))),
        )
    assert excinfo.value.code == "factors_missing_targets"


def test_precomputed_returns_are_used_only_when_selected() -> None:
    panel = _panel()
    precomputed = pd.DataFrame(
        {"1D": np.asarray(panel["values"], dtype=float).reshape(-1)},
        index=panel["index"],
    )

    result = research.evaluate_factor_research(
        _factor(panel),
        **_inputs(panel, _spec(panel, label="precomputed"), prices=None, precomputed_returns=precomputed),
    )

    assert result.status == "OK"
    assert result.manifest["label_mode"] == "precomputed"
    assert _mean_ic(result) == pytest.approx(1.0, abs=1e-9)

    with pytest.raises(research.ConfigError) as excinfo:
        research.evaluate_factor_research(
            _factor(panel),
            **_inputs(panel, _spec(panel), precomputed_returns=precomputed),
        )
    assert excinfo.value.code == "precomputed_returns_unused"


def test_long_tables_match_legacy_concat_contract_without_input_aliases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel = _panel(n_dates=4, n_assets=3)
    dates = panel["dates"]
    if hasattr(dates, "as_unit"):
        dates = dates.as_unit("s")
    index = pd.MultiIndex.from_product((dates, panel["assets"]), names=("time", "asset"))
    values = np.asarray(panel["values"], dtype=float).reshape(-1)
    beta = values.copy()
    beta[:4] = (-0.0, np.nan, np.inf, -np.inf)
    factors = pd.DataFrame({"beta": beta, "alpha": values * 2.0}, index=index)
    permutation = np.arange(len(factors))[::-1]
    factors = factors.iloc[permutation].copy(deep=True)

    one_day = values * 0.1
    two_day = values * 0.2
    one_day[:4] = (-0.0, np.nan, np.inf, -np.inf)
    precomputed_returns = pd.DataFrame({"1D": one_day, "2D": two_day}, index=index)
    precomputed_returns = precomputed_returns.iloc[np.roll(permutation, 1)].copy(deep=True)
    groups = {"A00": "left", "A01": "right", "A02": "left"}
    original_factors = factors.copy(deep=True)
    original_returns = precomputed_returns.copy(deep=True)
    original_groups = dict(groups)
    labels = ("1D", "2D")
    spec = {
        "targets": panel["assets"],
        "start": dates[0],
        "end": dates[-1],
        "periods": (1, 2),
        "label": "precomputed",
        "preprocess": "none",
        "min_assets": 1,
        "min_quantile_assets": 1,
        "quantiles": 2,
        "stability_lags": (),
        "combinations": {"blend": {"beta": 0.5, "alpha": 0.5}},
    }

    output_rows = len(factors) * len(labels)
    allocation_events: list[tuple[int, str, tuple[int, int, bool, bool]]] = []
    phase = {"periods": 0, "stability": 0, "correlation": False, "coverage": False}
    original_empty = np.empty
    original_period = research._evaluate_period
    original_stability = research._stability_rows
    original_correlation = research._correlation_rows
    original_coverage = research._coverage_rows

    def observe_empty(shape, *args, **kwargs):
        caller = sys._getframe(1)
        dtype = kwargs.get("dtype", args[0] if args else float)
        if caller.f_code is research.evaluate_factor_research.__code__ and shape == output_rows:
            allocation_events.append(
                (
                    int(shape),
                    np.dtype(dtype).name,
                    (
                        phase["periods"],
                        phase["stability"],
                        phase["correlation"],
                        phase["coverage"],
                    ),
                )
            )
        return original_empty(shape, *args, **kwargs)

    def observe_period(**kwargs):
        phase["periods"] += 1
        return original_period(**kwargs)

    def observe_stability(*args, **kwargs):
        phase["stability"] += 1
        return original_stability(*args, **kwargs)

    def observe_correlation(*args, **kwargs):
        result = original_correlation(*args, **kwargs)
        phase["correlation"] = True
        return result

    def observe_coverage(*args, **kwargs):
        result = original_coverage(*args, **kwargs)
        phase["coverage"] = True
        return result

    with monkeypatch.context() as patch:
        patch.setattr(research.np, "empty", observe_empty)
        patch.setattr(research, "_evaluate_period", observe_period)
        patch.setattr(research, "_stability_rows", observe_stability)
        patch.setattr(research, "_correlation_rows", observe_correlation)
        patch.setattr(research, "_coverage_rows", observe_coverage)
        result = research.evaluate_factor_research(
            factors,
            grid=None,
            prices=None,
            universe=None,
            groups=groups,
            precomputed_returns=precomputed_returns,
            spec=spec,
        )

    assert sorted((rows, dtype) for rows, dtype, _ in allocation_events) == sorted(
        [(output_rows, "object")] * 4 + [(output_rows, "float64")] * 3 + [(output_rows, "int64")]
    )
    assert all(state == (6, 3, True, True) for _, _, state in allocation_events)

    expected_labels, expected_signals = _legacy_long_table_oracle(factors, precomputed_returns, groups, labels)
    pd.testing.assert_frame_equal(result.labels, expected_labels)
    pd.testing.assert_frame_equal(result.signals, expected_signals)
    assert result.labels.columns.tolist() == ["time", "asset", "period", "value"]
    assert result.signals.columns.tolist() == [
        "time",
        "asset",
        "factor",
        "direction",
        "value",
        "processed_value",
        "preprocess",
        "group",
    ]
    expected_time_dtype = pd.Series(factors.index.get_level_values("time")).dtype
    assert result.labels["time"].dtype == expected_time_dtype
    assert result.signals["time"].dtype == expected_time_dtype
    assert result.signals["group"].dtype == np.dtype(object)
    assert result.labels["value"].dtype == np.dtype("float64")
    assert result.signals["value"].dtype == np.dtype("float64")
    assert result.signals["processed_value"].dtype == np.dtype("float64")

    signal_values = result.signals["value"].to_numpy(dtype=float)
    processed_values = result.signals["processed_value"].to_numpy(dtype=float)
    label_values = result.labels["value"].to_numpy(dtype=float)
    assert np.signbit(signal_values[0])
    assert np.isnan(signal_values[1])
    assert np.isposinf(signal_values[2])
    assert np.isneginf(signal_values[3])
    assert np.signbit(processed_values[0])
    assert np.isnan(processed_values[1])
    assert np.isposinf(processed_values[2])
    assert np.isneginf(processed_values[3])
    assert np.signbit(label_values[0])
    assert np.isnan(label_values[1])
    assert np.isposinf(label_values[2])
    assert np.isneginf(label_values[3])

    pd.testing.assert_frame_equal(factors, original_factors)
    pd.testing.assert_frame_equal(precomputed_returns, original_returns)
    assert groups == original_groups
    assert not np.shares_memory(result.signals["value"].to_numpy(copy=False), factors.to_numpy(dtype=float, copy=False))
    assert not np.shares_memory(
        result.labels["value"].to_numpy(copy=False),
        precomputed_returns.to_numpy(dtype=float, copy=False),
    )


@pytest.mark.parametrize("preprocess", ("none", "cross_section_rank"))
def test_combination_and_comparison_tables(preprocess: str) -> None:
    panel = _panel()
    values = np.asarray(panel["values"], dtype=float)
    factors = pd.concat(
        [
            _factor(panel, "momentum"),
            pd.Series((values * 2.0).reshape(-1), index=panel["index"], name="value").to_frame(),
        ],
        axis=1,
    )
    spec = _spec(
        panel,
        preprocess=preprocess,
        combinations={"blend": {"momentum": 0.5, "value": 0.5}},
        comparisons={"head_to_head": ("momentum", "value")},
    )

    result = research.evaluate_factor_research(factors, **_inputs(panel, spec))

    assert set(result.coverage["kind"]) == {"factor", "combination"}
    assert "blend" in set(result.ic_summary["factor"])
    assert _mean_ic(result, "blend") == pytest.approx(1.0, abs=1e-9)
    assert result.comparisons["comparison"].unique().tolist() == ["head_to_head"]
    comparison = result.comparisons.iloc[0]
    assert comparison["left"] == "momentum"
    assert comparison["right"] == "value"
    assert float(comparison["mean_ic"]) == pytest.approx(0.0, abs=1e-9)
    assert len(result.correlation) == 3
    assert np.allclose(result.correlation["mean_correlation"], 1.0, atol=1e-9)
    if preprocess == "cross_section_rank":
        for name in ("momentum", "value"):
            observed = result.signals.loc[result.signals["factor"] == name, "processed_value"]
            source = factors[name].sort_index()
            expected = source.groupby(level="time").rank(method="average", pct=True)
            np.testing.assert_array_equal(observed.to_numpy(dtype=float), expected.to_numpy(dtype=float))


def test_combination_errors_are_rejected() -> None:
    panel = _panel()
    factors = _factor(panel)

    with pytest.raises(research.ConfigError) as excinfo:
        research.evaluate_factor_research(
            factors,
            **_inputs(panel, _spec(panel, combinations={"blend": {"missing": 1.0}})),
        )
    assert excinfo.value.code == "combination_unknown_factor"

    with pytest.raises(research.ConfigError) as excinfo:
        research.evaluate_factor_research(
            factors,
            **_inputs(panel, _spec(panel, combinations={"momentum": {"momentum": 1.0}})),
        )
    assert excinfo.value.code == "combination_name_conflict"


def test_export_writes_tables_and_manifest_and_refuses_overwrite(tmp_path, monkeypatch) -> None:
    panel = _panel()
    result = research.evaluate_factor_research(_factor(panel), **_inputs(panel, _spec(panel)))

    fastpath_calls = []
    original_writer = research._write_repeated_utc_datetime_csv

    def observe_writer(frame, path, **csv_options):
        handled = original_writer(frame, path, **csv_options)
        fastpath_calls.append(handled)
        return handled

    monkeypatch.setattr(research, "_write_repeated_utc_datetime_csv", observe_writer)
    target = result.export(tmp_path, charts=False)

    assert fastpath_calls == [True, True]
    for name in ("labels", "signals"):
        expected = io.BytesIO()
        result.table(name).to_csv(expected, index=False, encoding="utf-8")
        assert (target / f"{name}.csv").read_bytes() == expected.getvalue()

    assert target.name == result.manifest["evaluation_id"]
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["evaluation_id"] == result.manifest["evaluation_id"]
    assert manifest["result_fingerprint"] == result.manifest["result_fingerprint"]
    for table in research.research_capabilities()["result_tables"]:
        assert (target / f"{table}.csv").exists(), table
    assert "signals.csv" in manifest["exports"]

    with pytest.raises(research.DatasetError) as excinfo:
        result.export(tmp_path, charts=False)
    assert excinfo.value.code == "export_target_exists"

    if research.research_capabilities()["charts_supported"]:
        chart_target = result.export(tmp_path / "charts")
        assert (chart_target / "ic_series.png").exists()
        assert (chart_target / "quantile_returns.png").exists()


def test_repeated_utc_time_csv_matches_pandas_bytes_and_keeps_frame_unchanged(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(research, "_EXPORT_CSV_CHUNK_CELLS", 32)
    times = pd.to_datetime(
        [
            "2024-12-31T23:59:59.123456789Z",
            "2025-01-01T00:00:00.000000001Z",
            None,
            "2025-01-02T12:34:56.987654321Z",
        ],
        utc=True,
    )
    rows = 21
    time_values = times.take(np.resize(np.arange(len(times)), rows))
    values = np.linspace(-1.0, 1.0, rows)
    values[5] = np.nan
    frame = pd.DataFrame(
        {
            "time": time_values,
            "asset": np.resize(np.array(["A,1", 'B"2', "C\n3", "雪"], dtype=object), rows),
            "value": values,
            "note": np.resize(np.array(["plain", 'comma,quote"', "line\nbreak"], dtype=object), rows),
        }
    )
    before = frame.copy(deep=True)
    original_identity = id(frame)
    expected = io.BytesIO()
    frame.to_csv(expected, index=False, encoding="utf-8")
    path = tmp_path / "utc.csv"

    assert research._write_repeated_utc_datetime_csv(frame, path, index=False, encoding="utf-8")

    assert path.read_bytes() == expected.getvalue()
    assert id(frame) == original_identity
    pd.testing.assert_frame_equal(frame, before)


def test_repeated_utc_time_csv_falls_back_for_unsupported_types_and_options(tmp_path) -> None:
    times = pd.date_range("2025-01-01", periods=3, tz="UTC")
    frames = [
        pd.DataFrame({"time": pd.date_range("2025-01-01", periods=3), "value": [1.0, 2.0, 3.0]}),
        pd.DataFrame({"time": pd.date_range("2025-01-01", periods=3, tz="America/New_York"), "value": [1.0, 2.0, 3.0]}),
        pd.DataFrame({"time": pd.Categorical(times), "value": [1.0, 2.0, 3.0]}),
    ]
    for position, frame in enumerate(frames):
        assert not research._write_repeated_utc_datetime_csv(
            frame, tmp_path / f"fallback-{position}.csv", index=False, encoding="utf-8"
        )
    assert not research._write_repeated_utc_datetime_csv(
        pd.DataFrame({"time": times}),
        tmp_path / "unsupported-options.csv",
        index=False,
        encoding="utf-8",
        sep=";",
    )


def test_repeated_utc_time_csv_handles_all_nat_and_all_unique_chunks(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(research, "_EXPORT_CSV_CHUNK_CELLS", 8)
    all_nat = pd.DataFrame({"time": pd.to_datetime([None] * 8, utc=True), "value": np.arange(8, dtype=float)})
    formatted_nat = research._format_repeated_utc_datetime_chunk(all_nat["time"])
    assert formatted_nat is not None
    assert formatted_nat.tolist() == [""] * len(all_nat)
    expected_nat = io.BytesIO()
    all_nat.to_csv(expected_nat, index=False, encoding="utf-8")
    nat_path = tmp_path / "all-nat.csv"
    assert research._write_repeated_utc_datetime_csv(all_nat, nat_path, index=False, encoding="utf-8")
    assert nat_path.read_bytes() == expected_nat.getvalue()

    all_unique = pd.DataFrame(
        {
            "time": pd.date_range("2025-01-01", periods=8, freq="ns", tz="UTC"),
            "value": np.arange(8, dtype=float),
        }
    )
    assert research._format_repeated_utc_datetime_chunk(all_unique["time"].iloc[:4]) is None
    expected_unique = io.BytesIO()
    all_unique.to_csv(expected_unique, index=False, encoding="utf-8")
    unique_path = tmp_path / "all-unique.csv"
    assert research._write_repeated_utc_datetime_csv(all_unique, unique_path, index=False, encoding="utf-8")
    assert unique_path.read_bytes() == expected_unique.getvalue()


def test_result_fingerprint_is_stable_and_input_sensitive() -> None:
    panel = _panel()
    factors = _factor(panel)
    inputs = _inputs(panel, _spec(panel))

    first = research.evaluate_factor_research(factors, **inputs)
    second = research.evaluate_factor_research(factors, **inputs)

    fingerprint = first.manifest["result_fingerprint"]
    assert isinstance(fingerprint, str)
    assert len(fingerprint) == 64
    assert int(fingerprint, 16) >= 0
    assert fingerprint == second.manifest["result_fingerprint"]
    assert first.manifest["evaluation_id"] == second.manifest["evaluation_id"]

    changed = factors.copy()
    changed.iloc[0, 0] = float(changed.iloc[0, 0]) + 0.25
    third = research.evaluate_factor_research(changed, **inputs)
    assert third.manifest["result_fingerprint"] != fingerprint
    assert third.manifest["evaluation_id"] != first.manifest["evaluation_id"]

    payload = first.to_serializable()
    assert payload["status"] == "OK"
    assert set(payload["tables"]) == set(research.research_capabilities()["result_tables"])
    json.dumps(payload, allow_nan=False)


def test_insufficient_assets_are_reported_as_diagnostics() -> None:
    panel = _panel(n_dates=8, n_assets=4)
    spec = _spec(panel, min_assets=10, quantiles=2)

    result = research.evaluate_factor_research(_factor(panel), **_inputs(panel, spec))

    assert result.status == "UNEVALUABLE"
    assert int(result.ic_summary["n_dates"].iloc[0]) == 0
    assert "insufficient_assets" in set(result.diagnostics["code"])


def test_combination_factors_populate_turnover_table_and_preserve_group_object_dtype() -> None:
    panel = _panel(n_dates=10, n_assets=12)
    f1 = _factor(panel, name="f1")
    f2 = f1.rename(columns={"f1": "f2"}) * -0.5
    factors = pd.concat([f1, f2], axis=1)
    groups = {asset: ("even" if idx % 2 == 0 else "odd") for idx, asset in enumerate(panel["assets"])}
    spec = _spec(
        panel,
        periods=(1, 2),
        combinations={"combo": {"f1": 0.7, "f2": 0.3}},
    )

    result = research.evaluate_factor_research(
        factors,
        **_inputs(panel, spec, groups=groups),
    )

    assert result.signals["group"].dtype == np.dtype(object)
    turnover_factors = set(result.turnover["factor"].unique())
    assert {"f1", "f2", "combo"} <= turnover_factors
    combo_turnover = result.turnover[result.turnover["factor"] == "combo"]
    assert set(combo_turnover["period"].unique()) == {"1D", "2D"}
    assert len(combo_turnover) > 0
