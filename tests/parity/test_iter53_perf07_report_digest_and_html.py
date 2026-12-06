"""Iteration 53 PERF53-07 byte-identical semantic_digest and fast HTML renderer tests."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd
import pytest

from fincore.report.models import ReportDocument, ReportSection
from fincore.report.portfolio.compute import build_portfolio_report
from fincore.report.renderers.html import render_html, write_html

pytestmark = [pytest.mark.unit, pytest.mark.p1]


def _legacy_semantic_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return {"type": "float", "value": "nan"}
        if math.isinf(value):
            return {"type": "float", "value": "inf" if value > 0 else "-inf"}
        return value
    if isinstance(value, np.generic):
        return _legacy_semantic_value(value.item())
    if value is pd.NA:
        return {"type": "pandas_na"}
    if value is pd.NaT:
        return {"type": "pandas_nat"}
    if isinstance(value, (pd.Timestamp, pd.Timedelta, datetime, date)):
        return {"type": type(value).__name__, "value": value.isoformat()}
    if isinstance(value, dict) or hasattr(value, "keys"):
        return {k: _legacy_semantic_value(value[k]) for k in sorted(value)}
    if isinstance(value, tuple):
        return {"type": "tuple", "values": [_legacy_semantic_value(x) for x in value]}
    if isinstance(value, list):
        return [_legacy_semantic_value(x) for x in value]
    if isinstance(value, pd.Index):
        return {
            "type": "index",
            "name": _legacy_semantic_value(value.name),
            "values": [_legacy_semantic_value(x) for x in value.tolist()],
        }
    raise TypeError(type(value))


def _legacy_document_digest(doc: ReportDocument) -> str:
    sections_payload = []
    for sec in doc.sections:
        tables_p = {
            k: {
                "columns": _legacy_semantic_value(sec.tables[k].columns),
                "dtypes": [str(dt) for dt in sec.tables[k].dtypes],
                "index": _legacy_semantic_value(sec.tables[k].index),
                "values": [
                    [_legacy_semantic_value(item) for item in row]
                    for row in sec.tables[k].itertuples(index=False, name=None)
                ],
            }
            for k in sorted(sec.tables)
        }
        series_p = {
            k: {
                "name": _legacy_semantic_value(sec.series[k].name),
                "dtype": str(sec.series[k].dtype),
                "index": _legacy_semantic_value(sec.series[k].index),
                "values": [_legacy_semantic_value(item) for item in sec.series[k].tolist()],
            }
            for k in sorted(sec.series)
        }
        sections_payload.append(
            {
                "key": sec.key,
                "title": sec.title,
                "metrics": _legacy_semantic_value(sec.metrics),
                "tables": tables_p,
                "series": series_p,
                "units": _legacy_semantic_value(sec.units),
                "legends": _legacy_semantic_value(sec.legends),
                "notes": list(sec.notes),
            }
        )
    doc_payload = {
        "domain": doc.domain,
        "title": doc.title,
        "sections": sections_payload,
        "metadata": _legacy_semantic_value(doc.metadata),
        "offline_assets": {
            k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in sorted(doc.offline_assets.items())
        },
    }
    raw = json.dumps(doc_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def test_semantic_digest_columnar_and_cached_is_byte_identical_to_legacy(tmp_path) -> None:
    rng = np.random.default_rng(5307)
    idx = pd.date_range("2023-01-02", periods=120, freq="B", tz="UTC")
    rets = pd.Series(rng.normal(0.0005, 0.015, 120), index=idx, name="strat")
    bench = pd.Series(rng.normal(0.0003, 0.012, 120), index=idx, name="bench")
    pos = pd.DataFrame(
        {"AAA": rng.uniform(100, 300, 120), "BBB": rng.uniform(-100, 100, 120), "cash": 500.0}, index=idx
    )
    txns = pd.DataFrame(
        {"amount": [10.0, -10.0, 25.0], "price": [50.0, 55.0, 48.0], "symbol": ["AAA", "AAA", "BBB"]},
        index=pd.DatetimeIndex([idx[2], idx[10], idx[20]]),
    )
    doc = build_portfolio_report(rets, benchmark_returns=bench, positions=pos, transactions=txns, rolling_window=20)
    expected_digest = _legacy_document_digest(doc)
    assert doc.semantic_digest == expected_digest
    # Second access hits cache and stays identical
    assert doc.semantic_digest == expected_digest

    # Edge cases: NaN, Inf, -Inf, NaT, MultiIndex table, HTML escaping
    mi = pd.MultiIndex.from_tuples([("G1", 1), ("G2", 2)], names=["grp", "q"])
    edge_sec = ReportSection(
        key="edge",
        title="Edge <Section>",
        metrics={"nan_m": float("nan"), "inf_m": float("inf"), "ninf_m": float("-inf")},
        tables={
            "flat": pd.DataFrame(
                {
                    "f": [1.25, float("nan"), float("inf")],
                    "s": ["<b>x</b>", "y", "z"],
                    "dt": [pd.Timestamp("2024-01-01"), pd.NaT, pd.Timestamp("2024-01-03")],
                }
            ),
            "multi": pd.DataFrame({"val": [1.0, 2.0]}, index=mi),
        },
        series={"ser": pd.Series([0.1, float("nan")], index=pd.DatetimeIndex([idx[0], pd.NaT]), name="s<1>")},
    )
    edge_doc = ReportDocument(domain="custom", title="Edge & Test", sections=(edge_sec,))
    assert edge_doc.semantic_digest == _legacy_document_digest(edge_doc)

    html_out = render_html(edge_doc)
    assert "&lt;b&gt;x&lt;/b&gt;" in html_out
    assert edge_doc.semantic_digest in html_out
    bundle = write_html(doc, tmp_path / "pf.html")
    assert bundle.metadata["report_digest"] == expected_digest
