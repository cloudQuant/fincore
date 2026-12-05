from __future__ import annotations

import pandas as pd

from fincore.report.factor.html import render_factor_html
from fincore.report.models import ReportDocument, ReportSection
from fincore.report.renderers.html import render_html
from fincore.viz.html_backend import HtmlReportBuilder


def test_html_report_builder_escapes_untrusted_values_and_headers() -> None:
    builder = HtmlReportBuilder()
    builder.add_stats_table(pd.Series({"sharpe": "<script>alert(1)</script>"}))
    table_html = builder._series_to_html_table(
        pd.Series(["<img src=x onerror=1>"], index=["<b>idx</b>"]),
        "<th onclick=1>",
        "</th><script>",
    )
    rendered = builder.build() + table_html
    assert "<script>alert(1)</script>" not in rendered
    assert "<img src=x onerror=1>" not in rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered


def test_report_renderer_escapes_closing_script_and_style_tags_in_offline_assets() -> None:
    doc = ReportDocument(
        domain="portfolio",
        title="Safe Report",
        sections=(ReportSection(key="s1", title="Summary", metrics={"x": 1.0}),),
    )
    rendered = render_html(
        doc,
        offline_assets={
            "evil.js": "const a = '</script><script>alert(1)</script>';",
            "evil.css": "body { content: '</style><script>alert(2)</script>'; }",
        },
    )
    assert "</script><script>" not in rendered
    assert "</style><script>" not in rendered


def test_factor_html_escapes_asset_and_date_count_metadata() -> None:
    doc = ReportDocument(
        domain="factor",
        title="Factor Report",
        sections=(
            ReportSection(
                key="factor_summary",
                title="Summary",
                metrics={"observation_count": 10, "quantile_count": 2},
                tables={"quantile_statistics": pd.DataFrame({"min": [0.1], "max": [0.2]})},
            ),
            ReportSection(
                key="factor_information",
                title="IC",
                tables={"information_summary": pd.DataFrame({"IC Mean": [0.05]}, index=["1D"])},
            ),
            ReportSection(
                key="factor_returns",
                title="Returns",
                tables={
                    "returns_summary": pd.DataFrame({"1D": [0.01]}, index=["Ann. alpha"]),
                    "mean_returns_by_quantile": pd.DataFrame({"1D": [0.001]}, index=[1]),
                },
            ),
            ReportSection(
                key="factor_turnover",
                title="Turnover",
                tables={
                    "mean_turnover_by_quantile": pd.DataFrame({"1D": [0.2]}, index=[1]),
                    "rank_autocorrelation_summary": pd.DataFrame({"value": [0.5]}, index=["1D"]),
                },
            ),
        ),
        metadata={"asset_count": "<img src=x onerror=1>", "date_count": "<svg onload=1>"},
    )
    rendered = render_factor_html(doc, language="en")
    assert "<img src=x onerror=1>" not in rendered
    assert "<svg onload=1>" not in rendered
    assert "&lt;img src=x onerror=1&gt;" in rendered
