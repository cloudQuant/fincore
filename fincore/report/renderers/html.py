"""Pure HTML projection of a precomputed :class:`ReportDocument`."""

from __future__ import annotations

import html
import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from fincore.report.models import ReportDocument
from fincore.report.styles import DEFAULT_HTML_CSS
from fincore.runtime import ArtifactBundle

if TYPE_CHECKING:
    from collections.abc import Mapping

    from fincore.report.models import ReportSection

__all__ = ["render_html", "write_html"]


def _display(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, np.generic):
        return _display(value.item())
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if math.isnan(number):
            return "N/A"
        if math.isinf(number):
            return "∞" if number > 0 else "−∞"
        return f"{number:.6g}"
    return str(value)


def _format_index_cells(index: pd.Index) -> list[str]:
    if isinstance(index, pd.DatetimeIndex) and not index.hasnans:
        return cast("list[str]", index.astype(str).tolist())
    if isinstance(index.dtype, np.dtype) and index.dtype.kind in ("i", "u"):
        return [str(v) for v in index.to_numpy(copy=False).tolist()]
    escape = html.escape
    return [escape(str(v)) for v in index.tolist()]


def _format_column_cells(col: pd.Series) -> list[str]:
    dtype = col.dtype
    if isinstance(dtype, np.dtype):
        kind = dtype.kind
        if kind == "f":
            isnan = math.isnan
            isinf = math.isinf
            return [
                ("NaN" if isnan(v) else ("inf" if v > 0 else "-inf") if isinf(v) else f"{v:.6g}")
                for v in col.to_numpy(copy=False).tolist()
            ]
        if kind in ("i", "u", "b"):
            return [str(v) for v in col.to_numpy(copy=False).tolist()]
    if (
        isinstance(dtype, pd.DatetimeTZDtype) or (isinstance(dtype, np.dtype) and dtype.kind == "M")
    ) and not col.isna().any():
        return cast("list[str]", col.astype(str).tolist())
    escape = html.escape
    return [escape("NaN" if pd.isna(v) else str(v)) for v in col.tolist()]


def _fast_table_to_html(table: pd.DataFrame) -> str:
    if isinstance(table.index, pd.MultiIndex) or isinstance(table.columns, pd.MultiIndex):
        return cast("str", table.to_html(escape=True, border=0))

    escape = html.escape
    col_headers = "".join(f"<th>{escape(str(c))}</th>" for c in table.columns.tolist())
    idx_name_hdr = escape(str(table.index.name)) if table.index.name is not None else ""
    thead = f'<thead><tr style="text-align: right;"><th>{idx_name_hdr}</th>{col_headers}</tr></thead>'

    n_rows, n_cols = table.shape
    if n_rows == 0:
        return f'<table border="0" class="dataframe">{thead}<tbody></tbody></table>'

    idx_cells = _format_index_cells(table.index)
    if n_cols == 0:
        body = "".join(f"<tr><th>{ic}</th></tr>" for ic in idx_cells)
    elif n_cols == 1:
        c0 = _format_column_cells(table.iloc[:, 0])
        body = "".join(f"<tr><th>{ic}</th><td>{vc}</td></tr>" for ic, vc in zip(idx_cells, c0, strict=False))
    else:
        col_cells = [_format_column_cells(table.iloc[:, j]) for j in range(n_cols)]
        body = "".join(
            f"<tr><th>{ic}</th><td>{'</td><td>'.join(row_vals)}</td></tr>"
            for ic, row_vals in zip(idx_cells, zip(*col_cells, strict=False), strict=False)
        )
    return f'<table border="0" class="dataframe">{thead}<tbody>{body}</tbody></table>'


def _fast_series_to_html(values: pd.Series, label: str) -> str:
    if isinstance(values.index, pd.MultiIndex):
        return cast("str", values.to_frame(name=label).to_html(escape=True, border=0))
    escape = html.escape
    idx_name_hdr = escape(str(values.index.name)) if values.index.name is not None else ""
    thead = f'<thead><tr style="text-align: right;"><th>{idx_name_hdr}</th><th>{escape(label)}</th></tr></thead>'
    if len(values) == 0:
        return f'<table border="0" class="dataframe">{thead}<tbody></tbody></table>'
    idx_cells = _format_index_cells(values.index)
    val_cells = _format_column_cells(values)
    body = "".join(f"<tr><th>{ic}</th><td>{vc}</td></tr>" for ic, vc in zip(idx_cells, val_cells, strict=False))
    return f'<table border="0" class="dataframe">{thead}<tbody>{body}</tbody></table>'


def _metrics_html(section: ReportSection) -> str:
    if not section.metrics:
        return ""
    rows = "".join(
        f"<tr><th>{html.escape(key)}</th><td>{html.escape(_display(value))}</td><td>{html.escape(section.units.get(key, ''))}</td></tr>"
        for key, value in section.metrics.items()
    )
    return f"<table><thead><tr><th>Metric</th><th>Value</th><th>Unit</th></tr></thead><tbody>{rows}</tbody></table>"


def _table_html(name: str, table: pd.DataFrame, section: ReportSection) -> str:
    label = section.legends.get(name, name)
    return f"<h3>{html.escape(label)}</h3>{_fast_table_to_html(table)}"


def _series_html(name: str, values: pd.Series, section: ReportSection) -> str:
    label = section.legends.get(name, name)
    unit = section.units.get(name, "")
    return (
        f'<div class="report-series" data-series="{html.escape(name)}">'
        f"<h3>{html.escape(label)} <small>{html.escape(unit)}</small></h3>"
        f"{_fast_series_to_html(values, label)}</div>"
    )


def _section_html(section: ReportSection) -> str:
    notes = "".join(f'<p class="report-note">{html.escape(note)}</p>' for note in section.notes)
    tables = "".join(_table_html(name, table, section) for name, table in section.tables.items())
    series = "".join(_series_html(name, values, section) for name, values in section.series.items())
    return f'<section id="{html.escape(section.key)}"><h2>{html.escape(section.title)}</h2>{_metrics_html(section)}{tables}{series}{notes}</section>'


_CLOSING_STYLE_RE = re.compile(r"</style", re.IGNORECASE)
_CLOSING_SCRIPT_RE = re.compile(r"</script", re.IGNORECASE)


def _asset_html(assets: Mapping[str, str]) -> str:
    blocks: list[str] = []
    for name, content in assets.items():
        escaped_name = html.escape(name, quote=True)
        if name.endswith(".css"):
            safe_css = _CLOSING_STYLE_RE.sub(lambda _m: "\\3c /style", content)
            blocks.append(f'<style data-offline-asset="{escaped_name}">{safe_css}</style>')
        else:
            safe_js = _CLOSING_SCRIPT_RE.sub(lambda _m: "<\\/script", content)
            blocks.append(f'<script data-offline-asset="{escaped_name}">{safe_js}</script>')
    return "".join(blocks)


def render_html(document: ReportDocument, *, offline_assets: Mapping[str, str] | None = None) -> str:
    """Render data already present in *document*, without financial computation."""

    if not isinstance(document, ReportDocument):
        raise TypeError("document must be a ReportDocument")
    assets = {**document.offline_assets, **dict(offline_assets or {})}
    if any(not isinstance(name, str) or not isinstance(content, str) for name, content in assets.items()):
        raise TypeError("offline_assets must map text names to text content")
    body = "".join(_section_html(section) for section in document.sections)
    return (
        '<!doctype html><html><head><meta charset="utf-8">'
        f"<title>{html.escape(document.title)}</title><style>{DEFAULT_HTML_CSS}</style>{_asset_html(assets)}"
        "</head>"
        f'<body data-report-domain="{html.escape(document.domain)}" data-report-digest="{document.semantic_digest}">'
        f"<h1>{html.escape(document.title)}</h1>{body}</body></html>"
    )


def write_html(
    document: ReportDocument, target: str | Path, *, offline_assets: Mapping[str, str] | None = None
) -> ArtifactBundle:
    """Write a self-contained HTML document and register inert output artifacts."""

    path = Path(target)
    rendered = render_html(document, offline_assets=offline_assets)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(rendered, encoding="utf-8")
    bundle = ArtifactBundle(metadata={"backend": "html", "report_digest": document.semantic_digest})
    bundle.add(rendered, owned=False, name="html")
    bundle.add(path, owned=False, name="file")
    return bundle
