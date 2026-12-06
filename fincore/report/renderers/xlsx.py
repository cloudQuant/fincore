"""XLSX projection of report sections; spreadsheet support remains lazy."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from fincore.runtime import ArtifactBundle
from fincore.runtime.validation import load_optional_module

if TYPE_CHECKING:
    from fincore.report.models import ReportDocument

__all__ = ["write_xlsx"]

_INVALID_SHEET_CHARS_RE = re.compile(r"[:\\/?*\[\]]")
_FORMULA_TRIGGER_CHARS = ("=", "+", "-", "@", "\t", "\r")


def _is_text_or_object_dtype(dtype: Any) -> bool:
    return isinstance(dtype, pd.StringDtype) or bool(getattr(dtype, "hasobject", False))


def _sanitize_excel_cell(value: object) -> object:
    """Neutralize spreadsheet formula triggers on string values without altering numeric types."""
    if isinstance(value, str):
        stripped = value.lstrip(" ")
        if value.startswith(_FORMULA_TRIGGER_CHARS) or stripped.startswith(("=", "+", "-", "@")):
            return f"'{value}"
    return value


def _sanitize_index(index: pd.Index) -> pd.Index:
    if isinstance(index, pd.MultiIndex):
        new_levels = [
            lvl.map(_sanitize_excel_cell) if _is_text_or_object_dtype(lvl.dtype) else lvl for lvl in index.levels
        ]
        sanitized_mi = index.set_levels(new_levels)
        return sanitized_mi.set_names([_sanitize_excel_cell(n) if isinstance(n, str) else n for n in index.names])
    sanitized = index.map(_sanitize_excel_cell) if _is_text_or_object_dtype(index.dtype) else index
    if isinstance(sanitized.name, str):
        sanitized = sanitized.rename(_sanitize_excel_cell(sanitized.name))
    return sanitized


def _sanitize_series(series: pd.Series, *, name: str) -> pd.DataFrame:
    safe_s = series.copy()
    if _is_text_or_object_dtype(safe_s.dtype):
        safe_s = pd.Series([_sanitize_excel_cell(item) for item in safe_s.tolist()], index=safe_s.index, dtype=object)
    safe_s.index = _sanitize_index(safe_s.index)
    return safe_s.to_frame(name=str(_sanitize_excel_cell(name)))


def _sanitize_frame(table: pd.DataFrame) -> pd.DataFrame:
    safe_df = table.copy()
    for col_idx, dtype in enumerate(safe_df.dtypes):
        if _is_text_or_object_dtype(dtype):
            col = safe_df.iloc[:, col_idx]
            safe_df.isetitem(col_idx, pd.Series([_sanitize_excel_cell(item) for item in col.tolist()], index=col.index))
    safe_df.index = _sanitize_index(safe_df.index)
    safe_df.columns = _sanitize_index(safe_df.columns)
    return safe_df


def _sanitize_sheet_name(raw_key: str, used_folded: set[str]) -> str:
    cleaned = _INVALID_SHEET_CHARS_RE.sub("_", raw_key).strip("'") or "Sheet"
    candidate = cleaned[:31]
    if candidate.casefold() not in used_folded:
        used_folded.add(candidate.casefold())
        return candidate
    suffix_idx = 2
    while True:
        suffix = f"_{suffix_idx}"
        deduped = f"{cleaned[: 31 - len(suffix)]}{suffix}"
        if deduped.casefold() not in used_folded:
            used_folded.add(deduped.casefold())
            return deduped
        suffix_idx += 1


def write_xlsx(document: ReportDocument, target: str | Path) -> ArtifactBundle:
    """Write precomputed metrics/tables/series to an XLSX workbook."""

    load_optional_module(
        "openpyxl",
        dependency="openpyxl",
        extra="report-xlsx",
        message="optional_dependency_missing: openpyxl is required for XLSX report rendering",
    )
    output = Path(target)
    output.parent.mkdir(parents=True, exist_ok=True)
    used_sheets: set[str] = set()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for section in document.sections:
            sheet = _sanitize_sheet_name(section.key, used_sheets)
            metrics = pd.Series(
                {str(_sanitize_excel_cell(k)): _sanitize_excel_cell(v) for k, v in section.metrics.items()},
                name="value",
            )
            metrics.to_frame().to_excel(writer, sheet_name=sheet, startrow=0)
            row = len(metrics) + 3
            for name, table in section.tables.items():
                pd.DataFrame({str(_sanitize_excel_cell(name)): []}).to_excel(
                    writer, sheet_name=sheet, startrow=row, index=False
                )
                _sanitize_frame(table).to_excel(writer, sheet_name=sheet, startrow=row + 1)
                row += len(table) + 4
            for name, values in section.series.items():
                _sanitize_series(values, name=name).to_excel(writer, sheet_name=sheet, startrow=row)
                row += len(values) + 3
    bundle = ArtifactBundle(metadata={"backend": "xlsx", "report_digest": document.semantic_digest})
    bundle.add(output, owned=False, name="file")
    return bundle
