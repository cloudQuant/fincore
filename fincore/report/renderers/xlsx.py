"""XLSX projection of report sections; spreadsheet support remains lazy."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from fincore.runtime import ArtifactBundle
from fincore.runtime.validation import load_optional_module

if TYPE_CHECKING:
    from fincore.report.models import ReportDocument

__all__ = ["write_xlsx"]

_INVALID_SHEET_CHARS_RE = re.compile(r"[:\\/?*\[\]]")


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
            metrics = pd.Series(section.metrics, name="value")
            metrics.to_frame().to_excel(writer, sheet_name=sheet, startrow=0)
            row = len(metrics) + 3
            for name, table in section.tables.items():
                pd.DataFrame({name: []}).to_excel(writer, sheet_name=sheet, startrow=row, index=False)
                table.to_excel(writer, sheet_name=sheet, startrow=row + 1)
                row += len(table) + 4
            for name, values in section.series.items():
                values.to_frame(name=name).to_excel(writer, sheet_name=sheet, startrow=row)
                row += len(values) + 3
    bundle = ArtifactBundle(metadata={"backend": "xlsx", "report_digest": document.semantic_digest})
    bundle.add(output, owned=False, name="file")
    return bundle
