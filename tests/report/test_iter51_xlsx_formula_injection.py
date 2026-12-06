from __future__ import annotations

from typing import TYPE_CHECKING

import openpyxl
import pandas as pd

from fincore.report.models import ReportDocument, ReportSection
from fincore.report.renderers.xlsx import write_xlsx

if TYPE_CHECKING:
    from pathlib import Path


def test_write_xlsx_neutralizes_formula_strings_while_preserving_negative_numbers(tmp_path: Path) -> None:
    table = pd.DataFrame(
        {"=COL": ["=CMD|' /C calc'!A0", "+SUM(A1:A2)"], "drawdown": [-0.15, -0.05]},
        index=["@IDX1", "-IDX2"],
    )
    series = pd.Series(['=HYPERLINK("http://evil")', "ok"], index=["t0", "t1"])
    doc = ReportDocument(
        domain="portfolio",
        title="Formula Hardening",
        sections=(
            ReportSection(
                key="summary",
                title="Summary",
                metrics={"note": "=1+1", "max_drawdown": -0.22},
                tables={"tbl": table},
                series={"ser": series},
            ),
        ),
    )
    out = tmp_path / "safe.xlsx"
    write_xlsx(doc, out)

    wb = openpyxl.load_workbook(out, data_only=False)
    try:
        ws = wb["summary"]
        all_values = [cell.value for row in ws.iter_rows() for cell in row if cell.value is not None]
        # No string cell may remain an active formula starting with =, +, -, or @
        str_values = [v for v in all_values if isinstance(v, str)]
        assert "'=1+1" in str_values
        assert "'=CMD|' /C calc'!A0" in str_values
        assert "'+SUM(A1:A2)" in str_values
        assert "'@IDX1" in str_values
        assert "'-IDX2" in str_values
        assert '\'=HYPERLINK("http://evil")' in str_values
        assert not any(v.startswith(("=", "+", "-", "@")) for v in str_values)
        # Numeric negative values remain native floats
        assert -0.22 in all_values
        assert -0.15 in all_values
    finally:
        wb.close()
