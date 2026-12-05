from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import openpyxl

from fincore.report.models import ReportDocument, ReportSection
from fincore.report.renderers.pdf import write_pdf
from fincore.report.renderers.xlsx import write_xlsx

if TYPE_CHECKING:
    import pytest


def test_write_pdf_blocks_external_network_and_other_local_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    decisions: list[tuple[str, str]] = []

    class _FakeRoute:
        def __init__(self, url: str) -> None:
            self.request = SimpleNamespace(url=url)

        def continue_(self) -> None:
            decisions.append((self.request.url, "allow"))

        def abort(self, reason: str = "") -> None:
            decisions.append((self.request.url, f"abort:{reason}"))

    class _FakePage:
        def __init__(self) -> None:
            self._handler = None

        def route(self, _pattern: str, handler) -> None:
            self._handler = handler

        def goto(self, url: str, **_kwargs: object) -> None:
            assert self._handler is not None
            self._handler(_FakeRoute(url))
            self._handler(_FakeRoute("data:image/png;base64,AAAA"))
            self._handler(_FakeRoute("https://evil.example/exfil"))
            self._handler(_FakeRoute("file:///etc/passwd"))

        def pdf(self, *, path: str, **_kwargs: object) -> None:
            Path(path).write_bytes(b"%PDF-1.4\n")

    class _FakeBrowser:
        def new_page(self, **_kwargs: object) -> _FakePage:
            return _FakePage()

        def close(self) -> None:
            return None

    class _FakePlaywrightCM:
        def __enter__(self) -> SimpleNamespace:
            return SimpleNamespace(chromium=SimpleNamespace(launch=lambda **_k: _FakeBrowser()))

        def __exit__(self, *_args: object) -> None:
            return None

    monkeypatch.setitem(sys.modules, "playwright", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "playwright.sync_api",
        SimpleNamespace(sync_playwright=lambda: _FakePlaywrightCM()),
    )

    doc = ReportDocument(
        domain="portfolio",
        title="PDF Isolation",
        sections=(ReportSection(key="s1", title="S1", metrics={"m": 1.0}),),
    )
    out = tmp_path / "out.pdf"
    write_pdf(doc, out)
    assert out.is_file()
    verdicts = [verdict for _, verdict in decisions]
    assert verdicts == ["allow", "allow", "abort:blockedbyclient", "abort:blockedbyclient"]


def test_write_xlsx_sanitizes_illegal_sheet_chars_and_deduplicates_collisions(tmp_path: Path) -> None:
    prefix = "a" * 31
    doc = ReportDocument(
        domain="portfolio",
        title="XLSX Hardening",
        sections=(
            ReportSection(key="risk:var/95?[test]*\\", title="Risk", metrics={"var": -0.02}),
            ReportSection(key=f"{prefix}_one", title="First", metrics={"x": 1.0}),
            ReportSection(key=f"{prefix}_two", title="Second", metrics={"x": 2.0}),
        ),
    )
    out = tmp_path / "report.xlsx"
    write_xlsx(doc, out)
    wb = openpyxl.load_workbook(out)
    try:
        assert len(wb.sheetnames) == 3
        assert wb.sheetnames[0] == "risk_var_95__test___"
        assert wb.sheetnames[1] != wb.sheetnames[2]
        assert all(len(name) <= 31 for name in wb.sheetnames)
    finally:
        wb.close()
