from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from fincore.report.models import ReportDocument, ReportSection
from fincore.report.renderers.matplotlib import render_matplotlib
from fincore.viz.matplotlib_backend import MatplotlibBackend


def test_render_matplotlib_closes_owned_figures_when_later_series_fails() -> None:
    plt.close("all")
    doc = ReportDocument(
        domain="portfolio",
        title="Leak Prevention",
        sections=(
            ReportSection(key="s1", title="S1", series={"ok": pd.Series([1.0, 2.0])}),
            ReportSection(key="s2", title="S2", series={"bad": pd.Series([1.0, 2.0])}),
        ),
    )
    with pytest.raises(AttributeError):
        render_matplotlib(doc, axes={"s2.bad": object()})
    assert plt.get_fignums() == []


def test_matplotlib_backend_closes_created_figure_on_plot_error() -> None:
    plt.close("all")
    backend = MatplotlibBackend()
    with pytest.raises(TypeError):
        backend.plot_monthly_heatmap(pd.Series([0.01, 0.02], index=[0, 1]))
    assert plt.get_fignums() == []
