# Changelog

All notable changes to Fincore are documented here. This changelog reports version **0.5.2**, the current release; **0.5.1** is the preceding maintenance release.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/)
and version labels follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.5.2] - 2026-12-06

### Changed

- **Pure-Python performance acceleration (Iterations 52 & 53)** — delivered
  12.8x to 48.9x end-to-end speedups across factor analysis, portfolio
  reporting, attribution, risk, simulation, and optimization using pure Python
  and existing `numpy`/`pandas`/`scipy` dependencies (zero compiled extensions,
  zero dependency changes, and zero public-API drift):
  - **Factor analysis (`12.80x` end-to-end)** — vectorized group-neutral
    `factor_weights` (`253.3x`), tie-safe `quantize_factor` (`42.6x`), grouped
    Spearman `factor_information_coefficient` (`35.5x`), `materialize_pit_factor`
    (`38.4x`), closed-form `fama_macbeth` (`25.0x`), multi-lag
    `quantile_turnover` (`40.4x`), Pandas 3.x `factor_positions` (`5.4x`), and
    unlocked `CategoricalDtype` / Pandas 3.x `StringDtype` streaming SHA-256
    `result_fingerprint` (`9.6x`, 100% byte-identical).
  - **Portfolio & rolling analytics (`20.0x` regular / `17.7x` with bootstrap)** —
    two-way subtraction-free block scans for `roll_up_down_capture` (`2,130.3x`),
    `roll_annual_volatility` (`454.0x`), and `roll_sortino_ratio` (`412.6x`);
    `np.add.reduceat` VWAP `groupby_consecutive` (`479.7x`) and cursor-based
    FIFO `extract_round_trips` (`42.3x`); bit-exact `np.multiply.reduceat`
    `aggregate_returns` (`78.8x`); vectorized `gen_drawdown_table` (`25.9x`);
    and 256-column chunk-fused `perf_stats_bootstrap` (`14.7x`).
  - **Attribution, risk, simulation, optimization & HTML rendering** —
    matrix-projected multi-period `BrinsonAttribution` (`660.1x`),
    `analyze_performance_by_style` (`86.4x`), and `calculate_style_tilts`
    (`41.4x`); `scipy.signal.lfilter` IIR conditional-variance recursion in
    `GJRGARCH.fit` (`32.0x`) and `GARCH.fit` (`16.0x`); chunk-fused
    `simulation.bootstrap_summary` (`17.3x`); smooth quadratic objective with
    analytical Jacobians in `efficient_frontier` (`6.9x`); and cached columnar
    `ReportDocument.semantic_digest` + flat HTML table serializer (`5.6x`).

### Fixed

- **Numerical & Pandas 3.x edge-case hardening (Iterations 50 & 51)** —
  resolved Copy-on-Write read-only array mutations, `pd.StringDtype` attribute
  checks, zero-degree-of-freedom rolling guards, and Read the Docs
  `visualization` extra configuration while keeping `ReportDocument` and
  `FactorAnalysisModel` SHA-256 digests bit-identical.

## [0.5.1] - 2026-09-20

### Fixed

- **Quality gates** — repaired the MyPy pre-commit hook so it checks the
  current `fincore` package rather than paths removed by the 0.5 cutover.
- **Reproducible packaging contracts** — excluded pytest's repository-local
  temporary staging directory from clean-source copies used by wheel and sdist
  contract tests.
- **Static root contract** — made the source-only public-API scanner recognise
  the explicitly exported `fincore.__version__` value, allowing the source and
  built wheel root namespaces to be compared without importing optional
  dependencies.

### Changed

- Release validation now treats the frozen 0.4 API snapshot as historical
  compatibility evidence and validates the 0.5 root namespace through the
  schema-v2 static contract instead. No public API or runtime behavior changed.

## [0.5.0] - 2026-09-01

### Changed

- **Unified core** — Fincore 0.5 exposes direct domain namespaces only:
  `metrics`, `portfolio`, `factor_analysis`, `attribution`, `risk`, `report`,
  `performance`, `optimization`, `simulation`, `data`, `runtime`, `extensions`,
  and `viz`.
- **Compute-once reporting** — portfolio, factor, and risk workflows build a
  shared `ReportDocument`; HTML, Matplotlib, PDF, XLSX, Plotly, and Bokeh
  renderers project that document without recomputing financial values.
- **Capability extras** — install direct extras such as
  `fincore[visualization]`, `fincore[factor-analysis]`,
  `fincore[report-pdf]`, or `fincore[report-xlsx]`.

### Removed

- The `empyrical`, `pyfolio`, and `alphalens` package-shaped APIs, flat
  root metric exports, facade classes, mutable plugin registry, legacy
  dispatcher, and tear-sheet wrappers.
- Compatibility-profile extras and aliases. Use the canonical domain modules
  and direct capability extras instead.

### Migration notes

- `fincore.metrics.ratios.sharpe_ratio` replaces root and Empyrical metric
  calls; choose each leaf module by domain ownership.
- `fincore.report.portfolio.compute.build_portfolio_report` replaces
  Pyfolio-style report/tear-sheet construction.
- `fincore.factor_analysis` and `fincore.attribution` contain the direct
  factor and attribution workflows formerly reached through package facades.

## Historical releases

Pre-0.5 release notes and compatibility claims remain available in Git history.
They do not describe the public surface of this breaking release.
