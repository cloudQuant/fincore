# Performance

Performance work in fincore follows a reproducible, pure-Python methodology
(see `docs/quality/performance-methodology.md` for the full protocol):

1. **Deterministic workloads** — every benchmark uses a fixed random seed and a
   SHA-256 input/output digest so runs prove numerical equivalence across
   commits and platforms.
2. **Platform-labelled baselines** — baselines are tagged by architecture
   (`linux-x86_64`, `darwin-arm64`) and never compared across mismatched hosts.
3. **Pure-Python, zero-extension kernels** — optimizations rely strictly on
   Python 3.11+ and core array/signal primitives (`numpy`, `pandas`, `scipy`)
   without C++, Cython, Rust, or Numba build toolchains, preserving identical
   wheel portability across macOS, Linux, and Windows.
4. **Strict numerical & digest parity** — discrete operations (quantile bins,
   PIT causal alignment, round-trip FIFO pairing, seeded bootstrap resampling,
   and `ReportDocument.semantic_digest` / `FactorAnalysisModel.result_fingerprint`)
   remain 100% bit-identical; continuous floating-point reductions stay within
   machine-precision bounds (`<= 0.5` machine epsilon).

## Verified end-to-end throughput (`0.5.2`, `darwin-arm64`, Python 3.12)

Across Iterations 52 and 53, end-to-end analytical pipelines and core kernels
were vectorized while keeping the 0.5 public contract unchanged:

| Pipeline / Workload | Pre-optimization (`f1efd00`) | `0.5.2` | Speedup |
| --- | ---: | ---: | ---: |
| Attribution suite (`Brinson` + style tilts + style perf + `perf_attrib`) | `1,678.04 ms` | `34.33 ms` | **`48.88x`** |
| Round-trip FIFO pairing & stats (`20,000` trades, 20 symbols) | `1,497.92 ms` | `46.65 ms` | **`32.11x`** |
| Portfolio analytics & HTML report (`2,520` days + `20k` trades, no bootstrap) | `3,499.96 ms` | `175.12 ms` | **`19.99x`** |
| Portfolio analytics & HTML report (with 15-metric × 1,000 bootstrap) | `6,280.37 ms` | `355.82 ms` | **`17.65x`** |
| Factor analysis full pipeline (`50,400` rows · 10 sectors · 3 horizons + HTML) | `11,021.18 ms` | `861.35 ms` | **`12.80x`** |
| Rolling 6-metric suite (`2,520` days, `window=252`) | `1,538.10 ms` | `6.74 ms` | **`228.14x`** |

Selected kernel highlights include `roll_up_down_capture` (**`2,130.25x`**,
two-way subtraction-free block scan), multi-period `BrinsonAttribution`
(**`660.09x`**, sector indicator matrix projection), `groupby_consecutive`
(**`479.69x`**, `np.add.reduceat` VWAP), `factor_weights` (**`253.27x`**),
`analyze_performance_by_style` (**`86.37x`**), `aggregate_returns`
(**`78.80x`**, bit-exact `np.multiply.reduceat`), and `GJRGARCH.fit`
(**`31.95x`**, `scipy.signal.lfilter` IIR variance recursion).

## Profiling a hotspot

```sh
python scripts/profile_hotspots.py --scenario medium --output build/hotspots-before.json
```

This writes a JSON report (top cumulative functions, wall seconds, cold-import
seconds, peak RSS) and a Markdown summary beside it. Run it again after an
optimization and diff the pair.

## Factor benchmarks

```sh
python scripts/run_factor_benchmarks.py --scenarios small-ci --output build/factor-bench.json
```

Factor-analysis performance is release-blocking only when a matching approved
platform baseline exists. Platform baselines live in
`benchmarks/factor-analysis-baselines/`; a pending (candidate-only) baseline is
never selected, so an absent approval is explicit rather than a silent pass.
See `docs/quality/factor-benchmark-approval.md` for the promotion protocol.
