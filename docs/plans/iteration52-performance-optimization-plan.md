# Iteration 52 — Factor Analysis & Performance Analysis Optimization Plan (2026-12-06)

## 1. 优化目标、基线与核心不变量约束

- **基线分支 / 提交**：`dev` @ `f1efd00`（Iteration 51 全部 10 项 Open Code Review 修复与门禁通过后基线）
- **核心目标**：聚焦 **因子分析（`fincore.factor_analysis`）** 与 **绩效/组合分析（`fincore.metrics`、`fincore.portfolio`、`fincore.report.portfolio`）** 两大核心计算链路，消除跨截面与滑窗的 Python 逐组循环、解锁被 Pandas 版本硬编码屏蔽的底层快路径、消除编排层重复计算与冗余序列化拷贝。
- **三大刚性约束（Zero-Regression Contract）**：
  1. **公开 API 契约零漂移**：严格保持 `fincore` 0.5 统一核心所有模块导出符号、函数签名、参数默认值、返回容器类型、索引名称/频率元数据及异常类型不变（`scripts/snapshot_public_api.py --source-root . --surface fincore` 与 `tests/contracts` 100% 通过）。
  2. **数值精度与摘要一致性**：所有向量化快路径必须与既有实现保持高精度数值等价（`np.allclose(..., rtol=1e-12, atol=1e-12, equal_nan=True)`），其中受逐位锁定契约保护的算子（如 `fincore.factor_analysis.portfolio.positions` 的 `uint64` 位级相等契约、`FactorAnalysisModel.result_fingerprint` SHA-256 摘要契约、`calc_bootstrap` 随机种子抽样序列）全部严格一致。
  3. **逐条原子提交**：已按优先级 `PERF52-01` → `PERF52-10` 逐条实现、编写精度与回归测试、通过 `ruff` / `mypy` / `pytest` 后独立执行 `git commit`，全部完成并通过全仓门禁。

## 2. 性能优化清单、原子提交与实测结果（`P0` → `P1` → `P2`）

| 编号 | 优先级 | 涉及模块与文件 | 瓶颈根因与优化方案 | 实测基线 → 优化后中位数耗时（加速比） | 状态 | 提交记录 |
| --- | --- | --- | --- | --- | --- | --- |
| `PERF52-01` | P0 | `fincore/factor_analysis/performance.py`, `tests/factor_analysis/test_iter52_perf01_weights_turnover.py` | 1) `_apply_groupwise_weights` (`factor_weights`) 消除逐组 `.loc` MultiIndex 查找，改为 `groupby.transform` 向量化中心化与绝对值归一；2) `quantile_turnover` 改为二维宽表布尔错位按位与 `& ~` 批量计算并保留源 `DatetimeIndex` 频率元数据。 | `859.7 ms → 5.52 ms` (`155.7x`, `w`)；`50.8 ms → 6.29 ms` (`8.1x` 5 分位合计 / 单分位 `1.26 ms`) | `FIXED` | `3ce24ea` |
| `PERF52-02` | P0 | `fincore/factor_analysis/performance.py`, `fincore/factor_analysis/research.py`, `tests/factor_analysis/test_iter52_perf02_spearman_and_research_ic.py` | 1) `factor_information_coefficient` 消除逐组逐列 `Series.corr(method="spearman")` 回调，改为成对有效掩码组内向量化秩与中心化内积；2) `research.py` 中 `_evaluate_period` 逐日 Pearson IC 循环、`iterrows()` 分位表与 `_correlation_rows` 矩阵向量化。 | `1,705.8 ms → 57.45 ms` (`29.7x`) | `FIXED` | `f894969` |
| `PERF52-03` | P0 | `fincore/factor_analysis/data.py`, `tests/factor_analysis/test_iter52_perf03_quantize_fastpath.py` | 1) `quantize_factor` 针对整数分位数且 `zero_aware=False` 场景增加无并列边界碰撞的向量化排序分箱快路径（边界并列或未观测分类自动回退 `pd.qcut`，`small-ci` SHA-256 位级一致）；2) `_period_label` 批量调用 `prices_index.get_indexer(factor_dates)`。 | `1,481.8 ms → 34.60 ms` (`42.8x`, 50.4k)；`small-ci` `479.9 ms → 4.54 ms` (`105.7x`) | `FIXED` | `d5f4047` |
| `PERF52-04` | P0 | `fincore/factor_analysis/portfolio.py`, `tests/factor_analysis/test_positions_active_window.py` | 移除 `_float64_position_frame_values` 中 `pd.__version__ != "2.2.3"` 硬编码拦截，基于 `float64` 数组内存布局契约解锁 Pandas 2.2+ / 3.x 跨版本快路径，全部 `uint64` 位级相等测试 100% 通过。 | `304.2 ms → 52.70 ms` (`5.8x`, 3 周期合计) | `FIXED` | `ccf65f2` |
| `PERF52-05` | P0 | `fincore/portfolio/round_trips.py`, `tests/test_metrics/test_iter52_perf05_round_trips_vwap.py` | `groupby_consecutive` 消除逐标的 `groupby.apply(vwap)` Python 回调，重构为整表连续块边界编码与 `np.add.reduceat` 聚合，完整保留零股数 `UserWarning`、`NaN` 容错与时间戳稳定排序语义。 | `1,972.8 ms → 2.84 ms` (`694.6x`, 20k 笔成交) | `FIXED` | `d4ca1e7` |
| `PERF52-06` | P0 | `fincore/metrics/rolling.py`, `tests/test_metrics/test_iter52_perf06_rolling_kernels.py` | 1) `roll_up_capture`、`roll_down_capture`、`roll_up_down_capture` 采用双向分块无减法扫描（two-way block prefix/suffix scan）+ `log1p`/`expm1` 实现 $O(T)$ 零精度抵消滑窗计算，单次对齐序列并对 `<= -1.0` 窗口精确回退；2) `roll_annual_volatility` 与 `roll_sortino_ratio` 实现 $O(T)$ 向量化。 | `1,301.5 ms → 0.54 ms` (`2,410.2x`, `capture`)；`51.1 ms → 0.12 ms` (`425.8x`, `sortino`) | `FIXED` | `eccdd11` |
| `PERF52-07` | P1 | `fincore/factor_analysis/pit.py`, `fincore/factor_analysis/inference.py`, `tests/factor_analysis/test_iter52_perf07_pit_and_fama_macbeth.py` | 1) `materialize_pit_factor` 改为单次全局稳定排序去重 + 按资产 `side="left"` 二分定位因果生效记录；2) `fama_macbeth` 改为二维掩码矩阵闭式 OLS 同时求解全时段截距与斜率。 | `286.4 ms → 7.66 ms` (`37.4x`, `pit`)；`12.7 ms → 0.48 ms` (`26.5x`, `fm`) | `FIXED` | `9d4de01` |
| `PERF52-08` | P1 | `fincore/factor_analysis/models.py`, `fincore/factor_analysis/analysis.py`, `tests/factor_analysis/test_iter52_perf08_snapshot_and_group_assembly.py` | 1) `snapshot_pandas` 对标准不可变 dtype 的 `Series`/`DataFrame` 走原生 `.copy(deep=True)` 零 `pickle` 快路径，含 `object` 数据列自动回退 `pickle`；2) `_analyze_factor(by_group=True)` 单遍预分组切片并复用组内权重与已计算的分组 IC 快照，保持 `result_fingerprint` 位级一致。 | `snapshot_pandas` (50.4k 行) `0.208 ms`（零 `pickle` 往返） | `FIXED` | `58ddfed` |
| `PERF52-09` | P2 | `fincore/portfolio/transactions.py`, `fincore/metrics/perf_stats.py`, `fincore/report/portfolio/compute.py`, `tests/test_metrics/test_iter52_perf09_transactions_and_report.py` | 1) `make_transaction_frame` 对扁平数值 `DataFrame` 增加列级向量化校验与构造快路径（异常类型及嵌套 `sid` 自动回退逐行校验）；2) `perf_stats` 与 `build_portfolio_report` 共享累计收益、最大回撤、单遍滚动标准差及 5%/95% 分位数扫描，100% 通过 `0042-r2` 黄金报告摘要校验。 | `102.0 ms → 0.65 ms` (`156.9x`, 20k 行 `txn`)；`build_portfolio_report` (2,520d) `36.54 ms` | `FIXED` | `63fe267` |
| `PERF52-10` | P2 | `fincore/metrics/perf_stats.py`, `tests/test_metrics/test_iter52_perf10_bootstrap_batch.py` | 1) `calc_bootstrap` 保持 `RandomState.randint` 完全一致的随机抽样序列，按 256 列分块二维矩阵批量求值（含 $O(N)$ `np.partition` 线性分位数与向量化中心矩偏度/峰度）；2) `perf_stats_bootstrap` 在未打桩默认态下对 15 个内置统计核执行单遍分块融合求值。 | 单指标 `125.2 ms → 35.91 ms` (`3.5x`)；15 指标全表 `~1,900 ms → 164.86 ms` (`11.5x`) | `FIXED` | `f21d9de` |

## 3. 全仓门禁验证结果（2026-12-06）

- `ruff check --no-cache .`：`All checks passed!`
- `ruff format --no-cache --check fincore tests scripts`：`481 files already formatted`
- `mypy fincore --ignore-missing-imports`：`Success: no issues found in 130 source files`
- `bandit -r fincore/ -c pyproject.toml -q`：0 告警通过
- `python scripts/check_workflow_integrity.py`：`workflow integrity is valid (5 files).`
- `python scripts/audit_test_markers.py`：`2258 tests collected, 0 violation(s), marker audit OK`
- `python scripts/check_release_consistency.py`：`Release consistency: OK`
- `python scripts/snapshot_public_api.py --source-root . --surface fincore`：公开 API 快照零漂移
- `pytest -q tests/contracts tests/packaging`：`62 passed`
- 全仓离线并发测试套件（`-n 4 --dist loadfile -m "not slow and not serial and not integration_online"`）与串行离线集成套件（`serial or integration_offline`）：全部通过，0 失败。
