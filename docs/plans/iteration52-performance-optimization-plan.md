# Iteration 52 — Factor Analysis & Performance Analysis Optimization Plan (2026-12-06)

## 1. 优化目标、基线与核心不变量约束

- **基线分支 / 提交**：`dev` @ `f1efd00`（Iteration 51 全部 10 项 Open Code Review 修复与门禁通过后基线）
- **核心目标**：聚焦 **因子分析（`fincore.factor_analysis`）** 与 **绩效/组合分析（`fincore.metrics`、`fincore.portfolio`、`fincore.report.portfolio`）** 两大核心计算链路，消除跨截面与滑窗的 Python 逐组循环、解锁被 Pandas 版本硬编码屏蔽的底层快路径、消除编排层重复计算与冗余序列化拷贝。
- **三大刚性约束（Zero-Regression Contract）**：
  1. **公开 API 契约零漂移**：严格保持 `fincore` 0.5 统一核心所有模块导出符号、函数签名、参数默认值、返回容器类型、索引名称/频率元数据及异常类型不变（`scripts/snapshot_public_api.py --source-root . --surface fincore` 与 `tests/contracts` 100% 通过）。
  2. **数值精度与摘要一致性**：所有向量化快路径必须与既有实现保持高精度数值等价（`np.allclose(..., rtol=1e-12, atol=1e-12, equal_nan=True)`），其中受逐位锁定契约保护的算子（如 `fincore.factor_analysis.portfolio.positions` 的 `uint64` 位级相等契约、`FactorAnalysisModel.result_fingerprint` SHA-256 摘要契约、`calc_bootstrap` 随机种子抽样序列）必须保持严格一致。
  3. **逐条原子提交**：按优先级 `PERF52-01` → `PERF52-10` 逐条实现、编写精度与性能回归测试、通过 `ruff` / `mypy` / `pytest` 后独立执行 `git commit`，直至全部完成并通过全仓门禁。

## 2. 性能优化清单与优先级矩阵（`P0` → `P1` → `P2`）

| 编号 | 优先级 | 涉及模块与文件 | 瓶颈根因与优化方案 | 实测基线 → 目标参考 | 状态 | 提交记录 |
| --- | --- | --- | --- | --- | --- | --- |
| `PERF52-01` | P0 | `fincore/factor_analysis/performance.py` | 1) `_apply_groupwise_weights` (`factor_weights`) 逐组 Python 循环执行 `result.loc[group.index] = _to_weights(group)`，产生 $O(G \cdot N)$ MultiIndex 查找开销，改为 `groupby.transform` 向量化中心化与绝对值归一；2) `quantile_turnover` 逐日构造 Python `set` 求差集，改为二维宽表布尔错位按位与 `& ~` 批量计算并保留源 `DatetimeIndex` 频率元数据。 | `859.7 ms → ~3 ms` (`w`)；`50.8 ms → ~1.5 ms` (`qt`) | `PENDING` | — |
| `PERF52-02` | P0 | `fincore/factor_analysis/performance.py`, `fincore/factor_analysis/research.py` | 1) `factor_information_coefficient` 在 `groupby` 循环内逐组逐列调用 `Series.corr(method="spearman")`（数千次独立调用且重复对 `factor` 排序），改为按成对有效掩码向量化计算组内秩与中心化内积；2) `research.py` 中 `_evaluate_period` 的逐日 Pearson IC 循环、`iterrows()` 分位表构造与 `_correlation_rows` 逐行 `np.corrcoef` 向量化。 | `1,705.8 ms → ~42 ms` | `PENDING` | — |
| `PERF52-03` | P0 | `fincore/factor_analysis/data.py` | 1) `quantize_factor` 对每个日期/行业分组回调 Python 层 `pd.qcut`，针对整数分位数且 `zero_aware=False` 场景增加无并列边界碰撞的向量化排序分箱快路径（仅在边界存在相等并列值或序列分位点时按组回退 `pd.qcut`，确保与 `pd.qcut` 100% 精确一致）；2) `_period_label` 批量调用一次 `prices_index.get_indexer(factor_dates)` 替代逐日构造单元素 `DatetimeIndex`。 | `1,481.8 ms → ~10 ms` | `PENDING` | — |
| `PERF52-04` | P0 | `fincore/factor_analysis/portfolio.py`, `tests/factor_analysis/test_positions_active_window.py` | `_float64_position_frame_values` 第 55 行硬编码 `if pd.__version__ != "2.2.3": return None`，导致 Pandas 3.x 等环境下 `_positions_float64_fastpath` 100% 退化为逐日 `.loc` + `pd.concat` 慢路径；改为基于连续/转置 `float64` 数组内存布局契约解锁跨版本快路径，并通过全部 `uint64` 位级相等测试。 | `304.2 ms → ~50 ms` | `PENDING` | — |
| `PERF52-05` | P0 | `fincore/portfolio/round_trips.py` | `groupby_consecutive` 在逐标的循环内调用 `groupby(["block_dir", "block_time"]).apply(vwap)` 逐块执行 Python 回调；重构为整表向量化计算 `notional = amount * price`、全局相邻块编码与单次聚合相除，保留零股数 `UserWarning` 与 `NaN` 语义。 | `1,972.8 ms → ~6 ms` | `PENDING` | — |
| `PERF52-06` | P0 | `fincore/metrics/rolling.py` | 1) `roll_up_capture`、`roll_down_capture`、`roll_up_down_capture` 采用 `for i in range(n)` 逐窗 `.iloc` 切片与连乘，改为 $O(T)$ 对数收益前缀和差分向量化（对含 `<= -1.0` 或非有限值窗口保留精确回退），且 `roll_up_down_capture` 仅执行一次序列对齐；2) `roll_annual_volatility` 与 `roll_sortino_ratio` 消除列表推导式滑窗切片，改用 $O(T)$ 滚动矩向量化。 | `1,301.5 ms → ~0.3 ms` (`capture`)；`51.1 ms → ~0.2 ms` (`sortino`) | `PENDING` | — |
| `PERF52-07` | P1 | `fincore/factor_analysis/pit.py`, `fincore/factor_analysis/inference.py` | 1) `materialize_pit_factor` 消除逐评估日全表过滤与重复 `sort_values`（$O(T \cdot L \log L)$），改为预计算 `available_at = max(known_at, effective_from)` 单次稳定排序后调用 `pd.merge_asof`；2) `fama_macbeth` 消除逐日 `.loc[t]` 与 `np.linalg.lstsq`，改为二维掩码矩阵闭式解同时计算全时段截距与斜率。 | `286.4 ms → ~5 ms` (`pit`)；`12.7 ms → ~0.5 ms` (`fm`) | `PENDING` | — |
| `PERF52-08` | P1 | `fincore/factor_analysis/models.py`, `fincore/factor_analysis/analysis.py` | 1) `snapshot_pandas` 对不含 `object` 可变列、无自定义可变 `attrs` 且索引为标准不可变类型的 `Series`/`DataFrame` 直接走原生 `.copy(deep=True)`，仅在存在潜在嵌套可变对象时回退 `pickle` 往返，大幅降低模型构建与渲染属性读取开销；2) `analysis.py` 中 `_analyze_factor(by_group=True)` 预分组切片并复用已计算的分组 IC / 分位收益视图，避免逐组全表扫描与重复入核。 | 属性读取与多行业建模显著提速 `5x～15x` | `PENDING` | — |
| `PERF52-09` | P2 | `fincore/portfolio/transactions.py`, `fincore/metrics/perf_stats.py`, `fincore/report/portfolio/compute.py` | 1) `make_transaction_frame` 对标准扁平 `DataFrame` 输入提供列级向量化校验与 `txn_dollars` 计算快路径，免去 `to_dict("records")` 逐行拆包；2) `perf_stats` 复用已计算的 `ann_ret`/`mdd` 计算 Calmar、合并 `tail_ratio` 与 `value_at_risk` 的分位数扫描；3) `build_portfolio_report` 复用 `RollingMoments` 单遍计算滚动夏普与滚动波动率并共享已计算指标。 | `102.0 ms → ~2.5 ms` (`txn`)；报告构建减少约 35% 重复扫描 | `PENDING` | — |
| `PERF52-10` | P2 | `fincore/metrics/perf_stats.py` | `calc_bootstrap` 与 `perf_stats_bootstrap` 针对内置二维兼容统计核（夏普、年化收益、累计收益、年化波动率、最大回撤、Calmar、Omega、Sortino、偏度、峰度、Tail Ratio、VaR、稳定性、Alpha、Beta）保持 `RandomState.randint` 完全一致的抽样序列，按分块二维 NumPy 矩阵批量求值，彻底消除 `15,000` 次 `Series.iloc[idx].reset_index` 对象构造开销。 | 单指标 `125.2 ms → ~15 ms`；全表 `~1.9 s → ~0.15 s` | `PENDING` | — |

## 3. 执行与门禁验证规程

1. 严格按 `PERF52-01` → `PERF52-10` 顺序推进，每条变更均包含等价性断言（对比原实现或独立参考实现）与边界测试。
2. 每完成一条优化，运行 `ruff format --no-cache`、`ruff check --no-cache`、`mypy` 及对应模块全量 `pytest`，通过后执行独立原子 `git commit`。
3. 10 条全部提交后，执行全仓门禁套件（`ruff`、`mypy`、`bandit`、`check_workflow_integrity.py`、`audit_test_markers.py`、`check_release_consistency.py`、`snapshot_public_api.py`、`tests/contracts`、`tests/packaging` 及全量离线并发/串行测试），回填全部提交 SHA 与实测加速结果并完成收尾提交。
