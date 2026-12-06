# Iteration 51 — Alibaba Open Code Review (`open-code-review-delegate`) Remediation Plan (2026-12-06)

## 1. 审阅基线、范围与 100% 覆盖率核算

- **基线分支 / 提交**：`dev` @ `adb4b92e04b7de7d9b04aa2944cd7ccc915699ca`
- **审阅模式**：阿里云 `open-code-review-delegate`（`alibaba/open-code-review` Delegation Mode），围绕五大规则组（正确性与边界逻辑、并发与生命周期安全、存储与资源卫生、安全与信任边界、性能与可维护性）对全仓受管源码、脚本、工作流与打包配置执行确定性全覆盖审阅，并通过本地 Python 3.12 离线环境（`RuntimeWarning` 升级为错误）逐条复现核实。
- **确定性覆盖率核算（Coverage Accounting）**：
  - `total_files`: `212`（`fincore/` 132 个、`scripts/` 60 个、`.github/` 19 个、`pyproject.toml` 1 个）
  - `reviewed_files`: `211`
  - `skipped_files`: `1`（`fincore/report/assets/echarts.min.js`，跳过原因：`vendored minified third-party asset`）
  - `coverage_rate`: `100.0%`（严格满足 `reviewed_files + skipped_files == total_files`）
- **核心架构与兼容性约束**：
  1. 严格保持 `fincore` 0.5 统一核心公开 API 表面与函数/数据类签名不变（`scripts/snapshot_public_api.py --source-root . --surface fincore` 与 `tests/contracts` 零漂移）。
  2. 严格保持 `[project.optional-dependencies].all` 与功能性 extras 并集一致。
  3. 只保留经源码追踪与运行时复现 100% 确认的真实缺陷与优化项；按优先级（`High` → `Medium` → `Low`）逐条修复、验证、独立 `git commit`。

## 2. 已核实剔除的疑似项（False-Positive Pruning Record）

1. `fincore/factor_analysis/models.py:2968,3030,3039` (`pickle.loads(pickle.dumps(value, protocol=5))`)：**剔除（非漏洞）**。仅对当前进程同一行刚生成的内存字节做深拷贝快照，不接收任何外部或跨信任边界字节流。
2. `fincore/factor_analysis/portfolio.py:158,238` 与 `performance.py:697`（外层周期循环内 `pd.concat`）：**剔除（非性能缺陷）**。每次调用是对预先收集完成的列表做单次横向拼接，循环次数仅为前瞻周期数（通常 1～3 个），不存在逐行 $O(N^2)$ 累积拷贝。
3. `scripts/*.py` 中的 `subprocess.run` 调用：**剔除（非漏洞）**。全部 60 个脚本均采用参数列表形式且 `shell=False`，无命令注入风险。
4. `fincore/metrics/*` 历史 Empyrical 兼容核中的原始 IEEE-754 `inf` 传播：**剔除**。现有契约测试（如 `tests/test_metrics/test_coverage_branches.py:98`）显式锁定了部分底层序列原语的 `inf` 传播语义，强行拦截将破坏既有行为契约。

## 3. 已确认问题清单与分级矩阵（`High` → `Medium` → `Low`）

| 编号 | 规则组 | 严重度 | 涉及文件 | 根因定位与复现触发条件 | 状态 | 提交记录 |
| --- | --- | --- | --- | --- | --- | --- |
| `OCR51-01` | 正确性与边界逻辑 | High | `fincore/attribution/brinson.py` | 1) `BrinsonAttribution.calculate` (`L343-L395`) 未按列名与索引对齐 `weights` 及 `benchmark_returns`，直接按位置 `.iloc[t].to_numpy()` 相乘——当 `weights` 列顺序与 `returns` 相反（如 `["MSFT", "AAPL"]` vs `["AAPL", "MSFT"]`）时，实测主动收益从 `+0.036` 静默翻转为 `-0.036`；空列输入还在 `np.ones(n) / n` 处触发除零；2) `brinson_results` (`L138-L159`) 与 `brinson_cumulative` (`L236-L238`) 在 `if rp.ndim == 1:` 分支内连带执行 `rb = rb[None, :]`，当 `rb` 已是二维 `(1, N)` 时被错误升维成三维，且 `brinson_results` 未校验 `len(periods) == n_periods` 及多期形状一致性。 | `FIXED` | `2752f1a` |
| `OCR51-02` | 并发、确定性与快照隔离 | High | `fincore/runtime/data.py` | 1) `_descriptor` (`L70-L76`) 对 `dtype=object` 的 `np.ndarray` 直接调用 `value.tobytes()` 计算 SHA-256，实测哈希的是 CPython `PyObject*` 内存指针地址而非元素内容（两个值完全相等的字符串对象数组产生不同 `AnalysisSnapshot.digest`），导致 `AnalysisSession` 缓存失效与溯源摘要非确定性；2) `_copy_value` (`L18-L19`) 仅做浅拷贝 `value.copy()`，嵌套可变对象可从外部污染快照，且 `_pandas_descriptor` (`L52`) 遇到不可哈希对象列直接抛 `TypeError`。 | `FIXED` | `f9fd069` |
| `OCR51-03` | 安全与信任边界（CWE-1236） | High | `fincore/report/renderers/xlsx.py` | `write_xlsx` (`L50-L63`) 将报告中的字符串指标、表格单元格、行列标签及序列值直接写入 XLSX，未对以 `=`、`+`、`−`/`-`、`@`、`\t`、`\r` 开头的字符串执行公式逃逸（如 `"=CMD|' /C calc'!A0"`），在 Excel/LibreOffice 打开时存在电子表格公式注入风险（注：仅转义字符串类型，保持负浮点数单元格数值类型不变）。 | `FIXED` | `0174738` |
| `OCR51-04` | 正确性与约束完整性 | High | `fincore/optimization/objectives.py`, `fincore/optimization/frontier.py`, `fincore/optimization/risk_parity.py` | 1) `optimize` (`objectives.py:L79-L104`) 在 `sector_constraints` 指定的行业在资产列表中无匹配项（`idx == []`）且下界 `lo > 0` 时，通过 `if idx:` 静默丢弃该约束并返回违规权重；同时缺少 `lo <= hi`、标量参数有限性（`max_weight`、`min_weight`、`risk_free_rate`、`target_return`、`target_volatility >= 0`）及上下界代数可行性（`n * lb <= 1 <= n * max_weight`）预检；2) `efficient_frontier` 与 `risk_parity` 未拦截 `bool` 或非整数 `n_points`/`max_iter`。 | `FIXED` | `3f1f9ff` |
| `OCR51-05` | 正确性与数值稳定性 | High | `fincore/simulation/base.py`, `fincore/simulation/paths.py`, `fincore/simulation/monte_carlo.py`, `fincore/simulation/scenarios.py` | 1) `validate_returns` (`base.py:L38`)、`estimate_parameters` (`base.py:L130`)、`gbm_from_returns` (`paths.py:L140`) 与 `stress_test` (`scenarios.py:L51`) 仅检查 `np.isnan` 而漏检 `±np.inf`，实测触发 `RuntimeWarning: invalid value encountered in subtract`；2) 单样本 `estimate_parameters` 与单路径 `compute_statistics` (`n_paths=1`) 调用 `np.std(..., ddof=1)` 触发 `RuntimeWarning: Degrees of freedom <= 0`；3) `geometric_brownian_motion` 与 `MonteCarlo.simulate`/`price_paths`/`from_parameters` 未校验 `S0 > 0`、`sigma >= 0`、`T > 0`、`dt > 0`、`n_paths >= 1`、`horizon >= 1`（实测负波动率静默放行、`dt=0` 抛 `ZeroDivisionError`、`horizon=0` 抛 `IndexError`）。 | `FIXED` | `8d1516f` |
| `OCR51-06` | 正确性与性能优化 | Medium | `fincore/attribution/style.py` | 1) `style_analysis` (`L164-L238`) 在 `market_caps` 或 `value_scores` 与 `returns.columns` 无交集时抛 `IndexError: index -1 is out of bounds`，且空 `returns` 触发越界/除零；2) `calculate_regression_attribution` (`L505,L520`) 仅过滤 `np.isnan` 而未过滤 `±np.inf`；3) `calculate_style_tilts` (`L403-L439`) 在双重循环中逐单元格执行 `result_df.loc[returns.index[t], col] = ...`，时间复杂度达 $O(T^2 \cdot N)$、触发 DataFrame 碎片化告警，且在重复日期索引下会覆盖历史行。 | `FIXED` | `a7c6427` |
| `OCR51-07` | 正确性与数值稳定性 | Medium | `fincore/performance/inference.py`, `fincore/performance/returns.py` | 1) `standard_error_of_mean`、`sharpe_standard_error` 与 `sharpe_confidence_interval` (`inference.py:L25-L63`) 仅过滤 `~np.isnan`，遇到 `±np.inf` 或非有限 `risk_free`/`z` 时实测触发 `RuntimeWarning: invalid value encountered in subtract`；2) `twr` (`returns.py:L32-L34`) 在含 `-1.0` 与 `np.inf` 时触发 `RuntimeWarning: invalid value encountered in reduce`。 | `FIXED` | `e479796` |
| `OCR51-08` | 资源与内存卫生 | Medium | `fincore/report/renderers/matplotlib.py`, `fincore/viz/matplotlib_backend.py` | 1) `render_matplotlib` (`report/renderers/matplotlib.py:L37-L61`) 在多序列循环中途抛异常时，既未关闭当前新建 `figure`，也未调用 `bundle.close()` 释放前序已创建的 `Figure`，实测泄漏全局 `plt.get_fignums()` 句柄；2) `MatplotlibBackend` (`viz/matplotlib_backend.py:L39-L157`) 在 `ax is None` 自动创建 `subplots` 后若绘图抛错，同样泄漏全局 `Figure` 句柄。 | `FIXED` | `d597194` |
| `OCR51-09` | 契约校验与 IEEE-754 陷阱 | Medium | `fincore/data/contracts.py`, `fincore/portfolio/capacity.py`, `fincore/exceptions.py`, `fincore/metrics/_rolling.py` | 1) `RequestPolicy` (`data/contracts.py:L31-L36`) 与 `CapacityConfig` (`portfolio/capacity.py:L29-L38`) 使用 `<= 0` 比较浮点数且未排除 `bool`，由于 `NaN <= 0` 为 `False` 且 `isinstance(True, int)` 为 `True`，实测放行 `NaN`/`+inf` 超时与资金规模以及布尔型重试次数/窗口参数；2) `ensure_not_nan` (`exceptions.py:L505`) 仅检查 `isinstance(value, float)`，漏检 `np.float32(np.nan)` 等 NumPy 浮点标量，`safe_divide`/`safe_sqrt` 未排除 `bool`；3) `rolling_window` (`metrics/_rolling.py:L14`) 放行 `window=True`。 | `FIXED` | `2683fd5` |
| `OCR51-10` | 性能优化与参数边界 | Low | `fincore/portfolio/round_trips.py`, `fincore/factor_analysis/data.py`, `fincore/factor_analysis/analysis.py`, `fincore/factor_analysis/calendar.py`, `fincore/factor_analysis/performance.py` | 1) `add_closing_transactions` (`round_trips.py:L349-L368`) 在逐标的循环内反复全表扫描 `transactions[transactions.symbol == sym]` 并执行 `pd.concat([closed_txns, closing_txn])`，产生 $O(K \cdot M + K^2)$ 拷贝开销；2) `factor_analysis` 多处整数/数值入参校验（`periods`、`N`、`period`、`before`/`after`、`event_before`/`event_after`、`zero_aware_bucket`、`max_loss`、`filter_zscore`、`portfolio_capital`）未排除 `bool`（Python 中 `bool` 是 `int` 子类），静默将 `True`/`False` 当作 `1`/`0` 执行。 | `FIXED` | `45abf7d` |

## 4. 执行与验证规程

1. 严格按 `OCR51-01` → `OCR51-02` → `OCR51-03` → `OCR51-04` → `OCR51-05` → `OCR51-06` → `OCR51-07` → `OCR51-08` → `OCR51-09` → `OCR51-10` 顺序推进。
2. 每完成一条修复，立即编写或补充对应的确定性回归测试，运行 `pytest`、`ruff check --no-cache`、`ruff format --no-cache --check` 与 `mypy`，全部通过后执行独立原子 `git commit`（仅暂存该条涉及的目标文件与回归测试文件）。
3. 全部 10 条修复并提交完毕后，运行全仓门禁套件（`ruff`、`mypy`、`bandit`、`check_workflow_integrity.py`、`audit_test_markers.py`、`check_release_consistency.py`、`snapshot_public_api.py`、`tests/contracts`、`tests/packaging` 及全量离线单元/串行/集成测试），将提交 SHA 与门禁结果回填至本计划并执行最终收尾提交。

## 5. 全仓门禁最终验证结果（2026-12-06）

- **`ruff check --no-cache .`**：`All checks passed!`（0 违规）
- **`ruff format --no-cache --check fincore tests scripts`**：`473 files already formatted`（0 差异）
- **`mypy fincore --ignore-missing-imports`**：`Success: no issues found in 130 source files`
- **`bandit -r fincore/ -c pyproject.toml -q`**：0 告警
- **`scripts/check_workflow_integrity.py`**：`workflow integrity is valid (5 files).`
- **`scripts/audit_test_markers.py`**：`2200 tests collected`、`integration markers: 0 violation(s)`、`marker audit OK`
- **`scripts/check_release_consistency.py`**：`Release consistency: OK`
- **`scripts/snapshot_public_api.py --source-root . --surface fincore` & `pytest tests/contracts tests/packaging`**：`62 passed`（公开 API 表面与 extras 并集契约零漂移）
- **全量离线并发测试（`-n 4 --dist loadfile`）**：`2038 passed, 19 skipped, 0 failed`
- **串行与离线集成测试（`serial or integration_offline`）**：`4 passed, 0 failed`
