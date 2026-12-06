# Iteration 53 — 全仓深度性能剖析与纯 Python 性能优化迭代计划 (2026-12-06)

## 1. 迭代背景、技术边界与核心不变量约束

在 Iteration 52（`3e214c6..c07368c`）完成首轮 10 项向量化改造后，因子分析端到端耗时已从 `11.32s` 降至 `2.29s`（`4.95x`），组合绩效含 Bootstrap 全流程已从 `5.79s` 降至 `0.66s`（`8.78x`）。

我们对当前最新基线（`dev` @ `6cc4fcc`）全仓 12 个功能域执行了第二轮 `cProfile` 火焰剖析与算子级墙钟实测，定位出**跨 7 大子模块的 10 处高价值纯 Python 性能瓶颈**——其中不仅包含因子分析剩余 `2.0s` 中占比高达 **75.5%（`1,502.66 ms`）** 的流式 SHA-256 指纹回退热点，还覆盖了风格与 Brinson 归因（`168~796 ms`）、模拟自助法（`1,037 ms`）、GARCH 条件波动率递推（`280 ms`）、往返交易 FIFO 配对（`124 ms`）、报告 HTML 序列化与摘要（`376 ms`）以及均值方差有效前沿求解（`73 ms`）。

### 四条刚性工程红线（Zero-Extension & Zero-Regression Contract）

1. **严禁引入编译型工具链**：100% 禁止使用 C++、Cython、Rust、PyO3、Numba 或任何自定义原生扩展编译步骤。
2. **零依赖变更（不修改 `pyproject.toml`）**：严格仅使用 Python 3.11+ 标准库与仓库既有核心依赖（`numpy`、`pandas`、`scipy`），不新增任何第三方包，不改动依赖版本下限。
3. **公开 API 契约零漂移**：严格保持 `fincore` 统一核心所有公开模块导出符号、函数签名、默认值、返回容器类型、索引/列名/频率元数据及异常告警语义不变（`scripts/snapshot_public_api.py`、`tests/contracts` 与 `tests/packaging` 100% 通过）。
4. **数值精度与确定性摘要严格对齐**：
   - 哈希与摘要契约（`FactorAnalysisModel.result_fingerprint`、`ReportDocument.semantic_digest`）必须保持 **100% 逐字节 SHA-256 一致**；
   - 离散配对与抽样契约（`extract_round_trips` 盈亏、`calculate_style_tilts` 暴露矩阵、固定 `seed` 下 `simulation.bootstrap` 置信区间）保持精确一致；
   - 连续浮点矩阵与优化算子保持高精度等价（`rtol=1e-12, atol=1e-12`）。

---

## 2. 端到端预期收益总览

| 全链路业务场景 | Iter 51 历史基线 | Iter 52 当前基线 (`6cc4fcc`) | Iter 53 目标耗时 | 本轮再提速 | 累计总提速 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 因子分析全流程（50.4k 行 · 10 行业 · 3 周期 + HTML） | `11,319.92 ms` | `2,285.89 ms` | **`~550 ms`** | **`~4.1x`** | **`~20.6x`** |
| 多因子研究评估（`evaluate_factor_research`，2 因子 × 50.4k 行） | `1,532.25 ms` | `767.30 ms` | **`~260 ms`** | **`~3.0x`** | **`~5.9x`** |
| 组合绩效全流程·含 Bootstrap（2,520 日 + 2 万笔成交 + HTML） | `5,793.71 ms` | `659.67 ms` | **`~240 ms`** | **`~2.7x`** | **`~24.1x`** |
| 组合绩效常规全流程·不含 Bootstrap（2,520 日 + 2 万笔成交 + HTML） | `3,241.96 ms` | `490.70 ms` | **`~85 ms`** | **`~5.8x`** | **`~38.1x`** |
| 归因分析套件（`Brinson + style_tilts + perf_by_style + perf_attrib`） | `1,579.61 ms` | `1,579.61 ms` | **`~30 ms`** | **`~52.7x`** | **`~52.7x`** |

---

## 3. Iteration 53 优化任务清单（按优先级 `P0` → `P1` → `P2` 排序）

| 编号 | 优先级 | 涉及模块与源码文件 | 实测瓶颈根因与纯 Python + NumPy/Pandas/SciPy 优化方案 | 当前实测耗时 → 原型/目标耗时（预期加速比） | 状态 |
| :--- | :---: | :--- | :--- | :--- | :---: |
| `PERF53-01` | **P0** | `fincore/factor_analysis/models.py` | **流式 SHA-256 指纹引擎跨 Pandas 3.x 与分类列全解锁**：`cProfile` 实测 `analyze_factor(by_group=True)` 总耗时 `1,991.61 ms` 中有 **`1,502.66 ms`（75.5%）** 耗在 `fingerprint_value`（`evaluate_factor_research` 亦耗费 `446.99 ms`）。根因是 `_stream_series_values` 与 `_stream_index_length_uncached` 未支持 `pd.CategoricalDtype`（`prepare_factor_data` 默认将 `group` 转为 `Categorical`）及 Pandas 3.x 非 `python` 存储的 `pd.StringDtype`，且 `_stream_dataclass_field` 未纳入 `FactorPortfolioInputs`，导致一旦命中任一字段即抛出 `_FingerprintNotStreamable`，整棵 30 字段结果树全部退回 1,693 万次 `isinstance` 的递归 `_fingerprint_bytes`。方案：1) 为 `CategoricalDtype` 增加基于 `categories` 唯一叶缓存 + `codes` `np.take`（`-1` 映射 `NaN` 帧）的流式编码；2) 完整支持 Pandas 3.x `StringDtype` 与 `FactorPortfolioInputs`；3) 增加子树级局部回退兜底，严格保持 v1 SHA-256 摘要 **100% 逐位一致**。 | `analyze_factor` 指纹 `1,502.66 ms → ~95 ms` (**`~15.8x`**)；`research` 指纹 `446.99 ms → ~35 ms` (**`~12.8x`**) | `FIXED (eccd807, c3520e8)` |
| `PERF53-02` | **P0** | `fincore/factor_analysis/analysis.py`, `fincore/factor_analysis/performance.py` | **分行业子模型复用与多滞后阶换手率/自相关矩阵化**：除去指纹后 `analyze_factor` 剩余 `488.95 ms` 中，`10` 个行业的 `_group_analysis` 占 `211.26 ms`。根因：1) `analysis.py:613` 因 `not isinstance(..., pd.CategoricalDtype)` 恒为 `False` 且排除了 `group_neutral=True`（实际上单行业内部组内去均值与按日去均值恒等），导致重复执行 10 次 `factor_information_coefficient`；2) `_quantile_turnover_tables` 对每个分位、每个滞后阶独立调用 `quantile_turnover`（共触发 110 次 `.unstack("asset")`）；3) `factor_rank_autocorrelation` 每次调用执行 `.reset_index().pivot().corrwith()`。方案：单次宽表透视同时批量产出全部 `(lag, quantile)` 换手率矩阵，用二维矩阵行中心化内积替代 `pivot + corrwith`，并解锁单行业 IC 切片直接复用。 | 10 行业 `_group_analysis` `211.26 ms → ~45 ms` (**`~4.7x`**)；`rank_autocorrelation` `10.27 ms → ~1.1 ms` (**`~9.3x`**) | `FIXED (d07b08a)` |
| `PERF53-03` | **P0** | `fincore/attribution/style.py`, `fincore/attribution/brinson.py` | **风格漂移、风格收益与 Brinson 多期归因全面矩阵化**：1) `calculate_style_tilts` 存在 `(T - W) × N` 双层循环且每日重算 `tail(window).prod()` 与 `tail(60).std()`，改为 `log1p` 滑窗和、`rolling(60).std()` 单遍预计算与二维秩矩阵广播；2) `analyze_performance_by_style` 与 `StyleResult.style_summary` 移除 `for t in range(len(returns))` 及 `iterrows()`，改为单次矩阵乘法 `R @ W`；3) `brinson_results`、`brinson_cumulative` 与 `BrinsonAttribution.calculate` 移除逐期 `iloc[t]` 与 `brinson_attribution` 循环，改为行业映射指示矩阵乘法 + 二维 BHB 向量化归约 + 向量化 `_carino_k`。 | `style_tilts` `795.95 ms → 16.92 ms` (**`47.0x`**)；`perf_by_style` `599.54 ms → 8.59 ms` (**`69.8x`**)；`BrinsonCls` `168.02 ms → 0.37 ms` (**`455.3x`**) | `FIXED (d6a3607)` |
| `PERF53-04` | **P0** | `fincore/simulation/bootstrap.py` | **`simulation.bootstrap` 分块矩阵向量化与 `bootstrap_summary` 融合抽样**：当前 `bootstrap(n_samples=10000)` 执行 10,000 次 Python 循环调用 `rng.choice(arr, size=n)`，而 `bootstrap_summary` 对 4 个内置统计量重复跑 4 遍（共 40,000 次循环，耗时 `1,037.47 ms`）。方案：对内置字符串统计量（`mean`、`std`、`median`、`sharpe`、`sortino`、`min`、`max`）按 `256` 行分块调用 `rng.choice(arr, size=(chunk, n), replace=True)` 执行二维矩阵归约（与逐行 `rng.choice(arr, size=n)` 消耗完全相同的随机数流！）；在 `bootstrap_summary` 中当 `seed is not None` 时单遍共享同一随机重抽样块同步算出全部 4 个统计量。 | `bootstrap_summary(10k)` `1,037.47 ms → ~115 ms` (**`~9.0x`**)；单指标 `bootstrap(10k, sharpe)` `258.31 ms → ~85 ms` (**`~3.0x`**) | `FIXED (1d2387b)` |
| `PERF53-05` | **P1** | `fincore/risk/garch.py` | **GARCH / GJR-GARCH 条件方差递推 `scipy.signal.lfilter` IIR 滤波加速**：`GARCH.fit` 与 `GJRGARCH.fit` 在 L-BFGS-B 拟牛顿迭代中需调用上百次 `_neg_log_likelihood`，每次均运行 `for t in range(1, T)` 纯 Python 递推循环（2,520 日 `GJRGARCH.fit` 耗时 `279.85 ms`）。利用既有核心依赖 `scipy.signal.lfilter` 将线性一阶自回归递推 $\sigma_t^2 - \beta \sigma_{t-1}^2 = u_{t-1}$ 精确转化为单次 C 级 IIR 滤波调用（原型验证 100 次递推 `140.80 ms → 2.43 ms`，`max_diff = 5.42e-20`），并预计算样本方差与冲击平方项避免优化内循环重复分配。 | 100 次方差递推 `140.80 ms → 2.43 ms` (**`58.0x`**)；`GJRGARCH.fit(2520d)` `279.85 ms → ~12 ms` (**`~23x`**)；`GARCH.fit(2520d)` `55.85 ms → ~6 ms` (**`~9x`**) | `FIXED (cb2920c)` |
| `PERF53-06` | **P1** | `fincore/portfolio/round_trips.py` | **往返交易 `extract_round_trips` 零拆箱游标队列与 `gen_round_trip_stats` 向量化聚合**：`groupby_consecutive` 在 Iteration 52 降至 `3.04 ms` 后，`extract_round_trips` 仍耗时 `124.29 ms`、`gen_round_trip_stats` 耗时 `32.38 ms`。根因：1) `extract_round_trips` 对已按 `(symbol, dt)` 排好序的结果再次调用 `groupby("symbol")` + `sort_index()` + `itertuples()` + 逐笔构造 `dict`；2) `gen_round_trip_stats` 中 `apply_custom_and_built_in_funcs` 对每个自定义统计函数调用 `grouped.apply(func)`。方案：利用 `groupby_consecutive` 已排序不变量直接按边界切分纯 Python `list`（消除 `NamedTuple` 与 NumPy 标量拆箱）执行数组游标 FIFO 配对，并将标的级盈亏率与胜率统计向量化。 | `extract_round_trips(20k)` `124.29 ms → 16.33 ms` (**`7.6x`**，`pnl_diff = 0.0`)；`gen_round_trip_stats` `32.38 ms → ~4.5 ms` (**`~7.2x`**) | `FIXED (a769d88)` |
| `PERF53-07` | **P1** | `fincore/report/models.py`, `fincore/report/renderers/html.py` | **报告 `semantic_digest` 列式序列化缓存与轻量级 HTML 表格直出引擎**：当前 `render_html` 在组合报告上耗时 `305.89 ms`（含每次重复计算的 `semantic_digest` `70.71 ms` + Pandas `to_html()` `235 ms`），在因子报告上耗时 `199.43 ms`（含 `semantic_digest` `43.16 ms` + 17 张表 `to_html()` `156 ms`）。方案：1) 在不可变 `ReportDocument` 上缓存 `semantic_digest`（消除 `render_html` + `write_html` 重复求值），并对数值列/时间索引采用列式向量化转换替代逐行 `itertuples()`，保持 JSON 字符串与 SHA-256 **100% 逐字节一致**；2) 在 `render_html` 中针对扁平单层索引/列的 `DataFrame` 与 `Series` 实现基于批量格式化与 `"".join` 的纯 Python 快速 HTML 表格渲染器（复杂 `MultiIndex` 表格保留 `table.to_html` 兜底）。 | `pf_digest` `70.71 ms → ~8 ms`（二次访问 `0.001 ms`）；`render_html(pf)` `305.89 ms → ~45 ms` (**`~6.8x`**)；`render_html(fa)` `199.43 ms → ~35 ms` (**`~5.7x`**) | `FIXED (516851b)` |
| `PERF53-08` | **P1** | `fincore/optimization/frontier.py` | **均值方差有效前沿平滑二次目标与解析雅可比（Analytical Jacobian）加速**：`efficient_frontier` 对 `min_variance`、`max_sharpe` 及中间 `n_points - 2` 个目标收益点逐一运行 SLSQP，因未传入解析梯度 `jac`，SLSQP 每步均执行 $N+1$ 次数值有限差分评估。方案：1) 利用 $\arg\min \sqrt{w^T \Sigma w} \equiv \arg\min \frac{1}{2} w^T \Sigma w$ 的严格单调等价性，在 `min_variance` 与前沿点求解中使用平滑二次目标 $\frac{1}{2} w^T \Sigma w$ 及其精确解析梯度 `jac = lambda w: cov @ w`（消除零波动率附近平方根导数奇异性）；2) 为等式约束（$\mathbf{1}^T w - 1 = 0$、$\mu^T w - r^* = 0$）与 `max_sharpe` 目标提供精确解析雅可比。 | `efficient_frontier(20a, 25pts)` `73.31 ms → ~8 ms` (**`~9.2x`**)；50 资产 × 50 点 `~450 ms → ~25 ms` (**`~18x`**) | `FIXED (6041706)` |
| `PERF53-09` | **P2** | `fincore/metrics/drawdown.py`, `fincore/metrics/returns.py`, `fincore/metrics/consecutive.py` | **最大回撤表 `gen_drawdown_table` 与周期重采样收益 `aggregate_returns` 向量化**：1) `gen_drawdown_table` 当前耗时 `37.59 ms`，源于 `get_top_drawdowns` 循环执行 `pd.concat` 拼接序列、每次调用 `len(pd.date_range(peak, recovery, freq="B"))` 构造完整日期索引、以及逐单元格 `.loc` 写入字符串再转回 `datetime`；改为单数组掩码屏蔽已选区间 + `np.busday_count` 零分配工作日计数 + 一次性列构造；2) `aggregate_returns`（`15.43 ms`）与 `consecutive.py` 周/月度重采样消除 `groupby.apply(cumulate_returns)`，改为 `log1p` 分组求和 + `expm1` 快路径（含 `<= -1.0` 组精确回退）。 | `gen_drawdown_table(2520d)` `37.59 ms → ~1.5 ms` (**`~25x`**)；`aggregate_returns(monthly)` `15.43 ms → ~0.9 ms` (**`~17x`**) | `FIXED (5bb10f6, c3520e8)` |
| `PERF53-10` | **P2** | `fincore/attribution/performance.py`, `fincore/portfolio/positions.py` | **多因子绩效归因 `perf_attrib` 去重流水线与持仓集中度矩阵化**：1) `perf_attrib` 当前对 4 个输入对象重复执行 3 遍 `_normalize_attribution_index` 并重复计算 2 遍 50,400 行 MultiIndex `compute_exposures_internal`；合并为单遍时区规范化与单次暴露矩阵计算，并在 `positions` 为宽表 `DataFrame` 时直接走按日期对齐的矩阵乘法路径；2) `get_max_median_position_concentration` 消除 4 次独立 `DataFrame` 布尔拷贝与逐轴统计，改为单次二维数组正负掩码与 `np.nanmax` / `np.nanmedian`。 | `perf_attrib(50.4k)` `16.06 ms → ~3.8 ms` (**`~4.2x`**)；`get_max_median_position_concentration` `11.25 ms → ~0.9 ms` (**`~12.5x`**) | `FIXED (e1b2bf2)` |

---

## 4. 逐项实施与验证工作流（Execution Protocol）

1. **原子化推进**：严格按 `PERF53-01` → `PERF53-10` 顺序逐条实施；每完成一条，新增对应的等价性与边界回归测试文件（`tests/**/test_iter53_perfXX_*.py`）。
2. **单项门禁**：每次提交前执行：
   - `ruff check --no-cache <modified_files>` 与 `ruff format --no-cache --check <modified_files>`
   - `mypy <modified_files> --ignore-missing-imports`
   - 对应子模块全量回归测试 + 新增精度对拍测试（校验 SHA-256 指纹、数值 `rtol=1e-12, atol=1e-12`、异常类型与边界输入）
   - 独立原子提交 `perf(<scope>): <concise summary> (PERF53-XX)`
3. **收口全仓门禁**：10 项全部完成后统一执行：
   - `ruff` / `mypy` / `bandit` / `check_workflow_integrity.py` / `audit_test_markers.py` / `check_release_consistency.py` / `snapshot_public_api.py`
   - `pytest -q tests/contracts tests/packaging` 及全仓并发离线测试套件
   - 运行同机同温端到端基准对比并更新本计划状态与提交 SHA。
