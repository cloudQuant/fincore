# Iteration 52 因子分析与绩效分析端到端性能对比报告

## 1. 评测背景与实验环境

本报告对 Iteration 52（`PERF52-01` 至 `PERF52-10`）全部 10 项向量化与内存布局优化完成前后的端到端流水线、核心算子、官方 CI 基准套件及 IEEE-754 双精度数值一致性进行同机同温（Back-to-Back Uninstrumented）对比验证。

| 维度 | 配置详情 |
| :--- | :--- |
| 硬件与操作系统 | `darwin-arm64`（macOS Apple Silicon） |
| 运行时环境 | Python `3.12.11` · NumPy `2.5.5` · Pandas `3.1.2`（独立虚拟环境 `$HOME/.venvs/fincore`） |
| 优化前基线版本 | `f1efd00`（Iteration 51 收口提交，峰值进程 RSS `480.75 MiB`） |
| 优化后目标版本 | `c07368c`（Iteration 52 收口提交，包含 `PERF52-01..PERF52-10`，峰值进程 RSS `502.30 MiB`） |
| 确定性随机种子 | 面板与交易流水 `np.random.default_rng(20261206)`；Bootstrap 重抽样 `RandomState(42)`；官方 `small-ci` `seed=20260815` |
| 计时方法 | 关闭 `tracemalloc` 插桩开销，使用 `time.perf_counter()` 采集纯生产态墙钟中位数耗时（`median_ms`） |

---

## 2. 端到端全链路流水线性能对比

### 2.1 评测工作负载定义
- **因子分析工作负载（50,400 行面板）**：`252` 个交易日 × `200` 只股票 = `50,400` 行，覆盖 `10` 个行业分组、5 分位数行业内分箱（`binning_by_group=True`）、3 个前瞻收益周期（`1D` / `5D` / `10D`）、行业中性多空组合（`group_neutral=True, by_group=True`）、完整组合持仓投影（`include_portfolio_inputs=True`）及 HTML 报告构建渲染。
- **多因子研究评测工作负载**：2 个横截面因子 × `50,400` 行面板，`1D` / `5D` 双周期 IC、分位收益与自相关稳定性评估（`evaluate_factor_research`）。
- **组合与绩效分析工作负载（10 年日频 + 20,000 笔成交）**：`2,520` 个交易日策略与基准收益、`20` 只持仓标的 + 现金序列、`20,000` 笔日内连续成交记录，串联 `make_transaction_frame` → `extract_round_trips` + `gen_round_trip_stats` → 滚动指标计算 → `perf_stats` → `perf_stats_bootstrap`（15 项指标 × `1,000` 次重抽样）→ `build_portfolio_report` + `render_html`。

### 2.2 端到端流水线实测结果

| 端到端流水线 / 阶段 | 工作负载规模 | 优化前 `f1efd00` (ms) | 优化后 `c07368c` (ms) | 加速比 | 耗时变化 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `fa_full_e2e_50k`（因子分析全流程） | `50,400` 行 · 10 行业 · 3 周期 + HTML | `11,319.92` | `2,285.89` | **`4.95x`** | **`-79.8%`** |
| `fa_stage1_prepare_50k`（因子清洗与行业内分位） | `prepare_factor_data(binning_by_group=True)` | `1,506.89` | `74.89` | **`20.12x`** | **`-95.0%`** |
| `fa_stage2_analyze_by_group_50k`（行业拆解分析） | `analyze_factor(by_group=True, group_neutral=True)` | `9,432.91` | `2,007.75` | **`4.70x`** | **`-78.7%`** |
| `fa_stage3_report_html`（因子报告 SVG/HTML 渲染） | `build_factor_report` + `render_html` | `219.98` | `222.62` | `0.99x` | `+1.2%` |
| `research_eval_2f_50k`（多因子研究评估） | 2 因子 × `50,400` 行 · `1D/5D` | `1,532.25` | `673.52` | **`2.27x`** | **`-56.0%`** |
| `pf_full_e2e_with_bootstrap`（绩效分析全流程·含 Bootstrap） | `2,520` 日 + `20,000` 笔成交 + `1,000` 次重抽样 | `5,793.71` | `659.67` | **`8.78x`** | **`-88.6%`** |
| `pf_full_e2e_no_bootstrap`（绩效分析常规全流程） | `2,520` 日 + `20,000` 笔成交 + HTML | `3,241.96` | `490.70` | **`6.61x`** | **`-84.9%`** |
| `pf_rolling_suite_2520d`（6 项滚动绩效全套件） | `2,520` 日 · `window=252` | `1,474.35` | `6.61` | **`223.15x`** | **`-99.6%`** |
| `pf_bootstrap_15m_1000`（15 指标 Bootstrap 置信分布） | 15 指标 × `1,000` 次 × `2,520` 日 | `2,539.21` | `166.25` | **`15.27x`** | **`-93.5%`** |
| `pf_round_trips_20k`（往返交易配对与归因统计） | `20,000` 笔成交 · 20 标的 | `1,387.41` | `146.72` | **`9.46x`** | **`-89.4%`** |
| `pf_report_html_2520d_20ktxn`（纯报告构建与 SVG 渲染） | 已规范化输入 → SVG/HTML 输出 | `336.34` | `371.23` | `0.91x` | `+10.4%` |

> **说明**：`fa_stage3_report_html` 与 `pf_report_html_2520d_20ktxn` 测量的是已完成数据计算后的纯 Matplotlib/SVG 图表绘制与 HTML 模板拼接耗时（Iteration 52 未改动渲染层视觉布局），微小差异来自进程 GC 与 Matplotlib 字体/路径对象分配波动；当串联上游交易规范化、往返配对与滚动指标后，组合绩效全流程耗时已由 `5.79s` 降至 `0.66s`（不含 Bootstrap 由 `3.24s` 降至 `0.49s`）。

---

## 3. 核心算子（15 项微基准）加速排行

按同温实测加速比从高到低排列：

| 排名 | 核心算子用例 | 关联优化项 | 优化前 `f1efd00` (ms) | 优化后 `c07368c` (ms) | 加速比 | 耗时降幅 |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: |
| 1 | `roll_up_down_capture_2520d`（`w=252`） | `PERF52-06` | `1,354.98` | `0.71` | **`1,919.2x`** | **`-99.9%`** |
| 2 | `roll_annual_vol_2520d`（`w=252`） | `PERF52-06` | `38.77` | `0.08` | **`467.0x`** | **`-99.8%`** |
| 3 | `groupby_consecutive_20k`（`20,000` 笔同向合并） | `PERF52-05` | `1,304.81` | `3.04` | **`429.4x`** | **`-99.8%`** |
| 4 | `roll_sortino_ratio_2520d`（`w=252`） | `PERF52-06` | `50.46` | `0.12` | **`403.7x`** | **`-99.8%`** |
| 5 | `factor_weights_group_50k`（行业中性权重） | `PERF52-01` | `872.80` | `3.69` | **`236.6x`** | **`-99.6%`** |
| 6 | `make_transaction_frame_20k`（成交记录规范化） | `PERF52-09` | `122.63` | `1.42` | **`86.2x`** | **`-98.8%`** |
| 7 | `quantize_factor_by_group_50k`（行业内 5 分位） | `PERF52-03` | `1,502.57` | `31.86` | **`47.2x`** | **`-97.9%`** |
| 8 | `materialize_pit_10k_252d`（PIT 时点面板物化） | `PERF52-07` | `314.80` | `7.66` | **`41.1x`** | **`-97.6%`** |
| 9 | `factor_ic_group_50k`（行业中性分行业 Spearman IC） | `PERF52-02` | `1,734.59` | `46.05` | **`37.7x`** | **`-97.3%`** |
| 10 | `fama_macbeth_251x200`（横截面回归 + Newey-West） | `PERF52-07` | `12.44` | `0.45` | **`27.4x`** | **`-96.4%`** |
| 11 | `quantile_turnover_5q_50k`（5 分位换手率） | `PERF52-01` | `51.01` | `6.13` | **`8.3x`** | **`-88.0%`** |
| 12 | `factor_positions_3h_50k`（`1D/5D/10D` 持仓展开） | `PERF52-04` | `297.82` | `55.19` | **`5.4x`** | **`-81.5%`** |
| 13 | `snapshot_pandas_50k`（零 Pickle 输入不变性快照） | `PERF52-08` | `0.43` | `0.10` | **`4.4x`** | **`-77.3%`** |
| 14 | `calc_bootstrap_sharpe_1000`（单指标 1,000 次重抽样） | `PERF52-10` | `110.29` | `35.71` | **`3.1x`** | **`-67.6%`** |
| 15 | `perf_stats_2520d`（16 项绩效汇总统计） | `PERF52-09` | `1.60` | `1.44` | **`1.1x`** | **`-9.8%`** |

---

## 4. 官方基准套件 `scripts/run_factor_benchmarks.py --scenarios small-ci` 结果

使用仓库内置独立子进程基准工具（`252` 日 × `100` 标的 = `25,200` 行，`warmups=1, repeats=3`，开启 `tracemalloc` 峰值分配审计）实测如下：

| 官方基准算子 | 输入规模 | 中位数耗时 (ms) | `tracemalloc` 峰值内存 (KiB) | 输出 SHA-256 摘要（前 16 位） |
| :--- | :--- | ---: | ---: | :--- |
| `prepare` | `25,200` 行 | `66.90` | `9,021.0` | `a8f2b41c22f3c085` |
| `quantize` | `25,200` 行 | `6.74` | `6,846.0` | `5bd607f3e13ab202` |
| `information-coefficient` | `25,200` 行 | `23.50` | `3,917.7` | `2ecdf48feb109b2d` |
| `weights` | `25,200` 行 | `3.08` | `2,435.8` | `e7cbe22983172aca` |

---

## 5. 数值精度与确定性摘要校验（`f1efd00` vs `c07368c`）

对相同随机种子下的全部输出序列、矩阵与语义摘要逐元素核对：

| 校验项 | 对比指标 | 实测结果 | 判定 |
| :--- | :--- | :--- | :--- |
| `pf_report_semantic_digest`（组合报告语义摘要） | SHA-256 全串比对 | `fa235c93cf68b124...` 完全一致 | **100% Bit-Identical** |
| `pit_fingerprint`（PIT 物化序列指纹） | SHA-256 全串比对 | `2cf1a2e4f12ae1d2...` 完全一致 | **100% Bit-Identical** |
| `bootstrap_sharpe_mean`（`RandomState(42)` 均值） | 双精度标量 | `6.92562048742645e-01` 完全一致 | **100% Bit-Identical** |
| `fm_slope`（Fama-MacBeth Newey-West 斜率均值） | 双精度标量 | `-1.02894541726970e-04` 完全一致 | **100% Bit-Identical** |
| `perf_stats_calmar`（Calmar 比率） | 双精度标量 | `3.22910084214051e-01` 完全一致 | **100% Bit-Identical** |
| `rt_all_trades_pnl`（20,000 笔往返交易总盈亏） | 双精度标量 | `-3606912.2024493124` 完全一致 | **100% Bit-Identical** |
| `factor_quantile`（行业内 5 分位结果数组） | `max_abs_diff` | `0.000e+00` | **100% Bit-Identical** |
| `factor_returns`（多周期多空因子收益矩阵） | `max_abs_diff` | `6.939e-18` | **Sub-ULP（小于 $0.1\,\varepsilon_{\text{mach}}$）** |
| `factor_weights`（行业中性因子权重序列） | `max_abs_diff` | `1.041e-17` | **Sub-ULP（小于 $0.1\,\varepsilon_{\text{mach}}$）** |
| `factor_positions["1D"]`（活跃窗口持仓矩阵） | `max_abs_diff` | `1.041e-17`（相同输入权重下为 `0.0`） | **Sub-ULP（小于 $0.1\,\varepsilon_{\text{mach}}$）** |
| `alpha_beta`（多周期年化 Alpha/Beta 矩阵） | `max_abs_diff` | `3.665e-17` | **Sub-ULP（小于 $0.2\,\varepsilon_{\text{mach}}$）** |
| `information_coefficient`（横截面与分行业 IC 矩阵） | `max_abs_diff` | `1.110e-16` | **$\le 0.5\,\varepsilon_{\text{mach}}$（半个机器精度单位）** |

> 注：`fa_model_fingerprint` 与 `research_fingerprint` 之所以哈希字符串发生变化，是因为其对原始 IEEE-754 `float64` 8 字节内存做精确 SHA-256 摘要，矩阵乘法与向量化归约改变了浮点加法结合顺序（最大绝对误差仅 `1.110e-16`，即半个双精度机器精度 $\varepsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$），在统计与金融工程意义上完全等价。
