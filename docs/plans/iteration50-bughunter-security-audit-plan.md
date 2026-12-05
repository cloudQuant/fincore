# Iteration 50 — BugHunter & Security Audit Remediation Plan (2026-12-05)

## 1. 基线与审计范围

- **基线分支 / 提交**：`dev` @ `3e9ef205ef2023f92e89fddd1052d46b16429c64`
- **审计方法**：结合 `claude-bughunter`（契约映射、状态与持久化追踪、并发与生命周期检查、边界值探测、可复现回归验证）与 `security-audit-skill`（信任边界梳理、凭证脱敏、HTML/JS/XLSX 注入防护、浏览器渲染网络隔离、GitHub Actions 最小权限与供应链加固）对 `fincore/` 全量 13 个领域子包、`pyproject.toml`、`scripts/` 及 `.github/workflows/` 进行系统性审计。
- **核心架构不变量**：
  1. 严格保持 `fincore` 0.5 统一核心公开契约（不引入任何已移除的 0.4 兼容层符号或根命名空间别名，`snapshot_public_api.py --surface fincore` 零漂移）。
  2. 保持 `[project.optional-dependencies].all` 与功能性 extras 并集完全一致（`tests/packaging/test_extras_union.py` 门禁）。
  3. 保持 `factor_analysis` v1 流式指纹与 legacy `_fingerprint_bytes` 字节级完全一致。
  4. 遵循“修复一个、验证一个、原子提交一个”的迭代推进准则，每次提交仅暂存当前问题涉及的明确文件路径。

## 2. 问题清单与分级矩阵

| 编号 | 类别 | 严重度 | 涉及文件 | 问题描述与根因 | 状态 | 提交记录 |
| --- | --- | --- | --- | --- | --- | --- |
| `BUG-04` | 构建 / 打包 / 测试隔离 | High | `pyproject.toml`, `scripts/check_release_consistency.py`, `tests/packaging/test_wheel_contents.py`, `tests/packaging/test_release_consistency.py`, `tests/packaging/test_optional_extras.py`, `tests/contracts/test_removed_legacy_surfaces.py` | 1) `setuptools>=77.0` 强依赖 `packaging>=24.2`（验证 SPDX license expression），但 `pyproject.toml` 仅声明 `packaging>=21.0` 且 `build-system.requires` 缺失 `packaging>=24.2`，导致 `--no-build-isolation` 下报 `ImportError: Cannot import packaging.licenses`；2) `[tool.setuptools.packages.find]` 未设置 `namespaces = false`，导致本地遗留空目录/`__pycache__` 被识别为 PEP 420 命名空间包；3) 打包测试 `copytree` 未开启 `ignore_dangling_symlinks=True` 且未忽略 `.codegraph`/`.coverage*`；4) `test_optional_extras.py` 与 `check_release_consistency.py` 在 `python -S` 子进程内读取 `sysconfig.get_paths()["purelib"]` 导致虚拟环境 site-packages 丢失；5) `norecursedirs` 缺少 `.hypothesis` 与 `.pytest_tmp` 触发告警。 | `FIXED` | `3cc1290` |
| `BUG-01` | 因子分析 / Pandas 3.0 兼容 | Critical | `fincore/factor_analysis/models.py` | Pandas 3.0 默认启用 `StringDtype(storage='python')`，导致字符串 `Series` 及常规 `DataFrame.columns` 索引在 `_stream_series_values` 与 `_stream_index_length_uncached` 中抛出 `_FingerprintNotStreamable`（23 个流式指纹测试失败，大面板退化为高内存 legacy 编码）。 | `FIXED` | `1b87a11` |
| `BUG-02` | 因子研究评估逻辑 | High | `fincore/factor_analysis/research.py` | 1) `evaluate_factor_research` 在 `normalized.combinations` 循环中解包了 `period_turnover` 却遗漏 `turnover_rows.extend(period_turnover)`，导致组合因子换手率结果静默丢失；2) 长表 `signals`/`labels` 直接向 `DataFrame` 传入 1D `object` 数组在 Pandas 3.0 下被自动推断为 `StringDtype`，破坏 `object` dtype 契约；3) `_write_repeated_utc_datetime_csv` 硬编码要求 `unit == "ns"`，拒绝了 Pandas 3.0 默认 `"us"` 等合法 UTC 时间精度。 | `FIXED` | `45d646f` |
| `BUG-03` | 静态类型与代码门禁 | High | `fincore/factor_analysis/{models,research,portfolio,analysis}.py`, `fincore/metrics/{stats,perf_stats}.py`, `fincore/report/factor/compute.py` 等 | 当前 `dev` 分支存在 32 处 `mypy` 类型错误（含 `_evaluate_period` 返回四元组但注解仍为三元组、`models.py` 变量重定义与类型收窄缺失）、5 处 `ruff check` 违规（`SIM103`, `UP037`）及 11 个文件 `ruff format --check` 不一致，阻断 CI `lint` 与 `typecheck` 门禁。 | `FIXED` | `f0257a6` |
| `SEC-01` | 安全审计 / 凭证防泄漏 | High | `fincore/data/providers.py` | `AlphaVantageProvider` 请求异常或非 JSON 响应时，`requests` 异常消息中包含完整查询 URL（含明文 `apikey=<secret>`），并经 `fetch_multiple` 直接写入 warning 日志及 `BatchFetchError`；同时缺少 HTTP 状态码校验与 `Session` 关闭生命周期管理。 | `FIXED` | `8a60b54` |
| `BUG-05` | 数据源适配器缺陷 | High | `fincore/data/providers.py` | 1) `TushareProvider.fetch(adjust=False)` 未生成 `Adj Close` 列却无条件索引 `data[["Open", ..., "Adj Close", "Volume"]]` 触发 `KeyError`；2) `YahooFinanceProvider.fetch` 忽略 `adjust` 参数且 `get_info` 未兼容注入 `client`；3) `AkShareProvider.get_info` 仅处理嵌套字典，未兼容真实 AkShare 返回的 `["item", "value"]` 两列 `DataFrame`；4) `validate_dates` 在检查 `pd.isna` 前比较 `start_dt >= end_dt`，对 `NaT` 或混合时区输入处理不当。 | `FIXED` | `6eb95f4` |
| `SEC-02` | 安全审计 / HTML 与脚本注入防护 | High | `fincore/viz/html_backend.py`, `fincore/report/renderers/html.py`, `fincore/report/factor/html.py` | 1) `HtmlReportBuilder.add_stats_table` 与 `_series_to_html_table` 未对非浮点指标值、索引标签及表头执行 `html.escape`；2) `renderers/html.py:_asset_html` 内联 `<script>`/`<style>` 未转义闭合标签序列（`</script`、`</style`）；3) `factor/html.py` 顶部元数据徽章 `asset_count`/`date_count` 未做 HTML 转义。 | `FIXED` | `107ac82` |
| `SEC-03` | 安全审计 / PDF 渲染隔离与 XLSX 加固 | Medium | `fincore/report/renderers/pdf.py`, `fincore/report/renderers/xlsx.py` | 1) `write_pdf` 使用 Chromium 渲染本地预计算 HTML 时未限制外部网络请求（`http://`/`https://`/`ws://`）与越界本地文件导航；2) `write_xlsx` 仅做 `section.key[:31]` 截断，未过滤 Excel 非法工作表字符 `[:\\/?*\[\]]` 或处理 31 字符前缀冲突。 | `FIXED` | `1b3c3a8` |
| `SEC-04` | 安全审计 / CI 工作流最小权限与注入防护 | Medium | `.github/workflows/test-priority.yml`, `.github/workflows/pr-governance.yml` | 1) `test-priority.yml` 缺失顶层 `permissions: contents: read` 最小权限声明；2) `pr-governance.yml` 在 `run:` shell 脚本中直接插值 `${{ github.base_ref }}` 与 `${{ github.event.pull_request.number }}`，应通过环境变量安全绑定。 | `FIXED` | `3e536f0` |
| `BUG-06` | 组合往返交易撮合边界 | High | `fincore/portfolio/round_trips.py` | 1) 空交易表传入 `groupby_consecutive` / `extract_round_trips` 触发 `ValueError: No objects to concatenate`；2) `amount == 0` 的成交记录因 `copysign(1, 0.0) == +1` 污染空 FIFO 队列并篡改后续空头交易 `open_dt`；3) 亚秒级时间戳未截断微秒/纳秒导致无法关联日频净值，且硬编码 `"UTC"` 时区及使用已弃用的 `DataFrame.join(..., lsuffix="_")`（`Pandas4Warning`）；4) `add_closing_transactions` 对无 `cash` 列的持仓表抛 `KeyError`。 | `FIXED` | `bb39d40` |
| `BUG-07` | 蒙特卡洛与自助法统计边界 | Medium | `fincore/simulation/monte_carlo.py`, `fincore/simulation/bootstrap.py` | 1) `MonteCarlo.var` 与 `MonteCarlo.cvar` 接收 `seed` 参数却未转发给 `self.simulate`，导致固定随机种子的风险估计不可复现，且 `__init__` 未过滤 `±inf`；2) `bootstrap_summary` 计算点估计 `value` 与重采样标准误/分位数时未过滤非有限值，导致含缺失值或零下行波动重采样触发 `NaN`/`RuntimeWarning`；3) 零波动负均值样本在 `_sharpe_statistic` / `_sortino_statistic` 中错误返回 `+inf` 而非 `-inf`。 | `FIXED` | `03d9723` |
| `BUG-08` | 极值风险 (EVT) 与 GARCH 边界保护 | Medium | `fincore/risk/evt.py`, `fincore/risk/garch.py` | 1) `hill_estimator` 在单侧尾部为空时抛原始 `IndexError` 而非 `ValueError`；2) `gev_fit` 未过滤 `±inf` 且在空输入或 `block_size <= 0` / 分块不足时触发 `ZeroDivisionError`；3) `GARCH`/`GJRGARCH` 未校验非有限值、零方差序列及非法 `method` 参数，`conditional_var`/`conditional_es` 未校验 `alpha in (0, 1)`。 | `FIXED` | `8ed6b83` |
| `BUG-09` | Fama-French 归因一致性与特质波动率 | High | `fincore/attribution/fama_french.py` | 1) `FamaFrenchModel.fit` 未从资产收益中扣除 `self.risk_free_rate`，导致 `risk_free_rate != 0` 时超额收益 alpha 偏置且 `attribution_decomposition` 的 `unexplained` 恒偏离 `-risk_free_rate`；2) `method="wls"` 未校验负权重或全零权重触发 `RuntimeWarning`；3) `calculate_idiosyncratic_risk` 在 `model=None` 时仅用第 0 个资产拟合模型并将该 beta 套用到全部资产，且在零残差样本上因方差相减抵消损失浮点精度。 | `FIXED` | `355206e` |
| `BUG-10` | 持仓/成交原地变更、报告时区校验与日历向量化优化 | Medium | `fincore/portfolio/positions.py`, `fincore/portfolio/transactions.py`, `fincore/report/portfolio/compute.py`, `fincore/factor_analysis/calendar.py` | 1) `extract_pos` 与 `daily_txns_with_bar_data` 原地修改调用方 `cash.name` 与 `transactions.index.name`，且 `extract_pos` 对具名索引 `reset_index` 抛 `KeyError`；2) `gross_lev`、`get_turnover` 等对不含 `cash` 列的持仓表抛 `KeyError`；3) `build_portfolio_report` 在基准/持仓/成交与收益序列时区不一致时抛原始 `TypeError` 而非结构化 `InputContractError`；4) `calendar.py` 使用已弃用 `.dayofweek` 且对 UTC/固定偏移 `DatetimeIndex` 退化为逐元素 DateOffset 加法触发 `PerformanceWarning`。 | `FIXED` | `4d8c976` |

## 3. 执行与验证规程

1. 按 `BUG-04` → `BUG-01` → `BUG-02` → `BUG-03` → `SEC-01` → `BUG-05` → `SEC-02` → `SEC-03` → `SEC-04` → `BUG-06` → `BUG-07` → `BUG-08` → `BUG-09` → `BUG-10` 顺序逐项实施。
2. 每完成一项立即运行对应的回归单元测试、`ruff check` 与 `mypy` 验证，通过后单独执行 `git commit`。
3. 全部 14 项修复提交完成后，运行全仓门禁套件（`ruff`、`mypy`、`bandit`、`check_workflow_integrity.py`、`audit_test_markers.py`、`check_release_consistency.py`、`tests/packaging`、`tests/contracts` 及全量快速/串行/离线集成测试），回填本计划中的提交哈希与最终验收记录。

## 4. 最终门禁验收结果（2026-12-06）

- **`ruff check --no-cache .`**：通过（0 错误）。
- **`ruff format --no-cache --check fincore tests scripts`**：通过（470 个文件格式一致）。
- **`mypy fincore --ignore-missing-imports`**：通过（130 个源文件 0 错误）。
- **`bandit -r fincore/ -c pyproject.toml -q`**：通过（0 告警）。
- **`python scripts/check_workflow_integrity.py`**：通过（5 个工作流文件完整性校验通过）。
- **`python scripts/audit_test_markers.py`**：通过（0 违规）。
- **`python scripts/check_release_consistency.py`**：通过（`Release consistency: OK`）。
- **`pytest tests/contracts tests/packaging`**：通过（62 passed，公开 API 快照与打包隔离契约零漂移）。
- **全仓离线快速/串行/离线集成测试套件**：全部通过（0 failed）。
