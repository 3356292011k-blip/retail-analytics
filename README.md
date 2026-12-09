# 电商客户复购预测与时间切分验证（UCI Online Retail）

本项目基于 UCI Online Retail 公开交易数据（541,909 行明细），从数据质量审计、SQLite 指标口径建模出发，进一步围绕**“历史客户分层能否在时间切分下识别未来回购？”**展开统计检验、单次时间前向留出验证与敏感性分析。

![时间切分回测 ROC 与 Lift 曲线](reports/figures/backtest_roc_lift.png)

## 核心结论（Out-of-Time 回测结果）

- **历史分层具有显著的未来区分度**：以 `2011-09-01` 为特征截点，在 `2011-09-01` 至 `2011-11-30` 完整 3 个月窗口观察 3,317 名已知客户（整体回购率 56.4%）。其中「高价值活跃」客户（占样本 13.1%）未来回购率达 **91.0%**（95% Wilson CI: `[88.0%, 93.4%]`），贡献了未来总消费的 **53.8%**；「超过 90 天未购买」客户回购率为 **39.9%**（95% Wilson CI: `[37.3%, 42.5%]`），两组差值 **+51.1%**（双样本比例 z 检验 $z=18.64, p=1.45\times 10^{-77}$）。
- **多维 RFM 与时间前向逻辑回归优于单一 Recency 基线**：仅按最近购买时间排序的 OOT ROC-AUC 为 **0.684**；使用较早窗口训练的逻辑回归在 9 月截点测试集上达到 ROC-AUC **0.736**，差值为 **+0.052**；PR-AUC **0.803**，前 20% 客户回购率 **90.2%**、相对总体 **1.60x**；RFM 五分位得分的 OOT ROC-AUC 为 **0.741**。差值的不确定性见回测报告。
- **6 个变更场景的敏感性检查**：更换截点时仅比较 RFM 与 Recency；在固定 9 月截点下，改变阈值、金额口径或剔除历史消费 Top 1% 客户时，逻辑回归仍优于 Recency。该结果还需多个独立时间窗口验证。

![分层外推表现与敏感性检验](reports/figures/segment_oot_outcomes.png)

## 技术与统计学亮点

- **手写统计与建模模块**（[`src/validation.py`](src/validation.py)）：使用 `NumPy` + `Pandas` 实现考虑并列得分的 ROC-AUC、Average Precision、Brier Score、Wilson 置信区间、双样本比例 z 检验、成对 Bootstrap AUC 差值区间与带 L2 正则的 IRLS 逻辑回归。
- **严格防数据泄漏（No Data Leakage）**：独立 SQL 查询 [`sql/04_rfm_backtest.sql`](sql/04_rfm_backtest.sql) 强制隔离特征窗口与未来标签窗口，并剔除仅覆盖至 12 月 9 日的不完整月份，避免“未来信息回流”与残缺月偏差。
- **工程化对账与单元测试**：包含 11 项纯内存合成数据的单元测试（[`tests/`](tests/)）以及运行时 12 项全量数据对账断言（明细行数、订单去重、金额加总、客户覆盖无遗漏）。
- **方法论边界**：区分“预测识别能力”与“营销因果增量（Uplift）”。高价值组观察到的回购率为 91.0%，是否值得发券仍需随机对照实验验证。

## 报告导航

1. [**时间切分回测与稳健性检验报告**](reports/validation_report.md)（核心研究结论、模型对比、7 场景敏感性分析）
2. [基准经营、Cohort 回购与 RFM 报告](reports/analysis_report.md)（月度经营指标、留存热力图与分层基线）
3. [原始数据质量审计报告](reports/data_quality.md)（缺失值、完全重复行、C 类取消贷记与负数量核查）
4. [指标口径与方法论边界](docs/methodology.md)

## 快速复现

在项目根目录创建 Python 3.12 虚拟环境并运行全流程（首次运行需下载 UCI 原始数据）：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt

# 1. 运行 11 项单元测试（无需下载原始数据）
python -m unittest discover -s tests -v

# 2. 下载 UCI 原始数据并校验 SHA-256，随后运行全量建库、回测与报告生成
python scripts/download_data.py
python run.py
```

## 项目结构

| 路径 | 用途 |
| --- | --- |
| [`sql/00_build_orders.sql`](sql/00_build_orders.sql) – [`04_rfm_backtest.sql`](sql/04_rfm_backtest.sql) | SQLite 订单聚表、月度经营、Cohort 留存、RFM 与时间切分回测查询 |
| [`src/analysis.py`](src/analysis.py) | 原始 Excel 读取、去重清洗、异常单据分类与 SQLite 构建 |
| [`src/validation.py`](src/validation.py) | 时间前向逻辑回归、ROC/PR-AUC、Bootstrap CI、z 检验与敏感性分析 |
| [`src/charts.py`](src/charts.py) | 生成英文轴标签的高清静态分析图表（避免跨平台字体缺失） |
| [`run.py`](run.py) | 一键执行端到端流水线、12 项对账校验并输出 Markdown 报告与 CSV |
| [`tests/`](tests/) | 11 项业务口径与防泄漏单元测试 |
| [`reports/`](reports/) | 自动生成的分析报告、回测报告、汇总表与图表 |

## 数据来源与许可

- 数据：Chen, D. (2015). [Online Retail](https://doi.org/10.24432/C5BW33). UCI Machine Learning Repository（541,909 行，2010-12-01 至 2011-12-09，CC BY 4.0）。
- 原始数据文件、SQLite 数据库、虚拟环境及客户级明细导出已列入 `.gitignore`，不作为源码提交。
