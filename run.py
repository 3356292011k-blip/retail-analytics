"""运行：python run.py；只查看数据质量：python run.py --profile-only。"""
import argparse
import math

import pandas as pd

from scripts.download_data import sha256
from src.analysis import (ROOT, build_database, calendar_months, prepare_lines,
                          profile_raw, query, read_raw, rfm_segments, save_json)
from src.validation import run_backtest


def markdown_table(frame):
    """小型报告表，避免让初学者为此安装额外库。"""
    headers = list(frame.columns)
    rows = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        rows.append("| " + " | ".join("—" if pd.isna(value) else str(value) for value in row) + " |")
    return "\n".join(rows)


def write_quality(profile, lines):
    counts = lines["line_type"].value_counts()
    missing = pd.DataFrame([{"字段": key, "缺失行数": value} for key, value in profile["missing_by_column"].items()])
    text = f"""# 原始数据质量检查

运行 `python run.py --profile-only` 可重新生成本报告。

- 原始交易明细：{profile['raw_rows']:,} 行；不是相同数量的订单。
- 原始单据编号：{profile['raw_invoice_ids']:,} 个，包含取消等非购买单据。
- 观察时间：{profile['first_timestamp']} 至 {profile['last_timestamp']}。
- 完全重复的额外行：{profile['exact_duplicate_rows_after_first']:,}。基准分析去重，但无法证明全部是录入错误。
- 原始 C 前缀记录：{profile['c_prefix_rows']:,}；负数量记录：{profile['negative_quantity_rows']:,}；非正价格记录：{profile['nonpositive_price_rows']:,}。这些分类可重叠，不能直接相加。

{markdown_table(missing)}

## 去重后互斥分类

- 正向购买明细：{int(counts.get('purchase', 0)):,}。
- C 前缀、负数量、正价格的取消贷记明细：{int(counts.get('cancellation_credit', 0)):,}。
- 其他排除明细：{int(counts.get('excluded', 0)):,}；仍保留在数据库中供审查。
- 三类之和：{len(lines):,}，加上重复行等于原始行数。

## 本阶段要理解的三个问题

1. 一张订单为什么会有多行？计算订单数时应使用哪个字段？
2. 客户编号缺失，为什么仍可计入销售额，却不能计入客户回购分析？
3. 负数量是否一定代表顾客退货？请结合单据编号与价格检查。

来源：[UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail)，CC BY 4.0。公开页面的缺失值标记不能替代文件核查；以本次原始文件统计为准。
"""
    (ROOT / "reports/data_quality.md").write_text(text, encoding="utf-8")


def write_report(profile, monthly, cohorts, segments, threshold, cutoff, checks):
    complete = monthly[monthly["is_complete"].eq(1)]
    latest = complete.iloc[-1]
    previous = complete.iloc[-2]
    m1 = cohorts[cohorts["age_month"].eq(1) & cohorts["retention_rate"].notna()]
    weighted_m1 = m1["active_customers"].sum() / m1["cohort_size"].sum()
    preview = complete[["month", "orders", "gross_purchase_gbp", "average_order_gbp"]].tail(4).copy()
    preview.columns = ["月份", "购买订单数", "正向购买金额（GBP）", "平均订单金额（GBP）"]
    segment_preview = segments.copy().round(2)
    segment_preview.columns = ["分层", "客户数", "正向购买金额（GBP）"]
    text = f"""# 电商经营与客户复购分析：基准结果

基于 UCI 历史公开数据的学习项目。结果由 `python run.py` 生成；建议尚未经过真实业务实施或实验验证。

## 主要发现

1. **最后完整月份为 {latest['month']}。** 正向购买金额为 £{latest['gross_purchase_gbp']:,.2f}，较 {previous['month']} 变化 {latest['gross_mom_rate']:+.1%}；购买订单数从 {int(previous['orders']):,} 变为 {int(latest['orders']):,}，平均订单金额从 £{previous['average_order_gbp']:,.2f} 变为 £{latest['average_order_gbp']:,.2f}。这些是描述性变化，不能据此确定活动或季节因素的因果作用。
2. **有完整次月观察的首次出现客户组，加权次月回购率为 {weighted_m1:.1%}。** 分母是这些组的已知客户数之和，分子是各组在次月购买的客户数之和。它不是全体客户留存率，也不是客户真实获客后的留存率。
3. **客户编号缺失的原始明细有 {profile['missing_by_column']['CustomerID']:,} 行。** 经营汇总保留符合购买条件的匿名交易，回购和 RFM 只覆盖可识别客户，结论存在覆盖范围限制。

## 月度经营

{markdown_table(preview)}

![月度经营](figures/monthly_sales.png)

正向购买金额包括符合规则的收费类条目，不等于纯商品 GMV；该数据没有商品成本，不能计算利润。净记录金额只扣当期 C 类取消贷记，未将取消逐笔匹配回原订单，也不等于会计收入。没有浏览、点击和投放费用，不能计算访问转化率或获客成本。

## 分组回购

![分组回购](figures/cohort_retention.png)

每行按客户在数据中第一次购买的月份分组。第 0 月恒为 100%；第 N 月是该组在那个月有购买的客户占比，允许中途未购买后再次购买。已完整观察但无人购买为 0；尚未完整观察为空白。2011 年 12 月只覆盖到 9 日，不参与完整月回购比较。

## 客户行为分层

分析时点为 {cutoff}，仅使用该日期之前的已知客户购买订单。

- 高价值活跃：最近购买距分析时点不超过 30 天、累计至少 3 单，且购买金额不低于样本第 75 百分位 £{threshold:,.2f}。
- 超过 90 天未购买：最近购买距分析时点超过 90 天。
- 近期活跃：其余最近 30 天购买过的客户。
- 其他客户：剩余客户。规则按上述顺序应用，类别互斥。

{markdown_table(segment_preview)}

![客户分层](figures/customer_segments.png)

RFM 的金额是正向购买金额，没有扣除取消。90 天是教学规则，不是经过验证的流失边界；分层不代表客户利润或未来流失概率。

## 待验证的业务建议

- 检查 10—11 月订单增长主要来自哪些客户和商品，再核对是否存在促销或大额批发订单；当前数据不能验证原因。
- 对超过 90 天未购买的客户设计小规模随机召回实验，预先确定成本、观察周期和净收益指标，再决定是否推广。
- 比较有编号和无编号订单的金额、国家及月份分布，判断客户分析是否存在明显覆盖偏差。

## 核对与局限

{markdown_table(pd.DataFrame([{'检查': k, '结果': '通过' if v else '失败'} for k, v in checks.items()]))}

原始文件 SHA-256 和下载来源记录在 `data/source_manifest.json`；本次运行的输入哈希见 `reports/summary.json`。完全重复行按重复导入去除，并报告保留这些行的敏感性差异。单个商家的 2010—2011 年数据包含批发客户，不能直接推广到当前中国电商或所有消费者；没有实验，不能声称建议提升了销售额。

来源：Chen, D. (2015). [Online Retail](https://doi.org/10.24432/C5BW33). UCI Machine Learning Repository. CC BY 4.0。清洗、聚合与图表为本项目加工结果。
"""
    (ROOT / "reports/analysis_report.md").write_text(text, encoding="utf-8")


def write_validation_report(backtest, checks):
    summary = backtest["summary"]
    seg = backtest["segment_perf"].copy()
    seg_fmt = pd.DataFrame({
        "历史分层": seg["segment"],
        "客户数": seg["customers"],
        "样本占比": seg["customer_share"].map(lambda v: f"{v:.1%}"),
        "未来回购率": seg["repurchase_rate"].map(lambda v: f"{v:.1%}"),
        "95% Wilson CI": [f"[{lo:.1%}, {hi:.1%}]" for lo, hi in zip(seg["ci_low"], seg["ci_high"])],
        "Lift": seg["lift_vs_base"].map(lambda v: f"{v:.2f}x"),
        "未来均值消费（GBP）": seg["mean_future_spend_gbp"].map(lambda v: f"£{v:,.2f}"),
        "未来总消费占比": seg["future_spend_share"].map(lambda v: f"{v:.1%}"),
    })

    mod = backtest["model_comp"].copy()
    mod_fmt = pd.DataFrame({
        "模型 / 基线": mod["model"],
        "ROC-AUC": mod["roc_auc"].map(lambda v: f"{v:.3f}"),
        "AUC 95% CI": [f"[{lo:.3f}, {hi:.3f}]" for lo, hi in zip(mod["auc_ci_low"], mod["auc_ci_high"])],
        "较 Recency AUC 差值及 95% Bootstrap CI": [
            "—" if row.model == "仅按最近购买时间 (Recency)" else f"{row.auc_diff_vs_recency:+.3f} [{row.auc_diff_ci_low:+.3f}, {row.auc_diff_ci_high:+.3f}]"
            for row in mod.itertuples(index=False)
        ],
        "PR-AUC": mod["pr_auc"].map(lambda v: f"{v:.3f}"),
        "Top 20% 回购率": mod["top20_repurchase_rate"].map(lambda v: f"{v:.1%}"),
        "Top 20% Lift": mod["top20_lift"].map(lambda v: f"{v:.2f}x"),
        "Top 20% 正样本捕获率": mod["top20_capture_rate"].map(lambda v: f"{v:.1%}"),
        "Brier Score": mod["brier_score"].map(lambda v: "—" if pd.isna(v) else f"{v:.4f}"),
    })

    sens = backtest["sensitivity"].copy()
    sens_fmt = pd.DataFrame({
        "敏感性场景": sens["scenario"],
        "客户数": sens["customers"],
        "基准回购率": sens["base_repurchase_rate"].map(lambda v: f"{v:.1%}"),
        "高价值 vs >90天差值": sens["rate_gap_hv_minus_inactive"].map(lambda v: f"{v:+.1%}"),
        "Recency AUC": sens["auc_recency"].map(lambda v: f"{v:.3f}"),
        "RFM 得分 AUC": sens["auc_rfm_score"].map(lambda v: f"{v:.3f}"),
        "逻辑回归 AUC": sens["auc_logistic"].map(lambda v: "—" if pd.isna(v) else f"{v:.3f}"),
    })

    z_res = summary["z_test_hv_vs_inactive"]
    seg_idx = seg.set_index("segment")
    hv = seg_idx.loc["高价值活跃"]
    inact = seg_idx.loc["超过90天未购买"]
    lr_row = mod[mod["model"].str.contains("逻辑回归")].iloc[0]
    rec_row = mod[mod["model"].str.contains("Recency")].iloc[0]
    lr_info = summary["logistic_model"]
    coef_str = ", ".join(f"{name}={val:+.3f}" for name, val in zip(lr_info["feature_names"], lr_info["weights"]))

    text = f"""# 历史客户分层能否识别未来回购？时间切分回测与稳健性检验

本研究扩展回答 `README.md` 提出的核心问题：仅使用历史截点前的交易信息，客户 RFM 分层与统计模型能否有效识别未来完整月份的真实回购？

## 实验设计（严格防止数据泄漏）

- **测试集时间切分**：以 `{summary['feature_cutoff']}` 为历史截点，仅使用截点前的已知客户订单构造 R/F/M 与在网时长（Tenure）；在 `[{summary['feature_cutoff']}, {summary['eval_end']})` 共 3 个完整未来月份观察是否回购及未来消费额（剔除不完整的 2011 年 12 月）。
- **单次时间前向留出验证**：逻辑回归仅在更早窗口（特征截止 `{summary['train_cutoff']}`，标签窗口 `[{summary['train_cutoff']}, {summary['feature_cutoff']})`）拟合，再预测 `{summary['feature_cutoff']}` 之后的回购；尚未完成多窗口滚动验证。
- **对比基线**：仅按最近购买时间排序（Recency-only）、经典 RFM 五分位加总得分、时间前向逻辑回归（对 `log1p(R/F/M/Tenure)` 做 L2 正则化 IRLS 拟合）。

## 核心结论

1. **历史分层对未来回购具有显著区分度，但存在“高价值集中效应”。** 测试窗口共覆盖 {summary['test_customers']:,} 名历史已知客户，整体未来 3 个月回购率为 {summary['test_base_repurchase_rate']:.1%}。其中「高价值活跃」客户（仅占样本 {hv['customer_share']:.1%}）未来回购率达 {hv['repurchase_rate']:.1%}（95% Wilson CI: [{hv['ci_low']:.1%}, {hv['ci_high']:.1%}]），贡献了未来总消费的 {hv['future_spend_share']:.1%}；而「超过90天未购买」客户未来回购率为 {inact['repurchase_rate']:.1%}（95% Wilson CI: [{inact['ci_low']:.1%}, {inact['ci_high']:.1%}]）。两组回购率差值为 {z_res['rate_diff']:+.1%}（双样本比例 z 检验 $z={z_res['z_stat']:.2f}, p={z_res['p_value']:.2e}$）。
2. **多维特征优于单一 Recency 排序。** 仅按最近购买时间排序的 OOT ROC-AUC 为 {rec_row['roc_auc']:.3f}，时间前向逻辑回归达到 {lr_row['roc_auc']:.3f}（95% Bootstrap CI: [{lr_row['auc_ci_low']:.3f}, {lr_row['auc_ci_high']:.3f}]），AUC 差值 {lr_row['auc_diff_vs_recency']:+.3f}（成对 Bootstrap 95% CI: [{lr_row['auc_diff_ci_low']:+.3f}, {lr_row['auc_diff_ci_high']:+.3f}]）；按模型得分排序的前 20% 客户回购率相对总体为 {lr_row['top20_lift']:.2f}x，覆盖 {lr_row['top20_capture_rate']:.1%} 的未来回购客户。这是识别能力，不代表营销增量。
3. **敏感性检验的支持范围有限。** 更换历史截点（8 月 / 10 月）时 RFM 得分仍优于单一 Recency；在固定的 9 月测试窗口内，调整门槛、金额口径及剔除历史消费 Top 1%（>£{summary['p99_monetary_cutoff_gbp']:,.2f}）客户后，逻辑回归仍优于单一 Recency。8 月和 10 月场景未训练逻辑回归。

## 分层外推表现（{summary['feature_cutoff']} -> {summary['eval_end']}）

{markdown_table(seg_fmt)}

## 模型与基线对比

{markdown_table(mod_fmt)}

标准化特征逻辑回归系数（训练集 n={lr_info['train_customers']:,}）：`{coef_str}`。

![ROC与Lift曲线](figures/backtest_roc_lift.png)

## 敏感性与稳健性检验

{markdown_table(sens_fmt)}

![分层外推与敏感性](figures/segment_oot_outcomes.png)

## 回测核对与方法论边界

{markdown_table(pd.DataFrame([{'检查': k, '结果': '通过' if v else '失败'} for k, v in checks.items()]))}

- **预测识别不等于因果增量**：高价值客户在自然状态下已有 {hv['repurchase_rate']:.1%} 的回购率，直接对其投放折扣可能导致补贴浪费；业务决策应通过随机对照实验（RCT）评估不同分层的**增量提升（Uplift）**。
- **左截断与匿名订单边界**：样本起始于 2010-12-01，`tenure_days` 受限于数据起点；且 135,080 行缺失 `CustomerID` 的匿名订单未纳入客户级预测。
- **不确定性**：Bootstrap 区间基于客户独立重采样，不能覆盖跨月份环境变化。共有 6 个变更场景加 1 个基准场景；这些场景不是 7 次独立的时间外验证。
"""
    (ROOT / "reports/validation_report.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()
    source = ROOT / "data/raw/Online Retail.xlsx"
    if not source.exists():
        raise SystemExit("请先运行 python scripts/download_data.py 下载 UCI 数据。")
    for path in ["reports/tables", "reports/figures", "data/processed"]:
        (ROOT / path).mkdir(parents=True, exist_ok=True)
    print("1/5 读取原始 Excel（约 54 万行，请稍等）……", flush=True)
    raw = read_raw(source)
    profile = profile_raw(raw)
    lines = prepare_lines(raw)
    save_json(profile, ROOT / "reports/data_quality.json")
    write_quality(profile, lines)
    print(f"原始 {len(raw):,} 行；去重后 {len(lines):,} 行。", flush=True)
    if args.profile_only:
        print("已生成 reports/data_quality.md。")
        return
    print("2/5 建立本地 SQLite 数据库……", flush=True)
    months = calendar_months(raw)
    last_complete = months.loc[months["is_complete"].eq(1), "month"].iloc[-1]
    cutoff = str((pd.Period(last_complete, freq="M") + 1).start_time.date())
    connection = build_database(lines, months, ROOT / "data/processed/retail.sqlite")
    print("3/5 执行经营、回购、RFM 与时间切分回测……", flush=True)
    try:
        monthly = query(connection, "01_monthly_sales.sql")
        cohorts = query(connection, "02_cohort_retention.sql")
        rfm, threshold = rfm_segments(query(connection, "03_customer_rfm.sql", {"cutoff": cutoff}))
        order_count = connection.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        backtest = run_backtest(connection, train_cutoff="2011-06-01", feature_cutoff="2011-09-01", eval_end=cutoff)
    finally:
        connection.close()
    segments = rfm.groupby("segment").agg(customers=("customer_id", "size"), gross_purchase_gbp=("monetary_gbp", "sum")).reset_index()
    for name, frame in [
        ("monthly_sales", monthly), ("cohort_retention", cohorts),
        ("customer_rfm", rfm), ("customer_segments", segments),
        ("oot_segment_performance", backtest["segment_perf"]),
        ("model_comparison", backtest["model_comp"]),
        ("sensitivity_checks", backtest["sensitivity"]),
    ]:
        frame.to_csv(ROOT / f"reports/tables/{name}.csv", index=False)
    print("4/5 对账与绘图……", flush=True)
    purchases = lines[lines["line_type"].eq("purchase")]
    credits = lines[lines["line_type"].eq("cancellation_credit")]
    rfm_scope = purchases[purchases["customer_id"].notna() & purchases["invoice_date"].lt(cutoff)]
    bt_scope = purchases[purchases["customer_id"].notna() & purchases["invoice_date"].lt(backtest["summary"]["feature_cutoff"])]
    checks = {
        "明细行数与去重记录对账": len(lines) + profile["exact_duplicate_rows_after_first"] == len(raw),
        "订单数与去重订单编号对账": order_count == purchases["invoice_no"].nunique(),
        "月度正向金额与 Python 明细求和对账": math.isclose(monthly["gross_purchase_gbp"].sum(), purchases["amount_gbp"].sum(), abs_tol=0.1),
        "取消贷记金额与 Python 明细求和对账": math.isclose(monthly["cancellation_credit_gbp"].sum(), -credits["amount_gbp"].sum(), abs_tol=0.1),
        "RFM 客户覆盖范围对账": len(rfm) == rfm_scope["customer_id"].nunique(),
        "RFM 金额与相同观察窗口对账": math.isclose(rfm["monetary_gbp"].sum(), rfm_scope["amount_gbp"].sum(), abs_tol=0.1),
        "有效回购率在0与1之间": bool(cohorts["retention_rate"].dropna().between(0, 1).all()),
        "客户分层不重不漏": int(segments["customers"].sum()) == len(rfm),
    }
    bt_checks = {
        "回测客户数与截点前已知客户数对账": backtest["summary"]["test_customers"] == bt_scope["customer_id"].nunique(),
        "回测分层客户数不重不漏": int(backtest["segment_perf"]["customers"].sum()) == backtest["summary"]["test_customers"],
        "回测未来回购率在0与1之间": bool(backtest["segment_perf"]["repurchase_rate"].between(0, 1).all()),
        "模型 ROC-AUC 在合理区间": bool(backtest["model_comp"]["roc_auc"].between(0.5, 1.0).all()),
    }
    if not all(checks.values()):
        raise AssertionError(f"核对失败：{checks}")
    if not all(bt_checks.values()):
        raise AssertionError(f"回测核对失败：{bt_checks}")
    duplicate_raw = raw[raw.duplicated()]
    dup_purchase = duplicate_raw[~duplicate_raw["InvoiceNo"].str.upper().str.startswith("C", na=False)
                                  & duplicate_raw["Quantity"].gt(0) & duplicate_raw["UnitPrice"].gt(0)]
    duplicate_purchase_amount = float((dup_purchase["Quantity"] * dup_purchase["UnitPrice"]).sum())
    summary = {"raw_rows": len(raw), "purchase_orders": order_count,
               "input_sha256": sha256(source), "rfm_cutoff": cutoff,
               "duplicate_purchase_amount_gbp": round(duplicate_purchase_amount, 2),
               "duplicate_purchase_amount_share": duplicate_purchase_amount / float(purchases["amount_gbp"].sum()),
               "checks": checks}
    save_json(summary, ROOT / "reports/summary.json")
    save_json({**backtest["summary"], "checks": bt_checks}, ROOT / "reports/validation_summary.json")
    from src.charts import save_charts, save_validation_charts
    save_charts(monthly, cohorts, segments, ROOT / "reports/figures")
    save_validation_charts(backtest, ROOT / "reports/figures")
    print("5/5 写入中文报告……", flush=True)
    write_report(profile, monthly, cohorts, segments, threshold, cutoff, checks)
    write_validation_report(backtest, bt_checks)
    print("完成。可先阅读 reports/analysis_report.md 与 reports/validation_report.md。", flush=True)


if __name__ == "__main__":
    main()
