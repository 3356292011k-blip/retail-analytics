"""生成可放进 GitHub 的静态图。英文轴标签避免不同机器的中文字体差异。"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_charts(monthly, cohorts, segments, destination):
    destination.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "#fbfcfe", "axes.facecolor": "#fbfcfe"})
    x = np.arange(len(monthly))
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, layout="constrained")
    colors = ["#1c6e75" if complete else "#a8bdc5" for complete in monthly["is_complete"]]
    bars = axes[0].bar(x, monthly["gross_purchase_gbp"] / 1e6, color=colors, label="Gross purchases")
    axes[0].plot(x, monthly["net_recorded_gbp"] / 1e6, color="#d57a36", marker="o", label="Net recorded amount")
    for bar, complete in zip(bars, monthly["is_complete"]):
        if not complete:
            bar.set_hatch("///")
    axes[0].set(ylabel="GBP, millions", title="Monthly purchasing activity | UCI Online Retail")
    axes[0].legend(frameon=False, loc="upper left")
    axes[1].bar(x, monthly["orders"], color=colors)
    axes[1].set(ylabel="Purchase orders", xticks=x, xticklabels=monthly["month"])
    axes[1].tick_params(axis="x", rotation=45)
    for axis in axes:
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.18)
    fig.supxlabel("Dec 2011 ends on Dec 9; do not compare it with full months. Net recorded amount is not accounting revenue.", fontsize=9)
    fig.savefig(destination / "monthly_sales.png", dpi=160)
    plt.close(fig)

    matrix = cohorts.pivot(index="cohort_month", columns="age_month", values="retention_rate")
    fig, axis = plt.subplots(figsize=(11, 6.5), layout="constrained")
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad("#e7ebef")
    plot = axis.imshow(matrix.to_numpy(), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    sizes = cohorts.groupby("cohort_month")["cohort_size"].first()
    axis.set(xticks=np.arange(len(matrix.columns)), xticklabels=matrix.columns,
             yticks=np.arange(len(matrix)),
             yticklabels=[f"{month} (n={sizes[month]})" for month in matrix.index],
             xlabel="Months since first observed purchase", ylabel="First observed purchase month",
             title="Customer repurchase by cohort | known customer IDs only")
    for row in range(len(matrix)):
        for col in range(len(matrix.columns)):
            value = matrix.iloc[row, col]
            if not np.isnan(value):
                axis.text(col, row, f"{value:.0%}", ha="center", va="center", fontsize=8,
                          color="white" if value > 0.55 else "#17324d")
    fig.colorbar(plot, ax=axis, label="Share purchasing in month N", shrink=0.75)
    fig.supxlabel("Gray = not fully observed. First observed purchase is not necessarily customer acquisition.", fontsize=9)
    fig.savefig(destination / "cohort_retention.png", dpi=160)
    plt.close(fig)

    labels = {"高价值活跃": "High-value active", "超过90天未购买": "No purchase >90 days",
              "近期活跃": "Recently active", "其他客户": "Other customers"}
    fig, axis = plt.subplots(figsize=(9, 4.5), layout="constrained")
    bars = axis.barh([labels[s] for s in segments["segment"]], segments["customers"], color="#1c6e75")
    axis.bar_label(bars, padding=5)
    axis.invert_yaxis()
    axis.set(xlabel="Known customers", title="Rule-based customer groups | snapshot: 2011-12-01")
    axis.set_xlim(0, max(segments["customers"]) * 1.18)
    fig.supxlabel("Descriptive rules; no evidence of causal marketing lift or future churn probability.", fontsize=9)
    fig.savefig(destination / "customer_segments.png", dpi=160)
    plt.close(fig)


def save_validation_charts(backtest, destination):
    """生成时间切分回测与敏感性分析图（英文轴标签避免字体缺失）。"""
    destination.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "#fbfcfe", "axes.facecolor": "#fbfcfe"})

    # 1. ROC curve + Decile repurchase rate / Lift
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    palette = {
        "仅按最近购买时间 (Recency)": ("#8a9aa9", "--", "Recency only"),
        "RFM 五分位加总得分": ("#d57a36", "-.", "RFM quantile score"),
        "时间前向逻辑回归 (R+F+M+Tenure)": ("#1c6e75", "-", "Walk-forward Logistic"),
    }
    curve_data = backtest["curve_data"]
    y_true = backtest["test_df"]["future_repurchase"].to_numpy(dtype=int)
    base_rate = float(y_true.mean())

    for key, (color, style, label) in palette.items():
        if key not in curve_data:
            continue
        item = curve_data[key]
        axes[0].plot(item["fpr"], item["tpr"], color=color, linestyle=style, linewidth=2,
                     label=f"{label} (AUC={item['auc']:.3f})")
    axes[0].plot([0, 1], [0, 1], color="#cbd5e1", linestyle=":", linewidth=1.2, label="Random (AUC=0.500)")
    axes[0].set(xlabel="False Positive Rate", ylabel="True Positive Rate",
                title="Out-of-time ROC | Sep-Nov 2011 repurchase")
    axes[0].legend(frameon=False, loc="lower right", fontsize=9)
    axes[0].grid(alpha=0.18)

    deciles = np.arange(1, 11)
    for key, (color, style, label) in palette.items():
        if key not in curve_data:
            continue
        order = np.argsort(-curve_data[key]["score"], kind="mergesort")
        chunks = np.array_split(y_true[order], 10)
        lifts = [c.mean() / base_rate for c in chunks]
        axes[1].plot(deciles, lifts, color=color, linestyle=style, marker="o", linewidth=1.8, label=label)
    axes[1].axhline(1.0, color="#cbd5e1", linestyle=":", linewidth=1.2, label="Baseline (Lift=1.0)")
    axes[1].set(xlabel="Predicted score decile (1 = top 10%)", ylabel="Lift vs base repurchase rate",
                xticks=deciles, title="Decile Lift on Sep-Nov 2011 repurchase")
    axes[1].legend(frameon=False, loc="upper right", fontsize=9)
    axes[1].grid(alpha=0.18)

    fig.supxlabel("Trained on pre-Jun 2011 features -> Jun-Aug 2011 labels; evaluated out-of-time on Sep-Nov 2011.", fontsize=9)
    fig.savefig(destination / "backtest_roc_lift.png", dpi=160)
    plt.close(fig)

    # 2. Segment OOT repurchase rate with 95% Wilson CI + Sensitivity AUC
    seg_perf = backtest["segment_perf"].copy()
    seg_labels = {
        "高价值活跃": "High-value active",
        "近期活跃": "Recently active",
        "其他客户": "Other customers",
        "超过90天未购买": "No purchase >90d",
    }
    sens = backtest["sensitivity"].copy()
    sens_labels = {
        "基准设置 (2011-09-01 截点, 正向金额, P75)": "Baseline (Sep 1, Gross, P75)",
        "时间截点提前至 2011-08-01 (观察 4 个月)": "Earlier cutoff (Aug 1, 4m)",
        "时间截点延后至 2011-10-01 (观察 2 个月)": "Later cutoff (Oct 1, 2m)",
        "提高高价值门槛至 P90 (更严苛)": "Stricter P90 threshold",
        "放宽活跃窗口至 45 天 / 流失边界 60 天": "45d active / 60d inactive",
        "金额改用扣除取消贷记的净金额 (net_monetary)": "Net monetary (after credits)",
        "剔除历史消费 Top 1% 疑似批发大单客户": "Trim top 1% wholesale",
    }

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), layout="constrained")
    y_pos = np.arange(len(seg_perf))
    rates = seg_perf["repurchase_rate"].to_numpy() * 100
    err_low = (seg_perf["repurchase_rate"] - seg_perf["ci_low"]).to_numpy() * 100
    err_high = (seg_perf["ci_high"] - seg_perf["repurchase_rate"]).to_numpy() * 100
    axes[0].barh(y_pos, rates, xerr=[err_low, err_high], color="#1c6e75", capsize=4, ecolor="#17324d")
    axes[0].axvline(base_rate * 100, color="#d57a36", linestyle="--", linewidth=1.4,
                    label=f"Overall base rate ({base_rate:.1%})")
    axes[0].set_yticks(y_pos, [seg_labels.get(s, s) for s in seg_perf["segment"]])
    axes[0].invert_yaxis()
    axes[0].set(xlabel="Out-of-time repurchase rate (%)", xlim=(0, 100),
                title="Segment repurchase rate (95% Wilson CI)")
    axes[0].legend(frameon=False, loc="lower right", fontsize=9)
    axes[0].grid(axis="x", alpha=0.18)

    sy = np.arange(len(sens))
    axes[1].scatter(sens["auc_recency"], sy, color="#8a9aa9", marker="s", s=55, label="Recency only")
    axes[1].scatter(sens["auc_rfm_score"], sy, color="#d57a36", marker="o", s=55, label="RFM quantile score")
    valid_lr = sens["auc_logistic"].notna()
    axes[1].scatter(sens.loc[valid_lr, "auc_logistic"], sy[valid_lr], color="#1c6e75", marker="D", s=55,
                    label="Walk-forward Logistic")
    axes[1].set_yticks(sy, [sens_labels.get(s, s) for s in sens["scenario"]])
    axes[1].invert_yaxis()
    axes[1].set(xlabel="Out-of-time ROC-AUC", xlim=(0.55, 0.85),
                title="Robustness across cutoffs, rules, & outliers")
    axes[1].legend(frameon=False, loc="lower right", fontsize=8.5)
    axes[1].grid(axis="x", alpha=0.18)

    fig.supxlabel("Predictive discrimination does not imply causal incremental marketing lift.", fontsize=9)
    fig.savefig(destination / "segment_oot_outcomes.png", dpi=160)
    plt.close(fig)
