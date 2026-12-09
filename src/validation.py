"""时间切分回测、统计检验与敏感性分析（纯 NumPy / Pandas 实现，无额外重型依赖）。"""
import math

import numpy as np
import pandas as pd

from src.analysis import query


def wilson_ci(successes, total, z=1.959963984540054):
    """二项比例的 Wilson 95% 置信区间，样本量小时比正态近似更稳健。"""
    if total <= 0:
        return 0.0, np.nan, np.nan
    p = successes / total
    denom = 1.0 + (z ** 2) / total
    center = (p + (z ** 2) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * total)) / total)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def two_proportion_z_test(k1, n1, k2, n2):
    """合并方差的双样本比例 z 检验，返回 (差值 p1-p2, z 统计量, 双侧 p 值)。"""
    if n1 <= 0 or n2 <= 0:
        return np.nan, np.nan, np.nan
    p1 = k1 / n1
    p2 = k2 / n2
    pooled = (k1 + k2) / (n1 + n2)
    se = math.sqrt(max(pooled * (1.0 - pooled) * (1.0 / n1 + 1.0 / n2), 1e-18))
    z = (p1 - p2) / se
    p_value = math.erfc(abs(z) / math.sqrt(2.0))
    return p1 - p2, z, p_value


def roc_auc_score(y_true, y_score):
    """使用平均秩（Mann-Whitney U 等价公式）计算精确 ROC-AUC。"""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = pd.Series(s).rank(method="average").to_numpy()
    pos_rank_sum = float(ranks[y == 1].sum())
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def roc_curve_points(y_true, y_score):
    """计算排序后的 (FPR, TPR) 曲线点，正确处理同分样本。"""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0])
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]
    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    threshold_idx = np.r_[distinct_idx, len(y_sorted) - 1]
    tps = np.cumsum(y_sorted)[threshold_idx]
    fps = (1 + threshold_idx) - tps
    fpr = np.r_[0.0, fps / n_neg]
    tpr = np.r_[0.0, tps / n_pos]
    return fpr, tpr


def average_precision(y_true, y_score):
    """计算 PR-AUC（Average Precision）。"""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    n_pos = int(y.sum())
    if n_pos == 0:
        return np.nan
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]
    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    threshold_idx = np.r_[distinct_idx, len(y_sorted) - 1]
    tps = np.cumsum(y_sorted)[threshold_idx]
    precisions = tps / (1 + threshold_idx)
    recalls = tps / n_pos
    recalls_prev = np.r_[0.0, recalls[:-1]]
    return float(np.sum((recalls - recalls_prev) * precisions))


def brier_score(y_true, y_prob):
    """概率校准误差 Brier Score（越低越好）。"""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    return float(np.mean((p - y) ** 2))


def top_k_metrics(y_true, y_score, frac=0.20):
    """按得分降序取前 frac 比例客户，返回 (覆盖样本数, Top-K 回购率, Lift, 捕获正样本占比)。"""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    n = len(y)
    base_rate = float(y.mean()) if n > 0 else np.nan
    total_pos = int(y.sum())
    k = max(1, int(round(n * frac)))
    order = np.argsort(-s, kind="mergesort")
    top_y = y[order[:k]]
    top_rate = float(top_y.mean())
    lift = top_rate / base_rate if base_rate and base_rate > 0 else np.nan
    capture = float(top_y.sum()) / total_pos if total_pos > 0 else np.nan
    return k, top_rate, lift, capture


def bootstrap_auc_ci(y_true, score_a, score_b=None, n_boot=400, seed=42):
    """成对 Bootstrap 评估 AUC 95% 置信区间及两模型 AUC 差值的显著性。"""
    y = np.asarray(y_true, dtype=int)
    a = np.asarray(score_a, dtype=float)
    b = np.asarray(score_b, dtype=float) if score_b is not None else None
    rng = np.random.default_rng(seed)
    n = len(y)
    aucs_a = []
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        auc_a = roc_auc_score(yb, a[idx])
        aucs_a.append(auc_a)
        if b is not None:
            diffs.append(auc_a - roc_auc_score(yb, b[idx]))
    ci_a = (float(np.percentile(aucs_a, 2.5)), float(np.percentile(aucs_a, 97.5))) if aucs_a else (np.nan, np.nan)
    if b is None or not diffs:
        return ci_a, (np.nan, np.nan), np.nan
    diffs_arr = np.asarray(diffs, dtype=float)
    ci_diff = (float(np.percentile(diffs_arr, 2.5)), float(np.percentile(diffs_arr, 97.5)))
    # 加一修正避免有限次重采样产生 p=0；更适合报告差值区间。
    p_diff = 2.0 * min((int(np.sum(diffs_arr <= 0)) + 1) / (len(diffs_arr) + 1),
                       (int(np.sum(diffs_arr >= 0)) + 1) / (len(diffs_arr) + 1))
    return ci_a, ci_diff, min(1.0, p_diff)


def _design_matrix(df, monetary_col="monetary_gbp"):
    """构造逻辑回归特征矩阵：log1p 变换缓解电商金额/频次右偏。"""
    recency = np.log1p(np.maximum(df["recency_days"].to_numpy(dtype=float), 0.0))
    freq = np.log1p(np.maximum(df["frequency"].to_numpy(dtype=float), 0.0))
    monetary = np.log1p(np.maximum(df[monetary_col].to_numpy(dtype=float), 0.0))
    tenure = np.log1p(np.maximum(df["tenure_days"].to_numpy(dtype=float), 0.0))
    return np.column_stack([recency, freq, monetary, tenure])


def fit_logistic_regression(X, y, l2=1.0, max_iter=50, tol=1e-6):
    """IRLS (Newton-Raphson) 拟合带 L2 正则的逻辑回归。"""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-9, 1.0, std)
    Xs = (X - mean) / std
    n, p = Xs.shape
    Xd = np.column_stack([np.ones(n), Xs])
    w = np.zeros(p + 1, dtype=float)
    penalty = np.diag(np.r_[0.0, np.full(p, l2)])
    for _ in range(max_iter):
        z = np.clip(Xd @ w, -30.0, 30.0)
        prob = 1.0 / (1.0 + np.exp(-z))
        weight = np.maximum(prob * (1.0 - prob), 1e-9)
        grad = Xd.T @ (prob - y) + penalty @ w
        hess = (Xd.T * weight) @ Xd + penalty
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.max(np.abs(step)) < tol:
            break
    return {"weights": w, "mean": mean, "std": std}


def predict_logistic_proba(model, X):
    X = np.asarray(X, dtype=float)
    Xs = (X - model["mean"]) / model["std"]
    Xd = np.column_stack([np.ones(len(Xs)), Xs])
    z = np.clip(Xd @ model["weights"], -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def assign_rfm_segments(df, monetary_col="monetary_gbp", high_value_quantile=0.75,
                        recent_days=30, inactive_days=90):
    """将可调参数的分层规则应用到截点前历史特征表。"""
    out = df.copy()
    threshold = float(out[monetary_col].quantile(high_value_quantile))
    out["segment"] = np.select([
        (out["recency_days"] <= recent_days) & (out["frequency"] >= 3) & (out[monetary_col] >= threshold),
        out["recency_days"] > inactive_days,
        out["recency_days"] <= recent_days,
    ], ["高价值活跃", "超过90天未购买", "近期活跃"], default="其他客户")
    return out, threshold


def rfm_quantile_score(df, monetary_col="monetary_gbp"):
    """经典 RFM 1-5 分位数打分（总分 3-15，分数越高代表历史表现越好）。"""
    r_pct = 1.0 - df["recency_days"].rank(method="average", pct=True)
    f_pct = df["frequency"].rank(method="average", pct=True)
    m_pct = df[monetary_col].rank(method="average", pct=True)
    r_score = np.ceil(np.clip(r_pct, 1e-6, 1.0) * 5).astype(int)
    f_score = np.ceil(np.clip(f_pct, 1e-6, 1.0) * 5).astype(int)
    m_score = np.ceil(np.clip(m_pct, 1e-6, 1.0) * 5).astype(int)
    return (r_score + f_score + m_score).to_numpy(dtype=float)


def evaluate_segments_oot(segmented_df):
    """统计各历史分层在未来观察窗口的回购率、95% Wilson 置信区间、Lift 与未来消费。"""
    total_customers = len(segmented_df)
    base_rate = float(segmented_df["future_repurchase"].mean()) if total_customers else 0.0
    total_future_spend = float(segmented_df["future_spend_gbp"].sum())
    order = ["高价值活跃", "近期活跃", "其他客户", "超过90天未购买"]
    rows = []
    for seg in order:
        sub = segmented_df[segmented_df["segment"].eq(seg)]
        n = len(sub)
        rep = int(sub["future_repurchase"].sum())
        rate, ci_low, ci_high = wilson_ci(rep, n)
        spend_sum = float(sub["future_spend_gbp"].sum())
        rows.append({
            "segment": seg,
            "customers": n,
            "customer_share": n / total_customers if total_customers else 0.0,
            "repurchased": rep,
            "repurchase_rate": rate,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "lift_vs_base": rate / base_rate if base_rate > 0 else np.nan,
            "mean_future_spend_gbp": float(sub["future_spend_gbp"].mean()) if n else 0.0,
            "median_future_spend_gbp": float(sub["future_spend_gbp"].median()) if n else 0.0,
            "total_future_spend_gbp": spend_sum,
            "future_spend_share": spend_sum / total_future_spend if total_future_spend > 0 else 0.0,
        })
    return pd.DataFrame(rows)


def _evaluate_models(test_df, train_df=None, monetary_col="monetary_gbp"):
    """对比 Recency 基线、RFM 分位数打分与时间前向训练的逻辑回归。"""
    y_test = test_df["future_repurchase"].to_numpy(dtype=int)
    recency_score = -test_df["recency_days"].to_numpy(dtype=float)
    rfm_score = rfm_quantile_score(test_df, monetary_col=monetary_col)

    scores = [
        ("仅按最近购买时间 (Recency)", recency_score, None),
        ("RFM 五分位加总得分", rfm_score, None),
    ]
    model_info = None
    if train_df is not None and len(train_df) >= 20 and train_df["future_repurchase"].nunique() == 2:
        X_train = _design_matrix(train_df, monetary_col=monetary_col)
        y_train = train_df["future_repurchase"].to_numpy(dtype=int)
        model = fit_logistic_regression(X_train, y_train, l2=1.0)
        X_test = _design_matrix(test_df, monetary_col=monetary_col)
        lr_prob = predict_logistic_proba(model, X_test)
        scores.append(("时间前向逻辑回归 (R+F+M+Tenure)", lr_prob, lr_prob))
        model_info = {
            "train_customers": int(len(train_df)),
            "train_base_rate": float(y_train.mean()),
            "feature_names": ["intercept", "log1p_recency", "log1p_frequency", "log1p_monetary", "log1p_tenure"],
            "weights": [round(float(w), 4) for w in model["weights"]],
        }

    rows = []
    curve_data = {}
    for name, score, prob in scores:
        auc = roc_auc_score(y_test, score)
        ci_auc, ci_diff, p_diff = bootstrap_auc_ci(
            y_test, score, recency_score if name != "仅按最近购买时间 (Recency)" else None
        )
        ap = average_precision(y_test, score)
        _, top20_rate, top20_lift, top20_capture = top_k_metrics(y_test, score, frac=0.20)
        brier = brier_score(y_test, prob) if prob is not None else np.nan
        rows.append({
            "model": name,
            "roc_auc": auc,
            "auc_ci_low": ci_auc[0],
            "auc_ci_high": ci_auc[1],
            "auc_diff_vs_recency": auc - roc_auc_score(y_test, recency_score) if name != "仅按最近购买时间 (Recency)" else 0.0,
            "auc_diff_ci_low": ci_diff[0],
            "auc_diff_ci_high": ci_diff[1],
            "auc_diff_p_value": p_diff,
            "pr_auc": ap,
            "top20_repurchase_rate": top20_rate,
            "top20_lift": top20_lift,
            "top20_capture_rate": top20_capture,
            "brier_score": brier,
        })
        fpr, tpr = roc_curve_points(y_test, score)
        curve_data[name] = {"fpr": fpr, "tpr": tpr, "auc": auc, "score": score}

    return pd.DataFrame(rows), curve_data, model_info


def _sensitivity_row(label, df, train_df=None, monetary_col="monetary_gbp",
                     high_value_quantile=0.75, recent_days=30, inactive_days=90):
    seg_df, _ = assign_rfm_segments(
        df, monetary_col=monetary_col, high_value_quantile=high_value_quantile,
        recent_days=recent_days, inactive_days=inactive_days,
    )
    seg_perf = evaluate_segments_oot(seg_df).set_index("segment")
    y = seg_df["future_repurchase"].to_numpy(dtype=int)
    auc_recency = roc_auc_score(y, -seg_df["recency_days"].to_numpy(dtype=float))
    auc_rfm = roc_auc_score(y, rfm_quantile_score(seg_df, monetary_col=monetary_col))
    auc_lr = np.nan
    if train_df is not None and len(train_df) >= 20 and train_df["future_repurchase"].nunique() == 2:
        model = fit_logistic_regression(_design_matrix(train_df, monetary_col), train_df["future_repurchase"].to_numpy(dtype=int))
        auc_lr = roc_auc_score(y, predict_logistic_proba(model, _design_matrix(seg_df, monetary_col)))
    hv_rate = float(seg_perf.loc["高价值活跃", "repurchase_rate"])
    inact_rate = float(seg_perf.loc["超过90天未购买", "repurchase_rate"])
    return {
        "scenario": label,
        "customers": int(len(seg_df)),
        "base_repurchase_rate": float(y.mean()),
        "high_value_rate": hv_rate,
        "inactive_90d_rate": inact_rate,
        "rate_gap_hv_minus_inactive": hv_rate - inact_rate,
        "auc_recency": auc_recency,
        "auc_rfm_score": auc_rfm,
        "auc_logistic": auc_lr,
    }


def run_backtest(connection, train_cutoff="2011-06-01", feature_cutoff="2011-09-01", eval_end="2011-12-01"):
    """执行完整的时间切分回测、模型对比、统计检验与敏感性分析。"""
    train_df = query(connection, "04_rfm_backtest.sql", {
        "feature_cutoff": train_cutoff, "eval_end": feature_cutoff,
    })
    test_df = query(connection, "04_rfm_backtest.sql", {
        "feature_cutoff": feature_cutoff, "eval_end": eval_end,
    })

    segmented, threshold = assign_rfm_segments(test_df)
    segment_perf = evaluate_segments_oot(segmented)
    model_comp, curve_data, model_info = _evaluate_models(test_df, train_df=train_df)

    # 统计检验：高价值活跃 vs 超过90天未购买
    seg_idx = segment_perf.set_index("segment")
    diff_hv_inact, z_hv_inact, p_hv_inact = two_proportion_z_test(
        int(seg_idx.loc["高价值活跃", "repurchased"]), int(seg_idx.loc["高价值活跃", "customers"]),
        int(seg_idx.loc["超过90天未购买", "repurchased"]), int(seg_idx.loc["超过90天未购买", "customers"]),
    )

    # 敏感性分析：截点时间、分层阈值、取消净额口径、剔除 Top 1% 批发大单客户
    aug_df = query(connection, "04_rfm_backtest.sql", {"feature_cutoff": "2011-08-01", "eval_end": eval_end})
    oct_df = query(connection, "04_rfm_backtest.sql", {"feature_cutoff": "2011-10-01", "eval_end": eval_end})
    p99 = float(test_df["monetary_gbp"].quantile(0.99))
    no_outlier_test = test_df[test_df["monetary_gbp"] <= p99].copy()
    p99_train = float(train_df["monetary_gbp"].quantile(0.99))
    no_outlier_train = train_df[train_df["monetary_gbp"] <= p99_train].copy()

    sensitivity = pd.DataFrame([
        _sensitivity_row("基准设置 (2011-09-01 截点, 正向金额, P75)", test_df, train_df),
        _sensitivity_row("时间截点提前至 2011-08-01 (观察 4 个月)", aug_df),
        _sensitivity_row("时间截点延后至 2011-10-01 (观察 2 个月)", oct_df),
        _sensitivity_row("提高高价值门槛至 P90 (更严苛)", test_df, train_df, high_value_quantile=0.90),
        _sensitivity_row("放宽活跃窗口至 45 天 / 流失边界 60 天", test_df, train_df, recent_days=45, inactive_days=60),
        _sensitivity_row("金额改用扣除取消贷记的净金额 (net_monetary)", test_df, train_df, monetary_col="net_monetary_gbp"),
        _sensitivity_row("剔除历史消费 Top 1% 疑似批发大单客户", no_outlier_test, no_outlier_train),
    ])

    summary = {
        "train_cutoff": train_cutoff,
        "feature_cutoff": feature_cutoff,
        "eval_end": eval_end,
        "test_customers": int(len(test_df)),
        "test_repurchased": int(test_df["future_repurchase"].sum()),
        "test_base_repurchase_rate": float(test_df["future_repurchase"].mean()),
        "high_value_threshold_gbp": round(threshold, 2),
        "p99_monetary_cutoff_gbp": round(p99, 2),
        "z_test_hv_vs_inactive": {
            "rate_diff": round(float(diff_hv_inact), 4),
            "z_stat": round(float(z_hv_inact), 2),
            "p_value": float(p_hv_inact),
        },
        "logistic_model": model_info,
    }
    return {
        "test_df": segmented,
        "segment_perf": segment_perf,
        "model_comp": model_comp,
        "curve_data": curve_data,
        "sensitivity": sensitivity,
        "summary": summary,
    }
