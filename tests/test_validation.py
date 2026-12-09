"""时间切分回测与统计检验的单元测试（纯内存小样本，不依赖外部数据）。"""
import math
import unittest

import numpy as np
import pandas as pd

from src.analysis import COLUMNS, build_database, calendar_months, prepare_lines, query
from src.validation import (
    assign_rfm_segments,
    bootstrap_auc_ci,
    evaluate_segments_oot,
    fit_logistic_regression,
    predict_logistic_proba,
    roc_auc_score,
    two_proportion_z_test,
    wilson_ci,
)


class ValidationRulesTest(unittest.TestCase):
    def setUp(self):
        rows = [
            # 客户 1：截点 2011-04-01 前买 3 单（含 1 笔取消），截点后完整窗买 1 单
            ["A1", "P1", "Item", 1, "2011-01-10", 100.0, "1", "UK"],
            ["A2", "P1", "Item", 1, "2011-02-10", 100.0, "1", "UK"],
            ["A3", "P1", "Item", 1, "2011-03-20", 100.0, "1", "UK"],
            ["CA3", "P1", "Item", -1, "2011-03-25", 40.0, "1", "UK"],
            ["F1", "P1", "Item", 1, "2011-04-15", 50.0, "1", "UK"],
            # 客户 2：仅在截点前买 1 单，超过 90 天未买（2011-01-01 距 04-01 为 90 天；2010-12-20 为 102 天）
            ["B1", "P1", "Item", 1, "2010-12-20", 20.0, "2", "UK"],
            # 客户 3：仅在截点前买 1 单，截点后在 eval_end (2011-05-01) 之后才买 -> 不应计入未来回购
            ["E1", "P1", "Item", 1, "2011-03-25", 30.0, "3", "UK"],
            ["E2", "P1", "Item", 1, "2011-05-05", 80.0, "3", "UK"],
            # 客户 4：仅在截点后出现 -> 不应进入历史特征表
            ["D1", "P1", "Item", 1, "2011-04-20", 60.0, "4", "UK"],
        ]
        self.raw = pd.DataFrame(rows, columns=COLUMNS)
        self.raw["InvoiceDate"] = pd.to_datetime(self.raw["InvoiceDate"])
        self.lines = prepare_lines(self.raw)
        self.db = build_database(self.lines, calendar_months(self.raw), ":memory:")
        self.addCleanup(self.db.close)

    def test_backtest_sql_prevents_leakage_and_handles_credits(self):
        bt = query(self.db, "04_rfm_backtest.sql", {
            "feature_cutoff": "2011-04-01",
            "eval_end": "2011-05-01",
        }).set_index("customer_id")
        self.assertEqual(set(bt.index), {"1", "2", "3"})
        self.assertEqual(bt.loc["1", "frequency"], 3)
        self.assertEqual(bt.loc["1", "monetary_gbp"], 300.0)
        self.assertEqual(bt.loc["1", "cancellation_credit_gbp"], 40.0)
        self.assertEqual(bt.loc["1", "net_monetary_gbp"], 260.0)
        self.assertEqual(bt.loc["1", "future_repurchase"], 1)
        self.assertEqual(bt.loc["1", "future_spend_gbp"], 50.0)
        # 客户 3 在 2011-05-05 的订单在 eval_end 之外，不计入回购
        self.assertEqual(bt.loc["3", "future_repurchase"], 0)
        self.assertEqual(bt.loc["3", "future_spend_gbp"], 0.0)

    def test_roc_auc_exact_and_ties(self):
        y = [1, 1, 0, 0]
        self.assertAlmostEqual(roc_auc_score(y, [0.9, 0.8, 0.2, 0.1]), 1.0)
        self.assertAlmostEqual(roc_auc_score(y, [0.1, 0.2, 0.8, 0.9]), 0.0)
        self.assertAlmostEqual(roc_auc_score(y, [0.5, 0.5, 0.5, 0.5]), 0.5)

    def test_bootstrap_reports_finite_resolution(self):
        y = np.array([0, 1] * 50)
        better = y.astype(float)
        worse = 1 - better
        auc_ci, diff_ci, p = bootstrap_auc_ci(y, better, worse, n_boot=100, seed=7)
        self.assertGreater(p, 0)
        self.assertGreater(diff_ci[0], 0)
        self.assertLessEqual(auc_ci[1], 1)

    def test_wilson_ci_and_two_proportion_z_test(self):
        p, lo, hi = wilson_ci(30, 100)
        self.assertAlmostEqual(p, 0.30)
        self.assertTrue(0.20 < lo < p < hi < 0.41)
        diff, z, p_val = two_proportion_z_test(80, 100, 20, 100)
        self.assertAlmostEqual(diff, 0.60)
        self.assertGreater(z, 7.0)
        self.assertLess(p_val, 1e-10)

    def test_logistic_regression_learns_signal(self):
        rng = np.random.default_rng(7)
        x1 = rng.normal(size=200)
        x2 = rng.normal(size=200)
        X = np.column_stack([x1, x2])
        prob_true = 1.0 / (1.0 + np.exp(-(2.0 * x1 - 1.5 * x2)))
        y = (prob_true > 0.5).astype(int)
        model = fit_logistic_regression(X, y, l2=0.5)
        pred = predict_logistic_proba(model, X)
        self.assertGreater(roc_auc_score(y, pred), 0.98)

    def test_segment_oot_aggregation_sums_match(self):
        bt = query(self.db, "04_rfm_backtest.sql", {
            "feature_cutoff": "2011-04-01",
            "eval_end": "2011-05-01",
        })
        seg_df, _ = assign_rfm_segments(bt)
        perf = evaluate_segments_oot(seg_df)
        self.assertEqual(int(perf["customers"].sum()), len(bt))
        self.assertEqual(int(perf["repurchased"].sum()), int(bt["future_repurchase"].sum()))
        self.assertTrue(math.isclose(perf["total_future_spend_gbp"].sum(), bt["future_spend_gbp"].sum(), abs_tol=1e-6))


if __name__ == "__main__":
    unittest.main()
