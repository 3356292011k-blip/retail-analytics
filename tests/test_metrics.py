"""用可手算的小数据验证业务口径，不依赖网络或完整数据。"""
import sqlite3
import unittest

import pandas as pd

from src.analysis import COLUMNS, build_database, calendar_months, prepare_lines, query, rfm_segments


class BusinessRulesTest(unittest.TestCase):
    def setUp(self):
        rows = [
            ["A", "P1", "Item", 2, "2011-01-01", 10.0, "1", "UK"],
            ["A", "P1", "Item", 2, "2011-01-01", 10.0, "1", "UK"],
            ["B", "P1", "Item", 1, "2011-01-31", 5.0, "2", "UK"],
            ["CA", "P1", "Item", -1, "2011-02-02", 10.0, "1", "UK"],
            ["D", "P1", "Item", 1, "2011-02-03", 20.0, None, "UK"],
            ["E", "P1", "Item", 1, "2011-02-15", 15.0, "3", "UK"],
            ["F", "P1", "Item", 1, "2011-03-01", 30.0, "1", "UK"],
            ["G", "P1", "Item", 1, "2011-03-31", 5.0, "4", "UK"],
            ["H", "P1", "Item", 1, "2011-04-09", 40.0, "1", "UK"],
            ["ADJUST", "P1", "Item", -2, "2011-02-10", 8.0, None, "UK"],
            ["FREE", "P1", "Item", 1, "2011-02-10", 0.0, "1", "UK"],
        ]
        self.raw = pd.DataFrame(rows, columns=COLUMNS)
        self.raw["InvoiceDate"] = pd.to_datetime(self.raw["InvoiceDate"])
        self.lines = prepare_lines(self.raw)
        self.db = build_database(self.lines, calendar_months(self.raw), ":memory:")
        self.addCleanup(self.db.close)

    def test_duplicates_and_adjustments(self):
        self.assertEqual(len(self.lines), 10)
        self.assertEqual(self.lines["line_type"].value_counts().to_dict(),
                         {"purchase": 7, "excluded": 2, "cancellation_credit": 1})

    def test_anonymous_orders_and_cancellations(self):
        monthly = query(self.db, "01_monthly_sales.sql").set_index("month")
        self.assertEqual(monthly.loc["2011-01", "gross_purchase_gbp"], 25)
        feb = monthly.loc["2011-02"]
        self.assertEqual(feb["orders"], 2)
        self.assertEqual(feb["known_customers"], 1)
        self.assertEqual(feb["gross_purchase_gbp"], 35)
        self.assertEqual(feb["cancellation_credit_gbp"], 10)
        self.assertEqual(feb["net_recorded_gbp"], 25)
        self.assertEqual(feb["average_order_gbp"], 17.5)

    def test_zero_retention_is_different_from_unobserved(self):
        cohort = query(self.db, "02_cohort_retention.sql")
        jan = cohort[cohort["cohort_month"].eq("2011-01")].set_index("age_month")
        self.assertEqual(jan.loc[0, "retention_rate"], 1)
        self.assertEqual(jan.loc[1, "retention_rate"], 0)
        self.assertEqual(jan.loc[2, "retention_rate"], 0.5)
        self.assertTrue(pd.isna(jan.loc[3, "retention_rate"]))

    def test_incomplete_month_has_no_mom_comparison(self):
        monthly = query(self.db, "01_monthly_sales.sql").set_index("month")
        self.assertEqual(monthly.loc["2011-04", "is_complete"], 0)
        self.assertTrue(pd.isna(monthly.loc["2011-04", "gross_mom_rate"]))

    def test_rfm_uses_cutoff_and_known_customers(self):
        rfm = query(self.db, "03_customer_rfm.sql", {"cutoff": "2011-04-01"}).set_index("customer_id")
        self.assertEqual(len(rfm), 4)
        self.assertEqual(rfm.loc["1", "frequency"], 2)
        self.assertEqual(rfm.loc["1", "monetary_gbp"], 50)
        self.assertEqual(rfm.loc["1", "recency_days"], 31)
        segmented, _ = rfm_segments(rfm.reset_index())
        self.assertEqual(len(segmented), segmented["customer_id"].nunique())

    def test_conflicting_customers_on_one_invoice_fail(self):
        changed = self.lines.copy()
        changed.loc[changed["invoice_no"].eq("B"), "invoice_no"] = "A"
        with self.assertRaisesRegex(ValueError, "多个客户"):
            build_database(changed, calendar_months(self.raw), ":memory:")


if __name__ == "__main__":
    unittest.main()
