"""数据读取、质量检查和口径整理。统计查询保留在 sql/ 中。"""
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country"]


def read_raw(path):
    data = pd.read_excel(path, engine="openpyxl", dtype={
        "InvoiceNo": "string", "StockCode": "string", "Description": "string",
        "CustomerID": "string", "Country": "string",
    })
    if list(data.columns) != COLUMNS:
        raise ValueError(f"数据列与 UCI 原版不符：{list(data.columns)}")
    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"], errors="raise")
    for column in ["Quantity", "UnitPrice"]:
        data[column] = pd.to_numeric(data[column], errors="raise")
    return data


def profile_raw(data):
    """先记录原始数据问题，再清洗；各异常项可能重叠。"""
    return {
        "raw_rows": len(data),
        "raw_invoice_ids": int(data["InvoiceNo"].nunique()),
        "raw_customer_ids": int(data["CustomerID"].nunique()),
        "first_timestamp": str(data["InvoiceDate"].min()),
        "last_timestamp": str(data["InvoiceDate"].max()),
        "missing_by_column": {k: int(v) for k, v in data.isna().sum().items()},
        "exact_duplicate_rows_after_first": int(data.duplicated().sum()),
        "c_prefix_rows": int(data["InvoiceNo"].str.upper().str.startswith("C", na=False).sum()),
        "negative_quantity_rows": int(data["Quantity"].lt(0).sum()),
        "nonpositive_price_rows": int(data["UnitPrice"].le(0).sum()),
    }


def prepare_lines(raw):
    """基准假设：8 个原始字段完全相同的额外记录视为重复导入。"""
    lines = raw.drop_duplicates().copy().rename(columns={
        "InvoiceNo": "invoice_no", "StockCode": "stock_code", "Description": "description",
        "Quantity": "quantity", "InvoiceDate": "invoice_date", "UnitPrice": "unit_price",
        "CustomerID": "customer_id", "Country": "country",
    })
    lines["amount_gbp"] = lines["quantity"] * lines["unit_price"]
    cancellation = lines["invoice_no"].str.upper().str.startswith("C", na=False)
    valid = (lines["invoice_no"].notna() & lines["invoice_date"].notna()
             & np.isfinite(lines["quantity"]) & np.isfinite(lines["unit_price"]))
    purchase = valid & ~cancellation & lines["quantity"].gt(0) & lines["unit_price"].gt(0)
    credit = valid & cancellation & lines["quantity"].lt(0) & lines["unit_price"].gt(0)
    # 不把所有负数量都解释成退货：非 C 负数量可能是库存调整。
    lines["line_type"] = np.select([purchase.fillna(False).to_numpy(dtype=bool),
                                     credit.fillna(False).to_numpy(dtype=bool)],
                                    ["purchase", "cancellation_credit"], default="excluded")
    lines["month"] = lines["invoice_date"].dt.strftime("%Y-%m")
    lines["invoice_date"] = lines["invoice_date"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return lines


def calendar_months(raw):
    first = raw["InvoiceDate"].min().normalize()
    last = raw["InvoiceDate"].max().normalize()
    periods = pd.period_range(first, last, freq="M")
    return pd.DataFrame([{
        "month": str(period), "month_index": period.year * 12 + period.month,
        "is_complete": int(period.start_time.normalize() >= first
                           and period.end_time.normalize() <= last),
    } for period in periods])


def build_database(lines, months, path):
    connection = sqlite3.connect(path)
    lines.to_sql("line_items", connection, if_exists="replace", index=False)
    months.to_sql("months", connection, if_exists="replace", index=False)
    # 一个 invoice_no 应只对应一个已知客户。冲突时停止，避免随意归属。
    conflict = connection.execute("""
        SELECT invoice_no FROM line_items WHERE line_type = 'purchase'
        GROUP BY invoice_no HAVING COUNT(DISTINCT customer_id) > 1
        LIMIT 1
    """).fetchone()
    if conflict:
        connection.close()
        raise ValueError(f"同一订单出现多个客户：{conflict[0]}")
    connection.executescript((ROOT / "sql/00_build_orders.sql").read_text(encoding="utf-8"))
    return connection


def query(connection, name, params=None):
    return pd.read_sql_query((ROOT / "sql" / name).read_text(encoding="utf-8"), connection, params=params)


def rfm_segments(rfm):
    """人为规则分层，只描述历史行为；不是预测模型或最优营销策略。"""
    rfm = rfm.copy()
    threshold = float(rfm["monetary_gbp"].quantile(0.75))
    rfm["segment"] = np.select([
        (rfm["recency_days"] <= 30) & (rfm["frequency"] >= 3) & (rfm["monetary_gbp"] >= threshold),
        rfm["recency_days"] > 90,
        rfm["recency_days"] <= 30,
    ], ["高价值活跃", "超过90天未购买", "近期活跃"], default="其他客户")
    return rfm, threshold


def save_json(value, path):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
