"""第一节 Python：读数据、看字段、查缺失；不修改原始文件。"""
from pathlib import Path

import pandas as pd

project = Path(__file__).resolve().parents[1]
data = pd.read_excel(project / "data/raw/Online Retail.xlsx", engine="openpyxl")

print("前五行：")
print(data.head().to_string(index=False))
print("\n明细行数：", len(data))
print("单据编号数（含取消单据）：", data["InvoiceNo"].nunique())
print("\n各列缺失值：")
print(data.isna().sum())
print("\n完全重复的额外行数：", data.duplicated().sum())

# 练习：自己补充两行代码，打印最早和最晚的 InvoiceDate。
# 练习：统计 CustomerID 缺失的比例，并用一句话解释分母是什么。
