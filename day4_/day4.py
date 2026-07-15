from pathlib import Path

import pandas as pd
import numpy as np

pd.set_option("display.max_columns", None)
pd.set_option("display.float_format", lambda x: f"{x:.2f}")

candidates = [
    Path("../data/E Commerce Dataset.xlsx"),
    Path("data/E Commerce Dataset.xlsx"),
    Path(r"C:\Users\陈陈陈\Desktop\day4_\data\E Commerce Dataset.xlsx"),
]
DATA_PATH = next((path for path in candidates if path.exists()), None)

if DATA_PATH is None:
    raise FileNotFoundError("未找到 E Commerce Dataset.xlsx，请修改 DATA_PATH。")

df = pd.read_excel(DATA_PATH, sheet_name="E Comm")
print(f"读取文件：{DATA_PATH}")
print(f"数据形状：{df.shape[0]} 行，{df.shape[1]} 列")
df.head()

#任务一
df.info()

#任务二
import pandas as pd

# 统计缺失数量
missing_count = df.isna().sum()
# 缺失比例转百分比，保留2位小数
missing_ratio = (df.isna().mean() * 100).round(2)

# 构建缺失报告
missing_report = pd.DataFrame({
    "缺失数量": missing_count,
    "缺失比例(%)": missing_ratio
})

# 按缺失数量降序排序
missing_report = missing_report.sort_values(by="缺失数量", ascending=False)

# 普通py文件用print打印
print(missing_report)

 #任务三
# 完全重复的总行数
duplicate_rows = df.duplicated().sum()

# CustomerID出现重复的用户数量（有重复的ID个数）
# 先统计每个ID出现次数，筛选出现大于1次的，计数
id_counts = df["CustomerID"].value_counts()
duplicate_customer_ids = (id_counts > 1).sum()

print("完全重复行数：", duplicate_rows)
print("CustomerID 重复数量：", duplicate_customer_ids)

#任务四
numeric_missing_cols = [
    "Tenure",
    "WarehouseToHome",
    "HourSpendOnApp",
    "OrderAmountHikeFromlastYear",
    "CouponUsed",
    "OrderCount",
    "DaySinceLastOrder",
]

# 循环逐列使用中位数填充缺失值
for col in numeric_missing_cols:
    median_val = df[col].median()
    df[col] = df[col].fillna(median_val)

# 输出填充后这些字段剩余缺失值数量
print(df[numeric_missing_cols].isna().sum())

#任务五
category_cols = [
    "PreferredLoginDevice",
    "PreferredPaymentMode",
    "PreferedOrderCat",
]

for col in category_cols:
    print(f"\n{col}")
    print(df[col].value_counts())

#任务六
# 登录设备字段映射
df["PreferredLoginDevice"] = df["PreferredLoginDevice"].replace({
    "Phone": "Mobile Phone",
    "Mobile": "Mobile Phone"
})

# 支付方式字段映射
df["PreferredPaymentMode"] = df["PreferredPaymentMode"].replace({
    "COD": "Cash on Delivery",
    "CC": "Credit Card"
})

# 订单品类无替换规则，无需修改
# df["PreferedOrderCat"] = df["PreferedOrderCat"]

# 分类字段列表
category_cols = ["PreferredLoginDevice", "PreferredPaymentMode", "PreferedOrderCat"]

# 循环输出各字段标准化后的类别频数
for col in category_cols:
    print(f"\n{col}")
    print(df[col].value_counts())

def iqr_outlier_summary(series):
    """返回数值字段的 IQR 候选异常值摘要。"""
    series = series.dropna()
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    return pd.Series({
        "Q1": q1,
        "Q3": q3,
        "下限": lower,
        "上限": upper,
        "候选异常值数量": ((series < lower) | (series > upper)).sum()
    })

#任务七
# 调用IQR异常值检测函数查看三个字段异常情况
print("==== WarehouseToHome 异常值汇总 ====")
print(iqr_outlier_summary(df["WarehouseToHome"]))

print("\n==== OrderCount 异常值汇总 ====")
print(iqr_outlier_summary(df["OrderCount"]))

print("\n==== CashbackAmount 异常值汇总 ====")
print(iqr_outlier_summary(df["CashbackAmount"]))

# 结论：候选异常值不能直接删除，因为
# 1. IQR识别出的只是统计极值，不一定是错误脏数据，可能是业务真实存在的特殊用户；
# 2. 直接删除会损失样本量，缩小数据集，干扰后续流失建模、统计分析结果；
# 3. 极端样本有业务研究价值（高频下单、高额返利、远距离配送客户），直接剔除会丢失细分人群特征；
# 4. 随意删除会改变原始数据分布，均值、分位数、模型预测都会出现偏差；
# 正确做法：先区分录入错误与合理极值，错误数据修正填充，真实极值保留或做分箱、对数变换处理。

#任务八
# 构建业务违规统计字典
rules = {
    "使用时长小于 0": (df["HourSpendOnApp"] < 0).sum(),
    "仓库距离小于 0": (df["WarehouseToHome"] < 0).sum(),
    "订单数小于或等于 0": (df["OrderCount"] <= 0).sum(),
    "返现金额小于 0": (df["CashbackAmount"] < 0).sum(),
}

# 转为Series输出查看
print(pd.Series(rules))

import os

# 1. 数据清洗校验断言
numeric_missing_cols = [
    "Tenure",
    "WarehouseToHome",
    "HourSpendOnApp",
    "OrderAmountHikeFromlastYear",
    "CouponUsed",
    "OrderCount",
    "DaySinceLastOrder",
]

# 校验数值列无缺失
assert df[numeric_missing_cols].isna().sum().sum() == 0, "数值字段仍有缺失值"
# 校验登录设备同义值合并完成
assert "Phone" not in df["PreferredLoginDevice"].unique(), "登录设备尚未统一"
assert "Mobile" not in df["PreferredLoginDevice"].unique(), "登录设备尚未统一"
# 校验支付方式简写已替换
assert "COD" not in df["PreferredPaymentMode"].unique(), "支付方式尚未统一"
assert "CC" not in df["PreferredPaymentMode"].unique(), "支付方式尚未统一"

print("数据清洗验收通过。")

# 2. 校验输出目录，不存在则自动创建
output_dir = "output"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 3. 导出清洗后数据集
output_path = os.path.join(output_dir, "cleaned_ecommerce_data.xlsx")
df.to_excel(output_path, index=False)
print(f"清洗完成，数据已导出至：{output_path}")

#任务九
from pathlib import Path

# 定义导出路径
OUTPUT_PATH = Path("../output/ecommerce_customer_cleaned.csv")
# 创建上级文件夹，已存在不会报错
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# 导出csv，不保存索引，utf-8-sig编码兼容中文打开
df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

# 打印完整绝对路径
print(f"已导出：{OUTPUT_PATH.resolve()}")



