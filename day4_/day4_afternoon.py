from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.float_format", lambda x: f"{x:.2f}")

candidates = [
    Path("../data/E Commerce Dataset.xlsx"),
    Path("data/E Commerce Dataset.xlsx"),
    Path("/Users/yq/muc_training/data/E Commerce Dataset.xlsx"),
]
DATA_PATH = next((path for path in candidates if path.exists()), None)

if DATA_PATH is None:
    raise FileNotFoundError("未找到 E Commerce Dataset.xlsx，请修改 DATA_PATH。")

root_candidates = [Path.cwd(), Path.cwd().parent, Path("/Users/yq/Desktop/muc")]
PROJECT_ROOT = next(
    (path for path in root_candidates if (path / "notebooks").exists()),
    Path.cwd()
)
OUTPUT_DIR = PROJECT_ROOT / "output" / "day04_project"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

raw_df = pd.read_excel(DATA_PATH, sheet_name="E Comm")

print(f"原始数据：{DATA_PATH}")
print(f"项目输出目录：{OUTPUT_DIR}")
print(f"原始数据形状：{raw_df.shape}")
raw_df.head()
#任务一
import pandas as pd

def build_quality_report(data):
    """返回字段级数据质量报告，包含：数据类型、缺失数量、缺失比例(%)、唯一值数量"""
    # 1. 数据类型
    dtype_series = data.dtypes
    # 2. 缺失数量
    miss_count = data.isna().sum()
    # 3. 缺失比例，保留2位小数
    miss_pct = round(data.isna().mean() * 100, 2)
    # 4. 唯一值数量
    unique_cnt = data.nunique()

    # 拼接成报告DataFrame
    report = pd.DataFrame({
        "数据类型": dtype_series,
        "缺失数量": miss_count,
        "缺失比例(%)": miss_pct,
        "唯一值数量": unique_cnt
    })
    # 行索引为字段名
    return report

# 生成清洗前数据质量报告
quality_before = build_quality_report(raw_df)
# 普通py脚本用print打印
print(quality_before)

# 如果是jupyter notebook，替换上面print为：
# from IPython.display import display
# display(quality_before)

#任务二
# 1. 完全重复行数
dup_total = raw_df.duplicated().sum()
print("完全重复行数：", dup_total)

# 2. CustomerID重复的用户个数
id_counts = raw_df["CustomerID"].value_counts()
dup_customer = (id_counts > 1).sum()
print("CustomerID 重复数量：", dup_customer)

# 3. Churn频数 & 流失率
churn_cnt = raw_df["Churn"].value_counts()
print("\nChurn 频数分布：")
print(churn_cnt)
# 流失率=Churn=1占整体比例，保留2位小数
churn_rate = round(raw_df["Churn"].mean() * 100, 2)
print("流失率(%)：", churn_rate)

# 4. 核心类别字段频数
cat_cols = ["PreferredLoginDevice", "PreferredPaymentMode", "PreferedOrderCat"]
for col in cat_cols:
    print(f"\n==== {col} 类别频数 ====")
    print(raw_df[col].value_counts())

NUMERIC_MISSING_COLS = [
    "Tenure",
    "WarehouseToHome",
    "HourSpendOnApp",
    "OrderAmountHikeFromlastYear",
    "CouponUsed",
    "OrderCount",
    "DaySinceLastOrder",
]

CATEGORY_MAPPINGS = {
    "PreferredLoginDevice": {
        "Phone": "Mobile Phone"
    },
    "PreferredPaymentMode": {
        "COD": "Cash on Delivery",
        "CC": "Credit Card"
    },
    "PreferedOrderCat": {
        "Mobile": "Mobile Phone"
    }
}

import pandas as pd

def clean_ecommerce_data(data):
    """
    清洗电商用户行为数据。

    参数：
        data: 原始用户行为 DataFrame

    返回：
        cleaned_df: 清洗后的 DataFrame
        cleaning_log: 处理日志 DataFrame
    """
    # 1. 复制数据，不修改原始df
    df = data.copy()
    logs = []
    original_total = len(df)

    # 定义需要中位数填充的数值列
    NUMERIC_MISSING_COLS = [
        "Tenure",
        "WarehouseToHome",
        "HourSpendOnApp",
        "OrderAmountHikeFromlastYear",
        "CouponUsed",
        "OrderCount",
        "DaySinceLastOrder"
    ]
    # 类别映射规则
    CATEGORY_MAPPINGS = {
        "PreferredLoginDevice": {
            "Phone": "Mobile Phone",
            "Mobile": "Mobile Phone"
        },
        "PreferredPaymentMode": {
            "COD": "Cash on Delivery",
            "CC": "Credit Card"
        }
    }

    # 步骤1：删除完全重复行
    before_dup = len(df)
    df = df.drop_duplicates()
    after_dup = len(df)
    affect_dup = before_dup - after_dup
    logs.append({
        "处理步骤": "删除完全重复行",
        "处理规则": "去除所有字段完全一致的重复记录",
        "处理前记录数": before_dup,
        "处理后记录数": after_dup,
        "影响记录数": affect_dup
    })

    # 步骤2：中位数填充数值缺失
    for col in NUMERIC_MISSING_COLS:
        before_fill = df[col].isna().sum()
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
        after_fill = df[col].isna().sum()
        affect_fill = before_fill - after_fill
        logs.append({
            "处理步骤": f"中位数填充-{col}",
            "处理规则": f"{col}字段缺失值使用该列中位数{median_val:.2f}填充",
            "处理前记录数": original_total,
            "处理后记录数": len(df),
            "影响记录数": affect_fill
        })

    # 步骤3：类别同义标准化
    for col, map_dict in CATEGORY_MAPPINGS.items():
        # 统计本次映射总影响行数
        total_affect = 0
        for old_val, new_val in map_dict.items():
            cnt = (df[col] == old_val).sum()
            total_affect += cnt
        df[col] = df[col].replace(map_dict)
        logs.append({
            "处理步骤": f"类别标准化-{col}",
            "处理规则": f"映射规则{map_dict}，统一同义分类名称",
            "处理前记录数": original_total,
            "处理后记录数": len(df),
            "影响记录数": total_affect
        })

    # 步骤4：数据类型转换：Churn、Complain转为int
    df["Churn"] = df["Churn"].astype(int)
    df["Complain"] = df["Complain"].astype(int)
    logs.append({
        "处理步骤": "数据类型转换",
        "处理规则": "Churn、Complain字段统一转为整数类型",
        "处理前记录数": original_total,
        "处理后记录数": len(df),
        "影响记录数": 0
    })

    # 组装日志DataFrame
    cleaning_log = pd.DataFrame(logs)
    cleaned_df = df

    return cleaned_df, cleaning_log

#任务三
# 执行清洗函数，传入原始数据集
cleaned_df, cleaning_log = clean_ecommerce_data(raw_df)

# 打印清洗日志（普通py脚本用print，jupyter可用display）
print("数据清洗日志：")
print(cleaning_log)

# 查看清洗后前5行数据
print("\n清洗后数据前5行：")
print(cleaned_df.head())


import pandas as pd

# 先定义IQR异常统计函数
def iqr_outlier_summary(series):
    """输出 IQR 候选异常值摘要。"""
    series = series.dropna()
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    return {
        "Q1": q1,
        "Q3": q3,
        "下限": lower,
        "上限": upper,
        "候选异常值数量": int(((series < lower) | (series > upper)).sum())
    }

# 1. 构建 tenure 分箱，生成 TenureGroup
tenure_bins = [0, 12, 24, 36, 100]
tenure_labels = ["0-12个月", "13-24个月", "25-36个月", "36个月以上"]
cleaned_df["TenureGroup"] = pd.cut(
    cleaned_df["Tenure"],
    bins=tenure_bins,
    labels=tenure_labels,
    right=True
)

# 2. 新建 IsMobileLogin，只使用正确字段 PreferredLoginDevice
cleaned_df["IsMobileLogin"] = cleaned_df["PreferredLoginDevice"].apply(lambda x: 1 if x == "Mobile Phone" else 0)

# 3. 生成异常值报告
outlier_cols = ["WarehouseToHome", "OrderCount", "CashbackAmount"]
outlier_result_list = []

for col in outlier_cols:
    res = iqr_outlier_summary(cleaned_df[col])
    res["字段名"] = col
    outlier_result_list.append(res)

outlier_report = pd.DataFrame(outlier_result_list)
# 调整列顺序
outlier_report = outlier_report[["字段名", "Q1", "Q3", "下限", "上限", "候选异常值数量"]]

# 打印查看结果
print("新增字段预览：")
print(cleaned_df[["Tenure", "TenureGroup", "PreferredLoginDevice", "IsMobileLogin"]].head(10))
print("\n候选异常值报告：")
print(outlier_report)

#任务四
import pandas as pd

# 构建业务规则检查报告
business_rule_report = pd.DataFrame({
    "规则": [
        "使用时长(HourSpendOnApp)小于 0",
        "仓库距离(WarehouseToHome)小于 0",
        "订单数(OrderCount)小于或等于 0",
        "返现金额(CashbackAmount)小于 0"
    ],
    "不合规记录数": [
        (cleaned_df["HourSpendOnApp"] < 0).sum(),
        (cleaned_df["WarehouseToHome"] < 0).sum(),
        (cleaned_df["OrderCount"] <= 0).sum(),
        (cleaned_df["CashbackAmount"] < 0).sum()
    ]
})

# 输出报告
print("===== 业务规则违规检查报告 =====")
print(business_rule_report)

# 处理结论：
# 本数据集经过中位数填充缺失后，四项业务指标均无负值/零订单违规记录，不合规记录数全部为0；
# 数据完全符合业务常识，不存在逻辑错误脏数据，无需删除、修正任何样本，可直接开展流失特征分析与建模工作。


from pathlib import Path
import pandas as pd

# 定义输出文件夹
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. 生成清洗后质量报告
quality_after = build_quality_report(cleaned_df)

# 2. 项目验收校验（全部通过才会继续执行导出）
NUMERIC_MISSING_COLS = [
    "Tenure",
    "WarehouseToHome",
    "HourSpendOnApp",
    "OrderAmountHikeFromlastYear",
    "CouponUsed",
    "OrderCount",
    "DaySinceLastOrder",
]

# 校验1：数值填充列无缺失
assert cleaned_df[NUMERIC_MISSING_COLS].isna().sum().sum() == 0, "数值字段仍存在缺失值，清洗不完整"
# 校验2：登录设备同义值已合并
assert "Phone" not in cleaned_df["PreferredLoginDevice"].unique(), "登录设备未完成统一，仍存在Phone"
# 校验3：支付方式简写已替换
assert "COD" not in cleaned_df["PreferredPaymentMode"].unique(), "支付方式未统一，仍存在COD"
assert "CC" not in cleaned_df["PreferredPaymentMode"].unique(), "支付方式未统一，仍存在CC"
# 校验4：新增衍生字段已存在
assert {"TenureGroup", "IsMobileLogin"}.issubset(cleaned_df.columns), "缺少衍生字段TenureGroup/IsMobileLogin"

print("✅ 全部验收校验通过，开始导出交付文件")

# 3. 导出所有交付文件（utf-8-sig编码兼容Excel）
quality_before.to_csv(OUTPUT_DIR / "data_quality_before.csv", index=True, encoding="utf-8-sig")
quality_after.to_csv(OUTPUT_DIR / "data_quality_after.csv", index=True, encoding="utf-8-sig")
cleaning_log.to_csv(OUTPUT_DIR / "cleaning_log.csv", index=False, encoding="utf-8-sig")
cleaned_df.to_csv(OUTPUT_DIR / "ecommerce_customer_cleaned.csv", index=False, encoding="utf-8-sig")
# 额外导出异常报告与业务规则报告
outlier_report.to_csv(OUTPUT_DIR / "outlier_check_report.csv", index=False, encoding="utf-8-sig")
business_rule_report.to_csv(OUTPUT_DIR / "business_rule_check.csv", index=False, encoding="utf-8-sig")

# 4. 打印各类检查报告
print("\n==== 清洗前数据质量报告 ====")
print(quality_before)
print("\n==== 清洗后数据质量报告 ====")
print(quality_after)
print("\n==== IQR候选异常值报告 ====")
print(outlier_report)
print("\n==== 业务规则违规检查报告 ====")
print(business_rule_report)

# 5. 输出所有文件完整路径
print("\n==== 交付文件输出路径 ====")
files = [
    "data_quality_before.csv",
    "data_quality_after.csv",
    "cleaning_log.csv",
    "ecommerce_customer_cleaned.csv",
    "outlier_check_report.csv",
    "business_rule_check.csv"
]
for file_name in files:
    full_path = OUTPUT_DIR / file_name
    print(full_path.resolve())