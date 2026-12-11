import pandas as pd
from pathlib import Path

# Find the project root
project_root = Path(__file__).resolve().parents[2]

# Load the cleaned dataset
file_path = (
    project_root
    / "data"
    / "processed"
    / "inventory_cleaned.csv"
)

df = pd.read_csv(file_path)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# 1. Overall discrepancy summary
print("\n--- Overall Discrepancy Summary ---")
print(df["discrepancy"].value_counts())

discrepancy_rate = df["discrepancy"].mean() * 100
print(f"Discrepancy rate: {discrepancy_rate:.2f}%")

# 2. Discrepancies by product category
print("\n--- Discrepancies by Category ---")

category_summary = df.groupby("category").agg(
    total_products=("product_id", "count"),
    discrepancy_count=("discrepancy", "sum"),
    average_recorded_stock=("recorded_stock", "mean")
)

category_summary["discrepancy_rate_percent"] = (
    category_summary["discrepancy_count"]
    / category_summary["total_products"]
    * 100
)

print(category_summary.round(2))

# 3. Compare recorded stock and physical stock
print("\n--- Stock Comparison ---")

df["stock_difference"] = (
    df["recorded_stock"] - df["physical_stock"]
)

print("Average recorded stock:", round(df["recorded_stock"].mean(), 2))
print("Average physical stock:", round(df["physical_stock"].mean(), 2))
print("Average stock difference:", round(df["stock_difference"].mean(), 2))

# 4. Discrepancies by days since last inventory count
print("\n--- Days Since Last Count ---")

df["count_age_group"] = pd.cut(
    df["days_since_last_count"],
    bins=[0, 30, 60, 90],
    labels=["1-30 days", "31-60 days", "61-90 days"]
)

days_summary = df.groupby(
    "count_age_group",
    observed=False
).agg(
    total_products=("product_id", "count"),
    discrepancy_count=("discrepancy", "sum"),
    discrepancy_rate=("discrepancy", "mean")
)

days_summary["discrepancy_rate_percent"] = (
    days_summary["discrepancy_rate"] * 100
)

print(days_summary.round(2))

print("\nEDA completed successfully!")