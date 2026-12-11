
import pandas as pd
from pathlib import Path

# Find project root
project_root = Path(__file__).resolve().parents[2]

# Load priority results
input_file = (
    project_root
    / "data"
    / "processed"
    / "inventory_priority.csv"
)

df = pd.read_csv(input_file)

# Check required columns
required_columns = [
    "discrepancy",
    "discrepancy_probability",
    "verification_priority"
]

if not all(column in df.columns for column in required_columns):
    raise ValueError("Required columns are missing from the dataset.")

# Overall discrepancy rate
overall_rate = df["discrepancy"].mean() * 100

print("Inventory Priority Evaluation")
print("=" * 40)

print(f"Total records: {len(df)}")
print(f"Actual discrepancy rate: {overall_rate:.2f}%")

# Evaluate each priority group
print("\nDiscrepancy rate by priority:")

priority_summary = (
    df.groupby("verification_priority", observed=False)
    .agg(
        total_records=("discrepancy", "size"),
        actual_discrepancies=("discrepancy", "sum"),
        average_probability=("discrepancy_probability", "mean")
    )
)

priority_summary["discrepancy_rate"] = (
    priority_summary["actual_discrepancies"]
    / priority_summary["total_records"]
    * 100
)

print(priority_summary.round(2).to_string())

# Evaluate High-priority verification
high_priority = df[
    df["verification_priority"] == "High"
]

if len(high_priority) > 0:
    discrepancies_found = high_priority["discrepancy"].sum()

    capture_rate = (
        discrepancies_found / df["discrepancy"].sum() * 100
        if df["discrepancy"].sum() > 0
        else 0
    )

    precision = (
        discrepancies_found / len(high_priority) * 100
    )

    print("\nHigh-priority verification results:")
    print("Products flagged High:", len(high_priority))
    print("Actual discrepancies in High group:", discrepancies_found)
    print(f"High-priority precision: {precision:.2f}%")
    print(f"Total discrepancies captured: {capture_rate:.2f}%")

print("\nEvaluation completed!")
