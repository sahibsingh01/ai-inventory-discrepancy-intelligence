
import pandas as pd
from pathlib import Path

# Locate the project folder
project_root = Path(__file__).resolve().parents[2]

# Locate the raw dataset
file_path = project_root / "data" / "raw" / "inventory_data.csv"

# Load the dataset
df = pd.read_csv(file_path)

print("Dataset loaded successfully!")

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset size:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDiscrepancy counts:")
print(df["discrepancy"].value_counts())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nInventory validation:")

expected_stock = (
    df["recorded_stock"]
    + df["units_received"]
    + df["returns"]
    - df["units_sold"]
    - df["damaged_units"]
)

print("Rows where physical stock exceeds expected stock:")
print((df["physical_stock"] > expected_stock).sum())

print("\nRows where discrepancy label is inconsistent:")
actual_discrepancy = (
    df["physical_stock"] != expected_stock
).astype(int)

print((df["discrepancy"] != actual_discrepancy).sum())

print("\nInspecting unusual inventory records:")

unusual_rows = df[df["physical_stock"] > expected_stock]

print(
    unusual_rows[
        [
            "product_id",
            "recorded_stock",
            "units_sold",
            "units_received",
            "returns",
            "damaged_units",
            "physical_stock",
            "discrepancy"
        ]
    ].head(10)
)

print("\nTotal unusual records:", len(unusual_rows))

print("\nChecking negative expected stock:")

print("Minimum expected stock:", expected_stock.min())

print(
    "Records with negative expected stock:",
    (expected_stock < 0).sum()
)

print("\nFirst 5 negative expected stock records:")

print(
    df.loc[
        expected_stock < 0,
        ["product_id", "recorded_stock", "units_sold",
         "units_received", "returns", "damaged_units",
         "physical_stock"]
    ].head()
)