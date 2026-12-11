import pandas as pd
from pathlib import Path

# Find the project root folder
project_root = Path(__file__).resolve().parents[2]

# Define input and output file paths
input_file = project_root / "data" / "raw" / "inventory_data.csv"
output_folder = project_root / "data" / "processed"
output_file = output_folder / "inventory_cleaned.csv"

# Create the processed folder if it does not exist
output_folder.mkdir(parents=True, exist_ok=True)

# Load the raw dataset
df = pd.read_csv(input_file)

print("Raw dataset loaded successfully!")
print("Original dataset shape:", df.shape)

# Remove duplicate records
df = df.drop_duplicates()

# Remove rows with missing values
df = df.dropna()

# Validate required columns
required_columns = [
    "product_id",
    "category",
    "recorded_stock",
    "units_sold",
    "units_received",
    "returns",
    "damaged_units",
    "days_since_last_count",
    "physical_stock",
    "discrepancy"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(f"Required columns missing: {missing_columns}")

# Check inventory calculations
expected_stock = (
    df["recorded_stock"]
    + df["units_received"]
    + df["returns"]
    - df["units_sold"]
    - df["damaged_units"]
)

# Remove records that fail basic inventory validation
valid_rows = (
    (df["physical_stock"] <= expected_stock)
    & (df["physical_stock"] >= 0)
    & (df["discrepancy"] == (df["physical_stock"] != expected_stock).astype(int))
)

df = df[valid_rows].copy()

# Save the cleaned dataset
df.to_csv(output_file, index=False)

print("\nData cleaning completed!")
print("Cleaned dataset shape:", df.shape)
print("Missing values remaining:", df.isnull().sum().sum())
print("Duplicate rows remaining:", df.duplicated().sum())
print("Saved cleaned dataset to:", output_file)