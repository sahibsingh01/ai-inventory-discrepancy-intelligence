import pandas as pd
import numpy as np
from pathlib import Path

# Use a fixed random seed so results are reproducible
np.random.seed(42)

# Number of inventory records
num_records = 5000

# --------------------------------------------------
# 1. Generate synthetic inventory data
# --------------------------------------------------

data = {
    "product_id": [
        f"P{10000 + i}" for i in range(num_records)
    ],
    "category": np.random.choice(
        ["Electronics", "Grocery", "Clothing", "Home"],
        num_records
    ),
    "recorded_stock": np.random.randint(
        10, 200, num_records
    ),
    "units_sold": np.random.randint(
        0, 30, num_records
    ),
    "units_received": np.random.randint(
        0, 40, num_records
    ),
    "returns": np.random.randint(
        0, 6, num_records
    ),
    "damaged_units": np.random.randint(
        0, 4, num_records
    ),
    "days_since_last_count": np.random.randint(
        1, 91, num_records
    ),
}

df = pd.DataFrame(data)

# --------------------------------------------------
# 2. Prevent negative expected stock
# --------------------------------------------------

max_sales = (
    df["recorded_stock"]
    + df["units_received"]
    + df["returns"]
    - df["damaged_units"]
)

df["units_sold"] = np.minimum(
    df["units_sold"],
    max_sales
)

# --------------------------------------------------
# 3. Calculate expected stock
# --------------------------------------------------

expected_stock = (
    df["recorded_stock"]
    + df["units_received"]
    + df["returns"]
    - df["units_sold"]
    - df["damaged_units"]
)

# --------------------------------------------------
# 4. Generate a synthetic discrepancy risk score
# --------------------------------------------------

risk_score = (
    0.4 * (df["days_since_last_count"] / 90)
    + 0.3 * (df["units_sold"] / 30)
    + 0.3 * (
        (df["units_received"] + df["returns"]) / 45
    )
)

# Convert risk score into a probability
discrepancy_probability = 0.10 + 0.65 * risk_score

# Randomly determine which records have discrepancies
random_values = np.random.random(num_records)

df["discrepancy"] = (
    random_values < discrepancy_probability
).astype(int)

# --------------------------------------------------
# 5. Simulate physical stock
# --------------------------------------------------

# Discrepancy records have a simulated stock shortage.
# Non-discrepancy records match expected stock.
inventory_error = np.zeros(num_records, dtype=int)

discrepancy_indices = np.where(
    df["discrepancy"].to_numpy() == 1
)[0]

inventory_error[discrepancy_indices] = np.random.randint(
    1, 9, len(discrepancy_indices)
)

df["physical_stock"] = np.maximum(
    0, expected_stock - inventory_error
)

# Recalculate the target from expected and physical stock
df["discrepancy"] = (
    df["physical_stock"] != expected_stock
).astype(int)

# --------------------------------------------------
# 6. Save the dataset
# --------------------------------------------------

project_root = Path(__file__).resolve().parents[2]

output_folder = project_root / "data" / "raw"
output_folder.mkdir(parents=True, exist_ok=True)

output_file = output_folder / "inventory_data.csv"

df.to_csv(output_file, index=False)

# --------------------------------------------------
# 7. Display summary
# --------------------------------------------------

print("Synthetic dataset generated successfully!")
print("Total records:", len(df))
print("Total columns:", len(df.columns))
print("Saved to:", output_file)

print("\nFirst 5 records:")
print(df.head())

print("\nDiscrepancy label counts:")
print(df["discrepancy"].value_counts())

print("\nDiscrepancy rate:")
print(f"{df['discrepancy'].mean() * 100:.2f}%")

print("\nExpected stock validation:")
print("Minimum expected stock:", expected_stock.min())
print(
    "Negative expected stock records:",
    (expected_stock < 0).sum()
)

print("\nInventory validation:")
print(
    "Physical stock above expected stock:",
    (df["physical_stock"] > expected_stock).sum()
)

print(
    "Inconsistent discrepancy labels:",
    (
        df["discrepancy"]
        != (df["physical_stock"] != expected_stock).astype(int)
    ).sum()
)