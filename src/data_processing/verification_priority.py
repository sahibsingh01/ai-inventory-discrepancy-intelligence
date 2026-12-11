
import pandas as pd
import joblib

from pathlib import Path

# Find project root
project_root = Path(__file__).resolve().parents[2]

# Load cleaned inventory data
data_file = (
    project_root
    / "data"
    / "processed"
    / "inventory_cleaned.csv"
)

df = pd.read_csv(data_file)

# Load trained Logistic Regression model
model_path = (
    project_root
    / "models"
    / "logistic_regression_model.pkl"
)

model = joblib.load(model_path)

# Select the same features used during training
feature_columns = [
    "recorded_stock",
    "units_sold",
    "units_received",
    "returns",
    "damaged_units",
    "days_since_last_count",
    "category_Clothing",
    "category_Electronics",
    "category_Grocery",
    "category_Home"
]

# Convert category into numerical columns
X = pd.get_dummies(
    df[
        [
            "category",
            "recorded_stock",
            "units_sold",
            "units_received",
            "returns",
            "damaged_units",
            "days_since_last_count"
        ]
    ],
    columns=["category"],
    dtype=int
)

# Ensure columns match the model's training features
X = X.reindex(
    columns=feature_columns,
    fill_value=0
)

# Predict discrepancy probabilities
df["discrepancy_probability"] = (
    model.predict_proba(X)[:, 1]
)

# Assign verification priority
df["verification_priority"] = pd.cut(
    df["discrepancy_probability"],
    bins=[-0.001, 0.40, 0.60, 1.0],
    labels=["Low", "Medium", "High"]
)

# Sort highest probability first
df = df.sort_values(
    by="discrepancy_probability",
    ascending=False
)

# Save results
output_file = (
    project_root
    / "data"
    / "processed"
    / "inventory_priority.csv"
)

df.to_csv(output_file, index=False)

# Display results
print("Inventory verification priority completed!")

print("\nPriority distribution:")
print(df["verification_priority"].value_counts())

print("\nTop 10 records to verify first:")

print(
    df[
        [
            "product_id",
            "category",
            "recorded_stock",
            "physical_stock",
            "discrepancy_probability",
            "verification_priority"
        ]
    ].head(10).to_string(index=False)
)

print("\nSaved results to:")
print(output_file)