import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Find the project root
project_root = Path(__file__).resolve().parents[2]

# Load cleaned dataset
input_file = (
    project_root
    / "data"
    / "processed"
    / "inventory_cleaned.csv"
)

df = pd.read_csv(input_file)

print("Cleaned dataset loaded successfully!")
print("Original shape:", df.shape)

# Select input features
feature_columns = [
    "category",
    "recorded_stock",
    "units_sold",
    "units_received",
    "returns",
    "damaged_units",
    "days_since_last_count"
]

X = df[feature_columns].copy()

# Convert category text into numerical columns
X = pd.get_dummies(
    X,
    columns=["category"],
    dtype=int
)

# Target variable
y = df["discrepancy"]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Create processed folder
output_folder = project_root / "data" / "processed"
output_folder.mkdir(parents=True, exist_ok=True)

# Save feature datasets
X_train.to_csv(
    output_folder / "X_train.csv",
    index=False
)

X_test.to_csv(
    output_folder / "X_test.csv",
    index=False
)

y_train.to_frame(name="discrepancy").to_csv(
    output_folder / "y_train.csv",
    index=False
)

y_test.to_frame(name="discrepancy").to_csv(
    output_folder / "y_test.csv",
    index=False
)

print("\nFeature preparation completed!")
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)
print("Training labels:", y_train.shape)
print("Testing labels:", y_test.shape)

print("\nTraining discrepancy distribution:")
print(y_train.value_counts())

print("\nTesting discrepancy distribution:")
print(y_test.value_counts())

print("\nFeature columns:")
print(X_train.columns.tolist())

print("\nSaved training and testing files to:")
print(output_folder)