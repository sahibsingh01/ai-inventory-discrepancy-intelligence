import sys
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

try:
    import shap
except ImportError:
    print("SHAP is not installed. Run: pip install shap")
    sys.exit(1)

import matplotlib
matplotlib.use("Agg")  # save plots to files, no window needed
import matplotlib.pyplot as plt

# Model to explain: the selected model from compare_models.py
# Change to "xgboost_model.pkl" if XGBoost becomes the selected model
MODEL_FILE = "logistic_regression_model.pkl"

# Number of reasons shown for each product
TOP_REASONS = 3

# Readable names for the dashboard
FEATURE_NAMES = {
    "recorded_stock": "Recorded stock",
    "units_sold": "Units sold",
    "units_received": "Units received",
    "returns": "Returns",
    "damaged_units": "Damaged units",
    "days_since_last_count": "Days since last count",
    "category_Clothing": "Category: Clothing",
    "category_Electronics": "Category: Electronics",
    "category_Grocery": "Category: Grocery",
    "category_Home": "Category: Home",
}

# Find project root
project_root = Path(__file__).resolve().parents[2]
data_folder = project_root / "data" / "processed"

# Load model and data
model = joblib.load(project_root / "models" / MODEL_FILE)

X_train = pd.read_csv(data_folder / "X_train.csv")
X_test = pd.read_csv(data_folder / "X_test.csv")

inventory = pd.read_csv(data_folder / "inventory_cleaned.csv")

print("Model and data loaded successfully!")
print("Explaining model:", MODEL_FILE)

# Build the same feature columns for every inventory record
feature_columns = X_train.columns.tolist()

X_all = pd.get_dummies(
    inventory[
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
).reindex(columns=feature_columns, fill_value=0)

# --------------------------------------------------
# 1. Create the SHAP explainer
# --------------------------------------------------
# Logistic Regression -> LinearExplainer
# Tree models (Random Forest, XGBoost) -> TreeExplainer
if MODEL_FILE.startswith("logistic"):
    explainer = shap.LinearExplainer(model, X_train)
else:
    explainer = shap.TreeExplainer(model)

# SHAP values for the test set (global analysis)
test_shap = explainer.shap_values(X_test)

# Some tree models return one array per class - keep the discrepancy class
if isinstance(test_shap, list):
    test_shap = test_shap[1]
test_shap = np.asarray(test_shap)
if test_shap.ndim == 3:
    test_shap = test_shap[:, :, 1]

# --------------------------------------------------
# 2. Global feature importance (mean absolute SHAP value)
# --------------------------------------------------
importance = pd.DataFrame({
    "feature": feature_columns,
    "feature_name": [FEATURE_NAMES.get(c, c) for c in feature_columns],
    "mean_abs_shap": np.abs(test_shap).mean(axis=0)
}).sort_values("mean_abs_shap", ascending=False)

print("\nGlobal feature importance (mean |SHAP|):")
print(importance[["feature_name", "mean_abs_shap"]].round(4).to_string(index=False))

reports_folder = project_root / "reports"
figures_folder = reports_folder / "figures"
figures_folder.mkdir(parents=True, exist_ok=True)

importance.to_csv(reports_folder / "shap_feature_importance.csv", index=False)

# Summary plot: each dot is one product, colour = feature value
plt.figure()
shap.summary_plot(
    test_shap,
    X_test.rename(columns=FEATURE_NAMES),
    show=False
)
plt.tight_layout()
plt.savefig(figures_folder / "shap_summary.png", dpi=150, bbox_inches="tight")
plt.close()

# Bar plot: average impact of each feature
plt.figure()
shap.summary_plot(
    test_shap,
    X_test.rename(columns=FEATURE_NAMES),
    plot_type="bar",
    show=False
)
plt.tight_layout()
plt.savefig(figures_folder / "shap_importance_bar.png", dpi=150, bbox_inches="tight")
plt.close()

print("\nSaved SHAP plots to:", figures_folder)

# --------------------------------------------------
# 3. Reasons for every product (local explanations)
# --------------------------------------------------
all_shap = explainer.shap_values(X_all)
if isinstance(all_shap, list):
    all_shap = all_shap[1]
all_shap = np.asarray(all_shap)
if all_shap.ndim == 3:
    all_shap = all_shap[:, :, 1]


def build_reasons(shap_row, feature_row):
    """Return the top features that pushed this product's risk up or down."""
    order = np.argsort(-np.abs(shap_row))
    reasons = []

    for index in order:
        column = feature_columns[index]
        value = feature_row[column]

        # Skip category columns that are 0 (the product is not in that category)
        if column.startswith("category_") and value == 0:
            continue

        direction = "raises risk" if shap_row[index] > 0 else "lowers risk"
        name = FEATURE_NAMES.get(column, column)

        if column.startswith("category_"):
            reasons.append(f"{name} ({direction})")
        else:
            reasons.append(f"{name} = {value} ({direction})")

        if len(reasons) == TOP_REASONS:
            break

    return reasons


explanations = []

for row_number in range(len(X_all)):
    reasons = build_reasons(all_shap[row_number], X_all.iloc[row_number])
    record = {"product_id": inventory["product_id"].iloc[row_number]}
    for reason_number in range(TOP_REASONS):
        record[f"reason_{reason_number + 1}"] = (
            reasons[reason_number] if reason_number < len(reasons) else ""
        )
    explanations.append(record)

explanations_df = pd.DataFrame(explanations)

output_file = data_folder / "inventory_explanations.csv"
explanations_df.to_csv(output_file, index=False)

print("\nExample explanations:")
print(explanations_df.head(5).to_string(index=False))

print("\nSaved product explanations to:", output_file)
print("\nSHAP analysis completed!")
