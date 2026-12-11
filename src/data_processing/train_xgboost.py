import sys
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

try:
    from xgboost import XGBClassifier
except ImportError:
    print("XGBoost is not installed. Run: pip install xgboost")
    sys.exit(1)

# Find project root
project_root = Path(__file__).resolve().parents[2]

# Load prepared data
data_folder = project_root / "data" / "processed"

X_train = pd.read_csv(data_folder / "X_train.csv")
X_test = pd.read_csv(data_folder / "X_test.csv")

y_train = pd.read_csv(data_folder / "y_train.csv")["discrepancy"]
y_test = pd.read_csv(data_folder / "y_test.csv")["discrepancy"]

print("Training and testing data loaded successfully!")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Handle class imbalance (same idea as class_weight="balanced")
negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()
scale_pos_weight = negative_count / positive_count

print(f"scale_pos_weight: {scale_pos_weight:.2f}")

# Create XGBoost model
# Small trees and a low learning rate to reduce overfitting
model = XGBClassifier(
    n_estimators=200,
    max_depth=3,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric="logloss",
    random_state=42
)

# Train model
print("\nTraining XGBoost model...")
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

# Display evaluation results
print("\nXGBoost training completed!")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2%}")
print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["No Discrepancy", "Discrepancy"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Show feature importance
feature_importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\nFeature Importance:")
print(feature_importance.to_string(index=False))

# Save model
model_folder = project_root / "models"
model_folder.mkdir(parents=True, exist_ok=True)

model_path = model_folder / "xgboost_model.pkl"
joblib.dump(model, model_path)

print("\nModel saved successfully!")
print("Saved at:", model_path)
