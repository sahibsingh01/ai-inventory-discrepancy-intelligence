
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
import joblib

# Find the project root folder
project_root = Path(__file__).resolve().parents[2]

# Load training and testing data
data_folder = project_root / "data" / "processed"

X_train = pd.read_csv(data_folder / "X_train.csv")
X_test = pd.read_csv(data_folder / "X_test.csv")

y_train = pd.read_csv(data_folder / "y_train.csv")["discrepancy"]
y_test = pd.read_csv(data_folder / "y_test.csv")["discrepancy"]

print("Training and testing data loaded successfully!")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Create the Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

# Train the model
print("\nTraining Random Forest model...")
model.fit(X_train, y_train)

# Make predictions on testing data
y_pred = model.predict(X_test)

# Evaluate model performance
accuracy = accuracy_score(y_test, y_pred)

print("\nModel training completed!")
print(f"Accuracy: {accuracy:.2%}")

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
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(feature_importance.to_string(index=False))

# Save the trained model
model_folder = project_root / "models"
model_folder.mkdir(parents=True, exist_ok=True)

model_path = model_folder / "inventory_model.pkl"
joblib.dump(model, model_path)

print("\nTrained model saved successfully!")
print("Model location:", model_path)
