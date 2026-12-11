import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# XGBoost is optional: the comparison still runs without it
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

# Number of top-ranked records checked in Precision@K / Recall@K
# (100 = top 10% of the 1,000 test records)
TOP_K = 100


# --------------------------------------------------
# Rule-based baseline (D2 task 2.2)
# --------------------------------------------------
class RuleBasedBaseline:
    """
    Simple business rules, no machine learning.
    A record gets 1 risk point for each rule it meets:
      - not counted for more than 60 days
      - more than 20 units sold
      - more than 30 units received + returned
    Records with 2 or more points are flagged as discrepancies.
    """

    def fit(self, X, y):
        return self

    def risk_points(self, X):
        points = (
            (X["days_since_last_count"] > 60).astype(int)
            + (X["units_sold"] > 20).astype(int)
            + ((X["units_received"] + X["returns"]) > 30).astype(int)
        )
        return points

    def predict(self, X):
        return (self.risk_points(X) >= 2).astype(int).to_numpy()

    def predict_proba(self, X):
        score = (self.risk_points(X) / 3).to_numpy()
        return np.column_stack([1 - score, score])


def precision_recall_at_k(y_true, scores, k):
    """Precision and recall when only the top-k highest-risk records are checked."""
    # A model that gives every record the same score cannot rank them
    if np.all(scores == scores[0]):
        return np.nan, np.nan
    top_k_index = np.argsort(-scores, kind="mergesort")[:k]
    found = y_true.to_numpy()[top_k_index].sum()
    precision_k = found / k
    recall_k = found / y_true.sum()
    return precision_k, recall_k


# Find project root
project_root = Path(__file__).resolve().parents[2]

# Load training and testing data
data_folder = project_root / "data" / "processed"

X_train = pd.read_csv(data_folder / "X_train.csv")
X_test = pd.read_csv(data_folder / "X_test.csv")

y_train = pd.read_csv(data_folder / "y_train.csv")["discrepancy"]
y_test = pd.read_csv(data_folder / "y_test.csv")["discrepancy"]

print("Data loaded successfully!")

# Define models
models = {
    "Dummy Classifier": DummyClassifier(
        strategy="most_frequent"
    ),

    "Rule-Based Baseline": RuleBasedBaseline(),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    )
}

if XGBOOST_AVAILABLE:
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    models["XGBoost"] = XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42
    )
else:
    print("XGBoost not installed - skipping it. Run: pip install xgboost")

# Train and evaluate each model
results = []

for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    scores = model.predict_proba(X_test)[:, 1]

    precision_k, recall_k = precision_recall_at_k(y_test, scores, TOP_K)

    results.append({
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1-Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, scores),
        f"Precision@{TOP_K}": precision_k,
        f"Recall@{TOP_K}": recall_k
    })

# Display comparison
results_df = pd.DataFrame(results)

percent_columns = [
    "Accuracy", "Precision", "Recall", "F1-Score",
    f"Precision@{TOP_K}", f"Recall@{TOP_K}"
]

def percent(value):
    return "n/a" if pd.isna(value) else f"{value:.2%}"


formatters = {column: percent for column in percent_columns}
formatters["ROC-AUC"] = "{:.4f}".format

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False, formatters=formatters, na_rep="n/a"))

print(f"\nPrecision@{TOP_K}: share of discrepancies in the top {TOP_K} records")
print(f"Recall@{TOP_K}: share of all test discrepancies found in the top {TOP_K}")

# Best model by F1-score (excluding the baselines)
ml_results = results_df[
    ~results_df["Model"].isin(["Dummy Classifier", "Rule-Based Baseline"])
]
best_model = ml_results.sort_values("F1-Score", ascending=False).iloc[0]

print(
    f"\nBest ML model by F1-score: {best_model['Model']} "
    f"(F1 = {best_model['F1-Score']:.2%})"
)

# Save results for the report and dashboard
output_folder = project_root / "reports"
output_folder.mkdir(parents=True, exist_ok=True)

results_df.to_csv(output_folder / "model_comparison.csv", index=False)

print("Saved results to:", output_folder / "model_comparison.csv")
print("\nModel comparison completed!")
