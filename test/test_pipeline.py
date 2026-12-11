"""
End-to-end checks for the inventory discrepancy pipeline.
Run after the pipeline:   python run_pipeline.py
Then:                     pytest test/
"""

import joblib
import pandas as pd
import pytest

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW = PROJECT_ROOT / "data" / "raw" / "inventory_data.csv"
PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS = PROJECT_ROOT / "models"

FEATURES = [
    "recorded_stock",
    "units_sold",
    "units_received",
    "returns",
    "damaged_units",
    "days_since_last_count",
    "category_Clothing",
    "category_Electronics",
    "category_Grocery",
    "category_Home",
]


def expected_stock(df):
    return (
        df["recorded_stock"]
        + df["units_received"]
        + df["returns"]
        - df["units_sold"]
        - df["damaged_units"]
    )


# ---------- Data generation ----------

def test_raw_data_shape():
    df = pd.read_csv(RAW)
    assert df.shape == (5000, 10)


def test_no_negative_stock():
    df = pd.read_csv(RAW)
    assert (expected_stock(df) >= 0).all()
    assert (df["physical_stock"] >= 0).all()


def test_labels_match_stock_rule():
    df = pd.read_csv(RAW)
    rule = (df["physical_stock"] != expected_stock(df)).astype(int)
    assert (df["discrepancy"] == rule).all()


# ---------- Cleaning ----------

def test_cleaned_data_has_no_missing_or_duplicates():
    df = pd.read_csv(PROCESSED / "inventory_cleaned.csv")
    assert df.isnull().sum().sum() == 0
    assert df.duplicated().sum() == 0


# ---------- Features and split ----------

def test_train_test_split_sizes():
    X_train = pd.read_csv(PROCESSED / "X_train.csv")
    X_test = pd.read_csv(PROCESSED / "X_test.csv")
    assert len(X_train) == 4000
    assert len(X_test) == 1000


def test_feature_columns_and_no_leakage():
    X_train = pd.read_csv(PROCESSED / "X_train.csv")
    assert X_train.columns.tolist() == FEATURES
    # physical stock and the label must never be model inputs
    assert "physical_stock" not in X_train.columns
    assert "discrepancy" not in X_train.columns


def test_split_is_stratified():
    y_train = pd.read_csv(PROCESSED / "y_train.csv")["discrepancy"]
    y_test = pd.read_csv(PROCESSED / "y_test.csv")["discrepancy"]
    assert abs(y_train.mean() - y_test.mean()) < 0.01


# ---------- Models ----------

@pytest.mark.parametrize(
    "model_file",
    ["logistic_regression_model.pkl", "inventory_model.pkl"]
)
def test_saved_models_predict_probabilities(model_file):
    model = joblib.load(MODELS / model_file)
    X_test = pd.read_csv(PROCESSED / "X_test.csv")
    proba = model.predict_proba(X_test)[:, 1]
    assert len(proba) == 1000
    assert ((proba >= 0) & (proba <= 1)).all()


# ---------- Priority ----------

def test_priority_file_complete():
    df = pd.read_csv(PROCESSED / "inventory_priority.csv")
    assert len(df) == 5000
    assert set(df["verification_priority"]) <= {"High", "Medium", "Low"}


def test_priority_thresholds():
    df = pd.read_csv(PROCESSED / "inventory_priority.csv")
    p = df["discrepancy_probability"]
    priority = df["verification_priority"]
    assert (p[priority == "High"] > 0.60).all()
    assert (p[priority == "Low"] <= 0.40).all()
    assert ((p[priority == "Medium"] > 0.40) & (p[priority == "Medium"] <= 0.60)).all()


def test_high_priority_has_highest_discrepancy_rate():
    df = pd.read_csv(PROCESSED / "inventory_priority.csv")
    rates = df.groupby("verification_priority")["discrepancy"].mean()
    assert rates["High"] > rates["Medium"] > rates["Low"]


def test_priority_sorted_by_risk():
    df = pd.read_csv(PROCESSED / "inventory_priority.csv")
    assert df["discrepancy_probability"].is_monotonic_decreasing


# ---------- Explanations (only if SHAP was run) ----------

def test_explanations_cover_all_products():
    file = PROCESSED / "inventory_explanations.csv"
    if not file.exists():
        pytest.skip("shap_analysis.py has not been run")
    explanations = pd.read_csv(file)
    priority = pd.read_csv(PROCESSED / "inventory_priority.csv")
    assert set(explanations["product_id"]) == set(priority["product_id"])
    assert explanations["reason_1"].notna().all()
