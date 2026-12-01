# AI-Powered Inventory Discrepancy Intelligence System

INFO-53883 AI/ML Capstone Project, Team 5B (Sheridan College)
Sahib Singh (Team Leader), Om Patel, Nakul Yadav, Vasu Vasu

## What it does

Retail inventory records often do not match the stock on the shelf. This project predicts which inventory records are most likely to contain a discrepancy, so staff can check those products first.

The system:

1. Generates a synthetic retail inventory dataset (5,000 records).
2. Cleans and analyzes the data.
3. Trains and compares machine learning models.
4. Gives every product a discrepancy probability.
5. Ranks products into High, Medium and Low verification priority.
6. Explains each prediction with SHAP.
7. Shows everything in a Streamlit dashboard, including a form to record verification results.

> All data is synthetic. Results have not been validated on real retail data.

## Project structure

```
ai-inventory-discrepancy-intelligence/
├── data/
│   ├── raw/                 inventory_data.csv
│   ├── processed/           cleaned data, train/test files, priority results, explanations
│   └── feedback/            verification results saved from the dashboard
├── models/                  saved models (.pkl)
├── reports/                 model comparison, SHAP importance and plots
├── src/data_processing/     pipeline scripts
├── dashboard/app.py         Streamlit dashboard
├── test/test_pipeline.py    end-to-end checks
├── docs/data_dictionary.md  column descriptions
├── run_pipeline.py          runs every step in order
└── requirements.txt
```

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python run_pipeline.py                 # full pipeline
python run_pipeline.py --skip-generate # keep the existing raw dataset
streamlit run dashboard/app.py         # open the dashboard
pytest test/                           # run the checks
```

## Pipeline

| Step | Script | Output |
|---|---|---|
| 1 | `generate_data.py` | `data/raw/inventory_data.csv` |
| 2 | `inspect_data.py` | data quality report |
| 3 | `clean_data.py` | `inventory_cleaned.csv` |
| 4 | `analyzed_data.py` | EDA report |
| 5 | `prepare_features.py` | `X_train`, `X_test`, `y_train`, `y_test` |
| 6 | `train_model.py` | Random Forest, `inventory_model.pkl` |
| 7 | `train_logistic_regression.py` | `logistic_regression_model.pkl` |
| 8 | `train_xgboost.py` | `xgboost_model.pkl` |
| 9 | `compare_models.py` | `reports/model_comparison.csv` |
| 10 | `verification_priority.py` | `inventory_priority.csv` |
| 11 | `evaluate_priority.py` | priority group results |
| 12 | `shap_analysis.py` | SHAP plots, `inventory_explanations.csv` |

## Method

- Task: supervised binary classification (`discrepancy`: 0 = no, 1 = yes).
- Label: 1 when physical stock differs from expected stock (recorded + received + returns − sold − damaged).
- Features: recorded stock, units sold, units received, returns, damaged units, days since last count, and product category (one-hot encoded). Physical stock is excluded to avoid data leakage.
- Split: 80/20, stratified, `random_state=42`.
- Models: Dummy Classifier, rule-based baseline, Logistic Regression, Random Forest, XGBoost. Class imbalance is handled with `class_weight="balanced"` / `scale_pos_weight`.
- Metrics: accuracy, precision, recall, F1, ROC-AUC, Precision@100, Recall@100.
- Priority: High > 0.60, Medium 0.40–0.60, Low ≤ 0.40.

## Results (test set, 1,000 records)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Precision@100 |
|---|---|---|---|---|---|---|
| Dummy Classifier | 58.60% | 0% | 0% | 0% | 0.5000 | n/a |
| Rule-Based Baseline | 60.50% | 54.42% | 28.26% | 37.20% | 0.5910 | 58.00% |
| Random Forest | 60.30% | 52.17% | 49.28% | 50.68% | 0.6127 | 59.00% |
| Logistic Regression | 61.10% | 52.67% | 59.66% | 55.95% | 0.6375 | 65.00% |
| XGBoost | run `compare_models.py` after installing xgboost | | | | | |

Priority results (all 5,000 records): High 919 records, 56.04% discrepancy rate; Medium 3,022, 42.69%; Low 1,059, 25.12%.

## Limitations

- Synthetic data: the label follows a formula we designed, so results may differ on real data.
- Priority results are calculated on all records, including training data, so they may be slightly optimistic.
- Models use default settings; no hyperparameter tuning or cross-validation yet.
