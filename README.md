# AI-Powered Inventory Discrepancy Intelligence System

INFO-53883 AI/ML Capstone Project, Team 5B (Sheridan College)
Sahib Singh (Team Leader), Om Patel, Nakul Yadav, Vasu Vasu

## What it does

Retail inventory records often do not match the stock on the shelf. This project predicts which inventory records are most likely to contain a discrepancy, so staff can check those products first.

The system:

1. Generates a synthetic retail inventory dataset (5,000 records).
2. Checks, cleans and analyzes the data.
3. Trains and compares five models (Dummy, rule-based, Logistic Regression, Random Forest, XGBoost). **XGBoost gives the best accuracy, recall and F1.**
4. Gives every product a discrepancy probability using the selected model, **Logistic Regression**.
5. Ranks products into High, Medium and Low verification priority.
6. Explains each prediction with its top three SHAP reasons.
7. Shows everything in a Streamlit dashboard, including a form to record verification results.

> All data is synthetic. Results have not been validated on real retail data.

## Project structure

```
ai-inventory-discrepancy-intelligence/
├── data/
│   ├── raw/                 inventory_data.csv
│   ├── processed/           cleaned data, train/test files, priority results, explanations
│   └── feedback/            verification results saved from the dashboard (not in Git)
├── models/                  saved models (.pkl)
├── reports/                 model comparison, SHAP importance and plots
├── src/data_processing/     pipeline and evaluation scripts
├── dashboard/app.py         Streamlit dashboard
├── test/test_pipeline.py    automated checks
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
pytest test/                           # run the 14 checks
python src/data_processing/evaluate_d3.py . reports/d3_evaluation   # D3 evaluation (CV, thresholds, ceiling, figures)
```

`run_pipeline.py` skips the XGBoost and SHAP steps with a message if those libraries are not installed.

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
| D3 | `evaluate_d3.py` (run separately) | `results.json` and figures: confusion matrices, ROC, thresholds, priority |

## Method

- Task: supervised binary classification (`discrepancy`: 0 = no, 1 = yes).
- Label: 1 when physical stock differs from expected stock (recorded + received + returns − sold − damaged).
- Features: recorded stock, units sold, units received, returns, damaged units, days since last count, and product category (one-hot encoded). Physical stock is excluded to avoid data leakage.
- Split: 80/20, stratified, `random_state=42` (train 4,000 / test 1,000, both 41.4% discrepancies).
- Class imbalance: `class_weight="balanced"` (LR, RF) and `scale_pos_weight` = 1.41 (XGBoost).
- Metrics: accuracy, precision, recall, specificity, F1, ROC-AUC, Precision@100, Recall@100.
- Validation: hold-out test set plus 5-fold stratified cross-validation on the training set.
- Priority: High > 0.60, Medium 0.40–0.60, Low ≤ 0.40.

## Results (test set, 1,000 records)

Bold = best value among the trained models in each column.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Precision@100 |
|---|---|---|---|---|---|---|
| Dummy Classifier | 58.60% | 0.00% | 0.00% | 0.00% | 0.5000 | n/a |
| Rule-Based Baseline | 60.50% | 54.42% | 28.26% | 37.20% | 0.5910 | 58.00% |
| Random Forest | 60.30% | 52.17% | 49.28% | 50.68% | 0.6127 | 59.00% |
| Logistic Regression (selected) | 61.10% | 52.67% | 59.66% | 55.95% | **0.6376** | **65.00%** |
| ⭐ **XGBoost (best classifier)** | **61.50%** | **53.01%** | **61.59%** | **56.98%** | 0.6360 | 62.00% |

### ⭐ XGBoost: best classification performance

XGBoost is our **strongest classifier**. Among the trained models it has the best accuracy (61.50%), precision (53.01%), recall (61.59%) and F1-score (56.98%):

- It **finds the most discrepancies**: 255 of 414 (vs 247 for Logistic Regression and 204 for Random Forest).
- It **misses the fewest**: 159 false negatives (vs 167 and 210).
- It **does not overfit** like Random Forest, thanks to shallow trees (`max_depth=3`), a low learning rate (0.05) and 80% subsampling. Its ROC-AUC (0.6360) is almost equal to Logistic Regression's (0.6376).
- It gains **+20 F1 points over the rule-based baseline** (56.98% vs 37.20%) and **+6.3 points over Random Forest**.

XGBoost confusion matrix: TP 255, FP 226, FN 159, TN 360.

**Why Logistic Regression is still used in the dashboard:** the priority list depends on ranking, and Logistic Regression ranks slightly better at the top (65 vs 62 true discrepancies among the 100 highest-risk products, ROC-AUC 0.6376 vs 0.6360). It is also fully interpretable and very small (1.4 KB). The two models are very close, so XGBoost is the natural choice if the goal is to catch the most discrepancies at the default threshold.

Logistic Regression confusion matrix: TP 247, FP 222, FN 167, TN 364.

## Limitations

- Synthetic data: the label follows a formula we designed, it contains only shortages (no surplus errors), and it has no store, time or price information.
- Performance is limited by randomness in the labels (see the theoretical ceiling above).
- The Medium priority band holds 57% of products at close to the average rate, so it gives little guidance.
- The model catches only 21% of discrepancies in products counted within the last 30 days.
- No hyperparameter tuning yet; Random Forest overfits with default settings.
- The dashboard is single-user, has no login, and stores feedback in a CSV file.

## Responsible use

The system is a decision-support tool. It only decides the order in which products are counted. A physical count by staff is required before any stock adjustment, and risk scores must not be used to evaluate employees. No personal information is collected.
