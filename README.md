# AI-Powered Inventory Discrepancy Intelligence System

INFO-53883 AI/ML Capstone Project, Team 5B (Sheridan College)
Sahib Singh (Team Leader), Om Patel, Nakul Yadav, Vasu Vasu

## What it does

Retail inventory records often do not match the stock on the shelf. This project predicts which inventory records are most likely to contain a discrepancy, so staff can check those products first.

The system:

1. Generates a synthetic retail inventory dataset (5,000 records).
2. Checks, cleans and analyzes the data.
3. Trains and compares five models (Dummy, rule-based, Logistic Regression, Random Forest, XGBoost).
4. Gives every product a discrepancy probability using the selected model, **Logistic Regression**.
5. Ranks products into High, Medium and Low verification priority.
6. Explains each prediction with its top three SHAP reasons.
7. Shows everything in a Streamlit dashboard, including a form to record verification results.

> All data is synthetic. Results have not been validated on real retail data.

## Project status

| Area | Status |
|---|---|
| Data generation, quality checks, cleaning, EDA | Done |
| Feature preparation and stratified split | Done |
| Models: Dummy, rule-based, Logistic Regression, Random Forest, XGBoost | Done |
| Verification priority and SHAP explanations | Done |
| Streamlit dashboard (8 sections) with feedback form | Done, tested end to end |
| Automated tests (14 pytest checks) | Done, all passing |
| D3 evaluation: cross-validation, threshold analysis, theoretical ceiling | Done |
| Final presentation and dashboard demo video | Done |

## Team

| Member | Role | Main contributions |
|---|---|---|
| Sahib Singh (Team Leader) | AI/ML Engineer | Random Forest, Logistic Regression and XGBoost training, SHAP explainability, end-to-end testing |
| Nakul Yadav | Data & Integration | Synthetic dataset, discrepancy labels, risk scoring and priority module, pipeline integration |
| Vasu Vasu | Feature / Evaluation Engineer | Feature engineering, train/test split, model comparison and evaluation, feedback structure |
| Om Patel | Data / UI Developer | Data cleaning and EDA, rule-based baseline, Streamlit dashboard, final prototype and demo |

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

## Dashboard sections

1. Inventory Overview
2. Verification Priority Analysis
3. Category Analysis
4. Inventory Records (search and filter)
5. Top Products to Verify First
6. Why Is This Product Risky? (top three SHAP reasons)
7. Record Verification Result (form and verification log)
8. Model Comparison


## Results (test set, 1,000 records)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Precision@100 |
|---|---|---|---|---|---|---|
| Dummy Classifier | 58.60% | 0.00% | 0.00% | 0.00% | 0.5000 | n/a |
| Rule-Based Baseline | 60.50% | 54.42% | 28.26% | 37.20% | 0.5910 | 58.00% |
| Random Forest | 60.30% | 52.17% | 49.28% | 50.68% | 0.6127 | 59.00% |
| **Logistic Regression (selected)** | **61.10%** | **52.67%** | **59.66%** | **55.95%** | **0.6376** | **65.00%** |
| XGBoost | 61.50% | 53.01% | 61.59% | 56.98% | 0.6360 | 62.00% |

### Why Logistic Regression was selected

Logistic Regression and XGBoost performed almost the same. XGBoost was slightly higher on accuracy, recall and F1 (by 0.4–2 points), and Logistic Regression was slightly better at ranking: the highest ROC-AUC (0.6376 vs 0.6360) and the most real discrepancies among the 100 highest-risk products (65 vs 62). These differences are within normal random variation (the cross-validation F1 varies by ±1.9 points between folds).

We selected **Logistic Regression** because:

- The system is used to **rank** products for counting, and Logistic Regression ranks best.
- It is **easy to explain**: every prediction can be calculated by hand, and its SHAP reasons are exact. This helps staff trust the scores.
- It is **simple and reliable**: no overfitting (59.0% train vs 61.1% test accuracy) and a model file of only 1.4 KB.
- Both models are already at the theoretical ceiling of this data, so the extra complexity of XGBoost gives no real benefit here.

Logistic Regression confusion matrix: TP 247, FP 222, FN 167, TN 364.



### Theoretical ceiling

The data is synthetic, so the true probability behind each label is known. It ranges from only 0.115 to 0.707, which means even a perfect model reaches about **ROC-AUC 0.636 and 61.4% accuracy** on the test set. Logistic Regression (0.638, 61.1%) and XGBoost (0.636, 61.5%) are both already at this ceiling. Better results need richer, more realistic data, not a different algorithm.

## Limitations

- Synthetic data: the label follows a formula we designed, it contains only shortages (no surplus errors), and it has no store, time or price information.
- Performance is limited by randomness in the labels (see the theoretical ceiling above).
- The Medium priority band holds 57% of products at close to the average rate, so it gives little guidance.
- The model catches only 21% of discrepancies in products counted within the last 30 days.
- No hyperparameter tuning; Random Forest overfits with default settings.
- The dashboard is single-user, has no login, and stores feedback in a CSV file.

  ## Demo Link
  https://youtu.be/oaJUazjddtc


## Responsible use

The system is a decision-support tool. It only decides the order in which products are counted. A physical count by staff is required before any stock adjustment, and risk scores must not be used to evaluate employees. No personal information is collected.
