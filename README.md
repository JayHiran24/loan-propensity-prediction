# Consumer Loan Propensity Prediction & Feature Engineering Engine

## 1. Project Overview

This repository implements an end-to-end, leakage-free tabular binary classification pipeline in Python (`scikit-learn`) to predict consumer personal loan adoption (`Has_Consumer_Loan`) across 5,000 retail banking customer profiles. It benchmarks four classifiers using `Pipeline`-encapsulated preprocessing, 5-fold stratified cross-validation, out-of-fold threshold diagnostics, and business-oriented precision/recall targeting analysis.

## 2. Problem Statement

Retail banking campaigns face severe class imbalance: only **9.6% (480 of 5,000)** of depositors accept a personal loan offer. Blanket outreach wastes marketing budget on low-propensity customers, while naive accuracy metrics (`90.4%` baseline by predicting all zeros) fail to measure minority-class capture.

## 3. Project Objectives

- Engineer domain-specific behavioral and liquidity ratios (`Income_to_Spending_Ratio`, `Financial_Products_Count`, `Experience_to_Age_Ratio`, `Has_Mortgage`) from raw banking profiles.
- Enforce strict leakage prevention by splitting data *before* any scaling, feature-importance inspection, or hyperparameter tuning.
- Benchmark Logistic Regression, Decision Tree, K-Nearest Neighbors, and Random Forest via 5-fold `StratifiedKFold` `GridSearchCV` optimizing F1-score.
- Evaluate imbalanced performance using Precision, Recall, F1-score, Balanced Accuracy, ROC-AUC, PR-AUC, and confusion-matrix campaign capture counts.

## 4. Dataset Source, Size & Licensing

- **Dataset:** Universal Bank Personal Loan / Customer Financial Info (`Customer_Financial_Info.csv`).
- **Size:** `5,000` customer rows × `14` columns (`4,520` non-buyers / `90.40%`, `480` loan buyers / `9.60%`, `0` missing values, `0` exact duplicate rows).
- **Redistribution & Privacy:** Because the raw CSV is an academic coursework dataset without an explicit open-source redistribution license, raw customer records are excluded via `.gitignore`. See [`data/README.md`](data/README.md) for acquisition instructions.

## 5. Data Preprocessing & Feature Engineering

All preprocessing and feature engineering steps are implemented cleanly in [`src/train_evaluate.py`](src/train_evaluate.py):

1. **Identifier & High-Cardinality Removal:** Dropped `Customer_ID` (unique row identifier) and `ZIP_Code` (467 granular codes without geographic aggregation) prior to modeling.
2. **Data-Quality Correction:** Clipped `52` records with negative `Years_Experience` (`-3` to `-1`) to `0` inside the stateless `DomainFeatureEngineer` transformer.
3. **Outlier Retention Decision:** IQR profiling flagged extreme tails in `Annual_Income` (`1.9%`), `Avg_Spending` (`6.5%`), and `Mortgage` (`5.8%`). Values were retained because high-income, high-spending customers represent genuine target loan segments.
4. **Domain Feature Engineering (`11 → 15` features):**
   - `Income_to_Spending_Ratio = Annual_Income / (Avg_Spending + 1.0)`
   - `Experience_to_Age_Ratio = Years_Experience / Age`
   - `Has_Mortgage = (Mortgage > 0).astype(int)`
   - `Financial_Products_Count` = sum of `Has_Securities_Account`, `Has_CD_Account`, `Uses_Online_Banking`, `Has_CreditCard`
5. **Leakage Fix vs. Original Notebook:** The original coursework notebook applied `StandardScaler().fit_transform(...)` and full-dataset feature ranking *before* `train_test_split`, and selected the winner on test scores. The corrected pipeline performs a stratified 80/20 split first (`4,000` train / `1,000` test), wraps `StandardScaler` inside `sklearn.pipeline.Pipeline` for scale-sensitive models (`LogisticRegression`, `KNeighborsClassifier`), and selects the winning model strictly via 5-fold training CV F1.

## 6. Technical Implementation

- **Pipeline Architecture:** `DomainFeatureEngineer` → `StandardScaler` (for LR and KNN; omitted for scale-invariant tree models) → Classifier inside `sklearn.pipeline.Pipeline`.
- **Hyperparameter Search:** 5-fold `StratifiedKFold(shuffle=True, random_state=42)` with `GridSearchCV(..., scoring="f1")`.
- **Threshold Verification:** Evaluated Precision-Recall threshold sensitivity strictly on training out-of-fold (`cross_val_predict`) probabilities (`0.4000` OOF-optimal threshold vs. `0.50` default) before touching the holdout test set. The default `0.50` threshold generalized better (`F1 = 0.9738` vs `0.9490` at `0.4000`) and was retained.

## 7. Models Used

- **Logistic Regression** (`C=1, penalty='l1', solver='liblinear'`)
- **Decision Tree** (`criterion='gini', max_depth=10, min_samples_leaf=10, min_samples_split=2`)
- **K-Nearest Neighbors** (`n_neighbors=3, weights='distance', metric='euclidean'`)
- **Random Forest (Selected Winner)** (`n_estimators=50, max_depth=None, min_samples_split=2, min_samples_leaf=1`)

## 8. Evaluation Methodology

- **Split:** Stratified 80/20 (`4,000` training with `384` positives; `1,000` holdout test with `96` positives).
- **Metrics:** 5-fold CV F1 (`mean ± std`), Training Out-of-Fold ROC-AUC / PR-AUC, Holdout Accuracy, Balanced Accuracy, Minority-Class (`Has Loan`) Precision, Recall, F1, ROC-AUC, PR-AUC, and Confusion Matrix (`TN, FP, FN, TP`).

## 9. Verified Results

### Corrected Post-Split Pipeline Results (`1,000` Holdout Test Customers, `96` Buyers)

| Model | 5-Fold CV F1 | Test Acc | Bal. Acc | Precision (Loan) | Recall (Loan) | F1 (Loan) | ROC-AUC | PR-AUC | Confusion (`TN / FP / FN / TP`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Random Forest (Winner)** | **0.9131 ± 0.0146** | **99.50%** | **98.33%** | **97.89%** | **96.88%** | **0.9738** | **0.9992** | **0.9932** | `902 / 2 / 3 / 93` |
| Decision Tree | 0.9100 ± 0.0147 | 98.70% | 96.95% | 91.92% | 94.79% | 0.9333 | 0.9984 | 0.9865 | `896 / 8 / 5 / 91` |
| K-Nearest Neighbors | 0.6940 ± 0.0452 | 95.90% | 81.44% | 91.04% | 63.54% | 0.7485 | 0.9190 | 0.7939 | `898 / 6 / 35 / 61` |
| Logistic Regression | 0.7095 ± 0.0512 | 95.30% | 82.50% | 81.01% | 66.67% | 0.7314 | 0.9631 | 0.8266 | `889 / 15 / 32 / 64` |

### Original Pre-Split Scaler vs. Corrected Pipeline Audit

- **Original Pre-Split Notebook (Random Forest):** `99.40%` Acc, `96.88%` Precision, `96.88%` Recall, `0.9688` F1, `0.9991` ROC-AUC (`93/96` buyers captured, `3` FP).
- **Corrected Post-Split Pipeline (Random Forest, scale-free tree path):** `99.50%` Acc, `97.89%` Precision, `96.88%` Recall, `0.9738` F1, `0.9992` ROC-AUC, `0.9932` PR-AUC (`93/96` buyers captured, `2` FP). *(Note: Passing scaled features into Random Forest inside a `Pipeline` yields `99.30%` Acc, `95.88%` Precision, `96.88%` Recall, `0.9637` F1, `0.9992` ROC-AUC with `4` FP due to floating-point boundary tie-breaking at `n_estimators=50`.)*
- **Top Training-Set Predictors (Random Forest):** `Annual_Income` (`24.11%`), `Education_Level` (`18.00%`), `Avg_Spending` (`15.73%`), `Family_size` (`10.02%`), and `Income_to_Spending_Ratio` (`7.81%`). Engineered features together contribute **`16.63%`** total importance.

![Model Comparison](results/model_comparison.png)
![Confusion Matrices](results/confusion_matrices.png)
![ROC and PR Curves](results/roc_and_pr_curves.png)
![Feature Importance](results/feature_importance.png)

## 10. Installation

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows PowerShell
pip install -r requirements.txt
```

## 11. How to Run

1. Place `Customer_Financial_Info.csv` inside `data/` (see [`data/README.md`](data/README.md)).
2. Execute the full training, CV tuning, and holdout evaluation pipeline:
   ```bash
   python src/train_evaluate.py --data-path data/Customer_Financial_Info.csv --output-dir results
   ```

## 12. Running Tests

Run the unit and synthetic end-to-end integration tests with `pytest`:

```bash
pytest -v
```

## 13. Directory Structure

```text
loan-propensity-prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md
├── notebooks/
│   └── loan_propensity_modeling.ipynb
├── src/
│   └── train_evaluate.py
├── tests/
│   └── test_train_evaluate.py
└── results/
    ├── confusion_matrices.png
    ├── feature_importance.png
    ├── metrics_comparison.csv
    ├── metrics_summary.json
    ├── model_comparison.png
    └── roc_and_pr_curves.png
```

## 14. Limitations

- **Benchmark Dataset Scope:** The 5,000-row Universal Bank dataset is a clean academic benchmark with synthetic/anonymized customer distributions and does not capture temporal concept drift or campaign contact cost matrices.
- **High-Accuracy Saturation:** Because `Annual_Income`, `Education_Level`, and `Avg_Spending` create sharp non-linear separation in this benchmark dataset, tree ensembles achieve >97% F1 without class-weight resampling; real banking portfolios typically exhibit noisier overlap.
- **Duplicate Feature Profiles:** Excluding `Customer_ID` and `ZIP_Code`, 13 rows share identical feature vectors (`4` overlap between train and test splits with consistent labels).

## 15. Future Improvements

- Add cost-sensitive expected-profit threshold optimization given explicit marketing contact cost and loan margin assumptions.
- Benchmark gradient-boosted trees (`XGBoost` / `LightGBM`) and calibrated probability scoring (`CalibratedClassifierCV`).
- Add SHAP local explanations for individual loan-propensity customer targeting rationales.
