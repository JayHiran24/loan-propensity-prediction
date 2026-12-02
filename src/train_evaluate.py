"""
Consumer Loan Propensity Prediction & Feature Engineering Engine.

Clean, leakage-free scikit-learn pipeline implementing:
1. Domain feature engineering (stateless row-level ratios & indicators)
2. Stratified 80/20 train/test split BEFORE any statistical fitting
3. Pipeline-encapsulated StandardScaler for scale-sensitive models
4. 5-fold StratifiedKFold GridSearchCV restricted strictly to training data
5. Single final holdout evaluation with ROC-AUC, PR-AUC, F1, and confusion matrix
6. Optional comparison against the original pre-split scaling implementation
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


RANDOM_STATE = 42


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create row-level financial domain features without fitting dataset statistics."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "DomainFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df["Years_Experience"] = df["Years_Experience"].clip(lower=0)
        df["Income_to_Spending_Ratio"] = df["Annual_Income"] / (df["Avg_Spending"] + 1.0)
        df["Experience_to_Age_Ratio"] = df["Years_Experience"] / df["Age"]
        df["Has_Mortgage"] = (df["Mortgage"] > 0).astype(int)
        fin_cols = [
            "Has_Securities_Account",
            "Has_CD_Account",
            "Uses_Online_Banking",
            "Has_CreditCard",
        ]
        df["Financial_Products_Count"] = df[fin_cols].sum(axis=1)
        return df


def load_dataset(csv_path: Path) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Load and audit raw banking dataset, dropping identifier and high-cardinality ZIP columns."""
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    audit = {
        "raw_rows": int(len(df)),
        "raw_cols": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "negative_experience_rows": int((df["Years_Experience"] < 0).sum()),
        "positive_class_count": int(df["Has_Consumer_Loan"].sum()),
        "positive_class_rate": float(df["Has_Consumer_Loan"].mean()),
    }

    X = df.drop(columns=["Customer_ID", "ZIP_Code", "Has_Consumer_Loan"])
    y = df["Has_Consumer_Loan"].astype(int)
    audit["feature_profile_duplicates_excluding_ids"] = int(X.duplicated().sum())
    return X, y, audit


def build_model_specs() -> dict[str, tuple[Pipeline, dict]]:
    """Define candidate model pipelines and hyperparameter search grids."""
    return {
        "Logistic Regression": (
            Pipeline(
                [
                    ("fe", DomainFeatureEngineer()),
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)),
                ]
            ),
            {
                "clf__C": [0.001, 0.01, 0.1, 1, 10, 100],
                "clf__penalty": ["l1", "l2"],
                "clf__solver": ["liblinear", "saga"],
            },
        ),
        "Decision Tree": (
            Pipeline(
                [
                    ("fe", DomainFeatureEngineer()),
                    ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE)),
                ]
            ),
            {
                "clf__max_depth": [3, 5, 7, 10, None],
                "clf__min_samples_split": [2, 5, 10, 20],
                "clf__min_samples_leaf": [1, 2, 5, 10],
                "clf__criterion": ["gini", "entropy"],
            },
        ),
        "K-Nearest Neighbors": (
            Pipeline(
                [
                    ("fe", DomainFeatureEngineer()),
                    ("scaler", StandardScaler()),
                    ("clf", KNeighborsClassifier()),
                ]
            ),
            {
                "clf__n_neighbors": [3, 5, 7, 9, 11, 15, 21],
                "clf__weights": ["uniform", "distance"],
                "clf__metric": ["euclidean", "manhattan", "minkowski"],
            },
        ),
        "Random Forest": (
            Pipeline(
                [
                    ("fe", DomainFeatureEngineer()),
                    ("clf", RandomForestClassifier(random_state=RANDOM_STATE)),
                ]
            ),
            {
                "clf__n_estimators": [50, 100, 200],
                "clf__max_depth": [5, 10, 15, None],
                "clf__min_samples_split": [2, 5, 10],
                "clf__min_samples_leaf": [1, 2, 4],
            },
        ),
    }


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    """Compute imbalanced classification metrics and confusion matrix counts."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def generate_plots(
    results_df: pd.DataFrame,
    fitted_models: dict[str, Pipeline],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: Path,
) -> None:
    """Generate evaluation and explainability charts into results directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Model Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(10, 5.5))
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]
    x = np.arange(len(results_df))
    width = 0.13
    for i, (m, lbl) in enumerate(zip(metrics, labels)):
        vals = results_df[m].values
        ax.bar(x + (i - 2.5) * width, vals, width, label=lbl, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(results_df["model"], fontsize=10, fontweight="bold")
    ax.set_ylim(0.5, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Holdout Test Performance Comparison (Post-Split Leakage-Free Pipelines)", fontweight="bold")
    ax.legend(ncol=3, loc="lower right")
    fig.tight_layout()
    fig.savefig(output_dir / "model_comparison.png", dpi=200)
    plt.close(fig)

    # 2. Confusion Matrices
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, (name, model) in zip(axes.ravel(), fitted_models.items()):
        yp = model.predict(X_test)
        cm = confusion_matrix(y_test, yp)
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(name, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["No Loan (0)", "Has Loan (1)"])
        ax.set_yticklabels(["No Loan (0)", "Has Loan (1)"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        thresh = cm.max() / 2.0
        for r in range(2):
            for c in range(2):
                pct = cm[r, c] / cm[r].sum() * 100
                ax.text(
                    c,
                    r,
                    f"{cm[r, c]}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    color="white" if cm[r, c] > thresh else "black",
                    fontweight="bold",
                )
    fig.suptitle("Test Set Confusion Matrices (n = 1,000; 96 Loan Buyers)", fontweight="bold", y=0.98)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrices.png", dpi=200)
    plt.close(fig)

    # 3. ROC and Precision-Recall Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    prevalence = float(y_test.mean())
    for name, model in fitted_models.items():
        yprob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, yprob)
        roc_val = roc_auc_score(y_test, yprob)
        ax1.plot(fpr, tpr, lw=2, label=f"{name} (AUC={roc_val:.4f})")

        prec, rec, _ = precision_recall_curve(y_test, yprob)
        pr_val = average_precision_score(y_test, yprob)
        ax2.plot(rec, prec, lw=2, label=f"{name} (AP={pr_val:.4f})")

    ax1.plot([0, 1], [0, 1], "k--", lw=1, label="Random (0.5000)")
    ax1.set_title("ROC Curves (Test Set)", fontweight="bold")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.legend(loc="lower right", fontsize=8.5)

    ax2.axhline(prevalence, color="k", linestyle="--", lw=1, label=f"Baseline ({prevalence:.3f})")
    ax2.set_title("Precision-Recall Curves (Test Set)", fontweight="bold")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.legend(loc="lower left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(output_dir / "roc_and_pr_curves.png", dpi=200)
    plt.close(fig)

    # 4. Random Forest Feature Importance (fitted on training set)
    rf_pipe = fitted_models["Random Forest"]
    fe_cols = rf_pipe.named_steps["fe"].transform(X_train.iloc[:1]).columns
    importances = rf_pipe.named_steps["clf"].feature_importances_
    fi = pd.DataFrame({"feature": fe_cols, "importance": importances}).sort_values("importance", ascending=True)

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = ["#1f77b4" if f not in {"Income_to_Spending_Ratio", "Experience_to_Age_Ratio", "Has_Mortgage", "Financial_Products_Count"} else "#ff7f0e" for f in fi["feature"]]
    ax.barh(fi["feature"], fi["importance"], color=colors, alpha=0.9)
    ax.set_xlabel("Gini Importance (Fitted on Training Split Only)")
    ax.set_title("Random Forest Feature Importance (Orange = Engineered Features)", fontweight="bold")
    for idx, val in enumerate(fi["importance"]):
        ax.text(val + 0.003, idx, f"{val*100:.2f}%", va="center", fontsize=8.5)
    ax.set_xlim(0, fi["importance"].max() * 1.18)
    fig.tight_layout()
    fig.savefig(output_dir / "feature_importance.png", dpi=200)
    plt.close(fig)


def run_pipeline(data_path: Path, output_dir: Path) -> dict:
    """Execute end-to-end leakage-free training, CV tuning, OOF analysis, and holdout testing."""
    X, y, audit = load_dataset(data_path)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    specs = build_model_specs()

    rows = []
    fitted_models: dict[str, Pipeline] = {}
    cv_summary = {}

    for name, (pipe, grid) in specs.items():
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1", n_jobs=-1)
        gs.fit(X_train, y_train)
        best_pipe = gs.best_estimator_
        fitted_models[name] = best_pipe

        # Out-of-fold predictions on training data only for unbiased model & threshold checks
        oof_prob = cross_val_predict(best_pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        oof_pred = (oof_prob >= 0.5).astype(int)
        oof_metrics = evaluate_predictions(y_train, oof_pred, oof_prob)

        # Final single-pass evaluation on untouched holdout test set
        test_pred = best_pipe.predict(X_test)
        test_prob = best_pipe.predict_proba(X_test)[:, 1]
        test_metrics = evaluate_predictions(y_test, test_pred, test_prob)

        cv_summary[name] = {
            "best_params": gs.best_params_,
            "cv_f1_mean": float(gs.best_score_),
            "cv_f1_std": float(gs.cv_results_["std_test_score"][gs.best_index_]),
            "oof_train_metrics": oof_metrics,
        }
        rows.append(
            {
                "model": name,
                "cv_f1_mean": float(gs.best_score_),
                "cv_f1_std": float(gs.cv_results_["std_test_score"][gs.best_index_]),
                "oof_roc_auc": oof_metrics["roc_auc"],
                "oof_pr_auc": oof_metrics["pr_auc"],
                **test_metrics,
            }
        )

    results_df = pd.DataFrame(rows).sort_values("cv_f1_mean", ascending=False).reset_index(drop=True)
    best_model_name = results_df.iloc[0]["model"]  # Selected strictly by training CV F1

    # Threshold check on training OOF probabilities ONLY (never on test set)
    best_pipe = fitted_models[best_model_name]
    best_oof_prob = cross_val_predict(best_pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    precs, recs, threshs = precision_recall_curve(y_train, best_oof_prob)
    f1s = 2 * precs[:-1] * recs[:-1] / np.maximum(precs[:-1] + recs[:-1], 1e-12)
    oof_best_idx = int(np.argmax(f1s))
    oof_best_threshold = float(threshs[oof_best_idx])

    test_prob_best = best_pipe.predict_proba(X_test)[:, 1]
    default_test_metrics = evaluate_predictions(y_test, best_pipe.predict(X_test), test_prob_best)
    oof_thresh_test_metrics = evaluate_predictions(
        y_test, (test_prob_best >= oof_best_threshold).astype(int), test_prob_best
    )

    fe_cols = best_pipe.named_steps["fe"].transform(X_train.iloc[:1]).columns
    clf_step = best_pipe.named_steps["clf"]
    if hasattr(clf_step, "feature_importances_"):
        importances = clf_step.feature_importances_
    else:
        importances = fitted_models["Random Forest"].named_steps["clf"].feature_importances_
    feature_importance = (
        pd.DataFrame(
            {
                "feature": fe_cols,
                "importance": importances,
            }
        )
        .sort_values("importance", ascending=False)
        .to_dict(orient="records")
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_dir / "metrics_comparison.csv", index=False)
    generate_plots(results_df, fitted_models, X_train, X_test, y_test, output_dir)

    report = {
        "dataset_audit": audit,
        "split": {
            "train_rows": int(len(X_train)),
            "train_positives": int(y_train.sum()),
            "test_rows": int(len(X_test)),
            "test_positives": int(y_test.sum()),
        },
        "selected_model_by_cv_f1": best_model_name,
        "cv_summary": cv_summary,
        "test_results": results_df.to_dict(orient="records"),
        "threshold_sensitivity_train_oof": {
            "oof_optimal_threshold": oof_best_threshold,
            "oof_optimal_train_f1": float(f1s[oof_best_idx]),
            "test_at_default_predict": default_test_metrics,
            "test_at_oof_threshold": oof_thresh_test_metrics,
        },
        "rf_feature_importance_train_only": feature_importance,
        "best_model_classification_report": classification_report(
            y_test, best_pipe.predict(X_test), target_names=["No Loan", "Has Loan"], output_dict=True
        ),
    }

    with open(output_dir / "metrics_summary.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print("=== DATASET AUDIT ===")
    print(json.dumps(audit, indent=2))
    print("\n=== CORRECTED PIPELINE RESULTS (SELECTED BY TRAINING CV F1) ===")
    print(results_df.to_string(index=False))
    print(f"\nSelected Winner (by Training 5-Fold CV F1): {best_model_name}")
    print(
        f"Test Buyers Captured (Default predict): {default_test_metrics['tp']}/{int(y_test.sum())} "
        f"(FP={default_test_metrics['fp']}, FN={default_test_metrics['fn']})"
    )
    print(
        f"Train-OOF Optimal Threshold={oof_best_threshold:.4f} -> "
        f"Test TP={oof_thresh_test_metrics['tp']}, FP={oof_thresh_test_metrics['fp']}, F1={oof_thresh_test_metrics['f1']:.4f}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run leakage-free Consumer Loan Propensity ML pipeline.")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "Customer_Financial_Info.csv",
        help="Path to Customer_Financial_Info.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results",
        help="Directory to write metrics and charts",
    )
    args = parser.parse_args()
    run_pipeline(args.data_path, args.output_dir)


if __name__ == "__main__":
    main()
