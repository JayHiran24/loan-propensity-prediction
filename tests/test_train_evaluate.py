"""Unit and integration tests for Consumer Loan Propensity Prediction pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from train_evaluate import (  # noqa: E402
    DomainFeatureEngineer,
    build_model_specs,
    evaluate_predictions,
    load_dataset,
    run_pipeline,
)


def _make_sample_df(n_rows: int = 80, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ages = rng.integers(23, 65, size=n_rows)
    exp = ages - 22
    exp[0] = -2  # intentional negative experience to verify clipping
    income = rng.integers(20, 200, size=n_rows)
    spending = rng.uniform(0.2, 8.0, size=n_rows).round(2)
    mortgage = np.where(rng.random(n_rows) > 0.6, rng.integers(50, 400, size=n_rows), 0)
    loan = ((income > 110) & (spending > 2.5)).astype(int)
    # Ensure at least enough positives/negatives for 5-fold stratified CV
    loan[:15] = 1
    loan[15:30] = 0
    return pd.DataFrame(
        {
            "Customer_ID": np.arange(1, n_rows + 1),
            "Age": ages,
            "Years_Experience": exp,
            "Annual_Income": income,
            "ZIP_Code": rng.integers(90001, 95000, size=n_rows),
            "Family_size": rng.integers(1, 5, size=n_rows),
            "Avg_Spending": spending,
            "Education_Level": rng.integers(1, 4, size=n_rows),
            "Mortgage": mortgage,
            "Has_Consumer_Loan": loan,
            "Has_Securities_Account": rng.integers(0, 2, size=n_rows),
            "Has_CD_Account": rng.integers(0, 2, size=n_rows),
            "Uses_Online_Banking": rng.integers(0, 2, size=n_rows),
            "Has_CreditCard": rng.integers(0, 2, size=n_rows),
        }
    )


def test_domain_feature_engineer_transforms_statelessly():
    df = _make_sample_df(10).drop(columns=["Customer_ID", "ZIP_Code", "Has_Consumer_Loan"])
    original_exp = df["Years_Experience"].iloc[0]

    fe = DomainFeatureEngineer()
    assert fe.fit(df) is fe
    out = fe.transform(df)

    # Does not mutate input
    assert df["Years_Experience"].iloc[0] == original_exp
    # Clips negative Years_Experience
    assert (out["Years_Experience"] >= 0).all()
    assert out["Years_Experience"].iloc[0] == 0
    # Verifies engineered columns
    expected_ratio = out["Annual_Income"].iloc[1] / (out["Avg_Spending"].iloc[1] + 1.0)
    assert out["Income_to_Spending_Ratio"].iloc[1] == pytest.approx(expected_ratio)
    assert set(out["Has_Mortgage"].unique()).issubset({0, 1})
    assert ((out["Financial_Products_Count"] >= 0) & (out["Financial_Products_Count"] <= 4)).all()


def test_load_dataset_drops_identifiers_and_audits(tmp_path: Path):
    csv_path = tmp_path / "sample.csv"
    df = _make_sample_df(20)
    df.to_csv(csv_path, index=False)

    X, y, audit = load_dataset(csv_path)
    assert "Customer_ID" not in X.columns
    assert "ZIP_Code" not in X.columns
    assert "Has_Consumer_Loan" not in X.columns
    assert len(X) == 20
    assert len(y) == 20
    assert audit["raw_rows"] == 20
    assert audit["negative_experience_rows"] == 1


def test_build_model_specs_contains_expected_pipelines():
    specs = build_model_specs()
    assert set(specs.keys()) == {
        "Logistic Regression",
        "Decision Tree",
        "K-Nearest Neighbors",
        "Random Forest",
    }
    lr_pipe, _ = specs["Logistic Regression"]
    rf_pipe, _ = specs["Random Forest"]
    assert "scaler" in lr_pipe.named_steps
    assert "scaler" not in rf_pipe.named_steps


def test_evaluate_predictions_metrics():
    y_true = pd.Series([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])
    y_prob = np.array([0.1, 0.6, 0.4, 0.9])
    metrics = evaluate_predictions(y_true, y_pred, y_prob)
    assert metrics["tn"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["tp"] == 1
    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(0.5)


def test_run_pipeline_end_to_end_on_synthetic_data(tmp_path: Path):
    csv_path = tmp_path / "synthetic_loan.csv"
    out_dir = tmp_path / "out"
    _make_sample_df(80).to_csv(csv_path, index=False)

    report = run_pipeline(csv_path, out_dir)
    assert report["dataset_audit"]["raw_rows"] == 80
    assert (out_dir / "metrics_comparison.csv").exists()
    assert (out_dir / "metrics_summary.json").exists()
    for plot_name in [
        "model_comparison.png",
        "confusion_matrices.png",
        "roc_and_pr_curves.png",
        "feature_importance.png",
    ]:
        assert (out_dir / plot_name).exists()

    loaded = json.loads((out_dir / "metrics_summary.json").read_text(encoding="utf-8"))
    assert loaded["selected_model_by_cv_f1"] in {
        "Logistic Regression",
        "Decision Tree",
        "K-Nearest Neighbors",
        "Random Forest",
    }
