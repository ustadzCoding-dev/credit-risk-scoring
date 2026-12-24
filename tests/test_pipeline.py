"""Automated unit & integration tests for CekLayak AI pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODEL_PATH
from src.data_prep import (
    add_engineered_features,
    audit_raw_data,
    clean_raw_data,
    load_raw_data,
    prepare_train_test,
    validate_single_input,
)
from src.explainability import (
    classify_risk_tier,
    explain_single_applicant,
    generate_what_if_recommendations,
    predict_risk_probability,
)


def test_raw_audit_and_cleaning_invariants() -> None:
    df_raw = load_raw_data()
    audit = audit_raw_data(df_raw)
    assert audit["n_rows_raw"] > 30_000
    assert audit["n_duplicates"] > 0
    assert audit["age_outliers_gt_100"] > 0

    df_clean, stats = clean_raw_data(df_raw)
    assert df_clean.duplicated().sum() == 0
    assert (df_clean["person_age"] <= 100).all()
    assert (df_clean["person_age"] >= 18).all()
    emp_non_null = df_clean["person_emp_length"].dropna()
    assert (emp_non_null <= 60).all()
    assert stats["rows_clean"] < stats["rows_initial"]


def test_stratified_split_and_feature_engineering() -> None:
    df_raw = load_raw_data()
    df_clean, _ = clean_raw_data(df_raw)
    X_train, X_test, y_train, y_test = prepare_train_test(df_clean)

    assert len(X_train) + len(X_test) == len(df_clean)
    assert abs(y_train.mean() - y_test.mean()) < 0.005
    for col in [
        "loan_to_income_calc",
        "emp_stability_ratio",
        "interest_burden_ratio",
        "cred_hist_to_age_ratio",
    ]:
        assert col in X_train.columns
        assert col in X_test.columns


def test_serving_model_inference_and_explainability() -> None:
    assert MODEL_PATH.exists(), "Serving model must exist before running inference tests."
    bundle = joblib.load(MODEL_PATH)

    low_risk = {
        "person_age": 35,
        "person_income": 90_000.0,
        "person_home_ownership": "MORTGAGE",
        "person_emp_length": 9.0,
        "loan_intent": "HOMEIMPROVEMENT",
        "loan_grade": "A",
        "loan_amnt": 7_500.0,
        "loan_int_rate": 7.2,
        "loan_percent_income": 0.08,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 10,
    }
    high_risk = {
        "person_age": 22,
        "person_income": 20_000.0,
        "person_home_ownership": "RENT",
        "person_emp_length": 0.5,
        "loan_intent": "DEBTCONSOLIDATION",
        "loan_grade": "F",
        "loan_amnt": 12_000.0,
        "loan_int_rate": 19.5,
        "loan_percent_income": 0.60,
        "cb_person_default_on_file": "Y",
        "cb_person_cred_hist_length": 2,
    }

    df_low = validate_single_input(low_risk)
    df_high = validate_single_input(high_risk)

    prob_low = float(predict_risk_probability(bundle, df_low)[0])
    prob_high = float(predict_risk_probability(bundle, df_high)[0])

    assert 0.0 <= prob_low <= 1.0
    assert 0.0 <= prob_high <= 1.0
    assert prob_low < prob_high

    tier_low = classify_risk_tier(prob_low, bundle["optimal_f1_threshold"])
    tier_high = classify_risk_tier(prob_high, bundle["optimal_f1_threshold"])
    assert tier_low["tier"] == "RISIKO RENDAH"
    assert tier_high["tier"] == "RISIKO TINGGI"

    explanations = explain_single_applicant(bundle, df_high, top_k=5)
    assert len(explanations) == 5
    assert all("label" in item and "impact" in item for item in explanations)

    recs = generate_what_if_recommendations(bundle, df_high, bundle["optimal_f1_threshold"])
    assert isinstance(recs, list)
