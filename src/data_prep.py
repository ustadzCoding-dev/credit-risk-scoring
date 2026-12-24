"""Raw data acquisition, quality auditing, cleaning, and leak-free feature engineering."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    KAGGLE_DATASET_REF,
    RANDOM_STATE,
    RAW_DATA_PATH,
    RAW_FEATURE_COLS,
    TARGET_COL,
    TEST_SIZE,
)


def ensure_raw_dataset(target_path: Path = RAW_DATA_PATH) -> Path:
    """Ensure the raw dataset CSV exists locally, downloading via kagglehub if needed."""
    target_path = Path(target_path)
    if target_path.exists() and target_path.stat().st_size > 0:
        return target_path

    target_path.parent.mkdir(parents=True, exist_ok=True)
    import kagglehub

    downloaded_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET_REF))
    csv_candidates = list(downloaded_dir.rglob("*.csv"))
    if not csv_candidates:
        raise FileNotFoundError(
            f"Tidak ditemukan file CSV pada unduhan dataset {KAGGLE_DATASET_REF} di {downloaded_dir}"
        )
    shutil.copy2(csv_candidates[0], target_path)
    return target_path


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw credit risk dataset."""
    resolved = ensure_raw_dataset(path)
    return pd.read_csv(resolved)


def audit_raw_data(df: pd.DataFrame) -> Dict[str, Any]:
    """Audit raw data quality: shape, duplicates, missing values, and domain anomalies."""
    missing_counts = {col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0}
    missing_pct = {
        col: round(float(cnt / len(df) * 100), 2)
        for col, cnt in missing_counts.items()
    }

    age_outliers = int((df["person_age"] > 100).sum()) if "person_age" in df else 0
    emp_outliers = int((df["person_emp_length"] > 60).sum()) if "person_emp_length" in df else 0
    emp_gt_age = (
        int((df["person_emp_length"] > (df["person_age"] - 14)).sum())
        if {"person_emp_length", "person_age"}.issubset(df.columns)
        else 0
    )

    target_dist = (
        {int(k): int(v) for k, v in df[TARGET_COL].value_counts().sort_index().items()}
        if TARGET_COL in df
        else {}
    )
    default_rate = round(float(df[TARGET_COL].mean() * 100), 2) if TARGET_COL in df else None

    return {
        "n_rows_raw": int(df.shape[0]),
        "n_cols_raw": int(df.shape[1]),
        "n_duplicates": int(df.duplicated().sum()),
        "missing_counts": missing_counts,
        "missing_pct": missing_pct,
        "age_outliers_gt_100": age_outliers,
        "emp_outliers_gt_60": emp_outliers,
        "emp_gt_working_age": emp_gt_age,
        "target_distribution": target_dist,
        "default_rate_pct": default_rate,
    }


def clean_raw_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Clean raw dataset deterministically without data leakage (no global imputation).

    Rules applied:
    1. Drop exact duplicate rows.
    2. Remove physiologically impossible age records (`person_age > 100` or `< 18`).
    3. Convert impossible employment lengths (`person_emp_length > 60` or exceeding
       `person_age - 14`) to NaN so median imputation inside the CV pipeline handles
       them cleanly without discarding valid borrower records.
    """
    cleaned = df.copy()
    stats: Dict[str, int] = {"rows_initial": int(len(cleaned))}

    # 1. Exact duplicates
    before_dup = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    stats["duplicates_removed"] = int(before_dup - len(cleaned))

    # 2. Age anomalies
    valid_age_mask = (cleaned["person_age"] >= 18) & (cleaned["person_age"] <= 100)
    stats["age_anomalies_removed"] = int((~valid_age_mask).sum())
    cleaned = cleaned.loc[valid_age_mask].reset_index(drop=True)

    # 3. Employment length anomalies -> set to NaN for leak-free pipeline imputation
    invalid_emp_mask = cleaned["person_emp_length"].notna() & (
        (cleaned["person_emp_length"] < 0)
        | (cleaned["person_emp_length"] > 60)
        | (cleaned["person_emp_length"] > (cleaned["person_age"] - 14))
    )
    stats["emp_anomalies_nullified"] = int(invalid_emp_mask.sum())
    cleaned.loc[invalid_emp_mask, "person_emp_length"] = np.nan

    # 4. Ensure positive income & loan amount
    valid_money_mask = (cleaned["person_income"] > 0) & (cleaned["loan_amnt"] > 0)
    stats["nonpositive_money_removed"] = int((~valid_money_mask).sum())
    cleaned = cleaned.loc[valid_money_mask].reset_index(drop=True)

    stats["rows_clean"] = int(len(cleaned))
    return cleaned, stats


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create domain-grounded financial ratios deterministically row-by-row.
    Safe for both training and single-row prototype inference (no dataset-wide stats).
    """
    out = df.copy()
    safe_income = np.maximum(pd.to_numeric(out["person_income"], errors="coerce"), 1.0)
    safe_age = np.maximum(pd.to_numeric(out["person_age"], errors="coerce"), 18.0)
    loan_amnt = pd.to_numeric(out["loan_amnt"], errors="coerce")

    out["loan_to_income_calc"] = loan_amnt / safe_income
    if "loan_percent_income" not in out.columns or out["loan_percent_income"].isna().any():
        out["loan_percent_income"] = out["loan_to_income_calc"].round(2)

    emp_len = pd.to_numeric(out["person_emp_length"], errors="coerce")
    out["emp_stability_ratio"] = emp_len / np.maximum(safe_age - 18.0, 1.0)

    if "loan_int_rate" in out.columns:
        int_rate = pd.to_numeric(out["loan_int_rate"], errors="coerce")
        out["interest_burden_ratio"] = (loan_amnt * (int_rate / 100.0)) / safe_income

    cred_hist = pd.to_numeric(out["cb_person_cred_hist_length"], errors="coerce")
    out["cred_hist_to_age_ratio"] = cred_hist / safe_age

    return out


def prepare_train_test(
    df_clean: pd.DataFrame,
    include_engineered: bool = True,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform stratified 80:20 train-test split and apply deterministic feature engineering."""
    df_feat = add_engineered_features(df_clean) if include_engineered else df_clean.copy()
    feature_cols = [c for c in df_feat.columns if c != TARGET_COL]
    X = df_feat[feature_cols].copy()
    y = df_feat[TARGET_COL].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    return (
        X_train.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_test.reset_index(drop=True),
    )


def validate_single_input(payload: Dict[str, Any]) -> pd.DataFrame:
    """Validate and convert a raw applicant dictionary into a model-ready DataFrame."""
    row = {col: payload.get(col) for col in RAW_FEATURE_COLS}
    df_row = pd.DataFrame([row])
    return add_engineered_features(df_row)
