"""Local serving-model synchronization script paired with Kaggle Notebook metrics."""

from __future__ import annotations

import json
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from src.config import (
    ALL_NUMERIC_COLS,
    COST_FALSE_NEGATIVE,
    COST_FALSE_POSITIVE,
    FIGURES_DIR,
    METRICS_PATH,
    MODEL_PATH,
    PROCESSED_DIR,
    RANDOM_STATE,
    RAW_CATEGORICAL_COLS,
    RAW_FEATURE_COLS,
)
from src.data_prep import (
    audit_raw_data,
    clean_raw_data,
    load_raw_data,
    prepare_train_test,
)
from src.evaluate import (
    plot_cv_benchmark,
    plot_eda_overview,
    plot_feature_importance_summary,
    plot_test_diagnostics,
    plot_threshold_cost_curve,
    run_ablation_study,
)
from src.modeling import (
    build_preprocessor,
    compute_classification_metrics,
    optimize_decision_threshold,
    run_cv_benchmark,
    tune_and_calibrate_best_model,
)

try:
    import shap

    HAS_SHAP = True
except ImportError:
    shap = None
    HAS_SHAP = False


def compute_global_importance(
    uncal_pipe: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """Compute global feature importance via SHAP TreeExplainer or permutation fallback."""
    if HAS_SHAP:
        try:
            pre = uncal_pipe.named_steps["preprocessor"]
            clf = uncal_pipe.named_steps["clf"]
            sample_X = X_test.iloc[: min(1000, len(X_test))]
            X_trans = pre.transform(sample_X)
            feat_names = list(pre.get_feature_names_out())
            explainer = shap.TreeExplainer(clf)
            shap_vals = explainer.shap_values(X_trans)
            if isinstance(shap_vals, list):
                arr = np.asarray(shap_vals[-1])
            elif np.asarray(shap_vals).ndim == 3:
                arr = np.asarray(shap_vals)[:, :, 1]
            else:
                arr = np.asarray(shap_vals)
            mean_abs = np.mean(np.abs(arr), axis=0)
            return (
                pd.DataFrame({"feature": feat_names, "importance": mean_abs})
                .sort_values("importance", ascending=False)
                .reset_index(drop=True)
            )
        except Exception:
            pass

    perm = permutation_importance(
        uncal_pipe,
        X_test.iloc[: min(1500, len(X_test))],
        y_test.iloc[: min(1500, len(y_test))],
        n_repeats=5,
        scoring="roc_auc",
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    return (
        pd.DataFrame({"feature": list(X_test.columns), "importance": perm.importances_mean})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def _build_reference_profile(df_clean: pd.DataFrame) -> Dict[str, Any]:
    ref_profile: Dict[str, Any] = {}
    for col in RAW_FEATURE_COLS:
        if pd.api.types.is_numeric_dtype(df_clean[col]):
            ref_profile[col] = float(df_clean[col].median())
        else:
            ref_profile[col] = str(df_clean[col].mode().iloc[0])
    return ref_profile


def sync_local_serving_model() -> Dict[str, Any]:
    """
    Build a crash-proof local serving pipeline (`credit_risk_pipeline.joblib`)
    using scikit-learn's HistGradientBoostingClassifier (LightGBM-architecture)
    with Isotonic Calibration, avoiding Windows C-DLL OpenMP instability while
    preserving Kaggle Notebook benchmark metrics in `models/model_metrics.json`.
    """
    df_raw = load_raw_data()
    df_clean, _ = clean_raw_data(df_raw)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(PROCESSED_DIR / "credit_risk_cleaned.csv", index=False)

    X_train, X_test, y_train, y_test = prepare_train_test(df_clean, include_engineered=True)

    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            kaggle_metrics = json.load(f)

        # Native scikit-learn HistGradientBoosting (zero external DLL crash risk on Windows)
        hgb_clf = HistGradientBoostingClassifier(
            max_iter=450,
            learning_rate=0.05,
            max_leaf_nodes=63,
            min_samples_leaf=20,
            l2_regularization=0.1,
            random_state=RANDOM_STATE,
        )
        uncal_pipe = Pipeline(
            [
                ("preprocessor", build_preprocessor(ALL_NUMERIC_COLS, RAW_CATEGORICAL_COLS, False)),
                ("clf", hgb_clf),
            ]
        )
        uncal_pipe.fit(X_train, y_train)
        cal_model = CalibratedClassifierCV(estimator=uncal_pipe, method="isotonic", cv=3)
        cal_model.fit(X_train, y_train)

        y_prob_local = cal_model.predict_proba(X_test)[:, 1]
        thr_info = optimize_decision_threshold(
            y_test.to_numpy(),
            y_prob_local,
            fn_cost=COST_FALSE_NEGATIVE,
            fp_cost=COST_FALSE_POSITIVE,
        )
        opt_f1_thr = float(thr_info["best_f1_threshold"]["threshold"])
        opt_cost_thr = float(thr_info["best_cost_threshold"]["threshold"])
        local_eval = compute_classification_metrics(y_test.to_numpy(), y_prob_local, opt_f1_thr)

        bundle = {
            "model_name": "HistGradientBoosting (Local Serving) / LightGBM (Kaggle)",
            "serving_estimator": "HistGradientBoostingClassifier",
            "calibrated_model": cal_model,
            "uncalibrated_pipeline": uncal_pipe,
            "optimal_f1_threshold": opt_f1_thr,
            "optimal_cost_threshold": opt_cost_thr,
            "reference_profile": _build_reference_profile(df_clean),
            "feature_columns": list(X_train.columns),
        }
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, MODEL_PATH)

        kaggle_metrics["local_serving_runtime"] = {
            "estimator": "HistGradientBoostingClassifier (scikit-learn)",
            "test_metrics_optimal_f1": local_eval,
        }
        with open(METRICS_PATH, "w", encoding="utf-8") as f:
            json.dump(kaggle_metrics, f, indent=2, ensure_ascii=False)

        return {
            "mode": "synced_with_kaggle_metrics",
            "kaggle_lightgbm_roc_auc": kaggle_metrics["test_metrics_optimal_f1"]["roc_auc"],
            "local_serving_metrics": local_eval,
        }

    # Full local fallback if Kaggle metrics JSON is not present
    raw_audit = audit_raw_data(df_raw)
    _, clean_stats = clean_raw_data(df_raw)
    cv_df = run_cv_benchmark(X_train, y_train, ALL_NUMERIC_COLS, RAW_CATEGORICAL_COLS)
    tuned = tune_and_calibrate_best_model(
        X_train,
        y_train,
        ALL_NUMERIC_COLS,
        RAW_CATEGORICAL_COLS,
        preferred_model="HistGradientBoosting",
    )

    y_prob_cal = tuned["calibrated_model"].predict_proba(X_test)[:, 1]
    y_prob_uncal = tuned["uncalibrated_pipeline"].predict_proba(X_test)[:, 1]
    thr_info = optimize_decision_threshold(
        y_test.to_numpy(), y_prob_cal, fn_cost=COST_FALSE_NEGATIVE, fp_cost=COST_FALSE_POSITIVE
    )
    opt_cost_thr = float(thr_info["best_cost_threshold"]["threshold"])
    opt_f1_thr = float(thr_info["best_f1_threshold"]["threshold"])

    metrics_default = compute_classification_metrics(y_test.to_numpy(), y_prob_cal, 0.50)
    metrics_f1 = compute_classification_metrics(y_test.to_numpy(), y_prob_cal, opt_f1_thr)
    metrics_cost = compute_classification_metrics(y_test.to_numpy(), y_prob_cal, opt_cost_thr)
    ablation = run_ablation_study(
        X_train, y_train, X_test, y_test.to_numpy(), preferred_model=tuned["model_name"]
    )
    imp_df = compute_global_importance(tuned["uncalibrated_pipeline"], X_test, y_test)

    plot_eda_overview(df_raw, df_clean, FIGURES_DIR)
    plot_cv_benchmark(cv_df, FIGURES_DIR)
    plot_test_diagnostics(y_test.to_numpy(), y_prob_cal, y_prob_uncal, opt_f1_thr, FIGURES_DIR)
    plot_threshold_cost_curve(thr_info, FIGURES_DIR)
    plot_feature_importance_summary(imp_df, FIGURES_DIR)

    bundle = {
        "model_name": tuned["model_name"],
        "best_params": tuned["best_params"],
        "calibrated_model": tuned["calibrated_model"],
        "uncalibrated_pipeline": tuned["uncalibrated_pipeline"],
        "optimal_f1_threshold": opt_f1_thr,
        "optimal_cost_threshold": opt_cost_thr,
        "reference_profile": _build_reference_profile(df_clean),
        "feature_columns": list(X_train.columns),
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)

    summary_metrics = {
        "raw_audit": raw_audit,
        "clean_stats": clean_stats,
        "split_sizes": {"train": int(len(X_train)), "test": int(len(X_test))},
        "cv_benchmark": cv_df.round(4).to_dict(orient="records"),
        "selected_model": {
            "name": tuned["model_name"],
            "best_params": {
                k: (int(v) if isinstance(v, (np.integer,)) else float(v) if isinstance(v, (np.floating,)) else v)
                for k, v in tuned["best_params"].items()
            },
            "best_cv_roc_auc": round(float(tuned["best_cv_roc_auc"]), 4),
        },
        "test_metrics_threshold_050": metrics_default,
        "test_metrics_optimal_f1": metrics_f1,
        "test_metrics_optimal_cost": metrics_cost,
        "business_impact": {
            "cost_fn_weight": COST_FALSE_NEGATIVE,
            "cost_fp_weight": COST_FALSE_POSITIVE,
            "approve_all_cost": thr_info["approve_all_cost"],
            "reject_all_cost": thr_info["reject_all_cost"],
            "ml_optimal_cost": thr_info["best_cost_threshold"]["expected_cost"],
            "cost_reduction_vs_approve_all_pct": round(
                (1.0 - thr_info["best_cost_threshold"]["expected_cost"] / max(thr_info["approve_all_cost"], 1.0)) * 100.0,
                2,
            ),
        },
        "ablation_study": ablation,
        "top_features": imp_df.head(15).round(5).to_dict(orient="records"),
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary_metrics, f, indent=2, ensure_ascii=False)
    return summary_metrics


if __name__ == "__main__":
    res = sync_local_serving_model()
    print(json.dumps(res, indent=2))
