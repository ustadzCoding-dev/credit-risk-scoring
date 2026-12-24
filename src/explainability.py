"""Explainable AI helpers: local SHAP/perturbation attributions and What-If recommendations."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.config import FEATURE_FRIENDLY_NAMES, RAW_FEATURE_COLS
from src.data_prep import add_engineered_features

try:
    import shap

    HAS_SHAP = True
except ImportError:
    shap = None
    HAS_SHAP = False


def _extract_raw_feature_name(encoded_name: str, raw_cols: List[str]) -> str:
    """Map one-hot encoded column back to its parent feature name."""
    for col in sorted(raw_cols, key=len, reverse=True):
        if encoded_name == col or encoded_name.startswith(f"{col}_"):
            return col
    return encoded_name


def predict_risk_probability(bundle: Dict[str, Any], df_input: pd.DataFrame) -> np.ndarray:
    """Predict calibrated default probabilities for one or more rows."""
    df_feat = add_engineered_features(df_input)
    model = bundle["calibrated_model"]
    return model.predict_proba(df_feat)[:, 1]


def classify_risk_tier(prob: float, decision_threshold: float) -> Dict[str, str]:
    """Map default probability to layperson-friendly 3-tier credit decision."""
    low_cutoff = max(0.15, round(decision_threshold * 0.65, 2))
    if prob < low_cutoff:
        return {
            "tier": "RISIKO RENDAH",
            "status": "Layak Disetujui",
            "badge_color": "success",
            "summary": "Profil pemohon sehat dengan kapasitas bayar yang memadai.",
        }
    if prob < decision_threshold:
        return {
            "tier": "RISIKO SEDANG",
            "status": "Perlu Tinjauan Manual",
            "badge_color": "warning",
            "summary": "Berada di area perbatasan; disarankan verifikasi dokumen atau penyesuaian plafon.",
        }
    return {
        "tier": "RISIKO TINGGI",
        "status": "Tidak Disarankan / Tolak",
        "badge_color": "danger",
        "summary": "Probabilitas gagal bayar melebihi batas toleransi risiko institusi.",
    }


def explain_single_applicant(
    bundle: Dict[str, Any],
    df_row: pd.DataFrame,
    top_k: int = 6,
) -> List[Dict[str, Any]]:
    """
    Generate plain-language feature risk contributions for a single applicant.
    Uses SHAP TreeExplainer on the uncalibrated tree pipeline when available,
    with a deterministic median-baseline perturbation fallback.
    """
    df_feat = add_engineered_features(df_row)
    uncal_pipe = bundle.get("uncalibrated_pipeline")
    reference_medians: Dict[str, Any] = bundle.get("reference_profile", {})
    all_cols = list(df_feat.columns)

    # Attempt SHAP TreeExplainer if available and supported
    if HAS_SHAP:
        try:
            if "uncal_booster_str" in bundle and "uncal_preprocessor" in bundle:
                from lightgbm import Booster as LGBBooster

                preprocessor = bundle["uncal_preprocessor"]
                clf = LGBBooster(model_str=bundle["uncal_booster_str"])
            elif uncal_pipe is not None:
                preprocessor = uncal_pipe.named_steps["preprocessor"]
                clf = uncal_pipe.named_steps["clf"]
            else:
                preprocessor, clf = None, None

            if preprocessor is not None and clf is not None:
                X_trans = preprocessor.transform(df_feat)
                feat_names = list(preprocessor.get_feature_names_out())
                explainer = shap.TreeExplainer(clf)
                shap_vals = explainer.shap_values(X_trans)
                if isinstance(shap_vals, list):
                    vals = np.asarray(shap_vals[-1])[0]
                elif np.asarray(shap_vals).ndim == 3:
                    vals = np.asarray(shap_vals)[0, :, 1]
                else:
                    vals = np.asarray(shap_vals)[0]

                grouped: Dict[str, float] = {}
                for fname, val in zip(feat_names, vals):
                    parent = _extract_raw_feature_name(fname, all_cols)
                    grouped[parent] = grouped.get(parent, 0.0) + float(val)

                explanations = _format_explanations(grouped, df_feat.iloc[0].to_dict(), top_k)
                if explanations:
                    return explanations
        except Exception:
            pass

    # Fallback: single-feature perturbation relative to reference median/mode
    base_prob = float(predict_risk_probability(bundle, df_row)[0])
    grouped_delta: Dict[str, float] = {}
    for col in RAW_FEATURE_COLS:
        if col not in reference_medians:
            continue
        perturbed = df_row.copy()
        perturbed[col] = reference_medians[col]
        alt_prob = float(predict_risk_probability(bundle, perturbed)[0])
        grouped_delta[col] = base_prob - alt_prob

    return _format_explanations(grouped_delta, df_feat.iloc[0].to_dict(), top_k)


def _format_explanations(
    contributions: Dict[str, float],
    row_values: Dict[str, Any],
    top_k: int,
) -> List[Dict[str, Any]]:
    """Sort and translate numerical contributions into layperson Indonesian insights."""
    items = sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)[:top_k]
    formatted: List[Dict[str, Any]] = []
    for feat, impact in items:
        friendly = FEATURE_FRIENDLY_NAMES.get(feat, feat)
        val = row_values.get(feat)
        direction = "Menaikkan Risiko" if impact > 0 else "Menurunkan Risiko"
        formatted.append(
            {
                "feature": feat,
                "label": friendly,
                "value": val,
                "impact": round(float(impact), 4),
                "direction": direction,
            }
        )
    return formatted


def generate_what_if_recommendations(
    bundle: Dict[str, Any],
    df_row: pd.DataFrame,
    decision_threshold: float,
) -> List[Dict[str, Any]]:
    """
    Simulate actionable changes (e.g., lower loan amount, improved rate/grade)
    so laypeople know how to improve loan eligibility.
    """
    current_prob = float(predict_risk_probability(bundle, df_row)[0])
    recs: List[Dict[str, Any]] = []

    base_loan = float(df_row.iloc[0]["loan_amnt"])
    for pct in [10, 20, 30, 40, 50]:
        sim_df = df_row.copy()
        new_loan = max(500.0, round(base_loan * (1.0 - pct / 100.0), 2))
        sim_df["loan_amnt"] = new_loan
        sim_df["loan_percent_income"] = new_loan / max(float(sim_df.iloc[0]["person_income"]), 1.0)
        sim_prob = float(predict_risk_probability(bundle, sim_df)[0])
        if sim_prob < current_prob - 0.01:
            recs.append(
                {
                    "scenario": f"Turunkan nominal pinjaman sebesar {pct}%",
                    "new_loan_amnt_usd": new_loan,
                    "new_prob": round(sim_prob, 4),
                    "delta_prob": round(sim_prob - current_prob, 4),
                    "meets_threshold": bool(sim_prob < decision_threshold),
                }
            )
            if sim_prob < decision_threshold:
                break

    # Check if improving high-risk rate helps
    base_rate = df_row.iloc[0].get("loan_int_rate")
    if pd.notna(base_rate) and float(base_rate) > 12.0:
        sim_df = df_row.copy()
        sim_df["loan_int_rate"] = round(max(8.0, float(base_rate) - 3.0), 2)
        sim_prob = float(predict_risk_probability(bundle, sim_df)[0])
        if sim_prob < current_prob - 0.01:
            recs.append(
                {
                    "scenario": f"Negosiasi / skema bunga lebih rendah ({sim_df.iloc[0]['loan_int_rate']}%)",
                    "new_loan_amnt_usd": base_loan,
                    "new_prob": round(sim_prob, 4),
                    "delta_prob": round(sim_prob - current_prob, 4),
                    "meets_threshold": bool(sim_prob < decision_threshold),
                }
            )

    return recs
