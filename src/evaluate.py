"""Evaluation plots (300 DPI), domain-leakage ablation, and financial impact analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    confusion_matrix,
)

from src.config import (
    COST_FALSE_NEGATIVE,
    COST_FALSE_POSITIVE,
    FIGURES_DIR,
    PRE_UNDERWRITING_CATEGORICAL_COLS,
    PRE_UNDERWRITING_NUMERIC_COLS,
    TARGET_COL,
)
from src.modeling import (
    compute_classification_metrics,
    tune_and_calibrate_best_model,
)

sns.set_theme(style="whitegrid", context="notebook")


def plot_eda_overview(df_raw: pd.DataFrame, df_clean: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> None:
    """Generate EDA & raw data audit visualizations."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fig 1: Class Distribution & Raw Outliers
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=300)

    counts = df_raw[TARGET_COL].value_counts().sort_index()
    bars = axes[0].bar(
        ["Lancar (0)", "Gagal Bayar (1)"],
        counts.values,
        color=["#2a9d8f", "#e76f51"],
        edgecolor="#264653",
    )
    axes[0].set_title("Distribusi Kelas Target (Data Mentah)", fontweight="bold")
    axes[0].set_ylabel("Jumlah Pemohon")
    for bar, val in zip(bars, counts.values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 250,
            f"{val:,}\n({val / len(df_raw) * 100:.1f}%)",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )
    axes[0].set_ylim(0, counts.max() * 1.2)

    sns.boxplot(x=df_raw["person_age"], ax=axes[1], color="#e9c46a")
    axes[1].set_title("Anomali Usia pada Data Mentah (Max 144 Thn)", fontweight="bold")
    axes[1].set_xlabel("Usia Pemohon (Tahun)")

    sns.boxplot(x=df_raw["person_emp_length"].dropna(), ax=axes[2], color="#f4a261")
    axes[2].set_title("Anomali Lama Kerja Mentah (Max 123 Thn)", fontweight="bold")
    axes[2].set_xlabel("Lama Bekerja (Tahun)")

    plt.tight_layout()
    plt.savefig(out_dir / "fig1_raw_data_audit.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Domain Financial Ratios vs Default Rate
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
    grade_rates = (
        df_clean.groupby("loan_grade")[TARGET_COL].mean().sort_index() * 100
    )
    sns.barplot(x=grade_rates.index, y=grade_rates.values, ax=axes[0], palette="YlOrRd")
    axes[0].set_title("Tingkat Gagal Bayar Berdasarkan Loan Grade", fontweight="bold")
    axes[0].set_xlabel("Peringkat Kredit (Loan Grade)")
    axes[0].set_ylabel("Persentase Gagal Bayar (%)")
    for i, v in enumerate(grade_rates.values):
        axes[0].text(i, v + 1.2, f"{v:.1f}%", ha="center", fontsize=9)
    axes[0].set_ylim(0, max(grade_rates.values) * 1.15)

    intent_rates = (
        df_clean.groupby("loan_intent")[TARGET_COL].mean().sort_values(ascending=False) * 100
    )
    sns.barplot(
        x=intent_rates.values,
        y=intent_rates.index,
        ax=axes[1],
        color="#457b9d",
    )
    axes[1].set_title("Tingkat Gagal Bayar Berdasarkan Tujuan Pinjaman", fontweight="bold")
    axes[1].set_xlabel("Persentase Gagal Bayar (%)")
    axes[1].set_ylabel("Tujuan Pinjaman")
    for i, v in enumerate(intent_rates.values):
        axes[1].text(v + 0.4, i, f"{v:.1f}%", va="center", fontsize=9)
    axes[1].set_xlim(0, max(intent_rates.values) * 1.18)

    plt.tight_layout()
    plt.savefig(out_dir / "fig2_domain_risk_patterns.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_cv_benchmark(df_cv: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> None:
    """Plot 5-Fold Stratified CV comparison across candidate algorithms."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

    df_sorted = df_cv.sort_values("CV_ROC_AUC", ascending=True)
    axes[0].barh(
        df_sorted["Model"],
        df_sorted["CV_ROC_AUC"],
        xerr=df_sorted["CV_ROC_AUC_STD"],
        color="#2a9d8f",
        edgecolor="#264653",
        capsize=4,
    )
    axes[0].set_title("Perbandingan 5-Fold CV ROC-AUC", fontweight="bold")
    axes[0].set_xlabel("ROC-AUC Score")
    axes[0].set_xlim(max(0.5, df_sorted["CV_ROC_AUC"].min() - 0.05), 1.0)
    for i, val in enumerate(df_sorted["CV_ROC_AUC"]):
        axes[0].text(val + 0.005, i, f"{val:.4f}", va="center", fontsize=9, fontweight="bold")

    df_pr = df_cv.sort_values("CV_PR_AUC", ascending=True)
    axes[1].barh(
        df_pr["Model"],
        df_pr["CV_PR_AUC"],
        xerr=df_pr["CV_PR_AUC_STD"],
        color="#457b9d",
        edgecolor="#1d3557",
        capsize=4,
    )
    axes[1].set_title("Perbandingan 5-Fold CV PR-AUC (Average Precision)", fontweight="bold")
    axes[1].set_xlabel("PR-AUC Score")
    axes[1].set_xlim(max(0.4, df_pr["CV_PR_AUC"].min() - 0.06), 1.0)
    for i, val in enumerate(df_pr["CV_PR_AUC"]):
        axes[1].text(val + 0.006, i, f"{val:.4f}", va="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_dir / "fig3_cv_model_benchmark.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_test_diagnostics(
    y_test: np.ndarray,
    y_prob_cal: np.ndarray,
    y_prob_uncal: np.ndarray,
    optimal_threshold: float,
    out_dir: Path = FIGURES_DIR,
) -> None:
    """Plot ROC curve, PR curve, Reliability/Calibration curve, and Confusion Matrix."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10.5), dpi=300)

    RocCurveDisplay.from_predictions(
        y_test, y_prob_cal, ax=axes[0, 0], name="Model Terkalibrasi", color="#2a9d8f"
    )
    axes[0, 0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0, 0].set_title("Kurva ROC (Data Uji)", fontweight="bold")

    PrecisionRecallDisplay.from_predictions(
        y_test, y_prob_cal, ax=axes[0, 1], name="Model Terkalibrasi", color="#457b9d"
    )
    axes[0, 1].set_title("Kurva Precision-Recall (Data Uji)", fontweight="bold")

    prob_true_u, prob_pred_u = calibration_curve(y_test, y_prob_uncal, n_bins=10)
    prob_true_c, prob_pred_c = calibration_curve(y_test, y_prob_cal, n_bins=10)
    axes[1, 0].plot(prob_pred_u, prob_true_u, "s--", label="Sebelum Kalibrasi", color="#e76f51")
    axes[1, 0].plot(prob_pred_c, prob_true_c, "o-", label="Setelah Kalibrasi (Isotonic)", color="#2a9d8f")
    axes[1, 0].plot([0, 1], [0, 1], "k:", label="Kalibrasi Sempurna")
    axes[1, 0].set_title("Kurva Kalibrasi Probabilitas (Reliability Diagram)", fontweight="bold")
    axes[1, 0].set_xlabel("Rata-rata Probabilitas Prediksi")
    axes[1, 0].set_ylabel("Proporsi Gagal Bayar Aktual")
    axes[1, 0].legend()

    y_pred_opt = (y_prob_cal >= optimal_threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred_opt)
    ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["Lancar (0)", "Gagal Bayar (1)"]
    ).plot(ax=axes[1, 1], cmap="Blues", colorbar=False)
    axes[1, 1].set_title(
        f"Confusion Matrix Uji (Threshold = {optimal_threshold:.2f})", fontweight="bold"
    )

    plt.tight_layout()
    plt.savefig(out_dir / "fig4_test_diagnostics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_threshold_cost_curve(threshold_info: Dict[str, Any], out_dir: Path = FIGURES_DIR) -> None:
    """Plot Expected Business Cost and F1-Score across probability thresholds."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df_t = pd.DataFrame(threshold_info["threshold_curve"])
    best_cost = threshold_info["best_cost_threshold"]
    best_f1 = threshold_info["best_f1_threshold"]

    fig, ax1 = plt.subplots(figsize=(10, 5), dpi=300)
    ax1.plot(df_t["threshold"], df_t["expected_cost"], color="#e76f51", linewidth=2.2, label="Total Biaya Risiko (FN×5 + FP×1)")
    ax1.axvline(best_cost["threshold"], color="#e76f51", linestyle="--", alpha=0.8, label=f"Threshold Optimal Biaya = {best_cost['threshold']:.2f}")
    ax1.set_xlabel("Ambang Batas Probabilitas (Decision Threshold)")
    ax1.set_ylabel("Total Biaya Risiko Bisnis (Unit Relatif)", color="#e76f51")

    ax2 = ax1.twinx()
    ax2.plot(df_t["threshold"], df_t["f1"], color="#2a9d8f", linewidth=2.2, label="F1-Score")
    ax2.axvline(best_f1["threshold"], color="#2a9d8f", linestyle=":", alpha=0.8, label=f"Threshold Optimal F1 = {best_f1['threshold']:.2f}")
    ax2.set_ylabel("F1-Score", color="#2a9d8f")

    plt.title("Optimasi Decision Threshold Berbasis Biaya Bisnis & F1-Score", fontweight="bold")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    plt.tight_layout()
    plt.savefig(out_dir / "fig5_threshold_cost_optimization.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance_summary(
    feature_importance_df: pd.DataFrame,
    out_dir: Path = FIGURES_DIR,
) -> None:
    """Plot top global feature importances."""
    out_dir.mkdir(parents=True, exist_ok=True)
    top_df = feature_importance_df.head(12).sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)
    ax.barh(top_df["feature"], top_df["importance"], color="#264653")
    ax.set_title("12 Fitur Paling Berpengaruh pada Model Credit Risk", fontweight="bold")
    ax.set_xlabel("Mean Absolute Importance / SHAP Impact")
    plt.tight_layout()
    plt.savefig(out_dir / "fig6_feature_importance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_ablation_study(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    preferred_model: str,
) -> Dict[str, Any]:
    """
    Compare full underwriting features vs pre-underwriting features
    (without lender-assigned `loan_grade` and `loan_int_rate`).
    """
    pre_cols = PRE_UNDERWRITING_NUMERIC_COLS + PRE_UNDERWRITING_CATEGORICAL_COLS
    res_pre = tune_and_calibrate_best_model(
        X_train[pre_cols],
        y_train,
        PRE_UNDERWRITING_NUMERIC_COLS,
        PRE_UNDERWRITING_CATEGORICAL_COLS,
        preferred_model=preferred_model,
    )
    y_prob_pre = res_pre["calibrated_model"].predict_proba(X_test[pre_cols])[:, 1]
    metrics_pre = compute_classification_metrics(y_test, y_prob_pre, threshold=0.50)
    return {
        "scenario": "Pre-Underwriting (Tanpa loan_grade & loan_int_rate)",
        "model_name": res_pre["model_name"],
        "cv_roc_auc": round(res_pre["best_cv_roc_auc"], 4),
        "test_metrics_at_050": metrics_pre,
    }
