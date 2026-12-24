"""Centralized configuration, domain mappings, and business parameters."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "credit_risk_dataset.csv"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "credit_risk_pipeline.joblib"
METRICS_PATH = MODEL_DIR / "model_metrics.json"
REPORT_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORT_DIR / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

KAGGLE_DATASET_REF = "laotse/credit-risk-dataset"
KAGGLE_NOTEBOOK_REF = "afrizalilzamunadhif/uas-ml-credit-risk-scoring"
TARGET_COL = "loan_status"

# Currency settings for Indonesian layperson prototype
DEFAULT_USD_TO_IDR = 16_000

# Raw input schema
RAW_NUMERIC_COLS = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]

RAW_CATEGORICAL_COLS = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file",
]

RAW_FEATURE_COLS = RAW_NUMERIC_COLS + RAW_CATEGORICAL_COLS

# Domain-engineered numeric columns added by add_engineered_features()
ENGINEERED_NUMERIC_COLS = [
    "loan_to_income_calc",
    "emp_stability_ratio",
    "interest_burden_ratio",
    "cred_hist_to_age_ratio",
]

ALL_NUMERIC_COLS = RAW_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS
ALL_FEATURE_COLS = ALL_NUMERIC_COLS + RAW_CATEGORICAL_COLS

# Pre-underwriting ablation feature set (excluding lender-assigned grade & rate)
PRE_UNDERWRITING_NUMERIC_COLS = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_percent_income",
    "cb_person_cred_hist_length",
    "loan_to_income_calc",
    "emp_stability_ratio",
    "cred_hist_to_age_ratio",
]
PRE_UNDERWRITING_CATEGORICAL_COLS = [
    "person_home_ownership",
    "loan_intent",
    "cb_person_default_on_file",
]

# Business Cost Matrix assumptions (relative cost units per loan decision):
# - False Negative (approving a defaulting loan): ~5.0x loss relative to
#   False Positive (missing net interest margin of a good loan = 1.0x)
COST_FALSE_NEGATIVE = 5.0
COST_FALSE_POSITIVE = 1.0

# Plain-language Indonesian labels for UI & Explainability
HOME_OWNERSHIP_LABELS = {
    "RENT": "Menyewa / Kontrak (RENT)",
    "MORTGAGE": "KPR / Cicilan Rumah (MORTGAGE)",
    "OWN": "Milik Sendiri (OWN)",
    "OTHER": "Lainnya (OTHER)",
}

LOAN_INTENT_LABELS = {
    "PERSONAL": "Kebutuhan Pribadi (PERSONAL)",
    "EDUCATION": "Pendidikan (EDUCATION)",
    "MEDICAL": "Kesehatan / Medis (MEDICAL)",
    "VENTURE": "Modal Usaha / Bisnis (VENTURE)",
    "HOMEIMPROVEMENT": "Renovasi Rumah (HOMEIMPROVEMENT)",
    "DEBTCONSOLIDATION": "Pelunasan / Konsolidasi Utang (DEBTCONSOLIDATION)",
}

LOAN_GRADE_LABELS = {
    "A": "Grade A — Risiko Sangat Rendah",
    "B": "Grade B — Risiko Rendah",
    "C": "Grade C — Risiko Menengah",
    "D": "Grade D — Risiko Menengah-Tinggi",
    "E": "Grade E — Risiko Tinggi",
    "F": "Grade F — Risiko Sangat Tinggi",
    "G": "Grade G — Risiko Ekstrem",
}

DEFAULT_ON_FILE_LABELS = {
    "N": "Tidak Pernah Gagal Bayar (N)",
    "Y": "Pernah Gagal Bayar Tercatat (Y)",
}

FEATURE_FRIENDLY_NAMES = {
    "person_age": "Usia Pemohon",
    "person_income": "Pendapatan Tahunan",
    "person_home_ownership": "Status Kepemilikan Rumah",
    "person_emp_length": "Lama Bekerja (Tahun)",
    "loan_intent": "Tujuan Pinjaman",
    "loan_grade": "Peringkat Kredit (Loan Grade)",
    "loan_amnt": "Jumlah Pinjaman",
    "loan_int_rate": "Suku Bunga Pinjaman (%)",
    "loan_percent_income": "Rasio Pinjaman terhadap Pendapatan",
    "cb_person_default_on_file": "Riwayat Gagal Bayar Sebelumnya",
    "cb_person_cred_hist_length": "Lama Riwayat Kredit (Tahun)",
    "loan_to_income_calc": "Rasio Aktual Pinjaman / Pendapatan",
    "emp_stability_ratio": "Rasio Stabilitas Masa Kerja terhadap Usia Dewasa",
    "interest_burden_ratio": "Beban Bunga Tahunan terhadap Pendapatan",
    "cred_hist_to_age_ratio": "Proporsi Pengalaman Kredit terhadap Usia",
}

AUTHOR_INFO = {
    "name": "Afrizal Ilza Munadhif",
    "nim": "231240001420",
    "course": "Machine Learning",
    "university": "UNISNU Jepara",
}
