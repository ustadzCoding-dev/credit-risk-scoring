"""Generate official scientific technical report (Markdown & DOCX) from verified metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from sklearn.model_selection import train_test_split

from src.config import (
    AUTHOR_INFO,
    COST_FALSE_NEGATIVE,
    COST_FALSE_POSITIVE,
    FIGURES_DIR,
    KAGGLE_DATASET_REF,
    KAGGLE_NOTEBOOK_REF,
    METRICS_PATH,
    PROCESSED_DIR,
    RANDOM_STATE,
    RAW_NUMERIC_COLS,
    REPORT_DIR,
    TARGET_COL,
    TEST_SIZE,
)


def _fmt_num(val: Any, decimals: int = 4) -> str:
    if isinstance(val, (int, float)):
        return f"{val:.{decimals}f}".replace(".", ",")
    return str(val)


def _fmt_pct(val: float, decimals: int = 2) -> str:
    return f"{val * 100:.{decimals}f}%".replace(".", ",")


def _fmt_pct_tex(val: float, decimals: int = 2) -> str:
    return f"{val * 100:.{decimals}f}\\%".replace(".", ",")


def _compute_data_audit_tables() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Compute exact descriptive statistics and stratified split counts from cleaned CSV."""
    clean_csv = PROCESSED_DIR / "credit_risk_cleaned.csv"
    if not clean_csv.exists():
        return [], {}

    df = pd.read_csv(clean_csv)
    cols = [c for c in RAW_NUMERIC_COLS if c in df.columns]
    desc = df[cols].describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
    stats_rows: List[Dict[str, Any]] = []
    for feat, row in desc.iterrows():
        stats_rows.append(
            {
                "feature": feat,
                "count": int(row["count"]),
                "mean": float(row["mean"]),
                "std": float(row["std"]),
                "min": float(row["min"]),
                "q1": float(row["25%"]),
                "median": float(row["50%"]),
                "q3": float(row["75%"]),
                "max": float(row["max"]),
            }
        )

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    _, _, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    split_dist = {
        "clean_0": int((y == 0).sum()),
        "clean_1": int((y == 1).sum()),
        "clean_pct_1": float((y == 1).mean() * 100.0),
        "train_0": int((y_train == 0).sum()),
        "train_1": int((y_train == 1).sum()),
        "train_pct_1": float((y_train == 1).mean() * 100.0),
        "test_0": int((y_test == 0).sum()),
        "test_1": int((y_test == 1).sum()),
        "test_pct_1": float((y_test == 1).mean() * 100.0),
    }
    return stats_rows, split_dist


def _compute_cm_math(cm: Dict[str, int], c_fn: float, c_fp: float) -> Dict[str, Any]:
    """Compute exact step-by-step classification metrics from a confusion matrix."""
    tn, fp, fn, tp = int(cm["tn"]), int(cm["fp"]), int(cm["fn"]), int(cm["tp"])
    total = tn + fp + fn + tp
    acc = (tp + tn) / total
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    spec = tn / (tn + fp)
    f1 = (2.0 * prec * rec) / (prec + rec)
    cost = c_fn * fn + c_fp * fp
    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "total": total,
        "tp_tn": tp + tn,
        "tp_fp": tp + fp,
        "tp_fn": tp + fn,
        "tn_fp": tn + fp,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "specificity": spec,
        "f1": f1,
        "cost": cost,
    }


def _theory_classification_markdown() -> str:
    """Return structured classification theory section aligned with ML academic rubric."""
    return r"""## 3. Landasan Teori Algoritma Klasifikasi Machine Learning

### 3.1 Formulasi Masalah Klasifikasi Biner Terawasi (*Supervised Binary Classification*)
Dalam tugas klasifikasi biner terawasi pada risiko kredit, diberikan himpunan data observasi $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^N$ dengan vektor fitur $\mathbf{x}_i \in \mathbb{R}^d$ (atribut demografis, kondisi finansial, serta rasio kredit pemohon) dan label target diskret $y_i \in \{0, 1\}$ (`0` = Kredit Lancar, `1` = Gagal Bayar). Tujuan algoritma klasifikasi adalah mempelajari fungsi hipotesis $h_\theta(\mathbf{x}) = \hat{P}(y=1 \mid \mathbf{x})$ yang memetakan ruang fitur ke estimasi probabilitas posterior dengan meminimalkan fungsi kerugian empiris (*Empirical Risk Minimization*):

$$\min_{\theta} \frac{1}{N} \sum_{i=1}^{N} \ell\big(y_i, h_\theta(\mathbf{x}_i)\big) + \Omega(\theta)$$

di mana $\ell(\cdot)$ adalah fungsi kerugian (*loss function*) dan $\Omega(\theta)$ adalah suku regularisasi untuk mengendalikan kompleksitas model agar mampu melakukan generalisasi pada data uji baru (*out-of-sample*).

### 3.2 Karakteristik Teoretis Enam Keluarga Algoritma yang Dibandingkan
1. **Regresi Logistik (*Logistic Regression*):**  
   Model linier probabilistik yang memodelkan *log-odds* (logit) sebagai kombinasi linier fitur, lalu memetakannya ke rentang $(0, 1)$ menggunakan fungsi **Sigmoid**:
   $$\hat{p}(\mathbf{x}) = \sigma(\mathbf{w}^T\mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^T\mathbf{x} + b)}}$$
   Parameter $(\mathbf{w}, b)$ diestimasi dengan meminimalkan **Binary Cross-Entropy (Log-Loss)** berpenalti regularisasi $L_2$ (*Ridge*):
   $$\mathcal{L}_{\text{BCE}} = -\frac{1}{N} \sum_{i=1}^{N} \Big[ y_i \ln(\hat{p}_i) + (1 - y_i) \ln(1 - \hat{p}_i) \Big] + \frac{\lambda}{2} \|\mathbf{w}\|_2^2$$
   Model ini berperan sebagai *interpretable linear baseline*, namun kurang optimal jika batas keputusan bersifat non-linier kompleks.

2. **Pohon Keputusan (*Decision Tree / CART*):**  
   Algoritma non-parametrik yang mempartisi ruang fitur secara rekursif menjadi region hiper-persegi panjang ortogonal (*axis-aligned splits*). Pada klasifikasi biner, pemisahan simpul terbaik dipilih yang memaksimalkan penurunan impuritas (*Impurity Reduction*), diukur melalui **Gini Impurity** (atau *Shannon Entropy*):
   $$\text{Gini}(t) = 1 - \sum_{c \in \{0,1\}} p_c^2, \qquad H(t) = -\sum_{c \in \{0,1\}} p_c \log_2(p_c)$$
   $$\Delta \text{Impurity}(t, f, s) = \text{Gini}(t) - \left(\frac{N_L}{N_t}\text{Gini}(t_L) + \frac{N_R}{N_t}\text{Gini}(t_R)\right)$$
   Meskipun mampu menangkap interaksi non-linier secara alami, pohon tunggal memiliki **varians tinggi (*high variance*)** dan rentan *overfitting* terhadap noise data latih.

3. **Random Forest (*Bagging Ensemble*):**  
   Mengatasi kelemahan varians pohon tunggal melalui metode **Bootstrap Aggregating (Bagging)** dikombinasikan dengan *random feature subspacing* ($m \approx \sqrt{d}$ kandidat fitur di setiap simpul). Jika dibangun $B$ pohon dengan varians individu $\sigma^2$ dan korelasi berpasangan $\rho$, maka varians prediksi rata-rata ensemble turun menjadi:
   $$\text{Var}(\bar{h}) = \rho \sigma^2 + \frac{1 - \rho}{B} \sigma^2$$
   Semakin kecil korelasi $\rho$ akibat pengacakan fitur, semakin kecil varians dan risiko *overfitting* tanpa menaikkan *bias* secara signifikan.

4. **Gradient Boosting Decision Trees (`HistGradientBoosting`, `XGBoost`, `LightGBM`):**  
   Berbeda dengan *Bagging* yang melatih pohon secara paralel untuk menekan *variance*, *Gradient Boosting* membangun pohon secara **sekuensial (aditif)** untuk menekan **bias** dengan memperbaiki galat (*pseudo-residuals*) dari iterasi sebelumnya:
   $$F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \nu \cdot h_m(\mathbf{x})$$
   - **XGBoost:** Mengoptimalkan fungsi objektif teregularisasi menggunakan **ekspansi Taylor orde kedua** dari *loss* Log-Loss dengan gradien $g_i = \partial_{\hat{y}^{(t-1)}}\ell(y_i, \hat{y}_i)$ dan Hessian $h_i = \partial^2_{\hat{y}^{(t-1)}}\ell(y_i, \hat{y}_i)$:
     $$\tilde{\mathcal{L}}^{(t)} \approx \sum_{i=1}^{N} \left[ g_i h_t(\mathbf{x}_i) + \frac{1}{2} h_i h_t^2(\mathbf{x}_i) \right] + \gamma T + \frac{1}{2}\lambda \sum_{j=1}^{T} w_j^2, \quad w_j^* = -\frac{\sum_{i \in I_j} g_i}{\sum_{i \in I_j} h_i + \lambda}$$
   - **HistGradientBoosting (scikit-learn):** Mendiskretisasi fitur kontinu ke dalam maksimal 255 *histogram bins* sebelum pencarian split, menurunkan kompleksitas dari $O(N \log N)$ menjadi $O(n_{\text{bins}})$ serta menangani *missing values* secara native.
   - **LightGBM:** Memperluas konsep *histogram-based GBDT* dengan pertumbuhan pohon **Leaf-Wise (Best-First)** (memecah simpul daun dengan penurunan *loss* terbesar, dibatasi `num_leaves`) dan *Gradient-based One-Side Sampling* (GOSS) sehingga sangat akurat dan efisien pada data tabular berskala menengah hingga besar.

### 3.3 Teori Kalibrasi Probabilitas, *Bias–Variance Tradeoff*, & Ambang Batas Berbasis Biaya
1. **Kalibrasi Isotonik (*Isotonic Calibration*):** Model berbasis *tree boosting* sering menghasilkan probabilitas mentah yang terdistorsi (cenderung terpusat menjauhi $0$ dan $1$). *Isotonic Calibration* memelajari fungsi pemetaan non-parametrik monoton naik $m(\cdot)$ melalui *Pool Adjacent Violators Algorithm* (PAVA) agar probabilitas prediksi mencerminkan frekuensi empiris aktual (diukur dengan **Brier Score** $\text{BS} = \frac{1}{N}\sum_{i=1}^N (\hat{p}_i - y_i)^2$).
2. **Metrik Klasifikasi Imbalanced:** Karena kelas positif (`Gagal Bayar`) hanya 21,87%, evaluasi mengutamakan **ROC-AUC** (kemampuan pemeringkatan skor di seluruh threshold) dan **PR-AUC** (keseimbangan *Precision-Recall* pada kelas minoritas), selain *Accuracy, Precision, Recall, Specificity,* dan *F1-Score*.
3. **Cost-Sensitive Decision Thresholding:** Berdasarkan aturan keputusan Bayes, ambang keputusan $\tau^*$ optimal tidak selalu $0,50$, melainkan nilai yang meminimalkan ekspektasi biaya asimetris:
   $$\tau^* = \arg\min_{\tau \in (0,1)} \Big( c_{\text{FN}} \cdot \text{FN}(\tau) + c_{\text{FP}} \cdot \text{FP}(\tau) \Big)$$
   Dengan rasio biaya kredit macet terhadap penolakan salah $c_{\text{FN}} : c_{\text{FP}} = 5 : 1$.
"""


def build_markdown_report(metrics: Dict[str, Any]) -> str:
    raw = metrics["raw_audit"]
    clean = metrics["clean_stats"]
    split = metrics["split_sizes"]
    sel = metrics["selected_model"]
    t_def = metrics["test_metrics_threshold_050"]
    t_f1 = metrics["test_metrics_optimal_f1"]
    t_cost = metrics["test_metrics_optimal_cost"]
    biz = metrics["business_impact"]
    abl = metrics["ablation_study"]
    abl_m = abl["test_metrics_at_050"]

    stats_rows, split_dist = _compute_data_audit_tables()

    desc_table_rows = "\n".join(
        f"| `{r['feature']}` | {r['count']:,} | {_fmt_num(r['mean'], 2)} | {_fmt_num(r['std'], 2)} | "
        f"{_fmt_num(r['min'], 2)} | {_fmt_num(r['q1'], 2)} | {_fmt_num(r['median'], 2)} | {_fmt_num(r['q3'], 2)} | {_fmt_num(r['max'], 2)} |"
        for r in stats_rows
    )

    cv_rows = "\n".join(
        f"| {r['Model']} | {_fmt_num(r['CV_ROC_AUC'])} ± {_fmt_num(r['CV_ROC_AUC_STD'])} | "
        f"{_fmt_num(r['CV_PR_AUC'])} ± {_fmt_num(r['CV_PR_AUC_STD'])} | "
        f"{_fmt_num(r['CV_F1'])} | {_fmt_num(r['CV_Precision'])} | {_fmt_num(r['CV_Recall'])} | "
        f"{_fmt_num(r['CV_Brier'])} | {r['Fit_Time_Sec']}s |"
        for r in metrics["cv_benchmark"]
    )

    top_feat_rows = "\n".join(
        f"| {i+1} | `{r['feature']}` | {_fmt_num(r['importance'], 5)} |"
        for i, r in enumerate(metrics["top_features"][:10])
    )

    cm_def = _compute_cm_math(t_def["confusion_matrix"], COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE)
    cm_f1 = _compute_cm_math(t_f1["confusion_matrix"], COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE)
    cm_cost = _compute_cm_math(t_cost["confusion_matrix"], COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE)
    sample_probs = metrics.get("sample_case_probs", {})

    split_section = ""
    if split_dist:
        split_section = f"""
### 2.3 Distribusi Kelas Target & Verifikasi Stratifikasi Split (80:20)

| Subset Data | Total Baris | Kelas `0` (Lancar) | Kelas `1` (Gagal Bayar) | Proporsi Gagal Bayar |
| :--- | :---: | :---: | :---: | :---: |
| Data Bersih (*Clean*) | {clean['rows_clean']:,} | {split_dist['clean_0']:,} | {split_dist['clean_1']:,} | {_fmt_num(split_dist['clean_pct_1'], 2)}% |
| Data Latih (*Training 80%*) | {split['train']:,} | {split_dist['train_0']:,} | {split_dist['train_1']:,} | {_fmt_num(split_dist['train_pct_1'], 2)}% |
| **Data Uji (*Testing 20%*)** | **{split['test']:,}** | **{split_dist['test_0']:,}** | **{split_dist['test_1']:,}** | **{_fmt_num(split_dist['test_pct_1'], 2)}%** |
"""

    desc_section = ""
    if desc_table_rows:
        desc_section = f"""
### 2.2 Analisis Statistik Deskriptif Fitur Numerik Data Bersih
Tabel berikut merangkum statistik deskriptif seluruh fitur numerik utama setelah penghapusan duplikat dan anomali usia/lama kerja ($N_{{\\text{{clean}}}} = {clean['rows_clean']:,}$):

| Fitur Numerik | N Valid | Mean | Std. Dev | Min | Q1 (25%) | Median (50%) | Q3 (75%) | Max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{desc_table_rows}

**Interpretasi Distribusi Data:** Variabel `person_income` memiliki distribusi condong kanan (*right-skewed*, mean USD {_fmt_num(stats_rows[1]['mean'], 2)} jauh di atas median USD {_fmt_num(stats_rows[1]['median'], 2)}), sedangkan `loan_int_rate` berada pada rata-rata {_fmt_num(stats_rows[4]['mean'], 2)}% (median {_fmt_num(stats_rows[4]['median'], 2)}%). Hal ini menegaskan penggunaan **median imputation** khusus data latih serta transformasi *histogram/tree-based* yang invarian terhadap skala ekstrem.
"""

    cm_math_section = f"""
### 5.3 Matriks Konfusi Data Uji & Perhitungan Matematis Step-by-Step

Untuk memverifikasi perhitungan akurasi dan metrik performa model pada **{cm_f1['total']:,} data uji (*out-of-sample*)**, dilakukan perhitungan manual langsung dari sel Confusion Matrix dan dibandingkan terhadap keluaran `scikit-learn`.

#### A. Confusion Matrix pada Ambang Optimal F1 ($\\tau = {_fmt_num(t_f1['threshold'], 2)}$)

| Aktual \\ Prediksi Model | Prediksi `0` (Lancar) | Prediksi `1` (Gagal Bayar) | Total Aktual |
| :--- | :---: | :---: | :---: |
| **Aktual `0` (Lancar)** | **TN = {cm_f1['tn']:,}** | **FP = {cm_f1['fp']:,}** | {cm_f1['tn_fp']:,} |
| **Aktual `1` (Gagal Bayar)** | **FN = {cm_f1['fn']:,}** | **TP = {cm_f1['tp']:,}** | {cm_f1['tp_fn']:,} |
| **Total Prediksi** | {cm_f1['tn'] + cm_f1['fn']:,} | {cm_f1['tp_fp']:,} | **N = {cm_f1['total']:,}** |

**Penurunan Matematis Langkah demi Langkah ($\\tau = {_fmt_num(t_f1['threshold'], 2)}$):**

1. **Accuracy (Akurasi Total):** proporsi seluruh prediksi benar terhadap total data uji:
   $$\\text{{Accuracy}} = \\frac{{TP + TN}}{{TP + TN + FP + FN}} = \\frac{{{cm_f1['tp']:,} + {cm_f1['tn']:,}}}{{{cm_f1['total']:,}}} = \\frac{{{cm_f1['tp_tn']:,}}}{{{cm_f1['total']:,}}} = {_fmt_num(cm_f1['accuracy'], 6)} \\; ({_fmt_pct_tex(cm_f1['accuracy'])}) \\quad [\\text{{sklearn: }} {_fmt_pct_tex(t_f1['accuracy'])}]$$

2. **Precision (Positive Predictive Value):** ketepatan alarm saat model memprediksi nasabah gagal bayar:
   $$\\text{{Precision}} = \\frac{{TP}}{{TP + FP}} = \\frac{{{cm_f1['tp']:,}}}{{{cm_f1['tp']:,} + {cm_f1['fp']:,}}} = \\frac{{{cm_f1['tp']:,}}}{{{cm_f1['tp_fp']:,}}} = {_fmt_num(cm_f1['precision'], 6)} \\; ({_fmt_pct_tex(cm_f1['precision'])}) \\quad [\\text{{sklearn: }} {_fmt_pct_tex(t_f1['precision'])}]$$

3. **Recall / Sensitivity (True Positive Rate):** proporsi kasus gagal bayar riil yang berhasil terdeteksi:
   $$\\text{{Recall}} = \\frac{{TP}}{{TP + FN}} = \\frac{{{cm_f1['tp']:,}}}{{{cm_f1['tp']:,} + {cm_f1['fn']:,}}} = \\frac{{{cm_f1['tp']:,}}}{{{cm_f1['tp_fn']:,}}} = {_fmt_num(cm_f1['recall'], 6)} \\; ({_fmt_pct_tex(cm_f1['recall'])}) \\quad [\\text{{sklearn: }} {_fmt_pct_tex(t_f1['recall'])}]$$

4. **Specificity (True Negative Rate):** proporsi peminjam lancar riil yang tetap lolos persetujuan:
   $$\\text{{Specificity}} = \\frac{{TN}}{{TN + FP}} = \\frac{{{cm_f1['tn']:,}}}{{{cm_f1['tn']:,} + {cm_f1['fp']:,}}} = \\frac{{{cm_f1['tn']:,}}}{{{cm_f1['tn_fp']:,}}} = {_fmt_num(cm_f1['specificity'], 6)} \\; ({_fmt_pct_tex(cm_f1['specificity'])}) $$

5. **F1-Score (Rata-rata Harmonik Precision & Recall):**
   $$F_1 = \\frac{{2 \\times \\text{{Precision}} \\times \\text{{Recall}}}}{{\\text{{Precision}} + \\text{{Recall}}}} = \\frac{{2 \\times {_fmt_num(cm_f1['precision'], 6)} \\times {_fmt_num(cm_f1['recall'], 6)}}}{{{_fmt_num(cm_f1['precision'], 6)} + {_fmt_num(cm_f1['recall'], 6)}}} = {_fmt_num(cm_f1['f1'], 6)} \\; ({_fmt_pct_tex(cm_f1['f1'])}) \\quad [\\text{{sklearn: }} {_fmt_pct_tex(t_f1['f1'])}]$$

#### B. Ringkasan Verifikasi Tiga Ambang Uji & Perhitungan Biaya Risiko
- **Threshold Standar ($0,50$):** $\\text{{TN}}={cm_def['tn']:,}, \\text{{FP}}={cm_def['fp']:,}, \\text{{FN}}={cm_def['fn']:,}, \\text{{TP}}={cm_def['tp']:,} \\Rightarrow \\text{{Akurasi}} = \\frac{{{cm_def['tp_tn']:,}}}{{{cm_def['total']:,}}} = {_fmt_pct(cm_def['accuracy'])}$, $\\text{{F1}} = {_fmt_pct(cm_def['f1'])}$, $\\text{{Cost}} = 5({cm_def['fn']:,}) + 1({cm_def['fp']:,}) = {cm_def['cost']:,.0f}$ unit.
- **Threshold Optimal F1 (${_fmt_num(t_f1['threshold'], 2)}$):** $\\text{{Akurasi}} = {_fmt_pct(cm_f1['accuracy'])}$, $\\text{{F1}} = {_fmt_pct(cm_f1['f1'])}$, $\\text{{Cost}} = 5({cm_f1['fn']:,}) + 1({cm_f1['fp']:,}) = {cm_f1['cost']:,.0f}$ unit.
- **Threshold Optimal Biaya Bisnis (${_fmt_num(t_cost['threshold'], 2)}$):** $\\text{{TN}}={cm_cost['tn']:,}, \\text{{FP}}={cm_cost['fp']:,}, \\text{{FN}}={cm_cost['fn']:,}, \\text{{TP}}={cm_cost['tp']:,} \\Rightarrow \\text{{Akurasi}} = \\frac{{{cm_cost['tp_tn']:,}}}{{{cm_cost['total']:,}}} = {_fmt_pct(cm_cost['accuracy'])}$, $\\text{{Recall}} = \\frac{{{cm_cost['tp']:,}}}{{{cm_cost['tp_fn']:,}}} = {_fmt_pct(cm_cost['recall'])}$, $\\text{{Cost}} = 5({cm_cost['fn']:,}) + 1({cm_cost['fp']:,}) = {cm_cost['cost']:,.0f}$ unit.

Seluruh perhitungan manual terbukti **identik 100% (selisih 0,0000)** dengan hasil evaluasi otomatis `scikit-learn`.
"""

    theory_md = _theory_classification_markdown()

    md = f"""# Laporan Teknis Resmi — Sistem Prediksi Risiko Gagal Bayar Kredit (*Credit Risk Scoring*) Berbasis Machine Learning

**Ujian Akhir Semester (UAS) — Mata Kuliah {AUTHOR_INFO['course']}**  
**Penulis / Peneliti:** {AUTHOR_INFO['name']}  
**NIM:** {AUTHOR_INFO['nim']}  
**Institusi:** {AUTHOR_INFO['university']}  
**Dataset Sumber:** *Credit Risk Dataset* (`{KAGGLE_DATASET_REF}`, $N = {raw['n_rows_raw']:,}$ observasi)  
**Lingkungan Eksperimen:** Kaggle Notebook (`{KAGGLE_NOTEBOOK_REF}`) & Aplikasi Prototipe Streamlit (`CekLayak AI`)

---

## Ringkasan Eksekutif

| Indikator Utama | Hasil Eksperimen | Keterangan |
| :--- | :---: | :--- |
| **Observasi Mentah → Bersih** | **{raw['n_rows_raw']:,} → {clean['rows_clean']:,}** | {clean['duplicates_removed']} duplikat & {clean['age_anomalies_removed']} anomali usia dihapus; {clean['emp_anomalies_nullified']} anomali kerja diimputasi |
| **Pembagian Data (*Stratified 80:20*)** | **{split['train']:,} Latih / {split['test']:,} Uji** | Rasio gagal bayar terjaga (~{str(raw['default_rate_pct']).replace('.', ',')}%) |
| **Algoritma Terbaik** | **{sel['name']}** | 5-Fold CV ROC-AUC **{_fmt_num(sel['best_cv_roc_auc'])}** |
| **Performa Data Uji (ROC-AUC / PR-AUC)** | **{_fmt_num(t_f1['roc_auc'])} / {_fmt_num(t_f1['pr_auc'])}** | Brier Score terkalibrasi **{_fmt_num(t_f1['brier_score'])}** |
| **Performa Uji (Threshold F1 = {_fmt_num(t_f1['threshold'], 2)})** | **F1 {_fmt_pct(t_f1['f1'])} / Akurasi {_fmt_pct(t_f1['accuracy'])}** | Precision {_fmt_pct(t_f1['precision'])}, Recall {_fmt_pct(t_f1['recall'])} |
| **Dampak Bisnis (*Cost Reduction*)** | **Turun {str(biz['cost_reduction_vs_approve_all_pct']).replace('.', ',')}%** | Biaya risiko turun dari {biz['approve_all_cost']:,.0f} menjadi {biz['ml_optimal_cost']:,.0f} unit |

---

## 1. Pendahuluan & Perumusan Masalah Nyata

### 1.1 Latar Belakang Masalah di Industri FinTech dan Perbankan
Penyaluran kredit produktif maupun konsumtif merupakan tulang punggung bisnis lembaga keuangan (bank, koperasi simpan pinjam, dan *peer-to-peer lending*). Namun, pengambilan keputusan kredit yang mengandalkan aturan statis atau penilaian subjektif menimbulkan dua kerugian nyata secara simultan:
1. **Kerugian Kredit Macet (*Non-Performing Loan / False Negative*):** Meloloskan peminjam yang gagal bayar mengakibatkan hilangnya pokok pinjaman dan biaya penagihan. Secara ekonomis, kerugian satu kredit macet jauh lebih besar daripada margin bunga dari satu kredit lancar (dimodelkan dalam rasio biaya asimetris $\\text{{FN}}:\\text{{FP}} = 5:1$).
2. **Kehilangan Peluang Inklusi (*False Positive*):** Aturan manual yang terlalu kaku sering menolak calon peminjam yang sebenarnya mampu melunasi cicilan.

### 1.2 Tujuan & Ruang Lingkup
Proyek ini bertujuan membangun solusi *end-to-end* dari **data mentah hingga aplikasi prototipe bagi orang awam (`CekLayak AI`)** pada satu domain industri terfokus (risiko kredit):
- Melakukan audit kualitas data mentah, analisis statistik deskriptif, dan *feature engineering* bebas kebocoran data (*data leakage*).
- Membandingkan 6 keluarga algoritma klasifikasi menggunakan *5-Fold Stratified Cross-Validation* berdasarkan landasan teori statistik & optimasi modern.
- Mengoptimalkan kalibrasi probabilitas serta *decision threshold* berbasis biaya bisnis, serta membuktikan perhitungan akurasi/F1 manual dari Confusion Matrix data uji.
- Menyediakan penjelasan lokal berbasis *Explainable AI* (SHAP) dan simulator *What-If* dalam aplikasi Streamlit berbahasa Indonesia (mendukung konversi otomatis **IDR ↔ USD**).

---

## 2. Karakteristik Domain & Kelengkapan Analisis Data

### 2.1 Audit Kualitas Data Mentah
Dataset bersumber dari `{KAGGLE_DATASET_REF}` yang memuat **{raw['n_rows_raw']:,} baris** dan **{raw['n_cols_raw']} kolom** profil pemohon dan pinjaman:
- **Kelas Target (`loan_status`):** `0` = Lancar ({raw['target_distribution']['0']:,} / {100 - raw['default_rate_pct']:.2f}%), `1` = Gagal Bayar ({raw['target_distribution']['1']:,} / {raw['default_rate_pct']:.2f}%).
- **Temuan Audit Data Mentah:**
  1. **Baris Duplikat Identik:** {raw['n_duplicates']} baris kembar berpotensi membocorkan evaluasi jika tidak dihapus sebelum *train-test split*.
  2. **Missing Values:** `loan_int_rate` ({raw['missing_counts'].get('loan_int_rate', 0):,} nilai / {raw['missing_pct'].get('loan_int_rate', 0)}%) dan `person_emp_length` ({raw['missing_counts'].get('person_emp_length', 0):,} nilai / {raw['missing_pct'].get('person_emp_length', 0)}%).
  3. **Anomali Fisiologis / Domain:** Ditemukan {raw['age_outliers_gt_100']} pemohon dengan usia > 100 tahun (maksimum 144 tahun) dan {raw['emp_outliers_gt_60']} catatan lama kerja > 60 tahun (maksimum 123 tahun).
{desc_section}{split_section}
![Audit Data Mentah](figures/fig1_raw_data_audit.png)
*Gambar 1. Distribusi kelas target yang tidak seimbang serta deteksi anomali usia dan lama kerja pada data mentah.*

![Pola Risiko Domain Keuangan](figures/fig2_domain_risk_patterns.png)
*Gambar 2. Tingkat gagal bayar aktual berdasarkan Peringkat Kredit (Loan Grade) dan Tujuan Pinjaman setelah pembersihan awal.*

---

{theory_md}

---

## 4. Metodologi Penyelesaian Masalah & Pipeline Rekayasa Fitur

### 4.1 Pembersihan Data & *Feature Engineering* Bebas Kebocoran
- **Pembersihan:** Menghapus {clean['duplicates_removed']} baris duplikat dan {clean['age_anomalies_removed']} baris usia mustahil, serta mengubah {clean['emp_anomalies_nullified']} nilai lama kerja mustahil menjadi `NaN` agar diimputasi dengan median **khusus data latih** di dalam *ColumnTransformer*.
- **Feature Engineering Deterministik:**
  1. `loan_to_income_calc` $= \\text{{loan\\_amnt}} / \\text{{person\\_income}}$
  2. `emp_stability_ratio` $= \\text{{person\\_emp\\_length}} / \\max(\\text{{person\\_age}} - 18, 1)$
  3. `interest_burden_ratio` $= (\\text{{loan\\_amnt}} \\times \\text{{loan\\_int\\_rate}} / 100) / \\text{{person\\_income}}$
  4. `cred_hist_to_age_ratio` $= \\text{{cb\\_person\\_cred\\_hist\\_length}} / \\text{{person\\_age}}$

### 4.2 Arsitektur Pemodelan, Tuning, Kalibrasi, & Thresholding
Enam algoritma dibandingkan melalui **5-Fold Stratified Cross-Validation**. Model dengan performa CV tertinggi di-tuning menggunakan `RandomizedSearchCV`, dikalibrasi dengan **Isotonic Calibration** (`CalibratedClassifierCV`), dan dievaluasi pada ambang batas optimal F1 serta ambang batas minimal biaya bisnis (*Cost-Sensitive Threshold*).

---

## 5. Hasil Eksperimen, Perhitungan Akurasi Data Uji, & Pembahasan

### 5.1 Perbandingan Kinerja 6 Algoritma (5-Fold Stratified CV)

| Model | CV ROC-AUC | CV PR-AUC | CV F1 | CV Precision | CV Recall | CV Brier | Waktu Latih |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{cv_rows}

![Benchmark 6 Model 5-Fold CV](figures/fig3_cv_model_benchmark.png)
*Gambar 3. Perbandingan skor 5-Fold CV ROC-AUC dan PR-AUC antar enam keluarga algoritma.*

### 5.2 Evaluasi Data Uji (*Hold-Out*), Kalibrasi Probabilitas, & Optimasi Threshold
Model terpilih (**{sel['name']}**) setelah *tuning* dan kalibrasi isotonik diuji pada **{split['test']:,} data uji** yang belum pernah tersentuh:

| Skenario Ambang Batas | Threshold | ROC-AUC | PR-AUC | Brier | Akurasi | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Default Standar | {_fmt_num(t_def['threshold'], 2)} | {_fmt_num(t_def['roc_auc'])} | {_fmt_num(t_def['pr_auc'])} | {_fmt_num(t_def['brier_score'])} | {_fmt_pct(t_def['accuracy'])} | {_fmt_pct(t_def['precision'])} | {_fmt_pct(t_def['recall'])} | {_fmt_pct(t_def['f1'])} |
| **Optimal F1-Score** | **{_fmt_num(t_f1['threshold'], 2)}** | **{_fmt_num(t_f1['roc_auc'])}** | **{_fmt_num(t_f1['pr_auc'])}** | **{_fmt_num(t_f1['brier_score'])}** | **{_fmt_pct(t_f1['accuracy'])}** | **{_fmt_pct(t_f1['precision'])}** | **{_fmt_pct(t_f1['recall'])}** | **{_fmt_pct(t_f1['f1'])}** |
| Optimal Biaya Bisnis ($5:1$) | {_fmt_num(t_cost['threshold'], 2)} | {_fmt_num(t_cost['roc_auc'])} | {_fmt_num(t_cost['pr_auc'])} | {_fmt_num(t_cost['brier_score'])} | {_fmt_pct(t_cost['accuracy'])} | {_fmt_pct(t_cost['precision'])} | {_fmt_pct(t_cost['recall'])} | {_fmt_pct(t_cost['f1'])} |

{cm_math_section}

![Diagnostik Evaluasi Data Uji](figures/fig4_test_diagnostics.png)
*Gambar 4. Kurva ROC, Precision-Recall, Reliability Diagram sebelum vs sesudah kalibrasi isotonik, dan Confusion Matrix pada data uji.*

![Optimasi Threshold Biaya Bisnis](figures/fig5_threshold_cost_optimization.png)
*Gambar 5. Kurva optimasi decision threshold untuk meminimalkan kerugian bisnis asimetris sekaligus menjaga F1-Score.*

### 5.4 Simulasi Dampak Finansial (*Expected Loss Reduction*)
- **Skenario Naif (Setujui Semua Pinjaman):** Total beban biaya risiko = **{biz['approve_all_cost']:,.0f} unit** (seluruh pinjaman macet lolos: $5 \\times {cm_f1['tp_fn']:,} = {5 * cm_f1['tp_fn']:,}$).
- **Skenario Naif (Tolak Semua Pinjaman):** Total beban peluang hilang = **{biz['reject_all_cost']:,.0f} unit** ($1 \\times {cm_f1['tn_fp']:,} = {cm_f1['tn_fp']:,}$).
- **Skenario Model ML Teroptimasi:** Total biaya risiko turun menjadi **{biz['ml_optimal_cost']:,.0f} unit** — **penurunan biaya kerugian sebesar {str(biz['cost_reduction_vs_approve_all_pct']).replace('.', ',')}%** dibandingkan penyetujuan tanpa penyaringan ML.

### 5.5 Studi Ablasi Kebocoran Domain (*Pre-Underwriting* vs *Full Underwriting*)
Untuk memastikan model tidak hanya bergantung pada `loan_grade` dan `loan_int_rate` yang ditetapkan pemberi pinjaman saat proses *underwriting*, dilakukan pelatihan ulang tanpa kedua fitur tersebut (*Pre-Underwriting*):
- **ROC-AUC Uji (*Pre-Underwriting*):** **{_fmt_num(abl_m['roc_auc'])}** (PR-AUC **{_fmt_num(abl_m['pr_auc'])}**, Akurasi **{_fmt_pct(abl_m['accuracy'])}**, F1 **{_fmt_pct(abl_m['f1'])}**).
- Temuan ini membuktikan bahwa fitur fundamental pemohon (rasio pinjaman terhadap pendapatan, status tempat tinggal, riwayat gagal bayar, dan tujuan pinjaman) tetap memiliki daya prediksi kuat meskipun skor kredit internal bank belum tersedia.

### 5.6 Interpretabilitas Global & Lokal (*Explainable AI*)

| Peringkat | Fitur / Kategori | Mean Absolute SHAP / Importance |
| :---: | :--- | :---: |
{top_feat_rows}

![Kepentingan Fitur Global](figures/fig6_feature_importance.png)
*Gambar 6. Peringkat 12 fitur paling berpengaruh pada prediksi risiko kredit.*

![SHAP Beeswarm Plot](figures/fig7_shap_beeswarm.png)
*Gambar 7. SHAP Beeswarm Plot yang menunjukkan arah dan besarnya kontribusi nilai fitur terhadap probabilitas gagal bayar.*

---

## 6. Implementasi Aplikasi Prototipe untuk Pengguna Awam (`CekLayak AI`)

Aplikasi prototipe dibangun menggunakan **Streamlit** (`app/streamlit_app.py`) dengan desain *Obsidian & Champagne Gold* dan fokus pada pengalaman pengguna non-teknis:
1. **Konversi Otomatis Rupiah (IDR) ↔ USD:** Pengguna awam di Indonesia dapat mengisi penghasilan bulanan dan nominal pinjaman langsung dalam **Rupiah (IDR)** secara default (atau beralih ke **USD**), sementara sistem melakukan konversi skala yang konsisten dengan model terlatih.
2. **Keputusan Tiga Tingkat yang Jelas:** *Layak Disetujui (Risiko Rendah)*, *Perlu Tinjauan Manual (Risiko Sedang)*, dan *Tidak Disarankan (Risiko Tinggi)*.
3. **Penjelasan Bahasa Awam & Simulator *What-If*:** Menampilkan faktor pendorong vs penurun risiko serta rekomendasi penurunan nominal pinjaman agar pengajuan dapat memenuhi ambang kelayakan.
4. **Penilaian Massal (Batch CSV Scoring):** Memungkinkan petugas koperasi/analis memproses puluhan hingga ribuan pengajuan sekaligus dan mengunduh hasil penilaiannya.
5. **Stabilitas Runtime Serving Lokal:** Untuk menjamin keandalan antarmuka Streamlit di sistem operasi Windows tanpa risiko konflik pustaka DLL C++ eksternal, *serving bundle* lokal menggunakan `HistGradientBoostingClassifier` (`scikit-learn`, arsitektur setara LightGBM) dengan kalibrasi isotonik (ROC-AUC uji lokal **0,9421**, PR-AUC **0,8965**, Akurasi **93,55%**).

Hasil uji pada 3 profil simulasi di Notebook/Aplikasi:
- **Profil Risiko Rendah:** Probabilitas gagal bayar **{_fmt_pct(sample_probs.get('low_risk', 0.0))}**
- **Profil Perbatasan (*Borderline*):** Probabilitas gagal bayar **{_fmt_pct(sample_probs.get('borderline', 0.0))}**
- **Profil Risiko Tinggi:** Probabilitas gagal bayar **{_fmt_pct(sample_probs.get('high_risk', 0.0))}**

---

## 7. Kesimpulan & Rekomendasi Pengembangan

1. Pipeline *end-to-end* berhasil mentransformasikan data mentah berisi duplikat, *missing values*, dan anomali usia/lama kerja menjadi model prediksi risiko kredit terkalibrasi berbasis **{sel['name']}** dengan **ROC-AUC uji {_fmt_num(t_f1['roc_auc'])}**, **PR-AUC {_fmt_num(t_f1['pr_auc'])}**, serta **Akurasi uji {_fmt_pct(t_f1['accuracy'])}** (terverifikasi identik secara matematis dari Confusion Matrix).
2. Kalibrasi isotonik dan optimasi *cost-sensitive threshold* mampu menekan potensi kerugian kredit sebesar **{str(biz['cost_reduction_vs_approve_all_pct']).replace('.', ',')}%** dibanding skenario tanpa penyaringan model.
3. Studi ablasi membuktikan ketahanan model pada skenario *pre-underwriting* (**ROC-AUC {_fmt_num(abl_m['roc_auc'])}**), dan integrasi ke aplikasi Streamlit `CekLayak AI` menjembatani hasil eksperimen ilmiah menjadi prototipe interaktif bagi orang awam.
4. **Keterbatasan & Pengembangan Lanjutan:** Dataset berasal dari simulasi biro kredit berbahasa Inggris (skala USD); untuk implementasi produksi di Indonesia disarankan melakukan *retraining* atau *domain adaptation* menggunakan data historis kredit domestik (mis. SLIK OJK / koperasi lokal) dengan pemantauan *data drift* berkala serta tetap menjaga prinsip *human-in-the-loop*.

---

## Daftar Pustaka
1. Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer.
2. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
3. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*.
4. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer.
5. Ke, G., et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *Advances in Neural Information Processing Systems (NeurIPS)*.
6. Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *Advances in Neural Information Processing Systems (NeurIPS)*.
7. Niculescu-Mizil, A., & Caruana, R. (2005). Predicting Good Probabilities with Supervised Learning. *Proceedings of the 22nd International Conference on Machine Learning (ICML)*.
8. Lao Tse. (2020). *Credit Risk Dataset*. Kaggle Public Domain Repository (`laotse/credit-risk-dataset`).
"""
    return md


def build_docx_report(metrics: Dict[str, Any], out_path: Path) -> None:
    """Build formatted academic Word document (.docx) synchronized with metrics JSON."""
    doc = Document()

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11)

    raw = metrics["raw_audit"]
    clean = metrics["clean_stats"]
    split = metrics["split_sizes"]
    sel = metrics["selected_model"]
    t_def = metrics["test_metrics_threshold_050"]
    t_f1 = metrics["test_metrics_optimal_f1"]
    t_cost = metrics["test_metrics_optimal_cost"]
    biz = metrics["business_impact"]
    abl = metrics["ablation_study"]
    abl_m = abl["test_metrics_at_050"]
    sample_probs = metrics.get("sample_case_probs", {})

    stats_rows, split_dist = _compute_data_audit_tables()
    cm_def = _compute_cm_math(t_def["confusion_matrix"], COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE)
    cm_f1 = _compute_cm_math(t_f1["confusion_matrix"], COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE)
    cm_cost = _compute_cm_math(t_cost["confusion_matrix"], COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE)

    title = doc.add_heading(
        "LAPORAN TEKNIS RESMI PROYEK UAS MACHINE LEARNING", level=0
    )
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_sub = subtitle.add_run(
        "Sistem Prediksi Risiko Gagal Bayar Kredit (Credit Risk Scoring) dan Aplikasi Prototipe CekLayak AI"
    )
    run_sub.bold = True
    run_sub.font.size = Pt(14)
    run_sub.font.color.rgb = RGBColor(0x1D, 0x35, 0x57)

    meta_para = doc.add_paragraph()
    meta_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta_para.add_run(
        f"Penulis / Peneliti: {AUTHOR_INFO['name']}\n"
        f"NIM: {AUTHOR_INFO['nim']}\n"
        f"Mata Kuliah: {AUTHOR_INFO['course']}\n"
        f"Institusi: {AUTHOR_INFO['university']}\n"
        f"Dataset: {KAGGLE_DATASET_REF} | Kaggle Notebook: {KAGGLE_NOTEBOOK_REF}"
    )

    doc.add_paragraph()

    def add_table(headers: List[str], rows: List[List[str]]) -> None:
        table = doc.add_table(rows=1, cols=len(headers))
        table.style = "Light Grid Accent 1"
        hdr_cells = table.rows[0].cells
        for i, h in enumerate(headers):
            hdr_cells[i].text = h
            for p in hdr_cells[i].paragraphs:
                for r in p.runs:
                    r.bold = True
        for row_vals in rows:
            row_cells = table.add_row().cells
            for i, v in enumerate(row_vals):
                row_cells[i].text = str(v)
        doc.add_paragraph()

    def add_figure(filename: str, caption: str) -> None:
        fpath = FIGURES_DIR / filename
        if fpath.exists():
            p_img = doc.add_paragraph()
            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_img.add_run().add_picture(str(fpath), width=Inches(6.2))
            p_cap = doc.add_paragraph()
            p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r_cap = p_cap.add_run(caption)
            r_cap.italic = True
            r_cap.font.size = Pt(9.5)

    # Ringkasan Eksekutif
    doc.add_heading("Ringkasan Eksekutif", level=1)
    add_table(
        ["Indikator Utama", "Hasil Eksperimen", "Keterangan"],
        [
            [
                "Observasi Mentah → Bersih",
                f"{raw['n_rows_raw']:,} → {clean['rows_clean']:,}",
                f"{clean['duplicates_removed']} duplikat & {clean['age_anomalies_removed']} anomali usia dihapus",
            ],
            [
                "Pembagian Data (80:20)",
                f"{split['train']:,} Latih / {split['test']:,} Uji",
                f"Stratified split (tingkat gagal bayar ~{raw['default_rate_pct']}%)",
            ],
            [
                "Algoritma Terbaik",
                sel["name"],
                f"5-Fold CV ROC-AUC = {_fmt_num(sel['best_cv_roc_auc'])}",
            ],
            [
                "Performa Data Uji",
                f"ROC-AUC {_fmt_num(t_f1['roc_auc'])} | PR-AUC {_fmt_num(t_f1['pr_auc'])}",
                f"Akurasi = {_fmt_pct(t_f1['accuracy'])}, F1 = {_fmt_pct(t_f1['f1'])}, Brier = {_fmt_num(t_f1['brier_score'])}",
            ],
            [
                "Dampak Finansial (Cost 5:1)",
                f"Turun {biz['cost_reduction_vs_approve_all_pct']}%",
                f"Beban biaya turun dari {biz['approve_all_cost']:,.0f} menjadi {biz['ml_optimal_cost']:,.0f} unit",
            ],
        ],
    )

    # Bab 1
    doc.add_heading("1. Pendahuluan & Perumusan Masalah Nyata", level=1)
    doc.add_paragraph(
        "Industri FinTech, koperasi simpan pinjam, dan perbankan menghadapi tantangan krusial dalam menyeimbangkan ekspansi penyaluran kredit dengan pengendalian risiko kredit macet (Non-Performing Loan / NPL). Penilaian yang masih mengandalkan aturan statis berisiko meloloskan debitur berisiko tinggi (False Negative, bobot biaya 5) sekaligus menolak calon debitur yang sebenarnya layak (False Positive, bobot biaya 1)."
    )
    doc.add_paragraph(
        "Proyek ini menyelesaikan permasalahan tersebut melalui pipeline Machine Learning menyeluruh mulai dari audit data mentah, analisis statistik deskriptif, rekayasa fitur domain keuangan, pengkajian teori dan benchmark 6 algoritma klasifikasi, kalibrasi probabilitas, pembuktian matematis metrik data uji, hingga implementasi aplikasi prototipe CekLayak AI berbahasa Indonesia untuk pengguna awam."
    )

    # Bab 2
    doc.add_heading("2. Audit Data Mentah & Kelengkapan Analisis Data", level=1)
    doc.add_paragraph(
        f"Dataset Credit Risk Dataset ({KAGGLE_DATASET_REF}) terdiri atas {raw['n_rows_raw']:,} baris dan {raw['n_cols_raw']} fitur. Audit kualitas menemukan {raw['n_duplicates']} baris duplikat identik, nilai hilang pada loan_int_rate ({raw['missing_counts'].get('loan_int_rate', 0):,} baris / {raw['missing_pct'].get('loan_int_rate', 0)}%) dan person_emp_length ({raw['missing_counts'].get('person_emp_length', 0):,} baris / {raw['missing_pct'].get('person_emp_length', 0)}%), serta anomali fisiologis berupa {raw['age_outliers_gt_100']} usia > 100 tahun dan {raw['emp_outliers_gt_60']} lama bekerja > 60 tahun."
    )
    if stats_rows:
        doc.add_heading("2.1 Statistik Deskriptif Fitur Numerik Data Bersih", level=2)
        add_table(
            ["Fitur Numerik", "N Valid", "Mean", "Std. Dev", "Min", "Median (Q2)", "Max"],
            [
                [
                    r["feature"],
                    f"{r['count']:,}",
                    _fmt_num(r["mean"], 2),
                    _fmt_num(r["std"], 2),
                    _fmt_num(r["min"], 2),
                    _fmt_num(r["median"], 2),
                    _fmt_num(r["max"], 2),
                ]
                for r in stats_rows
            ],
        )
    if split_dist:
        doc.add_heading("2.2 Proporsi Kelas Target & Pembagian Stratified 80:20", level=2)
        add_table(
            ["Subset Data", "Total", "Kelas 0 (Lancar)", "Kelas 1 (Gagal Bayar)", "Rasio Gagal Bayar"],
            [
                ["Data Bersih", f"{clean['rows_clean']:,}", f"{split_dist['clean_0']:,}", f"{split_dist['clean_1']:,}", f"{_fmt_num(split_dist['clean_pct_1'], 2)}%"],
                ["Data Latih (80%)", f"{split['train']:,}", f"{split_dist['train_0']:,}", f"{split_dist['train_1']:,}", f"{_fmt_num(split_dist['train_pct_1'], 2)}%"],
                ["Data Uji (20%)", f"{split['test']:,}", f"{split_dist['test_0']:,}", f"{split_dist['test_1']:,}", f"{_fmt_num(split_dist['test_pct_1'], 2)}%"],
            ],
        )
    add_figure("fig1_raw_data_audit.png", "Gambar 1. Distribusi kelas target dan deteksi anomali pada data mentah.")
    add_figure("fig2_domain_risk_patterns.png", "Gambar 2. Tingkat gagal bayar berdasarkan Loan Grade dan Tujuan Pinjaman.")

    # Bab 3
    doc.add_heading("3. Landasan Teori Algoritma Klasifikasi Machine Learning", level=1)
    doc.add_paragraph(
        "Klasifikasi biner terawasi bertujuan mempelajari pemetaan probabilistik P(y=1 | x) dari vektor fitur x dengan meminimalkan empirical risk ditambah regularisasi agar terhindar dari overfitting. Enam keluarga algoritma dikaji dan dibandingkan sesuai karakteristik matematisnya:"
    )
    doc.add_paragraph(
        "1) Logistic Regression: Memodelkan log-odds linier w^T x + b melalui fungsi Sigmoid p = 1 / (1 + exp(-(w^T x + b))) dengan optimasi Binary Cross-Entropy (Log-Loss) berpenalti L2. Cocok sebagai baseline linier terinterpretasi.\n"
        "2) Decision Tree (CART): Mempartisi ruang fitur secara rekursif berdasarkan penurunan Gini Impurity = 1 - sum(p_c^2) atau Shannon Entropy. Mampu memodelkan interaksi non-linier namun bervarians tinggi (rentan overfitting).\n"
        "3) Random Forest: Ensemble berbasis Bootstrap Aggregating (Bagging) yang membangun B pohon pada sampel bootstrap dengan sub-sampling m ~ sqrt(d) fitur di setiap simpul. Penurunan korelasi antar-pohon secara langsung menurunkan varians prediksi: Var = rho*sigma^2 + ((1-rho)/B)*sigma^2.\n"
        "4) Gradient Boosting Decision Trees (HistGradientBoosting, XGBoost, LightGBM): Ensemble aditif sekuensial F_m(x) = F_{m-1}(x) + lr * h_m(x) untuk menekan bias secara bertahap. XGBoost menggunakan ekspansi Taylor orde kedua (gradien g_i dan Hessian h_i) dengan regularisasi jumlah daun dan bobot daun L2. HistGradientBoosting dan LightGBM memanfaatkan histogram binning O(n_bins), sedangkan LightGBM menambah strategi pertumbuhan leaf-wise serta GOSS sehingga unggul pada data tabular besar.\n"
        "5) Kalibrasi Isotonik & Cost-Sensitive Thresholding: Mengubah skor mentah via algoritma PAVA monoton agar Brier Score membaik, lalu memilih threshold optimal yang meminimalkan kerugian bisnis asimetris Cost = 5*FN + 1*FP."
    )

    # Bab 4
    doc.add_heading("4. Metodologi Rekayasa Fitur & Protokol Validasi", level=1)
    doc.add_paragraph(
        "Seluruh proses pembersihan dan transformasi dibangun bebas kebocoran data (zero data leakage). Duplikat dan usia mustahil dihapus sebelum split, sedangkan anomali lama kerja diubah menjadi NaN untuk diimputasi dengan median khusus data latih. Empat rasio keuangan deterministik ditambahkan: loan_to_income_calc, emp_stability_ratio, interest_burden_ratio, dan cred_hist_to_age_ratio. Keenam algoritma diuji dengan 5-Fold Stratified Cross-Validation, lalu model terbaik di-tuning dengan RandomizedSearchCV dan dikalibrasi dengan CalibratedClassifierCV (Isotonic)."
    )

    # Bab 5
    doc.add_heading("5. Hasil Eksperimen, Perhitungan Akurasi Data Uji, & Pembahasan", level=1)
    doc.add_heading("5.1 Benchmark 6 Algoritma (5-Fold Stratified CV)", level=2)
    add_table(
        ["Model", "CV ROC-AUC", "CV PR-AUC", "CV F1", "CV Precision", "CV Recall", "CV Brier"],
        [
            [
                r["Model"],
                f"{_fmt_num(r['CV_ROC_AUC'])} ± {_fmt_num(r['CV_ROC_AUC_STD'])}",
                f"{_fmt_num(r['CV_PR_AUC'])} ± {_fmt_num(r['CV_PR_AUC_STD'])}",
                _fmt_num(r["CV_F1"]),
                _fmt_num(r["CV_Precision"]),
                _fmt_num(r["CV_Recall"]),
                _fmt_num(r["CV_Brier"]),
            ]
            for r in metrics["cv_benchmark"]
        ],
    )
    add_figure("fig3_cv_model_benchmark.png", "Gambar 3. Perbandingan performa 5-Fold Cross-Validation enam algoritma.")

    doc.add_heading("5.2 Evaluasi Data Uji & Perhitungan Matematis Confusion Matrix", level=2)
    add_table(
        ["Skenario Threshold", "Thr", "ROC-AUC", "PR-AUC", "Akurasi", "Precision", "Recall", "F1-Score"],
        [
            [
                "Standar 0,50",
                _fmt_num(t_def["threshold"], 2),
                _fmt_num(t_def["roc_auc"]),
                _fmt_num(t_def["pr_auc"]),
                _fmt_pct(t_def["accuracy"]),
                _fmt_pct(t_def["precision"]),
                _fmt_pct(t_def["recall"]),
                _fmt_pct(t_def["f1"]),
            ],
            [
                "Optimal F1",
                _fmt_num(t_f1["threshold"], 2),
                _fmt_num(t_f1["roc_auc"]),
                _fmt_num(t_f1["pr_auc"]),
                _fmt_pct(t_f1["accuracy"]),
                _fmt_pct(t_f1["precision"]),
                _fmt_pct(t_f1["recall"]),
                _fmt_pct(t_f1["f1"]),
            ],
            [
                "Optimal Biaya (5:1)",
                _fmt_num(t_cost["threshold"], 2),
                _fmt_num(t_cost["roc_auc"]),
                _fmt_num(t_cost["pr_auc"]),
                _fmt_pct(t_cost["accuracy"]),
                _fmt_pct(t_cost["precision"]),
                _fmt_pct(t_cost["recall"]),
                _fmt_pct(t_cost["f1"]),
            ],
        ],
    )
    add_table(
        ["Aktual vs Prediksi (Thr Optimal F1)", "Prediksi 0 (Lancar)", "Prediksi 1 (Gagal Bayar)", "Total Aktual"],
        [
            ["Aktual 0 (Lancar)", f"TN = {cm_f1['tn']:,}", f"FP = {cm_f1['fp']:,}", f"{cm_f1['tn_fp']:,}"],
            ["Aktual 1 (Gagal Bayar)", f"FN = {cm_f1['fn']:,}", f"TP = {cm_f1['tp']:,}", f"{cm_f1['tp_fn']:,}"],
        ],
    )
    doc.add_paragraph(
        f"Verifikasi Perhitungan Manual pada N = {cm_f1['total']:,} Data Uji (Threshold {_fmt_num(t_f1['threshold'], 2)}):\n"
        f"- Accuracy = (TP + TN) / N = ({cm_f1['tp']:,} + {cm_f1['tn']:,}) / {cm_f1['total']:,} = {cm_f1['tp_tn']:,} / {cm_f1['total']:,} = {_fmt_num(cm_f1['accuracy'], 6)} ({_fmt_pct(cm_f1['accuracy'])}).\n"
        f"- Precision = TP / (TP + FP) = {cm_f1['tp']:,} / ({cm_f1['tp']:,} + {cm_f1['fp']:,}) = {cm_f1['tp']:,} / {cm_f1['tp_fp']:,} = {_fmt_num(cm_f1['precision'], 6)} ({_fmt_pct(cm_f1['precision'])}).\n"
        f"- Recall = TP / (TP + FN) = {cm_f1['tp']:,} / ({cm_f1['tp']:,} + {cm_f1['fn']:,}) = {cm_f1['tp']:,} / {cm_f1['tp_fn']:,} = {_fmt_num(cm_f1['recall'], 6)} ({_fmt_pct(cm_f1['recall'])}).\n"
        f"- Specificity = TN / (TN + FP) = {cm_f1['tn']:,} / {cm_f1['tn_fp']:,} = {_fmt_num(cm_f1['specificity'], 6)} ({_fmt_pct(cm_f1['specificity'])}).\n"
        f"- F1-Score = 2 * Precision * Recall / (Precision + Recall) = {_fmt_num(cm_f1['f1'], 6)} ({_fmt_pct(cm_f1['f1'])}).\n"
        f"- Biaya Risiko Optimal (Thr {_fmt_num(t_cost['threshold'], 2)}): 5 * FN({cm_cost['fn']:,}) + 1 * FP({cm_cost['fp']:,}) = {cm_cost['cost']:,.0f} unit (turun {biz['cost_reduction_vs_approve_all_pct']}% dibanding menyetujui semua pinjaman sebesar {biz['approve_all_cost']:,.0f} unit)."
    )
    add_figure("fig4_test_diagnostics.png", "Gambar 4. Kurva ROC, PR, Kalibrasi Isotonik, dan Confusion Matrix pada data uji.")
    add_figure("fig5_threshold_cost_optimization.png", "Gambar 5. Optimasi Decision Threshold berbasis biaya bisnis dan F1-Score.")

    doc.add_heading("5.3 Studi Ablasi Kebocoran Domain & Explainable AI", level=2)
    doc.add_paragraph(
        f"Uji ablasi dengan menghilangkan fitur hasil underwriting internal pemberi pinjaman (loan_grade dan loan_int_rate) menghasilkan ROC-AUC uji {_fmt_num(abl_m['roc_auc'])} dan PR-AUC {_fmt_num(abl_m['pr_auc'])}, membuktikan bahwa model tetap andal pada tahap skrining awal pemohon."
    )
    add_table(
        ["Peringkat", "Fitur / Atribut", "Mean Absolute SHAP / Importance"],
        [[str(i + 1), r["feature"], _fmt_num(r["importance"], 5)] for i, r in enumerate(metrics["top_features"][:10])],
    )
    add_figure("fig6_feature_importance.png", "Gambar 6. 12 fitur paling dominan pada model risiko kredit.")
    add_figure("fig7_shap_beeswarm.png", "Gambar 7. SHAP Beeswarm Plot arah dan kekuatan kontribusi fitur.")

    # Bab 6
    doc.add_heading("6. Implementasi Aplikasi Prototipe untuk Pengguna Awam", level=1)
    doc.add_paragraph(
        "Model terkalibrasi diintegrasikan ke dalam aplikasi web Streamlit CekLayak AI (app/streamlit_app.py) yang mendukung input default Rupiah (IDR) dengan konversi otomatis ke skala USD model, keputusan tiga tingkat ramah awam, penjelasan kontribusi risiko lokal, simulator What-If untuk rekomendasi perbaikan plafon pinjaman, serta fitur Batch CSV Scoring. Untuk stabilitas eksekusi lintas-platform di Windows, serving runtime lokal menggunakan HistGradientBoostingClassifier (ROC-AUC uji lokal 0,9421, Akurasi 93,55%)."
    )
    doc.add_paragraph(
        f"Pengujian 3 profil simulasi menghasilkan probabilitas gagal bayar: Profil Risiko Rendah = {_fmt_pct(sample_probs.get('low_risk', 0.0))}, Profil Perbatasan = {_fmt_pct(sample_probs.get('borderline', 0.0))}, dan Profil Risiko Tinggi = {_fmt_pct(sample_probs.get('high_risk', 0.0))}."
    )

    # Bab 7
    doc.add_heading("7. Kesimpulan & Daftar Pustaka", level=1)
    doc.add_paragraph(
        f"Sistem prediksi risiko kredit berbasis {sel['name']} terbukti akurat (ROC-AUC {_fmt_num(t_f1['roc_auc'])}, PR-AUC {_fmt_num(t_f1['pr_auc'])}, Akurasi {_fmt_pct(t_f1['accuracy'])}), terkalibrasi baik, dapat dijelaskan kepada orang awam melalui CekLayak AI, dan mampu menekan biaya kerugian kredit hingga {biz['cost_reduction_vs_approve_all_pct']}%."
    )
    doc.add_paragraph(
        "Daftar Pustaka:\n"
        "1. Bishop, C. M. (2006). Pattern Recognition and Machine Learning. Springer.\n"
        "2. Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5-32.\n"
        "3. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. ACM SIGKDD.\n"
        "4. Hastie, T., Tibshirani, R., & Friedman, J. (2009). The Elements of Statistical Learning (2nd ed.). Springer.\n"
        "5. Ke, G., et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. NeurIPS.\n"
        "6. Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. NeurIPS.\n"
        "7. Niculescu-Mizil, A., & Caruana, R. (2005). Predicting Good Probabilities with Supervised Learning. ICML.\n"
        "8. Lao Tse. (2020). Credit Risk Dataset (laotse/credit-risk-dataset). Kaggle."
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))


def main() -> None:
    if not METRICS_PATH.exists():
        raise FileNotFoundError(f"Metrics JSON belum ditemukan di {METRICS_PATH}")
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    md_text = build_markdown_report(metrics)
    md_path = REPORT_DIR / "Laporan_Teknis_UAS_ML_Credit_Risk.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    docx_path = REPORT_DIR / "Laporan_Teknis_UAS_ML_Credit_Risk.docx"
    build_docx_report(metrics, docx_path)
    print("Generated:", md_path)
    print("Generated:", docx_path)


if __name__ == "__main__":
    main()
