# CekLayak AI — Institutional Credit Risk Scoring & Underwriting Intelligence

[![Python](https://img.shields.io/badge/Python-3.11-1F2937?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-C8A253?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/Benchmark-LightGBM%204.5-0E1015?style=flat-square)](https://lightgbm.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![ROC-AUC](https://img.shields.io/badge/Test%20ROC--AUC-0.9479-15803D?style=flat-square)](#4-ringkasan-performa--model-card)
[![Cost Reduction](https://img.shields.io/badge/Expected%20Loss--78.27%25-B45309?style=flat-square)](#44-dampak-bisnis-error-analysis--pre-underwriting-ablation)
[![Tests](https://img.shields.io/badge/Pytest-3%2F3%20Passing-15803D?style=flat-square)](#8-instalasi-reproduksibilitas--pengujian-otomatis)

**Credit Default Risk Prediction, Isotonic Probability Calibration, Explainable AI (SHAP), & Cost-Sensitive Decision Support**

[Bahasa Indonesia](#bahasa-indonesia) | [English](#english)

---

## Bahasa Indonesia

### 1. Ringkasan Eksekutif & Permasalahan Bisnis Nyata

**CekLayak AI** adalah sistem Machine Learning *end-to-end* untuk penilaian kelayakan kredit (*credit risk underwriting*) yang dirancang dari tahap audit data mentah, rekayasa fitur bebas kebocoran data, pelatihan dan kalibrasi model di Kaggle Cloud, hingga aplikasi prototipe interaktif berbasis web bagi analis maupun pengguna awam.

Pada lembaga keuangan (perbankan, koperasi simpan pinjam, maupun *FinTech lending*), proses seleksi kredit konvensional yang bergantung pada aturan statis menimbulkan dua kerugian ekonomi yang tidak simetris:
- **Kerugian Kredit Macet (*Non-Performing Loan / False Negative*):** Meloloskan calon debitur yang berujung gagal bayar mengakibatkan hilangnya pokok pinjaman dan meningkatnya beban pencadangan kerugian. Dalam proyek ini dimodelkan rasio kerugian asimetris $\text{FN} : \text{FP} = 5 : 1$.
- **Hilangnya Peluang Inklusi (*False Positive*):** Aturan manual yang terlalu kaku sering menolak calon peminjam potensial yang sesungguhnya mampu membayar cicilan tepat waktu.

Melalui kombinasi **4 fitur rasio keuangan bebas *data leakage***, **kalibrasi probabilitas isotonik**, **optimasi ambang batas berbasis biaya (*cost-sensitive thresholding*)**, dan **Explainable AI**, sistem ini menghasilkan **ROC-AUC uji 0,9479**, **PR-AUC 0,9051**, serta menekan total eksposur biaya risiko hingga **78,27%** pada data uji *out-of-sample*.

---

### 2. Arsitektur Pipeline End-to-End

```mermaid
flowchart LR
    A["Data Mentah (32.581 observasi, 12 kolom)"] --> B["Audit Kualitas & Pembersihan\n(-165 duplikat, -5 anomali usia, nullifikasi 2 anomali kerja)"]
    B --> C["Stratified Split 80:20\n(25.928 Latih / 6.483 Uji | 21,87% Default)"]
    C --> D["ColumnTransformer Leak-Free\n(Median Imputation + OneHot + 4 Rasio Keuangan)"]
    D --> E["5-Fold Stratified CV Benchmark\n(6 Keluarga Algoritma Klasifikasi)"]
    E --> F["RandomizedSearchCV & Isotonic Calibration\n(CalibratedClassifierCV, cv=5)"]
    F --> G["Cost-Sensitive Decision Thresholding\n(Optimal F1: 0,45 | Optimal Cost 5:1: 0,15)"]
    G --> H["CekLayak AI Suite & Dokumentasi Ilmiah\n(IDR/USD, XAI, What-If, Batch CSV, MD/DOCX)"]
```

---

### 3. Audit Data Mentah, Rekayasa Fitur, & Segmentasi Risiko Domain

#### 3.1 Audit Data Mentah (`laotse/credit-risk-dataset`)
Dataset awal berjumlah **32.581 baris** dan **12 atribut** (25.473 lancar / `78,18%` dan 7.108 gagal bayar / `21,82%`). Audit kualitas data mendeteksi dan menangani isu berikut sebelum pemodelan:
- **Duplikat Identik:** `165` baris kembar dihapus permanen sebelum *split* agar tidak membocorkan informasi antardata latih dan uji.
- **Nilai Hilang (*Missing Values*):** `loan_int_rate` (`3.116` baris / `9,56%`) dan `person_emp_length` (`895` baris / `2,75%`) dipertahankan sebagai `NaN` lalu diimputasi menggunakan median yang dihitung **eksklusif pada fold data latih** di dalam `ColumnTransformer`.
- **Anomali Fisiologis / Domain:** `5` baris dengan `person_age > 100` (maksimum 144 tahun) dihapus, sedangkan `2` baris dengan `person_emp_length > 60` (maksimum 123 tahun) diubah menjadi `NaN` agar terimputasi aman.
- **Himpunan Data Bersih:** **32.411 observasi** (`25.322` lancar / `78,13%` dan `7.089` gagal bayar / `21,87%`), dibagi secara *stratified 80:20* menjadi **25.928 latih** dan **6.483 uji** (`5.065` lancar, `1.418` gagal bayar).

#### 3.2 Rekayasa Fitur Deterministik (Bebas *Data Leakage*)
Empat variabel rasio keuangan dibentuk secara deterministik pada level baris individual di `src/data_prep.py`:
1. `loan_to_income_calc` $= \text{loan\_amnt} / \text{person\_income}$ — rasio eksakta pinjaman terhadap pendapatan tahunan untuk memperbaiki pembulatan `loan_percent_income`.
2. `emp_stability_ratio` $= \text{person\_emp\_length} / \max(\text{person\_age} - 18, 1)$ — stabilitas pengalaman kerja relatif terhadap usia produktif dewasa.
3. `interest_burden_ratio` $= (\text{loan\_amnt} \times \text{loan\_int\_rate} / 100) / \text{person\_income}$ — beban bunga tahunan relatif terhadap kapasitas pendapatan.
4. `cred_hist_to_age_ratio` $= \text{cb\_person\_cred\_hist\_length} / \text{person\_age}$ — kematangan panjang riwayat kredit terhadap usia pemohon.

#### 3.3 Pola Risiko Domain Utama pada Data Bersih
- **Kepemilikan Rumah (`person_home_ownership`):** Pemohon berstatus menyewa (`RENT`, `50,52%` data) mencatat tingkat gagal bayar **31,62%** vs KPR (`MORTGAGE`, `12,62%`) dan milik sendiri lunas (`OWN`, `7,49%`).
- **Peringkat Kredit (`loan_grade`):** Risiko gagal bayar meningkat tajam secara monoton dari Grade `A` (**9,96%**), `B` (**16,32%**), `C` (**20,76%**) ke Grade `D` (**59,06%**), `E` (**64,49%**), `F` (**70,54%**), hingga `G` (**98,44%**).
- **Tujuan Kredit & Riwayat Biro:** `DEBTCONSOLIDATION` (**28,68%**) dan `MEDICAL` (**26,76%**) berisiko lebih tinggi dibanding `VENTURE` (**14,86%**); pemohon dengan catatan gagal bayar historis (`Y`) memiliki tingkat gagal bayar **37,87%** dibanding `N` (**18,44%**).

---

### 4. Ringkasan Performa & Model Card

Eksperimen perbandingan 6 algoritma, *hyperparameter tuning* (`RandomizedSearchCV`), kalibrasi isotonik, evaluasi *hold-out*, analisis SHAP, dan studi ablasi dieksekusi penuh di **Kaggle Cloud** (`afrizalilzamunadhif/uas-ml-credit-risk-scoring`), sementara runtime *serving* lokal disinkronkan menggunakan `HistGradientBoostingClassifier` guna menjamin kestabilan lintas-platform tanpa konflik pustaka DLL eksternal.

#### 4.1 Benchmark 6 Algoritma Klasifikasi (5-Fold Stratified Cross-Validation)

| Algoritma | CV ROC-AUC (Mean ± Std) | CV PR-AUC (Mean ± Std) | CV F1 | CV Precision | CV Recall | CV Brier Score | Waktu Latih |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM (Champion Kaggle)** | **0,9475 ± 0,0037** | **0,9041 ± 0,0053** | **0,8170** | 0,8527 | 0,7843 | **0,0631** | 4,56 dtk |
| XGBoost | 0,9462 ± 0,0027 | 0,8998 ± 0,0039 | 0,8019 | 0,8143 | **0,7900** | 0,0697 | 3,83 dtk |
| HistGradientBoosting (Local Serving) | 0,9425 ± 0,0033 | 0,8961 ± 0,0041 | 0,8072 | 0,8355 | 0,7808 | 0,0694 | 7,50 dtk |
| Random Forest | 0,9283 ± 0,0019 | 0,8764 ± 0,0009 | 0,7994 | **0,8684** | 0,7408 | 0,0749 | 21,73 dtk |
| Decision Tree (CART) | 0,8969 ± 0,0020 | 0,8234 ± 0,0029 | 0,7663 | 0,8289 | 0,7150 | 0,0936 | 1,17 dtk |
| Logistic Regression (Baseline) | 0,8778 ± 0,0039 | 0,7332 ± 0,0064 | 0,6469 | 0,5521 | 0,7810 | 0,1352 | 7,34 dtk |

#### 4.2 Hyperparameter Optimal Hasil `RandomizedSearchCV` (`LightGBM`, CV ROC-AUC = `0,9490`)

| Parameter | Nilai Optimal | Peran Pengendalian Bias–Variance |
| :--- | :---: | :--- |
| `n_estimators` | `450` | Jumlah iterasi pohon boosting aditif sekuensial |
| `num_leaves` | `63` | Kapasitas kompleksitas simpul daun pada strategi pertumbuhan *Leaf-Wise* |
| `learning_rate` | `0.03` | Faktor penyusutan (*shrinkage*) kontribusi tiap pohon untuk stabilitas konvergensi |
| `min_child_samples` | `25` | Minimum sampel per daun guna mencegah pembentukan split terhadap noise |
| `subsample` | `0.9` | Fraksi acak baris tiap pohon untuk menekan korelasi error dan overfitting |
| `colsample_bytree` | `0.75` | Fraksi acak fitur per pohon agar generalisasi antarfitur meningkat |

#### 4.3 Evaluasi Akhir Data Uji (*Hold-Out Set*, $N = 6.483$)

| Skenario Operasi | Threshold | ROC-AUC | PR-AUC | Brier | Akurasi | Precision | Recall | F1-Score | Confusion Matrix (`TN / FP / FN / TP`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Default Standar | `0,50` | `0,9479` | `0,9051` | `0,0521` | `93,52%` | `96,90%` | `72,71%` | `83,08%` | `5.032 / 33 / 387 / 1.031` |
| **Optimal F1-Score** | **`0,45`** | **`0,9479`** | **`0,9051`** | **`0,0521`** | **`93,61%`** | **`96,48%`** | **`73,48%`** | **`83,43%`** | **`5.027 / 38 / 376 / 1.042`** |
| **Optimal Biaya Bisnis (5:1)** | **`0,15`** | `0,9479` | `0,9051` | `0,0521` | `87,77%` | `67,01%` | **`86,81%`** | `75,64%` | `4.459 / 606 / 187 / 1.231` |
| Local Serving (`HistGB`) | `0,65` | `0,9421` | `0,8965` | `0,0541` | `93,55%` | `98,73%` | `71,44%` | `82,90%` | `5.052 / 13 / 405 / 1.013` |

#### 4.4 Dampak Bisnis, *Error Analysis*, & *Pre-Underwriting Ablation*
- **Penghematan Biaya Risiko (`-78,27%`):** Tanpa penyaringan ML (*approve all*), beban kerugian mencapai `7.090` unit ($5 \times 1.418$); menolak semua (*reject all*) menanggung hilangnya peluang `5.065` unit. Model ML pada $\tau = 0,15$ menurunkan total biaya menjadi **`1.541` unit** ($5(187) + 1(606)$), memangkas *False Negative* hampir separuhnya dibanding ambang `0,45`.
- **Studi Ablasi (*Pre-Underwriting* tanpa `loan_grade` & `loan_int_rate`):** Model tetap meraih **ROC-AUC uji `0,9038`**, **PR-AUC `0,8254`**, **Akurasi `89,63%`**, dan **F1 `70,08%`** (`TN=5.024, FP=41, FN=631, TP=787`), membuktikan daya prediksi kuat dari fitur fundamental pemohon sebelum skor kredit internal bank ditetapkan.

---

### 5. Interpretabilitas Global & Uji Profil Kasus (*Explainable AI*)

#### Peringkat 5 Kontributor Fitur Tertinggi (*Mean Absolute SHAP*)
1. `loan_to_income_calc` (`0,72073`) — rasio aktual pinjaman terhadap pendapatan tahunan
2. `person_income` (`0,71914`) — besaran pendapatan tahunan pemohon
3. `person_home_ownership_OWN` (`0,58374`) — kepemilikan rumah lunas
4. `loan_int_rate` (`0,52548`) — tingkat suku bunga pinjaman
5. `loan_intent_VENTURE` (`0,42250`) — tujuan pembiayaan modal usaha

#### Hasil Verifikasi 3 Studi Kasus Simulasi
- **Profil Risiko Rendah** (pendapatan mapan, KPR rumah, pinjaman kecil Grade A): probabilitas gagal bayar **`0,86%`**
- **Profil Perbatasan (*Borderline*)** (menyewa rumah, Grade C, rasio pinjaman sedang): probabilitas gagal bayar **`19,27%`**
- **Profil Risiko Tinggi** (menyewa rumah, riwayat gagal bayar tercatat `Y`, Grade E, beban utang > 31%): probabilitas gagal bayar **`100,00%`**

---

### 6. Fitur Aplikasi Prototipe (`CekLayak AI`) & Skema Input

Aplikasi web **Streamlit** (`app/streamlit_app.py`) dirancang bertema **Obsidian & Champagne Gold** tanpa emoji dengan empat modul utama:
1. **Simulasi Underwriting Individu:** Input parameter pemohon berbahasa Indonesia dengan konversi otomatis **Rupiah (IDR) ↔ USD** (kurs default `Rp 16.000/USD`), kartu KPI rasio utang dan beban bunga tahunan, *Risk Gauge*, faktor penentu SHAP, serta **Simulator What-If** untuk rekomendasi penurunan plafon kredit.
2. **Analitik Portofolio & Batch CSV:** Penilaian massal dari berkas CSV unggahan atau dataset bersih bawaan, toolbar filter kategori risiko (`Semua`, `Risiko Rendah`, `Perlu Tinjauan`, `Risiko Tinggi`), agregasi metrik portofolio, dan ekspor CSV hasil skoring.
3. **Tata Kelola & Performa Model:** Tabel benchmark 5-Fold CV dan galeri visualisasi ilmiah 300 DPI (`reports/figures/`).
4. **Tentang Aplikasi:** Informasi tujuan sistem, panduan interpretasi non-teknis, serta identitas akademik peneliti.

#### Skema 11 Kolom Wajib untuk Input Tunggal / Batch CSV
`person_age`, `person_income`, `person_home_ownership`, `person_emp_length`, `loan_intent`, `loan_grade`, `loan_amnt`, `loan_int_rate`, `loan_percent_income`, `cb_person_default_on_file`, `cb_person_cred_hist_length`.

---

### 7. Struktur Repositori & Penjelasan Modul

```text
credit-risk-scoring/
├── .streamlit/
│   └── config.toml                        # Konfigurasi tema visual Streamlit
├── app/
│   ├── assets/                            # Logo SVG & ikon CekLayak AI
│   │   ├── ceklayak_icon.png
│   │   └── ceklayak_logo.svg
│   └── streamlit_app.py                   # Aplikasi web interaktif CekLayak AI
├── data/
│   ├── raw/credit_risk_dataset.csv        # Dataset sumber mentah (32.581 observasi)
│   └── processed/credit_risk_cleaned.csv  # Dataset bersih hasil audit (32.411 observasi)
├── models/
│   ├── credit_risk_pipeline.joblib        # Serving pipeline terkalibrasi (HistGB + Isotonic)
│   └── model_metrics.json                 # Metrik eksperimen Kaggle & runtime lokal
├── notebooks/
│   └── 01_Credit_Risk_End_to_End_ML.ipynb # Notebook lengkap dengan seluruh output Kaggle
├── reports/
│   ├── figures/                           # 7 visualisasi ilmiah 300 DPI
│   ├── Laporan_Teknis_UAS_ML_Credit_Risk.md
│   └── Laporan_Teknis_UAS_ML_Credit_Risk.docx
├── src/
│   ├── config.py                          # Skema fitur, konstanta, & label bahasa awam
│   ├── data_prep.py                       # Audit data mentah, pembersihan, & 4 fitur rasio
│   ├── modeling.py                        # Pipeline ColumnTransformer, CV, tuning, & kalibrasi
│   ├── evaluate.py                        # Evaluasi metrik uji, studi ablasi, & plotting 300 DPI
│   ├── explainability.py                  # Atribusi lokal SHAP/perturbation & simulator What-If
│   ├── train_pipeline.py                  # Skrip pelatihan & sinkronisasi artefak lokal
│   └── build_report.py                    # Generator otomatis Laporan Resmi MD & DOCX (APA 7th)
├── tests/
│   └── test_pipeline.py                   # Automated unit & integration tests (pytest)
├── .gitignore
├── requirements.txt                       # Dependensi runtime aplikasi
└── requirements-dev.txt                   # Dependensi penuh riset, Kaggle/XGBoost/SHAP, & DOCX
```

---

### 8. Instalasi, Reproduksibilitas, & Pengujian Otomatis

#### Menjalankan Aplikasi Prototipe secara Lokal
```bash
# 1. Klon repositori dan masuk ke folder proyek
git clone https://github.com/ustadzCoding-dev/credit-risk-scoring.git
cd credit-risk-scoring

# 2. (Disarankan) Buat virtual environment Python 3.11
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

# 3. Instal dependensi runtime aplikasi
pip install -r requirements.txt

# 4. Jalankan antarmuka web CekLayak AI
streamlit run app/streamlit_app.py
```

#### Menjalankan Pipeline Pelatihan, Pengujian, & Generator Laporan
```bash
# Instal seluruh dependensi riset dan pengujian
pip install -r requirements-dev.txt

# Jalankan 3 pengujian otomatis (data cleaning, split/fitur, & inference/XAI)
python -m pytest tests/test_pipeline.py -v

# (Opsional) Latih ulang dan sinkronkan model serving lokal
python -m src.train_pipeline

# Bangun ulang Laporan Teknis Resmi (.md & .docx) dari model_metrics.json
python -m src.build_report
```

---

### 9. Strategi Branching Git (`main` & `dev`)
- **`main`**: Branch rilis stabil (*production-ready*) berisi kode teruji, model terkalibrasi, dan dokumentasi resmi.
- **`dev`**: Branch pengembangan & integrasi pembaruan fitur atau dokumentasi sebelum disatukan (*merge*) ke `main`.

---

### 10. Atribusi Akademik & Referensi Ilmiah Utama
- **Penulis / Peneliti:** Afrizal Ilza Munadhif (`NIM: 231240001420`)
- **Mata Kuliah:** Machine Learning — **Universitas Islam Nahdlatul Ulama (UNISNU) Jepara**
- **Dataset:** *Credit Risk Dataset* ([laotse/credit-risk-dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset))
- **Referensi Kunci:** Breiman (2001) *Random Forests*; Chen & Guestrin (2016) *XGBoost*; Elkan (2001) *Cost-Sensitive Learning*; Ke et al. (2017) *LightGBM*; Lessmann et al. (2015) *Credit Scoring Benchmark*; Lundberg & Lee (2017) *SHAP*; Niculescu-Mizil & Caruana (2005) *Isotonic Calibration*; Saito & Rehmsmeier (2015) *PR-AUC for Imbalanced Data*.

---

## English

### 1. Executive Summary & Real-World Problem
**CekLayak AI** is an end-to-end Machine Learning credit underwriting system built for **FinTech and Banking**—covering raw data forensic auditing, leak-free financial feature engineering, 6-model 5-fold stratified benchmarking, probability calibration, cost-sensitive decision thresholding, SHAP explainability, and an interactive **Streamlit** application designed for non-technical users.

In real-world credit underwriting, static rule heuristics produce two asymmetric financial errors:
- **Loan Default (*False Negative*):** Approving defaulting borrowers causes principal loss and collection overhead (modeled at a conservative cost ratio of $\text{FN}:\text{FP} = 5:1$).
- **Missed Credit Inclusion (*False Positive*):** Overly rigid screening rejects creditworthy applicants who would otherwise repay on schedule.

---

### 2. Data Auditing, Leak-Free Feature Engineering, & Domain Risk Signals
- **Raw Data Audit (`32,581` $\rightarrow$ `32,411` clean rows):** Removed `165` exact duplicates and `5` physiological age anomalies (`person_age > 100`), nullified `2` impossible employment tenure values (`> 60` years) alongside natural missingness (`loan_int_rate` `9.56%`, `person_emp_length` `2.75%`) for train-only median imputation inside `scikit-learn`'s `ColumnTransformer`.
- **Stratified Split (`80:20`):** `25,928` training / `6,483` hold-out test records preserving identical `21.87%` default prevalence.
- **Four Deterministic Domain Ratios:** `loan_to_income_calc`, `emp_stability_ratio`, `interest_burden_ratio`, and `cred_hist_to_age_ratio`.
- **Observed Categorical Risk Patterns:** `RENT` applicants default at `31.62%` vs `OWN` at `7.49%`; `loan_grade` escalates monotonically from `A` (`9.96%`) to `D` (`59.06%`) and `G` (`98.44%`); prior default records (`Y`) default at `37.87%` vs clean bureau history (`N`) at `18.44%`.

---

### 3. Model Card & Verified Hold-Out Evaluation

| Model / Scenario | Validation Scope | ROC-AUC | PR-AUC | Brier Score | Accuracy | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **LightGBM (Champion)** | 5-Fold Stratified CV (`n=25,928`) | **0.9475** | **0.9041** | **0.0631** | — | **0.8170** |
| XGBoost | 5-Fold Stratified CV (`n=25,928`) | 0.9462 | 0.8998 | 0.0697 | — | 0.8019 |
| HistGradientBoosting | 5-Fold Stratified CV (`n=25,928`) | 0.9425 | 0.8961 | 0.0694 | — | 0.8072 |
| **Champion Hold-Out (`thr=0.45`)** | Out-of-Sample Test (`n=6,483`) | **0.9479** | **0.9051** | **0.0521** | **93.61%** | **83.43%** |
| Cost-Optimal (`thr=0.15`, 5:1) | Out-of-Sample Test (`n=6,483`) | 0.9479 | 0.9051 | 0.0521 | 87.77% | 75.64% |
| Pre-Underwriting Ablation | Hold-Out w/o `grade` & `int_rate` | 0.9038 | 0.8254 | 0.0806 | 89.63% | 70.08% |
| Local Serving Runtime (`HistGB`) | Cross-Platform `.joblib` (`thr=0.65`) | 0.9421 | 0.8965 | 0.0541 | 93.55% | 82.90% |

- **Business Cost Impact:** Applying the calibrated classifier at the cost-optimal threshold (`0.15`) cuts simulated default/opportunity risk cost by **`78.27%`** (`7,090` units under approve-all down to `1,541` units).
- **Simulated Case Verification:** Low-risk profile **`0.86%`**, borderline profile **`19.27%`**, high-risk profile **`100.00%`**.

---

### 4. Prototype Features, Reproducibility, & Testing

- **CekLayak AI Streamlit Suite (`app/streamlit_app.py`):** Features four operational tabs (*Individual Underwriting Simulation*, *Portfolio Analytics & Batch CSV Scoring*, *Model Governance & Diagnostics*, and *About Application*), automatic **IDR $\leftrightarrow$ USD** scaling, local feature attribution charts, and an interactive **What-If** loan reduction recommender.
- **Quick Start & Verification:**
  ```bash
  git clone https://github.com/ustadzCoding-dev/credit-risk-scoring.git
  cd credit-risk-scoring
  pip install -r requirements-dev.txt
  python -m pytest tests/test_pipeline.py -v
  python -m src.build_report
  streamlit run app/streamlit_app.py
  ```
- **Branches:** `main` (stable release) and `dev` (development integration).
- **Academic Attribution:** Afrizal Ilza Munadhif (`NIM: 231240001420`) — Machine Learning, UNISNU Jepara.
