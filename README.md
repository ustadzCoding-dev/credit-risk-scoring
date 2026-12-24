# CekLayak AI — Institutional Credit Risk Scoring & Underwriting Intelligence

[![Python](https://img.shields.io/badge/Python-3.11-1F2937?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-C8A253?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/Benchmark-LightGBM%204.5-0E1015?style=flat-square)](https://lightgbm.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![ROC-AUC](https://img.shields.io/badge/Test%20ROC--AUC-0.9479-15803D?style=flat-square)](#ringkasan-performa--model-card)
[![Cost Reduction](https://img.shields.io/badge/Expected%20Loss--78.27%25-B45309?style=flat-square)](#dampak-bisnis--ablation-study)

**Credit Default Risk Prediction, Isotonic Probability Calibration, Explainable AI, and Cost-Sensitive Decision Support**

[Bahasa Indonesia](#bahasa-indonesia) | [English](#english)

---

## Bahasa Indonesia

### 1. Ringkasan Eksekutif & Permasalahan Bisnis

**CekLayak AI** adalah sistem pendukung keputusan kelayakan kredit (*credit underwriting*) berbasis Machine Learning yang dirancang dari pemrosesan data mentah hingga aplikasi web interaktif siap pakai bagi pengguna non-teknis.

Pada lembaga keuangan (perbankan, koperasi simpan pinjam, maupun *FinTech lending*), evaluasi kredit manual atau berbasis aturan kaku menghadapi dua risiko ekonomi asimetris:
- **Risiko Kredit Macet (*False Negative*):** Meloloskan peminjam berisiko gagal bayar berakibat hilangnya pokok pinjaman dan biaya penagihan. Dalam eksperimen ini dimodelkan rasio kerugian $\text{FN} : \text{FP} = 5 : 1$.
- **Kehilangan Peluang Pertumbuhan (*False Positive*):** Menolak calon peminjam yang sebenarnya mampu melunasi kewajiban tepat waktu.

Dengan mengombinasikan **rekayasa fitur rasio keuangan bebas kebocoran data**, **kalibrasi probabilitas isotonik**, **optimasi ambang batas berbasis biaya (*cost-sensitive thresholding*)**, dan **Explainable AI**, sistem ini berhasil menurunkan eksposur biaya risiko hingga **78,27%** pada data uji *out-of-sample*.

---

### 2. Arsitektur Pipeline End-to-End

```mermaid
flowchart LR
    A["Data Mentah (32.581 observasi)"] --> B["Audit Kualitas & Pembersihan\n(-165 duplikat, -5 anomali usia)"]
    B --> C["Stratified Split 80:20\n(25.928 Latih / 6.483 Uji)"]
    C --> D["ColumnTransformer Leak-Free\n(Median Imputation + OneHot + 4 Rasio)"]
    D --> E["5-Fold CV Benchmark\n(6 Algoritma Klasifikasi)"]
    E --> F["Tuning & Isotonic Calibration\n(CalibratedClassifierCV)"]
    F --> G["Cost-Sensitive Threshold\n(Optimal F1: 0,45 | Cost 5:1: 0,15)"]
    G --> H["CekLayak AI Web Suite\n(IDR/USD, XAI, What-If, Batch CSV)"]
```

---

### 3. Ringkasan Performa & Model Card

Seluruh pelatihan komparatif, penyetelan hiperparameter (`RandomizedSearchCV`), kalibrasi isotonik, analisis SHAP, dan studi ablasi dieksekusi di **Kaggle Cloud** (`afrizalilzamunadhif/uas-ml-credit-risk-scoring`), sedangkan artefak *serving* lokal disinkronkan menggunakan `HistGradientBoostingClassifier` untuk menjamin kompatibilitas *cross-platform* tanpa konflik DLL eksternal saat dideploy.

#### A. Benchmark 6 Algoritma Klasifikasi (5-Fold Stratified Cross-Validation)

| Algoritma | CV ROC-AUC (Mean ± Std) | CV PR-AUC (Mean ± Std) | CV F1 | CV Brier Score | Waktu Latih |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LightGBM (Champion)** | **0,9475 ± 0,0037** | **0,9041 ± 0,0053** | **0,8170** | **0,0631** | 4,56 dtk |
| XGBoost | 0,9462 ± 0,0027 | 0,8998 ± 0,0039 | 0,8019 | 0,0697 | 3,83 dtk |
| HistGradientBoosting (Local Serving) | 0,9425 ± 0,0033 | 0,8961 ± 0,0041 | 0,8072 | 0,0694 | 7,50 dtk |
| Random Forest | 0,9283 ± 0,0019 | 0,8764 ± 0,0009 | 0,7994 | 0,0749 | 21,73 dtk |
| Decision Tree | 0,8969 ± 0,0020 | 0,8234 ± 0,0029 | 0,7663 | 0,0936 | 1,17 dtk |
| Logistic Regression (Baseline) | 0,8778 ± 0,0039 | 0,7332 ± 0,0064 | 0,6469 | 0,1352 | 7,34 dtk |

#### B. Evaluasi Akhir Data Uji (*Hold-Out Set*, $N = 6.483$)

| Skenario Operasi | Threshold | ROC-AUC | PR-AUC | Brier | Akurasi | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Standar | `0,50` | `0,9479` | `0,9051` | `0,0521` | `93,52%` | `96,90%` | `72,71%` | `83,08%` |
| **Optimal F1-Score** | **`0,45`** | **`0,9479`** | **`0,9051`** | **`0,0521`** | **`93,61%`** | **`96,48%`** | **`73,48%`** | **`83,43%`** |
| **Optimal Biaya Bisnis (5:1)** | **`0,15`** | `0,9479` | `0,9051` | `0,0521` | `87,77%` | `67,01%` | **`86,81%`** | `75,64%` |
| Local Serving Runtime (`HistGB`) | `0,65` | `0,9421` | `0,8965` | `0,0541` | `93,55%` | `98,73%` | `71,44%` | `82,90%` |

#### C. Dampak Bisnis & Ablation Study
- **Expected Loss Reduction:** Biaya risiko turun **78,27%** (dari `7.090` unit pada skenario meloloskan semua pengajuan menjadi `1.541` unit pada ambang optimal `0,15`).
- **Pre-Underwriting Ablation:** Penghapusan fitur internal pemberi pinjaman (`loan_grade` & `loan_int_rate`) tetap mempertahankan **ROC-AUC 0,9038** (PR-AUC `0,8254`, Akurasi `89,63%`), membuktikan ketahanan model untuk penyaringan awal tanpa skor kredit internal bank.

---

### 4. Fitur Utama Aplikasi Prototipe (`CekLayak AI`)

Aplikasi dirancang dengan antarmuka **Obsidian & Champagne Gold** yang bersih (bebas emoji) dan terstruktur dalam 4 tab operasional:
1. **Simulasi Underwriting Individu:** Input profil pinjaman berbahasa Indonesia dengan konversi mata uang otomatis **Rupiah (IDR) ↔ USD**, evaluasi probabilitas 3 tingkat (*Layak Disetujui*, *Tinjauan Manual*, *Risiko Tinggi*), grafik kontribusi faktor lokal, serta **Simulator What-If** untuk rekomendasi penyesuaian plafon.
2. **Analitik Portofolio & Batch CSV:** Unggah CSV pengajuan massal atau muat sampel portofolio untuk penyaringan otomatis, filter kategori risiko terstruktur, KPI agregat, dan unduh hasil dalam format CSV.
3. **Tata Kelola & Performa Model:** Transparansi metrik 5-Fold CV, kurva ROC/PR/Kalibrasi, optimasi threshold biaya, dan fitur dominan SHAP (300 DPI).
4. **Tentang Aplikasi:** Penjelasan metodologi, panduan pemakaian non-teknis, dan profil akademik peneliti.

---

### 5. Struktur Repositori

```text
credit-risk-scoring/
├── .streamlit/
│   └── config.toml                        # Tema visual Streamlit
├── app/
│   ├── assets/                            # Logo vektor & ikon CekLayak AI
│   │   ├── ceklayak_icon.png
│   │   └── ceklayak_logo.svg
│   └── streamlit_app.py                   # Aplikasi web CekLayak AI
├── data/
│   ├── raw/credit_risk_dataset.csv        # Dataset sumber asli (32.581 baris)
│   └── processed/credit_risk_cleaned.csv  # Dataset bersih hasil audit (32.411 baris)
├── models/
│   ├── credit_risk_pipeline.joblib        # Model terkalibrasi siap serving
│   └── model_metrics.json                 # Hasil eksperimen Kaggle & runtime lokal
├── notebooks/
│   └── 01_Credit_Risk_End_to_End_ML.ipynb # Notebook lengkap (output eksekusi Kaggle)
├── reports/
│   ├── figures/                           # 7 visualisasi evaluasi ilmiah (300 DPI)
│   ├── Laporan_Teknis_UAS_ML_Credit_Risk.md
│   └── Laporan_Teknis_UAS_ML_Credit_Risk.docx
├── src/
│   ├── config.py                          # Skema fitur, konstanta, & parameter bisnis
│   ├── data_prep.py                       # Audit data mentah & feature engineering
│   ├── modeling.py                        # Pipeline, CV benchmark, & kalibrasi
│   ├── evaluate.py                        # Evaluasi uji, ablasi, & generator grafik
│   ├── explainability.py                  # Atribusi lokal & rekomendasi What-If
│   ├── train_pipeline.py                  # Pelatihan & sinkronisasi serving artifact
│   └── build_report.py                    # Generator otomatis Laporan Teknis MD & DOCX
├── tests/
│   └── test_pipeline.py                   # Automated unit & integration tests
├── .gitignore
├── requirements.txt                       # Dependensi ringan untuk cloud deployment
└── requirements-dev.txt                   # Dependensi penuh riset, notebook, & DOCX
```

---

### 6. Instalasi, Reproduksibilitas, & Pengujian

#### Menjalankan Aplikasi secara Lokal
```bash
# 1. Klon repositori dan masuk ke direktori proyek
git clone https://github.com/ustadzCoding-dev/credit-risk-scoring.git
cd credit-risk-scoring

# 2. (Disarankan) Buat virtual environment Python 3.11
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

# 3. Instal dependensi runtime (atau requirements-dev.txt untuk riset penuh)
pip install -r requirements.txt

# 4. Jalankan aplikasi prototipe Streamlit
streamlit run app/streamlit_app.py
```

#### Verifikasi Pengujian & Regenerasi Artefak (Lingkungan Riset)
```bash
pip install -r requirements-dev.txt
python -m pytest tests/test_pipeline.py -v    # Verifikasi 3 unit & integration tests
python -m src.train_pipeline                  # (Opsional) Latih ulang serving pipeline
python -m src.build_report                    # Bangun ulang Laporan MD & DOCX resmi
```

---

### 7. Panduan Deploy Gratis (Zero-Cost Cloud Hosting)

Repositori ini telah dikonfigurasi menggunakan `requirements.txt` yang ramping (`scikit-learn==1.6.1`, `numpy>=2.0.0,<2.3.0`) agar proses build di layanan cloud gratis berjalan cepat dan kompatibel penuh dengan model `.joblib`.

#### Opsi 1 (Rekomendasi Utama): Streamlit Community Cloud
1. Pastikan branch `main` sudah di-*push* ke GitHub (`https://github.com/ustadzCoding-dev/credit-risk-scoring`).
2. Buka [share.streamlit.io](https://share.streamlit.io/) dan masuk menggunakan akun **GitHub** Anda.
3. Klik **Create app** -> pilih **Yup, I have an app**.
4. Isi formulir deployment:
   - **Repository:** `ustadzCoding-dev/credit-risk-scoring`
   - **Branch:** `main`
   - **Main file path:** `app/streamlit_app.py`
5. Klik **Advanced settings**, lalu pastikan **Python version** disetel ke **`3.11`** agar 100% cocok dengan versi serialisasi `.joblib`.
6. Klik **Deploy!** — aplikasi akan aktif pada URL publik `https://<app-name>.streamlit.app` dalam ~1–2 menit secara gratis permanen.

#### Opsi 2 (Alternatif): Hugging Face Spaces
1. Buat akun di [huggingface.co/spaces](https://huggingface.co/spaces) -> klik **Create new Space**.
2. Pilih Space SDK: **Streamlit**, lalu hubungkan ke repositori GitHub atau push repositori ke remote Space dengan konfigurasi `app_file: app/streamlit_app.py` di header README Space.

---

### 8. Strategi Branching Git (`main` & `dev`)
- **`main`**: Branch rilis stabil (*production-ready*) yang dihubungkan langsung ke Streamlit Community Cloud.
- **`dev`**: Branch integrasi & pengembangan fitur sebelum di-*merge* ke `main`.

---

### 9. Atribusi Akademik & Referensi
- **Peneliti:** Afrizal Ilza Munadhif | **NIM:** `231240001420` | **Mata Kuliah:** Machine Learning | **Institusi:** UNISNU Jepara
- **Dataset:** *Credit Risk Dataset* ([laotse/credit-risk-dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset))
- **Referensi Inti:** Chen & Guestrin (2016) *XGBoost*; Ke et al. (2017) *LightGBM*; Lundberg & Lee (2017) *SHAP*; Niculescu-Mizil & Caruana (2005) *Isotonic Calibration*.

---

## English

### 1. Executive Summary
**CekLayak AI** is an end-to-end Machine Learning credit risk scoring solution built for **FinTech and Banking** underwriting—spanning raw data quality auditing, leak-free financial feature engineering, 6-classifier 5-fold stratified benchmarking, isotonic probability calibration, asymmetric cost optimization ($\text{FN}:\text{FP} = 5:1$), local explainability, and an interactive **Streamlit** application designed for non-technical loan officers.

### 2. Verified Experiment Highlights
- **Data Curation:** `32,581` raw records audited and cleaned to `32,411` valid records (removing `165` duplicates and `5` age anomalies $> 100$; nullifying `2` employment outliers $> 60$ for train-only median imputation), split `80:20` stratified (`25,928` train / `6,483` test, `21.87%` positive class).
- **Kaggle Benchmark Champion (`LightGBM`):** 5-Fold CV ROC-AUC `0.9475 ± 0.0037`; Hold-out Test ROC-AUC **`0.9479`**, PR-AUC **`0.9051`**, Calibrated Brier Score **`0.0521`**, Accuracy **`93.61%`**, Precision **`96.48%`**, Recall **`73.48%`**, and F1 **`83.43%`** at `threshold = 0.45`.
- **Business Impact & Ablation:** Reduces simulated asymmetric default/opportunity cost by **`78.27%`** (`7,090` down to `1,541` units at `threshold = 0.15`), while maintaining **`0.9038` ROC-AUC** in pre-underwriting ablation without lender-assigned `loan_grade` and `loan_int_rate`.
- **Local Serving Runtime:** Synchronized via `HistGradientBoostingClassifier` + Isotonic Calibration (`ROC-AUC 0.9421`, `Accuracy 93.55%`) for zero-DLL cross-platform stability in cloud containers and Windows hosts.

### 3. Quick Start & Free Deployment
```bash
git clone https://github.com/ustadzCoding-dev/credit-risk-scoring.git
cd credit-risk-scoring
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```
To deploy for free on **Streamlit Community Cloud** ([share.streamlit.io](https://share.streamlit.io/)), connect `ustadzCoding-dev/credit-risk-scoring`, set Branch to `main`, Main file path to `app/streamlit_app.py`, select **Python 3.11** in Advanced Settings, and click **Deploy**.
