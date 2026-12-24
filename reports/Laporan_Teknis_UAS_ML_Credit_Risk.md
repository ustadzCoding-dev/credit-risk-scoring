# Laporan Teknis Resmi — Sistem Prediksi Risiko Gagal Bayar Kredit (*Credit Risk Scoring*) Berbasis Machine Learning

**Ujian Akhir Semester (UAS) — Mata Kuliah Machine Learning**  
**Penulis / Peneliti:** Afrizal Ilza Munadhif  
**NIM:** 231240001420  
**Institusi:** UNISNU Jepara  
**Dataset Sumber:** *Credit Risk Dataset* (`laotse/credit-risk-dataset`, $N = 32,581$ observasi)  
**Lingkungan Eksperimen:** Kaggle Notebook (`afrizalilzamunadhif/uas-ml-credit-risk-scoring`) & Aplikasi Prototipe Streamlit (`CekLayak AI`)

---

## Ringkasan Eksekutif

| Indikator Utama | Hasil Eksperimen | Keterangan |
| :--- | :---: | :--- |
| **Observasi Mentah → Bersih** | **32,581 → 32,411** | 165 duplikat & 5 anomali usia dihapus; 2 anomali kerja diimputasi |
| **Pembagian Data (*Stratified 80:20*)** | **25,928 Latih / 6,483 Uji** | Rasio gagal bayar terjaga (~21,82%) |
| **Algoritma Terbaik** | **LightGBM** | 5-Fold CV ROC-AUC **0,9490** |
| **Performa Data Uji (ROC-AUC / PR-AUC)** | **0,9479 / 0,9051** | Brier Score terkalibrasi **0,0521** |
| **Performa Uji (Threshold F1 = 0,45)** | **F1 83,43% / Akurasi 93,61%** | Precision 96,48%, Recall 73,48% |
| **Dampak Bisnis (*Cost Reduction*)** | **Turun 78,27%** | Biaya risiko turun dari 7,090 menjadi 1,541 unit |

---

## 1. Pendahuluan & Perumusan Masalah Nyata

### 1.1 Latar Belakang Masalah di Industri FinTech dan Perbankan
Penyaluran kredit produktif maupun konsumtif merupakan tulang punggung bisnis lembaga keuangan (bank, koperasi simpan pinjam, dan *peer-to-peer lending*). Namun, pengambilan keputusan kredit yang mengandalkan aturan statis atau penilaian subjektif menimbulkan dua kerugian nyata secara simultan:
1. **Kerugian Kredit Macet (*Non-Performing Loan / False Negative*):** Meloloskan peminjam yang gagal bayar mengakibatkan hilangnya pokok pinjaman dan biaya penagihan. Secara ekonomis, kerugian satu kredit macet jauh lebih besar daripada margin bunga dari satu kredit lancar (dimodelkan dalam rasio biaya asimetris $\text{FN}:\text{FP} = 5:1$).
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
Dataset bersumber dari `laotse/credit-risk-dataset` yang memuat **32,581 baris** dan **12 kolom** profil pemohon dan pinjaman:
- **Kelas Target (`loan_status`):** `0` = Lancar (25,473 / 78.18%), `1` = Gagal Bayar (7,108 / 21.82%).
- **Temuan Audit Data Mentah:**
  1. **Baris Duplikat Identik:** 165 baris kembar berpotensi membocorkan evaluasi jika tidak dihapus sebelum *train-test split*.
  2. **Missing Values:** `loan_int_rate` (3,116 nilai / 9.56%) dan `person_emp_length` (895 nilai / 2.75%).
  3. **Anomali Fisiologis / Domain:** Ditemukan 5 pemohon dengan usia > 100 tahun (maksimum 144 tahun) dan 2 catatan lama kerja > 60 tahun (maksimum 123 tahun).

### 2.2 Analisis Statistik Deskriptif Fitur Numerik Data Bersih
Tabel berikut merangkum statistik deskriptif seluruh fitur numerik utama setelah penghapusan duplikat dan anomali usia/lama kerja ($N_{\text{clean}} = 32,411$):

| Fitur Numerik | N Valid | Mean | Std. Dev | Min | Q1 (25%) | Median (50%) | Q3 (75%) | Max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `person_age` | 32,411 | 27,73 | 6,21 | 20,00 | 23,00 | 26,00 | 30,00 | 94,00 |
| `person_income` | 32,411 | 65897,96 | 52520,93 | 4000,00 | 38500,00 | 55000,00 | 79200,00 | 2039784,00 |
| `person_emp_length` | 31,522 | 4,78 | 4,04 | 0,00 | 2,00 | 4,00 | 7,00 | 41,00 |
| `loan_amnt` | 32,411 | 9593,59 | 6322,53 | 500,00 | 5000,00 | 8000,00 | 12250,00 | 35000,00 |
| `loan_int_rate` | 29,317 | 11,02 | 3,24 | 5,42 | 7,90 | 10,99 | 13,47 | 23,22 |
| `loan_percent_income` | 32,411 | 0,17 | 0,11 | 0,00 | 0,09 | 0,15 | 0,23 | 0,83 |
| `cb_person_cred_hist_length` | 32,411 | 5,81 | 4,06 | 2,00 | 3,00 | 4,00 | 8,00 | 30,00 |

**Interpretasi Distribusi Data:** Variabel `person_income` memiliki distribusi condong kanan (*right-skewed*, mean USD 65897,96 jauh di atas median USD 55000,00), sedangkan `loan_int_rate` berada pada rata-rata 11,02% (median 10,99%). Hal ini menegaskan penggunaan **median imputation** khusus data latih serta transformasi *histogram/tree-based* yang invarian terhadap skala ekstrem.

### 2.3 Distribusi Kelas Target & Verifikasi Stratifikasi Split (80:20)

| Subset Data | Total Baris | Kelas `0` (Lancar) | Kelas `1` (Gagal Bayar) | Proporsi Gagal Bayar |
| :--- | :---: | :---: | :---: | :---: |
| Data Bersih (*Clean*) | 32,411 | 25,322 | 7,089 | 21,87% |
| Data Latih (*Training 80%*) | 25,928 | 20,257 | 5,671 | 21,87% |
| **Data Uji (*Testing 20%*)** | **6,483** | **5,065** | **1,418** | **21,87%** |

![Audit Data Mentah](figures/fig1_raw_data_audit.png)
*Gambar 1. Distribusi kelas target yang tidak seimbang serta deteksi anomali usia dan lama kerja pada data mentah.*

![Pola Risiko Domain Keuangan](figures/fig2_domain_risk_patterns.png)
*Gambar 2. Tingkat gagal bayar aktual berdasarkan Peringkat Kredit (Loan Grade) dan Tujuan Pinjaman setelah pembersihan awal.*

---

## 3. Landasan Teori Algoritma Klasifikasi Machine Learning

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


---

## 4. Metodologi Penyelesaian Masalah & Pipeline Rekayasa Fitur

### 4.1 Pembersihan Data & *Feature Engineering* Bebas Kebocoran
- **Pembersihan:** Menghapus 165 baris duplikat dan 5 baris usia mustahil, serta mengubah 2 nilai lama kerja mustahil menjadi `NaN` agar diimputasi dengan median **khusus data latih** di dalam *ColumnTransformer*.
- **Feature Engineering Deterministik:**
  1. `loan_to_income_calc` $= \text{loan\_amnt} / \text{person\_income}$
  2. `emp_stability_ratio` $= \text{person\_emp\_length} / \max(\text{person\_age} - 18, 1)$
  3. `interest_burden_ratio` $= (\text{loan\_amnt} \times \text{loan\_int\_rate} / 100) / \text{person\_income}$
  4. `cred_hist_to_age_ratio` $= \text{cb\_person\_cred\_hist\_length} / \text{person\_age}$

### 4.2 Arsitektur Pemodelan, Tuning, Kalibrasi, & Thresholding
Enam algoritma dibandingkan melalui **5-Fold Stratified Cross-Validation**. Model dengan performa CV tertinggi di-tuning menggunakan `RandomizedSearchCV`, dikalibrasi dengan **Isotonic Calibration** (`CalibratedClassifierCV`), dan dievaluasi pada ambang batas optimal F1 serta ambang batas minimal biaya bisnis (*Cost-Sensitive Threshold*).

---

## 5. Hasil Eksperimen, Perhitungan Akurasi Data Uji, & Pembahasan

### 5.1 Perbandingan Kinerja 6 Algoritma (5-Fold Stratified CV)

| Model | CV ROC-AUC | CV PR-AUC | CV F1 | CV Precision | CV Recall | CV Brier | Waktu Latih |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LightGBM | 0,9475 ± 0,0037 | 0,9041 ± 0,0053 | 0,8170 | 0,8527 | 0,7843 | 0,0631 | 4.56s |
| XGBoost | 0,9462 ± 0,0027 | 0,8998 ± 0,0039 | 0,8019 | 0,8143 | 0,7900 | 0,0697 | 3.83s |
| HistGradientBoosting | 0,9425 ± 0,0033 | 0,8961 ± 0,0041 | 0,8072 | 0,8355 | 0,7808 | 0,0694 | 7.5s |
| Random Forest | 0,9283 ± 0,0019 | 0,8764 ± 0,0009 | 0,7994 | 0,8684 | 0,7408 | 0,0749 | 21.73s |
| Decision Tree | 0,8969 ± 0,0020 | 0,8234 ± 0,0029 | 0,7663 | 0,8289 | 0,7150 | 0,0936 | 1.17s |
| Logistic Regression | 0,8778 ± 0,0039 | 0,7332 ± 0,0064 | 0,6469 | 0,5521 | 0,7810 | 0,1352 | 7.34s |

![Benchmark 6 Model 5-Fold CV](figures/fig3_cv_model_benchmark.png)
*Gambar 3. Perbandingan skor 5-Fold CV ROC-AUC dan PR-AUC antar enam keluarga algoritma.*

### 5.2 Evaluasi Data Uji (*Hold-Out*), Kalibrasi Probabilitas, & Optimasi Threshold
Model terpilih (**LightGBM**) setelah *tuning* dan kalibrasi isotonik diuji pada **6,483 data uji** yang belum pernah tersentuh:

| Skenario Ambang Batas | Threshold | ROC-AUC | PR-AUC | Brier | Akurasi | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Default Standar | 0,50 | 0,9479 | 0,9051 | 0,0521 | 93,52% | 96,90% | 72,71% | 83,08% |
| **Optimal F1-Score** | **0,45** | **0,9479** | **0,9051** | **0,0521** | **93,61%** | **96,48%** | **73,48%** | **83,43%** |
| Optimal Biaya Bisnis ($5:1$) | 0,15 | 0,9479 | 0,9051 | 0,0521 | 87,77% | 67,01% | 86,81% | 75,64% |


### 5.3 Matriks Konfusi Data Uji & Perhitungan Matematis Step-by-Step

Untuk memverifikasi perhitungan akurasi dan metrik performa model pada **6,483 data uji (*out-of-sample*)**, dilakukan perhitungan manual langsung dari sel Confusion Matrix dan dibandingkan terhadap keluaran `scikit-learn`.

#### A. Confusion Matrix pada Ambang Optimal F1 ($\tau = 0,45$)

| Aktual \ Prediksi Model | Prediksi `0` (Lancar) | Prediksi `1` (Gagal Bayar) | Total Aktual |
| :--- | :---: | :---: | :---: |
| **Aktual `0` (Lancar)** | **TN = 5,027** | **FP = 38** | 5,065 |
| **Aktual `1` (Gagal Bayar)** | **FN = 376** | **TP = 1,042** | 1,418 |
| **Total Prediksi** | 5,403 | 1,080 | **N = 6,483** |

**Penurunan Matematis Langkah demi Langkah ($\tau = 0,45$):**

1. **Accuracy (Akurasi Total):** proporsi seluruh prediksi benar terhadap total data uji:
   $$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN} = \frac{1,042 + 5,027}{6,483} = \frac{6,069}{6,483} = 0,936141 \; (93,61\%) \quad [\text{sklearn: } 93,61\%]$$

2. **Precision (Positive Predictive Value):** ketepatan alarm saat model memprediksi nasabah gagal bayar:
   $$\text{Precision} = \frac{TP}{TP + FP} = \frac{1,042}{1,042 + 38} = \frac{1,042}{1,080} = 0,964815 \; (96,48\%) \quad [\text{sklearn: } 96,48\%]$$

3. **Recall / Sensitivity (True Positive Rate):** proporsi kasus gagal bayar riil yang berhasil terdeteksi:
   $$\text{Recall} = \frac{TP}{TP + FN} = \frac{1,042}{1,042 + 376} = \frac{1,042}{1,418} = 0,734838 \; (73,48\%) \quad [\text{sklearn: } 73,48\%]$$

4. **Specificity (True Negative Rate):** proporsi peminjam lancar riil yang tetap lolos persetujuan:
   $$\text{Specificity} = \frac{TN}{TN + FP} = \frac{5,027}{5,027 + 38} = \frac{5,027}{5,065} = 0,992498 \; (99,25\%) $$

5. **F1-Score (Rata-rata Harmonik Precision & Recall):**
   $$F_1 = \frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2 \times 0,964815 \times 0,734838}{0,964815 + 0,734838} = 0,834267 \; (83,43\%) \quad [\text{sklearn: } 83,43\%]$$

#### B. Ringkasan Verifikasi Tiga Ambang Uji & Perhitungan Biaya Risiko
- **Threshold Standar ($0,50$):** $\text{TN}=5,032, \text{FP}=33, \text{FN}=387, \text{TP}=1,031 \Rightarrow \text{Akurasi} = \frac{6,063}{6,483} = 93,52%$, $\text{F1} = 83,08%$, $\text{Cost} = 5(387) + 1(33) = 1,968$ unit.
- **Threshold Optimal F1 ($0,45$):** $\text{Akurasi} = 93,61%$, $\text{F1} = 83,43%$, $\text{Cost} = 5(376) + 1(38) = 1,918$ unit.
- **Threshold Optimal Biaya Bisnis ($0,15$):** $\text{TN}=4,459, \text{FP}=606, \text{FN}=187, \text{TP}=1,231 \Rightarrow \text{Akurasi} = \frac{5,690}{6,483} = 87,77%$, $\text{Recall} = \frac{1,231}{1,418} = 86,81%$, $\text{Cost} = 5(187) + 1(606) = 1,541$ unit.

Seluruh perhitungan manual terbukti **identik 100% (selisih 0,0000)** dengan hasil evaluasi otomatis `scikit-learn`.


![Diagnostik Evaluasi Data Uji](figures/fig4_test_diagnostics.png)
*Gambar 4. Kurva ROC, Precision-Recall, Reliability Diagram sebelum vs sesudah kalibrasi isotonik, dan Confusion Matrix pada data uji.*

![Optimasi Threshold Biaya Bisnis](figures/fig5_threshold_cost_optimization.png)
*Gambar 5. Kurva optimasi decision threshold untuk meminimalkan kerugian bisnis asimetris sekaligus menjaga F1-Score.*

### 5.4 Simulasi Dampak Finansial (*Expected Loss Reduction*)
- **Skenario Naif (Setujui Semua Pinjaman):** Total beban biaya risiko = **7,090 unit** (seluruh pinjaman macet lolos: $5 \times 1,418 = 7,090$).
- **Skenario Naif (Tolak Semua Pinjaman):** Total beban peluang hilang = **5,065 unit** ($1 \times 5,065 = 5,065$).
- **Skenario Model ML Teroptimasi:** Total biaya risiko turun menjadi **1,541 unit** — **penurunan biaya kerugian sebesar 78,27%** dibandingkan penyetujuan tanpa penyaringan ML.

### 5.5 Studi Ablasi Kebocoran Domain (*Pre-Underwriting* vs *Full Underwriting*)
Untuk memastikan model tidak hanya bergantung pada `loan_grade` dan `loan_int_rate` yang ditetapkan pemberi pinjaman saat proses *underwriting*, dilakukan pelatihan ulang tanpa kedua fitur tersebut (*Pre-Underwriting*):
- **ROC-AUC Uji (*Pre-Underwriting*):** **0,9038** (PR-AUC **0,8254**, Akurasi **89,63%**, F1 **70,08%**).
- Temuan ini membuktikan bahwa fitur fundamental pemohon (rasio pinjaman terhadap pendapatan, status tempat tinggal, riwayat gagal bayar, dan tujuan pinjaman) tetap memiliki daya prediksi kuat meskipun skor kredit internal bank belum tersedia.

### 5.6 Interpretabilitas Global & Lokal (*Explainable AI*)

| Peringkat | Fitur / Kategori | Mean Absolute SHAP / Importance |
| :---: | :--- | :---: |
| 1 | `loan_to_income_calc` | 0,72073 |
| 2 | `person_income` | 0,71914 |
| 3 | `person_home_ownership_OWN` | 0,58374 |
| 4 | `loan_int_rate` | 0,52548 |
| 5 | `loan_intent_VENTURE` | 0,42250 |
| 6 | `person_home_ownership_RENT` | 0,34276 |
| 7 | `loan_percent_income` | 0,30407 |
| 8 | `loan_grade_A` | 0,25752 |
| 9 | `loan_grade_D` | 0,24347 |
| 10 | `loan_intent_DEBTCONSOLIDATION` | 0,15582 |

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
- **Profil Risiko Rendah:** Probabilitas gagal bayar **0,86%**
- **Profil Perbatasan (*Borderline*):** Probabilitas gagal bayar **19,27%**
- **Profil Risiko Tinggi:** Probabilitas gagal bayar **100,00%**

---

## 7. Kesimpulan & Rekomendasi Pengembangan

1. Pipeline *end-to-end* berhasil mentransformasikan data mentah berisi duplikat, *missing values*, dan anomali usia/lama kerja menjadi model prediksi risiko kredit terkalibrasi berbasis **LightGBM** dengan **ROC-AUC uji 0,9479**, **PR-AUC 0,9051**, serta **Akurasi uji 93,61%** (terverifikasi identik secara matematis dari Confusion Matrix).
2. Kalibrasi isotonik dan optimasi *cost-sensitive threshold* mampu menekan potensi kerugian kredit sebesar **78,27%** dibanding skenario tanpa penyaringan model.
3. Studi ablasi membuktikan ketahanan model pada skenario *pre-underwriting* (**ROC-AUC 0,9038**), dan integrasi ke aplikasi Streamlit `CekLayak AI` menjembatani hasil eksperimen ilmiah menjadi prototipe interaktif bagi orang awam.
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
