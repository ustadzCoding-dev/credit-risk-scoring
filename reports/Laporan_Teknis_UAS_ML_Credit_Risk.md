# Laporan Teknis Resmi — Sistem Prediksi Risiko Gagal Bayar Kredit (*Credit Risk Scoring*) Berbasis Machine Learning

**Ujian Akhir Semester (UAS) — Mata Kuliah Machine Learning**  
**Penulis / Peneliti:** Afrizal Ilza Munadhif  
**NIM:** 231240001420  
**Institusi:** UNISNU Jepara  
**Dataset Sumber:** *Credit Risk Dataset* (`laotse/credit-risk-dataset`, $N = 32,581$ observasi)  
**Lingkungan Eksperimen:** Kaggle Notebook (`afrizalilzamunadhif/uas-ml-credit-risk-scoring`) & Aplikasi Prototipe Streamlit (`CekLayak AI`)

---

## Abstrak

Pengelolaan risiko kredit (*credit risk underwriting*) pada industri perbankan dan *FinTech lending* menuntut ketepatan prediksi kegagalan bayar yang terkalibrasi sekaligus mudah ditafsirkan oleh analis non-teknis. Penelitian ini merancang solusi *end-to-end* mulai dari audit kualitas data mentah pada *Credit Risk Dataset* ($N = 32,581$ baris; 12 atribut), penghapusan duplikat dan anomali fisiologis ($N_{\text{clean}} = 32,411$), rekayasa empat rasio keuangan bebas kebocoran data dalam `ColumnTransformer`, hingga perbandingan enam keluarga algoritma klasifikasi via *5-Fold Stratified Cross-Validation*. Model terbaik **LightGBM** yang di-tuning (`RandomizedSearchCV`) dan dikalibrasi secara isotonik (*Isotonic Calibration*) meraih **ROC-AUC uji 0,9479**, **PR-AUC 0,9051**, **Brier Score 0,0521**, serta **Akurasi 93,61%** (**F1-Score 83,43%**) pada ambang $\tau = 0,45$. Penerapan *cost-sensitive thresholding* ($\tau = 0,15$ untuk rasio biaya $\text{FN}:\text{FP} = 5:1$) menurunkan total eksposur kerugian sebesar **78,27%**, sementara studi ablasi *pre-underwriting* tetap mempertahankan **ROC-AUC 0,9038**. Model diintegrasikan bersama penjelasan **SHAP** dan konversi mata uang **IDR ↔ USD** ke dalam prototipe web **CekLayak AI**.

---

## Ringkasan Eksekutif

| Indikator Utama | Hasil Eksperimen | Keterangan |
| :--- | :---: | :--- |
| **Observasi Mentah → Bersih** | **32,581 → 32,411** | 165 duplikat & 5 anomali usia dihapus; 2 anomali kerja diimputasi |
| **Pembagian Data (*Stratified 80:20*)** | **25,928 Latih / 6,483 Uji** | Rasio gagal bayar terjaga identik (21,87% pasca-pembersihan) |
| **Algoritma Terbaik (Kaggle)** | **LightGBM** | 5-Fold CV ROC-AUC **0,9490** |
| **Performa Data Uji (ROC-AUC / PR-AUC)** | **0,9479 / 0,9051** | Brier Score terkalibrasi **0,0521** |
| **Performa Uji (Threshold F1 = 0,45)** | **F1 83,43% / Akurasi 93,61%** | Precision 96,48%, Recall 73,48% |
| **Dampak Bisnis (*Cost Reduction*)** | **Turun 78,27%** | Biaya risiko turun dari 7,090 menjadi 1,541 unit |

---

## 1. Pendahuluan & Perumusan Masalah Nyata

### 1.1 Latar Belakang Masalah di Industri FinTech dan Perbankan
Penyaluran kredit produktif maupun konsumtif merupakan sumber pendapatan utama lembaga keuangan, mulai dari bank komersial, koperasi simpan pinjam, hingga platform *peer-to-peer lending*. Namun, pengambilan keputusan persetujuan kredit yang bertumpu pada aturan potong statis (*rule-based heuristics*) atau penilaian subjektif menimbulkan ketidakseimbangan ekonomi nyata berupa dua jenis galat keputusan yang tidak simetris biayanya (Elkan, 2001; Lessmann et al., 2015):
1. **Kerugian Kredit Macet (*Non-Performing Loan / False Negative*):** Meloloskan calon peminjam yang akhirnya gagal bayar mengakibatkan hilangnya pokok pinjaman serta beban biaya penagihan dan pencadangan kerugian. Secara ekonomis, nilai kerugian satu debitur macet jauh melampaui margin bunga dari satu kredit lancar, yang dalam penelitian ini dimodelkan secara konservatif pada rasio biaya asimetris $\text{FN} : \text{FP} = 5 : 1$.
2. **Hilangnya Peluang Pertumbuhan Inklusi (*False Positive*):** Aturan penyaringan yang terlalu kaku sering menolak calon debitur potensial yang sesungguhnya mampu memenuhi kewajiban cicilan secara tertib.

### 1.2 Tujuan & Ruang Lingkup Penelitian
Penelitian ini membangun solusi *end-to-end* terintegrasi dari **data mentah hingga aplikasi prototipe operasional untuk pengguna awam (`CekLayak AI`)** pada satu domain industri terfokus (risiko kredit):
- Melakukan audit forensik data mentah, analisis statistik deskriptif numerik dan kategorikal, serta merancang arsitektur prapemrosesan dan rekayasa fitur bebas kebocoran data (*zero data leakage*) (Pedregosa et al., 2011).
- Mengkaji kesesuaian teoretis serta membandingkan performa enam keluarga algoritma klasifikasi menggunakan *5-Fold Stratified Cross-Validation*.
- Menerapkan kalibrasi probabilitas isotonik (Niculescu-Mizil & Caruana, 2005), optimasi ambang batas berbasis matriks biaya (Elkan, 2001), serta pembuktian matematis akurasi dan F1-Score secara manual dari Confusion Matrix data uji.
- Mengukur ketahanan model pada skenario *pre-underwriting* (uji ablasi) dan menghadirkan interpretabilitas fitur berbasis **SHAP** (Lundberg & Lee, 2017) serta simulator *What-If* dalam aplikasi Streamlit berbahasa Indonesia (dengan konversi otomatis **IDR ↔ USD**).

---

## 2. Kelengkapan Analisis Data Mentah, Statistik Deskriptif, & Segmentasi Domain

### 2.1 Audit Kualitas Data Mentah & Kebijakan Penanganan Anomali
Dataset bersumber dari repositori *Credit Risk Dataset* (`laotse/credit-risk-dataset`, Lao Tse, 2020) yang memuat **32,581 baris** dan **12 atribut** demografis, finansial, serta karakteristik pinjaman:
- **Distribusi Kelas Target Mentah (`loan_status`):** `0` = Lancar (25,473 observasi / 78.18%), `1` = Gagal Bayar (7,108 observasi / 21.82%).
- **Temuan Kritis Audit Kualitas Data:**
  1. **Duplikat Identik (165 baris):** Baris kembar berisiko menyebabkan *optimistic bias* akibat kebocoran sampel identik antara himpunan latih dan uji apabila tidak dibersihkan sebelum *splitting*.
  2. **Nilai Hilang (*Missing Values*):** Terkonsentrasi pada `loan_int_rate` (3,116 nilai / 9.56%) dan `person_emp_length` (895 nilai / 2.75%). Keduanya dipertahankan sebagai `NaN` agar diimputasi dengan median yang dihitung **secara eksklusif pada fold latih** di dalam `ColumnTransformer` (Pedregosa et al., 2011).
  3. **Anomali Fisiologis & Batas Domain:** Teridentifikasi 5 pemohon berusia > 100 tahun (hingga 144 tahun) dan 2 catatan lama kerja > 60 tahun (hingga 123 tahun). Baris usia mustahil dihapus permanen, sedangkan lama kerja mustahil dinullifikasi agar terimputasi aman tanpa membuang informasi fitur lain.

### 2.2 Analisis Statistik Deskriptif Fitur Numerik Data Bersih
Tabel berikut menyajikan delapan ringkasan statistik deskriptif seluruh fitur numerik inti setelah pembersihan ($N_{\text{clean}} = 32,411$):

| Fitur Numerik | N Valid | Mean | Std. Dev | Min | Q1 (25%) | Median (50%) | Q3 (75%) | Max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `person_age` | 32,411 | 27,73 | 6,21 | 20,00 | 23,00 | 26,00 | 30,00 | 94,00 |
| `person_income` | 32,411 | 65897,96 | 52520,93 | 4000,00 | 38500,00 | 55000,00 | 79200,00 | 2039784,00 |
| `person_emp_length` | 31,522 | 4,78 | 4,04 | 0,00 | 2,00 | 4,00 | 7,00 | 41,00 |
| `loan_amnt` | 32,411 | 9593,59 | 6322,53 | 500,00 | 5000,00 | 8000,00 | 12250,00 | 35000,00 |
| `loan_int_rate` | 29,317 | 11,02 | 3,24 | 5,42 | 7,90 | 10,99 | 13,47 | 23,22 |
| `loan_percent_income` | 32,411 | 0,17 | 0,11 | 0,00 | 0,09 | 0,15 | 0,23 | 0,83 |
| `cb_person_cred_hist_length` | 32,411 | 5,81 | 4,06 | 2,00 | 3,00 | 4,00 | 8,00 | 30,00 |

**Interpretasi Distribusi Numerik:** Variabel `person_income` memperlihatkan kecondongan kanan ekstrem (*right-skewed*; *mean* USD 65897,96 jauh melampaui *median* USD 55000,00, simpangan baku USD 52520,93). Demikian pula `loan_amnt` memiliki *median* USD 8000,00 (IQR USD 5000,00–USD 12250,00), dan `loan_int_rate` berada pada rata-rata 11,02% (*median* 10,99%). Karakteristik *skewed* tersebut menjadi alasan metodologis pemilihan **imputasi median khusus data latih** serta algoritma *tree-based* yang invarian terhadap transformasi skala monotonik (Hastie et al., 2009).

### 2.3 Analisis Segmentasi Risiko Berdasarkan Fitur Kategorikal Domain
Selain sebaran numerik, pengelompokan tingkat gagal bayar aktual (*empirical default rate*) pada data bersih menunjukkan pola risiko domain yang tajam:

| Atribut Domain | Kategori | Jumlah (N) | Pangsa Data | Kasus Gagal Bayar | Tingkat Gagal Bayar |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Status Kepemilikan Rumah | `RENT` | 16,375 | 50,52% | 5,177 | **31,62%** |
| Status Kepemilikan Rumah | `MORTGAGE` | 13,367 | 41,24% | 1,687 | **12,62%** |
| Status Kepemilikan Rumah | `OWN` | 2,563 | 7,91% | 192 | **7,49%** |
| Status Kepemilikan Rumah | `OTHER` | 106 | 0,33% | 33 | **31,13%** |
| Peringkat Kredit Internal (Loan Grade) | `A` | 10,703 | 33,02% | 1,066 | **9,96%** |
| Peringkat Kredit Internal (Loan Grade) | `B` | 10,384 | 32,04% | 1,695 | **16,32%** |
| Peringkat Kredit Internal (Loan Grade) | `C` | 6,436 | 19,86% | 1,336 | **20,76%** |
| Peringkat Kredit Internal (Loan Grade) | `D` | 3,620 | 11,17% | 2,138 | **59,06%** |
| Peringkat Kredit Internal (Loan Grade) | `E` | 963 | 2,97% | 621 | **64,49%** |
| Peringkat Kredit Internal (Loan Grade) | `F` | 241 | 0,74% | 170 | **70,54%** |
| Peringkat Kredit Internal (Loan Grade) | `G` | 64 | 0,20% | 63 | **98,44%** |
| Tujuan Penggunaan Pinjaman | `EDUCATION` | 6,409 | 19,77% | 1,106 | **17,26%** |
| Tujuan Penggunaan Pinjaman | `MEDICAL` | 6,042 | 18,64% | 1,617 | **26,76%** |
| Tujuan Penggunaan Pinjaman | `VENTURE` | 5,680 | 17,52% | 844 | **14,86%** |
| Tujuan Penggunaan Pinjaman | `PERSONAL` | 5,497 | 16,96% | 1,094 | **19,90%** |
| Tujuan Penggunaan Pinjaman | `DEBTCONSOLIDATION` | 5,189 | 16,01% | 1,488 | **28,68%** |
| Tujuan Penggunaan Pinjaman | `HOMEIMPROVEMENT` | 3,594 | 11,09% | 940 | **26,15%** |
| Riwayat Gagal Bayar Biro Kredit | `N` | 26,681 | 82,32% | 4,919 | **18,44%** |
| Riwayat Gagal Bayar Biro Kredit | `Y` | 5,730 | 17,68% | 2,170 | **37,87%** |

**Temuan Kunci Segmentasi Domain:**
- **Eskalasi Monoton pada `loan_grade`:** Tingkat gagal bayar naik konsisten dari **9,96%** (`Grade A`) menjadi **59,06%** (`Grade D`) hingga **98,44%** (`Grade G`), yang mengonfirmasi bahwa peringkat kredit berkorelasi kuat namun berisiko menciptakan ketergantungan berlebih jika skoring dilakukan sebelum tahap *underwriting* formal.
- **Kepemilikan Rumah & Tujuan Kredit:** Pemohon berstatus sewa (`RENT`, pangsa 50,52%) mencatat rasio gagal bayar **31,62%**—lebih dari empat kali lipat pemilik rumah lunas (`OWN`, **7,49%**). Tujuan `DEBTCONSOLIDATION` (**28,68%**) dan `MEDICAL` (**26,76%**) berisiko jauh lebih tinggi dibanding pinjaman modal usaha `VENTURE` (**14,86%**).
- **Riwayat Biro Kredit:** Peminjam dengan catatan gagal bayar historis (`Y`) gagal bayar pada **37,87%** pengajuan, dua kali lipat kelompok bersih historis (`N`, **18,44%**).

### 2.4 Distribusi Kelas Target & Verifikasi Stratifikasi Split (80:20)
Pembagian data dilakukan secara *stratified* (`random_state=42`) agar proporsi kelas gagal bayar tetap identik antara himpunan latih dan himpunan uji sebelum seluruh parameter prapemrosesan diestimasi (Pedregosa et al., 2011):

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
Dalam *supervised learning* untuk klasifikasi risiko kredit, diberikan himpunan data observasi berlabel $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^N$, dengan $\mathbf{x}_i \in \mathbb{R}^d$ merepresentasikan vektor karakteristik pemohon serta kontrak kredit, dan $y_i \in \{0, 1\}$ menunjukkan status pelunasan (`0` = Lancar, `1` = Gagal Bayar). Tujuan pemodelan adalah mencari fungsi hipotesis parametrik maupun non-parametrik $h_\theta(\mathbf{x}) = \hat{P}(y = 1 \mid \mathbf{x})$ melalui kerangka *Empirical Risk Minimization* terregularisasi (Bishop, 2006; Hastie et al., 2009):

$$\min_{\theta} \frac{1}{N} \sum_{i=1}^{N} \ell\big(y_i, h_\theta(\mathbf{x}_i)\big) + \Omega(\theta)$$

Suku pertama mengukur kesesuaian model pada data latih via fungsi kerugian $\ell(\cdot)$, sedangkan suku penalti $\Omega(\theta)$ mengendalikan kompleksitas hipotesis guna menyeimbangkan *bias–variance tradeoff* sehingga model tetap akurat pada data uji (*out-of-sample*) (Hastie et al., 2009).

### 3.2 Karakteristik Teoretis Enam Keluarga Algoritma Klasifikasi
Berdasarkan studi pembandingan komprehensif pada domain *credit scoring* (Lessmann et al., 2015), penelitian ini menguji enam keluarga algoritma dari pendekatan linier hingga *gradient boosted ensembles*:

1. **Regresi Logistik (*Logistic Regression*):**  
   Merupakan model probabilistik linier yang memodelkan *log-odds* (logit) dari peluang gagal bayar sebagai kombinasi linier fitur, lalu memetakannya ke interval probabilitas $(0, 1)$ melalui fungsi logistik **Sigmoid** (Hosmer et al., 2013):
   $$\eta(\mathbf{x}) = \mathbf{w}^T\mathbf{x} + b, \qquad \hat{p}(\mathbf{x}) = \sigma(\eta) = \frac{1}{1 + e^{-(\mathbf{w}^T\mathbf{x} + b)}}$$
   Estimasi parameter $(\mathbf{w}, b)$ diselesaikan melalui optimasi konveks dengan meminimalkan **Binary Cross-Entropy (Log-Loss)** ditambah penalti regularisasi $L_2$ (*Ridge*) untuk meredam multikolinearitas fitur (Bishop, 2006):
   $$\mathcal{L}_{\text{BCE}} = -\frac{1}{N} \sum_{i=1}^{N} \Big[ y_i \ln(\hat{p}_i) + (1 - y_i) \ln(1 - \hat{p}_i) \Big] + \frac{\lambda}{2} \|\mathbf{w}\|_2^2$$
   Secara teoretis, Regresi Logistik memiliki *bias* struktural tinggi apabila hubungan prediktor–risiko bersifat non-linier atau mengandung interaksi tajam (misalnya interaksi antara `loan_grade`, rasio utang-pendapatan, dan status kepemilikan rumah).

2. **Pohon Keputusan (*Decision Tree / CART*):**  
   Algoritma *Classification and Regression Trees* (CART) mempartisi ruang fitur secara rekursif menjadi region hiper-persegi panjang ortogonal (*axis-aligned splits*) (Breiman et al., 1984). Pemilihan fitur $f$ dan titik potong $s$ pada setiap simpul $t$ memaksimalkan penurunan impuritas (*Impurity Reduction*), yang diukur melalui **Gini Impurity** atau **Shannon Entropy**:
   $$\text{Gini}(t) = 1 - \sum_{c \in \{0,1\}} p_c^2, \qquad H(t) = -\sum_{c \in \{0,1\}} p_c \log_2(p_c)$$
   $$\Delta \text{Impurity}(t, f, s) = \text{Gini}(t) - \left(\frac{N_L}{N_t}\text{Gini}(t_L) + \frac{N_R}{N_t}\text{Gini}(t_R)\right)$$
   Meskipun mampu memodelkan batas keputusan non-linier secara alami tanpa asumsi distribusi, pohon keputusan tunggal bersifat tidak stabil terhadap perubahan kecil sampel latih (**varians tinggi / *high variance***) sehingga rentan *overfitting* (Breiman et al., 1984; Hastie et al., 2009).

3. **Random Forest (*Bagging Ensemble*):**  
   *Random Forest* menanggulangi varians ekstrem pohon tunggal dengan menggabungkan prinsip **Bootstrap Aggregating (Bagging)** dan pemilihan acak subset fitur ($m \approx \sqrt{d}$) di tiap pemecahan simpul (Breiman, 2001). Jika dibangun $B$ pohon terpisah dengan varians masing-masing $\sigma^2$ dan korelasi rata-rata antarpohon $\rho$, varians prediksi rata-rata *ensemble* menurun secara eksponensial terhadap komponen tidak berkorelasi:
   $$\text{Var}\!\left(\frac{1}{B}\sum_{b=1}^{B} h_b(\mathbf{x})\right) = \rho \sigma^2 + \frac{1 - \rho}{B}\sigma^2$$
   Pengacakan kandidat fitur efektif menurunkan $\rho$, menghasilkan estimator stabil dengan daya generalisasi kuat (Breiman, 2001; Lessmann et al., 2015).

4. **Gradient Boosting Decision Trees (`HistGradientBoosting`, `XGBoost`, `LightGBM`):**  
   Berbeda dari *Bagging* yang mereduksi varians melalui agregasi paralel pohon dalam (*deep trees*), *Gradient Boosting* melatih pohon dangkal secara **sekuensial dan aditif** dalam ruang fungsi guna menekan **bias** dengan menghampiri gradien negatif fungsi kerugian iterasi sebelumnya (Friedman, 2001):
   $$F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \nu \cdot h_m(\mathbf{x}), \qquad 0 < \nu \le 1$$
   - **XGBoost (*Extreme Gradient Boosting*):** Menggunakan pendekatan **ekspansi Taylor orde kedua** atas fungsi *loss* Log-Loss dengan turunan pertama $g_i = \partial_{\hat{y}^{(t-1)}}\ell(y_i, \hat{y}_i)$ dan turunan kedua (Hessian) $h_i = \partial^2_{\hat{y}^{(t-1)}}\ell(y_i, \hat{y}_i)$ disertai regularisasi struktural jumlah daun $\gamma T$ dan bobot daun $L_2$ (Chen & Guestrin, 2016):
     $$\tilde{\mathcal{L}}^{(t)} \approx \sum_{i=1}^{N} \left[ g_i h_t(\mathbf{x}_i) + \frac{1}{2} h_i h_t^2(\mathbf{x}_i) \right] + \gamma T + \frac{1}{2}\lambda \sum_{j=1}^{T} w_j^2, \qquad w_j^* = -\frac{\sum_{i \in I_j} g_i}{\sum_{i \in I_j} h_i + \lambda}$$
   - **HistGradientBoosting (`scikit-learn`):** Mempercepat komputasi pohon boosting dengan mendiskretisasi variabel numerik kontinu ke dalam $\le 255$ *histogram bins*, menurunkan kompleksitas pencarian titik pisah dari $O(N \log N)$ ke $O(n_{\text{bins}})$ dan memproses *missing values* secara native (Pedregosa et al., 2011).
   - **LightGBM (*Light Gradient Boosting Machine*):** Memperkenalkan dua inovasi kunci di atas arsitektur histogram: pertumbuhan pohon **Leaf-Wise (Best-First)** (memecah simpul daun dengan penurunan kerugian terbesar yang dikendalikan `num_leaves`) serta **GOSS (*Gradient-based One-Side Sampling*)** dan **EFB (*Exclusive Feature Bundling*)** sehingga meraih akurasi tinggi dengan waktu latih sangat efisien pada data tabular berskala besar (Ke et al., 2017).

### 3.3 Teori Evaluasi Imbalanced, Kalibrasi Isotonik, & *Cost-Sensitive Decision Thresholding*
1. **Evaluasi Kelas Tidak Seimbang (*Imbalanced Learning Metrics*):** Karena kelas gagal bayar hanya berjumlah 21,87%, metrik akurasi mentah dapat menyesatkan. Pengukuran wajib dilengkapi kurva **ROC-AUC** (kemampuan pemeringkatan diskriminatif di seluruh ambang batas) dan terutama **PR-AUC (*Precision–Recall Area Under Curve*)**, yang terbukti secara empiris lebih sensitif dan informatif terhadap lonjakan *False Positive* pada data timpang (Saito & Rehmsmeier, 2015).
2. **Kalibrasi Probabilitas Isotonik (*Isotonic Calibration*):** Model ensemble berbasis *tree boosting* cenderung mendorong skor mentah menjauhi $0$ dan $1$ (distorsi sigmoid), sehingga estimasi probabilitas tidak selalu mencerminkan frekuensi kejadian aktual (Niculescu-Mizil & Caruana, 2005). Melalui *Isotonic Regression* (*Pool Adjacent Violators Algorithm / PAVA*), skor dipetakan secara non-parametrik monoton naik agar meminimalkan **Brier Score**:
   $$\text{BS} = \frac{1}{N}\sum_{i=1}^{N} (\hat{p}_i - y_i)^2$$
3. ***Cost-Sensitive Decision Thresholding* (Aturan Risiko Bayes):** Alih-alih mengubah proporsi kelas data latih (*oversampling/undersampling*) yang justru merusak kalibrasi probabilitas posterior, pendekatan optimal adalah melatih model pada distribusi asli lalu menggeser ambang keputusan $\tau^*$ berdasarkan matriks biaya asimetris (Elkan, 2001):
   $$\tau^* = \arg\min_{\tau \in (0,1)} \Big( c_{\text{FN}} \cdot \text{FN}(\tau) + c_{\text{FP}} \cdot \text{FP}(\tau) \Big)$$
   Dengan asumsi kerugian kredit macet terhadap hilangnya peluang bunga adalah $c_{\text{FN}} : c_{\text{FP}} = 5 : 1$.


---

## 4. Metodologi Rekayasa Fitur, Arsitektur Pipeline, & Hyperparameter Tuning

### 4.1 Rekayasa Fitur Domain Keuangan Bebas Kebocoran
Seluruh baris duplikat (165) dan anomali usia ekstrem (5) dihapus sebelum pemisahan data, menghasilkan **32,411 baris bersih**. Selanjutnya ditambahkan empat variabel rasio deterministik (dapat dihitung baris per baris tanpa statistik agregat populasi):
1. `loan_to_income_calc` $= \text{loan\_amnt} / \text{person\_income}$ — mengukur proporsi eksakta beban pokok utang terhadap pendapatan tahunan untuk memperbaiki pembulatan dua desimal pada `loan_percent_income`.
2. `emp_stability_ratio` $= \text{person\_emp\_length} / \max(\text{person\_age} - 18, 1)$ — mengukur proporsi kesetiaan/stabilitas kerja pemohon sepanjang usia produktif dewasanya.
3. `interest_burden_ratio` $= (\text{loan\_amnt} \times \text{loan\_int\_rate} / 100) / \text{person\_income}$ — memodelkan beban pembayaran bunga tahunan relatif terhadap kapasitas pendapatan.
4. `cred_hist_to_age_ratio` $= \text{cb\_person\_cred\_hist\_length} / \text{person\_age}$ — menangkap kedewasaan riwayat kredit relatif terhadap usia kronologis pemohon.

### 4.2 Arsitektur Transformasi, Seleksi Model, & Hyperparameter Terbaik
Seluruh transformasi numerik (`SimpleImputer(strategy="median")`) dan kategorikal (`SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`) dibungkus di dalam `ColumnTransformer` + `Pipeline` `scikit-learn` (Pedregosa et al., 2011). Enam algoritma dievaluasi via **5-Fold Stratified Cross-Validation**. Kandidat juara (**LightGBM**) selanjutnya dioptimasi menggunakan `RandomizedSearchCV` dengan parameter terbaik berikut (CV ROC-AUC meningkat menjadi **0,9490**) sebelum dikalibrasi menggunakan *Isotonic Calibration* (`cv=5`):

| Hyperparameter LightGBM | Nilai Optimal Terpilih | Fungsi Pengendalian Bias–Variance |
| :--- | :---: | :--- |
| `subsample` | `0.9` | Fraksi baris acak per iterasi pohon untuk menekan korelasi error dan overfitting |
| `num_leaves` | `63` | Kapasitas maksimum simpul daun per pohon (strategi Leaf-Wise LightGBM) |
| `n_estimators` | `450` | Jumlah iterasi boosting aditif sekuensial |
| `min_child_samples` | `25` | Jumlah observasi minimum pada satu daun untuk mencegah split terhadap noise |
| `learning_rate` | `0.03` | Faktor penyusutan (shrinkage nu) kontribusi tiap pohon guna menstabilkan konvergensi |
| `colsample_bytree` | `0.75` | Fraksi acak fitur per pohon agar interaksi fitur lebih tergeneralisasi |

---

## 5. Hasil Eksperimen, Perhitungan Akurasi Data Uji, Analisis Kesalahan, & Explainable AI

### 5.1 Perbandingan Kinerja 6 Algoritma (5-Fold Stratified CV)

| Model | CV ROC-AUC | CV PR-AUC | CV F1 | CV Precision | CV Recall | CV Brier | Waktu Latih |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LightGBM | 0,9475 ± 0,0037 | 0,9041 ± 0,0053 | 0,8170 | 0,8527 | 0,7843 | 0,0631 | 4.56s |
| XGBoost | 0,9462 ± 0,0027 | 0,8998 ± 0,0039 | 0,8019 | 0,8143 | 0,7900 | 0,0697 | 3.83s |
| HistGradientBoosting | 0,9425 ± 0,0033 | 0,8961 ± 0,0041 | 0,8072 | 0,8355 | 0,7808 | 0,0694 | 7.5s |
| Random Forest | 0,9283 ± 0,0019 | 0,8764 ± 0,0009 | 0,7994 | 0,8684 | 0,7408 | 0,0749 | 21.73s |
| Decision Tree | 0,8969 ± 0,0020 | 0,8234 ± 0,0029 | 0,7663 | 0,8289 | 0,7150 | 0,0936 | 1.17s |
| Logistic Regression | 0,8778 ± 0,0039 | 0,7332 ± 0,0064 | 0,6469 | 0,5521 | 0,7810 | 0,1352 | 7.34s |

**Analisis Teoretis Hasil Benchmark:**  
Performa enam algoritma pada tabel di atas selaras dengan ekspektasi teoretis (Lessmann et al., 2015):
- **Logistic Regression** mencatat skor terendah (ROC-AUC **0,8778**, PR-AUC **0,7332**, Brier **0,1352**) karena kendala batas keputusan hiperbidang linier tidak mampu memodelkan interaksi tajam antara kategori `loan_grade`, `person_home_ownership`, dan rasio pinjaman.
- **Decision Tree** melonjak pada PR-AUC (**0,8234**) berkat partisi non-linier CART (Breiman et al., 1984), namun tertahan akibat varians tinggi pohon tunggal.
- **Random Forest** mereduksi varians tersebut lewat *Bagging* (Breiman, 2001) hingga ROC-AUC mencapai **0,9283** dan Brier membaik ke **0,0749**.
- Ketiga arsitektur **Gradient Boosting** menduduki peringkat teratas karena penekanan bias iteratif dan regularisasi daun (Friedman, 2001), dengan **LightGBM** (`ROC-AUC 0,9475 ± 0,0037`, `PR-AUC 0,9041`, `Brier 0,0631`) unggul berkat pertumbuhan pohon *Leaf-Wise* dan efisiensi *GOSS* (Ke et al., 2017).

![Benchmark 6 Model 5-Fold CV](figures/fig3_cv_model_benchmark.png)
*Gambar 3. Perbandingan skor 5-Fold CV ROC-AUC dan PR-AUC antar enam keluarga algoritma.*

### 5.2 Evaluasi Data Uji (*Hold-Out*), Kalibrasi Probabilitas, & Optimasi Threshold
Model juara **LightGBM** hasil *tuning* dan kalibrasi isotonik diuji pada **6,483 pengajuan uji** yang sama sekali terisolasi selama proses pelatihan:

| Skenario Ambang Batas | Threshold | ROC-AUC | PR-AUC | Brier | Akurasi | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Default Standar | 0,50 | 0,9479 | 0,9051 | 0,0521 | 93,52% | 96,90% | 72,71% | 83,08% |
| **Optimal F1-Score** | **0,45** | **0,9479** | **0,9051** | **0,0521** | **93,61%** | **96,48%** | **73,48%** | **83,43%** |
| Optimal Biaya Bisnis ($5:1$) | 0,15 | 0,9479 | 0,9051 | 0,0521 | 87,77% | 67,01% | 86,81% | 75,64% |


### 5.3 Matriks Konfusi Data Uji & Perhitungan Matematis Lengkap (3 Skenario Threshold)

Guna memastikan transparansi ilmiah penuh atas performa model **LightGBM** terkalibrasi pada **6,483 data uji (*out-of-sample*)**, dilakukan perhitungan manual langkah demi langkah dari seluruh sel Confusion Matrix pada ketiga ambang keputusan dan diverifikasi terhadap keluaran `scikit-learn` (Pedregosa et al., 2011).

#### A. Confusion Matrix pada Ambang Optimal F1 ($\tau = 0,45$)

| Aktual \ Prediksi Model | Prediksi `0` (Lancar) | Prediksi `1` (Gagal Bayar) | Total Aktual |
| :--- | :---: | :---: | :---: |
| **Aktual `0` (Lancar)** | **TN = 5,027** | **FP = 38** | 5,065 |
| **Aktual `1` (Gagal Bayar)** | **FN = 376** | **TP = 1,042** | 1,418 |
| **Total Prediksi** | 5,403 | 1,080 | **N = 6,483** |

**Penurunan Matematis Langkah demi Langkah pada $\tau = 0,45$:**

1. **Accuracy (Akurasi Total):** proporsi seluruh klasifikasi benar (lancar maupun gagal bayar) terhadap total observasi uji:
   $$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN} = \frac{1,042 + 5,027}{6,483} = \frac{6,069}{6,483} = 0,936141 \; (93,61\%) \quad [\text{sklearn: } 93,61\%]$$

2. **Precision (Positive Predictive Value):** keandalan sinyal saat model memprediksi pengajuan berisiko gagal bayar:
   $$\text{Precision} = \frac{TP}{TP + FP} = \frac{1,042}{1,042 + 38} = \frac{1,042}{1,080} = 0,964815 \; (96,48\%) \quad [\text{sklearn: } 96,48\%]$$

3. **Recall / Sensitivity (True Positive Rate):** proporsi debitur gagal bayar aktual yang berhasil dicegah sebelum pencairan:
   $$\text{Recall} = \frac{TP}{TP + FN} = \frac{1,042}{1,042 + 376} = \frac{1,042}{1,418} = 0,734838 \; (73,48\%) \quad [\text{sklearn: } 73,48\%]$$

4. **Specificity (True Negative Rate):** proporsi peminjam lancar aktual yang tetap memperoleh persetujuan kredit:
   $$\text{Specificity} = \frac{TN}{TN + FP} = \frac{5,027}{5,027 + 38} = \frac{5,027}{5,065} = 0,992498 \; (99,25\%) $$

5. **F1-Score (Rata-rata Harmonik Precision & Recall):**
   $$F_1 = \frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2 \times 0,964815 \times 0,734838}{0,964815 + 0,734838} = 0,834267 \; (83,43\%) \quad [\text{sklearn: } 83,43\%]$$

#### B. Verifikasi Perhitungan pada Ambang Standar ($\tau = 0,50$) & Optimal Biaya Bisnis ($\tau = 0,15$)
1. **Skenario Standar ($\tau = 0,50$):** $\text{TN} = 5,032, \text{FP} = 33, \text{FN} = 387, \text{TP} = 1,031$:
   - $\text{Accuracy} = (1,031 + 5,032) / 6,483 = 6,063 / 6,483 = 0,935215$ (**93,52%**).
   - $\text{Precision} = 1,031 / 1,064 = 0,968985$ (**96,90%**), $\text{Recall} = 1,031 / 1,418 = 0,727080$ (**72,71%**), $F_1 =$ **83,08%**.
   - $\text{Total Biaya} = 5(387) + 1(33) = 1,968$ unit.
2. **Skenario Optimal Biaya Bisnis ($\tau = 0,15$, rasio $\text{FN}:\text{FP} = 5:1$):** $\text{TN} = 4,459, \text{FP} = 606, \text{FN} = 187, \text{TP} = 1,231$:
   - $\text{Accuracy} = (1,231 + 4,459) / 6,483 = 5,690 / 6,483 = 0,877680$ (**87,77%**).
   - $\text{Precision} = 1,231 / 1,837 = 0,670114$ (**67,01%**), $\text{Recall} = 1,231 / 1,418 = 0,868124$ (**86,81%**), $\text{Specificity} = 4,459 / 5,065 =$ **88,04%**, $F_1 =$ **75,64%**.
   - $\text{Total Biaya} = 5(187) + 1(606) = 935 + 606 = 1,541$ unit.

Seluruh perhitungan manual pada ketiga ambang evaluasi terbukti **identik 100% (selisih 0,0000)** terhadap hasil fungsi evaluasi `scikit-learn`.


![Diagnostik Evaluasi Data Uji](figures/fig4_test_diagnostics.png)
*Gambar 4. Kurva ROC, Precision-Recall, Reliability Diagram sebelum vs sesudah kalibrasi isotonik, dan Confusion Matrix pada data uji.*

![Optimasi Threshold Biaya Bisnis](figures/fig5_threshold_cost_optimization.png)
*Gambar 5. Kurva optimasi decision threshold untuk meminimalkan kerugian bisnis asimetris sekaligus menjaga F1-Score.*

### 5.4 Analisis Kesalahan (*Error Analysis*) & Simulasi Dampak Finansial
Memahami konsekuensi operasional antara *False Positive* dan *False Negative* krusial dalam penerapan skoring kredit (Elkan, 2001):
- **Pada ambang optimal F1 ($\tau = 0,45$):** Model mempertahankan **Precision 96,48%** dengan hanya **38 kasus *False Positive*** dari 5,065 peminjam sehat (Specificity **99,25%**), artinya hampir seluruh peminjam baik tetap disetujui. Namun terdapat **376 kasus *False Negative*** yang masih lolos apabila tidak dilakukan penyesuaian batas biaya.
- **Pada ambang optimal biaya bisnis ($\tau = 0,15$):** Penurunan ambang batas menekan *False Negative* secara drastis hampir separuhnya (dari 376 menjadi hanya **187 kasus**; Recall melonjak dari **73,48%** ke **86,81%**), dengan kompensasi terkontrol berupa peningkatan pemeriksaan manual/penolakan (*FP*) ke 606 kasus.
- **Hasil Simulasi Ekonomi:**
  - Kebijakan naif menyetujui seluruh pengajuan menghasilkan total beban risiko **7,090 unit** ($5 \times 1,418$).
  - Kebijakan naif menolak seluruh pengajuan menghasilkan hilangnya peluang bisnis **5,065 unit** ($1 \times 5,065$).
  - Kebijakan berbantuan Machine Learning terkalibrasi menurunkan total biaya menjadi **1,541 unit** — **penghematan biaya risiko sebesar 78,27%**.

### 5.5 Studi Ablasi Kebocoran Domain (*Pre-Underwriting* vs *Full Underwriting*)
Dalam alur kerja perbankan nyata, fitur `loan_grade` dan `loan_int_rate` merupakan hasil penetapan analis/sistem *underwriting* internal pemberi pinjaman. Untuk menguji daya prediksi murni sebelum fitur internal tersebut terbentuk (*Pre-Underwriting*), model **LightGBM** dilatih ulang tanpa kedua fitur tersebut:
- **Performa *Pre-Underwriting* pada Data Uji ($\tau = 0,50$):** **ROC-AUC 0,9038**, **PR-AUC 0,8254**, **Brier Score 0,0806**, **Akurasi 89,63%**, Precision **95,05%**, Recall **55,50%**, dan F1-Score **70,08%** (`TN=5,024, FP=41, FN=631, TP=787`).
- **Interpretasi Ilmiah:** Selisih penurunan ROC-AUC sebesar `0,0441` membuktikan bahwa walaupun `loan_grade` dan suku bunga menyumbang sinyal risiko signifikan, fitur fundamental pemohon (`loan_to_income_calc`, pendapatan, status hunian, tujuan pinjaman, dan riwayat gagal bayar) tetap memiliki kekuatan prediktif tinggi pada tahap *pre-screening* awal.

### 5.6 Interpretabilitas Global & Lokal (*Explainable AI / TreeSHAP*)
Berlandaskan kerangka teori permainan kooperatif *SHapley Additive exPlanations* (SHAP) yang menjamin aksioma efisiensi, konsistensi, dan *missingness* (Lundberg & Lee, 2017), diidentifikasi sepuluh fitur dengan nilai rata-rata kontribusi absolut terbesar:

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

Fitur rekayasa `loan_to_income_calc` menempati peringkat pertama (`0,72073`), melampaui seluruh fitur mentah individu—membuktikan validitas *feature engineering* rasio beban utang terhadap kemampuan bayar.

![Kepentingan Fitur Global](figures/fig6_feature_importance.png)
*Gambar 6. Peringkat 12 fitur paling berpengaruh pada prediksi risiko kredit.*

![SHAP Beeswarm Plot](figures/fig7_shap_beeswarm.png)
*Gambar 7. SHAP Beeswarm Plot yang menunjukkan arah dan besarnya kontribusi nilai fitur terhadap probabilitas gagal bayar.*

---

## 6. Implementasi Aplikasi Prototipe untuk Pengguna Awam (`CekLayak AI`)

Model terkalibrasi diintegrasikan ke dalam aplikasi web **Streamlit** (`app/streamlit_app.py`) dengan tata letak *Obsidian & Champagne Gold* yang bebas emoji dan dirancang khusus agar intuitif bagi petugas kredit maupun masyarakat umum:
1. **Konversi Otomatis Rupiah (IDR) ↔ USD:** Pengguna mengisi penghasilan bulanan serta plafon pinjaman langsung dalam **Rupiah (IDR)** (dengan kurs default `Rp 16.000/USD`) atau beralih ke USD, sementara sistem menyelaraskan skalanya secara otomatis terhadap model terlatih.
2. **Keputusan Tiga Tingkat & *Bullet Risk Gauge*:** Mengklasifikasikan hasil ke dalam *Layak Disetujui (Risiko Rendah)*, *Perlu Tinjauan Manual (Risiko Sedang)*, dan *Tidak Disarankan (Risiko Tinggi)*.
3. **Penjelasan Faktor Risiko & Simulator *What-If*:** Menyajikan faktor pendorong vs penurun risiko secara lokal beserta rekomendasi konkret penurunan nominal pinjaman agar memenuhi batas toleransi.
4. **Analitik Portofolio (*Batch CSV Scoring*):** Memfasilitasi penilaian puluhan hingga ribuan pengajuan sekaligus dengan filter segmen risiko serta ekspor CSV.
5. **Stabilitas *Serving Runtime* Lintas-Platform:** Untuk menjamin keandalan eksekusi di Windows maupun container *cloud deployment* gratis tanpa risiko konflik DLL C++, artefak *serving* (`models/credit_risk_pipeline.joblib`) menggunakan `HistGradientBoostingClassifier` + *Isotonic Calibration* (ROC-AUC uji lokal **0,9421**, PR-AUC **0,8965**, Brier **0,0541**, Akurasi **93,55%** pada $\tau = 0,65$).

Hasil uji verifikasi pada tiga studi kasus simulasi:
- **Profil Risiko Rendah** (usia 34 tahun, pendapatan tinggi, KPR rumah, pinjaman kecil Grade A): probabilitas gagal bayar **0,86%** (*Layak Disetujui*).
- **Profil Perbatasan (*Borderline*)** (usia 27 tahun, menyewa, Grade C, rasio utang moderat): probabilitas gagal bayar **19,27%** (*Tinjauan / Pengawasan Terukur*).
- **Profil Risiko Tinggi** (menyewa, riwayat gagal bayar tercatat `Y`, pinjaman medis Grade E rasio utang > 31%): probabilitas gagal bayar **100,00%** (*Risiko Tinggi / Tidak Disarankan*).

---

## 7. Kesimpulan, Keterbatasan, & Rekomendasi Pengembangan

### 7.1 Kesimpulan
1. Pipeline *end-to-end* berhasil mentransformasikan data kredit mentah berisi duplikat, nilai hilang, dan anomali usia/lama kerja menjadi model klasifikasi terkalibrasi berbasis **LightGBM** dengan **ROC-AUC uji 0,9479**, **PR-AUC 0,9051**, **Brier Score 0,0521**, serta **Akurasi uji 93,61%** dan **F1-Score 83,43%** yang terbukti identik 100% melalui pembuktian matematis Confusion Matrix.
2. Kombinasi *Isotonic Calibration* dan optimasi *cost-sensitive thresholding* ($\text{FN}:\text{FP} = 5:1$) terbukti menekan eksposur biaya risiko hingga **78,27%** dibanding kebijakan naif menyetujui seluruh pengajuan.
3. Uji ablasi membuktikan reliabilitas model pada skenario *pre-underwriting* (**ROC-AUC 0,9038**), dan aplikasi web **CekLayak AI** berhasil menjembatani hasil riset eksperimental menjadi instrumen evaluasi kredit praktis yang transparan dan ramah pengguna awam.

### 7.2 Keterbatasan & Arah Pengembangan Lanjutan
Dataset sumber merepresentasikan profil debitur biro kredit berbahasa Inggris dalam denominasi USD. Sebelum implementasi komersial penuh pada perbankan atau koperasi di Indonesia, disarankan melakukan pelatihan ulang (*domain adaptation*) menggunakan data historis kredit domestik (misalnya data internal SLIK OJK yang teranonimisasi), menerapkan pemantauan *data/concept drift* secara berkala, serta mempertahankan prinsip *human-in-the-loop* pada zona keputusan perbatasan.

---

## Daftar Pustaka

1. Bishop, C. M. (2006). Pattern Recognition and Machine Learning. Springer.
2. Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5-32.
3. Breiman, L., Friedman, J., Stone, C. J., & Olshen, R. A. (1984). Classification and Regression Trees. Wadsworth.
4. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 785-794.
5. Elkan, C. (2001). The Foundations of Cost-Sensitive Learning. Proceedings of the 17th International Joint Conference on Artificial Intelligence (IJCAI), 973-978.
6. Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. The Annals of Statistics, 29(5), 1189-1232.
7. Hastie, T., Tibshirani, R., & Friedman, J. (2009). The Elements of Statistical Learning: Data Mining, Inference, and Prediction (2nd ed.). Springer.
8. Hosmer, D. W., Lemeshow, S., & Sturdivant, R. X. (2013). Applied Logistic Regression (3rd ed.). John Wiley & Sons.
9. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. Advances in Neural Information Processing Systems (NeurIPS), 30.
10. Lao Tse. (2020). Credit Risk Dataset [Dataset]. Kaggle. https://www.kaggle.com/datasets/laotse/credit-risk-dataset
11. Lessmann, S., Baesens, B., Seow, H. V., & Thomas, L. C. (2015). Benchmarking state-of-the-art classification algorithms for credit scoring: An update of research. European Journal of Operational Research, 247(1), 124-136.
12. Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. Advances in Neural Information Processing Systems (NeurIPS), 30.
13. Niculescu-Mizil, A., & Caruana, R. (2005). Predicting Good Probabilities with Supervised Learning. Proceedings of the 22nd International Conference on Machine Learning (ICML), 625-632.
14. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825-2830.
15. Saito, T., & Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. PLOS ONE, 10(3), e0118432.
