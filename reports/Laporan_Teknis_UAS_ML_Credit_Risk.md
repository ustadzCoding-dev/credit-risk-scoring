# PEMODELAN PENILAIAN KELAYAKAN KREDIT MENGGUNAKAN ALGORITMA GRADIENT BOOSTING DAN OPTIMASI BIAYA RISIKO

**LAPORAN MINI CAPSTONE PROJECT | Ujian Akhir Semester (UAS) Mata Kuliah Machine Learning**  
**Judul Proyek:** Rancang Bangun Aplikasi Underwriting FinTech CekLayak AI dengan Interpretasi SHAP  
**Tema:** Financial Technology (FinTech): Prediksi Risiko Kredit & Kelayakan Pinjaman  
**Jenis Permasalahan:** Supervised Binary Classification (Klasifikasi Biner Terawasi)  
**Penulis / Peneliti:** Afrizal Ilza Munadhif (`NIM: 231240001420`)  
**Program Studi / Institusi:** UNISNU Jepara  
**Dataset Sumber:** `laotse/credit-risk-dataset (N = 32,581 observasi)`  
**Lingkungan Eksperimen:** Kaggle Notebook (`afrizalilzamunadhif/uas-ml-credit-risk-scoring`) & Prototipe Streamlit  
**Tahun Akademik:** 2026

---

## ABSTRAK

Pengelolaan risiko kredit (*credit risk underwriting*) pada sektor perbankan, koperasi simpan pinjam, maupun platform *FinTech lending* menuntut sistem penilaian yang mampu memisahkan calon debitur lancar dan berisiko gagal bayar secara akurat, terkalibrasi secara probabilistik, serta transparan bagi pengambil keputusan non-teknis. Penelitian ini merancang dan menguji pipeline Machine Learning *end-to-end* pada *Credit Risk Dataset* (32,581 observasi mentah; 12 atribut), dimulai dari audit kualitas data forensik yang menyingkirkan 165 baris duplikat serta 5 anomali usia ekstrem hingga membentuk himpunan bersih berjumlah 32,411 baris (21,87% gagal bayar). Sebanyak empat fitur rasio keuangan deterministik bebas *data leakage* direkayasa dan dipadukan ke dalam `ColumnTransformer` dengan imputasi median khusus fold latih serta penskalaan `RobustScaler` yang diterapkan secara selektif hanya pada model linier `Logistic Regression`. Evaluasi komparatif terhadap enam keluarga algoritma menggunakan *5-Fold Stratified Cross-Validation* menunjukkan **LightGBM** sebagai model terbaik (CV ROC-AUC 0,9490 pasca-tuning `RandomizedSearchCV`). Setelah kalibrasi probabilitas isotonik, pengujian pada data *hold-out* ($N = 6.483$) menghasilkan **ROC-AUC 0,9479**, **PR-AUC 0,9051**, dan **Brier Score 0,0521**, dengan **Akurasi 93,61%** serta **F1-Score 83,43%** pada ambang optimal F1 ($\tau = 0,45$). Penerapan *cost-sensitive thresholding* untuk rasio kerugian asimetris $\text{FN}:\text{FP} = 5:1$ ($\tau = 0,15$) menekan total eksposur kerugian finansial sebesar **78,27%**, sementara uji ablasi *pre-underwriting* tanpa `loan_grade` dan `loan_int_rate` tetap mempertahankan **ROC-AUC 0,9038**. Seluruh model dan penjelasan lokal **TreeSHAP** berhasil diimplementasikan ke dalam prototipe web **CekLayak AI** berbahasa Indonesia lengkap dengan konversi mata uang **IDR ↔ USD**.

**Kata Kunci:** Risiko Kredit, Klasifikasi Biner, *LightGBM*, Kalibrasi Isotonik, *Cost-Sensitive Learning*, *Explainable AI (SHAP)*, *CekLayak AI*.

## ABSTRACT

Effective credit risk underwriting across banking institutions, credit cooperatives, and digital lending platforms requires predictive models that are both statistically calibrated and operationally interpretable for non-technical loan officers. This study develops an end-to-end Machine Learning pipeline on the public *Credit Risk Dataset* (32,581 raw records; 12 attributes). Forensic data auditing removed 165 exact duplicates and 5 impossible age outliers, yielding 32,411 clean records with a 21.87% default prevalence. Four deterministic, leak-free financial ratios were engineered inside a `scikit-learn` `ColumnTransformer` combining fold-isolated median imputation, one-hot encoding, and selective `RobustScaler` normalization restricted strictly to `Logistic Regression`. Five-fold stratified cross-validation across six classification families identified **LightGBM** as the leading architecture (tuned CV ROC-AUC 0,9490). Following isotonic probability calibration, out-of-sample hold-out evaluation ($N = 6,483$) achieved **ROC-AUC 0,9479**, **PR-AUC 0,9051**, **Brier Score 0,0521**, **Accuracy 93,61%**, and **F1-Score 83,43%** at $\tau = 0,45$. Cost-sensitive threshold optimization under a 5:1 asymmetric loss ratio ($\tau = 0,15$) reduced simulated expected credit loss by **78,27%**, while a pre-underwriting ablation study excluding `loan_grade` and `loan_int_rate` preserved **ROC-AUC 0,9038**. The pipeline is deployed in the **CekLayak AI** interactive Streamlit web application with automatic **IDR ↔ USD** currency conversion and local TreeSHAP risk attributions.

**Keywords:** Credit Default Prediction, Binary Classification, *LightGBM*, Isotonic Calibration, Cost-Sensitive Thresholding, *TreeSHAP*, *CekLayak AI*.

## RINGKASAN EKSEKUTIF

Ringkasan eksekutif berikut menyajikan ikhtisar kuantitatif pencapaian utama proyek **CekLayak AI** mulai dari volume kurasi data hingga dampak ekonomi operasional pada skenario pengujian *out-of-sample*.

**Tabel 1. Ringkasan Eksekutif Indikator Kunci Kinerja dan Dampak Bisnis CekLayak AI**

| Dimensi Evaluasi | Hasil Kuantitatif Terverifikasi | Keterangan Teknis & Bisnis |
| :--- | :--- | :--- |
| Kurasi Data Mentah → Bersih | 32,581 → 32,411 baris | Menghapus 165 duplikat & 5 anomali usia; menullifikasi 2 lama kerja > 60 thn. |
| Pembagian Data (*Stratified 80:20*) | 25,928 Latih / 6,483 Uji | Rasio gagal bayar terjaga identik 21,87% di kedua partisi (`random_state=42`). |
| Algoritma Terbaik (*Kaggle Benchmark*) | LightGBM (*Tuned + Isotonic*) | 5-Fold CV ROC-AUC 0,9490 setelah penyetelan `RandomizedSearchCV`. |
| Performa Uji (*Rank & Calibration*) | ROC-AUC 0,9479 | PR-AUC 0,9051 | Brier Score 0,0521 menunjukkan probabilitas risiko sangat terkalibrasi. |
| Performa Uji (Threshold F1 = 0,45) | Akurasi 93,61% | F1 83,43% | Precision 96,48%, Recall 73,48%, Specificity 99,25%. |
| Dampak Ekonomi (Cost 5:1, thr = 0,15) | Biaya Turun 78,27% | Menekan eksposur kerugian dari 7,090 (*approve all*) menjadi 1,541 unit. |
| Ketahanan Fitur (*Pre-Underwriting*) | Ablasi ROC-AUC 0,9038 | Tetap kuat tanpa atribut internal bank (`loan_grade` & `loan_int_rate`). |

## BAB I: Pendahuluan

### 1.1 Latar Belakang dan Urgensi Permasalahan

Intermediasi kredit merupakan jantung profitabilitas perbankan komersial, lembaga keuangan mikro, koperasi simpan pinjam, serta platform *Financial Technology* (*FinTech*) *peer-to-peer lending*. Di Indonesia maupun pasar global, ekspansi penyaluran kredit ritel menuntut kecepatan persetujuan sekaligus kedisiplinan pengendalian risiko gagal bayar (*default risk*). Ketika proses penyaringan pengajuan pinjaman masih bergantung pada aturan heuristik statis (misalnya ambang batas tunggal rasio utang terhadap gaji) atau penilaian subjektif komite kredit, lembaga penyalur dana menghadapi dua bentuk kegagalan ekonomi yang saling bertentangan namun sama-sama merugikan (Thomas et al., 2017; Siddiqi, 2017).

Bentuk kesalahan pertama adalah **kesalahan lolosnya peminjam berisiko (*False Negative*)**, yakni menyetujui permohonan kredit yang pada akhirnya gagal bayar (*Non-Performing Loan / NPL*). Satu kejadian gagal bayar bukan hanya menghilangkan potensi pendapatan bunga, melainkan juga menggerus pokok pinjaman, membebani biaya pencadangan (*loan loss provisioning*), dan menguras sumber daya penagihan (Khandani et al., 2010). Sebaliknya, bentuk kesalahan kedua adalah **penolakan calon peminjam yang layak (*False Positive*)**, yang berujung pada hilangnya margin pendapatan bunga serta terhambatnya inklusi keuangan bagi masyarakat produktif. Dalam praktik manajemen risiko perbankan, kerugian akibat satu *False Negative* umumnya berlipat ganda dibanding biaya peluang satu *False Positive*, yang pada kajian ini dimodelkan secara konservatif pada rasio asimetris $\text{FN} : \text{FP} = 5 : 1$ (Elkan, 2001).

Selain persoalan ketidakseimbangan biaya, data aplikasi kredit dunia nyata sering kali mengandung distribusi pendapatan yang sangat menceng ke kanan (*right-skewed*), nilai hilang pada suku bunga historis atau masa kerja, duplikasi entri sistemik, serta anomali pencatatan fisiologis seperti usia atau lama bekerja yang mustahil secara biologis. Apabila anomali dan statistik populasi tersebut tidak ditangani secara disiplin di dalam *pipeline* yang terisolasi dari himpunan data uji, model berpotensi mengalami kebocoran data (*data leakage*) dan menghasilkan estimasi performa semu saat diterapkan ke nasabah baru (Kaufman et al., 2012).

Lebih jauh lagi, lembaga keuangan modern maupun regulator jasa keuangan menuntut aspek keterjelasan (*explainability*) pada setiap keputusan otomatis (Bhatore et al., 2020; Bussmann et al., 2021). Staf analis kredit dan calon nasabah di lapangan, khususnya pengguna non-teknis di Indonesia yang bertransaksi dalam satuan Rupiah (IDR), tidak cukup hanya diberi label biner 'Ditolak' atau 'Disetujui'. Mereka membutuhkan skor probabilitas gagal bayar yang terkalibrasi jujur, penjabaran faktor pendorong utama keputusan tersebut, serta rekomendasi simulasi *What-If* mengenai berapa plafon pinjaman aman agar pengajuan dapat dipertimbangkan.

### 1.2 Identifikasi Masalah dan Rumusan Masalah

Berdasarkan latar belakang tersebut, permasalahan dalam proyek ini diformulasikan sebagai tugas ***Supervised Binary Classification*** (*klasifikasi biner terawasi*) untuk memprediksi status kelayakan kredit (`loan_status` $\in \{0, 1\}$, dengan `0` berarti Lancar dan `1` berarti Gagal Bayar) berdasarkan kombinasi karakteristik demografis, kapabilitas finansial, riwayat biro kredit, serta struktur pinjaman. Secara operasional, penelitian ini diarahkan untuk menjawab lima pertanyaan penelitian utama berikut:

1. Bagaimana melakukan audit forensik kualitas data mentah pada *Credit Risk Dataset*, membersihkan duplikat serta anomali mustahil, dan merancang fitur rasio keuangan serta prapemrosesan yang 100% bebas *data leakage*?
2. Algoritma klasifikasi mana di antara enam keluarga model (*Logistic Regression*, *Decision Tree*, *Random Forest*, *HistGradientBoosting*, *XGBoost*, dan *LightGBM*) yang memberikan keseimbangan daya diskriminasi (*ROC-AUC*, *PR-AUC*), kalibrasi (*Brier Score*), dan stabilitas tertinggi pada validasi silang 5-fold?
3. Bagaimana pembuktian matematis akurasi, *precision*, *recall*, *specificity*, dan *F1-Score* model terpilih pada data uji *hold-out* ($N = 6.483$), serta sejauh mana kalibrasi isotonik dan optimasi ambang keputusan berbasis biaya ($\text{FN}:\text{FP} = 5:1$) mampu menekan kerugian finansial dibanding kebijakan naif?
4. Seberapa tangguh model apabila atribut penentuan harga internal pemberi pinjaman (`loan_grade` dan `loan_int_rate`) dihilangkan dalam skenario uji ablasi *pre-underwriting*?
5. Bagaimana mengemas model terkalibrasi, atribusi lokal *TreeSHAP*, konversi **IDR ↔ USD**, dan simulator *What-If* ke dalam aplikasi web prototipe **CekLayak AI** yang siap digunakan oleh orang awam?

### 1.3 Batasan Masalah dan Asumsi Ekonomi

Agar eksperimen tetap terfokus, terukur, dan dapat direproduksi secara ilmiah, penelitian ini menetapkan batasan ruang lingkup dan asumsi berikut:

- **Cakupan Data:** Menggunakan dataset publik *Credit Risk Dataset* (`laotse/credit-risk-dataset`; Lao Tse, 2020) sebanyak 32,581 observasi awal dengan denominasi asli mata uang Dolar Amerika Serikat (USD).
- **Konversi Mata Uang Prototipe:** Aplikasi prototipe menggunakan kurs referensi default Rp 16.000 per USD (`DEFAULT_USD_TO_IDR = 16_000`) untuk menerjemahkan input penghasilan bulanan dan plafon pinjaman ke dalam skala fitur pelatihan model secara konsisten.
- **Asumsi Matriks Biaya Risiko:** Rasio kerugian ditetapkan $c_{\text{FN}} = 5{,}0$ unit untuk meloloskan kredit gagal bayar dan $c_{\text{FP}} = 1{,}0$ unit untuk penolakan peminjam sehat, merujuk prinsip asimetri risiko kredit konsumen tanpa memperhitungkan tingkat pemulihan agunan (*recovery rate*) spesifik.
- **Sinkronisasi Runtime Lintas-Platform:** Eksperimen seleksi 6 algoritma, tuning, dan evaluasi resmi dijalankan penuh di Kaggle Cloud dengan juara **LightGBM** (`CV ROC-AUC 0,9490`), sedangkan bundel *serving* aplikasi web lokal disinkronkan memakai `HistGradientBoostingClassifier` + kalibrasi isotonik (`ROC-AUC lokal 0,9421`) guna menghindari ketidakstabilan pustaka DLL eksternal pada sistem operasi Windows.

### 1.4 Tujuan Penelitian

1. Membangun *pipeline* prapemrosesan data kredit yang bersih, teraudit, dan bebas kebocoran informasi melalui imputasi terisolasi serta rekayasa empat fitur rasio keuangan deterministik.
2. Melakukan *benchmarking* objektif enam algoritma klasifikasi melalui *5-Fold Stratified Cross-Validation*, dilanjutkan dengan penyetelan hiperparameter (`RandomizedSearchCV`) dan kalibrasi probabilitas isotonik.
3. Membuktikan seluruh metrik klasifikasi (*Confusion Matrix, Accuracy, Precision, Recall, Specificity, F1-Score, ROC-AUC, PR-AUC, Brier Score*) pada data uji serta memvalidasi pengurangan kerugian ekonomi dan ketahanan studi ablasi *pre-underwriting*.
4. Menghadirkan prototipe sistem pendukung keputusan berbasis web (**CekLayak AI**) yang memiliki antarmuka profesional tanpa emoji, dukungan input IDR/USD, fitur penjelasan SHAP lokal, *What-If recommendation*, serta skoring *batch* CSV.

### 1.5 Manfaat Teoretis dan Praktis

**Manfaat Teoretis / Akademis:** Memberikan dokumentasi metodologis lengkap mengenai integrasi pembelajaran terawasi bebas kebocoran data, penskalaan selektif antar-keluarga algoritma (`RobustScaler` pada model linier vs pohon keputusan invarian skala), kalibrasi isotonik, dan penggeseran ambang keputusan berbasis teori keputusan Bayes pada data kredit tidak seimbang. **Manfaat Praktis / Industri:** Menyediakan alat bantu *pre-screening* kredit siap pakai bagi staf analis kredit, koperasi, maupun pelaku *FinTech* pemula guna mempercepat pemrosesan aplikasi berisiko rendah sekaligus memfokuskan verifikasi manual pada pemohon berisiko tinggi.

### 1.6 Sistematika Penulisan Laporan

Laporan ini disusun ke dalam enam bab terstruktur: **BAB I Pendahuluan** menguraikan latar belakang, rumusan masalah, batasan, tujuan, dan manfaat proyek; **BAB II Landasan Teori dan Studi Literatur** membahas formulasi matematis keenam algoritma, kalibrasi, SHAP, serta tinjauan tujuh riset terdahulu; **BAB III Metodologi Penelitian** memaparkan kamus data, audit kualitas, EDA komparatif antar-kelas, rekayasa fitur, dan strategi pemisahan data; **BAB IV Implementasi dan Eksperimen** menjelaskan arsitektur kode modular, spesifikasi parameter, tuning, prototipe Streamlit, dan uji `pytest`; **BAB V Hasil, Evaluasi, dan Pembahasan** menyajikan pembuktian matematis pada tiga ambang batas, simulasi biaya lima skenario, uji ablasi, interpretasi SHAP dan tiga kasus profil, serta tata kelola *Model Card*; dan **BAB VI Kesimpulan dan Saran** merangkum temuan kunci beserta rekomendasi pengembangan lanjutan.

## BAB II: Landasan Teori dan Studi Literatur

### 2.1 Kerangka Supervised Binary Classification, Empirical Risk Minimization, dan Bias–Variance Tradeoff

Dalam kerangka pembelajaran terawasi (*supervised learning*) untuk skoring kredit, disediakan himpunan data observasi historis berlabel $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^{N}$, dengan $\mathbf{x}_i \in \mathbb{R}^{d}$ merepresentasikan vektor fitur pemohon serta struktur pinjaman berdimensi $d$, dan $y_i \in \{0, 1\}$ merupakan label target biner (`0` = pinjaman lunas lancar, `1` = pinjaman gagal bayar). Tujuan utama pemodelan adalah mengestimasi fungsi hipotesis parametrik atau non-parametrik $h_\theta(\mathbf{x}) \approx P(y = 1 \mid \mathbf{x})$ melalui prinsip ***Regularized Empirical Risk Minimization (ERM)*** (Bishop, 2006; Hastie et al., 2009):

$$\min_{\theta} \; \frac{1}{N} \sum_{i=1}^{N} \ell\!\big(y_i, h_\theta(\mathbf{x}_i)\big) + \Omega(\theta) \qquad \text{(1)}$$

Suku pertama $\ell(y_i, h_\theta(\mathbf{x}_i))$ mengukur kesesuaian prediksi model terhadap label aktual pada himpunan latih, sedangkan suku regularisasi $\Omega(\theta)$ menghukum kompleksitas model yang berlebihan. Pengendalian $\Omega(\theta)$ krusial untuk menjaga keseimbangan ***bias–variance tradeoff***: model yang terlalu kaku memiliki bias tinggi (*underfitting*) sehingga gagal menangkap pola non-linier interaksi pendapatan dan suku bunga, sedangkan model yang terlalu fleksibel tanpa kendali daun atau regularisasi mengalami varians tinggi (*overfitting*) dan menurun performanya saat memprediksi pemohon baru di luar sampel (Hastie et al., 2009).

### 2.2 Taksonomi Data Leakage dan Teori Prapemrosesan Data Tabular

Kebocoran data (*data leakage*) didefinisikan oleh Kaufman et al. (2012) sebagai masuknya informasi tentang target prediksi ke dalam proses pelatihan model yang secara kausal atau operasional tidak tersedia saat inferensi dunia nyata dilakukan. Dalam praktiknya, kebocoran terbagi menjadi dua kategori utama: (a) ***Target Leakage***, yakni penggunaan fitur pasca-kejadian atau fitur pembentuk label yang mencerminkan hasil akhir pinjaman, dan (b) ***Train–Test Contamination***, yakni penghitungan statistik prapemrosesan (seperti nilai tengah imputasi atau parameter penskalaan) pada keseluruhan dataset sebelum pemisahan latih–uji, maupun adanya baris duplikat identik yang tersebar di kedua himpunan data.

Untuk mencegah kontaminasi statistik, seluruh transformasi prapemrosesan harus dibungkus dalam `Pipeline` dan `ColumnTransformer` milik `scikit-learn` sehingga seluruh parameter transformasi diestimasi (*fit*) semata-mata pada *fold* data latih lalu diterapkan (*transform*) pada data validasi atau uji (Pedregosa et al., 2011). Pada variabel finansial yang menceng kanan (*right-skewed*) seperti pendapatan tahunan (`person_income`) dan suku bunga (`loan_int_rate`), imputasi menggunakan ***median*** jauh lebih tahan terhadap nilai ekstrem (*outlier*) dibandingkan rata-rata aritmetika (Hastie et al., 2009). Selanjutnya, fitur kategorikal nominal dan ordinal ditransformasikan menjadi vektor indikator biner melalui `OneHotEncoder(handle_unknown='ignore')`.

Aspek normalisasi fitur numerik harus disesuaikan secara teoretis terhadap struktur induktif algoritma. Pada model linier berpenalti $L_2$ seperti Regresi Logistik, penskalaan fitur wajib dilakukan agar penalti koefisien bekerja adil tanpa bias satuan mata uang USD vs persentase bunga. Penelitian ini memilih **`RobustScaler`** yang memusatkan data berdasarkan *median* ($Q_2$) dan membagi dengan rentang antarkuartil (*Interquartile Range*, $\text{IQR} = Q_3 - Q_1$):

$$x'_{ij} = \frac{x_{ij} - Q_2(\mathbf{x}_{\cdot j})}{Q_3(\mathbf{x}_{\cdot j}) - Q_1(\mathbf{x}_{\cdot j})} \qquad \text{(2)}$$

Berbeda dengan `StandardScaler` yang rata-rata dan simpangan bakunya mudah terdistorsi oleh pendapatan miliarder (hingga USD 2,04 juta pada dataset), `RobustScaler` menjaga distribusi mayoritas peminjam kelas menengah tetap proporsional. Sebaliknya, pada kelima algoritma berbasis pohon keputusan (*CART, Random Forest, HistGradientBoosting, XGBoost, LightGBM*), penskalaan numerik **tidak diterapkan** (`scale_numeric=False`) karena pencarian titik potong $x_j \le s$ pada pohon keputusan bersifat invarian terhadap transformasi monotonik (Hastie et al., 2009).

### 2.3 Landasan Matematis Enam Keluarga Algoritma Klasifikasi

Merujuk studi pembandingan empiris lintas algoritma pada riset skoring kredit (Baesens et al., 2003; Lessmann et al., 2015), penelitian ini membandingkan enam algoritma dari tiga paradigma utama: model linier parametrik, pohon tunggal, *bagging ensemble*, dan tiga arsitektur *gradient boosting* modern.

**2.3.1 Regresi Logistik (*Logistic Regression*)**

Regresi Logistik memodelkan hubungan linier antara vektor fitur pemohon $\mathbf{x}$ dan logaritma rasio peluang (*log-odds*) kegagalan bayar, kemudian memetakan nilai kontinu tersebut ke dalam interval probabilitas $(0, 1)$ menggunakan fungsi logistik **Sigmoid** (Hosmer et al., 2013):

$$\eta(\mathbf{x}) = \mathbf{w}^T \mathbf{x} + b, \qquad \hat{p}(\mathbf{x}) = \sigma(\eta) = \frac{1}{1 + e^{-(\mathbf{w}^T\mathbf{x} + b)}} \qquad \text{(3)}$$

Vektor bobot $\mathbf{w}$ dan intersep $b$ diestimasi melalui *Maximum Likelihood Estimation* dengan meminimalkan fungsi kerugian *Binary Cross-Entropy* berpenalti regularisasi $L_2$ yang bersifat konveks global serta pembobotan kelas seimbang (*balanced class weights*) (Bishop, 2006; Hosmer et al., 2013):

$$\mathcal{L}_{\text{BCE}}(\mathbf{w}, b) = -\frac{1}{N} \sum_{i=1}^{N} w_{y_i} \Big[ y_i \ln(\hat{p}_i) + (1 - y_i)\ln(1 - \hat{p}_i) \Big] + \frac{1}{2C}\|\mathbf{w}\|_2^2 \qquad \text{(4)}$$

**2.3.2 Pohon Keputusan (*Decision Tree / CART*)**

Algoritma *Classification and Regression Trees (CART)* mempartisi ruang fitur secara rekursif menjadi himpunan region persegi panjang ortogonal (*axis-aligned regions*) yang mampu menangkap aturan interaksi non-linier, seperti gabungan peringkat kredit rendah dan rasio utang tinggi (Breiman et al., 1984). Pada setiap simpul $t$, pemilihan fitur $f$ dan ambang pisah $s$ ditentukan untuk memaksimalkan penurunan ketidakmurnian kelas menggunakan **Gini Impurity** atau **Shannon Entropy**:

$$\text{Gini}(t) = 1 - \sum_{c \in \{0,1\}} p_{t,c}^2, \qquad \Delta\text{Gini}(t, f, s) = \text{Gini}(t) - \left(\frac{N_L}{N_t}\text{Gini}(t_L) + \frac{N_R}{N_t}\text{Gini}(t_R)\right) \qquad \text{(5)}$$

Meskipun sangat mudah dipahami sebagai pohon aturan, satu pohon keputusan tunggal memiliki stabilitas rendah (*high variance*) terhadap sedikit perubahan data latih sehingga rawan mengalami *overfitting* apabila kedalaman pohon tidak dibatasi (Breiman et al., 1984; Hastie et al., 2009).

**2.3.3 Random Forest (*Bagging Ensemble*)**

Untuk mengatasi kelemahan varians tinggi pada CART, Breiman (2001) memperkenalkan **Random Forest** yang menggabungkan dua sumber pengacakan independen: (1) ***Bootstrap Aggregating (Bagging)*** dengan melatih $B$ pohon pada cuplikan *bootstrap* berbeda, dan (2) ***Random Feature Subspacing*** dengan hanya menguji $m \approx \sqrt{d}$ fitur kandidat di setiap percabangan simpul guna mendekorelasikan struktur pohon. Bila tiap pohon memiliki varians $\sigma^2$ dan korelasi berpasangan rata-rata antar-pohon $\rho$, maka varians prediksi rata-rata *ensemble* tereduksi menurut persamaan (Breiman, 2001):

$$\text{Var}\!\left(\frac{1}{B}\sum_{b=1}^{B} h_b(\mathbf{x})\right) = \rho\sigma^2 + \frac{1 - \rho}{B}\sigma^2 \qquad \text{(6)}$$

**2.3.4 Histogram-Based Gradient Boosting (`HistGradientBoosting`)**

Berbeda dari *Bagging* yang melatih pohon secara paralel untuk menekan varians, paradigma ***Gradient Boosting*** melatih pohon dangkal (*weak learners*) secara aditif dan sekuensial guna menekan **bias** dengan memprediksi gradien negatif fungsi kerugian iterasi sebelumnya (Friedman, 2001):

$$F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \nu \cdot h_m(\mathbf{x}), \qquad 0 < \nu \le 1 \qquad \text{(7)}$$

Implementasi `HistGradientBoostingClassifier` pada `scikit-learn` (terinspirasi langsung oleh arsitektur *LightGBM*) mendiskretisasi seluruh fitur numerik kontinu ke dalam paling banyak $K \le 255$ bin kuantil (*integer-valued histogram bins*), memangkas kompleksitas pencarian titik pisah optimal dari $O(N \cdot d)$ menjadi $O(K \cdot d)$ sekaligus mendukung penanganan nilai hilang secara *native* tanpa memerlukan pustaka C++ eksternal di luar `scikit-learn` (Pedregosa et al., 2011).

**2.3.5 Extreme Gradient Boosting (`XGBoost`)**

**XGBoost** (*eXtreme Gradient Boosting*) menyempurnakan kerangka *gradient boosting* klasik dengan meminimalkan fungsi objektif terregularisasi pada iterasi ke-$t$ menggunakan **ekspansi deret Taylor orde kedua** yang mencakup gradien orde pertama $g_i = \partial_{\hat{y}^{(t-1)}}\ell$ dan turunan kedua (Hessian) $h_i = \partial^2_{\hat{y}^{(t-1)}}\ell$ (Chen & Guestrin, 2016):

$$\tilde{\mathcal{L}}^{(t)} \approx \sum_{i=1}^{N} \left[ g_i f_t(\mathbf{x}_i) + \frac{1}{2} h_i f_t^2(\mathbf{x}_i) \right] + \gamma T + \frac{1}{2}\lambda \sum_{j=1}^{T} w_j^2, \qquad w_j^* = -\frac{\sum_{i \in I_j} g_i}{\sum_{i \in I_j} h_i + \lambda} \qquad \text{(8)}$$

Keberadaan suku penalti kompleksitas jumlah daun $\gamma T$ serta bobot daun kuadrat $\frac{1}{2}\lambda \sum w_j^2$ memberikan kontrol struktural yang jauh lebih presisi terhadap pertumbuhan pohon berlebih serta mendukung penyeimbangan bobot kelas melalui `scale_pos_weight` (Chen & Guestrin, 2016).

**2.3.6 Light Gradient Boosting Machine (`LightGBM`)**

**LightGBM** (*Light Gradient Boosting Machine*) dirancang oleh Ke et al. (2017) untuk memaksimalkan akurasi dan efisiensi komputasi pada data tabular berskala besar melalui tiga inovasi utama: (1) strategi pertumbuhan pohon ***Leaf-Wise (Best-First)*** yang membelah daun dengan penurunan kerugian terbesar (dibatasi `num_leaves` dan `min_child_samples`) daripada pertumbuhan *level-wise*; (2) ***Gradient-based One-Side Sampling (GOSS)*** yang mempertahankan seluruh sampel bergradien besar (kasus gagal bayar sulit diprediksi) sembari mencuplik acak sampel bergradien kecil; serta (3) ***Exclusive Feature Bundling (EFB)*** untuk mengemas fitur jarang (*sparse*) yang saling eksklusif hasil *One-Hot Encoding*.

### 2.4 Evaluasi Klasifikasi Imbalanced, Kalibrasi Isotonik, dan Bayes Cost-Sensitive Decisioning

Karena kelas gagal bayar dalam *Credit Risk Dataset* bersifat minoritas (21,87%), metrik akurasi mentah (*raw accuracy*) dapat menyesatkan. Oleh karena itu, evaluasi kemampuan peringkat diskriminatif model memadukan **ROC-AUC**, yang mengukur probabilitas skor peminjam gagal bayar acak berada di atas skor peminjam lancar di seluruh rentang ambang batas (Fawcett, 2006), dengan **PR-AUC (*Precision-Recall Area Under Curve*)**, yang terbukti jauh lebih sensitif dalam mengungkap lonjakan *False Positive* pada kelas minoritas (Saito & Rehmsmeier, 2015).

Meskipun *Gradient Boosting* sangat unggul dalam peringkat diskriminatif (ROC-AUC), skor probabilitas mentahnya kerap mengalami distorsi berbentuk kurva sigmoid akibat *margin push* (Niculescu-Mizil & Caruana, 2005). Agar probabilitas risiko yang ditampilkan kepada analis kredit merefleksikan frekuensi gagal bayar aktual (*calibrated probability*), diterapkan **Kalibrasi Isotonik** berbasis algoritma *Pool Adjacent Violators Algorithm (PAVA)* yang mempelajari fungsi tangga monoton non-parametrik $m(f_i)$ guna meminimalkan kuadrat galat probabilistik (**Brier Score**) (Brier, 1950; Niculescu-Mizil & Caruana, 2005):

$$\text{BS} = \frac{1}{N} \sum_{i=1}^{N} (\hat{p}_i - y_i)^2, \qquad \min_{m} \sum_{i=1}^{N} \big(y_i - m(f_i)\big)^2 \;\; \text{s.t.}\;\; m(f_i) \le m(f_j) \;\forall\, f_i \le f_j \qquad \text{(9)}$$

Selanjutnya, berlandaskan teori keputusan risiko Bayes oleh Elkan (2001), mengubah proporsi data latih melalui *oversampling* (seperti SMOTE) berisiko merusak kalibrasi probabilitas posterior yang sah. Pendekatan yang secara matematis konsisten adalah melatih model pada distribusi prior asli, mengkalibrasi probabilitasnya, lalu menentukan ambang keputusan optimal $\tau^*$ yang meminimalkan total ekspektasi biaya bisnis asimetris:

$$\tau^* = \arg\min_{\tau \in (0, 1)} \Big[ c_{\text{FN}} \cdot \text{FN}(\tau) + c_{\text{FP}} \cdot \text{FP}(\tau) \Big], \qquad c_{\text{FN}} = 5{,}0, \; c_{\text{FP}} = 1{,}0 \qquad \text{(10)}$$

### 2.5 Interpretabilitas Model Berbasis Teori Permainan Kooperatif (SHAP & TreeSHAP)

Untuk menghilangkan sifat kotak hitam (*black-box*) dari model *ensemble*, penelitian ini menerapkan kerangka **SHAP (*SHapley Additive exPlanations*)** yang mendekomposisi selisih prediksi individu $f(\mathbf{x})$ terhadap nilai dasar populasi $\phi_0 = \mathbb{E}[f(\mathbf{X})]$ menjadi kontribusi aditif setiap fitur $\phi_j$ (Lundberg & Lee, 2017):

$$f(\mathbf{x}) = \phi_0 + \sum_{j=1}^{M} \phi_j, \qquad \phi_j = \sum_{S \subseteq F \setminus \{j\}} \frac{|S|!\,(|F|-|S|-1)!}{|F|!}\Big[f_{S \cup \{j\}}(\mathbf{x}_{S \cup \{j\}}) - f_S(\mathbf{x}_S)\Big] \qquad \text{(11)}$$

Pada model berbasis pohon keputusan (*LightGBM* maupun *HistGradientBoosting*), algoritma ***TreeSHAP*** yang dikembangkan Lundberg et al. (2020) menghitung nilai Shapley eksak dalam waktu polinomial $O(T L D^2)$ dengan menelusuri proporsi jalur simpul internal pohon, sehingga menjamin terpenuhinya aksioma *local accuracy*, *missingness*, dan *consistency* sekaligus memungkinkan audit risiko kredit yang akuntabel di tingkat individu maupun portofolio (Bussmann et al., 2021).

### 2.6 Kajian Naratif Studi Literatur Terdahulu dan Matriks Komparasi Riset

Perkembangan metodologi *credit scoring* dalam dua dekade terakhir memperlihatkan konvergensi yang jelas dari aturan parametrik konvensional menuju arsitektur *ensemble learning* yang terkalibrasi dan transparan. Baesens et al. (2003) melakukan salah satu studi *benchmark* klasik pertama pada delapan dataset kredit konsumen dan menemukan bahwa meskipun teknik non-linier seperti SVM dan *neural network* unggul tipis, Regresi Logistik tetap sulit ditandingi sebagai standar efisiensi. Khandani et al. (2010) kemudian menunjukkan pada ratusan ribu data transaksi konsumen perbankan AS bahwa algoritma pohon non-linier mampu memangkas potensi kerugian gagal bayar secara nyata pada data di luar sampel, khususnya saat memodelkan dinamika kapasitas pembayaran.

Dalam skala perbandingan yang lebih luas terhadap 41 klasifikator pada delapan dataset kredit, Lessmann et al. (2015) menegaskan bahwa *ensemble* heterogen dan *Random Forest* maupun *Boosting* secara statistik mengungguli model tunggal baik pada ukuran diskriminasi (*ROC-AUC*) maupun kualitas probabilistik (*Brier Score*). Dari sisi kerangka manajerial perbankan, Thomas et al. (2017) serta Siddiqi (2017) menggarisbawahi pentingnya tata kelola *scorecard*, konversi skor menjadi kebijakan batas pemotongan (*cut-off*) berbasis kerugian asimetris, serta pemantauan stabilitas distribusi. Tinjauan sistematis oleh Bhatore et al. (2020) memetakan pergeseran riset terbaru ke *XGBoost* dan *LightGBM*, sementara Bussmann et al. (2021) membuktikan efektivitas penggabungan *tree boosting* dengan nilai Shapley pada platform *FinTech* agar keputusan kredit tetap transparan dan patuh regulasi. Sintesis posisi proyek **CekLayak AI** terhadap ketujuh literatur utama tersebut dirangkum pada **Tabel 2**.

**Tabel 2. Matriks Perbandingan Tujuh Studi Literatur Risiko Kredit dan Posisi Kebaruan CekLayak AI**

| Peneliti & Tahun | Domain / Dataset | Metode Utama | Temuan Kunci | Kesenjangan yang Dijawab CekLayak AI |
| :--- | :--- | :--- | :--- | :--- |
| Baesens et al. (2003) | 8 dataset kredit konsumen internasional | Logistic Regression, LDA, CART, ANN, SVM, LS-SVM | Benchmark klasik; SVM & ANN unggul tipis namun Regresi Logistik tetap sangat kompetitif. | Belum menguji GBDT modern, kalibrasi isotonik, maupun prototipe XAI. |
| Khandani et al. (2010) | Data transaksi perbankan & biro kredit konsumen AS | CART & Non-linear Tree Ensembles | Model pohon non-linier memangkas kerugian gagal bayar signifikan secara out-of-sample. | Fokus pada peramalan risiko makro tanpa simulator What-If bagi pengguna awam. |
| Lessmann et al. (2015) | Benchmark 41 klasifikator pada 8 dataset credit scoring | Random Forest, Boosting, SVM, MLP, Logistic Regression | Ensemble modern melampaui model tunggal dari sisi AUC, Brier Score, dan metrik biaya. | Tidak menyertakan uji ablasi fitur internal bank maupun antarmuka underwriting. |
| Thomas, Crook, & Edelman (2017) | Monograf industri perbankan ritel & scorecard | Scorecard Regresi Logistik, Markov, & ML Ensembles | Merumuskan standar industri penyusunan scorecard berbasis risiko asimetris. | Menekankan teori scorecard klasik; proyek ini mengimplementasikannya dengan SHAP & ML. |
| Siddiqi (2017) | Praktik kredit korporasi & konsumen modern | Weight of Evidence (WoE), Logit, & Validasi PSI | Menjabarkan tata kelola model, validasi stabilitas, dan penerjemahan skor ke kebijakan. | Diperluas proyek ini memakai kalibrasi isotonik dan simulasi What-If real-time. |
| Bhatore et al. (2020) | Systematic Literature Review (1993–2019) | RF, XGBoost, LightGBM, Hybrid DL | Mengidentifikasi transisi riset menuju Gradient Boosting dan urgensi explainability. | Berupa kajian pustaka konseptual tanpa eksperimen langsung maupun aplikasi web. |
| Bussmann et al. (2021) | Kredit P2P & UKM Fintech Eropa | XGBoost + Shapley Correlation Networks (XAI) | Membuktikan Shapley value mampu menjelaskan risiko kredit secara transparan dan patuh audit. | Tidak menguji studi ablasi pre-underwriting serta kalkulasi pengurangan biaya 5:1. |
| **CekLayak AI (2026)** | **Credit Risk Dataset (32.411 baris bersih)** | **6 Model + LightGBM Tuned + Isotonic + Cost 5:1 + TreeSHAP** | **ROC-AUC 0,9479, PR-AUC 0,9051, Brier 0,0521, reduksi biaya 78,27%, ablasi 0,9038.** | **Menyatukan akurasi, pembuktian matematis, XAI lokal, dan prototipe IDR/USD.** |

## BAB III: Metodologi Penelitian

### 3.1 Alur dan Desain Metodologi Penelitian End-to-End

Rancangan penelitian disusun mengikuti siklus rekayasa sistem Machine Learning terstruktur dari hulu ke hilir: (1) akuisisi dan audit kualitas data mentah; (2) pembersihan duplikat serta anomali fisiologis tanpa mencontek informasi label masa depan; (3) *Stratified Train–Test Split* 80:20 (`random_state=42`); (4) rekayasa fitur rasio keuangan deterministik dan penyusunan `ColumnTransformer` bebas kebocoran data; (5) seleksi algoritma melalui *5-Fold Stratified Cross-Validation* terhadap enam kandidat klasifikator; (6) penyetelan hiperparameter `RandomizedSearchCV`, kalibrasi probabilitas isotonik, serta optimasi ambang keputusan berbasis biaya 5:1; (7) pengujian ablasi *pre-underwriting* dan interpretabilitas *TreeSHAP*; serta (8) pengemasan menjadi aplikasi web **CekLayak AI** beserta pengujian otomatis `pytest`.

### 3.2 Sumber Data dan Kamus Data Lengkap (Data Dictionary)

Penelitian memanfaatkan *Credit Risk Dataset* (`laotse/credit-risk-dataset`; Lao Tse, 2020) yang diperoleh melalui platform Kaggle dengan total awal **32,581 baris** dan **12 kolom** (11 atribut input asli dan 1 target biner `loan_status`). Sebanyak empat fitur rasio baru kemudian dibentuk pada tahap *feature engineering*, sehingga keseluruhan skema fitur berjumlah 15 prediktor + 1 target sebagaimana dirinci dalam **Tabel 3**.

**Tabel 3. Kamus Data Lengkap Atribut Asli dan Fitur Rekayasa Risiko Kredit (16 Variabel)**

| Nama Variabel | Tipe | Asal | Definisi & Satuan Domain | Perlakuan Prapemrosesan |
| :--- | :--- | :--- | :--- | :--- |
| `person_age` | Numerik (Int) | Asli | Usia pemohon kredit (Tahun). | Observasi > 100 thn dihapus (5 baris). |
| `person_income` | Numerik (Float) | Asli | Pendapatan tahunan bersih pemohon (USD). | Imputasi median + `RobustScaler` khusus Logit. |
| `person_home_ownership` | Kategorikal | Asli | Status hunian: `RENT`, `MORTGAGE`, `OWN`, `OTHER`. | `OneHotEncoder(handle_unknown='ignore')`. |
| `person_emp_length` | Numerik (Float) | Asli | Lama pengalaman bekerja saat ini (Tahun). | Nilai > 60 thn di-NaN-kan (2 baris) lalu median fold. |
| `loan_intent` | Kategorikal | Asli | Tujuan kredit (`EDUCATION`, `MEDICAL`, `VENTURE`, dll.). | `OneHotEncoder` + pemetaan label Indonesia. |
| `loan_grade` | Ordinal/Kat. | Asli | Peringkat risiko awal bank (`A` terbaik s.d. `G` terburuk). | Dihapus sementara pada uji ablasi Pre-Underwriting. |
| `loan_amnt` | Numerik (Float) | Asli | Plafon pokok pinjaman yang diajukan (USD). | Dikonversi ke IDR (`x16.000`) pada antarmuka UI. |
| `loan_int_rate` | Numerik (Float) | Asli | Suku bunga tahunan kontrak pinjaman (%). | 9,56% hilang; diimputasi median fold latih. |
| `loan_percent_income` | Numerik (Float) | Asli | Rasio bawaan plafon pinjaman terhadap pendapatan. | Diperhalus melalui rasio eksakta `loan_to_income_calc`. |
| `cb_person_default_on_file` | Kategorikal (Y/N) | Asli | Catatan historis gagal bayar pada biro kredit. | `OneHotEncoder` (`N` vs `Y`). |
| `cb_person_cred_hist_length` | Numerik (Int) | Asli | Panjang riwayat kredit tercatat (Tahun). | Masuk ke model & pembilang `cred_hist_to_age_ratio`. |
| `loan_status` | **Target Biner** | Asli | `0` = Lancar (78,13% bersih), `1` = Gagal Bayar (21,87%). | Variabel target klasifikasi biner terstratifikasi. |
| `loan_to_income_calc` | Numerik (Float) | Rekayasa | `loan_amnt / person_income` (presisi tanpa pembulatan). | Menjadi fitur peringkat #1 TreeSHAP (`0,72073`). |
| `emp_stability_ratio` | Numerik (Float) | Rekayasa | `person_emp_length / max(person_age - 18, 1)`. | Mengukur konsistensi kerja sejak usia dewasa. |
| `interest_burden_ratio` | Numerik (Float) | Rekayasa | `(loan_amnt * loan_int_rate / 100) / person_income`. | Korelasi linier tertinggi ke target (`r = +0,4602`). |
| `cred_hist_to_age_ratio` | Numerik (Float) | Rekayasa | `cb_person_cred_hist_length / person_age`. | Mengukur kematangan rekam jejak kredit relatif. |

### 3.3 Audit Forensik Kualitas Data Mentah, Penanganan Missing Values, dan Pembersihan Anomali

Sebelum memasuki tahap pemodelan, fungsi `audit_raw_data()` dan `clean_raw_data()` pada modul `src/data_prep.py` melakukan pemeriksaan forensik terhadap integritas data mentah. Hasil audit mengungkap empat persoalan penting: (1) terdapat **165 baris duplikat identik** yang wajib dihapus sebelum pemisahan data agar observasi kembar tidak membocorkan informasi antardata latih dan uji (Kaufman et al., 2012); (2) ditemukan **5 observasi dengan usia mustahil (> 100 tahun)** hingga mencapai 144 tahun; (3) terdapat **2 observasi dengan lama kerja > 60 tahun** hingga 123 tahun yang melampaui usia kerja produktif; serta (4) nilai hilang alami muncul pada `loan_int_rate` (**3,116** baris / **9,56%**) dan `person_emp_length` (**895** baris / **2,75%**).

Kebijakan pembersihan dirancang konservatif: alih-alih menghapus dua baris yang hanya memiliki kesalahan kolom masa kerja, nilai `person_emp_length > 60` diubah menjadi `NaN` agar ikut diimputasi secara aman memakai median *fold* latih bersama nilai hilang lainnya. Seluruh baris moneter bernilai positif (`loan_amnt >= 500`, `person_income >= 4.000`). Ringkasan perubahan volume dataset dicatat pada **Tabel 4** dan divisualisasikan pada **Gambar 1**.

**Tabel 4. Rekapitulasi Audit Kualitas Data Mentah dan Hasil Pembersihan Deterministik**

| Tahap Audit & Pembersihan Data | Jumlah Terdampak | Sisa Baris | Rasional Teknis |
| :--- | :--- | :--- | :--- |
| Dataset Mentah Awal (*Raw CSV*) | - | 32,581 | Total observasi awal (Lancar 78,18% / Gagal Bayar 21,82%). |
| Penghapusan Duplikat Identik | -165 | 32,416 | Mencegah kebocoran *duplicate row leakage* antara latih & uji. |
| Penghapusan Anomali Usia (> 100 tahun) | -5 | 32,411 | Menghapus rekor biologis mustahil (usia hingga 144 tahun). |
| Nullifikasi Anomali Masa Kerja (> 60 tahun) | 2 diubah NaN | 32,411 | Diubah ke `NaN` (rekam hingga 123 tahun) agar diimputasi median fold. |
| Validasi Nilai Moneter Non-Positif | 0 dihapus | 32,411 | Seluruh pendapatan dan plafon pinjaman valid (`> 0`). |
| Imputasi `NaN` (`loan_int_rate` & `emp_length`) | 4.013 sel total | 32,411 | Diisi `SimpleImputer(strategy='median')` khusus fold latih di *Pipeline*. |

![Gambar 1. Distribusi kelas target yang tidak seimbang (21,82% gagal bayar) serta deteksi pencilan usia dan masa kerja pada data mentah.](figures/fig1_raw_data_audit.png)
*Gambar 1. Distribusi kelas target yang tidak seimbang (21,82% gagal bayar) serta deteksi pencilan usia dan masa kerja pada data mentah.*

### 3.4 Exploratory Data Analysis (EDA) Statistik dan Komparasi Antar-Kelas

Setelah pembersihan menghasilkan **32,411 baris** unik yang valid, dilakukan analisis statistik deskriptif delapan metrik (`N, Mean, Std, Min, Q1, Median, Q3, Max`) terhadap ketujuh fitur numerik asli dan keempat fitur rasio rekayasa sebagaimana ditampilkan pada **Tabel 5**.

**Tabel 5. Statistik Deskriptif Delapan Metrik Variabel Numerik Asli dan Rekayasa (N_clean = 32,411)**

| Variabel Numerik | N Valid | Mean | Std. Dev | Min | Q1 (25%) | Median | Q3 (75%) | Max |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `person_age` | 32.411 | 27,73 | 6,2104 | 20,00 | 23,00 | 26,00 | 30,00 | 94,00 |
| `person_income` | 32.411 | 65897,96 | 52520,93 | 4000,00 | 38500,00 | 55000,00 | 79200,00 | 2039784,00 |
| `person_emp_length` | 31.522 | 4,7829 | 4,0373 | 0,00 | 2,0000 | 4,0000 | 7,0000 | 41,00 |
| `loan_amnt` | 32.411 | 9593,59 | 6322,53 | 500,00 | 5000,00 | 8000,00 | 12250,00 | 35000,00 |
| `loan_int_rate` | 29.317 | 11,02 | 3,2418 | 5,42 | 7,9000 | 10,99 | 13,47 | 23,22 |
| `loan_percent_income` | 32.411 | 0,1703 | 0,1068 | 0,0000 | 0,0900 | 0,1500 | 0,2300 | 0,8300 |
| `cb_person_cred_hist_length` | 32.411 | 5,8111 | 4,0578 | 2,00 | 3,0000 | 4,0000 | 8,0000 | 30,00 |
| `loan_to_income_calc` | 32.411 | 0,1706 | 0,1071 | 0,0008 | 0,0897 | 0,1481 | 0,2292 | 0,8300 |
| `emp_stability_ratio` | 31.522 | 0,6110 | 0,5029 | 0,0000 | 0,1765 | 0,5000 | 1,0000 | 2,0000 |
| `interest_burden_ratio` | 29.317 | 0,0192 | 0,0143 | 0,0001 | 0,0086 | 0,0154 | 0,0261 | 0,1149 |
| `cred_hist_to_age_ratio` | 32.411 | 0,1949 | 0,0936 | 0,0769 | 0,1250 | 0,1739 | 0,2619 | 0,5882 |

Terlihat ketimpangan kemencengan (*skewness*) yang ekstrem pada pendapatan tahunan `person_income`: nilai rata-rata sebesar USD 65.898 dengan simpangan baku sangat lebar (USD 52.521) jauh melampaui nilai mediannya sebesar USD 55.000, karena adanya segelintir pemohon berpenghasilan hingga USD 2.039.784. Di sisi lain, suku bunga pinjaman `loan_int_rate` berpusat simetris pada rata-rata 11,02% dan median 10,99%. Bukti empiris ini memperkuat alasan metodologis pemilihan imputasi median dan penskalaan `RobustScaler` pada Sub-bab 2.2.

Untuk menguji daya pemisahan (*univariate discriminative signal*) sebelum memasuki pemodelan multivariat, dilakukan pembandingan nilai rata-rata, median kondisional antara pemohon **Lancar (`0`)** melawan **Gagal Bayar (`1`)**, beserta koefisien korelasi *Point-Biserial* ($r$) terhadap target `loan_status` pada **Tabel 6**.

**Tabel 6. Analisis Komparatif Kelas Lancar (0) vs Gagal Bayar (1) dan Korelasi Point-Biserial ke Target**

| Variabel Numerik | Mean (0) | Median (0) | Mean (1) | Median (1) | Korelasi (r) | Arah Sinyal Risiko |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `person_age` | 27,80 | 26,00 | 27,47 | 26,00 | -0,0218 | Lemah / Non-Linier |
| `person_income` | 70602,15 | 60000,00 | 49094,50 | 41682,00 | -0,1693 | Menurunkan Risiko |
| `person_emp_length` | 4,9657 | 4,0000 | 4,1188 | 3,0000 | -0,0863 | Menurunkan Risiko |
| `loan_amnt` | 9239,76 | 8000,00 | 10857,48 | 9600,00 | +0,1058 | Menaikkan Risiko |
| `loan_int_rate` | 10,44 | 10,59 | 13,07 | 13,49 | +0,3359 | Menaikkan Risiko |
| `loan_percent_income` | 0,1488 | 0,1300 | 0,2469 | 0,2400 | +0,3797 | Menaikkan Risiko |
| `cb_person_cred_hist_length` | 5,8464 | 4,0000 | 5,6847 | 4,0000 | -0,0165 | Lemah / Non-Linier |
| `loan_to_income_calc` | 0,1487 | 0,1333 | 0,2488 | 0,2395 | +0,3862 | Menaikkan Risiko |
| `emp_stability_ratio` | 0,6278 | 0,5000 | 0,5499 | 0,4000 | -0,0637 | Menurunkan Risiko |
| `interest_burden_ratio` | 0,0157 | 0,0131 | 0,0316 | 0,0296 | +0,4602 | Menaikkan Risiko |
| `cred_hist_to_age_ratio` | 0,1958 | 0,1739 | 0,1918 | 0,1667 | -0,0173 | Lemah / Non-Linier |

**Tabel 6** mengungkap bukti empiris yang sangat tegas: fitur hasil rekayasa `interest_burden_ratio` mencatat korelasi linier terkuat di antara seluruh 11 variabel numerik (**$r = +0{,}4602$**; median melonjak lebih dari dua kali lipat dari `0,0131` pada pemohon lancar menjadi `0,0296` pada pemohon gagal bayar), diikuti oleh `loan_to_income_calc` (**$r = +0{,}3862$**, lebih tinggi dibanding `loan_percent_income` bawaan yang mengalami pembulatan $r = +0{,}3797$) serta `loan_int_rate` (**$r = +0{,}3359$**; median 10,59% vs 13,49%). Sebaliknya, kapasitas penghasilan `person_income` berkorelasi negatif signifikan (**$r = -0{,}1693$**; median USD 60.000 atau setara Rp 960.000.000/tahun pada kelompok lancar dibandingkan USD 41.682 pada kelompok gagal bayar). Pola segmentasi berbasis empat atribut kategorikal domain dirangkum lengkap dalam **Tabel 7** dan **Gambar 2**.

**Tabel 7. Segmentasi Tingkat Gagal Bayar Berdasarkan Empat Atribut Kategorikal Domain**

| Atribut Domain | Kategori | N Observasi | Pangsa Data | Jumlah Gagal Bayar | Tingkat Gagal Bayar |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Status Kepemilikan Rumah | `RENT` | 16.375 | 50,52% | 5.177 | **31,62%** |
| Status Kepemilikan Rumah | `MORTGAGE` | 13.367 | 41,24% | 1.687 | **12,62%** |
| Status Kepemilikan Rumah | `OWN` | 2.563 | 7,91% | 192 | **7,49%** |
| Status Kepemilikan Rumah | `OTHER` | 106 | 0,33% | 33 | **31,13%** |
| Peringkat Kredit Internal (Loan Grade) | `A` | 10.703 | 33,02% | 1.066 | **9,96%** |
| Peringkat Kredit Internal (Loan Grade) | `B` | 10.384 | 32,04% | 1.695 | **16,32%** |
| Peringkat Kredit Internal (Loan Grade) | `C` | 6.436 | 19,86% | 1.336 | **20,76%** |
| Peringkat Kredit Internal (Loan Grade) | `D` | 3.620 | 11,17% | 2.138 | **59,06%** |
| Peringkat Kredit Internal (Loan Grade) | `E` | 963 | 2,97% | 621 | **64,49%** |
| Peringkat Kredit Internal (Loan Grade) | `F` | 241 | 0,74% | 170 | **70,54%** |
| Peringkat Kredit Internal (Loan Grade) | `G` | 64 | 0,20% | 63 | **98,44%** |
| Tujuan Penggunaan Pinjaman | `EDUCATION` | 6.409 | 19,77% | 1.106 | **17,26%** |
| Tujuan Penggunaan Pinjaman | `MEDICAL` | 6.042 | 18,64% | 1.617 | **26,76%** |
| Tujuan Penggunaan Pinjaman | `VENTURE` | 5.680 | 17,52% | 844 | **14,86%** |
| Tujuan Penggunaan Pinjaman | `PERSONAL` | 5.497 | 16,96% | 1.094 | **19,90%** |
| Tujuan Penggunaan Pinjaman | `DEBTCONSOLIDATION` | 5.189 | 16,01% | 1.488 | **28,68%** |
| Tujuan Penggunaan Pinjaman | `HOMEIMPROVEMENT` | 3.594 | 11,09% | 940 | **26,15%** |
| Riwayat Gagal Bayar Biro Kredit | `N` | 26.681 | 82,32% | 4.919 | **18,44%** |
| Riwayat Gagal Bayar Biro Kredit | `Y` | 5.730 | 17,68% | 2.170 | **37,87%** |

Secara struktural, **Tabel 7** memperlihatkan tiga pola bisnis penting: (1) pemohon berstatus menyewa rumah (`RENT`, 50,52% populasi) mencatat tingkat gagal bayar **31,62%**, lebih dari empat kali lipat dibanding pemilik rumah lunas (`OWN`, 7,49%); (2) pada peringkat kredit internal, risiko meningkat secara monoton sempurna mulai dari Grade `A` (9,96%) dan `B` (16,32%) hingga melonjak drastis pada Grade `D` (59,06%), `E` (64,49%), `F` (70,54%), dan `G` (98,44%); serta (3) pengajuan untuk konsolidasi utang (`DEBTCONSOLIDATION`, 28,68%) dan kebutuhan medis (`MEDICAL`, 26,76%) berisiko lebih tinggi dibanding pembiayaan modal usaha (`VENTURE`, 14,86%).

![Gambar 2. Tingkat gagal bayar aktual berdasarkan Peringkat Kredit (Loan Grade) dan Tujuan Pinjaman pada data bersih.](figures/fig2_domain_risk_patterns.png)
*Gambar 2. Tingkat gagal bayar aktual berdasarkan Peringkat Kredit (Loan Grade) dan Tujuan Pinjaman pada data bersih.*

### 3.5 Rekayasa Fitur Rasio Keuangan Deterministik (Zero-Leakage Feature Engineering)

Untuk memperkaya representasi sinyal kapasitas pembayaran pemohon tanpa menyertakan statistik agregat lintas baris (*group mean/target encoding*) yang rawan bocor, fungsi `add_engineered_features()` di `src/data_prep.py` menghitung empat rasio deterministik pada level baris individual:

1. `loan_to_income_calc = loan_amnt / person_income`: Mengatasi ketidakakuratan pembulatan dua angka desimal pada kolom asli `loan_percent_income` sehingga rasio beban utang terhadap gaji terukur secara eksak.
2. `emp_stability_ratio = person_emp_length / max(person_age - 18, 1)`: Mengukur seberapa besar porsi masa usia produktif dewasa pemohon yang dihabiskan dalam ikatan pekerjaan stabil.
3. `interest_burden_ratio = (loan_amnt * (loan_int_rate / 100)) / person_income`: Menangkap beban pembayaran bunga tahunan kontrak relatif terhadap kapasitas pendapatan kotor pemohon.
4. `cred_hist_to_age_ratio = cb_person_cred_hist_length / person_age`: Menggambarkan tingkat kematangan rekam jejak kredit dibandingkan usia kronologis pemohon.

### 3.6 Strategi Pembagian Data (Stratified 80:20) dan Protokol Validasi Silang (5-Fold Stratified CV)

Himpunan data bersih berjumlah 32,411 baris dibagi menjadi 80% data latih dan 20% data uji *hold-out* menggunakan `train_test_split(..., stratify=y, random_state=42)`. Teknik stratifikasi memastikan rasio kelas gagal bayar (**21,87%**) terjaga presisi di setiap partisi sebagaimana disajikan pada **Tabel 8**. Data uji dikunci sepenuhnya di luar proses seleksi algoritma, *tuning*, maupun kalibrasi, sedangkan pemilihan arsitektur dijalankan dengan protokol **5-Fold Stratified Cross-Validation** pada himpunan latih ($N = 25.928$).

**Tabel 8. Distribusi Pembagian Data Latih dan Data Uji Terstratifikasi 80:20 (random_state = 42)**

| Partisi Data | Total Observasi | Kelas 0 (Lancar) | Kelas 1 (Gagal Bayar) | Prevalensi Gagal Bayar |
| :--- | :--- | :--- | :--- | :--- |
| Dataset Bersih (*Clean Total*) | 32.411 | 25.322 | 7.089 | 21,87% |
| Himpunan Latih (*Training 80%*) | 25.928 | 20.257 | 5.671 | 21,87% |
| **Himpunan Uji (*Hold-Out 20%*)** | **6.483** | **5.065** | **1.418** | **21,87%** |

## BAB IV: Implementasi dan Eksperimen

### 4.1 Lingkungan Komputasi dan Arsitektur Modular Kode Sumber

Seluruh tahapan eksperimen pemodelan, mulai dari *5-Fold Stratified Cross-Validation* terhadap enam algoritma kandidat, pencarian hiperparameter acak (`RandomizedSearchCV`), kalibrasi probabilitas isotonik, studi ablasi *pre-underwriting*, kalkulasi nilai *TreeSHAP*, hingga perenderan tujuh visualisasi beresolusi 300 DPI, dieksekusi di lingkungan **Kaggle Notebook Cloud** (`afrizalilzamunadhif/uas-ml-credit-risk-scoring`) menggunakan Python 3.11, `scikit-learn 1.6.1`, `LightGBM 4.5.0`, `XGBoost`, dan `SHAP`. Sementara itu, basis kode repositori lokal dirancang secara modular dengan pemisahan tanggung jawab (*separation of concerns*) agar mudah diuji, diaudit, dan dipelihara pada produksi sebagaimana tercantum pada **Tabel 9**.

**Tabel 9. Arsitektur Modular Kode Sumber dan Artefak Sistem CekLayak AI**

| Direktori / Modul | Komponen Utama | Tanggung Jawab Fungsional & Rekayasa |
| :--- | :--- | :--- |
| `src/config.py` | Konfigurasi & Kamus Domain | Menetapkan `RANDOM_STATE=42`, skema 15 fitur penuh vs *pre-underwriting*, kurs `DEFAULT_USD_TO_IDR=16_000`, serta bobot biaya `5:1`. |
| `src/data_prep.py` | Kurasi & Rekayasa Fitur | Menjalankan `audit_raw_data()`, `clean_raw_data()`, 4 fitur rasio bebas kebocoran dalam `add_engineered_features()`, serta *stratified split* 80:20. |
| `src/modeling.py` | Pipeline & Eksperimen ML | Menyediakan `build_preprocessor()`, `get_candidate_models()`, `run_cv_benchmark()`, `tune_and_calibrate_best_model()`, dan `optimize_decision_threshold()`. |
| `src/evaluate.py` | Diagnostik & Uji Ablasi | Menghasilkan 7 grafik 300 DPI (`fig1`–`fig7`), analisis biaya, serta eksperimen `run_ablation_study()` tanpa `loan_grade` & `loan_int_rate`. |
| `src/explainability.py` | XAI & Simulator *What-If* | Mengimplementasikan `classify_risk_tier()`, `explain_single_applicant()` berbasis SHAP/perturbasi, serta `generate_what_if_recommendations()`. |
| `src/train_pipeline.py` | Sinkronisasi Serving Lokal | Membangun `credit_risk_pipeline.joblib` + `.pkl` terkalibrasi (`HistGradientBoostingClassifier`) agar stabil lintas OS Windows/Linux. |
| `src/report_engine.py` & `report_credit_part_*.py` | Generator Laporan 1:1 | Menghasilkan laporan resmi `.md` dan `.docx` berstandar Times New Roman 12 pt dengan paritas penuh tabel, rumus, gambar, dan 25 pustaka APA 7th. |
| `app/streamlit_app.py` | Aplikasi Web CekLayak AI | Antarmuka *Private Banking* Obsidian & Champagne Gold (4 tab interaktif, konversi **IDR ↔ USD**, *Risk Gauge*, XAI, *Batch CSV*). |
| `tests/test_pipeline.py` | Verifikasi Otomatis (`pytest`) | Menjalankan 3 skenario pengujian terpadu: invarian pembersihan data, integritas *split*/fitur, dan inferensi + XAI + *What-If*. |

### 4.2 Implementasi Pipeline ColumnTransformer dan Spesifikasi Parameter Enam Model Kandidat

Untuk menjamin keadilan pembandingan (*fair benchmarking*) dan pencegahan total kebocoran data antar-fold (Kaufman et al., 2012), fungsi `build_preprocessor()` di `src/modeling.py` merangkai imputasi median variabel numerik dan imputasi modus + `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` variabel kategorikal ke dalam satu `ColumnTransformer` (Pedregosa et al., 2011). Parameter `scale_numeric` diaktifkan **eksklusif** bagi `Logistic Regression` memakai `RobustScaler()`, sementara lima algoritma berbasis pohon beroperasi langsung pada nilai numerik terimputasi. Spesifikasi lengkap keenam model kandidat pada tahap *benchmarking* tertera pada **Tabel 10**.

**Tabel 10. Spesifikasi Konfigurasi Hiperparameter Enam Algoritma Klasifikasi Kandidat**

| Algoritma (Keluarga) | Skala Numerik | Konfigurasi Parameter Awal (`src/modeling.py`) | Penanganan Ketimpangan Kelas |
| :--- | :--- | :--- | :--- |
| Logistic Regression (*Linier*) | `RobustScaler` (`True`) | `max_iter=1000, C=1.0, random_state=42` | `class_weight='balanced'` |
| Decision Tree (*CART*) | Tanpa Skala (`False`) | `max_depth=6, min_samples_leaf=20, random_state=42` | `class_weight='balanced'` |
| Random Forest (*Bagging*) | Tanpa Skala (`False`) | `n_estimators=250, max_depth=14, min_samples_leaf=5` | `class_weight='balanced_subsample'` |
| HistGradientBoosting (*GBDT*) | Tanpa Skala (`False`) | `max_iter=300, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=20` | `class_weight='balanced'` |
| XGBoost (*GBDT Taylor*) | Tanpa Skala (`False`) | `n_estimators=300, lr=0.06, max_depth=5, subsample=0.85, colsample=0.85` | `scale_pos_weight = neg / pos` |
| **LightGBM (*Leaf-Wise GBDT*)** | Tanpa Skala (`False`) | `n_estimators=300, lr=0.06, num_leaves=31, subsample=0.85, colsample=0.85` | `class_weight='balanced'` |

### 4.3 Ruang Penyetelan Hiperparameter (RandomizedSearchCV) dan Kalibrasi Probabilitas Isotonik

Setelah **LightGBM** meraih peringkat pertama pada komparasi *5-Fold Stratified CV*, dilakukan optimasi hiperparameter sistematis menggunakan `RandomizedSearchCV(n_iter=12, scoring='roc_auc', cv=5, random_state=42)` pada data latih ($N = 25.928$). Kombinasi optimal yang ditemukan meningkatkan rata-rata *5-Fold CV ROC-AUC* dari `0,9475` menjadi **`0,9490`**. Sebagaimana dirangkum pada **Tabel 11**, model optimal memilih laju belajar lebih kecil (`learning_rate=0.03`) yang diimbangi jumlah iterasi pohon lebih panjang (`n_estimators=450`) serta kapasitas daun lebih kaya (`num_leaves=63`) untuk menangkap interaksi halus antar-rasio keuangan tanpa *overfitting* berkat `min_child_samples=25` dan `colsample_bytree=0.75` (Ke et al., 2017).

**Tabel 11. Ruang Pencarian RandomizedSearchCV dan Konfigurasi Optimal LightGBM (CV ROC-AUC = 0,9490)**

| Hiperparameter | Ruang Kandidat Uji | Nilai Terpilih | Peran Pengendalian Bias–Variance |
| :--- | :--- | :--- | :--- |
| `subsample` | `[0.8, 0.9, 1.0]` | **`0.9`** | Fraksi acak baris tiap pohon (`0,90`) guna menekan korelasi kesalahan dan *overfitting*. |
| `num_leaves` | `[23, 31, 45, 63]` | **`63`** | Kapasitas maksimum simpul daun per pohon (`63`) pada arsitektur *Leaf-Wise LightGBM*. |
| `n_estimators` | `[250, 350, 450]` | **`450`** | Jumlah total iterasi pohon *boosting* aditif sekuensial (`450`). |
| `min_child_samples` | `[15, 25, 40]` | **`25`** | Minimum sampel per daun (`25`) agar pemisahan simpul tidak mengejar *noise* lokal. |
| `learning_rate` | `[0.03, 0.05, 0.08]` | **`0.03`** | Faktor penyusutan (*shrinkage* `0,03`) kontribusi tiap pohon untuk stabilitas konvergensi. |
| `colsample_bytree` | `[0.75, 0.85, 1.0]` | **`0.75`** | Fraksi acak fitur per pohon (`0,75`) guna meningkatkan keragaman antar-pohon. |

Selanjutnya, estimator terbaik dibungkus dengan `CalibratedClassifierCV(method='isotonic', cv=3)` pada himpunan latih untuk melakukan kalibrasi probabilitas isotonik non-parametrik (Niculescu-Mizil & Caruana, 2005). Langkah ini vital karena pada model sebelum kalibrasi, skor mentah `LightGBM` dapat menyimpang dari frekuensi gagal bayar aktual. Dengan probabilitas terkalibrasi, optimasi ambang batas berbasis biaya dapat diselesaikan secara presisi untuk tiga rezim operasional: standar (`0,50`), optimal F1 (`0,45`), dan optimal biaya asimetris 5:1 (`0,15`) (Elkan, 2001).

### 4.4 Implementasi Aplikasi Prototipe Industri CekLayak AI (Streamlit)

Agar hasil penelitian dapat langsung dimanfaatkan oleh petugas kredit maupun pengguna awam, dibangun aplikasi web **CekLayak AI** (`app/streamlit_app.py`) berdesain *Private Banking & Institutional Analytics* (tema *Obsidian & Champagne Gold*, bebas emoji, tipografi kontras tinggi). Aplikasi menyediakan empat tab operasional terintegrasi seperti tampak pada **Gambar 3**:

1. **Simulasi Underwriting Individu (IDR ↔ USD):** Pengguna memasukkan penghasilan bulanan serta plafon pinjaman dalam **Rupiah (IDR)** secara intuitif, yang otomatis dikonversi aplikasi ke skala pelatihan model memakai kurs default `Rp 16.000/USD`. Hasil ditampilkan melalui kartu KPI (*Risiko Gagal Bayar*, *Rasio Pinjaman/Gaji*, *Beban Bunga Tahunan*, *Status 3-Tier*), *Risk Gauge Chart*, analisis kontribusi faktor risiko lokal *TreeSHAP*, serta **Simulator What-If** yang secara otomatis mencari penurunan plafon pinjaman atau suku bunga minimum agar status risiko turun ke zona sehat.
2. **Analitik Portofolio & Batch CSV:** Mendukung unggah berkas CSV pengajuan massal (atau memuat sampel portofolio bawaan), penyaringan dinamis berdasarkan kategori risiko (`Semua`, `Risiko Rendah`, `Risiko Sedang`, `Risiko Tinggi`), agregasi metrik total eksposur kredit berisiko, serta tombol ekspor hasil skoring ke CSV.
3. **Tata Kelola & Performa Model:** Menyajikan tabel *benchmark* 5-Fold CV keenam algoritma serta galeri visualisasi ilmiah 300 DPI secara transparan.
4. **Tentang Aplikasi:** Memuat panduan membaca probabilitas risiko bagi pengguna awam serta identitas akademik peneliti.

Dari sisi keandalan produksi lintas-platform, bundel *serving* lokal `models/credit_risk_pipeline.joblib` (beserta salinan kompatibilitas `.pkl`) disinkronkan melalui `src/train_pipeline.py` menggunakan `HistGradientBoostingClassifier` + `CalibratedClassifierCV(method='isotonic')` milik `scikit-learn`. Keputusan rekayasa ini mencegah potensi *access violation crash* pada `lib_lightgbm.dll` di sebagian lingkungan Windows sembari menjaga performa uji lokal tetap tinggi (**ROC-AUC 0,9421**, **PR-AUC 0,8965**, **Akurasi 93,55%** pada $\tau = 0,65$).

![Gambar 3. Antarmuka Aplikasi Prototipe CekLayak AI berbasis Streamlit yang menampilkan konversi IDR ↔ USD, Risk Gauge, dan Explainable AI.](../slides/assets/ceklayak_app_demo.png)
*Gambar 3. Antarmuka Aplikasi Prototipe CekLayak AI berbasis Streamlit yang menampilkan konversi IDR ↔ USD, Risk Gauge, dan Explainable AI.*

### 4.5 Verifikasi Kualitas Perangkat Lunak (Pytest) dan Matriks Kepatuhan Capstone

Seluruh fungsi kritis pada *pipeline* data, *feature engineering*, model *serving*, dan komponen penjelasan XAI diuji secara otomatis menggunakan `pytest` pada berkas `tests/test_pipeline.py`. Ketiga skenario pengujian (**`3/3 passed`**) bersama pemetaan pemenuhan seluruh indikator capaian UAS dirangkum dalam **Tabel 12**.

**Tabel 12. Hasil Pengujian Otomatis Pytest dan Matriks Kepatuhan Indikator Capaian Capstone**

| Aspek Uji / Indikator Rubrik | Bukti Implementasi & Modul Terkait | Hasil Verifikasi Empiris |
| :--- | :--- | :--- |
| Uji 1: Invarian Audit & Pembersihan | `test_raw_audit_and_cleaning_invariants` (`tests/test_pipeline.py`) | **LULUS (`PASSED`)**: Nol duplikat tersisa, seluruh usia 18–100 thn, masa kerja ≤ 60 thn. |
| Uji 2: Integritas Split & 4 Rasio Fitur | `test_stratified_split_and_feature_engineering` (`src/data_prep.py`) | **LULUS (`PASSED`)**: Selisih proporsi target latih vs uji `< 0,5%`; 4 rasio fitur lengkap. |
| Uji 3: Inferensi Serving, 3-Tier & XAI | `test_serving_model_inference_and_explainability` (`src/explainability.py`) | **LULUS (`PASSED`)**: `prob_low < prob_high`, 5 faktor SHAP lokal valid, *What-If* aktif. |
| Kebaruan Masalah Nyata & Data | Masalah underwriting kredit asimetris 5:1 pada 32.581 observasi mentah | **Terpenuhi**: Didokumentasikan pada BAB I & BAB III (`credit_risk_cleaned.csv`). |
| Komparasi Minimal 2 Algoritma & Teori | 6 keluarga algoritma di `src/modeling.py` + penurunan matematis BAB II | **Terpenuhi**: Logistic Regression, CART, RF, HistGB, XGBoost, & LightGBM. |
| Luaran Lengkap (Notebook, App, Repo, Laporan) | `notebooks/*.ipynb` (output Kaggle), Streamlit UI, `.joblib/.pkl`, Laporan MD/DOCX | **Terpenuhi**: Seluruh artefak sinkron dan tervalidasi. |

## BAB V: Hasil, Evaluasi, dan Pembahasan

### 5.1 Analisis Komparatif Enam Algoritma pada 5-Fold Stratified Cross-Validation

Evaluasi pendahuluan pada himpunan data latih ($N = 25.928$) melalui *5-Fold Stratified Cross-Validation* memperlihatkan gradasi performa yang konsisten dengan kerangka teoretis *bias–variance tradeoff* pada BAB II. Seluruh metrik rata-rata, simpangan baku antar-fold, skor Brier, serta waktu komputasi keenam algoritma disajikan pada **Tabel 13** dan **Gambar 4**.

**Tabel 13. Hasil Benchmark 5-Fold Stratified Cross-Validation Enam Algoritma Kandidat (N_train = 25.928)**

| Algoritma | CV ROC-AUC | CV PR-AUC | CV F1 | CV Prec. | CV Rec. | CV Brier | Waktu |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **LightGBM** | 0,9475 ± 0,0037 | 0,9041 ± 0,0053 | 0,8170 | 0,8527 | 0,7843 | 0,0631 | 4,56 dtk |
| XGBoost | 0,9462 ± 0,0027 | 0,8998 ± 0,0039 | 0,8019 | 0,8143 | 0,7900 | 0,0697 | 3,83 dtk |
| HistGradientBoosting | 0,9425 ± 0,0033 | 0,8961 ± 0,0041 | 0,8072 | 0,8355 | 0,7808 | 0,0694 | 7,50 dtk |
| Random Forest | 0,9283 ± 0,0019 | 0,8764 ± 0,0009 | 0,7994 | 0,8684 | 0,7408 | 0,0749 | 21,73 dtk |
| Decision Tree | 0,8969 ± 0,0020 | 0,8234 ± 0,0029 | 0,7663 | 0,8289 | 0,7150 | 0,0936 | 1,17 dtk |
| Logistic Regression | 0,8778 ± 0,0039 | 0,7332 ± 0,0064 | 0,6469 | 0,5521 | 0,7810 | 0,1352 | 7,34 dtk |

Analisis komparatif menghasilkan empat temuan empiris utama: (1) **Logistic Regression** sebagai *linear baseline* meraih skor terendah (CV ROC-AUC `0,8778`; CV PR-AUC `0,7332`; Brier `0,1352`) karena batas keputusan hiperplane linier gagal memodelkan interaksi non-linier bertingkat antara `loan_grade`, kepemilikan rumah, dan beban bunga; (2) **Decision Tree (CART)** tunggal meningkatkan ROC-AUC ke `0,8969` dan PR-AUC ke `0,8234` melalui partisi ortogonal non-linier, namun terbatasi kapasitas generalisasi pohon tunggal; (3) **Random Forest** menekan varians via *Bagging* (Breiman, 2001) hingga ROC-AUC `0,9283` dan PR-AUC `0,8764`, meskipun memerlukan waktu latih terlama (`21,73` detik); serta (4) seluruh keluarga **Gradient Boosting** mendominasi tiga peringkat teratas, dipimpin oleh **LightGBM** (`ROC-AUC 0,9475 ± 0,0037`; `PR-AUC 0,9041 ± 0,0053`; `F1 0,8170`; `Brier 0,0631`) dalam waktu latih hanya `4,56` detik. Standar deviasi lintas-fold yang sangat sempit (`0,0037` untuk ROC-AUC) menegaskan kestabilan model tanpa gejala *overfitting* (Lessmann et al., 2015; Ke et al., 2017).

![Gambar 4. Perbandingan performa 5-Fold Stratified CV ROC-AUC dan PR-AUC antar enam keluarga algoritma.](figures/fig3_cv_model_benchmark.png)
*Gambar 4. Perbandingan performa 5-Fold Stratified CV ROC-AUC dan PR-AUC antar enam keluarga algoritma.*

### 5.2 Evaluasi Data Uji Hold-Out dan Pembuktian Matematis Lengkap Tiga Skenario Threshold

Model juara **LightGBM** hasil *tuning* (`CV ROC-AUC 0,9490`) dan kalibrasi isotonik diuji satu kali secara ketat pada himpunan uji *hold-out* ($N = 6,483$ pemohon; `5,065` lancar dan `1,418` gagal bayar). Model meraih **Test ROC-AUC 0,9479** (bahkan sedikit melampaui CV `0,9475`), **PR-AUC 0,9051**, dan penurunan tajam **Brier Score menjadi `0,0521`** yang membuktikan keefektifan kalibrasi isotonik dalam meluruskan estimasi probabilitas risiko (Niculescu-Mizil & Caruana, 2005; Brier, 1950). Ringkasan performa pada ketiga ambang batas dan *runtime serving* lokal tercantum dalam **Tabel 14**, diikuti pembuktian matematis langkah demi langkah dari *Confusion Matrix* pada seluruh ketiga skenario *threshold*.

**Tabel 14. Performa Evaluasi Data Uji Hold-Out (N = 6,483) pada Tiga Skenario Threshold & Serving Lokal**

| Skenario Pengoperasian | Thr | ROC-AUC | PR-AUC | Brier | Akurasi | Precision | Recall | F1-Score | TN / FP / FN / TP |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Default Standar | 0,50 | 0,9479 | 0,9051 | 0,0521 | 93,52% | 96,90% | 72,71% | 83,08% | 5,032 / 33 / 387 / 1,031 |
| **Optimal F1-Score** | **0,45** | **0,9479** | **0,9051** | **0,0521** | **93,61%** | **96,48%** | **73,48%** | **83,43%** | **5,027 / 38 / 376 / 1,042** |
| **Optimal Biaya (5:1)** | **0,15** | 0,9479 | 0,9051 | 0,0521 | 87,77% | 67,01% | **86,81%** | 75,64% | 4,459 / 606 / 187 / 1,231 |
| Local Serving (`HistGB`) | 0,65 | 0,9421 | 0,8965 | 0,0541 | 93,55% | 98,73% | 71,44% | 82,90% | 5.052 / 13 / 405 / 1.013 |

**Skenario A: Ambang Optimal F1-Score ($\tau = 0,45$):** Menghasilkan kuadran `TN = 5,027`, `FP = 38`, `FN = 376`, dan `TP = 1,042` pada $N = 6,483$ data uji (`TN + FP = 5,065` pemohon lancar aktual; `FN + TP = 1,418` pemohon gagal bayar aktual).

$$\text{Accuracy} = \frac{1,042 + 5,027}{6,483} = \frac{6,069}{6,483} = 0,936141 \; (93,61\%) \quad [\text{sklearn: } 93,61\%]$$

$$\text{Precision} = \frac{1,042}{1,042 + 38} = \frac{1,042}{1,080} = 0,964815 \; (96,48\%) \quad [\text{sklearn: } 96,48\%]$$

$$\text{Recall} = \frac{1,042}{1,042 + 376} = \frac{1,042}{1,418} = 0,734838 \; (73,48\%) \quad [\text{sklearn: } 73,48\%]$$

$$\text{Specificity} = \frac{5,027}{5,065} = 0,992498 \; (99,25\%), \qquad F_1 = \frac{2 \times 0,964815 \times 0,734838}{0,964815 + 0,734838} = 0,834267 \; (83,43\%) \quad [\text{sklearn: } 83,43\%]$$

**Skenario B: Ambang Default Standar ($\tau = 0,50$):** Menghasilkan kuadran `TN = 5,032`, `FP = 33`, `FN = 387`, dan `TP = 1,031` pada $N = 6,483$ data uji (`TN + FP = 5,065` pemohon lancar aktual; `FN + TP = 1,418` pemohon gagal bayar aktual).

$$\text{Accuracy} = \frac{1,031 + 5,032}{6,483} = \frac{6,063}{6,483} = 0,935215 \; (93,52\%) \quad [\text{sklearn: } 93,52\%]$$

$$\text{Precision} = \frac{1,031}{1,031 + 33} = \frac{1,031}{1,064} = 0,968985 \; (96,90\%) \quad [\text{sklearn: } 96,90\%]$$

$$\text{Recall} = \frac{1,031}{1,031 + 387} = \frac{1,031}{1,418} = 0,727080 \; (72,71\%) \quad [\text{sklearn: } 72,71\%]$$

$$\text{Specificity} = \frac{5,032}{5,065} = 0,993485 \; (99,35\%), \qquad F_1 = \frac{2 \times 0,968985 \times 0,727080}{0,968985 + 0,727080} = 0,830782 \; (83,08\%) \quad [\text{sklearn: } 83,08\%]$$

**Skenario C: Ambang Optimal Biaya Bisnis (5:1) ($\tau = 0,15$):** Menghasilkan kuadran `TN = 4,459`, `FP = 606`, `FN = 187`, dan `TP = 1,231` pada $N = 6,483$ data uji (`TN + FP = 5,065` pemohon lancar aktual; `FN + TP = 1,418` pemohon gagal bayar aktual).

$$\text{Accuracy} = \frac{1,231 + 4,459}{6,483} = \frac{5,690}{6,483} = 0,877680 \; (87,77\%) \quad [\text{sklearn: } 87,77\%]$$

$$\text{Precision} = \frac{1,231}{1,231 + 606} = \frac{1,231}{1,837} = 0,670114 \; (67,01\%) \quad [\text{sklearn: } 67,01\%]$$

$$\text{Recall} = \frac{1,231}{1,231 + 187} = \frac{1,231}{1,418} = 0,868124 \; (86,81\%) \quad [\text{sklearn: } 86,81\%]$$

$$\text{Specificity} = \frac{4,459}{5,065} = 0,880355 \; (88,04\%), \qquad F_1 = \frac{2 \times 0,670114 \times 0,868124}{0,670114 + 0,868124} = 0,756375 \; (75,64\%) \quad [\text{sklearn: } 75,64\%]$$

Seluruh hasil substitusi rumus manual pada ketiga *threshold* terbukti **identik 100% (`0,0000` selisih pembulatan)** terhadap perhitungan pustaka `scikit-learn`. Visualisasi komprehensif kurva ROC, kurva *Precision-Recall*, *Reliability Diagram* sebelum vs sesudah kalibrasi isotonik, dan *Confusion Matrix* uji ditampilkan pada **Gambar 5**.

![Gambar 5. Kurva ROC, Precision-Recall, Reliability Diagram sebelum vs sesudah kalibrasi isotonik, dan Confusion Matrix pada data uji.](figures/fig4_test_diagnostics.png)
*Gambar 5. Kurva ROC, Precision-Recall, Reliability Diagram sebelum vs sesudah kalibrasi isotonik, dan Confusion Matrix pada data uji.*

### 5.3 Analisis Kesalahan (Tipe I vs Tipe II) & Simulasi Dampak Finansial Lima Kebijakan

Pemilihan ambang batas probabilitas merupakan jembatan antara metrik statistik dan kebijakan ekonomi lembaga keuangan (Elkan, 2001; Thomas et al., 2017). Pada rezim optimal F1 ($\tau = 0,45$), model sangat konservatif dalam menolak pemohon sehat (kesalahan Tipe I / `FP = 38`, *Specificity* `99,25%`, *FPR* hanya `0,75%`), namun masih meloloskan `376` peminjam macet (kesalahan Tipe II / *FNR* `26,52%`). Ketika bobot kerugian asimetris $c_{\text{FN}} = 5{,}0$ dan $c_{\text{FP}} = 1{,}0$ diberlakukan, penggeseran ambang keputusan ke $\tau^* = 0,15$ memangkas *False Negative* hampir separuhnya menjadi hanya **`187` kasus** (*Recall* melonjak dari `73,48%` menjadi **`86,81%`**). Konsekuensinya, jumlah penolakan defensif `FP` naik menjadi `606`, namun total eksposur kerugian bersih turun ke titik terendah global (**Tabel 15** dan **Gambar 6**).

**Tabel 15. Simulasi Dampak Finansial Lima Kebijakan Keputusan Kredit pada Data Uji (N = 6,483, Rasio FN:FP = 5:1)**

| Kebijakan / Skenario | FN (Lolos Macet) | FP (Tolak Sehat) | Biaya FN (×5) | Biaya FP (×1) | Total Biaya (Unit) | Reduksi vs Approve-All |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1. Tanpa Model (*Approve-All*) | 1,418 | 0 | 7,090 | 0 | 7,090 | 0,00% (*Baseline*) |
| 2. Blokir Total (*Reject-All*) | 0 | 5,065 | 0 | 5,065 | 5,065 | 28,56% |
| 3. ML Standar ($\tau = 0,50$) | 387 | 33 | 1,935 | 33 | 1,968 | 72,24% |
| 4. ML Optimal F1 ($\tau = 0,45$) | 376 | 38 | 1,880 | 38 | 1,918 | 72,95% |
| **5. ML Optimal Biaya ($\tau = 0,15$)** | **187** | 606 | 935 | 606 | **1,541** | **78,27%** |

![Gambar 6. Kurva optimasi decision threshold untuk meminimalkan kerugian bisnis asimetris (5:1) sekaligus memantau F1-Score.](figures/fig5_threshold_cost_optimization.png)
*Gambar 6. Kurva optimasi decision threshold untuk meminimalkan kerugian bisnis asimetris (5:1) sekaligus memantau F1-Score.*

### 5.4 Pembahasan Studi Ablasi Pre-Underwriting (Full Model vs Tanpa Grade & Suku Bunga)

Dalam alur kerja kredit nyata, variabel `loan_grade` dan `loan_int_rate` merupakan hasil penilaian risiko atau penetapan harga (*risk-based pricing*) yang sering kali baru diterbitkan oleh bank setelah tahap evaluasi awal. Guna memastikan model **CekLayak AI** tidak semata-mata bergantung pada dua atribut tersebut (atau mengalami kebergantungan bocor terhadap kebijakan kredit internal), dilakukan uji ablasi *Pre-Underwriting* dengan menghapus total `loan_grade`, `loan_int_rate`, dan turunannya `interest_burden_ratio`, lalu melatih ulang `LightGBM` terkalibrasi pada sisa 11 fitur fundamental pemohon. Perbandingan berdampingan pada **Tabel 16** menunjukkan bahwa model *pre-underwriting* tetap mempertahankan **ROC-AUC `0,9038`** (`-0,0441` dari model penuh) dan **Precision `95,05%`**, membuktikan kapabilitas skoring dini yang kokoh bagi pemohon baru (*cold-start*).

**Tabel 16. Komparasi Studi Ablasi Pre-Underwriting vs Model Penuh pada Data Uji (tau = 0,50, N = 6,483)**

| Metrik Evaluasi Uji | Model Penuh (15 Fitur, thr=0,50) | Model Pre-Underwriting (11 Fitur, thr=0,50) | Selisih (Delta) | Interpretasi Operasional |
| :--- | :--- | :--- | :--- | :--- |
| ROC-AUC | 0,9479 | 0,9038 | -0,0441 | Daya peringkat tetap di atas `0,90` tanpa *loan_grade*. |
| PR-AUC | 0,9051 | 0,8254 | -0,0797 | Presisi kelas gagal bayar minoritas tetap sangat baik. |
| Brier Score | 0,0521 | 0,0806 | +0,0285 | Ketidakpastian naik tipis karena absennya sinyal suku bunga. |
| Akurasi | 93,52% | 89,63% | -3,89% | Akurasi keseluruhan tetap mendekati 90%. |
| Precision | 96,90% | 95,05% | -1,85% | Alarm penolakan tetap sangat tepercaya (> 95%). |
| Recall | 72,71% | 55,50% | -17,21% | Penurunan recall 17,21% menegaskan nilai tambah `loan_grade` & bunga. |
| Confusion Matrix | 5,032/33/387/1,031 | 5,024/41/631/787 | +244 FN | Pengurangan `FN` besar saat sinyal harga kredit tersedia. |

### 5.5 Interpretabilitas Global (TreeSHAP Top-10) dan Evaluasi Detail Tiga Profil Kasus

Pemeringkatan kontribusi global menggunakan nilai rata-rata mutlak *TreeSHAP* ($\text{mean}|\phi_j|$) pada 1.000 sampel uji (Lundberg & Lee, 2017; Lundberg et al., 2020) membuktikan keselarasan tinggi antara model *LightGBM* dan logika fundamental ekonomi kredit (**Gambar 7** dan **Gambar 8**). Fitur rekayasa **`loan_to_income_calc` (`0,72073`)** menempati peringkat pertama melampaui seluruh atribut bawaan, disusul tipis oleh **`person_income` (`0,71914`)**, **`person_home_ownership_OWN` (`0,58374`)**, **`loan_int_rate` (`0,52548`)**, dan **`loan_intent_VENTURE` (`0,42250`)**. Sepuluh besar pendorong risiko mencakup pula status penyewa rumah (`RENT`, `0,34276`), peringkat kredit (`loan_grade_A` dan `D`), serta tujuan konsolidasi utang (`DEBTCONSOLIDATION`). Hal ini mengonfirmasi bahwa beban cicilan relatif terhadap daya beli penghasilan dan status aset hunian menjadi jangkar utama prediksi kelayakan.

![Gambar 7. Peringkat 12 fitur paling berpengaruh secara global pada model LightGBM (Mean Absolute SHAP).](figures/fig6_feature_importance.png)
*Gambar 7. Peringkat 12 fitur paling berpengaruh secara global pada model LightGBM (Mean Absolute SHAP).*

![Gambar 8. SHAP Beeswarm Plot yang memetakan arah (menaikkan/menurunkan risiko) dan magnitudo kontribusi tiap fitur.](figures/fig7_shap_beeswarm.png)
*Gambar 8. SHAP Beeswarm Plot yang memetakan arah (menaikkan/menurunkan risiko) dan magnitudo kontribusi tiap fitur.*

Selanjutnya, perilaku keputusan model diverifikasi pada tiga profil pemohon simulasi representatif (dikonversi pula ke konteks **IDR** dengan kurs `Rp 16.000/USD`) untuk memastikan konsistensi ordinal dan sensibilitas bisnis seperti diperlihatkan pada **Tabel 17**.

**Tabel 17. Spesifikasi Parameter, Probabilitas Terkalibrasi, dan Keputusan Underwriting Tiga Profil Kasus Simulasi**

| Dimensi Profil Pemohon | Kasus 1: Risiko Rendah | Kasus 2: Perbatasan (*Borderline*) | Kasus 3: Risiko Tinggi |
| :--- | :--- | :--- | :--- |
| Usia & Lama Kerja | 34 thn | Bekerja 8,0 thn | 27 thn | Bekerja 3,0 thn | 23 thn | Bekerja 0,5 thn |
| Pendapatan / Tahun | USD 85.000 (Rp 1.360.000.000) | USD 42.000 (Rp 672.000.000) | USD 24.000 (Rp 384.000.000) |
| Plafon Pinjaman | USD 8.000 (Rp 128.000.000) | USD 11.500 (Rp 184.000.000) | USD 12.000 (Rp 192.000.000) |
| Rasio & Bunga Kontrak | `9,4%` income | Grade `A` | `7,49%` | `27,4%` income | Grade `C` | `13,49%` | `50,0%` income | Grade `E` | `17,99%` |
| Hunian, Tujuan, & Biro | `MORTGAGE` | `HOMEIMPROVEMENT` | `N` | `RENT` | `VENTURE` | `N` | `RENT` | `DEBTCONSOLIDATION` | `Y` |
| **Probabilitas Gagal Bayar** | **0,86%** | **19,27%** | **100,00%** |
| Keputusan Operasional (`thr F1 0,45` / `Biaya 0,15`) | **Layak Disetujui Langsung** | **Perlu Tinjauan Manual / Simulator What-If** | **Tidak Disarankan / Tolak** |

### 5.6 Analisis Kritis, Model Card, Tata Kelola Responsible AI, dan Mitigasi Model Drift

Secara menyeluruh, sistem **CekLayak AI** menunjukkan keunggulan kompetitif pada empat aspek utama: (1) kapasitas diskriminatif tinggi (ROC-AUC `0,9479`, PR-AUC `0,9051`), (2) kalibrasi probabilitas tepercaya (Brier `0,0521`), (3) rekayasa *pipeline* 100% bebas *data leakage*, dan (4) keterbukaan penjelasan *TreeSHAP* serta rekomendasi penurunan plafon *What-If* yang memanusiakan keputusan penolakan kredit (Bussmann et al., 2021).

Meskipun demikian, mengacu pada standar tata kelola *credit scoring* industri (Siddiqi, 2017; Thomas et al., 2017), terdapat tiga prasyarat kritis sebelum penerapan komersial skala penuh: **Pertama (*Domain & Covariate Shift*)**, model dilatih pada data biro kredit berbahasa Inggris berbasis USD sehingga konversi kurs IDR (`Rp 16.000/USD`) hanya bertindak sebagai penyetara daya beli kasar dan belum mencerminkan distribusi pendapatan riil Indonesia maupun aturan penjaminan SLIK OJK. **Kedua (*Tata Kelola Human-in-the-Loop & Fairness*)**, sistem wajib diposisikan sebagai alat *decision support*, bukan penolak otomatis mutlak tanpa hak sanggah, khususnya pada rentang risiko sedang (`0,15 – 0,45`) agar terhindar dari diskriminasi tidak langsung terhadap kelompok usia muda atau penyewa rumah. **Ketiga (*Protokol Pemantauan Drift*)**, institusi pengguna perlu memantau *Population Stability Index (PSI)* pada fitur dominan (`loan_to_income_calc`, `person_income`, dan `loan_int_rate`) secara kuartalan dan memicu pelatihan ulang (*retraining*) serta kalibrasi isotonik ulang apabila terjadi pergeseran suku bunga acuan makroekonomi.

## BAB VI: Kesimpulan dan Saran

### 6.1 Kesimpulan

Berdasarkan seluruh rangkaian audit data, pemodelan, pengujian matematis, dan implementasi prototipe, dapat ditarik lima kesimpulan utama yang menjawab tuntas seluruh rumusan masalah:

1. Audit forensik dan pembersihan deterministik berhasil mengkurasi *Credit Risk Dataset* dari 32.581 observasi mentah menjadi 32.411 baris bersih (prevalensi gagal bayar 21,87%) dengan eliminasi total 165 duplikat serta anomali usia dan lama kerja, dipadukan dengan empat fitur rasio deterministik (`interest_burden_ratio` $r = +0{,}4602$, `loan_to_income_calc` $r = +0{,}3862$) dan penskalaan selektif `RobustScaler` dalam `ColumnTransformer` bebas kebocoran data.
2. Dari komparasi enam algoritma via *5-Fold Stratified CV*, **LightGBM** unggul sebagai arsitektur terbaik (`CV ROC-AUC 0,9475 ± 0,0037`; meningkat menjadi `0,9490` pasca-*tuning* `RandomizedSearchCV`), mengungguli *XGBoost* (`0,9462`), *HistGradientBoosting* (`0,9425`), *Random Forest* (`0,9283`), *Decision Tree* (`0,8969`), dan *Logistic Regression* (`0,8778`).
3. Pada pengujian *hold-out* ($N = 6.483$), model terkalibrasi isotonik meraih **ROC-AUC 0,9479**, **PR-AUC 0,9051**, **Brier Score 0,0521**, serta **Akurasi 93,61%** dan **F1-Score 83,43%** pada $\tau = 0,45$, dengan pembuktian manual *Confusion Matrix* identik 100% terhadap `scikit-learn`. Optimasi *cost-sensitive thresholding* ($\tau = 0,15$) menekan biaya risiko sebesar **78,27%** (dari `7.090` menjadi `1.541` unit).
4. Uji ablasi *pre-underwriting* tanpa `loan_grade` dan `loan_int_rate` tetap mempertahankan **ROC-AUC 0,9038** dan **Precision 95,05%**, sedangkan interpretasi *TreeSHAP* mengonfirmasi `loan_to_income_calc` (`0,72073`) dan `person_income` (`0,71914`) sebagai penentu dominan serta memvalidasi konsistensi tiga profil simulasi (`0,86%`, `19,27%`, dan `100,00%`).
5. Seluruh model dan penjelasan XAI berhasil diwujudkan ke dalam aplikasi prototipe **CekLayak AI** (`Streamlit`) bertema *Private Banking* dengan konversi otomatis **IDR ↔ USD**, simulator *What-If*, serta skoring *batch* CSV yang lulus seluruh uji otomatis (`pytest 3/3 passed`).

### 6.2 Keterbatasan dan Saran Pengembangan

1. **Jangka Pendek (Kalibrasi Data Lokal Indonesia & Evaluasi Fairness):** Melakukan pelatihan ulang (*domain adaptation*) memakai data historis pengajuan kredit teranonimisasi dari lembaga keuangan Indonesia (termasuk variabel SLIK OJK) beserta audit metrik keadilan (*Demographic Parity* & *Equal Opportunity*) lintas kelompok usia.
2. **Jangka Menengah (Pemantauan Drift Otomatis PSI & Brier Tracking):** Mengintegrasikan dasbor pemantauan *Population Stability Index (PSI)* dan kalibrasi *Brier Score* berkala sehingga perubahan suku bunga makro atau profil pemohon terdeteksi dini sebelum akurasi menurun (Siddiqi, 2017).
3. **Jangka Panjang (Integrasi Fitur Perilaku Arus Kas Open Banking & Reject Inference):** Memperkaya data statis aplikasi dengan agregasi transaksi arus kas bulanan, volatilitas saldo tabungan, serta teknik *reject inference* pada pengajuan yang sebelumnya ditolak (Khandani et al., 2010; Bhatore et al., 2020).

## Daftar Pustaka

1. Baesens, B., Van Gestel, T., Viaene, S., Stepanova, M., Suykens, J., & Vanthienen, J. (2003). Benchmarking state-of-the-art classification algorithms for credit scoring. *Journal of the Operational Research Society*, *54*(6), 627–635.
2. Bhatore, S., Mohan, L., & Reddy, Y. R. (2020). Machine learning techniques for credit risk evaluation: A systematic literature review. *Journal of Banking and Financial Technology*, *4*, 111–138.
3. Bishop, C. M. (2006). *Pattern recognition and machine learning*. Springer.
4. Breiman, L. (2001). Random forests. *Machine Learning*, *45*(1), 5–32.
5. Breiman, L., Friedman, J., Stone, C. J., & Olshen, R. A. (1984). *Classification and regression trees*. Wadsworth.
6. Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review*, *78*(1), 1–3.
7. Bussmann, N., Giudici, P., Marinelli, D., & Papenbrock, J. (2021). Explainable machine learning in credit risk management. *Computational Economics*, *57*(1), 203–216. https://doi.org/10.1007/s10614-020-10042-0
8. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794.
9. Elkan, C. (2001). The foundations of cost-sensitive learning. *Proceedings of the 17th International Joint Conference on Artificial Intelligence (IJCAI)*, 973–978.
10. Fawcett, T. (2006). An introduction to ROC analysis. *Pattern Recognition Letters*, *27*(8), 861–874.
11. Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics*, *29*(5), 1189–1232.
12. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The elements of statistical learning: Data mining, inference, and prediction* (2nd ed.). Springer.
13. Hosmer, D. W., Lemeshow, S., & Sturdivant, R. X. (2013). *Applied logistic regression* (3rd ed.). John Wiley & Sons.
14. Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, *6*(4), Article 15, 1–21. https://doi.org/10.1145/2382577.2382579
15. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems*, *30*, 3146–3154.
16. Khandani, A. E., Kim, A. J., & Lo, A. W. (2010). Consumer credit-risk models via machine-learning algorithms. *Journal of Banking & Finance*, *34*(11), 2767–2787.
17. Lao Tse. (2020). *Credit risk dataset* [Dataset]. Kaggle. https://www.kaggle.com/datasets/laotse/credit-risk-dataset
18. Lessmann, S., Baesens, B., Seow, H. V., & Thomas, L. C. (2015). Benchmarking state-of-the-art classification algorithms for credit scoring: An update of research. *European Journal of Operational Research*, *247*(1), 124–136.
19. Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, *2*(1), 56–67. https://doi.org/10.1038/s42256-019-0138-9
20. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, *30*, 4765–4774.
21. Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. *Proceedings of the 22nd International Conference on Machine Learning (ICML)*, 625–632.
22. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, *12*, 2825–2830.
23. Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*, *10*(3), e0118432.
24. Siddiqi, N. (2017). *Intelligent credit scoring: Building and implementing better credit risk scorecards* (2nd ed.). John Wiley & Sons.
25. Thomas, L. C., Crook, J. N., & Edelman, D. B. (2017). *Credit scoring and its applications* (2nd ed.). Society for Industrial and Applied Mathematics. https://doi.org/10.1137/1.9781611974560
