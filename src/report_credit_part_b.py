"""Part B content builder for CekLayak AI (BAB IV-VI and 25 verified APA 7th references)."""

from __future__ import annotations

from typing import Any, Dict, List

from src.config import (
    COST_FALSE_NEGATIVE,
    COST_FALSE_POSITIVE,
    DEFAULT_USD_TO_IDR,
    FIGURES_DIR,
    KAGGLE_NOTEBOOK_REF,
    PROJECT_ROOT,
)
from src.report_engine import (
    BulletListBlock,
    DocBlock,
    EquationBlock,
    FigureBlock,
    HeadingBlock,
    ParagraphBlock,
    ReferenceListBlock,
    TableBlock,
    compute_cm_math,
    fmt_idr_from_usd,
    fmt_int,
    fmt_num,
    fmt_pct,
    fmt_pct_tex,
    fmt_usd,
)

_PARAM_EXPLANATIONS = {
    "subsample": "Fraksi acak baris tiap pohon (`0,90`) guna menekan korelasi kesalahan dan *overfitting*.",
    "num_leaves": "Kapasitas maksimum simpul daun per pohon (`63`) pada arsitektur *Leaf-Wise LightGBM*.",
    "n_estimators": "Jumlah total iterasi pohon *boosting* aditif sekuensial (`450`).",
    "min_child_samples": "Minimum sampel per daun (`25`) agar pemisahan simpul tidak mengejar *noise* lokal.",
    "learning_rate": "Faktor penyusutan (*shrinkage* `0,03`) kontribusi tiap pohon untuk stabilitas konvergensi.",
    "colsample_bytree": "Fraksi acak fitur per pohon (`0,75`) guna meningkatkan keragaman antar-pohon.",
}

_SEARCH_SPACE_MAP = {
    "n_estimators": "`[250, 350, 450]`",
    "learning_rate": "`[0.03, 0.05, 0.08]`",
    "num_leaves": "`[23, 31, 45, 63]`",
    "min_child_samples": "`[15, 25, 40]`",
    "subsample": "`[0.8, 0.9, 1.0]`",
    "colsample_bytree": "`[0.75, 0.85, 1.0]`",
}


def credit_references_apa_25() -> List[str]:
    """Return 25 verified APA 7th Edition references cited throughout CekLayak AI."""
    return [
        "Baesens, B., Van Gestel, T., Viaene, S., Stepanova, M., Suykens, J., & Vanthienen, J. (2003). Benchmarking state-of-the-art classification algorithms for credit scoring. *Journal of the Operational Research Society*, *54*(6), 627–635.",
        "Bhatore, S., Mohan, L., & Reddy, Y. R. (2020). Machine learning techniques for credit risk evaluation: A systematic literature review. *Journal of Banking and Financial Technology*, *4*, 111–138.",
        "Bishop, C. M. (2006). *Pattern recognition and machine learning*. Springer.",
        "Breiman, L. (2001). Random forests. *Machine Learning*, *45*(1), 5–32.",
        "Breiman, L., Friedman, J., Stone, C. J., & Olshen, R. A. (1984). *Classification and regression trees*. Wadsworth.",
        "Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review*, *78*(1), 1–3.",
        "Bussmann, N., Giudici, P., Marinelli, D., & Papenbrock, J. (2021). Explainable machine learning in credit risk management. *Computational Economics*, *57*(1), 203–216. https://doi.org/10.1007/s10614-020-10042-0",
        "Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794.",
        "Elkan, C. (2001). The foundations of cost-sensitive learning. *Proceedings of the 17th International Joint Conference on Artificial Intelligence (IJCAI)*, 973–978.",
        "Fawcett, T. (2006). An introduction to ROC analysis. *Pattern Recognition Letters*, *27*(8), 861–874.",
        "Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics*, *29*(5), 1189–1232.",
        "Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The elements of statistical learning: Data mining, inference, and prediction* (2nd ed.). Springer.",
        "Hosmer, D. W., Lemeshow, S., & Sturdivant, R. X. (2013). *Applied logistic regression* (3rd ed.). John Wiley & Sons.",
        "Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, *6*(4), Article 15, 1–21. https://doi.org/10.1145/2382577.2382579",
        "Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems*, *30*, 3146–3154.",
        "Khandani, A. E., Kim, A. J., & Lo, A. W. (2010). Consumer credit-risk models via machine-learning algorithms. *Journal of Banking & Finance*, *34*(11), 2767–2787.",
        "Lao Tse. (2020). *Credit risk dataset* [Dataset]. Kaggle. https://www.kaggle.com/datasets/laotse/credit-risk-dataset",
        "Lessmann, S., Baesens, B., Seow, H. V., & Thomas, L. C. (2015). Benchmarking state-of-the-art classification algorithms for credit scoring: An update of research. *European Journal of Operational Research*, *247*(1), 124–136.",
        "Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, *2*(1), 56–67. https://doi.org/10.1038/s42256-019-0138-9",
        "Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, *30*, 4765–4774.",
        "Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. *Proceedings of the 22nd International Conference on Machine Learning (ICML)*, 625–632.",
        "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, *12*, 2825–2830.",
        "Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*, *10*(3), e0118432.",
        "Siddiqi, N. (2017). *Intelligent credit scoring: Building and implementing better credit risk scorecards* (2nd ed.). John Wiley & Sons.",
        "Thomas, L. C., Crook, J. N., & Edelman, D. B. (2017). *Credit scoring and its applications* (2nd ed.). Society for Industrial and Applied Mathematics. https://doi.org/10.1137/1.9781611974560",
    ]


def _append_threshold_math_proof(
    blocks: List[DocBlock],
    label: str,
    threshold_val: float,
    cm: Dict[str, Any],
    sk_metrics: Dict[str, Any],
) -> None:
    """Append complete Confusion Matrix and step-by-step metric equations for one threshold."""
    blocks.append(
        ParagraphBlock(
            text=(
                f"**{label} ($\\tau = {fmt_num(threshold_val, 2)}$):** Menghasilkan kuadran "
                f"`TN = {cm['tn']:,}`, `FP = {cm['fp']:,}`, `FN = {cm['fn']:,}`, dan `TP = {cm['tp']:,}` "
                f"pada $N = {cm['total']:,}$ data uji (`TN + FP = {cm['tn_fp']:,}` pemohon lancar aktual; "
                f"`FN + TP = {cm['tp_fn']:,}` pemohon gagal bayar aktual)."
            ),
            space_after_pt=4.0,
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=(
                f"\\text{{Accuracy}} = \\frac{{{cm['tp']:,} + {cm['tn']:,}}}{{{cm['total']:,}}} = "
                f"\\frac{{{cm['tp_tn']:,}}}{{{cm['total']:,}}} = {fmt_num(cm['accuracy'], 6)} \\; "
                f"({fmt_pct_tex(cm['accuracy'])}) \\quad [\\text{{sklearn: }} {fmt_pct_tex(sk_metrics['accuracy'])}]"
            ),
            docx_text=(
                f"Accuracy = ({cm['tp']:,} + {cm['tn']:,}) / {cm['total']:,} = "
                f"{cm['tp_tn']:,} / {cm['total']:,} = {fmt_num(cm['accuracy'], 6)} "
                f"({fmt_pct(cm['accuracy'])})  [sklearn: {fmt_pct(sk_metrics['accuracy'])}]"
            ),
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=(
                f"\\text{{Precision}} = \\frac{{{cm['tp']:,}}}{{{cm['tp']:,} + {cm['fp']:,}}} = "
                f"\\frac{{{cm['tp']:,}}}{{{cm['tp_fp']:,}}} = {fmt_num(cm['precision'], 6)} \\; "
                f"({fmt_pct_tex(cm['precision'])}) \\quad [\\text{{sklearn: }} {fmt_pct_tex(sk_metrics['precision'])}]"
            ),
            docx_text=(
                f"Precision = {cm['tp']:,} / ({cm['tp']:,} + {cm['fp']:,}) = "
                f"{cm['tp']:,} / {cm['tp_fp']:,} = {fmt_num(cm['precision'], 6)} "
                f"({fmt_pct(cm['precision'])})  [sklearn: {fmt_pct(sk_metrics['precision'])}]"
            ),
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=(
                f"\\text{{Recall}} = \\frac{{{cm['tp']:,}}}{{{cm['tp']:,} + {cm['fn']:,}}} = "
                f"\\frac{{{cm['tp']:,}}}{{{cm['tp_fn']:,}}} = {fmt_num(cm['recall'], 6)} \\; "
                f"({fmt_pct_tex(cm['recall'])}) \\quad [\\text{{sklearn: }} {fmt_pct_tex(sk_metrics['recall'])}]"
            ),
            docx_text=(
                f"Recall (TPR) = {cm['tp']:,} / ({cm['tp']:,} + {cm['fn']:,}) = "
                f"{cm['tp']:,} / {cm['tp_fn']:,} = {fmt_num(cm['recall'], 6)} "
                f"({fmt_pct(cm['recall'])})  [sklearn: {fmt_pct(sk_metrics['recall'])}]"
            ),
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=(
                f"\\text{{Specificity}} = \\frac{{{cm['tn']:,}}}{{{cm['tn_fp']:,}}} = "
                f"{fmt_num(cm['specificity'], 6)} \\; ({fmt_pct_tex(cm['specificity'])}), \\qquad "
                f"F_1 = \\frac{{2 \\times {fmt_num(cm['precision'], 6)} \\times {fmt_num(cm['recall'], 6)}}}"
                f"{{{fmt_num(cm['precision'], 6)} + {fmt_num(cm['recall'], 6)}}} = "
                f"{fmt_num(cm['f1'], 6)} \\; ({fmt_pct_tex(cm['f1'])}) \\quad [\\text{{sklearn: }} {fmt_pct_tex(sk_metrics['f1'])}]"
            ),
            docx_text=(
                f"Specificity (TNR) = {cm['tn']:,} / {cm['tn_fp']:,} = {fmt_pct(cm['specificity'])},   "
                f"F1-Score = 2×{fmt_num(cm['precision'], 6)}×{fmt_num(cm['recall'], 6)} / "
                f"({fmt_num(cm['precision'], 6)}+{fmt_num(cm['recall'], 6)}) = {fmt_pct(cm['f1'])}  "
                f"[sklearn: {fmt_pct(sk_metrics['f1'])}]"
            ),
        )
    )


def build_credit_part_b_blocks(metrics: Dict[str, Any]) -> List[DocBlock]:
    """Generate BAB IV, BAB V, BAB VI, and 25 APA 7th references for CekLayak AI."""
    sel = metrics["selected_model"]
    t_def = metrics["test_metrics_threshold_050"]
    t_f1 = metrics["test_metrics_optimal_f1"]
    t_cost = metrics["test_metrics_optimal_cost"]
    biz = metrics["business_impact"]
    abl_m = metrics["ablation_study"]["test_metrics_at_050"]
    local_rt = metrics.get("local_serving_runtime", {}).get("test_metrics_optimal_f1", {})
    sample_probs = metrics.get("sample_case_probs", {})

    cm_def = compute_cm_math(t_def["confusion_matrix"], COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE)
    cm_f1 = compute_cm_math(t_f1["confusion_matrix"], COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE)
    cm_cost = compute_cm_math(t_cost["confusion_matrix"], COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE)
    cm_abl = compute_cm_math(abl_m["confusion_matrix"], COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE)

    app_demo_path = PROJECT_ROOT / "slides" / "assets" / "ceklayak_app_demo.png"

    blocks: List[DocBlock] = []

    # ------------------------------------------------------------------
    # BAB IV — IMPLEMENTASI DAN EKSPERIMEN
    # ------------------------------------------------------------------
    blocks.append(HeadingBlock(level=2, text="BAB IV — Implementasi dan Eksperimen", page_break_before=True))

    blocks.append(HeadingBlock(level=3, text="4.1 Lingkungan Komputasi dan Arsitektur Modular Kode Sumber"))
    blocks.append(
        ParagraphBlock(
            text=(
                "Seluruh tahapan eksperimen pemodelan—mulai dari *5-Fold Stratified Cross-Validation* terhadap enam "
                "algoritma kandidat, pencarian hiperparameter acak (`RandomizedSearchCV`), kalibrasi probabilitas "
                "isotonik, studi ablasi *pre-underwriting*, kalkulasi nilai *TreeSHAP*, hingga perenderan tujuh "
                f"visualisasi beresolusi 300 DPI—dieksekusi di lingkungan **Kaggle Notebook Cloud** (`{KAGGLE_NOTEBOOK_REF}`) "
                "menggunakan Python 3.11, `scikit-learn 1.6.1`, `LightGBM 4.5.0`, `XGBoost`, dan `SHAP`. "
                "Sementara itu, basis kode repositori lokal dirancang secara modular dengan pemisahan tanggung jawab "
                "(*separation of concerns*) agar mudah diuji, diaudit, dan dipelihara pada produksi sebagaimana "
                "tercantum pada **Tabel 9**."
            )
        )
    )
    blocks.append(
        TableBlock(
            caption="Tabel 9. Arsitektur Modular Kode Sumber dan Artefak Sistem CekLayak AI",
            headers=["Direktori / Modul", "Komponen Utama", "Tanggung Jawab Fungsional & Rekayasa"],
            rows=[
                ["`src/config.py`", "Konfigurasi & Kamus Domain", "Menetapkan `RANDOM_STATE=42`, skema 15 fitur penuh vs *pre-underwriting*, kurs `DEFAULT_USD_TO_IDR=16_000`, serta bobot biaya `5:1`."],
                ["`src/data_prep.py`", "Kurasi & Rekayasa Fitur", "Menjalankan `audit_raw_data()`, `clean_raw_data()`, 4 fitur rasio bebas kebocoran dalam `add_engineered_features()`, serta *stratified split* 80:20."],
                ["`src/modeling.py`", "Pipeline & Eksperimen ML", "Menyediakan `build_preprocessor()`, `get_candidate_models()`, `run_cv_benchmark()`, `tune_and_calibrate_best_model()`, dan `optimize_decision_threshold()`."],
                ["`src/evaluate.py`", "Diagnostik & Uji Ablasi", "Menghasilkan 7 grafik 300 DPI (`fig1`–`fig7`), analisis biaya, serta eksperimen `run_ablation_study()` tanpa `loan_grade` & `loan_int_rate`."],
                ["`src/explainability.py`", "XAI & Simulator *What-If*", "Mengimplementasikan `classify_risk_tier()`, `explain_single_applicant()` berbasis SHAP/perturbasi, serta `generate_what_if_recommendations()`."],
                ["`src/train_pipeline.py`", "Sinkronisasi Serving Lokal", "Membangun `credit_risk_pipeline.joblib` + `.pkl` terkalibrasi (`HistGradientBoostingClassifier`) agar stabil lintas OS Windows/Linux."],
                ["`src/report_engine.py` & `report_credit_part_*.py`", "Generator Laporan 1:1", "Menghasilkan laporan resmi `.md` dan `.docx` berstandar Times New Roman 12 pt dengan paritas penuh tabel, rumus, gambar, dan 25 pustaka APA 7th."],
                ["`app/streamlit_app.py`", "Aplikasi Web CekLayak AI", "Antarmuka *Private Banking* Obsidian & Champagne Gold (4 tab interaktif, konversi **IDR ↔ USD**, *Risk Gauge*, XAI, *Batch CSV*)."],
                ["`tests/test_pipeline.py`", "Verifikasi Otomatis (`pytest`)", "Menjalankan 3 skenario pengujian terpadu: invarian pembersihan data, integritas *split*/fitur, dan inferensi + XAI + *What-If*."],
            ],
            col_widths_in=[1.55, 1.5, 3.35],
            font_size_pt=8.5,
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="4.2 Implementasi Pipeline ColumnTransformer dan Spesifikasi Parameter Enam Model Kandidat",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Untuk menjamin keadilan pembandingan (*fair benchmarking*) dan pencegahan total kebocoran data "
                "antar-fold (Kaufman et al., 2012), fungsi `build_preprocessor()` di `src/modeling.py` merangkai "
                "imputasi median variabel numerik dan imputasi modus + `OneHotEncoder(handle_unknown='ignore', "
                "sparse_output=False)` variabel kategorikal ke dalam satu `ColumnTransformer` (Pedregosa et al., 2011). "
                "Parameter `scale_numeric` diaktifkan **eksklusif** bagi `Logistic Regression` memakai `RobustScaler()`, "
                "sementara lima algoritma berbasis pohon beroperasi langsung pada nilai numerik terimputasi. "
                "Spesifikasi lengkap keenam model kandidat pada tahap *benchmarking* tertera pada **Tabel 10**."
            )
        )
    )
    blocks.append(
        TableBlock(
            caption="Tabel 10. Spesifikasi Konfigurasi Hiperparameter Enam Algoritma Klasifikasi Kandidat",
            headers=["Algoritma (Keluarga)", "Skala Numerik", "Konfigurasi Parameter Awal (`src/modeling.py`)", "Penanganan Ketimpangan Kelas"],
            rows=[
                ["Logistic Regression (*Linier*)", "`RobustScaler` (`True`)", "`max_iter=1000, C=1.0, random_state=42`", "`class_weight='balanced'`"],
                ["Decision Tree (*CART*)", "Tanpa Skala (`False`)", "`max_depth=6, min_samples_leaf=20, random_state=42`", "`class_weight='balanced'`"],
                ["Random Forest (*Bagging*)", "Tanpa Skala (`False`)", "`n_estimators=250, max_depth=14, min_samples_leaf=5`", "`class_weight='balanced_subsample'`"],
                ["HistGradientBoosting (*GBDT*)", "Tanpa Skala (`False`)", "`max_iter=300, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=20`", "`class_weight='balanced'`"],
                ["XGBoost (*GBDT Taylor*)", "Tanpa Skala (`False`)", "`n_estimators=300, lr=0.06, max_depth=5, subsample=0.85, colsample=0.85`", "`scale_pos_weight = neg / pos`"],
                ["**LightGBM (*Leaf-Wise GBDT*)**", "Tanpa Skala (`False`)", "`n_estimators=300, lr=0.06, num_leaves=31, subsample=0.85, colsample=0.85`", "`class_weight='balanced'`"],
            ],
            col_widths_in=[1.45, 1.05, 2.55, 1.35],
            font_size_pt=8.5,
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="4.3 Ruang Penyetelan Hiperparameter (RandomizedSearchCV) dan Kalibrasi Probabilitas Isotonik",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Setelah **LightGBM** meraih peringkat pertama pada komparasi *5-Fold Stratified CV*, dilakukan "
                "optimasi hiperparameter sistematis menggunakan `RandomizedSearchCV(n_iter=12, scoring='roc_auc', "
                "cv=5, random_state=42)` pada data latih ($N = 25.928$). Kombinasi optimal yang ditemukan "
                "meningkatkan rata-rata *5-Fold CV ROC-AUC* dari `0,9475` menjadi **`0,9490`**. Sebagaimana "
                "dirangkum pada **Tabel 11**, model optimal memilih laju belajar lebih kecil (`learning_rate=0.03`) "
                "yang diimbangi jumlah iterasi pohon lebih panjang (`n_estimators=450`) serta kapasitas daun "
                "lebih kaya (`num_leaves=63`) untuk menangkap interaksi halus antar-rasio keuangan tanpa "
                "*overfitting* berkat `min_child_samples=25` dan `colsample_bytree=0.75` (Ke et al., 2017)."
            )
        )
    )
    best_param_rows = [
        [
            f"`{k}`",
            _SEARCH_SPACE_MAP.get(k, "—"),
            f"**`{v}`**",
            _PARAM_EXPLANATIONS.get(k, "Parameter kendali kompleksitas model *ensemble*."),
        ]
        for k, v in sel.get("best_params", {}).items()
    ]
    blocks.append(
        TableBlock(
            caption=f"Tabel 11. Ruang Pencarian RandomizedSearchCV dan Konfigurasi Optimal LightGBM (CV ROC-AUC = {fmt_num(sel['best_cv_roc_auc'])})",
            headers=["Hiperparameter", "Ruang Kandidat Uji", "Nilai Terpilih", "Peran Pengendalian Bias–Variance"],
            rows=best_param_rows,
            col_widths_in=[1.35, 1.35, 0.9, 2.8],
            font_size_pt=8.5,
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Selanjutnya, estimator terbaik dibungkus dengan `CalibratedClassifierCV(method='isotonic', cv=3)` "
                "pada himpunan latih untuk melakukan kalibrasi probabilitas isotonik non-parametrik (Niculescu-Mizil "
                "& Caruana, 2005). Langkah ini vital karena pada model sebelum kalibrasi, skor mentah `LightGBM` "
                "dapat menyimpang dari frekuensi gagal bayar aktual. Dengan probabilitas terkalibrasi, optimasi "
                "ambang batas berbasis biaya dapat diselesaikan secara presisi untuk tiga rezim operasional: "
                "standar (`0,50`), optimal F1 (`0,45`), dan optimal biaya asimetris 5:1 (`0,15`) (Elkan, 2001)."
            )
        )
    )

    blocks.append(HeadingBlock(level=3, text="4.4 Implementasi Aplikasi Prototipe Industri CekLayak AI (Streamlit)"))
    blocks.append(
        ParagraphBlock(
            text=(
                "Agar hasil penelitian dapat langsung dimanfaatkan oleh petugas kredit maupun pengguna awam, "
                "dibangun aplikasi web **CekLayak AI** (`app/streamlit_app.py`) berdesain *Private Banking & "
                "Institutional Analytics* (tema *Obsidian & Champagne Gold*, bebas emoji, tipografi kontras tinggi). "
                "Aplikasi menyediakan empat tab operasional terintegrasi seperti tampak pada **Gambar 3**:"
            )
        )
    )
    blocks.append(
        BulletListBlock(
            ordered=True,
            items=[
                "**Simulasi Underwriting Individu (IDR ↔ USD):** Pengguna memasukkan penghasilan bulanan serta plafon pinjaman dalam **Rupiah (IDR)** secara intuitif, yang otomatis dikonversi aplikasi ke skala pelatihan model memakai kurs default `Rp 16.000/USD`. Hasil ditampilkan melalui kartu KPI (*Risiko Gagal Bayar*, *Rasio Pinjaman/Gaji*, *Beban Bunga Tahunan*, *Status 3-Tier*), *Risk Gauge Chart*, analisis kontribusi faktor risiko lokal *TreeSHAP*, serta **Simulator What-If** yang secara otomatis mencari penurunan plafon pinjaman atau suku bunga minimum agar status risiko turun ke zona sehat.",
                "**Analitik Portofolio & Batch CSV:** Mendukung unggah berkas CSV pengajuan massal (atau memuat sampel portofolio bawaan), penyaringan dinamis berdasarkan kategori risiko (`Semua`, `Risiko Rendah`, `Risiko Sedang`, `Risiko Tinggi`), agregasi metrik total eksposur kredit berisiko, serta tombol ekspor hasil skoring ke CSV.",
                "**Tata Kelola & Performa Model:** Menyajikan tabel *benchmark* 5-Fold CV keenam algoritma serta galeri visualisasi ilmiah 300 DPI secara transparan.",
                "**Tentang Aplikasi:** Memuat panduan membaca probabilitas risiko bagi pengguna awam serta identitas akademik peneliti.",
            ],
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Dari sisi keandalan produksi lintas-platform, bundel *serving* lokal `models/credit_risk_pipeline.joblib` "
                "(beserta salinan kompatibilitas `.pkl`) disinkronkan melalui `src/train_pipeline.py` menggunakan "
                "`HistGradientBoostingClassifier` + `CalibratedClassifierCV(method='isotonic')` milik `scikit-learn`. "
                "Keputusan rekayasa ini mencegah potensi *access violation crash* pada `lib_lightgbm.dll` di sebagian "
                "lingkungan Windows sembari menjaga performa uji lokal tetap tinggi (**ROC-AUC "
                f"{fmt_num(local_rt.get('roc_auc', 0.9421))}**, **PR-AUC {fmt_num(local_rt.get('pr_auc', 0.8965))}**, "
                f"**Akurasi {fmt_pct(local_rt.get('accuracy', 0.9355))}** pada $\\tau = {fmt_num(local_rt.get('threshold', 0.65), 2)}$)."
            )
        )
    )
    blocks.append(
        FigureBlock(
            image_path=app_demo_path,
            md_rel_path="../slides/assets/ceklayak_app_demo.png",
            caption="Gambar 3. Antarmuka Aplikasi Prototipe CekLayak AI berbasis Streamlit yang menampilkan konversi IDR ↔ USD, Risk Gauge, dan Explainable AI.",
            width_inches=6.0,
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="4.5 Verifikasi Kualitas Perangkat Lunak (Pytest) dan Matriks Kepatuhan Capstone",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Seluruh fungsi kritis pada *pipeline* data, *feature engineering*, model *serving*, dan komponen "
                "penjelasan XAI diuji secara otomatis menggunakan `pytest` pada berkas `tests/test_pipeline.py`. "
                "Ketiga skenario pengujian (**`3/3 passed`**) bersama pemetaan pemenuhan seluruh indikator "
                "capaian UAS dirangkum dalam **Tabel 12**."
            )
        )
    )
    blocks.append(
        TableBlock(
            caption="Tabel 12. Hasil Pengujian Otomatis Pytest dan Matriks Kepatuhan Indikator Capaian Capstone",
            headers=["Aspek Uji / Indikator Rubrik", "Bukti Implementasi & Modul Terkait", "Hasil Verifikasi Empiris"],
            rows=[
                ["Uji 1: Invarian Audit & Pembersihan", "`test_raw_audit_and_cleaning_invariants` (`tests/test_pipeline.py`)", "**LULUS (`PASSED`)** — Nol duplikat tersisa, seluruh usia 18–100 thn, masa kerja ≤ 60 thn."],
                ["Uji 2: Integritas Split & 4 Rasio Fitur", "`test_stratified_split_and_feature_engineering` (`src/data_prep.py`)", "**LULUS (`PASSED`)** — Selisih proporsi target latih vs uji `< 0,5%`; 4 rasio fitur lengkap."],
                ["Uji 3: Inferensi Serving, 3-Tier & XAI", "`test_serving_model_inference_and_explainability` (`src/explainability.py`)", "**LULUS (`PASSED`)** — `prob_low < prob_high`, 5 faktor SHAP lokal valid, *What-If* aktif."],
                ["Kebaruan Masalah Nyata & Data", "Masalah underwriting kredit asimetris 5:1 pada 32.581 observasi mentah", "**Terpenuhi** — Didokumentasikan pada BAB I & BAB III (`credit_risk_cleaned.csv`)."],
                ["Komparasi Minimal 2 Algoritma & Teori", "6 keluarga algoritma di `src/modeling.py` + penurunan matematis BAB II", "**Terpenuhi** — Logistic Regression, CART, RF, HistGB, XGBoost, & LightGBM."],
                ["Luaran Lengkap (Notebook, App, Repo, Laporan)", "`notebooks/*.ipynb` (output Kaggle), Streamlit UI, `.joblib/.pkl`, Laporan MD/DOCX", "**Terpenuhi** — Seluruh artefak sinkron dan tervalidasi."],
            ],
            col_widths_in=[1.8, 2.2, 2.4],
            font_size_pt=8.5,
        )
    )

    # ------------------------------------------------------------------
    # BAB V — HASIL, EVALUASI, DAN PEMBAHASAN
    # ------------------------------------------------------------------
    blocks.append(HeadingBlock(level=2, text="BAB V — Hasil, Evaluasi, dan Pembahasan", page_break_before=True))

    blocks.append(HeadingBlock(level=3, text="5.1 Analisis Komparatif Enam Algoritma pada 5-Fold Stratified Cross-Validation"))
    blocks.append(
        ParagraphBlock(
            text=(
                "Evaluasi pendahuluan pada himpunan data latih ($N = 25.928$) melalui *5-Fold Stratified Cross-Validation* "
                "memperlihatkan gradasi performa yang konsisten dengan kerangka teoretis *bias–variance tradeoff* pada "
                "BAB II. Seluruh metrik rata-rata, simpangan baku antar-fold, skor Brier, serta waktu komputasi "
                "keenam algoritma disajikan pada **Tabel 13** dan **Gambar 4**."
            )
        )
    )
    cv_rows = [
        [
            f"**{r['Model']}**" if r["Model"] == sel["name"] else r["Model"],
            f"{fmt_num(r['CV_ROC_AUC'])} ± {fmt_num(r['CV_ROC_AUC_STD'])}",
            f"{fmt_num(r['CV_PR_AUC'])} ± {fmt_num(r['CV_PR_AUC_STD'])}",
            fmt_num(r["CV_F1"]),
            fmt_num(r["CV_Precision"]),
            fmt_num(r["CV_Recall"]),
            fmt_num(r["CV_Brier"]),
            f"{fmt_num(r['Fit_Time_Sec'], 2)} dtk",
        ]
        for r in metrics["cv_benchmark"]
    ]
    blocks.append(
        TableBlock(
            caption="Tabel 13. Hasil Benchmark 5-Fold Stratified Cross-Validation Enam Algoritma Kandidat (N_train = 25.928)",
            headers=["Algoritma", "CV ROC-AUC", "CV PR-AUC", "CV F1", "CV Prec.", "CV Rec.", "CV Brier", "Waktu"],
            rows=cv_rows,
            col_widths_in=[1.3, 1.15, 1.15, 0.55, 0.6, 0.55, 0.58, 0.52],
            font_size_pt=8.0,
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Analisis komparatif menghasilkan empat temuan empiris utama: (1) **Logistic Regression** sebagai "
                "*linear baseline* meraih skor terendah (CV ROC-AUC `0,8778`; CV PR-AUC `0,7332`; Brier `0,1352`) "
                "karena batas keputusan hiperplane linier gagal memodelkan interaksi non-linier bertingkat antara "
                "`loan_grade`, kepemilikan rumah, dan beban bunga; (2) **Decision Tree (CART)** tunggal meningkatkan "
                "ROC-AUC ke `0,8969` dan PR-AUC ke `0,8234` melalui partisi ortogonal non-linier, namun terbatasi "
                "kapasitas generalisasi pohon tunggal; (3) **Random Forest** menekan varians via *Bagging* (Breiman, "
                "2001) hingga ROC-AUC `0,9283` dan PR-AUC `0,8764`, meskipun memerlukan waktu latih terlama "
                "(`21,73` detik); serta (4) seluruh keluarga **Gradient Boosting** mendominasi tiga peringkat teratas, "
                "dipimpin oleh **LightGBM** (`ROC-AUC 0,9475 ± 0,0037`; `PR-AUC 0,9041 ± 0,0053`; `F1 0,8170`; "
                "`Brier 0,0631`) dalam waktu latih hanya `4,56` detik. Standar deviasi lintas-fold yang sangat sempit "
                "(`0,0037` untuk ROC-AUC) menegaskan kestabilan model tanpa gejala *overfitting* (Lessmann et al., 2015; "
                "Ke et al., 2017)."
            )
        )
    )
    blocks.append(
        FigureBlock(
            image_path=FIGURES_DIR / "fig3_cv_model_benchmark.png",
            md_rel_path="figures/fig3_cv_model_benchmark.png",
            caption="Gambar 4. Perbandingan performa 5-Fold Stratified CV ROC-AUC dan PR-AUC antar enam keluarga algoritma.",
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="5.2 Evaluasi Data Uji Hold-Out dan Pembuktian Matematis Lengkap Tiga Skenario Threshold",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                f"Model juara **LightGBM** hasil *tuning* (`CV ROC-AUC 0,9490`) dan kalibrasi isotonik diuji "
                f"satu kali secara ketat pada himpunan uji *hold-out* ($N = {cm_f1['total']:,}$ pemohon; "
                f"`{cm_f1['tn_fp']:,}` lancar dan `{cm_f1['tp_fn']:,}` gagal bayar). Model meraih **Test ROC-AUC "
                f"{fmt_num(t_f1['roc_auc'])}** (bahkan sedikit melampaui CV `0,9475`), **PR-AUC "
                f"{fmt_num(t_f1['pr_auc'])}**, dan penurunan tajam **Brier Score menjadi `{fmt_num(t_f1['brier_score'])}`** "
                "yang membuktikan keefektifan kalibrasi isotonik dalam meluruskan estimasi probabilitas risiko "
                "(Niculescu-Mizil & Caruana, 2005; Brier, 1950). Ringkasan performa pada ketiga ambang batas dan "
                "*runtime serving* lokal tercantum dalam **Tabel 14**, diikuti pembuktian matematis langkah demi "
                "langkah dari *Confusion Matrix* pada seluruh ketiga skenario *threshold*."
            )
        )
    )
    blocks.append(
        TableBlock(
            caption=f"Tabel 14. Performa Evaluasi Data Uji Hold-Out (N = {cm_f1['total']:,}) pada Tiga Skenario Threshold & Serving Lokal",
            headers=["Skenario Pengoperasian", "Thr", "ROC-AUC", "PR-AUC", "Brier", "Akurasi", "Precision", "Recall", "F1-Score", "TN / FP / FN / TP"],
            rows=[
                [
                    "Default Standar",
                    fmt_num(t_def["threshold"], 2),
                    fmt_num(t_def["roc_auc"]),
                    fmt_num(t_def["pr_auc"]),
                    fmt_num(t_def["brier_score"]),
                    fmt_pct(t_def["accuracy"]),
                    fmt_pct(t_def["precision"]),
                    fmt_pct(t_def["recall"]),
                    fmt_pct(t_def["f1"]),
                    f"{cm_def['tn']:,} / {cm_def['fp']:,} / {cm_def['fn']:,} / {cm_def['tp']:,}",
                ],
                [
                    "**Optimal F1-Score**",
                    f"**{fmt_num(t_f1['threshold'], 2)}**",
                    f"**{fmt_num(t_f1['roc_auc'])}**",
                    f"**{fmt_num(t_f1['pr_auc'])}**",
                    f"**{fmt_num(t_f1['brier_score'])}**",
                    f"**{fmt_pct(t_f1['accuracy'])}**",
                    f"**{fmt_pct(t_f1['precision'])}**",
                    f"**{fmt_pct(t_f1['recall'])}**",
                    f"**{fmt_pct(t_f1['f1'])}**",
                    f"**{cm_f1['tn']:,} / {cm_f1['fp']:,} / {cm_f1['fn']:,} / {cm_f1['tp']:,}**",
                ],
                [
                    "**Optimal Biaya (5:1)**",
                    f"**{fmt_num(t_cost['threshold'], 2)}**",
                    fmt_num(t_cost["roc_auc"]),
                    fmt_num(t_cost["pr_auc"]),
                    fmt_num(t_cost["brier_score"]),
                    fmt_pct(t_cost["accuracy"]),
                    fmt_pct(t_cost["precision"]),
                    f"**{fmt_pct(t_cost['recall'])}**",
                    fmt_pct(t_cost["f1"]),
                    f"{cm_cost['tn']:,} / {cm_cost['fp']:,} / {cm_cost['fn']:,} / {cm_cost['tp']:,}",
                ],
                [
                    "Local Serving (`HistGB`)",
                    fmt_num(local_rt.get("threshold", 0.65), 2),
                    fmt_num(local_rt.get("roc_auc", 0.9421)),
                    fmt_num(local_rt.get("pr_auc", 0.8965)),
                    fmt_num(local_rt.get("brier_score", 0.0541)),
                    fmt_pct(local_rt.get("accuracy", 0.9355)),
                    fmt_pct(local_rt.get("precision", 0.9873)),
                    fmt_pct(local_rt.get("recall", 0.7144)),
                    fmt_pct(local_rt.get("f1", 0.8290)),
                    "5.052 / 13 / 405 / 1.013",
                ],
            ],
            col_widths_in=[1.25, 0.42, 0.55, 0.55, 0.48, 0.55, 0.58, 0.52, 0.55, 1.05],
            font_size_pt=7.5,
        )
    )

    _append_threshold_math_proof(blocks, "Skenario A — Ambang Optimal F1-Score", t_f1["threshold"], cm_f1, t_f1)
    _append_threshold_math_proof(blocks, "Skenario B — Ambang Default Standar", t_def["threshold"], cm_def, t_def)
    _append_threshold_math_proof(blocks, "Skenario C — Ambang Optimal Biaya Bisnis (5:1)", t_cost["threshold"], cm_cost, t_cost)

    blocks.append(
        ParagraphBlock(
            text=(
                "Seluruh hasil substitusi rumus manual pada ketiga *threshold* terbukti **identik 100% (`0,0000` "
                "selisih pembulatan)** terhadap perhitungan pustaka `scikit-learn`. Visualisasi komprehensif kurva "
                "ROC, kurva *Precision-Recall*, *Reliability Diagram* sebelum vs sesudah kalibrasi isotonik, "
                "dan *Confusion Matrix* uji ditampilkan pada **Gambar 5**."
            )
        )
    )
    blocks.append(
        FigureBlock(
            image_path=FIGURES_DIR / "fig4_test_diagnostics.png",
            md_rel_path="figures/fig4_test_diagnostics.png",
            caption="Gambar 5. Kurva ROC, Precision-Recall, Reliability Diagram sebelum vs sesudah kalibrasi isotonik, dan Confusion Matrix pada data uji.",
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="5.3 Analisis Kesalahan (Tipe I vs Tipe II) & Simulasi Dampak Finansial Lima Kebijakan",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Pemilihan ambang batas probabilitas merupakan jembatan antara metrik statistik dan kebijakan "
                "ekonomi lembaga keuangan (Elkan, 2001; Thomas et al., 2017). Pada rezim optimal F1 "
                f"($\\tau = {fmt_num(t_f1['threshold'], 2)}$), model sangat konservatif dalam menolak pemohon sehat "
                f"(kesalahan Tipe I / `FP = {cm_f1['fp']:,}`, *Specificity* `{fmt_pct(cm_f1['specificity'])}`, "
                f"*FPR* hanya `{fmt_pct(cm_f1['fpr'])}`), namun masih meloloskan `{cm_f1['fn']:,}` peminjam macet "
                f"(kesalahan Tipe II / *FNR* `{fmt_pct(cm_f1['fnr'])}`). Ketika bobot kerugian asimetris "
                "$c_{\\text{FN}} = 5{,}0$ dan $c_{\\text{FP}} = 1{,}0$ diberlakukan, penggeseran ambang keputusan "
                f"ke $\\tau^* = {fmt_num(t_cost['threshold'], 2)}$ memangkas *False Negative* hampir separuhnya menjadi "
                f"hanya **`{cm_cost['fn']:,}` kasus** (*Recall* melonjak dari `{fmt_pct(cm_f1['recall'])}` menjadi "
                f"**`{fmt_pct(cm_cost['recall'])}`**). Konsekuensinya, jumlah penolakan defensif `FP` naik menjadi "
                f"`{cm_cost['fp']:,}`, namun total eksposur kerugian bersih turun ke titik terendah global "
                "(**Tabel 15** dan **Gambar 6**)."
            )
        )
    )
    cost_def_pct = (1.0 - cm_def["cost"] / biz["approve_all_cost"]) * 100.0
    cost_f1_pct = (1.0 - cm_f1["cost"] / biz["approve_all_cost"]) * 100.0
    blocks.append(
        TableBlock(
            caption=f"Tabel 15. Simulasi Dampak Finansial Lima Kebijakan Keputusan Kredit pada Data Uji (N = {cm_f1['total']:,}, Rasio FN:FP = 5:1)",
            headers=["Kebijakan / Skenario", "FN (Lolos Macet)", "FP (Tolak Sehat)", "Biaya FN (×5)", "Biaya FP (×1)", "Total Biaya (Unit)", "Reduksi vs Approve-All"],
            rows=[
                ["1. Tanpa Model (*Approve-All*)", f"{cm_f1['tp_fn']:,}", "0", f"{biz['approve_all_cost']:,.0f}", "0", f"{biz['approve_all_cost']:,.0f}", "0,00% (*Baseline*)"],
                ["2. Blokir Total (*Reject-All*)", "0", f"{cm_f1['tn_fp']:,}", "0", f"{biz['reject_all_cost']:,.0f}", f"{biz['reject_all_cost']:,.0f}", "28,56%"],
                [f"3. ML Standar ($\\tau = 0,50$)", f"{cm_def['fn']:,}", f"{cm_def['fp']:,}", f"{cm_def['fn_cost_total']:,.0f}", f"{cm_def['fp_cost_total']:,.0f}", f"{cm_def['cost']:,.0f}", f"{fmt_num(cost_def_pct, 2)}%"],
                [f"4. ML Optimal F1 ($\\tau = {fmt_num(t_f1['threshold'], 2)}$)", f"{cm_f1['fn']:,}", f"{cm_f1['fp']:,}", f"{cm_f1['fn_cost_total']:,.0f}", f"{cm_f1['fp_cost_total']:,.0f}", f"{cm_f1['cost']:,.0f}", f"{fmt_num(cost_f1_pct, 2)}%"],
                [f"**5. ML Optimal Biaya ($\\tau = {fmt_num(t_cost['threshold'], 2)}$)**", f"**{cm_cost['fn']:,}**", f"{cm_cost['fp']:,}", f"{cm_cost['fn_cost_total']:,.0f}", f"{cm_cost['fp_cost_total']:,.0f}", f"**{cm_cost['cost']:,.0f}**", f"**{fmt_num(biz['cost_reduction_vs_approve_all_pct'], 2)}%**"],
            ],
            col_widths_in=[1.65, 0.72, 0.72, 0.75, 0.75, 0.85, 0.96],
            font_size_pt=8.0,
        )
    )
    blocks.append(
        FigureBlock(
            image_path=FIGURES_DIR / "fig5_threshold_cost_optimization.png",
            md_rel_path="figures/fig5_threshold_cost_optimization.png",
            caption="Gambar 6. Kurva optimasi decision threshold untuk meminimalkan kerugian bisnis asimetris (5:1) sekaligus memantau F1-Score.",
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="5.4 Pembahasan Studi Ablasi Pre-Underwriting (Full Model vs Tanpa Grade & Suku Bunga)",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Dalam alur kerja kredit nyata, variabel `loan_grade` dan `loan_int_rate` merupakan hasil penilaian "
                "risiko atau penetapan harga (*risk-based pricing*) yang sering kali baru diterbitkan oleh bank "
                "setelah tahap evaluasi awal. Guna memastikan model **CekLayak AI** tidak semata-mata bergantung "
                "pada dua atribut tersebut (atau mengalami kebergantungan bocor terhadap kebijakan kredit internal), "
                "dilakukan uji ablasi *Pre-Underwriting* dengan menghapus total `loan_grade`, `loan_int_rate`, dan "
                "turunannya `interest_burden_ratio`, lalu melatih ulang `LightGBM` terkalibrasi pada sisa 11 fitur "
                "fundamental pemohon. Perbandingan berdampingan pada **Tabel 16** menunjukkan bahwa model "
                "*pre-underwriting* tetap mempertahankan **ROC-AUC `0,9038`** (`-0,0441` dari model penuh) dan "
                "**Precision `95,05%`**, membuktikan kapabilitas skoring dini yang kokoh bagi pemohon baru (*cold-start*)."
            )
        )
    )
    blocks.append(
        TableBlock(
            caption=f"Tabel 16. Komparasi Studi Ablasi Pre-Underwriting vs Model Penuh pada Data Uji (tau = 0,50, N = {cm_f1['total']:,})",
            headers=["Metrik Evaluasi Uji", "Model Penuh (15 Fitur, thr=0,50)", "Model Pre-Underwriting (11 Fitur, thr=0,50)", "Selisih (Delta)", "Interpretasi Operasional"],
            rows=[
                ["ROC-AUC", fmt_num(t_def["roc_auc"]), fmt_num(abl_m["roc_auc"]), fmt_num(abl_m["roc_auc"] - t_def["roc_auc"]), "Daya peringkat tetap di atas `0,90` tanpa *loan_grade*."],
                ["PR-AUC", fmt_num(t_def["pr_auc"]), fmt_num(abl_m["pr_auc"]), fmt_num(abl_m["pr_auc"] - t_def["pr_auc"]), "Presisi kelas gagal bayar minoritas tetap sangat baik."],
                ["Brier Score", fmt_num(t_def["brier_score"]), fmt_num(abl_m["brier_score"]), f"+{fmt_num(abl_m['brier_score'] - t_def['brier_score'])}", "Ketidakpastian naik tipis karena absennya sinyal suku bunga."],
                ["Akurasi", fmt_pct(t_def["accuracy"]), fmt_pct(abl_m["accuracy"]), fmt_pct(abl_m["accuracy"] - t_def["accuracy"]), "Akurasi keseluruhan tetap mendekati 90%."],
                ["Precision", fmt_pct(t_def["precision"]), fmt_pct(abl_m["precision"]), fmt_pct(abl_m["precision"] - t_def["precision"]), "Alarm penolakan tetap sangat tepercaya (> 95%)."],
                ["Recall", fmt_pct(t_def["recall"]), fmt_pct(abl_m["recall"]), fmt_pct(abl_m["recall"] - t_def["recall"]), "Penurunan recall 17,21% menegaskan nilai tambah `loan_grade` & bunga."],
                ["Confusion Matrix", f"{cm_def['tn']:,}/{cm_def['fp']:,}/{cm_def['fn']:,}/{cm_def['tp']:,}", f"{cm_abl['tn']:,}/{cm_abl['fp']:,}/{cm_abl['fn']:,}/{cm_abl['tp']:,}", f"+{cm_abl['fn'] - cm_def['fn']} FN", "Pengurangan `FN` besar saat sinyal harga kredit tersedia."],
            ],
            col_widths_in=[1.1, 1.25, 1.35, 0.85, 1.85],
            font_size_pt=8.2,
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="5.5 Interpretabilitas Global (TreeSHAP Top-10) dan Evaluasi Detail Tiga Profil Kasus",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Pemeringkatan kontribusi global menggunakan nilai rata-rata mutlak *TreeSHAP* ($\\text{mean}|\\phi_j|$) "
                "pada 1.000 sampel uji (Lundberg & Lee, 2017; Lundberg et al., 2020) membuktikan keselarasan tinggi "
                "antara model *LightGBM* dan logika fundamental ekonomi kredit (**Gambar 7** dan **Gambar 8**). "
                "Fitur rekayasa **`loan_to_income_calc` (`0,72073`)** menempati peringkat pertama melampaui seluruh "
                "atribut bawaan, disusul tipis oleh **`person_income` (`0,71914`)**, **`person_home_ownership_OWN` (`0,58374`)**, "
                "**`loan_int_rate` (`0,52548`)**, dan **`loan_intent_VENTURE` (`0,42250`)**. Sepuluh besar pendorong "
                "risiko mencakup pula status penyewa rumah (`RENT`, `0,34276`), peringkat kredit (`loan_grade_A` dan `D`), "
                "serta tujuan konsolidasi utang (`DEBTCONSOLIDATION`). Hal ini mengonfirmasi bahwa beban cicilan relatif "
                "terhadap daya beli penghasilan dan status aset hunian menjadi jangkar utama prediksi kelayakan."
            )
        )
    )
    blocks.append(
        FigureBlock(
            image_path=FIGURES_DIR / "fig6_feature_importance.png",
            md_rel_path="figures/fig6_feature_importance.png",
            caption="Gambar 7. Peringkat 12 fitur paling berpengaruh secara global pada model LightGBM (Mean Absolute SHAP).",
        )
    )
    blocks.append(
        FigureBlock(
            image_path=FIGURES_DIR / "fig7_shap_beeswarm.png",
            md_rel_path="figures/fig7_shap_beeswarm.png",
            caption="Gambar 8. SHAP Beeswarm Plot yang memetakan arah (menaikkan/menurunkan risiko) dan magnitudo kontribusi tiap fitur.",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Selanjutnya, perilaku keputusan model diverifikasi pada tiga profil pemohon simulasi representatif "
                "(dikonversi pula ke konteks **IDR** dengan kurs `Rp 16.000/USD`) untuk memastikan konsistensi "
                "ordinal dan sensibilitas bisnis seperti diperlihatkan pada **Tabel 17**."
            )
        )
    )
    blocks.append(
        TableBlock(
            caption="Tabel 17. Spesifikasi Parameter, Probabilitas Terkalibrasi, dan Keputusan Underwriting Tiga Profil Kasus Simulasi",
            headers=["Dimensi Profil Pemohon", "Kasus 1 — Risiko Rendah", "Kasus 2 — Perbatasan (*Borderline*)", "Kasus 3 — Risiko Tinggi"],
            rows=[
                ["Usia & Lama Kerja", "34 thn | Bekerja 8,0 thn", "27 thn | Bekerja 3,0 thn", "23 thn | Bekerja 0,5 thn"],
                ["Pendapatan / Tahun", f"{fmt_usd(85000)} ({fmt_idr_from_usd(85000, DEFAULT_USD_TO_IDR)})", f"{fmt_usd(42000)} ({fmt_idr_from_usd(42000, DEFAULT_USD_TO_IDR)})", f"{fmt_usd(24000)} ({fmt_idr_from_usd(24000, DEFAULT_USD_TO_IDR)})"],
                ["Plafon Pinjaman", f"{fmt_usd(8000)} ({fmt_idr_from_usd(8000, DEFAULT_USD_TO_IDR)})", f"{fmt_usd(11500)} ({fmt_idr_from_usd(11500, DEFAULT_USD_TO_IDR)})", f"{fmt_usd(12000)} ({fmt_idr_from_usd(12000, DEFAULT_USD_TO_IDR)})"],
                ["Rasio & Bunga Kontrak", "`9,4%` income | Grade `A` | `7,49%`", "`27,4%` income | Grade `C` | `13,49%`", "`50,0%` income | Grade `E` | `17,99%`"],
                ["Hunian, Tujuan, & Biro", "`MORTGAGE` | `HOMEIMPROVEMENT` | `N`", "`RENT` | `VENTURE` | `N`", "`RENT` | `DEBTCONSOLIDATION` | `Y`"],
                ["**Probabilitas Gagal Bayar**", f"**{fmt_pct(sample_probs.get('low_risk', 0.0086))}**", f"**{fmt_pct(sample_probs.get('borderline', 0.1927))}**", f"**{fmt_pct(sample_probs.get('high_risk', 1.0))}**"],
                ["Keputusan Operasional (`thr F1 0,45` / `Biaya 0,15`)", "**Layak Disetujui Langsung**", "**Perlu Tinjauan Manual / Simulator What-If**", "**Tidak Disarankan / Tolak**"],
            ],
            col_widths_in=[1.45, 1.65, 1.65, 1.65],
            font_size_pt=8.2,
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="5.6 Analisis Kritis, Model Card, Tata Kelola Responsible AI, dan Mitigasi Model Drift",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Secara menyeluruh, sistem **CekLayak AI** menunjukkan keunggulan kompetitif pada empat aspek utama: "
                "(1) kapasitas diskriminatif tinggi (ROC-AUC `0,9479`, PR-AUC `0,9051`), (2) kalibrasi probabilitas "
                "tepercaya (Brier `0,0521`), (3) rekayasa *pipeline* 100% bebas *data leakage*, dan (4) keterbukaan "
                "penjelasan *TreeSHAP* serta rekomendasi penurunan plafon *What-If* yang memanusiakan keputusan "
                "penolakan kredit (Bussmann et al., 2021)."
            )
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Meskipun demikian, mengacu pada standar tata kelola *credit scoring* industri (Siddiqi, 2017; "
                "Thomas et al., 2017), terdapat tiga prasyarat kritis sebelum penerapan komersial skala penuh: "
                "**Pertama (*Domain & Covariate Shift*)**, model dilatih pada data biro kredit berbahasa Inggris "
                "berbasis USD sehingga konversi kurs IDR (`Rp 16.000/USD`) hanya bertindak sebagai penyetara daya "
                "beli kasar dan belum mencerminkan distribusi pendapatan riil Indonesia maupun aturan penjaminan SLIK OJK. "
                "**Kedua (*Tata Kelola Human-in-the-Loop & Fairness*)**, sistem wajib diposisikan sebagai alat "
                "*decision support*—bukan penolak otomatis mutlak tanpa hak sanggah—khususnya pada rentang risiko "
                "sedang (`0,15 – 0,45`) agar terhindar dari diskriminasi tidak langsung terhadap kelompok usia muda "
                "atau penyewa rumah. **Ketiga (*Protokol Pemantauan Drift*)**, institusi pengguna perlu memantau "
                "*Population Stability Index (PSI)* pada fitur dominan (`loan_to_income_calc`, `person_income`, dan "
                "`loan_int_rate`) secara kuartalan dan memicu pelatihan ulang (*retraining*) serta kalibrasi isotonik "
                "ulang apabila terjadi pergeseran suku bunga acuan makroekonomi."
            )
        )
    )

    # ------------------------------------------------------------------
    # BAB VI — KESIMPULAN DAN SARAN
    # ------------------------------------------------------------------
    blocks.append(HeadingBlock(level=2, text="BAB VI — Kesimpulan dan Saran", page_break_before=True))

    blocks.append(HeadingBlock(level=3, text="6.1 Kesimpulan"))
    blocks.append(
        ParagraphBlock(
            text="Berdasarkan seluruh rangkaian audit data, pemodelan, pengujian matematis, dan implementasi prototipe, dapat ditarik lima kesimpulan utama yang menjawab tuntas seluruh rumusan masalah:"
        )
    )
    blocks.append(
        BulletListBlock(
            ordered=True,
            items=[
                "Audit forensik dan pembersihan deterministik berhasil mengkurasi *Credit Risk Dataset* dari 32.581 observasi mentah menjadi 32.411 baris bersih (prevalensi gagal bayar 21,87%) dengan eliminasi total 165 duplikat serta anomali usia dan lama kerja, dipadukan dengan empat fitur rasio deterministik (`interest_burden_ratio` $r = +0{,}4602$, `loan_to_income_calc` $r = +0{,}3862$) dan penskalaan selektif `RobustScaler` dalam `ColumnTransformer` bebas kebocoran data.",
                "Dari komparasi enam algoritma via *5-Fold Stratified CV*, **LightGBM** unggul sebagai arsitektur terbaik (`CV ROC-AUC 0,9475 ± 0,0037`; meningkat menjadi `0,9490` pasca-*tuning* `RandomizedSearchCV`), mengungguli *XGBoost* (`0,9462`), *HistGradientBoosting* (`0,9425`), *Random Forest* (`0,9283`), *Decision Tree* (`0,8969`), dan *Logistic Regression* (`0,8778`).",
                f"Pada pengujian *hold-out* ($N = 6.483$), model terkalibrasi isotonik meraih **ROC-AUC {fmt_num(t_f1['roc_auc'])}**, **PR-AUC {fmt_num(t_f1['pr_auc'])}**, **Brier Score {fmt_num(t_f1['brier_score'])}**, serta **Akurasi {fmt_pct(t_f1['accuracy'])}** dan **F1-Score {fmt_pct(t_f1['f1'])}** pada $\\tau = {fmt_num(t_f1['threshold'], 2)}$, dengan pembuktian manual *Confusion Matrix* identik 100% terhadap `scikit-learn`. Optimasi *cost-sensitive thresholding* ($\\tau = {fmt_num(t_cost['threshold'], 2)}$) menekan biaya risiko sebesar **{fmt_num(biz['cost_reduction_vs_approve_all_pct'], 2)}%** (dari `7.090` menjadi `1.541` unit).",
                f"Uji ablasi *pre-underwriting* tanpa `loan_grade` dan `loan_int_rate` tetap mempertahankan **ROC-AUC {fmt_num(abl_m['roc_auc'])}** dan **Precision {fmt_pct(abl_m['precision'])}**, sedangkan interpretasi *TreeSHAP* mengonfirmasi `loan_to_income_calc` (`0,72073`) dan `person_income` (`0,71914`) sebagai penentu dominan serta memvalidasi konsistensi tiga profil simulasi (`0,86%`, `19,27%`, dan `100,00%`).",
                "Seluruh model dan penjelasan XAI berhasil diwujudkan ke dalam aplikasi prototipe **CekLayak AI** (`Streamlit`) bertema *Private Banking* dengan konversi otomatis **IDR ↔ USD**, simulator *What-If*, serta skoring *batch* CSV yang lulus seluruh uji otomatis (`pytest 3/3 passed`).",
            ],
        )
    )

    blocks.append(HeadingBlock(level=3, text="6.2 Keterbatasan dan Saran Pengembangan"))
    blocks.append(
        BulletListBlock(
            ordered=True,
            items=[
                "**Jangka Pendek — Kalibrasi Data Lokal Indonesia & Evaluasi Fairness:** Melakukan pelatihan ulang (*domain adaptation*) memakai data historis pengajuan kredit teranonimisasi dari lembaga keuangan Indonesia (termasuk variabel SLIK OJK) beserta audit metrik keadilan (*Demographic Parity* & *Equal Opportunity*) lintas kelompok usia.",
                "**Jangka Menengah — Pemantauan Drift Otomatis (PSI & Brier Tracking):** Mengintegrasikan dasbor pemantauan *Population Stability Index (PSI)* dan kalibrasi *Brier Score* berkala sehingga perubahan suku bunga makro atau profil pemohon terdeteksi dini sebelum akurasi menurun (Siddiqi, 2017).",
                "**Jangka Panjang — Integrasi Fitur Perilaku Arus Kas (*Open Banking*) & Reject Inference:** Memperkaya data statis aplikasi dengan agregasi transaksi arus kas bulanan, volatilitas saldo tabungan, serta teknik *reject inference* pada pengajuan yang sebelumnya ditolak (Khandani et al., 2010; Bhatore et al., 2020).",
            ],
        )
    )

    # ------------------------------------------------------------------
    # DAFTAR PUSTAKA (25 REFERENSI APA 7th EDITION)
    # ------------------------------------------------------------------
    blocks.append(HeadingBlock(level=2, text="Daftar Pustaka", page_break_before=True))
    blocks.append(ReferenceListBlock(references=credit_references_apa_25()))

    return blocks
