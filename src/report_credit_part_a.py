"""Part A content builder for CekLayak AI (Cover, Bilingual Abstracts, Exec Summary, BAB I-III)."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    AUTHOR_INFO,
    COST_FALSE_NEGATIVE,
    COST_FALSE_POSITIVE,
    DEFAULT_USD_TO_IDR,
    ENGINEERED_NUMERIC_COLS,
    FIGURES_DIR,
    KAGGLE_DATASET_REF,
    KAGGLE_NOTEBOOK_REF,
    PROCESSED_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
    RAW_NUMERIC_COLS,
    TARGET_COL,
    TEST_SIZE,
)
from src.data_prep import add_engineered_features
from src.report_engine import (
    BulletListBlock,
    CoverPageBlock,
    DocBlock,
    EquationBlock,
    FigureBlock,
    HeadingBlock,
    ParagraphBlock,
    TableBlock,
    fmt_idr_from_usd,
    fmt_int,
    fmt_num,
    fmt_pct,
    fmt_usd,
)

CATEGORICAL_AUDIT_COLS = [
    ("person_home_ownership", "Status Kepemilikan Rumah"),
    ("loan_grade", "Peringkat Kredit Internal (Loan Grade)"),
    ("loan_intent", "Tujuan Penggunaan Pinjaman"),
    ("cb_person_default_on_file", "Riwayat Gagal Bayar Biro Kredit"),
]


def compute_credit_risk_empirical_stats() -> Dict[str, Any]:
    """Compute exact descriptive, class-conditional, categorical, and split statistics from cleaned CSV."""
    clean_csv = PROCESSED_DIR / "credit_risk_cleaned.csv"
    if not clean_csv.exists():
        return {"stats_rows": [], "class_comp_rows": [], "cat_rows": [], "split_dist": {}}

    df = pd.read_csv(clean_csv)
    df_feat = add_engineered_features(df)
    all_num_cols = [c for c in (RAW_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS) if c in df_feat.columns]

    desc = df_feat[all_num_cols].describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
    stats_rows: List[Dict[str, Any]] = []
    class_comp_rows: List[Dict[str, Any]] = []

    for feat, row in desc.iterrows():
        stats_rows.append(
            {
                "feature": str(feat),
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
        s0 = df_feat.loc[df_feat[TARGET_COL] == 0, str(feat)].dropna()
        s1 = df_feat.loc[df_feat[TARGET_COL] == 1, str(feat)].dropna()
        corr_r = float(df_feat[[str(feat), TARGET_COL]].dropna().corr().iloc[0, 1])
        class_comp_rows.append(
            {
                "feature": str(feat),
                "mean_0": float(s0.mean()),
                "median_0": float(s0.median()),
                "mean_1": float(s1.mean()),
                "median_1": float(s1.median()),
                "corr_r": corr_r,
            }
        )

    cat_rows: List[Dict[str, Any]] = []
    n_total = len(df_feat)
    for col_key, col_label in CATEGORICAL_AUDIT_COLS:
        if col_key not in df_feat.columns:
            continue
        grp = df_feat.groupby(col_key)[TARGET_COL].agg(["count", "sum", "mean"])
        if col_key == "loan_grade":
            grp = grp.sort_index()
        else:
            grp = grp.sort_values("count", ascending=False)
        for cat_val, r in grp.iterrows():
            cat_rows.append(
                {
                    "group": col_label,
                    "col_key": col_key,
                    "category": str(cat_val),
                    "count": int(r["count"]),
                    "pct_share": float(r["count"] / n_total),
                    "default_count": int(r["sum"]),
                    "default_rate": float(r["mean"]),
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
    return {
        "stats_rows": stats_rows,
        "class_comp_rows": class_comp_rows,
        "cat_rows": cat_rows,
        "split_dist": split_dist,
    }


def _credit_literature_matrix_rows() -> List[List[str]]:
    """Return 7 verified literature studies compared against CekLayak AI (Table 2)."""
    return [
        [
            "Baesens et al. (2003)",
            "8 dataset kredit konsumen internasional",
            "Logistic Regression, LDA, CART, ANN, SVM, LS-SVM",
            "Benchmark klasik; SVM & ANN unggul tipis namun Regresi Logistik tetap sangat kompetitif.",
            "Belum menguji GBDT modern, kalibrasi isotonik, maupun prototipe XAI.",
        ],
        [
            "Khandani et al. (2010)",
            "Data transaksi perbankan & biro kredit konsumen AS",
            "CART & Non-linear Tree Ensembles",
            "Model pohon non-linier memangkas kerugian gagal bayar signifikan secara out-of-sample.",
            "Fokus pada peramalan risiko makro tanpa simulator What-If bagi pengguna awam.",
        ],
        [
            "Lessmann et al. (2015)",
            "Benchmark 41 klasifikator pada 8 dataset credit scoring",
            "Random Forest, Boosting, SVM, MLP, Logistic Regression",
            "Ensemble modern melampaui model tunggal dari sisi AUC, Brier Score, dan metrik biaya.",
            "Tidak menyertakan uji ablasi fitur internal bank maupun antarmuka underwriting.",
        ],
        [
            "Thomas, Crook, & Edelman (2017)",
            "Monograf industri perbankan ritel & scorecard",
            "Scorecard Regresi Logistik, Markov, & ML Ensembles",
            "Merumuskan standar industri penyusunan scorecard berbasis risiko asimetris.",
            "Menekankan teori scorecard klasik; proyek ini mengimplementasikannya dengan SHAP & ML.",
        ],
        [
            "Siddiqi (2017)",
            "Praktik kredit korporasi & konsumen modern",
            "Weight of Evidence (WoE), Logit, & Validasi PSI",
            "Menjabarkan tata kelola model, validasi stabilitas, dan penerjemahan skor ke kebijakan.",
            "Diperluas proyek ini memakai kalibrasi isotonik dan simulasi What-If real-time.",
        ],
        [
            "Bhatore et al. (2020)",
            "Systematic Literature Review (1993–2019)",
            "RF, XGBoost, LightGBM, Hybrid DL",
            "Mengidentifikasi transisi riset menuju Gradient Boosting dan urgensi explainability.",
            "Berupa kajian pustaka konseptual tanpa eksperimen langsung maupun aplikasi web.",
        ],
        [
            "Bussmann et al. (2021)",
            "Kredit P2P & UKM Fintech Eropa",
            "XGBoost + Shapley Correlation Networks (XAI)",
            "Membuktikan Shapley value mampu menjelaskan risiko kredit secara transparan dan patuh audit.",
            "Tidak menguji studi ablasi pre-underwriting serta kalkulasi pengurangan biaya 5:1.",
        ],
        [
            "**CekLayak AI (2026)**",
            "**Credit Risk Dataset (32.411 baris bersih)**",
            "**6 Model + LightGBM Tuned + Isotonic + Cost 5:1 + TreeSHAP**",
            "**ROC-AUC 0,9479, PR-AUC 0,9051, Brier 0,0521, reduksi biaya 78,27%, ablasi 0,9038.**",
            "**Menyatukan akurasi, pembuktian matematis, XAI lokal, dan prototipe IDR/USD.**",
        ],
    ]


def _credit_data_dictionary_rows() -> List[List[str]]:
    """Complete 16-attribute data dictionary (12 raw + 4 engineered features)."""
    return [
        ["`person_age`", "Numerik (Int)", "Asli", "Usia pemohon kredit (Tahun).", "Observasi > 100 thn dihapus (5 baris)."],
        ["`person_income`", "Numerik (Float)", "Asli", "Pendapatan tahunan bersih pemohon (USD).", "Imputasi median + `RobustScaler` khusus Logit."],
        ["`person_home_ownership`", "Kategorikal", "Asli", "Status hunian: `RENT`, `MORTGAGE`, `OWN`, `OTHER`.", "`OneHotEncoder(handle_unknown='ignore')`."],
        ["`person_emp_length`", "Numerik (Float)", "Asli", "Lama pengalaman bekerja saat ini (Tahun).", "Nilai > 60 thn di-NaN-kan (2 baris) lalu median fold."],
        ["`loan_intent`", "Kategorikal", "Asli", "Tujuan kredit (`EDUCATION`, `MEDICAL`, `VENTURE`, dll.).", "`OneHotEncoder` + pemetaan label Indonesia."],
        ["`loan_grade`", "Ordinal/Kat.", "Asli", "Peringkat risiko awal bank (`A` terbaik s.d. `G` terburuk).", "Dihapus sementara pada uji ablasi Pre-Underwriting."],
        ["`loan_amnt`", "Numerik (Float)", "Asli", "Plafon pokok pinjaman yang diajukan (USD).", "Dikonversi ke IDR (`x16.000`) pada antarmuka UI."],
        ["`loan_int_rate`", "Numerik (Float)", "Asli", "Suku bunga tahunan kontrak pinjaman (%).", "9,56% hilang; diimputasi median fold latih."],
        ["`loan_percent_income`", "Numerik (Float)", "Asli", "Rasio bawaan plafon pinjaman terhadap pendapatan.", "Diperhalus melalui rasio eksakta `loan_to_income_calc`."],
        ["`cb_person_default_on_file`", "Kategorikal (Y/N)", "Asli", "Catatan historis gagal bayar pada biro kredit.", "`OneHotEncoder` (`N` vs `Y`)."],
        ["`cb_person_cred_hist_length`", "Numerik (Int)", "Asli", "Panjang riwayat kredit tercatat (Tahun).", "Masuk ke model & pembilang `cred_hist_to_age_ratio`."],
        ["`loan_status`", "**Target Biner**", "Asli", "`0` = Lancar (78,13% bersih), `1` = Gagal Bayar (21,87%).", "Variabel target klasifikasi biner terstratifikasi."],
        ["`loan_to_income_calc`", "Numerik (Float)", "Rekayasa", "`loan_amnt / person_income` (presisi tanpa pembulatan).", "Menjadi fitur peringkat #1 TreeSHAP (`0,72073`)."],
        ["`emp_stability_ratio`", "Numerik (Float)", "Rekayasa", "`person_emp_length / max(person_age - 18, 1)`.", "Mengukur konsistensi kerja sejak usia dewasa."],
        ["`interest_burden_ratio`", "Numerik (Float)", "Rekayasa", "`(loan_amnt * loan_int_rate / 100) / person_income`.", "Korelasi linier tertinggi ke target (`r = +0,4602`)."],
        ["`cred_hist_to_age_ratio`", "Numerik (Float)", "Rekayasa", "`cb_person_cred_hist_length / person_age`.", "Mengukur kematangan rekam jejak kredit relatif."],
    ]


def build_credit_part_a_blocks(
    metrics: Dict[str, Any],
    stats_bundle: Dict[str, Any],
) -> List[DocBlock]:
    """Generate Cover, Bilingual Abstracts, Executive Summary, and BAB I-III AST blocks."""
    raw = metrics["raw_audit"]
    clean = metrics["clean_stats"]
    split = metrics["split_sizes"]
    sel = metrics["selected_model"]
    t_f1 = metrics["test_metrics_optimal_f1"]
    t_cost = metrics["test_metrics_optimal_cost"]
    biz = metrics["business_impact"]
    abl_m = metrics["ablation_study"]["test_metrics_at_050"]

    stats_rows = stats_bundle.get("stats_rows", [])
    class_comp_rows = stats_bundle.get("class_comp_rows", [])
    cat_rows = stats_bundle.get("cat_rows", [])
    split_dist = stats_bundle.get("split_dist", {})

    icon_path = PROJECT_ROOT / "app" / "assets" / "ceklayak_icon.png"
    stats_map = {r["feature"]: r for r in stats_rows}

    blocks: List[DocBlock] = []

    # ------------------------------------------------------------------
    # COVER PAGE
    # ------------------------------------------------------------------
    blocks.append(
        CoverPageBlock(
            main_title=(
                "PEMODELAN PENILAIAN KELAYAKAN KREDIT MENGGUNAKAN ALGORITMA "
                "GRADIENT BOOSTING DAN OPTIMASI BIAYA RISIKO"
            ),
            project_title=(
                "Rancang Bangun Aplikasi Underwriting FinTech CekLayak AI dengan Interpretasi SHAP"
            ),
            theme="Financial Technology (FinTech): Prediksi Risiko Kredit & Kelayakan Pinjaman",
            problem_type="Supervised Binary Classification (Klasifikasi Biner Terawasi)",
            author_name=AUTHOR_INFO["name"],
            author_nim=AUTHOR_INFO["nim"],
            course_name=AUTHOR_INFO["course"],
            university_name=AUTHOR_INFO["university"],
            dataset_ref=f"{KAGGLE_DATASET_REF} (N = {raw['n_rows_raw']:,} observasi)",
            notebook_ref=KAGGLE_NOTEBOOK_REF,
            year_label="2026",
            logo_path=icon_path if icon_path.exists() else None,
        )
    )

    # ------------------------------------------------------------------
    # BILINGUAL ABSTRACTS & EXECUTIVE SUMMARY
    # ------------------------------------------------------------------
    blocks.append(HeadingBlock(level=2, text="ABSTRAK"))
    blocks.append(
        ParagraphBlock(
            text=(
                "Pengelolaan risiko kredit (*credit risk underwriting*) pada sektor perbankan, koperasi simpan "
                "pinjam, maupun platform *FinTech lending* menuntut sistem penilaian yang mampu memisahkan "
                "calon debitur lancar dan berisiko gagal bayar secara akurat, terkalibrasi secara probabilistik, "
                "serta transparan bagi pengambil keputusan non-teknis. Penelitian ini merancang dan menguji "
                f"pipeline Machine Learning *end-to-end* pada *Credit Risk Dataset* ({raw['n_rows_raw']:,} observasi "
                f"mentah; 12 atribut), dimulai dari audit kualitas data forensik yang menyingkirkan "
                f"{clean['duplicates_removed']} baris duplikat serta {clean['age_anomalies_removed']} anomali "
                f"usia ekstrem hingga membentuk himpunan bersih berjumlah {clean['rows_clean']:,} baris "
                "(21,87% gagal bayar). Sebanyak empat fitur rasio keuangan deterministik bebas *data leakage* "
                "direkayasa dan dipadukan ke dalam `ColumnTransformer` dengan imputasi median khusus fold latih "
                "serta penskalaan `RobustScaler` yang diterapkan secara selektif hanya pada model linier "
                "`Logistic Regression`. Evaluasi komparatif terhadap enam keluarga algoritma menggunakan "
                "*5-Fold Stratified Cross-Validation* menunjukkan **LightGBM** sebagai model terbaik "
                f"(CV ROC-AUC {fmt_num(sel['best_cv_roc_auc'])} pasca-tuning `RandomizedSearchCV`). Setelah "
                "kalibrasi probabilitas isotonik, pengujian pada data *hold-out* ($N = 6.483$) menghasilkan "
                f"**ROC-AUC {fmt_num(t_f1['roc_auc'])}**, **PR-AUC {fmt_num(t_f1['pr_auc'])}**, dan "
                f"**Brier Score {fmt_num(t_f1['brier_score'])}**, dengan **Akurasi {fmt_pct(t_f1['accuracy'])}** "
                f"serta **F1-Score {fmt_pct(t_f1['f1'])}** pada ambang optimal F1 ($\\tau = {fmt_num(t_f1['threshold'], 2)}$). "
                "Penerapan *cost-sensitive thresholding* untuk rasio kerugian asimetris $\\text{FN}:\\text{FP} = 5:1$ "
                f"($\\tau = {fmt_num(t_cost['threshold'], 2)}$) menekan total eksposur kerugian finansial sebesar "
                f"**{fmt_num(biz['cost_reduction_vs_approve_all_pct'], 2)}%**, sementara uji ablasi *pre-underwriting* "
                f"tanpa `loan_grade` dan `loan_int_rate` tetap mempertahankan **ROC-AUC {fmt_num(abl_m['roc_auc'])}**. "
                "Seluruh model dan penjelasan lokal **TreeSHAP** berhasil diimplementasikan ke dalam prototipe "
                "web **CekLayak AI** berbahasa Indonesia lengkap dengan konversi mata uang **IDR ↔ USD**."
            )
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "**Kata Kunci:** Risiko Kredit, Klasifikasi Biner, *LightGBM*, Kalibrasi Isotonik, "
                "*Cost-Sensitive Learning*, *Explainable AI (SHAP)*, *CekLayak AI*."
            ),
            align="left",
            space_after_pt=10.0,
        )
    )

    blocks.append(HeadingBlock(level=2, text="ABSTRACT"))
    blocks.append(
        ParagraphBlock(
            text=(
                "Effective credit risk underwriting across banking institutions, credit cooperatives, and "
                "digital lending platforms requires predictive models that are both statistically calibrated "
                "and operationally interpretable for non-technical loan officers. This study develops an "
                f"end-to-end Machine Learning pipeline on the public *Credit Risk Dataset* ({raw['n_rows_raw']:,} raw "
                f"records; 12 attributes). Forensic data auditing removed {clean['duplicates_removed']} exact "
                f"duplicates and {clean['age_anomalies_removed']} impossible age outliers, yielding {clean['rows_clean']:,} "
                "clean records with a 21.87% default prevalence. Four deterministic, leak-free financial ratios "
                "were engineered inside a `scikit-learn` `ColumnTransformer` combining fold-isolated median "
                "imputation, one-hot encoding, and selective `RobustScaler` normalization restricted strictly "
                "to `Logistic Regression`. Five-fold stratified cross-validation across six classification families "
                f"identified **LightGBM** as the leading architecture (tuned CV ROC-AUC {fmt_num(sel['best_cv_roc_auc'])}). "
                "Following isotonic probability calibration, out-of-sample hold-out evaluation ($N = 6,483$) "
                f"achieved **ROC-AUC {fmt_num(t_f1['roc_auc'])}**, **PR-AUC {fmt_num(t_f1['pr_auc'])}**, "
                f"**Brier Score {fmt_num(t_f1['brier_score'])}**, **Accuracy {fmt_pct(t_f1['accuracy'])}**, and "
                f"**F1-Score {fmt_pct(t_f1['f1'])}** at $\\tau = {fmt_num(t_f1['threshold'], 2)}$. Cost-sensitive "
                "threshold optimization under a 5:1 asymmetric loss ratio ($\\tau = "
                f"{fmt_num(t_cost['threshold'], 2)}$) reduced simulated expected credit loss by "
                f"**{fmt_num(biz['cost_reduction_vs_approve_all_pct'], 2)}%**, while a pre-underwriting ablation "
                f"study excluding `loan_grade` and `loan_int_rate` preserved **ROC-AUC {fmt_num(abl_m['roc_auc'])}**. "
                "The pipeline is deployed in the **CekLayak AI** interactive Streamlit web application with "
                "automatic **IDR ↔ USD** currency conversion and local TreeSHAP risk attributions."
            ),
            italic=True,
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "**Keywords:** Credit Default Prediction, Binary Classification, *LightGBM*, Isotonic "
                "Calibration, Cost-Sensitive Thresholding, *TreeSHAP*, *CekLayak AI*."
            ),
            align="left",
            italic=True,
            space_after_pt=10.0,
        )
    )

    blocks.append(HeadingBlock(level=2, text="RINGKASAN EKSEKUTIF"))
    blocks.append(
        ParagraphBlock(
            text=(
                "Ringkasan eksekutif berikut menyajikan ikhtisar kuantitatif pencapaian utama proyek "
                "**CekLayak AI** mulai dari volume kurasi data hingga dampak ekonomi operasional pada skenario "
                "pengujian *out-of-sample*."
            )
        )
    )
    blocks.append(
        TableBlock(
            caption="Tabel 1. Ringkasan Eksekutif Indikator Kunci Kinerja dan Dampak Bisnis CekLayak AI",
            headers=["Dimensi Evaluasi", "Hasil Kuantitatif Terverifikasi", "Keterangan Teknis & Bisnis"],
            rows=[
                [
                    "Kurasi Data Mentah → Bersih",
                    f"{raw['n_rows_raw']:,} → {clean['rows_clean']:,} baris",
                    f"Menghapus {clean['duplicates_removed']} duplikat & {clean['age_anomalies_removed']} anomali usia; menullifikasi {clean['emp_anomalies_nullified']} lama kerja > 60 thn.",
                ],
                [
                    "Pembagian Data (*Stratified 80:20*)",
                    f"{split['train']:,} Latih / {split['test']:,} Uji",
                    "Rasio gagal bayar terjaga identik 21,87% di kedua partisi (`random_state=42`).",
                ],
                [
                    "Algoritma Terbaik (*Kaggle Benchmark*)",
                    f"{sel['name']} (*Tuned + Isotonic*)",
                    f"5-Fold CV ROC-AUC {fmt_num(sel['best_cv_roc_auc'])} setelah penyetelan `RandomizedSearchCV`.",
                ],
                [
                    "Performa Uji (*Rank & Calibration*)",
                    f"ROC-AUC {fmt_num(t_f1['roc_auc'])} | PR-AUC {fmt_num(t_f1['pr_auc'])}",
                    f"Brier Score {fmt_num(t_f1['brier_score'])} menunjukkan probabilitas risiko sangat terkalibrasi.",
                ],
                [
                    f"Performa Uji (Threshold F1 = {fmt_num(t_f1['threshold'], 2)})",
                    f"Akurasi {fmt_pct(t_f1['accuracy'])} | F1 {fmt_pct(t_f1['f1'])}",
                    f"Precision {fmt_pct(t_f1['precision'])}, Recall {fmt_pct(t_f1['recall'])}, Specificity 99,25%.",
                ],
                [
                    f"Dampak Ekonomi (Cost 5:1, thr = {fmt_num(t_cost['threshold'], 2)})",
                    f"Biaya Turun {fmt_num(biz['cost_reduction_vs_approve_all_pct'], 2)}%",
                    f"Menekan eksposur kerugian dari {biz['approve_all_cost']:,.0f} (*approve all*) menjadi {biz['ml_optimal_cost']:,.0f} unit.",
                ],
                [
                    "Ketahanan Fitur (*Pre-Underwriting*)",
                    f"Ablasi ROC-AUC {fmt_num(abl_m['roc_auc'])}",
                    "Tetap kuat tanpa atribut internal bank (`loan_grade` & `loan_int_rate`).",
                ],
            ],
            col_widths_in=[1.8, 1.85, 2.75],
        )
    )

    # ------------------------------------------------------------------
    # BAB I: PENDAHULUAN
    # ------------------------------------------------------------------
    blocks.append(HeadingBlock(level=2, text="BAB I: Pendahuluan", page_break_before=True))

    blocks.append(HeadingBlock(level=3, text="1.1 Latar Belakang dan Urgensi Permasalahan"))
    blocks.append(
        ParagraphBlock(
            text=(
                "Intermediasi kredit merupakan jantung profitabilitas perbankan komersial, lembaga keuangan "
                "mikro, koperasi simpan pinjam, serta platform *Financial Technology* (*FinTech*) *peer-to-peer "
                "lending*. Di Indonesia maupun pasar global, ekspansi penyaluran kredit ritel menuntut "
                "kecepatan persetujuan sekaligus kedisiplinan pengendalian risiko gagal bayar (*default risk*). "
                "Ketika proses penyaringan pengajuan pinjaman masih bergantung pada aturan heuristik statis "
                "(misalnya ambang batas tunggal rasio utang terhadap gaji) atau penilaian subjektif komite "
                "kredit, lembaga penyalur dana menghadapi dua bentuk kegagalan ekonomi yang saling bertentangan "
                "namun sama-sama merugikan (Thomas et al., 2017; Siddiqi, 2017)."
            )
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Bentuk kesalahan pertama adalah **kesalahan lolosnya peminjam berisiko (*False Negative*)**, "
                "yakni menyetujui permohonan kredit yang pada akhirnya gagal bayar (*Non-Performing Loan / NPL*). "
                "Satu kejadian gagal bayar bukan hanya menghilangkan potensi pendapatan bunga, melainkan juga "
                "menggerus pokok pinjaman, membebani biaya pencadangan (*loan loss provisioning*), dan menguras "
                "sumber daya penagihan (Khandani et al., 2010). Sebaliknya, bentuk kesalahan kedua adalah "
                "**penolakan calon peminjam yang layak (*False Positive*)**, yang berujung pada hilangnya "
                "margin pendapatan bunga serta terhambatnya inklusi keuangan bagi masyarakat produktif. Dalam "
                "praktik manajemen risiko perbankan, kerugian akibat satu *False Negative* umumnya berlipat ganda "
                "dibanding biaya peluang satu *False Positive*, yang pada kajian ini dimodelkan secara "
                "konservatif pada rasio asimetris $\\text{FN} : \\text{FP} = 5 : 1$ (Elkan, 2001)."
            )
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Selain persoalan ketidakseimbangan biaya, data aplikasi kredit dunia nyata sering kali "
                "mengandung distribusi pendapatan yang sangat menceng ke kanan (*right-skewed*), nilai hilang "
                "pada suku bunga historis atau masa kerja, duplikasi entri sistemik, serta anomali pencatatan "
                "fisiologis seperti usia atau lama bekerja yang mustahil secara biologis. Apabila anomali dan "
                "statistik populasi tersebut tidak ditangani secara disiplin di dalam *pipeline* yang terisolasi "
                "dari himpunan data uji, model berpotensi mengalami kebocoran data (*data leakage*) dan "
                "menghasilkan estimasi performa semu saat diterapkan ke nasabah baru (Kaufman et al., 2012)."
            )
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Lebih jauh lagi, lembaga keuangan modern maupun regulator jasa keuangan menuntut aspek "
                "keterjelasan (*explainability*) pada setiap keputusan otomatis (Bhatore et al., 2020; "
                "Bussmann et al., 2021). Staf analis kredit dan calon nasabah di lapangan, khususnya pengguna "
                "non-teknis di Indonesia yang bertransaksi dalam satuan Rupiah (IDR), tidak cukup hanya diberi "
                "label biner 'Ditolak' atau 'Disetujui'. Mereka membutuhkan skor probabilitas gagal bayar yang "
                "terkalibrasi jujur, penjabaran faktor pendorong utama keputusan tersebut, serta rekomendasi "
                "simulasi *What-If* mengenai berapa plafon pinjaman aman agar pengajuan dapat dipertimbangkan."
            )
        )
    )

    blocks.append(HeadingBlock(level=3, text="1.2 Identifikasi Masalah dan Rumusan Masalah"))
    blocks.append(
        ParagraphBlock(
            text=(
                "Berdasarkan latar belakang tersebut, permasalahan dalam proyek ini diformulasikan sebagai "
                "tugas ***Supervised Binary Classification*** (*klasifikasi biner terawasi*) untuk memprediksi "
                "status kelayakan kredit (`loan_status` $\\in \\{0, 1\\}$, dengan `0` berarti Lancar dan `1` berarti "
                "Gagal Bayar) berdasarkan kombinasi karakteristik demografis, kapabilitas finansial, riwayat "
                "biro kredit, serta struktur pinjaman. Secara operasional, penelitian ini diarahkan untuk "
                "menjawab lima pertanyaan penelitian utama berikut:"
            )
        )
    )
    blocks.append(
        BulletListBlock(
            ordered=True,
            items=[
                "Bagaimana melakukan audit forensik kualitas data mentah pada *Credit Risk Dataset*, membersihkan duplikat serta anomali mustahil, dan merancang fitur rasio keuangan serta prapemrosesan yang 100% bebas *data leakage*?",
                "Algoritma klasifikasi mana di antara enam keluarga model (*Logistic Regression*, *Decision Tree*, *Random Forest*, *HistGradientBoosting*, *XGBoost*, dan *LightGBM*) yang memberikan keseimbangan daya diskriminasi (*ROC-AUC*, *PR-AUC*), kalibrasi (*Brier Score*), dan stabilitas tertinggi pada validasi silang 5-fold?",
                "Bagaimana pembuktian matematis akurasi, *precision*, *recall*, *specificity*, dan *F1-Score* model terpilih pada data uji *hold-out* ($N = 6.483$), serta sejauh mana kalibrasi isotonik dan optimasi ambang keputusan berbasis biaya ($\\text{FN}:\\text{FP} = 5:1$) mampu menekan kerugian finansial dibanding kebijakan naif?",
                "Seberapa tangguh model apabila atribut penentuan harga internal pemberi pinjaman (`loan_grade` dan `loan_int_rate`) dihilangkan dalam skenario uji ablasi *pre-underwriting*?",
                "Bagaimana mengemas model terkalibrasi, atribusi lokal *TreeSHAP*, konversi **IDR ↔ USD**, dan simulator *What-If* ke dalam aplikasi web prototipe **CekLayak AI** yang siap digunakan oleh orang awam?",
            ],
        )
    )

    blocks.append(HeadingBlock(level=3, text="1.3 Batasan Masalah dan Asumsi Ekonomi"))
    blocks.append(
        ParagraphBlock(
            text=(
                "Agar eksperimen tetap terfokus, terukur, dan dapat direproduksi secara ilmiah, penelitian ini "
                "menetapkan batasan ruang lingkup dan asumsi berikut:"
            )
        )
    )
    blocks.append(
        BulletListBlock(
            ordered=False,
            items=[
                f"**Cakupan Data:** Menggunakan dataset publik *Credit Risk Dataset* (`{KAGGLE_DATASET_REF}`; Lao Tse, 2020) sebanyak {raw['n_rows_raw']:,} observasi awal dengan denominasi asli mata uang Dolar Amerika Serikat (USD).",
                "**Konversi Mata Uang Prototipe:** Aplikasi prototipe menggunakan kurs referensi default Rp 16.000 per USD (`DEFAULT_USD_TO_IDR = 16_000`) untuk menerjemahkan input penghasilan bulanan dan plafon pinjaman ke dalam skala fitur pelatihan model secara konsisten.",
                "**Asumsi Matriks Biaya Risiko:** Rasio kerugian ditetapkan $c_{\\text{FN}} = 5{,}0$ unit untuk meloloskan kredit gagal bayar dan $c_{\\text{FP}} = 1{,}0$ unit untuk penolakan peminjam sehat, merujuk prinsip asimetri risiko kredit konsumen tanpa memperhitungkan tingkat pemulihan agunan (*recovery rate*) spesifik.",
                "**Sinkronisasi Runtime Lintas-Platform:** Eksperimen seleksi 6 algoritma, tuning, dan evaluasi resmi dijalankan penuh di Kaggle Cloud dengan juara **LightGBM** (`CV ROC-AUC 0,9490`), sedangkan bundel *serving* aplikasi web lokal disinkronkan memakai `HistGradientBoostingClassifier` + kalibrasi isotonik (`ROC-AUC lokal 0,9421`) guna menghindari ketidakstabilan pustaka DLL eksternal pada sistem operasi Windows.",
            ],
        )
    )

    blocks.append(HeadingBlock(level=3, text="1.4 Tujuan Penelitian"))
    blocks.append(
        BulletListBlock(
            ordered=True,
            items=[
                "Membangun *pipeline* prapemrosesan data kredit yang bersih, teraudit, dan bebas kebocoran informasi melalui imputasi terisolasi serta rekayasa empat fitur rasio keuangan deterministik.",
                "Melakukan *benchmarking* objektif enam algoritma klasifikasi melalui *5-Fold Stratified Cross-Validation*, dilanjutkan dengan penyetelan hiperparameter (`RandomizedSearchCV`) dan kalibrasi probabilitas isotonik.",
                "Membuktikan seluruh metrik klasifikasi (*Confusion Matrix, Accuracy, Precision, Recall, Specificity, F1-Score, ROC-AUC, PR-AUC, Brier Score*) pada data uji serta memvalidasi pengurangan kerugian ekonomi dan ketahanan studi ablasi *pre-underwriting*.",
                "Menghadirkan prototipe sistem pendukung keputusan berbasis web (**CekLayak AI**) yang memiliki antarmuka profesional tanpa emoji, dukungan input IDR/USD, fitur penjelasan SHAP lokal, *What-If recommendation*, serta skoring *batch* CSV.",
            ],
        )
    )

    blocks.append(HeadingBlock(level=3, text="1.5 Manfaat Teoretis dan Praktis"))
    blocks.append(
        ParagraphBlock(
            text=(
                "**Manfaat Teoretis / Akademis:** Memberikan dokumentasi metodologis lengkap mengenai integrasi "
                "pembelajaran terawasi bebas kebocoran data, penskalaan selektif antar-keluarga algoritma "
                "(`RobustScaler` pada model linier vs pohon keputusan invarian skala), kalibrasi isotonik, "
                "dan penggeseran ambang keputusan berbasis teori keputusan Bayes pada data kredit tidak seimbang. "
                "**Manfaat Praktis / Industri:** Menyediakan alat bantu *pre-screening* kredit siap pakai bagi "
                "staf analis kredit, koperasi, maupun pelaku *FinTech* pemula guna mempercepat pemrosesan "
                "aplikasi berisiko rendah sekaligus memfokuskan verifikasi manual pada pemohon berisiko tinggi."
            )
        )
    )

    blocks.append(HeadingBlock(level=3, text="1.6 Sistematika Penulisan Laporan"))
    blocks.append(
        ParagraphBlock(
            text=(
                "Laporan ini disusun ke dalam enam bab terstruktur: **BAB I Pendahuluan** menguraikan latar "
                "belakang, rumusan masalah, batasan, tujuan, dan manfaat proyek; **BAB II Landasan Teori dan "
                "Studi Literatur** membahas formulasi matematis keenam algoritma, kalibrasi, SHAP, serta tinjauan "
                "tujuh riset terdahulu; **BAB III Metodologi Penelitian** memaparkan kamus data, audit kualitas, "
                "EDA komparatif antar-kelas, rekayasa fitur, dan strategi pemisahan data; **BAB IV Implementasi "
                "dan Eksperimen** menjelaskan arsitektur kode modular, spesifikasi parameter, tuning, prototipe "
                "Streamlit, dan uji `pytest`; **BAB V Hasil, Evaluasi, dan Pembahasan** menyajikan pembuktian "
                "matematis pada tiga ambang batas, simulasi biaya lima skenario, uji ablasi, interpretasi SHAP "
                "dan tiga kasus profil, serta tata kelola *Model Card*; dan **BAB VI Kesimpulan dan Saran** "
                "merangkum temuan kunci beserta rekomendasi pengembangan lanjutan."
            )
        )
    )

    # ------------------------------------------------------------------
    # BAB II: LANDASAN TEORI DAN STUDI LITERATUR
    # ------------------------------------------------------------------
    blocks.append(HeadingBlock(level=2, text="BAB II: Landasan Teori dan Studi Literatur", page_break_before=True))

    blocks.append(
        HeadingBlock(
            level=3,
            text="2.1 Kerangka Supervised Binary Classification, Empirical Risk Minimization, dan Bias–Variance Tradeoff",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Dalam kerangka pembelajaran terawasi (*supervised learning*) untuk skoring kredit, "
                "disediakan himpunan data observasi historis berlabel $\\mathcal{D} = \\{(\\mathbf{x}_i, y_i)\\}_{i=1}^{N}$, "
                "dengan $\\mathbf{x}_i \\in \\mathbb{R}^{d}$ merepresentasikan vektor fitur pemohon serta struktur "
                "pinjaman berdimensi $d$, dan $y_i \\in \\{0, 1\\}$ merupakan label target biner (`0` = pinjaman "
                "lunas lancar, `1` = pinjaman gagal bayar). Tujuan utama pemodelan adalah mengestimasi fungsi "
                "hipotesis parametrik atau non-parametrik $h_\\theta(\\mathbf{x}) \\approx P(y = 1 \\mid \\mathbf{x})$ "
                "melalui prinsip ***Regularized Empirical Risk Minimization (ERM)*** (Bishop, 2006; Hastie et al., 2009):"
            )
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=r"\min_{\theta} \; \frac{1}{N} \sum_{i=1}^{N} \ell\!\big(y_i, h_\theta(\mathbf{x}_i)\big) + \Omega(\theta)",
            docx_text="min_θ [ (1/N) Σ_{i=1..N} l(y_i, h_θ(x_i)) + Ω(θ) ]",
            label="(1)",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Suku pertama $\\ell(y_i, h_\\theta(\\mathbf{x}_i))$ mengukur kesesuaian prediksi model terhadap "
                "label aktual pada himpunan latih, sedangkan suku regularisasi $\\Omega(\\theta)$ menghukum "
                "kompleksitas model yang berlebihan. Pengendalian $\\Omega(\\theta)$ krusial untuk menjaga "
                "keseimbangan ***bias–variance tradeoff***: model yang terlalu kaku memiliki bias tinggi "
                "(*underfitting*) sehingga gagal menangkap pola non-linier interaksi pendapatan dan suku bunga, "
                "sedangkan model yang terlalu fleksibel tanpa kendali daun atau regularisasi mengalami varians "
                "tinggi (*overfitting*) dan menurun performanya saat memprediksi pemohon baru di luar sampel "
                "(Hastie et al., 2009)."
            )
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="2.2 Taksonomi Data Leakage dan Teori Prapemrosesan Data Tabular",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Kebocoran data (*data leakage*) didefinisikan oleh Kaufman et al. (2012) sebagai masuknya "
                "informasi tentang target prediksi ke dalam proses pelatihan model yang secara kausal atau "
                "operasional tidak tersedia saat inferensi dunia nyata dilakukan. Dalam praktiknya, kebocoran "
                "terbagi menjadi dua kategori utama: (a) ***Target Leakage***, yakni penggunaan fitur pasca-kejadian "
                "atau fitur pembentuk label yang mencerminkan hasil akhir pinjaman, dan (b) ***Train–Test "
                "Contamination***, yakni penghitungan statistik prapemrosesan (seperti nilai tengah imputasi atau "
                "parameter penskalaan) pada keseluruhan dataset sebelum pemisahan latih–uji, maupun adanya baris "
                "duplikat identik yang tersebar di kedua himpunan data."
            )
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Untuk mencegah kontaminasi statistik, seluruh transformasi prapemrosesan harus dibungkus dalam "
                "`Pipeline` dan `ColumnTransformer` milik `scikit-learn` sehingga seluruh parameter transformasi "
                "diestimasi (*fit*) semata-mata pada *fold* data latih lalu diterapkan (*transform*) pada data "
                "validasi atau uji (Pedregosa et al., 2011). Pada variabel finansial yang menceng kanan (*right-skewed*) "
                "seperti pendapatan tahunan (`person_income`) dan suku bunga (`loan_int_rate`), imputasi menggunakan "
                "***median*** jauh lebih tahan terhadap nilai ekstrem (*outlier*) dibandingkan rata-rata aritmetika "
                "(Hastie et al., 2009). Selanjutnya, fitur kategorikal nominal dan ordinal ditransformasikan menjadi "
                "vektor indikator biner melalui `OneHotEncoder(handle_unknown='ignore')`."
            )
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Aspek normalisasi fitur numerik harus disesuaikan secara teoretis terhadap struktur induktif "
                "algoritma. Pada model linier berpenalti $L_2$ seperti Regresi Logistik, penskalaan fitur wajib "
                "dilakukan agar penalti koefisien bekerja adil tanpa bias satuan mata uang USD vs persentase bunga. "
                "Penelitian ini memilih **`RobustScaler`** yang memusatkan data berdasarkan *median* ($Q_2$) "
                "dan membagi dengan rentang antarkuartil (*Interquartile Range*, $\\text{IQR} = Q_3 - Q_1$):"
            )
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=r"x'_{ij} = \frac{x_{ij} - Q_2(\mathbf{x}_{\cdot j})}{Q_3(\mathbf{x}_{\cdot j}) - Q_1(\mathbf{x}_{\cdot j})}",
            docx_text="x'_ij = (x_ij − Q₂(x_·j)) / (Q₃(x_·j) − Q₁(x_·j))",
            label="(2)",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Berbeda dengan `StandardScaler` yang rata-rata dan simpangan bakunya mudah terdistorsi oleh "
                "pendapatan miliarder (hingga USD 2,04 juta pada dataset), `RobustScaler` menjaga distribusi "
                "mayoritas peminjam kelas menengah tetap proporsional. Sebaliknya, pada kelima algoritma "
                "berbasis pohon keputusan (*CART, Random Forest, HistGradientBoosting, XGBoost, LightGBM*), "
                "penskalaan numerik **tidak diterapkan** (`scale_numeric=False`) karena pencarian titik potong "
                "$x_j \\le s$ pada pohon keputusan bersifat invarian terhadap transformasi monotonik (Hastie et al., 2009)."
            )
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="2.3 Landasan Matematis Enam Keluarga Algoritma Klasifikasi",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Merujuk studi pembandingan empiris lintas algoritma pada riset skoring kredit (Baesens et al., 2003; "
                "Lessmann et al., 2015), penelitian ini membandingkan enam algoritma dari tiga paradigma utama: "
                "model linier parametrik, pohon tunggal, *bagging ensemble*, dan tiga arsitektur *gradient boosting* modern."
            )
        )
    )

    # 2.3.1 Logistic Regression
    blocks.append(ParagraphBlock(text="**2.3.1 Regresi Logistik (*Logistic Regression*)**", align="left", space_after_pt=3.0))
    blocks.append(
        ParagraphBlock(
            text=(
                "Regresi Logistik memodelkan hubungan linier antara vektor fitur pemohon $\\mathbf{x}$ dan "
                "logaritma rasio peluang (*log-odds*) kegagalan bayar, kemudian memetakan nilai kontinu tersebut "
                "ke dalam interval probabilitas $(0, 1)$ menggunakan fungsi logistik **Sigmoid** (Hosmer et al., 2013):"
            )
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=r"\eta(\mathbf{x}) = \mathbf{w}^T \mathbf{x} + b, \qquad \hat{p}(\mathbf{x}) = \sigma(\eta) = \frac{1}{1 + e^{-(\mathbf{w}^T\mathbf{x} + b)}}",
            docx_text="η(x) = wᵀx + b,    p̂(x) = σ(η) = 1 / (1 + exp(−(wᵀx + b)))",
            label="(3)",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Vektor bobot $\\mathbf{w}$ dan intersep $b$ diestimasi melalui *Maximum Likelihood Estimation* "
                "dengan meminimalkan fungsi kerugian *Binary Cross-Entropy* berpenalti regularisasi $L_2$ "
                "yang bersifat konveks global serta pembobotan kelas seimbang (*balanced class weights*) "
                "(Bishop, 2006; Hosmer et al., 2013):"
            )
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=r"\mathcal{L}_{\text{BCE}}(\mathbf{w}, b) = -\frac{1}{N} \sum_{i=1}^{N} w_{y_i} \Big[ y_i \ln(\hat{p}_i) + (1 - y_i)\ln(1 - \hat{p}_i) \Big] + \frac{1}{2C}\|\mathbf{w}\|_2^2",
            docx_text="L_BCE(w, b) = −(1/N) Σ w_yi [y_i ln(p̂_i) + (1−y_i) ln(1−p̂_i)] + (1 / 2C) ||w||₂²",
            label="(4)",
        )
    )

    # 2.3.2 Decision Tree CART
    blocks.append(ParagraphBlock(text="**2.3.2 Pohon Keputusan (*Decision Tree / CART*)**", align="left", space_after_pt=3.0))
    blocks.append(
        ParagraphBlock(
            text=(
                "Algoritma *Classification and Regression Trees (CART)* mempartisi ruang fitur secara rekursif "
                "menjadi himpunan region persegi panjang ortogonal (*axis-aligned regions*) yang mampu menangkap "
                "aturan interaksi non-linier, seperti gabungan peringkat kredit rendah dan rasio utang tinggi "
                "(Breiman et al., 1984). Pada setiap simpul $t$, pemilihan fitur $f$ dan ambang pisah $s$ "
                "ditentukan untuk memaksimalkan penurunan ketidakmurnian kelas menggunakan **Gini Impurity** "
                "atau **Shannon Entropy**:"
            )
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=r"\text{Gini}(t) = 1 - \sum_{c \in \{0,1\}} p_{t,c}^2, \qquad \Delta\text{Gini}(t, f, s) = \text{Gini}(t) - \left(\frac{N_L}{N_t}\text{Gini}(t_L) + \frac{N_R}{N_t}\text{Gini}(t_R)\right)",
            docx_text="Gini(t) = 1 − Σ p_{t,c}²,    ΔGini(t, f, s) = Gini(t) − [(N_L/N_t)Gini(t_L) + (N_R/N_t)Gini(t_R)]",
            label="(5)",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Meskipun sangat mudah dipahami sebagai pohon aturan, satu pohon keputusan tunggal memiliki "
                "stabilitas rendah (*high variance*) terhadap sedikit perubahan data latih sehingga rawan mengalami "
                "*overfitting* apabila kedalaman pohon tidak dibatasi (Breiman et al., 1984; Hastie et al., 2009)."
            )
        )
    )

    # 2.3.3 Random Forest
    blocks.append(ParagraphBlock(text="**2.3.3 Random Forest (*Bagging Ensemble*)**", align="left", space_after_pt=3.0))
    blocks.append(
        ParagraphBlock(
            text=(
                "Untuk mengatasi kelemahan varians tinggi pada CART, Breiman (2001) memperkenalkan **Random Forest** "
                "yang menggabungkan dua sumber pengacakan independen: (1) ***Bootstrap Aggregating (Bagging)*** "
                "dengan melatih $B$ pohon pada cuplikan *bootstrap* berbeda, dan (2) ***Random Feature Subspacing*** "
                "dengan hanya menguji $m \\approx \\sqrt{d}$ fitur kandidat di setiap percabangan simpul guna "
                "mendekorelasikan struktur pohon. Bila tiap pohon memiliki varians $\\sigma^2$ dan korelasi "
                "berpasangan rata-rata antar-pohon $\\rho$, maka varians prediksi rata-rata *ensemble* tereduksi "
                "menurut persamaan (Breiman, 2001):"
            )
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=r"\text{Var}\!\left(\frac{1}{B}\sum_{b=1}^{B} h_b(\mathbf{x})\right) = \rho\sigma^2 + \frac{1 - \rho}{B}\sigma^2",
            docx_text="Var( (1/B) Σ h_b(x) ) = ρσ² + ((1 − ρ) / B)σ²",
            label="(6)",
        )
    )

    # 2.3.4 HistGradientBoosting
    blocks.append(ParagraphBlock(text="**2.3.4 Histogram-Based Gradient Boosting (`HistGradientBoosting`)**", align="left", space_after_pt=3.0))
    blocks.append(
        ParagraphBlock(
            text=(
                "Berbeda dari *Bagging* yang melatih pohon secara paralel untuk menekan varians, paradigma "
                "***Gradient Boosting*** melatih pohon dangkal (*weak learners*) secara aditif dan sekuensial "
                "guna menekan **bias** dengan memprediksi gradien negatif fungsi kerugian iterasi sebelumnya "
                "(Friedman, 2001):"
            )
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=r"F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \nu \cdot h_m(\mathbf{x}), \qquad 0 < \nu \le 1",
            docx_text="F_m(x) = F_{m-1}(x) + ν · h_m(x),    0 < ν ≤ 1",
            label="(7)",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Implementasi `HistGradientBoostingClassifier` pada `scikit-learn` (terinspirasi langsung oleh "
                "arsitektur *LightGBM*) mendiskretisasi seluruh fitur numerik kontinu ke dalam paling banyak "
                "$K \\le 255$ bin kuantil (*integer-valued histogram bins*), memangkas kompleksitas pencarian "
                "titik pisah optimal dari $O(N \\cdot d)$ menjadi $O(K \\cdot d)$ sekaligus mendukung penanganan "
                "nilai hilang secara *native* tanpa memerlukan pustaka C++ eksternal di luar `scikit-learn` "
                "(Pedregosa et al., 2011)."
            )
        )
    )

    # 2.3.5 XGBoost
    blocks.append(ParagraphBlock(text="**2.3.5 Extreme Gradient Boosting (`XGBoost`)**", align="left", space_after_pt=3.0))
    blocks.append(
        ParagraphBlock(
            text=(
                "**XGBoost** (*eXtreme Gradient Boosting*) menyempurnakan kerangka *gradient boosting* klasik "
                "dengan meminimalkan fungsi objektif terregularisasi pada iterasi ke-$t$ menggunakan **ekspansi "
                "deret Taylor orde kedua** yang mencakup gradien orde pertama $g_i = \\partial_{\\hat{y}^{(t-1)}}\\ell$ "
                "dan turunan kedua (Hessian) $h_i = \\partial^2_{\\hat{y}^{(t-1)}}\\ell$ (Chen & Guestrin, 2016):"
            )
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=r"\tilde{\mathcal{L}}^{(t)} \approx \sum_{i=1}^{N} \left[ g_i f_t(\mathbf{x}_i) + \frac{1}{2} h_i f_t^2(\mathbf{x}_i) \right] + \gamma T + \frac{1}{2}\lambda \sum_{j=1}^{T} w_j^2, \qquad w_j^* = -\frac{\sum_{i \in I_j} g_i}{\sum_{i \in I_j} h_i + \lambda}",
            docx_text="L̃^(t) ≈ Σ [g_i f_t(x_i) + ½ h_i f_t²(x_i)] + γT + ½λ Σ w_j²,    w_j* = −(Σ_{i∈I_j} g_i) / (Σ_{i∈I_j} h_i + λ)",
            label="(8)",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Keberadaan suku penalti kompleksitas jumlah daun $\\gamma T$ serta bobot daun kuadrat "
                "$\\frac{1}{2}\\lambda \\sum w_j^2$ memberikan kontrol struktural yang jauh lebih presisi "
                "terhadap pertumbuhan pohon berlebih serta mendukung penyeimbangan bobot kelas melalui "
                "`scale_pos_weight` (Chen & Guestrin, 2016)."
            )
        )
    )

    # 2.3.6 LightGBM
    blocks.append(ParagraphBlock(text="**2.3.6 Light Gradient Boosting Machine (`LightGBM`)**", align="left", space_after_pt=3.0))
    blocks.append(
        ParagraphBlock(
            text=(
                "**LightGBM** (*Light Gradient Boosting Machine*) dirancang oleh Ke et al. (2017) untuk "
                "memaksimalkan akurasi dan efisiensi komputasi pada data tabular berskala besar melalui tiga "
                "inovasi utama: (1) strategi pertumbuhan pohon ***Leaf-Wise (Best-First)*** yang membelah daun "
                "dengan penurunan kerugian terbesar (dibatasi `num_leaves` dan `min_child_samples`) daripada "
                "pertumbuhan *level-wise*; (2) ***Gradient-based One-Side Sampling (GOSS)*** yang mempertahankan "
                "seluruh sampel bergradien besar (kasus gagal bayar sulit diprediksi) sembari mencuplik acak "
                "sampel bergradien kecil; serta (3) ***Exclusive Feature Bundling (EFB)*** untuk mengemas fitur "
                "jarang (*sparse*) yang saling eksklusif hasil *One-Hot Encoding*."
            )
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="2.4 Evaluasi Klasifikasi Imbalanced, Kalibrasi Isotonik, dan Bayes Cost-Sensitive Decisioning",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Karena kelas gagal bayar dalam *Credit Risk Dataset* bersifat minoritas (21,87%), metrik "
                "akurasi mentah (*raw accuracy*) dapat menyesatkan. Oleh karena itu, evaluasi kemampuan "
                "peringkat diskriminatif model memadukan **ROC-AUC**, yang mengukur probabilitas skor peminjam "
                "gagal bayar acak berada di atas skor peminjam lancar di seluruh rentang ambang batas "
                "(Fawcett, 2006), dengan **PR-AUC (*Precision-Recall Area Under Curve*)**, yang terbukti jauh "
                "lebih sensitif dalam mengungkap lonjakan *False Positive* pada kelas minoritas (Saito & Rehmsmeier, 2015)."
            )
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Meskipun *Gradient Boosting* sangat unggul dalam peringkat diskriminatif (ROC-AUC), skor "
                "probabilitas mentahnya kerap mengalami distorsi berbentuk kurva sigmoid akibat *margin push* "
                "(Niculescu-Mizil & Caruana, 2005). Agar probabilitas risiko yang ditampilkan kepada analis "
                "kredit merefleksikan frekuensi gagal bayar aktual (*calibrated probability*), diterapkan "
                "**Kalibrasi Isotonik** berbasis algoritma *Pool Adjacent Violators Algorithm (PAVA)* yang "
                "mempelajari fungsi tangga monoton non-parametrik $m(f_i)$ guna meminimalkan kuadrat galat "
                "probabilistik (**Brier Score**) (Brier, 1950; Niculescu-Mizil & Caruana, 2005):"
            )
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=r"\text{BS} = \frac{1}{N} \sum_{i=1}^{N} (\hat{p}_i - y_i)^2, \qquad \min_{m} \sum_{i=1}^{N} \big(y_i - m(f_i)\big)^2 \;\; \text{s.t.}\;\; m(f_i) \le m(f_j) \;\forall\, f_i \le f_j",
            docx_text="BS = (1/N) Σ (p̂_i − y_i)²,    min_m Σ (y_i − m(f_i))²  dengan syarat  m(f_i) ≤ m(f_j)",
            label="(9)",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Selanjutnya, berlandaskan teori keputusan risiko Bayes oleh Elkan (2001), mengubah proporsi "
                "data latih melalui *oversampling* (seperti SMOTE) berisiko merusak kalibrasi probabilitas "
                "posterior yang sah. Pendekatan yang secara matematis konsisten adalah melatih model pada "
                "distribusi prior asli, mengkalibrasi probabilitasnya, lalu menentukan ambang keputusan "
                "optimal $\\tau^*$ yang meminimalkan total ekspektasi biaya bisnis asimetris:"
            )
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=r"\tau^* = \arg\min_{\tau \in (0, 1)} \Big[ c_{\text{FN}} \cdot \text{FN}(\tau) + c_{\text{FP}} \cdot \text{FP}(\tau) \Big], \qquad c_{\text{FN}} = 5{,}0, \; c_{\text{FP}} = 1{,}0",
            docx_text="τ* = argmin_{τ∈(0,1)} [ c_FN · FN(τ) + c_FP · FP(τ) ],    c_FN = 5,0 ; c_FP = 1,0",
            label="(10)",
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="2.5 Interpretabilitas Model Berbasis Teori Permainan Kooperatif (SHAP & TreeSHAP)",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Untuk menghilangkan sifat kotak hitam (*black-box*) dari model *ensemble*, penelitian ini "
                "menerapkan kerangka **SHAP (*SHapley Additive exPlanations*)** yang mendekomposisi selisih "
                "prediksi individu $f(\\mathbf{x})$ terhadap nilai dasar populasi $\\phi_0 = \\mathbb{E}[f(\\mathbf{X})]$ "
                "menjadi kontribusi aditif setiap fitur $\\phi_j$ (Lundberg & Lee, 2017):"
            )
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=r"f(\mathbf{x}) = \phi_0 + \sum_{j=1}^{M} \phi_j, \qquad \phi_j = \sum_{S \subseteq F \setminus \{j\}} \frac{|S|!\,(|F|-|S|-1)!}{|F|!}\Big[f_{S \cup \{j\}}(\mathbf{x}_{S \cup \{j\}}) - f_S(\mathbf{x}_S)\Big]",
            docx_text="f(x) = φ₀ + Σ_{j=1..M} φ_j,    φ_j = Σ_{S⊆F\\{j}} [|S|!(|F|−|S|−1)! / |F|!] [f_{S∪{j}}(x) − f_S(x)]",
            label="(11)",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Pada model berbasis pohon keputusan (*LightGBM* maupun *HistGradientBoosting*), algoritma "
                "***TreeSHAP*** yang dikembangkan Lundberg et al. (2020) menghitung nilai Shapley eksak dalam "
                "waktu polinomial $O(T L D^2)$ dengan menelusuri proporsi jalur simpul internal pohon, sehingga "
                "menjamin terpenuhinya aksioma *local accuracy*, *missingness*, dan *consistency* sekaligus "
                "memungkinkan audit risiko kredit yang akuntabel di tingkat individu maupun portofolio "
                "(Bussmann et al., 2021)."
            )
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="2.6 Kajian Naratif Studi Literatur Terdahulu dan Matriks Komparasi Riset",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Perkembangan metodologi *credit scoring* dalam dua dekade terakhir memperlihatkan konvergensi "
                "yang jelas dari aturan parametrik konvensional menuju arsitektur *ensemble learning* yang "
                "terkalibrasi dan transparan. Baesens et al. (2003) melakukan salah satu studi *benchmark* "
                "klasik pertama pada delapan dataset kredit konsumen dan menemukan bahwa meskipun teknik non-linier "
                "seperti SVM dan *neural network* unggul tipis, Regresi Logistik tetap sulit ditandingi sebagai "
                "standar efisiensi. Khandani et al. (2010) kemudian menunjukkan pada ratusan ribu data transaksi "
                "konsumen perbankan AS bahwa algoritma pohon non-linier mampu memangkas potensi kerugian gagal bayar "
                "secara nyata pada data di luar sampel, khususnya saat memodelkan dinamika kapasitas pembayaran."
            )
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Dalam skala perbandingan yang lebih luas terhadap 41 klasifikator pada delapan dataset kredit, "
                "Lessmann et al. (2015) menegaskan bahwa *ensemble* heterogen dan *Random Forest* maupun *Boosting* "
                "secara statistik mengungguli model tunggal baik pada ukuran diskriminasi (*ROC-AUC*) maupun "
                "kualitas probabilistik (*Brier Score*). Dari sisi kerangka manajerial perbankan, Thomas et al. "
                "(2017) serta Siddiqi (2017) menggarisbawahi pentingnya tata kelola *scorecard*, konversi skor "
                "menjadi kebijakan batas pemotongan (*cut-off*) berbasis kerugian asimetris, serta pemantauan "
                "stabilitas distribusi. Tinjauan sistematis oleh Bhatore et al. (2020) memetakan pergeseran riset "
                "terbaru ke *XGBoost* dan *LightGBM*, sementara Bussmann et al. (2021) membuktikan efektivitas "
                "penggabungan *tree boosting* dengan nilai Shapley pada platform *FinTech* agar keputusan kredit "
                "tetap transparan dan patuh regulasi. Sintesis posisi proyek **CekLayak AI** terhadap ketujuh "
                "literatur utama tersebut dirangkum pada **Tabel 2**."
            )
        )
    )
    blocks.append(
        TableBlock(
            caption="Tabel 2. Matriks Perbandingan Tujuh Studi Literatur Risiko Kredit dan Posisi Kebaruan CekLayak AI",
            headers=["Peneliti & Tahun", "Domain / Dataset", "Metode Utama", "Temuan Kunci", "Kesenjangan yang Dijawab CekLayak AI"],
            rows=_credit_literature_matrix_rows(),
            col_widths_in=[1.15, 1.25, 1.25, 1.45, 1.3],
            font_size_pt=8.5,
        )
    )

    # ------------------------------------------------------------------
    # BAB III: METODOLOGI PENELITIAN
    # ------------------------------------------------------------------
    blocks.append(HeadingBlock(level=2, text="BAB III: Metodologi Penelitian", page_break_before=True))

    blocks.append(HeadingBlock(level=3, text="3.1 Alur dan Desain Metodologi Penelitian End-to-End"))
    blocks.append(
        ParagraphBlock(
            text=(
                "Rancangan penelitian disusun mengikuti siklus rekayasa sistem Machine Learning terstruktur dari "
                "hulu ke hilir: (1) akuisisi dan audit kualitas data mentah; (2) pembersihan duplikat serta "
                "anomali fisiologis tanpa mencontek informasi label masa depan; (3) *Stratified Train–Test Split* "
                "80:20 (`random_state=42`); (4) rekayasa fitur rasio keuangan deterministik dan penyusunan "
                "`ColumnTransformer` bebas kebocoran data; (5) seleksi algoritma melalui *5-Fold Stratified "
                "Cross-Validation* terhadap enam kandidat klasifikator; (6) penyetelan hiperparameter "
                "`RandomizedSearchCV`, kalibrasi probabilitas isotonik, serta optimasi ambang keputusan berbasis "
                "biaya 5:1; (7) pengujian ablasi *pre-underwriting* dan interpretabilitas *TreeSHAP*; serta "
                "(8) pengemasan menjadi aplikasi web **CekLayak AI** beserta pengujian otomatis `pytest`."
            )
        )
    )

    blocks.append(HeadingBlock(level=3, text="3.2 Sumber Data dan Kamus Data Lengkap (Data Dictionary)"))
    blocks.append(
        ParagraphBlock(
            text=(
                f"Penelitian memanfaatkan *Credit Risk Dataset* (`{KAGGLE_DATASET_REF}`; Lao Tse, 2020) yang "
                f"diperoleh melalui platform Kaggle dengan total awal **{raw['n_rows_raw']:,} baris** dan "
                f"**{raw['n_cols_raw']} kolom** (11 atribut input asli dan 1 target biner `loan_status`). "
                "Sebanyak empat fitur rasio baru kemudian dibentuk pada tahap *feature engineering*, sehingga "
                "keseluruhan skema fitur berjumlah 15 prediktor + 1 target sebagaimana dirinci dalam **Tabel 3**."
            )
        )
    )
    blocks.append(
        TableBlock(
            caption="Tabel 3. Kamus Data Lengkap Atribut Asli dan Fitur Rekayasa Risiko Kredit (16 Variabel)",
            headers=["Nama Variabel", "Tipe", "Asal", "Definisi & Satuan Domain", "Perlakuan Prapemrosesan"],
            rows=_credit_data_dictionary_rows(),
            col_widths_in=[1.45, 0.8, 0.65, 1.85, 1.65],
            font_size_pt=8.5,
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="3.3 Audit Forensik Kualitas Data Mentah, Penanganan Missing Values, dan Pembersihan Anomali",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Sebelum memasuki tahap pemodelan, fungsi `audit_raw_data()` dan `clean_raw_data()` pada modul "
                "`src/data_prep.py` melakukan pemeriksaan forensik terhadap integritas data mentah. Hasil audit "
                "mengungkap empat persoalan penting: (1) terdapat **"
                f"{raw['n_duplicates']} baris duplikat identik** yang wajib dihapus sebelum pemisahan data agar "
                "observasi kembar tidak membocorkan informasi antardata latih dan uji (Kaufman et al., 2012); "
                f"(2) ditemukan **{raw['age_outliers_gt_100']} observasi dengan usia mustahil (> 100 tahun)** "
                "hingga mencapai 144 tahun; (3) terdapat **"
                f"{raw['emp_outliers_gt_60']} observasi dengan lama kerja > 60 tahun** hingga 123 tahun yang "
                "melampaui usia kerja produktif; serta (4) nilai hilang alami muncul pada `loan_int_rate` "
                f"(**{raw['missing_counts'].get('loan_int_rate', 0):,}** baris / "
                f"**{fmt_num(raw['missing_pct'].get('loan_int_rate', 0), 2)}%**) dan `person_emp_length` "
                f"(**{raw['missing_counts'].get('person_emp_length', 0):,}** baris / "
                f"**{fmt_num(raw['missing_pct'].get('person_emp_length', 0), 2)}%**)."
            )
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Kebijakan pembersihan dirancang konservatif: alih-alih menghapus dua baris yang hanya memiliki "
                "kesalahan kolom masa kerja, nilai `person_emp_length > 60` diubah menjadi `NaN` agar ikut "
                "diimputasi secara aman memakai median *fold* latih bersama nilai hilang lainnya. Seluruh baris "
                "moneter bernilai positif (`loan_amnt >= 500`, `person_income >= 4.000`). Ringkasan perubahan "
                "volume dataset dicatat pada **Tabel 4** dan divisualisasikan pada **Gambar 1**."
            )
        )
    )
    blocks.append(
        TableBlock(
            caption="Tabel 4. Rekapitulasi Audit Kualitas Data Mentah dan Hasil Pembersihan Deterministik",
            headers=["Tahap Audit & Pembersihan Data", "Jumlah Terdampak", "Sisa Baris", "Rasional Teknis"],
            rows=[
                ["Dataset Mentah Awal (*Raw CSV*)", "-", f"{raw['n_rows_raw']:,}", "Total observasi awal (Lancar 78,18% / Gagal Bayar 21,82%)."],
                ["Penghapusan Duplikat Identik", f"-{clean['duplicates_removed']:,}", f"{raw['n_rows_raw'] - clean['duplicates_removed']:,}", "Mencegah kebocoran *duplicate row leakage* antara latih & uji."],
                ["Penghapusan Anomali Usia (> 100 tahun)", f"-{clean['age_anomalies_removed']:,}", f"{clean['rows_clean']:,}", "Menghapus rekor biologis mustahil (usia hingga 144 tahun)."],
                ["Nullifikasi Anomali Masa Kerja (> 60 tahun)", f"{clean['emp_anomalies_nullified']} diubah NaN", f"{clean['rows_clean']:,}", "Diubah ke `NaN` (rekam hingga 123 tahun) agar diimputasi median fold."],
                ["Validasi Nilai Moneter Non-Positif", "0 dihapus", f"{clean['rows_clean']:,}", "Seluruh pendapatan dan plafon pinjaman valid (`> 0`)."],
                ["Imputasi `NaN` (`loan_int_rate` & `emp_length`)", "4.013 sel total", f"{clean['rows_clean']:,}", "Diisi `SimpleImputer(strategy='median')` khusus fold latih di *Pipeline*."],
            ],
            col_widths_in=[2.1, 1.15, 0.95, 2.2],
        )
    )
    blocks.append(
        FigureBlock(
            image_path=FIGURES_DIR / "fig1_raw_data_audit.png",
            md_rel_path="figures/fig1_raw_data_audit.png",
            caption="Gambar 1. Distribusi kelas target yang tidak seimbang (21,82% gagal bayar) serta deteksi pencilan usia dan masa kerja pada data mentah.",
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="3.4 Exploratory Data Analysis (EDA) Statistik dan Komparasi Antar-Kelas",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                f"Setelah pembersihan menghasilkan **{clean['rows_clean']:,} baris** unik yang valid, "
                "dilakukan analisis statistik deskriptif delapan metrik (`N, Mean, Std, Min, Q1, Median, Q3, Max`) "
                "terhadap ketujuh fitur numerik asli dan keempat fitur rasio rekayasa sebagaimana ditampilkan "
                "pada **Tabel 5**."
            )
        )
    )
    if stats_rows:
        blocks.append(
            TableBlock(
                caption=f"Tabel 5. Statistik Deskriptif Delapan Metrik Variabel Numerik Asli dan Rekayasa (N_clean = {clean['rows_clean']:,})",
                headers=["Variabel Numerik", "N Valid", "Mean", "Std. Dev", "Min", "Q1 (25%)", "Median", "Q3 (75%)", "Max"],
                rows=[
                    [
                        f"`{r['feature']}`",
                        fmt_int(r["count"]),
                        fmt_num(r["mean"], 2 if r["mean"] > 10 else 4),
                        fmt_num(r["std"], 2 if r["std"] > 10 else 4),
                        fmt_num(r["min"], 2 if r["max"] > 10 else 4),
                        fmt_num(r["q1"], 2 if r["q1"] > 10 else 4),
                        fmt_num(r["median"], 2 if r["median"] > 10 else 4),
                        fmt_num(r["q3"], 2 if r["q3"] > 10 else 4),
                        fmt_num(r["max"], 2 if r["max"] > 10 else 4),
                    ]
                    for r in stats_rows
                ],
                col_widths_in=[1.48, 0.58, 0.65, 0.65, 0.55, 0.62, 0.62, 0.62, 0.72],
                font_size_pt=8.0,
            )
        )
    inc_s = stats_map.get("person_income", {})
    rate_s = stats_map.get("loan_int_rate", {})
    blocks.append(
        ParagraphBlock(
            text=(
                f"Terlihat ketimpangan kemencengan (*skewness*) yang ekstrem pada pendapatan tahunan `person_income`: "
                f"nilai rata-rata sebesar {fmt_usd(inc_s.get('mean', 65898.0))} dengan simpangan baku sangat lebar "
                f"({fmt_usd(inc_s.get('std', 52521.0))}) jauh melampaui nilai mediannya sebesar "
                f"{fmt_usd(inc_s.get('median', 55000.0))}, karena adanya segelintir pemohon berpenghasilan hingga "
                f"{fmt_usd(inc_s.get('max', 2039784.0))}. Di sisi lain, suku bunga pinjaman `loan_int_rate` berpusat "
                f"simetris pada rata-rata {fmt_num(rate_s.get('mean', 11.02), 2)}% dan median "
                f"{fmt_num(rate_s.get('median', 10.99), 2)}%. Bukti empiris ini memperkuat alasan metodologis "
                "pemilihan imputasi median dan penskalaan `RobustScaler` pada Sub-bab 2.2."
            )
        )
    )

    blocks.append(
        ParagraphBlock(
            text=(
                "Untuk menguji daya pemisahan (*univariate discriminative signal*) sebelum memasuki pemodelan "
                "multivariat, dilakukan pembandingan nilai rata-rata, median kondisional antara pemohon **Lancar (`0`)** "
                "melawan **Gagal Bayar (`1`)**, beserta koefisien korelasi *Point-Biserial* ($r$) terhadap target "
                "`loan_status` pada **Tabel 6**."
            )
        )
    )
    if class_comp_rows:
        blocks.append(
            TableBlock(
                caption="Tabel 6. Analisis Komparatif Kelas Lancar (0) vs Gagal Bayar (1) dan Korelasi Point-Biserial ke Target",
                headers=["Variabel Numerik", "Mean (0)", "Median (0)", "Mean (1)", "Median (1)", "Korelasi (r)", "Arah Sinyal Risiko"],
                rows=[
                    [
                        f"`{r['feature']}`",
                        fmt_num(r["mean_0"], 2 if abs(r["mean_0"]) > 10 else 4),
                        fmt_num(r["median_0"], 2 if abs(r["median_0"]) > 10 else 4),
                        fmt_num(r["mean_1"], 2 if abs(r["mean_1"]) > 10 else 4),
                        fmt_num(r["median_1"], 2 if abs(r["median_1"]) > 10 else 4),
                        f"{'+' if r['corr_r'] >= 0 else ''}{fmt_num(r['corr_r'], 4)}",
                        "Menaikkan Risiko" if r["corr_r"] > 0.05 else ("Menurunkan Risiko" if r["corr_r"] < -0.05 else "Lemah / Non-Linier"),
                    ]
                    for r in class_comp_rows
                ],
                col_widths_in=[1.45, 0.72, 0.72, 0.72, 0.72, 0.75, 1.32],
                font_size_pt=8.2,
            )
        )

    blocks.append(
        ParagraphBlock(
            text=(
                "**Tabel 6** mengungkap bukti empiris yang sangat tegas: fitur hasil rekayasa "
                "`interest_burden_ratio` mencatat korelasi linier terkuat di antara seluruh 11 variabel numerik "
                "(**$r = +0{,}4602$**; median melonjak lebih dari dua kali lipat dari `0,0131` pada pemohon lancar "
                "menjadi `0,0296` pada pemohon gagal bayar), diikuti oleh `loan_to_income_calc` (**$r = +0{,}3862$**, "
                "lebih tinggi dibanding `loan_percent_income` bawaan yang mengalami pembulatan $r = +0{,}3797$) "
                "serta `loan_int_rate` (**$r = +0{,}3359$**; median 10,59% vs 13,49%). Sebaliknya, kapasitas "
                "penghasilan `person_income` berkorelasi negatif signifikan (**$r = -0{,}1693$**; median "
                f"{fmt_usd(60000)} atau setara {fmt_idr_from_usd(60000, DEFAULT_USD_TO_IDR)}/tahun pada kelompok "
                f"lancar dibandingkan {fmt_usd(41682)} pada kelompok gagal bayar). Pola segmentasi berbasis empat "
                "atribut kategorikal domain dirangkum lengkap dalam **Tabel 7** dan **Gambar 2**."
            )
        )
    )
    if cat_rows:
        blocks.append(
            TableBlock(
                caption="Tabel 7. Segmentasi Tingkat Gagal Bayar Berdasarkan Empat Atribut Kategorikal Domain",
                headers=["Atribut Domain", "Kategori", "N Observasi", "Pangsa Data", "Jumlah Gagal Bayar", "Tingkat Gagal Bayar"],
                rows=[
                    [
                        r["group"],
                        f"`{r['category']}`",
                        fmt_int(r["count"]),
                        fmt_pct(r["pct_share"]),
                        fmt_int(r["default_count"]),
                        f"**{fmt_pct(r['default_rate'])}**",
                    ]
                    for r in cat_rows
                ],
                col_widths_in=[1.6, 1.2, 0.85, 0.8, 0.95, 1.0],
                font_size_pt=8.5,
            )
        )
    blocks.append(
        ParagraphBlock(
            text=(
                "Secara struktural, **Tabel 7** memperlihatkan tiga pola bisnis penting: (1) pemohon berstatus "
                "menyewa rumah (`RENT`, 50,52% populasi) mencatat tingkat gagal bayar **31,62%**, lebih dari "
                "empat kali lipat dibanding pemilik rumah lunas (`OWN`, 7,49%); (2) pada peringkat kredit internal, "
                "risiko meningkat secara monoton sempurna mulai dari Grade `A` (9,96%) dan `B` (16,32%) hingga "
                "melonjak drastis pada Grade `D` (59,06%), `E` (64,49%), `F` (70,54%), dan `G` (98,44%); serta "
                "(3) pengajuan untuk konsolidasi utang (`DEBTCONSOLIDATION`, 28,68%) dan kebutuhan medis (`MEDICAL`, "
                "26,76%) berisiko lebih tinggi dibanding pembiayaan modal usaha (`VENTURE`, 14,86%)."
            )
        )
    )
    blocks.append(
        FigureBlock(
            image_path=FIGURES_DIR / "fig2_domain_risk_patterns.png",
            md_rel_path="figures/fig2_domain_risk_patterns.png",
            caption="Gambar 2. Tingkat gagal bayar aktual berdasarkan Peringkat Kredit (Loan Grade) dan Tujuan Pinjaman pada data bersih.",
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="3.5 Rekayasa Fitur Rasio Keuangan Deterministik (Zero-Leakage Feature Engineering)",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Untuk memperkaya representasi sinyal kapasitas pembayaran pemohon tanpa menyertakan statistik "
                "agregat lintas baris (*group mean/target encoding*) yang rawan bocor, fungsi `add_engineered_features()` "
                "di `src/data_prep.py` menghitung empat rasio deterministik pada level baris individual:"
            )
        )
    )
    blocks.append(
        BulletListBlock(
            ordered=True,
            items=[
                "`loan_to_income_calc = loan_amnt / person_income`: Mengatasi ketidakakuratan pembulatan dua angka desimal pada kolom asli `loan_percent_income` sehingga rasio beban utang terhadap gaji terukur secara eksak.",
                "`emp_stability_ratio = person_emp_length / max(person_age - 18, 1)`: Mengukur seberapa besar porsi masa usia produktif dewasa pemohon yang dihabiskan dalam ikatan pekerjaan stabil.",
                "`interest_burden_ratio = (loan_amnt * (loan_int_rate / 100)) / person_income`: Menangkap beban pembayaran bunga tahunan kontrak relatif terhadap kapasitas pendapatan kotor pemohon.",
                "`cred_hist_to_age_ratio = cb_person_cred_hist_length / person_age`: Menggambarkan tingkat kematangan rekam jejak kredit dibandingkan usia kronologis pemohon.",
            ],
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="3.6 Strategi Pembagian Data (Stratified 80:20) dan Protokol Validasi Silang (5-Fold Stratified CV)",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                f"Himpunan data bersih berjumlah {clean['rows_clean']:,} baris dibagi menjadi 80% data latih "
                "dan 20% data uji *hold-out* menggunakan `train_test_split(..., stratify=y, random_state=42)`. "
                "Teknik stratifikasi memastikan rasio kelas gagal bayar (**21,87%**) terjaga presisi di setiap "
                "partisi sebagaimana disajikan pada **Tabel 8**. Data uji dikunci sepenuhnya di luar proses "
                "seleksi algoritma, *tuning*, maupun kalibrasi, sedangkan pemilihan arsitektur dijalankan dengan "
                "protokol **5-Fold Stratified Cross-Validation** pada himpunan latih ($N = 25.928$)."
            )
        )
    )
    if split_dist:
        blocks.append(
            TableBlock(
                caption="Tabel 8. Distribusi Pembagian Data Latih dan Data Uji Terstratifikasi 80:20 (random_state = 42)",
                headers=["Partisi Data", "Total Observasi", "Kelas 0 (Lancar)", "Kelas 1 (Gagal Bayar)", "Prevalensi Gagal Bayar"],
                rows=[
                    [
                        "Dataset Bersih (*Clean Total*)",
                        fmt_int(clean["rows_clean"]),
                        fmt_int(split_dist["clean_0"]),
                        fmt_int(split_dist["clean_1"]),
                        f"{fmt_num(split_dist['clean_pct_1'], 2)}%",
                    ],
                    [
                        "Himpunan Latih (*Training 80%*)",
                        fmt_int(split["train"]),
                        fmt_int(split_dist["train_0"]),
                        fmt_int(split_dist["train_1"]),
                        f"{fmt_num(split_dist['train_pct_1'], 2)}%",
                    ],
                    [
                        "**Himpunan Uji (*Hold-Out 20%*)**",
                        f"**{fmt_int(split['test'])}**",
                        f"**{fmt_int(split_dist['test_0'])}**",
                        f"**{fmt_int(split_dist['test_1'])}**",
                        f"**{fmt_num(split_dist['test_pct_1'], 2)}%**",
                    ],
                ],
                col_widths_in=[1.85, 1.15, 1.15, 1.2, 1.05],
            )
        )

    return blocks
