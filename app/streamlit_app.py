"""CekLayak AI — Private Banking & Institutional Credit Risk Intelligence Suite."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import joblib
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    AUTHOR_INFO,
    DEFAULT_ON_FILE_LABELS,
    DEFAULT_USD_TO_IDR,
    FIGURES_DIR,
    HOME_OWNERSHIP_LABELS,
    LOAN_GRADE_LABELS,
    LOAN_INTENT_LABELS,
    METRICS_PATH,
    MODEL_PATH,
    PROCESSED_DIR,
    RAW_FEATURE_COLS,
)
from src.data_prep import add_engineered_features, validate_single_input
from src.explainability import (
    classify_risk_tier,
    explain_single_applicant,
    generate_what_if_recommendations,
    predict_risk_probability,
)

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
LOGO_SVG_PATH = ASSETS_DIR / "ceklayak_logo.svg"
ICON_PNG_PATH = ASSETS_DIR / "ceklayak_icon.png"

st.set_page_config(
    page_title="CekLayak AI | Private Credit Risk Suite",
    page_icon=str(ICON_PNG_PATH) if ICON_PNG_PATH.exists() else None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# Luxury Private Banking Obsidian & Champagne Gold Styling (Zero Emojis)
st.markdown(
    """
<style>
header[data-testid="stHeader"] {
    background-color: rgba(248, 247, 244, 0.92);
    backdrop-filter: blur(8px);
}
.block-container {
    padding-top: 3.6rem !important;
    padding-bottom: 2.2rem;
    max-width: 1440px;
}

/* Obsidian Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0E1015 0%, #151922 100%);
    border-right: 1px solid rgba(200, 162, 83, 0.25);
    color: #F3F4F6;
}
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] .stMarkdown {
    color: #E5E7EB !important;
}
section[data-testid="stSidebar"] hr {
    border-color: rgba(200, 162, 83, 0.22) !important;
}
section[data-testid="stSidebar"] .stButton > button {
    background: rgba(255, 255, 255, 0.04);
    color: #F9FAFB;
    border: 1px solid rgba(200, 162, 83, 0.28);
    border-radius: 8px;
    font-size: 0.83rem;
    font-weight: 500;
    text-align: left;
    transition: all 0.2s ease;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: linear-gradient(90deg, rgba(200, 162, 83, 0.22) 0%, rgba(200, 162, 83, 0.08) 100%);
    border-color: #E5C170;
    color: #FFFFFF;
}
section[data-testid="stSidebar"] input {
    background-color: #1C212D !important;
    color: #F9FAFB !important;
    border: 1px solid rgba(200, 162, 83, 0.3) !important;
    border-radius: 6px !important;
}

/* Luxury Obsidian & Gold Hero Header */
.lux-hero {
    background: linear-gradient(125deg, #111318 0%, #1C2331 58%, #252E40 100%);
    border: 1px solid rgba(200, 162, 83, 0.42);
    border-radius: 12px;
    padding: 1.15rem 1.5rem;
    margin-bottom: 1.1rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.9rem;
    box-shadow: 0 10px 28px rgba(17, 19, 24, 0.14);
}
.lux-eyebrow {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    color: #D9B66C;
    margin-bottom: 0.2rem;
}
.lux-title {
    font-size: 1.25rem;
    font-weight: 700;
    letter-spacing: 0.015em;
    color: #FFFFFF;
    margin: 0;
}
.lux-subtitle {
    font-size: 0.82rem;
    color: #CBD5E1;
    margin-top: 0.22rem;
}
.lux-pills {
    display: flex;
    gap: 0.5rem;
    flex-wrap: wrap;
}
.lux-pill {
    background: rgba(200, 162, 83, 0.12);
    border: 1px solid rgba(200, 162, 83, 0.38);
    color: #F3E5AB;
    padding: 0.32rem 0.72rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    white-space: nowrap;
}

/* Pill Navigation Tabs */
div[data-baseweb="tab-list"] {
    background-color: #EFECE6;
    padding: 0.3rem;
    border-radius: 10px;
    gap: 0.35rem;
    border: 1px solid #E2DDD3;
    margin-bottom: 0.85rem;
}
button[data-baseweb="tab"] {
    border-radius: 7px !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    padding: 0.48rem 1rem !important;
    color: #4B5563 !important;
    border-bottom: none !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    background-color: #FFFFFF !important;
    color: #111318 !important;
    box-shadow: 0 2px 6px rgba(17, 19, 24, 0.08) !important;
    border: 1px solid rgba(200, 162, 83, 0.45) !important;
}
div[data-baseweb="tab-highlight"] {
    display: none !important;
}

/* Luxury Left-Accent KPI Card */
.lux-kpi {
    background: #FFFFFF;
    border: 1px solid #E7E3DA;
    border-left: 4px solid #B68D40;
    border-radius: 10px;
    padding: 0.9rem 1.05rem;
    box-shadow: 0 4px 14px rgba(17, 19, 24, 0.04);
    margin-bottom: 0.85rem;
}
.lux-kpi.accent-success { border-left-color: #047857; }
.lux-kpi.accent-warning { border-left-color: #B45309; }
.lux-kpi.accent-danger  { border-left-color: #991B1B; }
.lux-kpi-label {
    font-size: 0.69rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #6B7280;
    margin-bottom: 0.25rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.lux-kpi-val {
    font-size: clamp(1.12rem, 1.35vw, 1.42rem);
    font-weight: 700;
    color: #111318;
    font-variant-numeric: tabular-nums;
    line-height: 1.2;
    white-space: nowrap;
}
.lux-kpi-sub {
    font-size: 0.74rem;
    color: #4B5563;
    margin-top: 0.25rem;
}

/* Luxury Section Header */
.lux-sec-hdr {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: #FFFFFF;
    border: 1px solid #E7E3DA;
    border-bottom: 2px solid #C8A253;
    border-radius: 8px;
    padding: 0.55rem 0.95rem;
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #111318;
    margin-bottom: 0.7rem;
    margin-top: 0.2rem;
    box-shadow: 0 2px 6px rgba(17, 19, 24, 0.03);
}

/* Luxury Decision Card */
.lux-decision {
    background: #FFFFFF;
    border: 1px solid #E7E3DA;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    box-shadow: 0 4px 16px rgba(17, 19, 24, 0.05);
    margin-bottom: 0.9rem;
}
.lux-decision.success { background: linear-gradient(135deg, #FFFFFF 0%, #ECFDF5 100%); border-color: #A7F3D0; }
.lux-decision.warning { background: linear-gradient(135deg, #FFFFFF 0%, #FFFBEB 100%); border-color: #FDE68A; }
.lux-decision.danger  { background: linear-gradient(135deg, #FFFFFF 0%, #FEF2F2 100%); border-color: #FECACA; }
.lux-badge {
    display: inline-block;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    margin-bottom: 0.4rem;
}
.lux-badge.success { background: #047857; color: #FFFFFF; }
.lux-badge.warning { background: #B45309; color: #FFFFFF; }
.lux-badge.danger  { background: #991B1B; color: #FFFFFF; }

/* Dossier Strip */
.dossier-strip {
    background: #FFFFFF;
    border: 1px solid #E7E3DA;
    border-radius: 8px;
    padding: 0.65rem 1rem;
    margin-bottom: 0.85rem;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.75rem;
    font-size: 0.78rem;
    color: #374151;
}

/* Factor Ledger Rows */
.lux-factor {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #FFFFFF;
    border: 1px solid #EFECE6;
    border-radius: 6px;
    padding: 0.48rem 0.75rem;
    margin-bottom: 0.35rem;
    font-size: 0.82rem;
}
.lux-up   { color: #991B1B; font-weight: 700; font-variant-numeric: tabular-nums; }
.lux-down { color: #047857; font-weight: 700; font-variant-numeric: tabular-nums; }

/* Luxury Footer */
.exec-footer {
    margin-top: 2rem;
    padding: 0.95rem 1.25rem;
    background: #111318;
    border: 1px solid rgba(200, 162, 83, 0.38);
    border-radius: 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    font-size: 0.79rem;
    color: #E5E7EB;
}
.exec-footer strong {
    color: #F3E5AB;
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model_bundle() -> Dict[str, Any]:
    if not MODEL_PATH.exists():
        st.error(
            f"Model belum ditemukan di `{MODEL_PATH}`. Jalankan `python -m src.train_pipeline` terlebih dahulu."
        )
        st.stop()
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics_json() -> Dict[str, Any]:
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def load_logo_svg() -> str:
    if LOGO_SVG_PATH.exists():
        return LOGO_SVG_PATH.read_text(encoding="utf-8")
    return ""


def format_idr(amount_usd: float, rate: float) -> str:
    idr_val = round(amount_usd * rate)
    return f"Rp {idr_val:,.0f}".replace(",", ".")


def format_idr_compact(amount_usd: float, rate: float) -> str:
    idr_val = amount_usd * rate
    if idr_val >= 1_000_000_000:
        return f"Rp {idr_val / 1_000_000_000:.2f} M".replace(".", ",")
    if idr_val >= 1_000_000:
        return f"Rp {idr_val / 1_000_000:.1f} Jt".replace(".", ",")
    return f"Rp {round(idr_val):,}".replace(",", ".")


def format_currency(amount_usd: float, use_idr: bool, rate: float) -> str:
    if use_idr:
        return f"{format_idr(amount_usd, rate)} (${amount_usd:,.0f})"
    return f"${amount_usd:,.0f} ({format_idr(amount_usd, rate)})"


def render_lux_kpi(label: str, value: str, subtitle: str, accent: str = "") -> str:
    accent_cls = f"accent-{accent}" if accent else ""
    return (
        f'<div class="lux-kpi {accent_cls}">'
        f'<div class="lux-kpi-label">{label}</div>'
        f'<div class="lux-kpi-val">{value}</div>'
        f'<div class="lux-kpi-sub">{subtitle}</div>'
        f"</div>"
    )


def plot_luxury_arc_gauge(prob: float, threshold: float, tier_label: str) -> plt.Figure:
    """Create a Private Banking semi-circular arc risk gauge."""
    low_cut = max(0.15, round(threshold * 0.65, 2))
    fig, ax = plt.subplots(figsize=(6.2, 2.75), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    # Outer semi-circular background tracks (180 deg -> 0 deg clockwise)
    def pct_to_angles(p_start: float, p_end: float) -> tuple[float, float]:
        theta1 = 180.0 - p_end * 180.0
        theta2 = 180.0 - p_start * 180.0
        return theta1, theta2

    zones = [
        (0.0, low_cut, "#D1FAE5"),
        (low_cut, threshold, "#FEF3C7"),
        (threshold, 1.0, "#FEE2E2"),
    ]
    for p0, p1, col in zones:
        t1, t2 = pct_to_angles(p0, p1)
        wedge = patches.Wedge((0, 0), 1.0, t1, t2, width=0.22, facecolor=col, edgecolor="#FFFFFF", linewidth=1.5)
        ax.add_patch(wedge)

    # Active risk arc
    active_col = "#047857" if prob < low_cut else "#B45309" if prob < threshold else "#991B1B"
    if prob > 0.005:
        t1, t2 = pct_to_angles(0.0, min(prob, 1.0))
        active_wedge = patches.Wedge((0, 0), 0.96, t1, t2, width=0.14, facecolor=active_col, edgecolor="none")
        ax.add_patch(active_wedge)

    # Threshold marker tick
    thr_rad = np.deg2rad(180.0 - threshold * 180.0)
    ax.plot([0.74 * np.cos(thr_rad), 1.05 * np.cos(thr_rad)], [0.74 * np.sin(thr_rad), 1.05 * np.sin(thr_rad)], color="#111318", linewidth=2.2, linestyle="--")
    ax.text(
        1.14 * np.cos(thr_rad),
        1.12 * np.sin(thr_rad),
        f"Batas {threshold*100:.0f}%",
        ha="center",
        va="center",
        fontsize=8,
        fontweight="bold",
        color="#111318",
    )

    # Center typography
    ax.text(0, 0.34, f"{prob * 100:.1f}%", ha="center", va="center", fontsize=23, fontweight="bold", color="#111318")
    ax.text(0, 0.14, f"{tier_label}", ha="center", va="center", fontsize=8.5, fontweight="bold", color=active_col)
    ax.text(-0.9, -0.08, "0%", ha="center", va="center", fontsize=8, color="#6B7280")
    ax.text(0.9, -0.08, "100%", ha="center", va="center", fontsize=8, color="#6B7280")

    ax.set_xlim(-1.32, 1.32)
    ax.set_ylim(-0.16, 1.22)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.tight_layout(pad=0.1)
    return fig


PRESET_PROFILES = {
    "Risiko Rendah (Karyawan Tetap)": {
        "person_age": 34,
        "person_income_usd": 85000.0,
        "person_home_ownership": "MORTGAGE",
        "person_emp_length": 8.0,
        "loan_intent": "HOMEIMPROVEMENT",
        "loan_grade": "A",
        "loan_amnt_usd": 8000.0,
        "loan_int_rate": 7.49,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 9,
    },
    "Perbatasan / Borderline (UMKM)": {
        "person_age": 26,
        "person_income_usd": 188000.0,
        "person_home_ownership": "MORTGAGE",
        "person_emp_length": 10.0,
        "loan_intent": "VENTURE",
        "loan_grade": "E",
        "loan_amnt_usd": 20000.0,
        "loan_int_rate": 17.74,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 2,
    },
    "Risiko Tinggi (Beban Utang Berat)": {
        "person_age": 26,
        "person_income_usd": 30000.0,
        "person_home_ownership": "RENT",
        "person_emp_length": 2.0,
        "loan_intent": "MEDICAL",
        "loan_grade": "C",
        "loan_amnt_usd": 9500.0,
        "loan_int_rate": 14.0,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 3,
    },
}


def init_session_defaults() -> None:
    if "profile_state" not in st.session_state:
        st.session_state["profile_state"] = PRESET_PROFILES["Perbatasan / Borderline (UMKM)"].copy()
    if "preset_rev" not in st.session_state:
        st.session_state["preset_rev"] = 0


def main() -> None:
    init_session_defaults()
    bundle = load_model_bundle()
    metrics = load_metrics_json()
    logo_svg = load_logo_svg()
    default_thr = float(bundle.get("optimal_f1_threshold", 0.65))

    # =========================================================================
    # OBSIDIAN SIDEBAR CONTROLS
    # =========================================================================
    with st.sidebar:
        st.markdown(
            f"""
            <div style="display:flex; align-items:center; gap:0.7rem; padding-bottom:0.25rem;">
                <div style="width:38px; height:38px; flex-shrink:0;">{logo_svg}</div>
                <div>
                    <div style="font-size:1.08rem; font-weight:700; color:#F3E5AB; letter-spacing:0.04em; line-height:1.15;">CEKLAYAK AI</div>
                    <div style="font-size:0.7rem; color:#9CA3AF; letter-spacing:0.03em;">Private Credit Risk Suite</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()

        st.markdown("**KONFIGURASI MATA UANG**")
        currency_choice = st.radio(
            "Satuan Input & Tampilan",
            options=["Rupiah (IDR) - Default", "US Dollar (USD)"],
            index=0,
            help="Dataset asli berskala USD. Mode Rupiah mengonversi input secara otomatis ke skala model.",
        )
        use_idr = currency_choice.startswith("Rupiah")
        usd_to_idr = float(
            st.number_input(
                "Kurs Referensi (IDR / 1 USD)",
                min_value=10000,
                max_value=25000,
                value=DEFAULT_USD_TO_IDR,
                step=250,
            )
        )

        st.divider()
        st.markdown("**PROFIL SIMULASI CEPAT**")
        for preset_name, preset_vals in PRESET_PROFILES.items():
            if st.button(preset_name, use_container_width=True):
                st.session_state["profile_state"] = preset_vals.copy()
                st.session_state["preset_rev"] += 1
                st.rerun()

        st.divider()
        st.markdown("**KEBIJAKAN AMBANG RISIKO**")
        active_threshold = st.slider(
            "Batas Toleransi Gagal Bayar",
            min_value=0.15,
            max_value=0.75,
            value=round(default_thr, 2),
            step=0.05,
            help="Pengajuan dengan probabilitas gagal bayar >= batas ini diklasifikasikan sebagai Risiko Tinggi.",
        )

    # =========================================================================
    # LUXURY HERO HEADER BAR
    # =========================================================================
    st.markdown(
        f"""
        <div class="lux-hero">
            <div style="display:flex; align-items:center; gap:1rem;">
                <div style="width:46px; height:46px; flex-shrink:0;">{logo_svg}</div>
                <div>
                    <div class="lux-eyebrow">Institutional Credit Underwriting &amp; Risk Intelligence</div>
                    <div class="lux-title">CEKLAYAK AI &mdash; PRIVATE CREDIT RISK SUITE</div>
                    <div class="lux-subtitle">Sistem Penilaian Kelayakan Pinjaman Terkalibrasi, Explainable AI, &amp; Simulasi Plafon Otomatis</div>
                </div>
            </div>
            <div class="lux-pills">
                <span class="lux-pill">MATA UANG: {'IDR (KURS ' + f'{int(usd_to_idr):,}'.replace(',', '.') + ')' if use_idr else 'USD'}</span>
                <span class="lux-pill">AMBANG RISIKO: {active_threshold*100:.0f}%</span>
                <span class="lux-pill">BENCHMARK AUC: {metrics.get('test_metrics_optimal_f1', {}).get('roc_auc', 0.9479):.4f}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Simulasi Underwriting Individu",
            "Analitik Portofolio & Batch CSV",
            "Tata Kelola & Performa Model",
            "Tentang Aplikasi",
        ]
    )

    # =========================================================================
    # TAB 1: INDIVIDUAL UNDERWRITING WORKSPACE
    # =========================================================================
    with tab1:
        p = st.session_state["profile_state"]
        rev = st.session_state["preset_rev"]
        kpi_placeholder = st.container()
        col_form, col_dash = st.columns([0.95, 1.35], gap="large")

        with col_form:
            st.markdown('<div class="lux-sec-hdr"><span>Parameter Profil Pemohon &amp; Struktur Kredit</span></div>', unsafe_allow_html=True)

            c1, c2 = st.columns(2)
            person_age = c1.number_input(
                "Usia Pemohon (Tahun)",
                min_value=18,
                max_value=95,
                value=int(p["person_age"]),
                key=f"age_{rev}",
                help="Usia pemohon saat pengajuan kredit (minimal 18 tahun).",
            )
            person_emp_length = c2.number_input(
                "Lama Bekerja (Tahun)",
                min_value=0.0,
                max_value=50.0,
                value=float(p["person_emp_length"]),
                step=0.5,
                key=f"emp_{rev}",
                help="Durasi masa kerja pada pekerjaan atau usaha saat ini.",
            )

            if use_idr:
                monthly_idr_default = round((p["person_income_usd"] / 12.0) * usd_to_idr / 100_000) * 100_000
                monthly_idr = st.number_input(
                    "Penghasilan Bersih per Bulan (Rp)",
                    min_value=1_000_000,
                    max_value=1_000_000_000,
                    value=int(max(1_000_000, monthly_idr_default)),
                    step=500_000,
                    key=f"inc_idr_{rev}",
                    help="Penghasilan rutin bulanan. Sistem otomatis menghitung pendapatan tahunan dan ekuivalen USD.",
                )
                annual_idr = monthly_idr * 12.0
                person_income_usd = annual_idr / usd_to_idr
                st.caption(
                    f"Ekuivalen Tahunan: Rp {annual_idr:,.0f} / tahun (${person_income_usd:,.0f} USD)".replace(
                        ",", "."
                    )
                )

                loan_idr_default = round(p["loan_amnt_usd"] * usd_to_idr / 500_000) * 500_000
                loan_idr = st.number_input(
                    "Plafon Pinjaman Diajukan (Rp)",
                    min_value=1_000_000,
                    max_value=1_500_000_000,
                    value=int(max(1_000_000, loan_idr_default)),
                    step=1_000_000,
                    key=f"loan_idr_{rev}",
                    help="Total pokok pinjaman yang diajukan.",
                )
                loan_amnt_usd = loan_idr / usd_to_idr
                st.caption(f"Ekuivalen Skala Model: ${loan_amnt_usd:,.0f} USD")
            else:
                person_income_usd = float(
                    st.number_input(
                        "Pendapatan Tahunan (USD)",
                        min_value=1000.0,
                        max_value=1_000_000.0,
                        value=float(p["person_income_usd"]),
                        step=1000.0,
                        key=f"inc_usd_{rev}",
                    )
                )
                loan_amnt_usd = float(
                    st.number_input(
                        "Plafon Pinjaman (USD)",
                        min_value=500.0,
                        max_value=100_000.0,
                        value=float(p["loan_amnt_usd"]),
                        step=500.0,
                        key=f"loan_usd_{rev}",
                    )
                )
                st.caption(
                    f"Ekuivalen Rupiah: Pendapatan {format_idr(person_income_usd, usd_to_idr)}/tahun | Pinjaman {format_idr(loan_amnt_usd, usd_to_idr)}"
                )

            c3, c4 = st.columns(2)
            home_keys = list(HOME_OWNERSHIP_LABELS.keys())
            person_home_ownership = c3.selectbox(
                "Status Kepemilikan Rumah",
                options=home_keys,
                index=home_keys.index(p["person_home_ownership"]),
                format_func=lambda k: HOME_OWNERSHIP_LABELS[k],
                key=f"home_{rev}",
            )
            intent_keys = list(LOAN_INTENT_LABELS.keys())
            loan_intent = c4.selectbox(
                "Tujuan Penggunaan Pinjaman",
                options=intent_keys,
                index=intent_keys.index(p["loan_intent"]),
                format_func=lambda k: LOAN_INTENT_LABELS[k],
                key=f"intent_{rev}",
            )

            c5, c6 = st.columns(2)
            grade_keys = list(LOAN_GRADE_LABELS.keys())
            loan_grade = c5.selectbox(
                "Peringkat Kredit Awal (Loan Grade)",
                options=grade_keys,
                index=grade_keys.index(p["loan_grade"]),
                format_func=lambda k: LOAN_GRADE_LABELS[k],
                key=f"grade_{rev}",
            )
            loan_int_rate = c6.slider(
                "Suku Bunga Tahunan (%)",
                min_value=5.0,
                max_value=24.0,
                value=float(p["loan_int_rate"]),
                step=0.25,
                key=f"rate_{rev}",
            )

            c7, c8 = st.columns(2)
            default_keys = list(DEFAULT_ON_FILE_LABELS.keys())
            cb_default = c7.selectbox(
                "Catatan Gagal Bayar Biro Kredit",
                options=default_keys,
                index=default_keys.index(p["cb_person_default_on_file"]),
                format_func=lambda k: DEFAULT_ON_FILE_LABELS[k],
                key=f"def_{rev}",
            )
            cb_cred_hist = c8.number_input(
                "Panjang Riwayat Kredit (Tahun)",
                min_value=0,
                max_value=40,
                value=int(p["cb_person_cred_hist_length"]),
                key=f"hist_{rev}",
            )

        loan_pct_income = round(loan_amnt_usd / max(person_income_usd, 1.0), 4)
        annual_interest_usd = loan_amnt_usd * (loan_int_rate / 100.0)
        payload = {
            "person_age": person_age,
            "person_income": person_income_usd,
            "person_home_ownership": person_home_ownership,
            "person_emp_length": person_emp_length,
            "loan_intent": loan_intent,
            "loan_grade": loan_grade,
            "loan_amnt": loan_amnt_usd,
            "loan_int_rate": loan_int_rate,
            "loan_percent_income": loan_pct_income,
            "cb_person_default_on_file": cb_default,
            "cb_person_cred_hist_length": cb_cred_hist,
        }
        df_applicant = validate_single_input(payload)
        prob_default = float(predict_risk_probability(bundle, df_applicant)[0])
        tier_info = classify_risk_tier(prob_default, active_threshold)
        accent = tier_info["badge_color"]

        with kpi_placeholder:
            k1, k2, k3, k4 = st.columns(4)
            k1.markdown(
                render_lux_kpi(
                    "Risiko Gagal Bayar",
                    f"{prob_default * 100:.1f}%",
                    f"Batas Toleransi: {active_threshold * 100:.0f}%",
                    accent=accent,
                ),
                unsafe_allow_html=True,
            )
            ratio_accent = "success" if loan_pct_income <= 0.25 else "warning" if loan_pct_income <= 0.35 else "danger"
            k2.markdown(
                render_lux_kpi(
                    "Rasio Pinjaman / Gaji",
                    f"{loan_pct_income * 100:.1f}%",
                    "Ambang Sehat: <= 30,0%",
                    accent=ratio_accent,
                ),
                unsafe_allow_html=True,
            )
            k3.markdown(
                render_lux_kpi(
                    "Beban Bunga / Tahun",
                    format_idr_compact(annual_interest_usd, usd_to_idr) if use_idr else f"${annual_interest_usd:,.0f}",
                    f"{format_idr(annual_interest_usd, usd_to_idr)} ({loan_int_rate:.2f}%/thn)" if use_idr else f"Suku Bunga: {loan_int_rate:.2f}% / thn",
                    accent="",
                ),
                unsafe_allow_html=True,
            )
            k4.markdown(
                render_lux_kpi(
                    "Keputusan Underwriting",
                    tier_info["tier"],
                    tier_info["status"],
                    accent=accent,
                ),
                unsafe_allow_html=True,
            )

        with col_dash:
            # Executive Decision Card
            st.markdown(
                f"""
                <div class="lux-decision {accent}">
                    <span class="lux-badge {accent}">{tier_info['tier']}</span>
                    <div style="font-size:1.18rem; font-weight:700; color:#111318;">
                        Rekomendasi Keputusan: {tier_info['status']}
                    </div>
                    <div style="font-size:0.84rem; color:#374151; margin-top:0.25rem;">
                        {tier_info['summary']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Dossier Summary Strip
            plafon_disp = format_idr_compact(loan_amnt_usd, usd_to_idr) if use_idr else f"${loan_amnt_usd:,.0f}"
            income_disp = format_idr_compact(person_income_usd / 12.0, usd_to_idr) + "/bln" if use_idr else f"${person_income_usd:,.0f}/thn"
            st.markdown(
                f"""
                <div class="dossier-strip">
                    <span><strong>Usia:</strong> {person_age} Thn</span>
                    <span><strong>Masa Kerja:</strong> {person_emp_length:.1f} Thn</span>
                    <span><strong>Penghasilan:</strong> {income_disp}</span>
                    <span><strong>Plafon:</strong> {plafon_disp}</span>
                    <span><strong>Grade / Bunga:</strong> {loan_grade} ({loan_int_rate:.2f}%)</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Semi-Circular Luxury Arc Gauge
            st.markdown(
                '<div class="lux-sec-hdr"><span>Indikator Skor Risiko Kredit (Credit Risk Gauge)</span><span>Skala 0% - 100%</span></div>',
                unsafe_allow_html=True,
            )
            gauge_fig = plot_luxury_arc_gauge(prob_default, active_threshold, tier_info["tier"])
            st.pyplot(gauge_fig, use_container_width=True)
            plt.close(gauge_fig)

            # Feature Attribution Chart + Ledger
            st.markdown(
                '<div class="lux-sec-hdr"><span>Analisis Faktor Penentu Risiko (Explainable AI)</span><span>SHAP Attribution</span></div>',
                unsafe_allow_html=True,
            )
            explanations = explain_single_applicant(bundle, df_applicant, top_k=6)
            exp_df = pd.DataFrame(explanations)

            fig, ax = plt.subplots(figsize=(6.8, 2.8), dpi=150)
            fig.patch.set_facecolor("#FFFFFF")
            ax.set_facecolor("#FFFFFF")
            exp_plot = exp_df.sort_values("impact", ascending=True)
            colors = ["#991B1B" if v > 0 else "#047857" for v in exp_plot["impact"]]
            bars = ax.barh(exp_plot["label"], exp_plot["impact"], color=colors, height=0.56)
            ax.axvline(0, color="#9CA3AF", linewidth=1.0)
            for bar, val in zip(bars, exp_plot["impact"]):
                offset = 0.02 if val >= 0 else -0.02
                ha = "left" if val >= 0 else "right"
                ax.text(
                    val + offset,
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:+.3f}",
                    va="center",
                    ha=ha,
                    fontsize=8,
                    fontweight="bold",
                    color="#111318",
                )
            ax.set_title("Kontribusi Fitur (+) Menaikkan Risiko | (-) Menurunkan Risiko", fontsize=9.2, fontweight="bold", color="#111318")
            ax.tick_params(axis="both", labelsize=8, colors="#374151")
            for spine in ["top", "right"]:
                ax.spines[spine].set_visible(False)
            ax.spines["left"].set_color("#E5E7EB")
            ax.spines["bottom"].set_color("#E5E7EB")
            xlim_pad = max(0.3, float(np.max(np.abs(exp_plot["impact"])) * 1.28))
            ax.set_xlim(-xlim_pad, xlim_pad)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            rows_html = ""
            for item in explanations[:5]:
                cls_dir = "lux-up" if item["impact"] > 0 else "lux-down"
                rows_html += (
                    f'<div class="lux-factor">'
                    f'<span><strong>{item["label"]}</strong> &middot; nilai: {item["value"]}</span>'
                    f'<span class="{cls_dir}">{item["direction"]} ({item["impact"]:+.3f})</span>'
                    f"</div>"
                )
            st.markdown(rows_html, unsafe_allow_html=True)

            # What-If Simulation Panel
            st.markdown(
                '<div class="lux-sec-hdr"><span>Simulator Rekomendasi Plafon (What-If Analysis)</span><span>Optimasi Kelayakan</span></div>',
                unsafe_allow_html=True,
            )
            recs = generate_what_if_recommendations(bundle, df_applicant, active_threshold)
            if prob_default < active_threshold:
                st.info(
                    "Profil pengajuan saat ini telah memenuhi batas toleransi risiko institusi. Tidak diperlukan penyesuaian plafon."
                )
            elif recs:
                rec_rows = [
                    {
                        "Skenario Penyesuaian": r["scenario"],
                        "Plafon Baru": format_currency(r["new_loan_amnt_usd"], use_idr, usd_to_idr),
                        "Risiko Baru": f"{r['new_prob']*100:.1f}%",
                        "Penurunan Risiko": f"{r['delta_prob']*100:+.1f}%",
                        "Status Kelayakan": "MEMENUHI BATAS" if r["meets_threshold"] else "MENURUNKAN RISIKO",
                    }
                    for r in recs
                ]
                st.dataframe(pd.DataFrame(rec_rows), use_container_width=True, hide_index=True)
            else:
                st.warning(
                    "Penurunan plafon pinjaman saja belum cukup menurunkan risiko di bawah batas toleransi karena bobot faktor riwayat kredit atau tingkat bunga."
                )

    # =========================================================================
    # TAB 2: PORTFOLIO ANALYTICS & BATCH CSV SCORING
    # =========================================================================
    with tab2:
        st.markdown('<div class="lux-sec-hdr"><span>Penilaian Portofolio Massal (Batch Underwriting CSV)</span><span>Skoring Kolektif</span></div>', unsafe_allow_html=True)
        sample_df = pd.DataFrame(
            [
                {
                    "person_age": v["person_age"],
                    "person_income": v["person_income_usd"],
                    "person_home_ownership": v["person_home_ownership"],
                    "person_emp_length": v["person_emp_length"],
                    "loan_intent": v["loan_intent"],
                    "loan_grade": v["loan_grade"],
                    "loan_amnt": v["loan_amnt_usd"],
                    "loan_int_rate": v["loan_int_rate"],
                    "loan_percent_income": round(v["loan_amnt_usd"] / v["person_income_usd"], 2),
                    "cb_person_default_on_file": v["cb_person_default_on_file"],
                    "cb_person_cred_hist_length": v["cb_person_cred_hist_length"],
                }
                for v in PRESET_PROFILES.values()
            ]
        )

        c_dl, c_demo = st.columns([1, 1.5])
        c_dl.download_button(
            "Unduh Template CSV Pengajuan",
            data=sample_df.to_csv(index=False).encode("utf-8"),
            file_name="template_pengajuan_kredit.csv",
            mime="text/csv",
        )
        use_sample_batch = c_demo.checkbox(
            "Gunakan dataset sampel portofolio (25 pengajuan uji bersih)", value=True
        )

        uploaded = st.file_uploader("Unggah file CSV daftar pengajuan kredit (skala USD sesuai skema)", type=["csv"])
        df_batch = None
        if uploaded is not None:
            df_batch = pd.read_csv(uploaded)
        elif use_sample_batch:
            cleaned_csv = PROCESSED_DIR / "credit_risk_cleaned.csv"
            if cleaned_csv.exists():
                df_batch = pd.read_csv(cleaned_csv).drop(columns=["loan_status"], errors="ignore").head(25)
            else:
                df_batch = sample_df

        if df_batch is not None:
            missing_req = [c for c in RAW_FEATURE_COLS if c not in df_batch.columns]
            if missing_req:
                st.error(f"Kolom wajib berikut tidak ditemukan pada file CSV: {missing_req}")
            else:
                df_ready = add_engineered_features(df_batch)
                probs = predict_risk_probability(bundle, df_ready)
                decisions = [classify_risk_tier(float(pr), active_threshold) for pr in probs]

                df_out = df_batch.copy()
                df_out["prob_gagal_bayar_pct"] = (probs * 100).round(2)
                df_out["tingkat_risiko"] = [d["tier"] for d in decisions]
                df_out["rekomendasi_keputusan"] = [d["status"] for d in decisions]

                n_total = len(df_out)
                n_low = int((df_out["tingkat_risiko"] == "RISIKO RENDAH").sum())
                n_med = int((df_out["tingkat_risiko"] == "RISIKO SEDANG").sum())
                n_high = int((df_out["tingkat_risiko"] == "RISIKO TINGGI").sum())
                total_exp_usd = float(df_out["loan_amnt"].sum())
                high_exp_usd = float(df_out.loc[df_out["tingkat_risiko"] == "RISIKO TINGGI", "loan_amnt"].sum())

                b1, b2, b3, b4 = st.columns(4)
                b1.markdown(
                    render_lux_kpi("Total Pengajuan", f"{n_total}", f"Eksposur: {format_idr_compact(total_exp_usd, usd_to_idr) if use_idr else f'${total_exp_usd:,.0f}'}"),
                    unsafe_allow_html=True,
                )
                b2.markdown(
                    render_lux_kpi("Layak Disetujui", f"{n_low}", f"{n_low/max(n_total,1)*100:.1f}% dari portofolio", accent="success"),
                    unsafe_allow_html=True,
                )
                b3.markdown(
                    render_lux_kpi("Tinjauan Manual", f"{n_med}", f"{n_med/max(n_total,1)*100:.1f}% dari portofolio", accent="warning"),
                    unsafe_allow_html=True,
                )
                b4.markdown(
                    render_lux_kpi("Risiko Tinggi (Ditahan)", f"{n_high}", f"Ditahan: {format_idr_compact(high_exp_usd, usd_to_idr) if use_idr else f'${high_exp_usd:,.0f}'}", accent="danger"),
                    unsafe_allow_html=True,
                )

                ch1, ch2 = st.columns(2, gap="medium")
                with ch1:
                    st.markdown('<div class="lux-sec-hdr"><span>Komposisi Tingkat Risiko Portofolio</span><span>Distribusi</span></div>', unsafe_allow_html=True)
                    fig_c1, ax_c1 = plt.subplots(figsize=(5.5, 2.8), dpi=150)
                    fig_c1.patch.set_facecolor("#FFFFFF")
                    ax_c1.set_facecolor("#FFFFFF")
                    tier_vals = [n_low, n_med, n_high]
                    bars = ax_c1.bar(["Rendah", "Sedang", "Tinggi"], tier_vals, color=["#047857", "#B45309", "#991B1B"], width=0.5)
                    for bar, v in zip(bars, tier_vals):
                        ax_c1.text(bar.get_x() + bar.get_width() / 2, v + 0.3, str(v), ha="center", fontweight="bold", fontsize=9, color="#111318")
                    ax_c1.set_ylim(0, max(tier_vals + [1]) * 1.22)
                    for sp in ["top", "right"]:
                        ax_c1.spines[sp].set_visible(False)
                    ax_c1.spines["left"].set_color("#E5E7EB")
                    ax_c1.spines["bottom"].set_color("#E5E7EB")
                    plt.tight_layout()
                    st.pyplot(fig_c1, use_container_width=True)
                    plt.close(fig_c1)

                with ch2:
                    st.markdown('<div class="lux-sec-hdr"><span>Rata-rata Risiko (%) per Tujuan Pinjaman</span><span>Segmentasi</span></div>', unsafe_allow_html=True)
                    fig_c2, ax_c2 = plt.subplots(figsize=(5.5, 2.8), dpi=150)
                    fig_c2.patch.set_facecolor("#FFFFFF")
                    ax_c2.set_facecolor("#FFFFFF")
                    intent_avg = df_out.groupby("loan_intent")["prob_gagal_bayar_pct"].mean().sort_values(ascending=True)
                    bars2 = ax_c2.barh(intent_avg.index, intent_avg.values, color="#B68D40", height=0.56)
                    for bar, v in zip(bars2, intent_avg.values):
                        ax_c2.text(v + 1.0, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8, fontweight="bold", color="#111318")
                    ax_c2.set_xlim(0, max(float(intent_avg.max()), 10.0) * 1.2)
                    ax_c2.tick_params(axis="both", labelsize=8)
                    for sp in ["top", "right"]:
                        ax_c2.spines[sp].set_visible(False)
                    ax_c2.spines["left"].set_color("#E5E7EB")
                    ax_c2.spines["bottom"].set_color("#E5E7EB")
                    plt.tight_layout()
                    st.pyplot(fig_c2, use_container_width=True)
                    plt.close(fig_c2)

                st.markdown('<div class="lux-sec-hdr"><span>Rincian Data Pengajuan &amp; Keputusan AI</span><span>Filter &amp; Ekspor</span></div>', unsafe_allow_html=True)
                tb1, tb2, tb3 = st.columns([1.05, 1.35, 0.8], vertical_alignment="bottom")
                with tb1:
                    filter_tier = st.selectbox(
                        "Filter Kategori Risiko",
                        options=["Semua", "RISIKO RENDAH", "RISIKO SEDANG", "RISIKO TINGGI"],
                    )
                df_view = df_out if filter_tier == "Semua" else df_out[df_out["tingkat_risiko"] == filter_tier]
                with tb2:
                    st.markdown(
                        f'<div style="background:#FFFFFF; border:1px solid #E7E3DA; border-radius:8px; padding:0.56rem 0.9rem; font-size:0.83rem; color:#374151; margin-bottom:1rem;">Menampilkan <strong>{len(df_view)}</strong> dari <strong>{len(df_out)}</strong> pengajuan ({filter_tier})</div>',
                        unsafe_allow_html=True,
                    )
                with tb3:
                    st.download_button(
                        "Ekspor Hasil CSV",
                        data=df_out.to_csv(index=False).encode("utf-8"),
                        file_name="hasil_penilaian_risiko_kredit.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                st.dataframe(df_view, use_container_width=True, hide_index=True)

    # =========================================================================
    # TAB 3: MODEL GOVERNANCE & BENCHMARK TRANSPARENCY
    # =========================================================================
    with tab3:
        if metrics:
            sel = metrics.get("selected_model", {})
            test_m = metrics.get("test_metrics_optimal_f1", {})
            biz = metrics.get("business_impact", {})
            abl = metrics.get("ablation_study", {}).get("test_metrics_at_050", {})

            g1, g2, g3, g4 = st.columns(4)
            g1.markdown(
                render_lux_kpi("Algoritma Champion", str(sel.get("name", "LightGBM")), f"CV ROC-AUC: {sel.get('best_cv_roc_auc', 0):.4f}"),
                unsafe_allow_html=True,
            )
            g2.markdown(
                render_lux_kpi("Diskriminasi Data Uji", f"AUC {test_m.get('roc_auc', 0):.4f}", f"PR-AUC: {test_m.get('pr_auc', 0):.4f}", accent="success"),
                unsafe_allow_html=True,
            )
            g3.markdown(
                render_lux_kpi("Akurasi & F1 Uji", f"{test_m.get('accuracy', 0)*100:.2f}%", f"F1-Score: {test_m.get('f1', 0)*100:.2f}% | Brier: {test_m.get('brier_score', 0):.4f}"),
                unsafe_allow_html=True,
            )
            g4.markdown(
                render_lux_kpi("Efisiensi Biaya Risiko", f"-{biz.get('cost_reduction_vs_approve_all_pct', 0):.1f}%", f"Ablasi Pre-Underwriting AUC: {abl.get('roc_auc', 0):.4f}", accent="success"),
                unsafe_allow_html=True,
            )

            st.markdown('<div class="lux-sec-hdr"><span>Benchmark 6 Algoritma (5-Fold Stratified Cross-Validation di Kaggle Cloud)</span><span>Validasi Silang</span></div>', unsafe_allow_html=True)
            cv_table = pd.DataFrame(metrics.get("cv_benchmark", []))
            if not cv_table.empty:
                st.dataframe(cv_table, use_container_width=True, hide_index=True)

            v1, v2 = st.columns(2, gap="medium")
            with v1:
                f3 = FIGURES_DIR / "fig3_cv_model_benchmark.png"
                if f3.exists():
                    st.image(str(f3), caption="Perbandingan 5-Fold CV ROC-AUC dan PR-AUC", use_container_width=True)
                f6 = FIGURES_DIR / "fig6_feature_importance.png"
                if f6.exists():
                    st.image(str(f6), caption="12 Fitur Paling Dominan (Global SHAP)", use_container_width=True)
            with v2:
                f4 = FIGURES_DIR / "fig4_test_diagnostics.png"
                if f4.exists():
                    st.image(str(f4), caption="Kurva ROC, PR, Kalibrasi Isotonik, dan Confusion Matrix", use_container_width=True)
                f7 = FIGURES_DIR / "fig7_shap_beeswarm.png"
                if f7.exists():
                    st.image(str(f7), caption="SHAP Beeswarm Plot", use_container_width=True)

        st.info(
            "Tata Kelola AI (Human-in-the-Loop): CekLayak AI dirancang sebagai sistem pendukung keputusan (Decision Support System). Keputusan final penyaluran kredit tetap memerlukan verifikasi dokumen identitas, legalitas agunan, dan pertimbangan analis kredit manusia."
        )

    # =========================================================================
    # TAB 4: ABOUT APPLICATION & ACADEMIC METADATA
    # =========================================================================
    with tab4:
        st.markdown(
            '<div class="lux-sec-hdr"><span>Tentang CekLayak AI &amp; Arsitektur Solusi</span><span>Informasi Sistem</span></div>',
            unsafe_allow_html=True,
        )

        a1, a2 = st.columns([1.35, 1.0], gap="large")
        with a1:
            st.markdown(
                """
                <div class="lux-decision" style="margin-bottom:0.9rem;">
                    <span class="lux-badge" style="background:#111318; color:#F3E5AB;">GAMBARAN APLIKASI</span>
                    <div style="font-size:1.12rem; font-weight:700; color:#111318; margin-bottom:0.45rem;">
                        CekLayak AI &mdash; Private Credit Risk &amp; Underwriting Suite
                    </div>
                    <p style="font-size:0.86rem; color:#374151; line-height:1.6; margin-bottom:0.6rem;">
                        <strong>CekLayak AI</strong> adalah aplikasi prototipe berbasis Machine Learning yang dirancang untuk menyelesaikan masalah nyata pada industri <strong>FinTech, koperasi, dan perbankan</strong>: menekan risiko gagal bayar pinjaman (<em>Non-Performing Loan</em>) sekaligus mencegah penolakan terhadap calon peminjam yang sebenarnya layak.
                    </p>
                    <p style="font-size:0.86rem; color:#374151; line-height:1.6; margin-bottom:0.4rem;">
                        Aplikasi ini menerjemahkan pipeline ML yang kompleks menjadi antarmuka yang mudah dipahami oleh petugas kredit maupun calon peminjam awam melalui fitur-fitur utama berikut:
                    </p>
                    <ul style="font-size:0.84rem; color:#374151; line-height:1.65; margin-top:0.2rem; padding-left:1.2rem;">
                        <li><strong>Konversi Mata Uang Otomatis (IDR &harr; USD):</strong> Input penghasilan bulanan dan plafon pinjaman langsung dalam Rupiah (default) atau USD tanpa mengubah skala model terlatih.</li>
                        <li><strong>Skoring Probabilitas Terkalibrasi:</strong> Menggunakan kalibrasi isotonik sehingga persentase risiko mencerminkan peluang gagal bayar aktual.</li>
                        <li><strong>Explainable AI (SHAP):</strong> Menjelaskan faktor pendorong maupun penurun risiko untuk setiap pengajuan dalam bahasa Indonesia sehari-hari.</li>
                        <li><strong>Simulator Rekomendasi Plafon (What-If):</strong> Memberikan skenario penurunan nominal pinjaman agar pengajuan berisiko tinggi dapat memenuhi batas kelayakan.</li>
                        <li><strong>Penilaian Portofolio Massal (Batch CSV):</strong> Memproses puluhan hingga ribuan pengajuan sekaligus dan mengekspor hasil rekomendasinya.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with a2:
            raw_a = metrics.get("raw_audit", {})
            clean_s = metrics.get("clean_stats", {})
            sel_m = metrics.get("selected_model", {})
            st.markdown(
                f"""
                <div class="lux-decision" style="margin-bottom:0.9rem;">
                    <span class="lux-badge" style="background:#B68D40; color:#FFFFFF;">SPESIFIKASI TEKNIS</span>
                    <div style="font-size:1.05rem; font-weight:700; color:#111318; margin-bottom:0.55rem;">
                        Ringkasan Data &amp; Pipeline ML
                    </div>
                    <div class="lux-factor"><span><strong>Dataset Sumber</strong></span><span>laotse/credit-risk-dataset</span></div>
                    <div class="lux-factor"><span><strong>Observasi Mentah &rarr; Bersih</strong></span><span>{raw_a.get('n_rows_raw', 32581):,} &rarr; {clean_s.get('rows_clean', 32411):,} baris</span></div>
                    <div class="lux-factor"><span><strong>Champion Benchmark (Kaggle)</strong></span><span>{sel_m.get('name', 'LightGBM')} (AUC {metrics.get('test_metrics_optimal_f1', {}).get('roc_auc', 0.9479):.4f})</span></div>
                    <div class="lux-factor"><span><strong>Serving Runtime Lokal</strong></span><span>HistGradientBoosting + Isotonic</span></div>
                    <div class="lux-factor"><span><strong>Optimasi Biaya Risiko</strong></span><span>Turun {metrics.get('business_impact', {}).get('cost_reduction_vs_approve_all_pct', 78.27):.1f}% (Cost 5:1)</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            '<div class="lux-sec-hdr"><span>Informasi Akademik &amp; Identitas Peneliti</span><span>UAS Machine Learning</span></div>',
            unsafe_allow_html=True,
        )
        ac1, ac2, ac3, ac4 = st.columns(4)
        ac1.markdown(
            render_lux_kpi("Peneliti", AUTHOR_INFO["name"], "Pengembang Sistem"),
            unsafe_allow_html=True,
        )
        ac2.markdown(
            render_lux_kpi("Nomor Induk (NIM)", AUTHOR_INFO["nim"], "Identitas Mahasiswa", accent="success"),
            unsafe_allow_html=True,
        )
        ac3.markdown(
            render_lux_kpi("Mata Kuliah", AUTHOR_INFO["course"], "Evaluasi Akhir Semester (UAS)"),
            unsafe_allow_html=True,
        )
        ac4.markdown(
            render_lux_kpi("Institusi", AUTHOR_INFO["university"], "Program Studi Terkait", accent="success"),
            unsafe_allow_html=True,
        )
        st.caption("CekLayak AI — Private Credit Risk Suite | Dikembangkan menggunakan dataset terbuka Kaggle & pipeline Machine Learning terkalibrasi.")


if __name__ == "__main__":
    main()
