import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HepB ADR Predictor",
    page_icon="⚕️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────
# NEO-BRUTALIST THEME  (dark canvas, lime accent, hard shadows)
# ─────────────────────────────────────────────────────────────
# Colour rule for legibility: dark surfaces carry light text (#F5F5F0),
# bright accent surfaces always carry black text (#0A0A0A).
INK     = "#0A0A0A"
CANVAS  = "#0E0E11"
SURFACE = "#1A1A1F"
LINE    = "#34343C"
TEXT    = "#F5F5F0"
MUTED   = "#B4B4BC"
LIME    = "#C6F432"
VIOLET  = "#B48CFF"
MINT    = "#6EE7B7"
SKY     = "#7CC8FF"
PINK    = "#FF8FC7"
ORANGE  = "#FFB054"
YELLOW  = "#FFE14D"
CORAL   = "#FF6B6B"

# Matplotlib defaults so every chart matches the UI
plt.rcParams.update({
    'font.family':       'DejaVu Sans',
    'font.weight':       'bold',
    'figure.facecolor':  SURFACE,
    'axes.facecolor':    SURFACE,
    'axes.edgecolor':    TEXT,
    'axes.linewidth':    2,
    'axes.labelcolor':   TEXT,
    'axes.labelweight':  'bold',
    'axes.titleweight':  'bold',
    'axes.titlesize':    13,
    'axes.titlecolor':   TEXT,
    'xtick.color':       TEXT,
    'ytick.color':       TEXT,
    'xtick.major.width': 2,
    'ytick.major.width': 2,
    'text.color':        TEXT,
    'grid.color':        MUTED,
    'patch.edgecolor':   INK,
    'patch.linewidth':   2.5,
    'legend.facecolor':  SURFACE,
    'legend.edgecolor':  TEXT,
    'legend.labelcolor': TEXT,
    'legend.framealpha': 1,
    'legend.fancybox':   False,
})

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo+Black&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
    --ink:#0A0A0A; --canvas:#0E0E11; --surface:#1A1A1F; --surface2:#23232A;
    --line:#34343C; --text:#F5F5F0; --muted:#B4B4BC;
    --lime:#C6F432; --violet:#B48CFF; --mint:#6EE7B7; --sky:#7CC8FF;
    --pink:#FF8FC7; --orange:#FFB054; --yellow:#FFE14D; --coral:#FF6B6B;
    --bw:3px;
}

/* ── Canvas & type ──────────────────────────────────────── */
.stApp {
    background-color: var(--canvas);
    background-image: radial-gradient(rgba(255,255,255,0.06) 1.2px, transparent 1.2px);
    background-size: 24px 24px;
    color: var(--text);
}
html, body, .stApp, .stApp p, .stApp li, .stApp label, .stApp input,
.stMarkdown, [data-testid="stWidgetLabel"] {
    font-family: 'Space Grotesk', system-ui, sans-serif;
}
.stApp p, .stApp li, .stApp label, [data-testid="stMarkdownContainer"] { color: var(--text); }
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {
    font-family: 'Archivo Black', 'Space Grotesk', sans-serif !important;
    color: var(--text) !important; letter-spacing: -0.3px; font-weight: 400 !important;
}
.stApp h1 *, .stApp h2 *, .stApp h3 *, .stApp h4 * { font-family: inherit; }
.nb-section, .nb-tag, .nb-sticker, .rc-name, .rc-pct, .nb-stat b,
.nb-card h4, [data-testid="stMetricValue"], [data-testid="stMetricValue"] * {
    font-family: 'Archivo Black', 'Space Grotesk', sans-serif !important; font-weight: 400 !important;
}
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2rem; max-width: 1350px; }
[data-testid="stWidgetLabel"] p { font-weight: 700 !important; font-size: 0.92rem; color: var(--text) !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--muted) !important; }
.stApp strong, .stApp b { color: inherit; }

/* ── Hero ───────────────────────────────────────────────── */
.nb-hero {
    position: relative; background: var(--surface);
    border: var(--bw) solid var(--text); border-radius: 24px;
    padding: 2.2rem 2.4rem 2rem; margin-bottom: 2.2rem;
    box-shadow: 8px 8px 0 var(--lime);
}
.nb-hero h1 {
    color: var(--text) !important; font-size: clamp(2rem, 4.2vw, 3.3rem) !important;
    line-height: 1.04 !important; margin: 0.6rem 0 0.8rem !important; padding: 0 !important;
    max-width: 780px;
}
.nb-hero h1 .hl {
    background: var(--lime); color: var(--ink); padding: 0 0.35rem; border-radius: 8px;
    display: inline-block; transform: rotate(-1.5deg); border: var(--bw) solid var(--ink);
}
.nb-hero p.sub { color: var(--muted) !important; font-size: 1.08rem; max-width: 640px; margin: 0; font-weight: 500; }
.nb-stats { display:flex; gap:0.8rem; flex-wrap:wrap; margin-top:1.4rem; }
.nb-stat {
    background: var(--surface2); border: 2px solid var(--line); border-radius: 14px;
    padding: 0.55rem 0.95rem; min-width: 140px;
}
.nb-stat b { display:block; font-size: 1.35rem; color: var(--text); line-height: 1.1; }
.nb-stat span { color: var(--muted); font-size: 0.8rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.4px; }
.nb-tag {
    display:inline-block; background:var(--violet); color:var(--ink) !important;
    border:2px solid var(--ink); border-radius:8px; padding:0.22rem 0.7rem;
    font-size:0.78rem; letter-spacing:0.8px; text-transform: uppercase;
}
.nb-sticker {
    position:absolute; color:var(--ink) !important; border:var(--bw) solid var(--ink);
    text-transform:uppercase; line-height:1.08; text-align:center;
}
.nb-sticker.s1 { right: 2.4rem; top: 2rem; background: var(--lime);
    transform: rotate(5deg); padding: 1rem 1.2rem; border-radius: 16px; font-size: 1.3rem;
    box-shadow: 5px 5px 0 var(--violet); }
.nb-sticker.s2 { right: 2.4rem; bottom: 1.8rem; background: var(--violet);
    transform: rotate(-4deg); padding: 0.45rem 0.9rem; border-radius: 8px; font-size: 0.8rem;
    box-shadow: 4px 4px 0 var(--ink); }
@media (max-width: 1000px) { .nb-sticker { display:none; } }

/* ── Section labels ─────────────────────────────────────── */
.nb-section {
    display:inline-block; background:var(--lime); color:var(--ink) !important;
    font-size:0.95rem; text-transform:uppercase; letter-spacing:0.5px;
    padding:0.35rem 0.9rem; border-radius:10px; margin:0.6rem 0 0.9rem;
    border: 2px solid var(--ink); box-shadow: 3px 3px 0 var(--text);
}
.nb-section.violet { background: var(--violet); }
.nb-section.mint   { background: var(--mint); }
.nb-section.plain  { background: var(--surface2); color: var(--text) !important; border-color: var(--line); box-shadow: 3px 3px 0 var(--lime); }

/* ── Cards ──────────────────────────────────────────────── */
.nb-card {
    background: var(--surface); color: var(--text); border: 2px solid var(--line);
    border-radius: 18px; padding: 1.1rem 1.3rem; margin-bottom: 1rem;
}
.nb-card h4 { margin:0 0 0.35rem 0 !important; font-size:1.05rem !important; color: inherit !important; padding: 0 !important; }
.nb-card p  { margin:0; color: inherit !important; }
.nb-card.lime, .nb-card.violet, .nb-card.mint, .nb-card.sky, .nb-card.coral,
.nb-card.yellow, .nb-card.pink, .nb-card.orange {
    color: var(--ink) !important; border: var(--bw) solid var(--ink);
    box-shadow: 5px 5px 0 var(--text);
}
.nb-card.lime   { background: var(--lime); }   .nb-card.violet { background: var(--violet); }
.nb-card.mint   { background: var(--mint); }   .nb-card.sky    { background: var(--sky); }
.nb-card.coral  { background: var(--coral); }  .nb-card.yellow { background: var(--yellow); }
.nb-card.pink   { background: var(--pink); }   .nb-card.orange { background: var(--orange); }
.nb-card .k { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.6px; font-weight: 700; opacity: 0.75; }
.nb-organ { display:flex; align-items:center; gap:0.7rem; }
.nb-organ .ico {
    width: 38px; height: 38px; border-radius: 50%; background: var(--ink); color: var(--text);
    display:flex; align-items:center; justify-content:center; font-family:'Archivo Black',sans-serif; font-size: 0.85rem;
    flex: none;
}

/* ── Risk cards ─────────────────────────────────────────── */
.result-card {
    border: var(--bw) solid var(--ink); border-radius: 18px;
    padding: 1rem 1.2rem; margin-bottom: 1.1rem; box-shadow: 5px 5px 0 var(--text);
    transition: transform .12s ease, box-shadow .12s ease; color: var(--ink);
}
.result-card:hover { transform: translate(-2px,-2px); box-shadow: 7px 7px 0 var(--text); }
.result-card .rc-top { display:flex; justify-content:space-between; align-items:center; gap:0.5rem; }
.result-card .rc-name { font-size:1.05rem; color:var(--ink); }
.result-card .rc-pct  { font-size:2.4rem; line-height:1; margin-top:0.5rem; color:var(--ink); }
.result-card .rc-badge {
    background:var(--ink); color:#fff !important; border-radius:999px;
    padding:0.22rem 0.75rem; font-weight:700; font-size:0.76rem; white-space:nowrap;
    text-transform: uppercase; letter-spacing: 0.4px;
}
.result-card .rc-bar { height:12px; background:rgba(255,255,255,0.65); border:2px solid var(--ink); border-radius:999px; margin-top:0.7rem; overflow:hidden; }
.result-card .rc-bar > div { height:100%; background:var(--ink); }
.result-card .rc-delta {
    display:inline-block; margin-top:0.6rem; background:var(--ink); color:#fff !important;
    border-radius:6px; padding:0.12rem 0.55rem; font-size:0.76rem; font-weight:700;
}
.risk-low    { background: var(--mint); }
.risk-medium { background: var(--yellow); }
.risk-high   { background: var(--coral); }

/* ── Buttons ────────────────────────────────────────────── */
.stButton > button {
    background: var(--lime) !important; color: var(--ink) !important;
    border: var(--bw) solid var(--ink) !important; border-radius: 16px !important;
    box-shadow: 5px 5px 0 var(--violet) !important; padding: 0.8rem 1.5rem !important;
    width: 100%; transition: transform .1s ease, box-shadow .1s ease;
}
.stButton > button p {
    font-family:'Archivo Black',sans-serif !important; font-size:1.05rem !important;
    text-transform: uppercase; letter-spacing: 0.5px; color: var(--ink) !important;
}
.stButton > button:hover  { transform: translate(-2px,-2px); box-shadow: 7px 7px 0 var(--violet) !important; }
.stButton > button:active { transform: translate(4px,4px);  box-shadow: 1px 1px 0 var(--violet) !important; }
.stButton > button:focus:not(:active) { border-color: var(--ink) !important; color: var(--ink) !important; }

/* ── Tabs (BaseWeb + react-aria builds of Streamlit) ───── */
[role="tablist"] { gap: 0.6rem !important; border-bottom: none !important; padding: 0.3rem 0 1rem; flex-wrap: wrap; }
[data-testid="stTab"], [role="tab"] {
    background: var(--surface) !important; border: 2px solid var(--line) !important; border-radius: 999px !important;
    padding: 0.5rem 1.3rem !important; height: auto !important; margin: 0 !important;
}
[data-testid="stTab"] p, [role="tab"] p {
    font-family:'Archivo Black',sans-serif !important; font-size:0.9rem !important; color:var(--text) !important;
    text-transform: uppercase; letter-spacing: 0.4px;
}
[data-testid="stTab"][aria-selected="true"], [role="tab"][aria-selected="true"] {
    background: var(--lime) !important; border: 2px solid var(--ink) !important; box-shadow: 3px 3px 0 var(--violet);
}
[data-testid="stTab"][aria-selected="true"] p, [role="tab"][aria-selected="true"] p { color: var(--ink) !important; }
[role="tablist"] > div:not([role="tab"]):not([data-testid="stTab"]) { display:none !important; }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display:none !important; }

/* ── Containers / expanders ─────────────────────────────── */
.st-key-patient_form {
    background: var(--surface); border: 2px solid var(--line) !important; border-radius: 22px !important;
    padding: 1.2rem 1.2rem 1rem !important; box-shadow: 6px 6px 0 var(--violet);
}
[data-testid="stExpander"] details {
    background: var(--surface); border: 2px solid var(--line) !important; border-radius: 16px !important;
}
[data-testid="stExpander"] summary p, [data-testid="stExpander"] summary span { font-weight:700 !important; color:var(--text) !important; }

/* ── Inputs ─────────────────────────────────────────────── */
[data-baseweb="select"] > div, [data-baseweb="input"] > div, .stTextInput input, .stNumberInput input,
[data-testid="stSelectbox"] [role="group"],
[data-testid="stMultiSelect"] [role="group"]:not([aria-label="Selected values"]) {
    background: var(--surface2) !important; border: 2px solid var(--line) !important; border-radius: 12px !important;
    color: var(--text) !important;
}
[data-testid="stSelectbox"] [role="group"]:focus-within, [data-testid="stMultiSelect"] [role="group"]:focus-within,
[data-baseweb="select"] > div:focus-within { border-color: var(--lime) !important; }
[data-baseweb="select"] *, [data-testid="stSelectbox"] input, [data-testid="stMultiSelect"] input,
[data-testid="stSelectbox"] svg, [data-testid="stMultiSelect"] svg { color: var(--text) !important; font-weight:600; }
[data-baseweb="tag"], [data-testid="stMultiSelect"] [data-tag], [data-testid="stMultiSelectTag"] {
    background: var(--lime) !important; border: 2px solid var(--ink) !important; border-radius: 8px !important;
}
[data-baseweb="tag"] *, [data-testid="stMultiSelect"] [data-tag] *, [data-testid="stMultiSelectTag"] * { color: var(--ink) !important; font-weight:700; }
[role="listbox"] [role="option"], [data-baseweb="menu"] li { color: var(--text) !important; font-weight:600; }
[data-baseweb="slider"] [role="slider"], [data-testid="stSlider"] [role="slider"] {
    background: var(--lime) !important; border: 2.5px solid var(--ink) !important;
    width: 22px !important; height: 22px !important; box-shadow: 2px 2px 0 var(--violet) !important;
}
[data-testid="stSliderThumbValue"], [data-testid="stThumbValue"] {
    color: var(--lime) !important; font-family:'Archivo Black',sans-serif;
}
[data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"], [data-testid="stSliderTickBar"] * { color: var(--muted) !important; font-weight:700; }
.stRadio [role="radiogroup"] label p { font-weight:700; }

/* ── Metrics ────────────────────────────────────────────── */
[data-testid="stMetric"] {
    border: var(--bw) solid var(--ink); border-radius: 18px;
    padding: 0.9rem 1.1rem; box-shadow: 5px 5px 0 var(--text); background: var(--lime);
}
[data-testid="stColumn"]:nth-child(4n+2) [data-testid="stMetric"], [data-testid="column"]:nth-child(4n+2) [data-testid="stMetric"] { background: var(--violet); }
[data-testid="stColumn"]:nth-child(4n+3) [data-testid="stMetric"], [data-testid="column"]:nth-child(4n+3) [data-testid="stMetric"] { background: var(--mint); }
[data-testid="stColumn"]:nth-child(4n+4) [data-testid="stMetric"], [data-testid="column"]:nth-child(4n+4) [data-testid="stMetric"] { background: var(--sky); }
[data-testid="stMetric"] * { color: var(--ink) !important; }
[data-testid="stMetricLabel"] p { font-weight:700 !important; text-transform: uppercase; font-size: 0.8rem !important; letter-spacing: 0.4px; }
[data-testid="stMetricDelta"] { background: var(--ink); border-radius: 999px; padding: 0.1rem 0.6rem; width: fit-content; }
[data-testid="stMetricDelta"] * { color: var(--lime) !important; }
[data-testid^="stMetricDeltaIcon"], [data-testid="stMetricDelta"] svg { display: none !important; }

/* ── Alerts ─────────────────────────────────────────────── */
[data-testid="stAlertContainer"], [data-testid="stAlert"] > div {
    border: var(--bw) solid var(--ink) !important; border-radius: 16px !important;
    box-shadow: 5px 5px 0 var(--text);
}
[data-testid="stAlert"] p, [data-testid="stAlert"] strong, [data-testid="stAlert"] svg { color: var(--ink) !important; fill: var(--ink) !important; }
[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) [data-testid="stAlertContainer"],
[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) > div { background: var(--sky) !important; }
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) [data-testid="stAlertContainer"],
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) > div { background: var(--mint) !important; }
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) [data-testid="stAlertContainer"],
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) > div { background: var(--yellow) !important; }
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) [data-testid="stAlertContainer"],
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) > div { background: var(--coral) !important; }

/* ── Tables / code / charts ─────────────────────────────── */
[data-testid="stDataFrame"], [data-testid="stTable"] {
    border: 2px solid var(--line); border-radius: 14px; overflow: hidden;
}
[data-testid="stMarkdownContainer"] table { border-collapse: collapse; width: 100%; background: var(--surface); border-radius: 14px; overflow: hidden; }
[data-testid="stMarkdownContainer"] th { background: var(--lime); color: var(--ink) !important; border: 2px solid var(--ink) !important; font-weight: 800; }
[data-testid="stMarkdownContainer"] td { border: 2px solid var(--line) !important; color: var(--text); }
[data-testid="stCode"], .stCodeBlock { border: 2px solid var(--line) !important; border-radius: 14px !important; }
[data-testid="stImage"] img, [data-testid="stPyplot"] img {
    border: 2px solid var(--line); border-radius: 18px; box-shadow: 6px 6px 0 var(--lime);
}
hr { border-top: 2px dashed var(--line) !important; }

/* ── Footer ─────────────────────────────────────────────── */
.nb-footer {
    background: var(--surface); border: 2px solid var(--line); border-radius: 20px;
    padding: 1.3rem 1.5rem; margin-top: 1.5rem;
}
.nb-footer p { color: var(--muted) !important; margin: 0 0 0.6rem 0; font-size: 0.9rem; }
.nb-footer b { color: var(--lime); }

[data-testid="stSidebar"] { background: var(--surface); border-right: 2px solid var(--line); }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model_resources():
    model_path  = "phase3_models/adr_classifier.pkl"
    scaler_path = "phase3_models/feature_scaler.pkl"
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        return None, None
    return joblib.load(model_path), joblib.load(scaler_path)

# ─────────────────────────────────────────────────────────────
# CONSTANTS  (all derived from your actual feature matrix)
# ─────────────────────────────────────────────────────────────
ADR_CATEGORIES = ['hepatotoxicity', 'nephrotoxicity', 'bone_tooth',
                  'hematologic', 'neurologic']

ADR_DISPLAY = {
    'hepatotoxicity': 'Hepatotoxicity',
    'nephrotoxicity': 'Nephrotoxicity',
    'bone_tooth':     'Bone / Tooth',
    'hematologic':    'Hematologic',
    'neurologic':     'Neurologic',
}

# Original features (must match training order exactly)
FEATURE_COLS = [
    'age_years', 'sex_binary', 'sex_female',
    'reporter_md', 'reporter_lawyer', 'reporter_consumer',
    'outcome_death', 'outcome_life_threat', 'outcome_hospitalization',
    'outcome_disability', 'severe_disease', 'severity_score',
    'drug_count', 'polypharmacy_low', 'polypharmacy_medium', 'polypharmacy_high',
    'cohort_hbv_mono', 'cohort_hiv_hbv', 'cohort_autoimmune',
    'drug_entecavir', 'drug_tenofovir', 'drug_lamivudine',
    'drug_adefovir', 'drug_telbivudine', 'drug_interferon', 'drug_risk_score'
]

# ── Drug-specific ADR risk scores (from your Phase 2 FAERS analysis) ──────────
# These are the ROR values computed in drug_adr_risk_features.py
DRUG_ADR_RISKS = {
    'TENOFOVIR': {
        'drug_risk_score':                4.0220,
        'drug_risk_nephrotoxicity':       28.3778,
        'drug_risk_hepatotoxicity':       42.8774,
        'drug_risk_bone_density_decreas': 513.8799,
        'drug_risk_haematologic_toxicity':16.4717,
        'drug_risk_tooth_loss':           2596.4757,
    },
    'ENTECAVIR': {
        'drug_risk_score':                8.5138,
        'drug_risk_nephrotoxicity':       14.5414,
        'drug_risk_hepatotoxicity':       110.7327,
        'drug_risk_bone_density_decreas': 212.6698,
        'drug_risk_haematologic_toxicity':23.2612,
        'drug_risk_tooth_loss':           1052.8670,
    },
    'LAMIVUDINE': {
        'drug_risk_score':                6.2125,
        'drug_risk_nephrotoxicity':       22.0001,
        'drug_risk_hepatotoxicity':       53.2088,
        'drug_risk_bone_density_decreas': 375.4859,
        'drug_risk_haematologic_toxicity':28.5022,
        'drug_risk_tooth_loss':           1872.4982,
    },
    'ADEFOVIR': {
        'drug_risk_score':                24.5285,
        'drug_risk_nephrotoxicity':       26.8563,
        'drug_risk_hepatotoxicity':       266.8600,
        'drug_risk_bone_density_decreas': 370.5528,
        'drug_risk_haematologic_toxicity':28.7026,
        'drug_risk_tooth_loss':           1765.0429,
    },
    'TELBIVUDINE': {
        'drug_risk_score':                284.8836,
        'drug_risk_nephrotoxicity':       26.9254,
        'drug_risk_hepatotoxicity':       191.5208,
        'drug_risk_bone_density_decreas': 463.7291,
        'drug_risk_haematologic_toxicity':28.3558,
        'drug_risk_tooth_loss':           2321.0729,
    },
    'INTERFERON': {
        'drug_risk_score':                11.2757,
        'drug_risk_nephrotoxicity':       9.6425,
        'drug_risk_hepatotoxicity':       80.7562,
        'drug_risk_bone_density_decreas': 153.3878,
        'drug_risk_haematologic_toxicity':38.9537,
        'drug_risk_tooth_loss':           760.0922,
    },
}

# ── Concomitant drug risk weights ──────────────────────────────────────────────
# Key: (concomitant_drug_class, adr_target) → risk multiplier
# 1.0 = neutral, higher = amplified risk
CONCOMITANT_RISK_WEIGHTS = {
    # NEPHROTOXICITY amplifiers
    ('diuretics',       'nephrotoxicity'):     3.0,
    ('nsaids',          'nephrotoxicity'):     3.0,
    ('nsaids',          'hepatotoxicity'):     2.0,
    ('aminoglycosides', 'nephrotoxicity'):     4.0,
    ('ace_inhibitors',  'nephrotoxicity'):     2.5,
    # HEPATOTOXICITY amplifiers
    ('metformin',       'hepatotoxicity'):     2.5,
    ('statins',         'hepatotoxicity'):     2.0,
    ('antituberculars', 'hepatotoxicity'):     4.0,
    ('antifungals',     'hepatotoxicity'):     3.0,
    # BONE amplifiers
    ('corticosteroids', 'bone_tooth'):         3.5,
    ('ppis',            'bone_tooth'):         2.0,
    ('anticonvulsants', 'bone_tooth'):         3.0,
    # HAEMATOLOGIC amplifiers
    ('immunosuppressants','hematologic'):      3.5,
    ('chemotherapy',    'hematologic'):        5.0,
    ('chemotherapy',    'nephrotoxicity'):     4.0,
    # DENTAL amplifiers
    ('ppis',            'bone_tooth'):         2.0,
    ('ssris',           'bone_tooth'):         2.0,
    ('ca_blockers',     'bone_tooth'):         2.5,
}

# Concomitant drug UI labels → internal classes
COMEDICATION_MAP = {
    'Diuretics (furosemide, HCTZ)':            'diuretics',
    'NSAIDs (ibuprofen, naproxen)':            'nsaids',
    'Metformin / diabetes medication':         'metformin',
    'Statins (atorvastatin, simvastatin)':     'statins',
    'Corticosteroids (prednisone)':            'corticosteroids',
    'Proton pump inhibitors (omeprazole)':     'ppis',
    'ACE inhibitors (lisinopril, enalapril)':  'ace_inhibitors',
    'Immunosuppressants (methotrexate)':       'immunosuppressants',
    'Antituberculars (rifampicin, isoniazid)': 'antituberculars',
    'Antifungals (fluconazole)':               'antifungals',
    'Aminoglycosides (gentamicin)':            'aminoglycosides',
    'SSRIs (sertraline, fluoxetine)':          'ssris',
    'Calcium channel blockers (amlodipine)':   'ca_blockers',
    'Anticonvulsants (phenytoin)':             'anticonvulsants',
    'Chemotherapy agents':                     'chemotherapy',
}

# ── Temporal validation results ────────────────────────────────────────────────
TEMPORAL_RESULTS = pd.DataFrame({
    'ADR':           ['Hepatotoxicity','Nephrotoxicity','Bone / Tooth','Hematologic','Neurologic'],
    'AUC':           [0.850, 0.951, 0.973, 0.832, 0.800],
    'Recall':        [0.311, 0.839, 0.947, 0.392, 0.444],
    'Precision':     [0.071, 0.658, 0.652, 0.142, 0.090],
    'F1':            [0.116, 0.737, 0.772, 0.208, 0.149],
    'Test Positives':[685,   7440,  6955,  1755,  1818],
})

FEATURE_COMPARISON = pd.DataFrame({
    'Feature Set': [
        'A: Polypharmacy count (original)',
        'B: + HBV drug-specific ADR risk',
        'C: + Concomitant drug risk',
    ],
    'AUC':   [0.978, 0.978, 0.981],
})

# ─────────────────────────────────────────────────────────────
# HELPER FUNCTIONS  (defined before UI so they're available everywhere)
# ─────────────────────────────────────────────────────────────
def _ror_label(ror):
    if ror >= 100:  return "Very strong"
    if ror >= 10:   return "Strong"
    if ror >= 2:    return "Moderate"
    return                  "Weak / none"

def _get_mechanism(adr, drug_cls):
    mechanisms = {
        ('nephrotoxicity', 'diuretics'):        'Reduces renal perfusion → amplifies TDF tubular toxicity',
        ('nephrotoxicity', 'nsaids'):           'Prostaglandin inhibition → renal ischaemia',
        ('nephrotoxicity', 'aminoglycosides'):  'Additive proximal tubular damage',
        ('nephrotoxicity', 'ace_inhibitors'):   'Lowers GFR → potentiates TDF nephrotoxicity',
        ('nephrotoxicity', 'chemotherapy'):     'Additive tubular + glomerular damage',
        ('hepatotoxicity', 'metformin'):        'Shared mitochondrial Complex I inhibition',
        ('hepatotoxicity', 'statins'):          'CYP3A4 competition + hepatic myotoxicity',
        ('hepatotoxicity', 'antituberculars'):  'Strong CYP450 induction alters antiviral metabolism',
        ('hepatotoxicity', 'antifungals'):      'CYP3A4 inhibition raises antiviral plasma levels',
        ('hepatotoxicity', 'nsaids'):           'Direct hepatic stress + prostaglandin inhibition',
        ('bone_tooth', 'corticosteroids'):      'Glucocorticoid-induced osteoporosis + TDF bone effects',
        ('bone_tooth', 'ppis'):                 'Reduced calcium absorption + lowered salivary pH',
        ('bone_tooth', 'anticonvulsants'):      'Accelerated vitamin D catabolism → osteoporosis',
        ('bone_tooth', 'ssris'):                'Xerostomia → reduced salivary dental protection',
        ('bone_tooth', 'ca_blockers'):          'Gingival hyperplasia',
        ('hematologic', 'immunosuppressants'):  'Bone marrow suppression synergy',
        ('hematologic', 'chemotherapy'):        'Myelosuppression amplified',
    }
    return mechanisms.get((adr, drug_cls), 'Pharmacological interaction')

def _render_monitoring_protocols(high_risks):
    protocols = {
        "Hepatotoxicity": ("orange", "LV",
            "Monitor ALT/AST monthly. Watch for hepatic decompensation signs."),
        "Nephrotoxicity":  ("sky", "KD",
            "Monitor eGFR and creatinine every 3 months. "
            "Consider dose adjustment if eGFR < 50 mL/min."),
        "Bone / Tooth":    ("violet", "BN",
            "DEXA scan annually. Calcium/Vitamin D supplementation. "
            "Dental exam every 6 months."),
        "Hematologic":     ("pink", "BL",
            "Complete blood count (CBC) every 2 months. Monitor for cytopenias."),
        "Neurologic":      ("mint", "NR",
            "Assess for peripheral neuropathy. Consider neurological consultation."),
    }
    st.markdown("<span class='nb-section violet'>Monitoring Protocols</span>",
                unsafe_allow_html=True)
    for risk in high_risks:
        if risk in protocols:
            tone, icon, text = protocols[risk]
            st.markdown(
                f"<div class='nb-card {tone}'>"
                f"<h4>{risk}</h4><p>{text}</p></div>",
                unsafe_allow_html=True
            )


def section(title, tone=""):
    st.markdown(f"<span class='nb-section {tone}'>{title}</span>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="nb-hero">
    <span class="nb-tag">Clinical Decision Support</span>
    <h1>Hepatitis B <span class="hl">ADR Risk</span> Predictor</h1>
    <p class="sub">Assess a patient's risk of liver, kidney, bone, blood and nerve
    adverse drug reactions before starting or adjusting antiviral therapy.</p>
    <div class="nb-stats">
        <div class="nb-stat"><b>169,565</b><span>Patients · FAERS</span></div>
        <div class="nb-stat"><b>0.922</b><span>Mean AUC</span></div>
        <div class="nb-stat"><b>5</b><span>Organ systems</span></div>
    </div>
    <div class="nb-sticker s1">Safer<br>Antiviral<br>Therapy</div>
    <div class="nb-sticker s2">Research use</div>
</div>
""", unsafe_allow_html=True)

model, scaler = load_model_resources()
if model is None:
    st.error("Model files not found. Ensure 'adr_classifier.pkl' and "
             "'feature_scaler.pkl' are in the 'phase3_models' directory.")
    st.stop()

# ─────────────────────────────────────────────────────────────
# MAIN TABS
# ─────────────────────────────────────────────────────────────
tab_predict, tab_validation = st.tabs([
    "Risk Prediction",
    "Model Validation",
])

# ═════════════════════════════════════════════════════════════
# TAB 1 — PREDICTION
# ═════════════════════════════════════════════════════════════
with tab_predict:
    col_input, col_results = st.columns([1, 2])

    with col_input:
        section("Patient Data")

        with st.container(border=True, key="patient_form"):
            # ── Demographics ──────────────────────────────
            age = st.slider("Patient Age", 18, 90, 45)
            sex = st.radio("Sex", ["Male", "Female"], horizontal=True)

            section("Clinical Context", "plain")
            cohort = st.selectbox(
                "Patient Cohort",
                ["HBV Monoinfection", "HIV/HBV Coinfection",
                 "HBV + Autoimmune", "HBV Other"]
            )
            reporter = st.selectbox(
                "Reporter Type",
                ["Healthcare Professional", "Consumer", "Lawyer"],
                index=0,
                help="Source of the adverse event report"
            )

            # ── Treatment ─────────────────────────────────
            section("Treatment Plan", "plain")
            drug = st.selectbox(
                "HBV Antiviral Drug",
                ["TENOFOVIR", "ENTECAVIR", "LAMIVUDINE",
                 "ADEFOVIR", "TELBIVUDINE", "INTERFERON"]
            )

            # ── Drug-specific risk info box ────────────────
            risks = DRUG_ADR_RISKS[drug]
            st.markdown(
                f"<div class='nb-card lime' style='font-size:0.88rem;padding:0.8rem 1rem;'>"
                f"<b>Phase 2 signal (ROR):</b><br>"
                f" Hepatotoxicity: <b>{risks['drug_risk_hepatotoxicity']:.1f}</b> &nbsp;|&nbsp; "
                f" Nephrotoxicity: <b>{risks['drug_risk_nephrotoxicity']:.1f}</b><br>"
                f" Tooth loss: <b>{risks['drug_risk_tooth_loss']:.0f}</b> &nbsp;|&nbsp; "
                f" Bone: <b>{risks['drug_risk_bone_density_decreas']:.0f}</b>"
                f"</div>",
                unsafe_allow_html=True
            )

            # ── Polypharmacy ──────────────────────────────
            polypharmacy = st.select_slider(
                "Polypharmacy Level",
                options=["Low (1-2)", "Medium (3-5)", "High (6+)"],
                value="Low (1-2)",
                help="Number of concomitant medications"
            )

            # ── Concomitant medications ───────────────────
            section("Co-medications", "plain")
            st.caption("Select all medications the patient is currently taking:")
            selected_comedications = st.multiselect(
                "Concomitant drugs",
                options=list(COMEDICATION_MAP.keys()),
                default=[],
                help="These medications may amplify specific ADR risks through "
                     "shared biological pathways.",
                label_visibility="collapsed"
            )

        predict_btn = st.button("Calculate Risk Profile", use_container_width=True)

    # ── Results Column ─────────────────────────────────────────────────────────
    with col_results:
        if predict_btn:
            # ── 1. Build base feature vector ──────────────
            features = pd.DataFrame(0, index=[0], columns=FEATURE_COLS)
            features['age_years']   = age
            features['sex_binary']  = 1 if sex == "Male" else 0
            features['sex_female']  = 1 if sex == "Female" else 0

            if "Healthcare" in reporter:
                features['reporter_md'] = 1
            elif "Lawyer" in reporter:
                features['reporter_lawyer'] = 1
            else:
                features['reporter_consumer'] = 1

            features['severity_score'] = 1

            if "Low" in polypharmacy:
                features['drug_count'] = 1.5
                features['polypharmacy_low'] = 1
            elif "Medium" in polypharmacy:
                features['drug_count'] = 4.0
                features['polypharmacy_medium'] = 1
            else:
                features['drug_count'] = 7.0
                features['polypharmacy_high'] = 1

            if "Monoinfection" in cohort:
                features['cohort_hbv_mono'] = 1
            elif "HIV" in cohort:
                features['cohort_hiv_hbv'] = 1
            elif "Autoimmune" in cohort:
                features['cohort_autoimmune'] = 1

            features[f'drug_{drug.lower()}'] = 1
            features['drug_risk_score'] = risks['drug_risk_score']

            # ── 2. Scale and predict ───────────────────────
            features_scaled = scaler.transform(features)
            try:
                raw_probas = model.predict_proba(features_scaled)
                base_probas = [float(p[0][1]) for p in raw_probas]
            except Exception as e:
                st.error(f"Prediction error: {e}")
                st.stop()

            # ── 3. Apply concomitant drug modifiers ────────
            # Map selected UI labels → internal class names
            selected_classes = {
                COMEDICATION_MAP[label] for label in selected_comedications
            }

            # ADR index map (matches ADR_CATEGORIES order)
            adr_idx = {
                'hepatotoxicity': 0,
                'nephrotoxicity': 1,
                'bone_tooth':     2,
                'hematologic':    3,
                'neurologic':     4,
            }

            # For each ADR, find the max concomitant risk multiplier
            # Then apply a sigmoid-scaled adjustment so we don't exceed 1.0
            adjusted_probas = list(base_probas)
            comedication_flags = {}  # adr → (multiplier, drug_name)

            for adr, idx in adr_idx.items():
                max_mult = 1.0
                flagged_drug = None
                for cls in selected_classes:
                    mult = CONCOMITANT_RISK_WEIGHTS.get((cls, adr), 1.0)
                    if mult > max_mult:
                        max_mult = mult
                        flagged_drug = cls.replace('_', ' ').title()

                if max_mult > 1.0:
                    # Scale: higher multiplier → pushes probability up
                    # Formula: new_p = p + (1-p) * (1 - 1/multiplier) * 0.4
                    # This keeps probability bounded [0,1] and is proportional
                    p = base_probas[idx]
                    adjustment = (1 - p) * (1 - 1 / max_mult) * 0.4
                    adjusted_probas[idx] = min(p + adjustment, 0.99)
                    comedication_flags[adr] = (max_mult, flagged_drug)

            # ── 4. Display Results ─────────────────────────
            section("Risk Assessment Results")

            # Patient summary
            comeds_str = (f" + {len(selected_comedications)} co-med(s)"
                          if selected_comedications else "")
            st.markdown(
                f"<div class='nb-card violet'>"
                f"<span class='k'>Patient Profile</span>"
                f"<p style='font-size:1.15rem;margin-top:0.2rem;font-weight:700;'>"
                f"<strong>{age}yr {sex}</strong> · {cohort} · "
                f"{drug}{comeds_str}</p>"
                f"</div>",
                unsafe_allow_html=True
            )

            # Risk cards grid
            risk_data = []
            grid1, grid2 = st.columns(2)

            for idx, (cat, prob) in enumerate(zip(ADR_CATEGORIES, adjusted_probas)):
                pct   = prob * 100
                base_pct = base_probas[idx] * 100
                label = ADR_DISPLAY[cat]

                if pct > 50:
                    level, css, icon, color = "High",   "risk-high",   "", CORAL
                elif pct > 30:
                    level, css, icon, color = "Medium", "risk-medium", "", YELLOW
                else:
                    level, css, icon, color = "Low",    "risk-low",    "", MINT

                # Show adjustment arrow if concomitant drug raised the risk
                flag = comedication_flags.get(cat)
                delta_html = ""
                if flag:
                    diff = pct - base_pct
                    delta_html = (
                        f"<span class='rc-delta'>"
                        f"▲ +{diff:.1f}% from {flag[1]}</span>"
                    )

                risk_data.append({"Category": label, "Probability": pct, "Color": color})

                with (grid1 if idx % 2 == 0 else grid2):
                    st.markdown(
                        f"<div class='result-card {css}'>"
                        f"<div class='rc-top'><span class='rc-name'>{label}</span>"
                        f"<span class='rc-badge'>{level} Risk</span></div>"
                        f"<div class='rc-pct'>{pct:.1f}%</div>"
                        f"<div class='rc-bar'><div style='width:{min(pct,100):.1f}%'></div></div>"
                        f"{delta_html}"
                        f"</div>",
                        unsafe_allow_html=True
                    )

            # ── Bar chart ──────────────────────────────────
            section("Comparative Risk Analysis", "plain")
            df_risk = pd.DataFrame(risk_data)
            fig, ax = plt.subplots(figsize=(8, 4))
            bars_p = ax.barh(df_risk["Category"], df_risk["Probability"],
                             color=df_risk["Color"], edgecolor=INK, linewidth=2.5,
                             height=0.62)
            ax.invert_yaxis()
            ax.set_xlim(0, 100)
            ax.set_xlabel("Probability (%)")
            ax.set_ylabel("")
            for b_, v_ in zip(bars_p, df_risk["Probability"]):
                ax.text(b_.get_width() + 1.5, b_.get_y() + b_.get_height()/2,
                        f"{v_:.1f}%", va='center', fontsize=11, fontweight='bold')
            sns.despine(ax=ax)
            ax.grid(axis='x', alpha=0.25, linestyle='--')
            fig.tight_layout()
            st.pyplot(fig)
            plt.close()

            # ── Co-medication interaction panel ────────────
            if selected_comedications:
                section("Drug Interaction Analysis", "violet")
                st.caption(
                    "These co-medications amplify specific ADR pathways through "
                    "shared biological mechanisms."
                )

                interaction_data = []
                for adr, (mult, drug_name) in comedication_flags.items():
                    interaction_data.append({
                        'ADR': ADR_DISPLAY[adr],
                        'Co-medication':  drug_name,
                        'Risk Multiplier': f"×{mult:.1f}",
                        'Mechanism': _get_mechanism(adr, drug_name.lower().replace(' ', '_')),
                    })

                if interaction_data:
                    st.dataframe(
                        pd.DataFrame(interaction_data),
                        use_container_width=True,
                        hide_index=True
                    )

            # ── Drug-specific risk table ───────────────────
            with st.expander(f" {drug} — Phase 2 ADR Signal Breakdown (ROR)"):
                st.caption(
                    "These ROR values come from your Phase 2 FAERS disproportionality "
                    "analysis. ROR > 2 with n ≥ 3 = confirmed pharmacovigilance signal."
                )
                ror_df = pd.DataFrame([
                    {"ADR Category":    "Hepatotoxicity",
                     "ROR":             risks['drug_risk_hepatotoxicity'],
                     "Signal Strength": _ror_label(risks['drug_risk_hepatotoxicity'])},
                    {"ADR Category":    "Nephrotoxicity",
                     "ROR":             risks['drug_risk_nephrotoxicity'],
                     "Signal Strength": _ror_label(risks['drug_risk_nephrotoxicity'])},
                    {"ADR Category":    "Bone / Tooth",
                     "ROR":             risks['drug_risk_bone_density_decreas'],
                     "Signal Strength": _ror_label(risks['drug_risk_bone_density_decreas'])},
                    {"ADR Category":    "Hematologic",
                     "ROR":             risks['drug_risk_haematologic_toxicity'],
                     "Signal Strength": _ror_label(risks['drug_risk_haematologic_toxicity'])},
                    {"ADR Category":    "Tooth Loss (specific)",
                     "ROR":             risks['drug_risk_tooth_loss'],
                     "Signal Strength": _ror_label(risks['drug_risk_tooth_loss'])},
                ])
                st.dataframe(ror_df.style.format({"ROR": "{:.1f}"}),
                             use_container_width=True, hide_index=True)

            # ── Clinical Recommendations ───────────────────
            section("Clinical Recommendations")
            high_risks   = [d['Category'] for d in risk_data if d['Probability'] > 50]
            medium_risks = [d['Category'] for d in risk_data if 30 < d['Probability'] <= 50]

            if high_risks:
                st.markdown(
                    f"<div class='nb-card coral'>"
                    f"<h4>Action Required</h4>"
                    f"<p>High risk for "
                    f"<strong>{', '.join(high_risks)}</strong>. "
                    f"Consider alternative therapy or enhanced monitoring.</p>"
                    f"</div>",
                    unsafe_allow_html=True
                )
                _render_monitoring_protocols(high_risks)

            if medium_risks:
                st.markdown(
                    f"<div class='nb-card yellow'>"
                    f"<h4>Moderate Risk</h4>"
                    f"<p>"
                    f"<strong>{', '.join(medium_risks)}</strong>. "
                    f"Implement standard monitoring protocols.</p>"
                    f"</div>",
                    unsafe_allow_html=True
                )

            if not high_risks and not medium_risks:
                st.markdown(
                    "<div class='nb-card mint'>"
                    "<h4>Low Risk Profile</h4>"
                    "<p>No high-risk categories detected. "
                    "Proceed with standard monitoring protocols.</p>"
                    "</div>",
                    unsafe_allow_html=True
                )
        else:
            # Placeholder before prediction
            organs = [("orange", "LV", "Liver", "Hepatotoxicity"),
                      ("sky",    "KD", "Kidney", "Nephrotoxicity"),
                      ("violet", "BN", "Bone", "Bone / Tooth"),
                      ("pink",   "BL", "Blood", "Hematologic"),
                      ("mint",   "NR", "Nerves", "Neurologic")]
            organ_html = "".join(
                f"<div class='nb-card {c}' style='margin:0;'><div class='nb-organ'>"
                f"<span class='ico'>{ab}</span><div><h4 style='margin:0 !important;'>{t}</h4>"
                f"<p style='font-size:0.85rem;font-weight:600;'>{sub}</p></div></div></div>"
                for c, ab, t, sub in organs
            )
            st.markdown(
                "<div class='nb-card' style='padding:1.6rem;border-width:2px;'>"
                "<span class='k' style='color:var(--lime);opacity:1;'>Get started</span>"
                "<h4 style='font-size:1.6rem !important;margin-top:0.3rem !important;'>Enter patient details</h4>"
                "<p style='color:var(--muted) !important;font-size:1.02rem;'>Complete the form and select "
                "<b style='color:var(--lime);'>Calculate Risk Profile</b> to generate a risk "
                "assessment across five organ systems.</p></div>"
                "<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));"
                f"gap:1rem;margin-bottom:1.4rem;'>{organ_html}</div>",
                unsafe_allow_html=True
            )
            with st.expander("What's new in this version?"):
                st.markdown("""
**Drug-specific ADR risk scores** (replacing polypharmacy count):
- Each drug now carries its actual ROR from Phase 2 FAERS analysis
- e.g. Tenofovir has ROR = 2,596 for tooth loss

**Concomitant drug interaction layer:**
- Select co-medications to see amplified risk scores
- Based on published pharmacological mechanisms:
  - Tenofovir + Furosemide → additive nephrotoxicity
  - Tenofovir + Metformin → shared mitochondrial stress pathway
  - Tenofovir + Prednisone → compounded bone density loss

**Temporal validation (2020–2022 train, 2023–2024 test):**
- Nephrotoxicity AUC: 0.951
- Bone/Tooth AUC: 0.973
""")


# ═════════════════════════════════════════════════════════════
# TAB 2 — VALIDATION
# ═════════════════════════════════════════════════════════════
with tab_validation:
    section("Model Validation Results", "violet")
    st.markdown(
        "Comprehensive validation showing how the model performs on "
        "**future unseen data** and how upgraded features compare."
    )

    v_tab1, v_tab2, v_tab3 = st.tabs([
        "Temporal Validation",
        "Feature Upgrade",
        "Population Risk Flags",
    ])

    # ── Temporal Validation ────────────────────────────────────────────────────
    with v_tab1:
        section("Trained on 2020–2022 · Tested on 2023–2024")
        st.info(
            "**What this means:** The model was trained only on historical FAERS reports "
            "(94,200 patients) and then tested on a completely separate future period "
            "(54,946 patients) it had never seen — exactly how it would work in "
            "real clinical deployment."
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mean AUC",           "0.881", help="Average across all 5 ADR types")
        c2.metric("Nephrotoxicity AUC", "0.951", "Recall 83.9%")
        c3.metric("Bone/Tooth AUC",     "0.973", "Recall 94.7%")
        c4.metric("Training patients",  "94,200", "2020–2022")

        st.markdown("---")

        # AUC chart
        fig_auc, ax_auc = plt.subplots(figsize=(9, 4))
        colors_auc = [LIME if v >= 0.9 else VIOLET if v >= 0.8 else SKY
                      for v in TEMPORAL_RESULTS['AUC']]
        bars = ax_auc.bar(TEMPORAL_RESULTS['ADR'], TEMPORAL_RESULTS['AUC'],
                          color=colors_auc, edgecolor=INK, linewidth=2.5)
        ax_auc.set_ylim(0.75, 1.02)
        ax_auc.set_ylabel('AUC', fontweight='bold')
        ax_auc.set_title('AUC by ADR Type — Temporal Validation (2023–2024 test set)',
                         fontweight='bold', pad=12)
        ax_auc.axhline(0.80, color=TEXT, linestyle='--', linewidth=2,
                       label='Min. threshold (0.80)')
        ax_auc.legend(fontsize=9)
        for bar, val in zip(bars, TEMPORAL_RESULTS['AUC']):
            ax_auc.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.004,
                        f'{val:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
        sns.despine(ax=ax_auc)
        ax_auc.grid(axis='y', alpha=0.3, linestyle='--')
        st.pyplot(fig_auc, use_container_width=True)
        plt.close()

        # Recall chart
        fig_rec, ax_rec = plt.subplots(figsize=(9, 4))
        colors_rec = [MINT if v >= 0.8 else YELLOW if v >= 0.4 else PINK
                      for v in TEMPORAL_RESULTS['Recall']]
        bars_r = ax_rec.bar(TEMPORAL_RESULTS['ADR'], TEMPORAL_RESULTS['Recall'],
                            color=colors_rec, edgecolor=INK, linewidth=2.5)
        ax_rec.set_ylim(0, 1.15)
        ax_rec.set_ylabel('Recall', fontweight='bold')
        ax_rec.set_title('Recall (Clinical Catch Rate) — How many real ADR cases are caught',
                         fontweight='bold', pad=12)
        ax_rec.axhline(0.80, color=CORAL, linestyle='--', linewidth=2.5,
                       label='Target recall (80%)')
        ax_rec.legend(fontsize=9)
        for bar, val in zip(bars_r, TEMPORAL_RESULTS['Recall']):
            ax_rec.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{val:.1%}', ha='center', va='bottom', fontweight='bold', fontsize=10)
        sns.despine(ax=ax_rec)
        ax_rec.grid(axis='y', alpha=0.3, linestyle='--')
        st.pyplot(fig_rec, use_container_width=True)
        plt.close()

        section("Complete Results", "plain")
        st.dataframe(
            TEMPORAL_RESULTS.style
                .background_gradient(subset=['AUC', 'Recall'], cmap='YlGn', vmin=0, vmax=1.4)
                .format({'AUC': '{:.3f}', 'Recall': '{:.3f}',
                         'Precision': '{:.3f}', 'F1': '{:.3f}'}),
            use_container_width=True, hide_index=True
        )

        st.success(
            "**Why temporal validation matters:** Standard cross-validation shuffles "
            "data randomly — the model can accidentally 'see' future reports during "
            "training. Temporal validation is the honest version: train on the past, "
            "test on the future. Nephrotoxicity and Bone/Tooth generalise strongly. "
            "Hepatotoxicity and Neurologic are harder to predict and would benefit "
            "from additional clinical features in future work."
        )

    # ── Feature Upgrade ────────────────────────────────────────────────────────
    with v_tab2:
        section("From Polypharmacy Count → Drug-Specific ADR Risk")

        col_old, col_new = st.columns(2)
        with col_old:
            section("Old Approach", "plain")
            st.code("polypharmacy_count = 5", language="text")
            st.markdown(
                "Treats aspirin and cisplatin as identical.  \n"
                "No information about which drugs or their toxicity profiles."
            )
        with col_new:
            section("New Approach", "mint")
            st.code(
                "drug_risk_nephrotoxicity     = 28.4\n"
                "drug_risk_tooth_loss         = 2596\n"
                "concomitant_risk_nephrotox   = 3.0\n"
                "has_nephrotoxic_comedication = 1",
                language="text"
            )
            st.markdown(
                "Encodes **pharmacovigilance signal strength** from Phase 2.  \n"
                "Mirrors how a clinical pharmacologist reasons."
            )

        st.markdown("---")

        fig_comp, ax_comp = plt.subplots(figsize=(9, 4))
        short_labels = ['A: Polypharmacy\ncount', 'B: + HBV drug\nrisk', 'C: + Concomitant\ndrug risk']
        comp_colors  = [SKY, VIOLET, LIME]
        bars_c = ax_comp.bar(short_labels, FEATURE_COMPARISON['AUC'],
                             color=comp_colors, edgecolor=INK, linewidth=2.5)
        ax_comp.set_ylim(0.975, 0.983)
        ax_comp.set_ylabel('AUC (5-fold CV)', fontweight='bold')
        ax_comp.set_title('Model AUC by Feature Set (5-fold cross-validation)',
                          fontweight='bold', pad=12)
        for bar, val in zip(bars_c, FEATURE_COMPARISON['AUC']):
            ax_comp.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.00008,
                         f'{val:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=11)
        sns.despine(ax=ax_comp)
        ax_comp.grid(axis='y', alpha=0.3, linestyle='--')
        st.pyplot(fig_comp, use_container_width=True)
        plt.close()

        col_m1, col_m2 = st.columns(2)
        col_m1.metric("Polypharmacy count AUC",    "0.904", "baseline")
        col_m2.metric("Drug-specific risk AUC",    "0.922", "+1.83%")

        st.markdown("---")
        section("What Each New Feature Captures", "plain")
        st.dataframe(pd.DataFrame({
            'Feature': [
                'drug_risk_nephrotoxicity',
                'drug_risk_tooth_loss',
                'concomitant_risk_nephrotoxicity',
                'concomitant_risk_hepatotoxicity',
                'has_nephrotoxic_comedication',
                'has_diabetes_comedication',
            ],
            'Example (Tenofovir patient + Furosemide)': [
                '28.4 — ROR from FAERS Phase 2',
                '2596 — our novel finding (confirmed from 1 case report → 10k+ patients)',
                '3.0 — Furosemide amplifies renal tubular toxicity',
                '2.5 — Metformin shares mitochondrial Complex I pathway',
                '1 (Yes) — binary flag for Streamlit display',
                '1 (Yes) — binary flag for diabetes co-medication',
            ],
        }), use_container_width=True, hide_index=True)

    # ── Population Risk Flags ──────────────────────────────────────────────────
    with v_tab3:
        section("Co-medication Risk in Your FAERS Cohort (441,915 patients)")

        flag_df = pd.DataFrame({
            'Co-medication Risk':     [
                'Nephrotoxic (diuretics, NSAIDs, aminoglycosides)',
                'Hepatotoxic (metformin, statins, antituberculars)',
                'Bone-risk (corticosteroids, PPIs, anticonvulsants)',
                'Dental-risk (PPIs, SSRIs, Ca-channel blockers)',
                'Diabetes medication',
            ],
            'Patients': [94251, 72505, 133306, 70610, 17784],
            'Percentage': [21.3, 16.4, 30.2, 16.0, 4.0],
        })

        fig_flags, ax_flags = plt.subplots(figsize=(10, 5))
        sorted_df   = flag_df.sort_values('Patients')
        flag_colors = [MINT, SKY, PINK, VIOLET, LIME][:len(sorted_df)]
        bars_f = ax_flags.barh(sorted_df['Co-medication Risk'], sorted_df['Patients'],
                               color=flag_colors, edgecolor=INK, linewidth=2.5)
        ax_flags.set_xlabel('Number of Patients', fontweight='bold')
        ax_flags.set_title('Patients with Clinically Significant Co-medication Risk Flags',
                           fontweight='bold', pad=12)
        max_val = sorted_df['Patients'].max()
        for bar, (_, row) in zip(bars_f, sorted_df.iterrows()):
            ax_flags.text(bar.get_width() + max_val * 0.01, bar.get_y() + bar.get_height()/2,
                          f"{int(row['Patients']):,}  ({row['Percentage']:.1f}%)",
                          va='center', fontsize=9, fontweight='bold')
        ax_flags.set_xlim(0, max_val * 1.25)
        sns.despine(ax=ax_flags)
        ax_flags.grid(axis='x', alpha=0.3, linestyle='--')
        st.pyplot(fig_flags, use_container_width=True)
        plt.close()

        c1, c2, c3 = st.columns(3)
        c1.metric("Nephrotoxic co-med",  "94,251",  "21.3% of cohort")
        c2.metric("Hepatotoxic co-med",  "72,505",  "16.4% of cohort")
        c3.metric("Bone-risk co-med",    "133,306", "30.2% of cohort")

        st.warning(
            "**Clinical implication:** 1 in 5 HBV patients are on co-medications "
            "that independently amplify nephrotoxicity risk. 30% are on medications "
            "that compound bone density loss — a major concern for long-term Tenofovir "
            "users. These patients would not have been flagged by polypharmacy count alone."
        )

        st.markdown("---")
        section("Risk Amplification Example", "plain")
        st.markdown("""
| Patient Scenario | Base ADR Risk | Co-medication | Amplified Risk | Mechanism |
|---|---|---|---|---|
| Tenofovir only | Nephrotoxicity ROR = 28 | — | Baseline | — |
| Tenofovir + Furosemide | Nephrotoxicity ROR = 28 | ×3.0 | **High** | Both impair renal tubular function |
| Tenofovir + Metformin | Hepatotoxicity ROR = 43 | ×2.5 | **High** | Shared mitochondrial Complex I stress |
| Tenofovir + Prednisone | Bone ROR = 514 | ×3.5 | **Very High** | Glucocorticoid + TDF bone loss |
""")


# ─────────────────────────────────────────────────────────────
# DISCLAIMER
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="nb-footer">
<p><b>Disclaimer:</b> Research and educational purposes only. Does NOT replace professional
medical judgment. Model optimised for high sensitivity (88% recall / 33% precision) —
may over-predict risk to avoid missing true cases.</p>
<p><b>Model Performance (cross-validation):</b> Mean AUC 0.922 (range 0.859–0.975) ·
Temporal validation mean AUC 0.881 (trained 2020–2022, tested 2023–2024) ·
Training data: FDA FAERS 2020–2024, 169,565 patients</p>
<p style="margin:0;"><b>Feature Upgrade:</b> Drug-specific ADR risk (from Phase 2 FAERS ROR analysis) +
Concomitant drug interaction layer replaced generic polypharmacy count. AUC improvement: +1.83%.</p>
</div>
""", unsafe_allow_html=True)
