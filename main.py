import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import joblib
import io
import json
import hashlib

from sklearn.datasets import load_iris

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    cross_val_score
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    OneHotEncoder
)

from sklearn.impute import SimpleImputer

from sklearn.inspection import permutation_importance

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="ML AutoPilot",
    page_icon="🤖",
    layout="wide"
)


# =====================================================
# 2. THEME: PLOTLY TEMPLATE (DARK, HIGH CONTRAST)
# =====================================================

TEXT_COLOR = "#E6EAF2"
MUTED_COLOR = "#AEB8CC"
GRID_COLOR = "#232A3A"
ACCENT = "#5B8CFF"
PANEL = "#0D111A"

pio.templates["autopilot"] = go.layout.Template(
    pio.templates["plotly_dark"]
)

pio.templates["autopilot"].layout.update(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor=PANEL,
    font=dict(
        family="Inter, Segoe UI, sans-serif",
        color=TEXT_COLOR,
        size=13
    ),
    title=dict(font=dict(color="#FFFFFF", size=18)),
    colorway=[
        "#5B8CFF",
        "#22D3A5",
        "#F5B544",
        "#FF6B8A",
        "#A78BFA",
        "#38BDF8"
    ],
    xaxis=dict(
        gridcolor=GRID_COLOR,
        zerolinecolor=GRID_COLOR,
        linecolor="#2F3850",
        tickfont=dict(color=TEXT_COLOR),
        title=dict(font=dict(color=MUTED_COLOR))
    ),
    yaxis=dict(
        gridcolor=GRID_COLOR,
        zerolinecolor=GRID_COLOR,
        linecolor="#2F3850",
        tickfont=dict(color=TEXT_COLOR),
        title=dict(font=dict(color=MUTED_COLOR))
    ),
    legend=dict(font=dict(color=TEXT_COLOR)),
    coloraxis=dict(colorbar=dict(tickfont=dict(color=TEXT_COLOR)))
)

pio.templates.default = "autopilot"

PLOT_TEMPLATE = "autopilot"

# Colour scale used for heatmaps that need to look good on dark
HEATMAP_SEQUENTIAL = [
    [0.0, "#101827"],
    [0.5, "#2B4FA8"],
    [1.0, "#8FB0FF"]
]


def show_chart(fig):

    # theme=None stops Streamlit from overriding our dark template
    st.plotly_chart(
        fig,
        use_container_width=True,
        theme=None
    )


def choice(container, label, options, **kwargs):

    # Option buttons (radio) are always readable on dark backgrounds.
    # Very long lists fall back to a normal dropdown.

    options = list(options)

    if len(options) <= 12:
        return container.radio(
            label,
            options,
            horizontal=True,
            **kwargs
        )

    return container.selectbox(
        label,
        options,
        **kwargs
    )


def show_table(data):

    # Renders a dark, always-readable HTML table (does not depend
    # on Streamlit's canvas-based dataframe theme)

    if isinstance(data, pd.Series):
        data = data.to_frame()

    table = data.copy()

    show_index = not isinstance(table.index, pd.RangeIndex)

    try:
        table = table.round(4)
    except Exception:
        pass

    html = table.to_html(
        classes="ap-table",
        border=0,
        index=show_index,
        justify="left",
        na_rep="NaN"
    ).replace("\n", "")

    st.markdown(
        f'<div class="ap-table-wrap">{html}</div>',
        unsafe_allow_html=True
    )


# =====================================================
# 3. CUSTOM CSS (DARK PROFESSIONAL THEME)
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg: #05070D;
    --panel: #0D111A;
    --panel-2: #121826;
    --border: #232A3A;
    --border-strong: #2F3850;
    --text: #E6EAF2;
    --text-strong: #FFFFFF;
    --muted: #AEB8CC;
    --accent: #5B8CFF;
    --accent-hover: #7AA2FF;
}

/* ---------- Base ---------- */

html, body, .stApp {
    font-family: 'Inter', 'Segoe UI', sans-serif;
}

.stApp {
    background:
        radial-gradient(1100px 600px at 90% 105%, rgba(45, 80, 190, 0.28), transparent 60%),
        radial-gradient(900px 500px at 0% -10%, rgba(45, 80, 190, 0.14), transparent 60%),
        radial-gradient(circle at 1px 1px, rgba(255, 255, 255, 0.045) 1px, transparent 0) 0 0 / 28px 28px,
        var(--bg);
    color: var(--text);
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stHeader"] * {
    color: var(--text) !important;
}

.block-container {
    padding-top: 2.5rem;
    padding-bottom: 3rem;
    max-width: 1280px;
}

/* ---------- Typography ---------- */

h1, h2, h3, h4, h5, h6,
[data-testid="stHeading"] *,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3 {
    color: var(--text-strong) !important;
    font-family: 'Inter', sans-serif !important;
    letter-spacing: -0.01em;
}

p, li, span, div, label,
[data-testid="stMarkdownContainer"],
[data-testid="stMarkdownContainer"] p,
[data-testid="stText"] {
    color: var(--text);
}

strong, b {
    color: var(--text-strong) !important;
}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] * {
    color: var(--muted) !important;
}

hr {
    border-color: var(--border) !important;
}

.main-title {
    color: var(--text-strong);
    font-size: 36px;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin-bottom: 0;
}

/* ---------- Sidebar ---------- */

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #080B14 0%, #0B1020 100%);
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] * {
    color: var(--text) !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: var(--text-strong) !important;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    padding: 6px 10px;
    border-radius: 8px;
    transition: background 0.15s ease;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: rgba(91, 140, 255, 0.12);
}

[data-testid="stSidebar"] [role="radiogroup"] label p {
    color: var(--text) !important;
    font-size: 15px;
}

[data-testid="stSidebar"] [data-testid="stAlert"] {
    background-color: #111B33 !important;
    border: 1px solid #2A3A66 !important;
    border-radius: 10px !important;
}

[data-testid="stSidebar"] [data-testid="stAlert"] * {
    color: var(--text-strong) !important;
}

/* ---------- Widget labels ---------- */

[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label {
    color: var(--muted) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 12.5px !important;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    font-weight: 500;
}

/* ---------- Inputs, selects, number inputs ---------- */

div[data-baseweb="input"],
div[data-baseweb="base-input"],
div[data-baseweb="select"] > div,
[data-testid="stNumberInputContainer"] {
    background-color: var(--panel) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 10px !important;
}

div[data-baseweb="input"]:focus-within,
div[data-baseweb="select"] > div:focus-within,
[data-testid="stNumberInputContainer"]:focus-within {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 1px var(--accent) !important;
}

input, textarea,
div[data-baseweb="select"] input,
div[data-baseweb="select"] span,
div[data-baseweb="select"] div {
    color: var(--text-strong) !important;
    -webkit-text-fill-color: var(--text-strong) !important;
    font-weight: 500;
}

div[data-baseweb="select"] svg,
[data-testid="stNumberInput"] button svg {
    fill: var(--text) !important;
    color: var(--text) !important;
}

[data-testid="stNumberInput"] button {
    background-color: transparent !important;
    color: var(--text-strong) !important;
    border: none !important;
}

[data-testid="stNumberInput"] button:hover {
    background-color: rgba(91, 140, 255, 0.18) !important;
}

/* Dropdown menu (rendered in a popover) */

div[data-baseweb="popover"],
div[data-baseweb="popover"] > div,
div[data-baseweb="menu"],
ul[role="listbox"] {
    background-color: var(--panel-2) !important;
    border: 1px solid var(--border-strong);
    border-radius: 10px !important;
}

ul[role="listbox"] li,
div[data-baseweb="menu"] li {
    background-color: var(--panel-2) !important;
    color: var(--text-strong) !important;
}

ul[role="listbox"] li *,
div[data-baseweb="menu"] li * {
    color: var(--text-strong) !important;
}

ul[role="listbox"] li:hover,
ul[role="listbox"] li[aria-selected="true"],
div[data-baseweb="menu"] li:hover {
    background-color: #1C2B52 !important;
}

/* ---------- Slider ---------- */

[data-testid="stSlider"] [data-testid="stTickBarMin"],
[data-testid="stSlider"] [data-testid="stTickBarMax"],
[data-testid="stSlider"] [data-testid="stSliderThumbValue"],
[data-testid="stSlider"] div {
    color: var(--text-strong) !important;
}

[data-testid="stSlider"] [role="slider"] {
    background-color: var(--accent) !important;
    box-shadow: 0 0 0 4px rgba(91, 140, 255, 0.25);
}

/* ---------- Buttons ---------- */

.stButton > button,
.stDownloadButton > button,
[data-testid="stFileUploaderDropzone"] button {
    background: linear-gradient(180deg, #6A97FF 0%, #4F80F5 100%);
    color: #FFFFFF !important;
    border: none;
    border-radius: 10px;
    padding: 9px 24px;
    font-weight: 600;
    font-family: 'Inter', sans-serif;
    box-shadow: 0 4px 14px rgba(79, 128, 245, 0.28);
    transition: all 0.15s ease;
}

.stButton > button p,
.stDownloadButton > button p,
[data-testid="stFileUploaderDropzone"] button span {
    color: #FFFFFF !important;
    font-weight: 600;
}

.stButton > button:hover,
.stDownloadButton > button:hover,
[data-testid="stFileUploaderDropzone"] button:hover {
    background: linear-gradient(180deg, #7FA6FF 0%, #5B8CFF 100%);
    color: #FFFFFF !important;
    transform: translateY(-1px);
    box-shadow: 0 6px 18px rgba(91, 140, 255, 0.4);
}

.stButton > button:focus,
.stDownloadButton > button:focus {
    outline: 2px solid #A9C3FF;
    outline-offset: 2px;
    color: #FFFFFF !important;
}

/* ---------- File uploader ---------- */

[data-testid="stFileUploaderDropzone"] {
    background-color: var(--panel) !important;
    border: 1px dashed var(--border-strong) !important;
    border-radius: 12px !important;
}

[data-testid="stFileUploaderDropzone"] *,
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span {
    color: var(--text) !important;
}

[data-testid="stFileUploaderDropzone"] button,
[data-testid="stFileUploaderDropzone"] button * {
    color: #FFFFFF !important;
}

/* ---------- Tabs ---------- */

[data-baseweb="tab-list"] {
    background: rgba(18, 24, 38, 0.85);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 6px 10px;
    gap: 6px;
}

button[data-baseweb="tab"] {
    background: transparent !important;
    border-radius: 8px;
    padding: 10px 18px;
}

button[data-baseweb="tab"] p {
    color: var(--muted) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 13px !important;
    font-weight: 500;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

button[data-baseweb="tab"]:hover p {
    color: var(--text-strong) !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    background: rgba(91, 140, 255, 0.16) !important;
}

button[data-baseweb="tab"][aria-selected="true"] p {
    color: var(--text-strong) !important;
    font-weight: 600;
}

[data-baseweb="tab-highlight"] {
    background-color: var(--accent) !important;
    height: 2px !important;
}

[data-baseweb="tab-border"] {
    background-color: transparent !important;
}

/* ---------- Metrics ---------- */

[data-testid="stMetric"] {
    background: linear-gradient(180deg, var(--panel-2) 0%, var(--panel) 100%);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px 18px;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] * {
    color: var(--muted) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 12px !important;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}

[data-testid="stMetricValue"],
[data-testid="stMetricValue"] * {
    color: var(--text-strong) !important;
    font-weight: 700;
}

/* ---------- Alerts ---------- */

[data-testid="stAlert"] {
    background-color: #111827 !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 12px !important;
}

[data-testid="stAlert"] *,
[data-testid="stAlert"] p {
    color: var(--text-strong) !important;
}

/* ---------- Tables / dataframes ---------- */

[data-testid="stDataFrame"],
[data-testid="stTable"] {
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
}

[data-testid="stTable"] th {
    background-color: var(--panel-2) !important;
    color: var(--text-strong) !important;
}

[data-testid="stTable"] td {
    background-color: var(--panel) !important;
    color: var(--text) !important;
}

/* ---------- Code / JSON blocks ---------- */

[data-testid="stCode"],
[data-testid="stCode"] pre,
pre, code {
    background-color: var(--panel) !important;
    color: #CFE0FF !important;
    border-radius: 10px;
    font-family: 'JetBrains Mono', monospace !important;
}

[data-testid="stCode"] {
    border: 1px solid var(--border);
}

/* ---------- Progress & spinner ---------- */

[data-testid="stProgress"] > div > div > div {
    background-color: var(--accent) !important;
}

[data-testid="stSpinner"] *,
[data-testid="stSpinner"] p {
    color: var(--text) !important;
}

/* ---------- Plotly containers ---------- */

[data-testid="stPlotlyChart"] {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 8px;
}

/* ---------- Scrollbars ---------- */

::-webkit-scrollbar {
    width: 10px;
    height: 10px;
}

::-webkit-scrollbar-track {
    background: var(--bg);
}

::-webkit-scrollbar-thumb {
    background: #2A3350;
    border-radius: 8px;
}

/* ---------- Native controls dark ---------- */

:root {
    color-scheme: dark;
}

/* ---------- Custom HTML tables (always visible) ---------- */

.ap-table-wrap {
    max-height: 460px;
    overflow: auto;
    border: 1px solid var(--border-strong);
    border-radius: 12px;
    background: var(--panel);
    margin-bottom: 1rem;
}

.ap-table-wrap table.ap-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 14px;
    background: var(--panel);
    color: #FFFFFF;
}

.ap-table-wrap table.ap-table thead th {
    position: sticky;
    top: 0;
    z-index: 1;
    background: #16203A !important;
    color: #FFFFFF !important;
    text-align: left !important;
    padding: 10px 14px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 12.5px;
    font-weight: 600;
    white-space: nowrap;
    border-bottom: 1px solid var(--border-strong);
}

.ap-table-wrap table.ap-table tbody th {
    background: #101827 !important;
    color: #CFE0FF !important;
    text-align: left !important;
    padding: 9px 14px;
    font-weight: 600;
    white-space: nowrap;
    border-bottom: 1px solid #1B2232;
}

.ap-table-wrap table.ap-table tbody td {
    background: transparent !important;
    color: #E6EAF2 !important;
    padding: 9px 14px;
    white-space: nowrap;
    border-bottom: 1px solid #1B2232;
}

.ap-table-wrap table.ap-table tbody tr:hover td,
.ap-table-wrap table.ap-table tbody tr:hover th {
    background: rgba(91, 140, 255, 0.12) !important;
}

/* ---------- Uploaded file chip, tooltips ---------- */

[data-testid="stFileUploaderFile"],
[data-testid="stFileUploaderFile"] > div {
    background-color: var(--panel-2) !important;
    border-radius: 10px;
}

[data-testid="stFileUploaderFile"] *,
[data-testid="stFileUploaderFileName"] {
    color: var(--text-strong) !important;
}

[data-testid="stTooltipContent"],
div[data-baseweb="tooltip"] div {
    background-color: var(--panel-2) !important;
    color: var(--text-strong) !important;
}

[data-testid="stExpander"] details,
[data-testid="stExpander"] summary {
    background-color: var(--panel) !important;
    color: var(--text-strong) !important;
}

/* =====================================================
   FORCE DARK ON EVERY WIDGET (works even when the app
   runs on Streamlit's default light theme)
   ===================================================== */

html body .stApp [data-baseweb="select"],
html body .stApp [data-baseweb="select"] *,
html body .stApp [data-baseweb="input"],
html body .stApp [data-baseweb="input"] *,
html body .stApp [data-baseweb="base-input"],
html body .stApp [data-baseweb="base-input"] *,
html body .stApp [data-baseweb="textarea"],
html body .stApp [data-baseweb="textarea"] *,
html body .stApp [data-testid="stNumberInputContainer"],
html body .stApp [data-testid="stNumberInputContainer"] * {
    background-color: #0D111A !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

html body .stApp [data-baseweb="select"] svg,
html body .stApp [data-baseweb="select"] svg *,
html body .stApp [data-testid="stNumberInputContainer"] svg,
html body .stApp [data-testid="stNumberInputContainer"] svg * {
    fill: #FFFFFF !important;
    color: #FFFFFF !important;
}

html body .stApp [data-baseweb="select"] > div {
    border: 1px solid #2F3850 !important;
    border-radius: 10px !important;
}

/* Dropdown list (opens in a popover layer) */

html body div[data-baseweb="popover"],
html body div[data-baseweb="popover"] *,
html body div[data-baseweb="menu"],
html body div[data-baseweb="menu"] *,
html body ul[role="listbox"],
html body ul[role="listbox"] *,
html body li[role="option"],
html body li[role="option"] * {
    background-color: #121826 !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

html body li[role="option"]:hover,
html body li[role="option"]:hover *,
html body li[role="option"][aria-selected="true"],
html body li[role="option"][aria-selected="true"] * {
    background-color: #1C2B52 !important;
}

/* Info / success / warning / error boxes */

html body .stApp [data-testid^="stAlert"],
html body .stApp [data-testid^="stAlert"] *,
html body .stApp div[role="alert"],
html body .stApp div[role="alert"] * {
    background-color: #111B33 !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

html body .stApp [data-testid^="stAlert"],
html body .stApp div[role="alert"] {
    border: 1px solid #2F3850 !important;
    border-left: 4px solid #5B8CFF !important;
    border-radius: 12px !important;
}

html body .stApp [data-testid^="stAlert"] svg,
html body .stApp [data-testid^="stAlert"] svg * {
    fill: #8FB0FF !important;
    background-color: transparent !important;
}

/* Sliders, uploader, expanders */

html body .stApp [data-testid="stFileUploaderDropzone"],
html body .stApp [data-testid="stFileUploaderDropzoneInstructions"],
html body .stApp [data-testid="stFileUploaderDropzoneInstructions"] *,
html body .stApp [data-testid="stFileUploaderFile"],
html body .stApp [data-testid="stFileUploaderFile"] * {
    background-color: #0D111A !important;
    color: #FFFFFF !important;
}

html body .stApp [data-testid="stSlider"] [data-testid="stSliderThumbValue"],
html body .stApp [data-testid="stSlider"] [data-testid="stTickBarMin"],
html body .stApp [data-testid="stSlider"] [data-testid="stTickBarMax"] {
    background-color: transparent !important;
    color: #FFFFFF !important;
}

/* Buttons stay blue with white text (placed last so they win) */

html body .stApp .stButton > button,
html body .stApp .stDownloadButton > button,
html body .stApp [data-testid="stFileUploaderDropzone"] button {
    background: linear-gradient(180deg, #6A97FF 0%, #4F80F5 100%) !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

html body .stApp .stButton > button *,
html body .stApp .stDownloadButton > button *,
html body .stApp [data-testid="stFileUploaderDropzone"] button * {
    background: transparent !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

html body .stApp .stButton > button:hover,
html body .stApp .stDownloadButton > button:hover {
    background: linear-gradient(180deg, #7FA6FF 0%, #5B8CFF 100%) !important;
}

/* =====================================================
   SELECTBOX FIX (v3) - cover every possible wrapper
   ===================================================== */

html body .stApp [data-testid="stSelectbox"] [data-baseweb="select"],
html body .stApp [data-testid="stSelectbox"] [data-baseweb="select"] *,
html body .stApp [data-testid="stSelectbox"] [role="combobox"],
html body .stApp [data-testid="stSelectbox"] [role="combobox"] *,
html body .stApp [data-testid="stSelectbox"] div:has(> [data-baseweb="select"]),
html body .stApp [data-testid="stMultiSelect"] [data-baseweb="select"],
html body .stApp [data-testid="stMultiSelect"] [data-baseweb="select"] *,
html body .stApp div[data-baseweb="select"] > div,
html body .stApp div[data-baseweb="select"] > div > div,
html body .stApp div[data-baseweb="select"] > div > div > div {
    background-color: #0D111A !important;
    background-image: none !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    opacity: 1 !important;
}

html body .stApp [data-testid="stSelectbox"] [data-baseweb="select"] > div {
    border: 1px solid #2F3850 !important;
    border-radius: 10px !important;
    min-height: 48px;
}

html body .stApp [data-testid="stSelectbox"] [data-baseweb="select"] input {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

html body .stApp [data-testid="stSelectbox"] svg,
html body .stApp [data-testid="stSelectbox"] svg * {
    fill: #FFFFFF !important;
    color: #FFFFFF !important;
    background: transparent !important;
}

/* labels stay transparent */

html body .stApp [data-testid="stWidgetLabel"],
html body .stApp [data-testid="stWidgetLabel"] * {
    background-color: transparent !important;
    background-image: none !important;
}

/* ---------- Slider (blue instead of red) ---------- */

html body .stApp [data-testid="stSlider"] [role="slider"] {
    background-color: #5B8CFF !important;
    border-color: #5B8CFF !important;
}

/* ---------- Sidebar radio dots ---------- */

html body [data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {
    background-color: transparent !important;
}

/* =====================================================
   OPTION BUTTONS (replace dropdowns, always visible)
   ===================================================== */

html body [data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"],
html body section.main [data-testid="stRadio"] [role="radiogroup"] {
    gap: 10px;
    flex-wrap: wrap;
}

html body [data-testid="stMain"] [data-testid="stRadio"] label,
html body section.main [data-testid="stRadio"] label {
    background-color: #0D111A !important;
    border: 1px solid #2F3850;
    border-radius: 10px;
    padding: 9px 16px;
    margin: 0;
    cursor: pointer;
    transition: border-color 0.15s ease, background-color 0.15s ease;
}

html body [data-testid="stMain"] [data-testid="stRadio"] label:hover,
html body section.main [data-testid="stRadio"] label:hover {
    border-color: #5B8CFF;
    background-color: #131B2E !important;
}

html body [data-testid="stMain"] [data-testid="stRadio"] label:has(input:checked),
html body section.main [data-testid="stRadio"] label:has(input:checked) {
    border-color: #5B8CFF;
    background-color: #1C2B52 !important;
    box-shadow: 0 0 0 1px #5B8CFF;
}

html body [data-testid="stMain"] [data-testid="stRadio"] label p,
html body [data-testid="stMain"] [data-testid="stRadio"] label span,
html body [data-testid="stMain"] [data-testid="stRadio"] label div[data-testid="stMarkdownContainer"] *,
html body section.main [data-testid="stRadio"] label p,
html body section.main [data-testid="stRadio"] label div[data-testid="stMarkdownContainer"] * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    font-weight: 500;
    font-size: 15px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. SESSION STATE
# =====================================================

defaults = {
    "df": None,
    "model": None,
    "X_train": None,
    "X_test": None,
    "y_train": None,
    "y_test": None,
    "predictions": None,
    "task": None,
    "target": None,
    "model_name": None,
    "metrics": None,
    "best_params": None,
    "scaling": "StandardScaler",
    "encoding": "OneHotEncoder",
    "comparison_results": None,
    "dataset_source": None,
    "dataset_signature": None
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# =====================================================
# 5. HELPER FUNCTIONS
# =====================================================

def reset_model_results():

    st.session_state.model = None
    st.session_state.predictions = None
    st.session_state.metrics = None
    st.session_state.best_params = None
    st.session_state.comparison_results = None
    st.session_state.model_name = None


def reset_dataset_workflow():

    st.session_state.X_train = None
    st.session_state.X_test = None
    st.session_state.y_train = None
    st.session_state.y_test = None
    st.session_state.target = None
    st.session_state.task = None

    reset_model_results()


def load_dataset(df, source):

    st.session_state.df = df.copy()
    st.session_state.dataset_source = source

    reset_dataset_workflow()


def get_models(task):

    if task == "Classification":

        return {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Random Forest": RandomForestClassifier(random_state=42),
            "K-Nearest Neighbors": KNeighborsClassifier(),
            "Support Vector Machine": SVC()
        }

    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(random_state=42),
        "K-Nearest Neighbors": KNeighborsRegressor(),
        "Support Vector Machine": SVR()
    }


def build_model_pipeline(model, X_train):

    numeric_features = X_train.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    transformers = []

    scaling = st.session_state.get(
        "scaling",
        "StandardScaler"
    )

    encoding = st.session_state.get(
        "encoding",
        "OneHotEncoder"
    )

    # Numerical preprocessing

    if numeric_features:

        numeric_steps = [
            ("imputer", SimpleImputer(strategy="median"))
        ]

        if scaling == "StandardScaler":

            numeric_steps.append(
                ("scaler", StandardScaler())
            )

        elif scaling == "MinMaxScaler":

            numeric_steps.append(
                ("scaler", MinMaxScaler())
            )

        elif scaling == "RobustScaler":

            numeric_steps.append(
                ("scaler", RobustScaler())
            )

        numeric_pipeline = Pipeline(numeric_steps)

        transformers.append(
            ("numeric", numeric_pipeline, numeric_features)
        )

    # Categorical preprocessing

    if categorical_features:

        if encoding != "OneHotEncoder":

            raise ValueError(
                "Categorical columns require OneHotEncoder. "
                "Please choose OneHotEncoder."
            )

        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ])

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            )
        )

    if not transformers:

        raise ValueError(
            "No usable feature columns found."
        )

    preprocessor = ColumnTransformer(
        transformers=transformers
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])


def get_cv_value(task, y_train):

    if task == "Classification":

        min_class_count = int(
            y_train.value_counts().min()
        )

        return min(5, min_class_count)

    return min(5, len(y_train))


def get_identifier_columns(df, target):

    return [
        col for col in df.columns
        if col != target and (
            col.strip().lower() in [
                "id",
                "index",
                "row_id"
            ]
            or col.strip().lower().endswith("_id")
        )
    ]


# =====================================================
# 6. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("🤖 ML AutoPilot")

st.sidebar.markdown("---")

st.sidebar.subheader("ML Workflow")

steps = [
    "Upload Dataset",
    "EDA",
    "Data Cleaning",
    "Preprocessing",
    "Train-Test Split",
    "Model Selection",
    "Optimization",
    "Results",
    "Business Insights"
]

selected_step = st.sidebar.radio(
    "Navigate through the workflow",
    steps
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Machine Learning Automation Platform"
)

if st.session_state.df is not None:

    st.sidebar.success("Dataset Loaded")

    st.sidebar.caption(
        f"Source: {st.session_state.dataset_source}"
    )

else:

    st.sidebar.warning("Upload Dataset First")


# =====================================================
# 7. MAIN HEADER
# =====================================================

st.markdown(
    '<p class="main-title">🤖 ML AutoPilot</p>',
    unsafe_allow_html=True
)

st.subheader(
    "Automated Machine Learning Workflow"
)

st.write(
    "Upload, explore, clean, preprocess, train and optimize "
    "machine learning models through one platform."
)

st.divider()

st.header(selected_step)


# =====================================================
# 8. UPLOAD DATASET AND DEMO DATASET
# =====================================================

if selected_step == "Upload Dataset":

    st.subheader("Upload Your Dataset")

    st.write(
        "Choose your own CSV dataset or try our demo dataset."
    )

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"]
    )

    col1, col2 = st.columns(2)

    with col1:

        if uploaded_file is not None:

            file_bytes = uploaded_file.getvalue()

            signature = hashlib.md5(
                file_bytes
            ).hexdigest()

            if signature != st.session_state.dataset_signature:

                try:

                    df = pd.read_csv(
                        io.BytesIO(file_bytes)
                    )

                    if df.empty:

                        st.error(
                            "The uploaded dataset is empty."
                        )

                    else:

                        load_dataset(
                            df,
                            "Uploaded CSV"
                        )

                        st.session_state.dataset_signature = signature

                        st.success(
                            "Dataset uploaded successfully!"
                        )

                except Exception as e:

                    st.error(
                        f"Unable to read dataset: {e}"
                    )

    with col2:

        if st.button(
            "🌸 Load Demo Dataset",
            use_container_width=True
        ):

            iris = load_iris(as_frame=True)

            demo_df = iris.frame.drop(
                columns=["target"]
            ).copy()

            demo_df["Species"] = pd.Categorical.from_codes(
                iris.target,
                iris.target_names
            )

            load_dataset(
                demo_df,
                "Iris Demo Dataset"
            )

            st.session_state.dataset_signature = None

            st.success(
                "Demo dataset loaded successfully!"
            )

    if st.session_state.df is not None:

        df = st.session_state.df

        st.divider()

        st.subheader("Dataset Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Rows",
            df.shape[0]
        )

        col2.metric(
            "Total Columns",
            df.shape[1]
        )

        col3.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )

        st.caption(
            f"Current dataset: {st.session_state.dataset_source}"
        )

        st.subheader("Dataset Preview")

        show_table(
df.head(10)
        )

        st.subheader("Dataset Information")

        info_df = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Non-Null Count": df.notnull().sum().values
        })

        show_table(
info_df
        )

        st.subheader("Statistical Summary")

        show_table(
df.describe(include="all").transpose()
        )

        st.subheader("Missing Values Analysis")

        missing_df = pd.DataFrame({
            "Column": df.columns,
            "Missing Values": df.isnull().sum().values,
            "Missing Percentage": (
                df.isnull().mean().values * 100
            ).round(2)
        })

        show_table(
missing_df
        )


# =====================================================
# 9. EXPLORATORY DATA ANALYSIS
# =====================================================

elif selected_step == "EDA":

    if st.session_state.df is None:

        st.warning(
            "Please upload or load a demo dataset first."
        )

    else:

        df = st.session_state.df

        numeric_columns = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        tab1, tab2, tab3, tab4 = st.tabs([
            "Histogram",
            "Box Plot",
            "Scatter Plot",
            "Correlation Heatmap"
        ])

        with tab1:

            st.subheader("Distribution Analysis")

            if numeric_columns:

                column = choice(st, 
                    "Select Numerical Column",
                    numeric_columns,
                    key="hist"
                )

                fig = px.histogram(
                    df,
                    x=column,
                    marginal="box",
                    title=f"Distribution of {column}",
                    template=PLOT_TEMPLATE
                )

                show_chart(fig)

            else:

                st.warning(
                    "No numerical columns available."
                )

        with tab2:

            st.subheader("Outlier Analysis")

            if numeric_columns:

                column = choice(st, 
                    "Select Column",
                    numeric_columns,
                    key="box"
                )

                fig = px.box(
                    df,
                    y=column,
                    title=f"Box Plot of {column}",
                    template=PLOT_TEMPLATE
                )

                show_chart(fig)

            else:

                st.warning(
                    "No numerical columns available."
                )

        with tab3:

            st.subheader("Relationship Analysis")

            if len(numeric_columns) >= 2:

                col1, col2 = st.columns(2)

                x = choice(col1, 
                    "X-axis",
                    numeric_columns,
                    key="scatter_x"
                )

                y = choice(col2, 
                    "Y-axis",
                    numeric_columns,
                    index=1,
                    key="scatter_y"
                )

                fig = px.scatter(
                    df,
                    x=x,
                    y=y,
                    title=f"{x} vs {y}",
                    template=PLOT_TEMPLATE
                )

                show_chart(fig)

            else:

                st.warning(
                    "At least two numerical columns are required."
                )

        with tab4:

            st.subheader("Correlation Heatmap")

            if len(numeric_columns) >= 2:

                corr = df[numeric_columns].corr()

                fig = px.imshow(
                    corr,
                    text_auto=".2f",
                    color_continuous_scale="RdBu_r",
                    zmin=-1,
                    zmax=1,
                    title="Feature Correlation",
                    template=PLOT_TEMPLATE
                )

                show_chart(fig)

            else:

                st.warning(
                    "At least two numerical columns are required."
                )


# =====================================================
# 10. DATA CLEANING
# =====================================================

elif selected_step == "Data Cleaning":

    if st.session_state.df is None:

        st.warning(
            "Please upload a dataset first."
        )

    else:

        df = st.session_state.df.copy()

        st.subheader("Missing Values Analysis")

        missing_df = pd.DataFrame({
            "Column": df.columns,
            "Missing Values": df.isnull().sum().values
        })

        show_table(
missing_df
        )

        st.metric(
            "Total Missing Values",
            int(df.isnull().sum().sum())
        )

        st.divider()

        st.subheader("Handle Missing Values")

        numeric_cols = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_cols = df.select_dtypes(
            exclude=np.number
        ).columns.tolist()

        numeric_method = choice(st, 
            "Numerical Missing Value Method",
            ["Mean", "Median", "Mode", "Drop Rows"]
        )

        categorical_method = choice(st, 
            "Categorical Missing Value Method",
            ["Mode", "Drop Rows"]
        )

        if st.button("Handle Missing Values"):

            try:

                if numeric_method == "Drop Rows":

                    if numeric_cols:

                        df = df.dropna(
                            subset=numeric_cols
                        )

                else:

                    for col in numeric_cols:

                        if numeric_method == "Mean":

                            fill_value = df[col].mean()

                        elif numeric_method == "Median":

                            fill_value = df[col].median()

                        else:

                            mode = df[col].mode()

                            fill_value = (
                                mode.iloc[0]
                                if not mode.empty
                                else np.nan
                            )

                        df[col] = df[col].fillna(
                            fill_value
                        )

                if categorical_method == "Drop Rows":

                    if categorical_cols:

                        df = df.dropna(
                            subset=categorical_cols
                        )

                else:

                    for col in categorical_cols:

                        mode = df[col].mode()

                        if not mode.empty:

                            df[col] = df[col].fillna(
                                mode.iloc[0]
                            )

                st.session_state.df = df.copy()

                reset_dataset_workflow()

                st.success(
                    "Missing values handled successfully!"
                )

                st.rerun()

            except Exception as e:

                st.error(
                    f"Data cleaning failed: {e}"
                )

        st.divider()

        st.subheader("Duplicate Records")

        duplicates = df.duplicated().sum()

        st.metric(
            "Duplicate Rows",
            int(duplicates)
        )

        if st.button("Remove Duplicates"):

            df = df.drop_duplicates()

            st.session_state.df = df.copy()

            reset_dataset_workflow()

            st.success(
                "Duplicates removed successfully!"
            )

            st.rerun()

        st.divider()

        st.subheader("Cleaned Dataset Preview")

        show_table(
df.head(10)
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Remaining Rows",
            df.shape[0]
        )

        col2.metric(
            "Remaining Columns",
            df.shape[1]
        )

        st.download_button(
            "Download Cleaned Dataset",
            df.to_csv(index=False).encode("utf-8"),
            "cleaned_dataset.csv",
            "text/csv"
        )


# =====================================================
# 11. PREPROCESSING
# =====================================================

elif selected_step == "Preprocessing":

    if st.session_state.df is None:

        st.warning(
            "Please upload a dataset first."
        )

    else:

        df = st.session_state.df

        st.subheader("Data Preprocessing")

        st.write(
            "Choose the preprocessing options for your dataset."
        )

        numeric_cols = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_cols = df.select_dtypes(
            exclude=np.number
        ).columns.tolist()

        st.markdown(
            "**Numerical Columns:** "
            + (", ".join(map(str, numeric_cols)) if numeric_cols else "None")
        )

        st.markdown(
            "**Categorical Columns:** "
            + (", ".join(map(str, categorical_cols)) if categorical_cols else "None")
        )

        scaling_options = [
            "StandardScaler",
            "MinMaxScaler",
            "RobustScaler",
            "No Scaling"
        ]

        scaling = choice(st, 
            "Select Feature Scaling Method",
            scaling_options,
            index=scaling_options.index(
                st.session_state.scaling
            )
        )

        encoding_options = [
            "OneHotEncoder",
            "No Encoding"
        ]

        encoding = choice(st, 
            "Categorical Encoding",
            encoding_options,
            index=encoding_options.index(
                st.session_state.encoding
            )
        )

        st.info(
            "These settings will be applied automatically during "
            "model training using a preprocessing pipeline. "
            "This prevents data leakage."
        )

        if st.button("Save Preprocessing Settings"):

            st.session_state.scaling = scaling

            st.session_state.encoding = encoding

            st.success(
                "Preprocessing settings saved!"
            )


# =====================================================
# 12. TRAIN-TEST SPLIT
# =====================================================

elif selected_step == "Train-Test Split":

    if st.session_state.df is None:

        st.warning(
            "Please upload a dataset first."
        )

    else:

        df = st.session_state.df

        st.subheader("Train-Test Split")

        target = choice(st, 
            "Select Target Column",
            df.columns.tolist()
        )

        test_size = st.slider(
            "Test Data Percentage",
            min_value=10,
            max_value=40,
            value=20
        )

        random_state = st.number_input(
            "Random State",
            min_value=0,
            value=42
        )

        task = choice(st, 
            "Select Machine Learning Task",
            ["Classification", "Regression"]
        )

        st.write(
            "Training Data:",
            100 - test_size,
            "%"
        )

        st.write(
            "Testing Data:",
            test_size,
            "%"
        )

        if st.button("Prepare Train-Test Split"):

            if df[target].isnull().any():

                st.error(
                    "Target column contains missing values. Clean it first."
                )

            elif df[target].nunique() < 2:

                st.error(
                    "Target column must have at least two unique values."
                )

            elif (
                task == "Regression"
                and not pd.api.types.is_numeric_dtype(df[target])
            ):

                st.error(
                    "Regression requires a numerical target column."
                )

            else:

                id_columns = get_identifier_columns(
                    df,
                    target
                )

                X = df.drop(
                    columns=[target] + id_columns
                )

                y = df[target]

                if id_columns:

                    st.info(
                        f"Excluded identifier columns: {id_columns}"
                    )

                if X.shape[1] == 0:

                    st.error(
                        "Dataset must contain at least one feature."
                    )

                else:

                    stratify = None

                    if task == "Classification":

                        if y.value_counts().min() >= 2:

                            stratify = y

                    try:

                        X_train, X_test, y_train, y_test = train_test_split(
                            X,
                            y,
                            test_size=test_size / 100,
                            random_state=int(random_state),
                            stratify=stratify
                        )

                        st.session_state.X_train = X_train
                        st.session_state.X_test = X_test

                        st.session_state.y_train = y_train
                        st.session_state.y_test = y_test

                        st.session_state.target = target
                        st.session_state.task = task

                        reset_model_results()

                        st.success(
                            "Train-Test Split completed!"
                        )

                        col1, col2 = st.columns(2)

                        col1.metric(
                            "Training Rows",
                            X_train.shape[0]
                        )

                        col2.metric(
                            "Testing Rows",
                            X_test.shape[0]
                        )

                        st.markdown(
                            "**Features used for training:** "
                            + ", ".join(map(str, X.columns.tolist()))
                        )

                    except Exception as e:

                        st.error(
                            f"Split failed: {e}"
                        )


# =====================================================
# 13. MODEL SELECTION AND TRAINING
# =====================================================

elif selected_step == "Model Selection":

    if st.session_state.X_train is None:

        st.warning(
            "Complete Train-Test Split first."
        )

    else:

        task = st.session_state.task

        X_train = st.session_state.X_train

        y_train = st.session_state.y_train

        models = get_models(task)

        st.subheader("Model Comparison")

        st.write(
            "Compare different machine learning algorithms "
            "using cross-validation on the training dataset."
        )

        if st.button("Compare All Models"):

            cv = get_cv_value(
                task,
                y_train
            )

            if cv < 2:

                st.error(
                    "Not enough samples for cross-validation."
                )

            else:

                scoring = (
                    "accuracy"
                    if task == "Classification"
                    else "r2"
                )

                comparison_data = []

                progress = st.progress(0)

                try:

                    with st.spinner("Comparing models..."):

                        for index, (name, model) in enumerate(
                            models.items()
                        ):

                            pipeline = build_model_pipeline(
                                model,
                                X_train
                            )

                            scores = cross_val_score(
                                pipeline,
                                X_train,
                                y_train,
                                cv=cv,
                                scoring=scoring,
                                n_jobs=-1
                            )

                            comparison_data.append({

                                "Model": name,

                                "Average CV Score": round(
                                    scores.mean(),
                                    4
                                ),

                                "Standard Deviation": round(
                                    scores.std(),
                                    4
                                )
                            })

                            progress.progress(
                                (index + 1) / len(models)
                            )

                    comparison_df = pd.DataFrame(
                        comparison_data
                    )

                    comparison_df = comparison_df.sort_values(
                        by="Average CV Score",
                        ascending=False
                    ).reset_index(drop=True)

                    st.session_state.comparison_results = comparison_df

                    st.success(
                        "Model comparison completed!"
                    )

                except Exception as e:

                    st.error(
                        f"Model comparison failed: {e}"
                    )

        if st.session_state.comparison_results is not None:

            comparison_df = st.session_state.comparison_results

            st.subheader("Model Comparison Results")

            show_table(
comparison_df
        )

            best_model_name = comparison_df.iloc[0]["Model"]

            best_score = comparison_df.iloc[0]["Average CV Score"]

            st.success(
                f"Best performing model: {best_model_name}"
            )

            st.metric(
                "Best Average CV Score",
                f"{best_score:.4f}"
            )

            fig = px.bar(
                comparison_df,
                x="Model",
                y="Average CV Score",
                text="Average CV Score",
                title="Model Performance Comparison",
                template=PLOT_TEMPLATE
            )

            if task == "Classification":

                fig.update_yaxes(
                    range=[0, 1.05]
                )

            fig.update_traces(
                texttemplate="%{text:.4f}",
                textposition="outside",
                textfont=dict(color=TEXT_COLOR),
                cliponaxis=False,
                marker_color=ACCENT
            )

            fig.update_layout(
                xaxis_title="Machine Learning Model",
                yaxis_title="Average Cross-Validation Score",
                showlegend=False
            )

            show_chart(fig)

        st.divider()

        st.subheader("Train Your Selected Model")

        selected_model = choice(st, 
            "Choose Machine Learning Algorithm",
            list(models.keys())
        )

        if st.button("Train Model"):

            try:

                X_test = st.session_state.X_test

                y_test = st.session_state.y_test

                pipeline = build_model_pipeline(
                    models[selected_model],
                    X_train
                )

                with st.spinner("Training model..."):

                    pipeline.fit(
                        X_train,
                        y_train
                    )

                    predictions = pipeline.predict(
                        X_test
                    )

                st.session_state.model = pipeline

                st.session_state.predictions = predictions

                st.session_state.model_name = selected_model

                st.session_state.metrics = None

                st.session_state.best_params = None

                st.success(
                    "Model trained successfully!"
                )

                if task == "Classification":

                    accuracy = accuracy_score(
                        y_test,
                        predictions
                    )

                    st.metric(
                        "Model Accuracy",
                        f"{accuracy * 100:.2f}%"
                    )

                else:

                    mae = mean_absolute_error(
                        y_test,
                        predictions
                    )

                    st.metric(
                        "Mean Absolute Error",
                        round(mae, 4)
                    )

            except Exception as e:

                st.error(
                    f"Model training failed: {e}"
                )


# =====================================================
# 14. HYPERPARAMETER OPTIMIZATION
# =====================================================

elif selected_step == "Optimization":

    if st.session_state.model is None:

        st.warning(
            "Train a model first in Model Selection."
        )

    else:

        st.subheader("Hyperparameter Optimization")

        st.write(
            "GridSearchCV searches for the best model parameters."
        )

        model_name = st.session_state.model_name

        task = st.session_state.task

        param_grid = {}

        if model_name == "Logistic Regression":

            param_grid = {
                "model__C": [0.1, 1, 10]
            }

        elif model_name == "Linear Regression":

            param_grid = {}

        elif model_name == "Decision Tree":

            param_grid = {
                "model__max_depth": [
                    None,
                    3,
                    5,
                    10
                ]
            }

        elif model_name == "Random Forest":

            param_grid = {
                "model__n_estimators": [
                    50,
                    100
                ],
                "model__max_depth": [
                    None,
                    5,
                    10
                ]
            }

        elif model_name == "K-Nearest Neighbors":

            max_neighbors = min(
                7,
                len(st.session_state.X_train)
            )

            param_grid = {
                "model__n_neighbors": list(
                    range(
                        1,
                        max_neighbors + 1,
                        2
                    )
                )
            }

        elif model_name == "Support Vector Machine":

            param_grid = {
                "model__C": [
                    0.1,
                    1,
                    10
                ],
                "model__kernel": [
                    "linear",
                    "rbf"
                ]
            }

        if task == "Classification":

            min_class_count = int(
                st.session_state.y_train.value_counts().min()
            )

            cv = min(
                5,
                min_class_count
            )

            scoring = "accuracy"

        else:

            cv = min(
                5,
                len(st.session_state.y_train)
            )

            scoring = "r2"

        if st.button("Start GridSearchCV Optimization"):

            if not param_grid:

                st.error(
                    "No parameters available to optimize for this model."
                )

            elif cv < 2:

                st.error(
                    "Not enough training samples for cross-validation."
                )

            else:

                try:

                    with st.spinner(
                        "Optimizing model parameters..."
                    ):

                        grid = GridSearchCV(
                            st.session_state.model,
                            param_grid,
                            cv=cv,
                            scoring=scoring,
                            n_jobs=-1
                        )

                        grid.fit(
                            st.session_state.X_train,
                            st.session_state.y_train
                        )

                    st.session_state.model = grid.best_estimator_

                    st.session_state.predictions = (
                        grid.best_estimator_.predict(
                            st.session_state.X_test
                        )
                    )

                    st.session_state.best_params = grid.best_params_

                    st.session_state.metrics = None

                    st.success(
                        "Optimization completed!"
                    )

                    st.subheader("Best Parameters")

                    st.code(
                        json.dumps(
                            grid.best_params_,
                            indent=2,
                            default=str
                        ),
                        language="json"
                    )

                    st.metric(
                        "Best Cross Validation Score",
                        round(grid.best_score_, 4)
                    )

                except Exception as e:

                    st.error(
                        f"Optimization failed: {e}"
                    )


# =====================================================
# 15. RESULTS AND EVALUATION
# =====================================================

elif selected_step == "Results":

    if st.session_state.model is None:

        st.warning(
            "Train a model first to see results."
        )

    else:

        st.subheader("Model Evaluation Results")

        y_test = st.session_state.y_test

        predictions = st.session_state.predictions

        task = st.session_state.task

        st.write(
            "Selected Model:",
            st.session_state.model_name
        )

        # Classification results

        if task == "Classification":

            accuracy = accuracy_score(
                y_test,
                predictions
            )

            precision = precision_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )

            recall = recall_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )

            f1 = f1_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Accuracy",
                f"{accuracy * 100:.2f}%"
            )

            col2.metric(
                "Precision",
                round(precision, 4)
            )

            col3.metric(
                "Recall",
                round(recall, 4)
            )

            col4.metric(
                "F1 Score",
                round(f1, 4)
            )

            st.subheader("Confusion Matrix")

            cm = confusion_matrix(
                y_test,
                predictions
            )

            fig = px.imshow(
                cm,
                text_auto=True,
                color_continuous_scale=HEATMAP_SEQUENTIAL,
                title="Confusion Matrix",
                template=PLOT_TEMPLATE
            )

            show_chart(fig)

            st.subheader("Classification Report")

            report = classification_report(
                y_test,
                predictions,
                output_dict=True,
                zero_division=0
            )

            show_table(
pd.DataFrame(report).transpose()
        )

        # Regression results

        else:

            mae = mean_absolute_error(
                y_test,
                predictions
            )

            mse = mean_squared_error(
                y_test,
                predictions
            )

            rmse = np.sqrt(mse)

            r2 = r2_score(
                y_test,
                predictions
            )

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "MAE",
                round(mae, 4)
            )

            col2.metric(
                "MSE",
                round(mse, 4)
            )

            col3.metric(
                "RMSE",
                round(rmse, 4)
            )

            col4.metric(
                "R2 Score",
                round(r2, 4)
            )

            results_df = pd.DataFrame({
                "Actual": y_test.values,
                "Predicted": predictions
            })

            st.subheader("Actual vs Predicted")

            fig = px.scatter(
                results_df,
                x="Actual",
                y="Predicted",
                title="Actual vs Predicted Values",
                template=PLOT_TEMPLATE
            )

            show_chart(fig)

        # Prediction results

        results_df = pd.DataFrame({
            "Actual": y_test.values,
            "Predicted": predictions
        })

        st.subheader("Prediction Results")

        show_table(
results_df.head(20)
        )

        st.download_button(
            "Download Prediction Results",
            results_df.to_csv(index=False).encode("utf-8"),
            "prediction_results.csv",
            "text/csv"
        )

        # Download trained model

        model_buffer = io.BytesIO()

        joblib.dump(
            st.session_state.model,
            model_buffer
        )

        model_buffer.seek(0)

        st.download_button(
            "Download Trained Model",
            model_buffer,
            "trained_model.joblib",
            "application/octet-stream"
        )

        if st.session_state.best_params is not None:

            st.subheader("Optimized Parameters")

            st.code(
                json.dumps(
                    st.session_state.best_params,
                    indent=2,
                    default=str
                ),
                language="json"
            )


# =====================================================
# 16. BUSINESS INSIGHTS AND RECOMMENDATIONS
# =====================================================

elif selected_step == "Business Insights":

    if st.session_state.df is None:

        st.warning(
            "Please upload a dataset or load the demo dataset first."
        )

    else:

        df = st.session_state.df

        st.subheader("📊 Business Insights & Recommendations")

        st.write(
            "Understand important data patterns, model performance "
            "and potential actions using your dataset."
        )

        st.caption(
            "Insights are generated from the available data. "
            "Recommendations should be interpreted in the context "
            "of the dataset and its real-world purpose."
        )

        # ---------------------------------------------
        # A. DATASET OVERVIEW
        # ---------------------------------------------

        st.divider()

        st.subheader("1. Dataset Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Records",
            len(df)
        )

        col2.metric(
            "Total Features",
            df.shape[1]
        )

        col3.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )

        col4.metric(
            "Duplicate Rows",
            int(df.duplicated().sum())
        )

        # ---------------------------------------------
        # B. DATA QUALITY INSIGHTS
        # ---------------------------------------------

        st.divider()

        st.subheader("2. Data Quality Insights")

        missing_values = df.isnull().sum()

        columns_with_missing = missing_values[
            missing_values > 0
        ]

        if len(columns_with_missing) > 0:

            st.warning(
                f"{len(columns_with_missing)} columns contain missing values."
            )

            show_table(
columns_with_missing.rename(
                    "Missing Values"
                ).to_frame()
        )

            st.write(
                "**Recommendation:** Review the missing values "
                "and apply suitable imputation or removal methods."
            )

        else:

            st.success(
                "No missing values were found in the current dataset."
            )

        duplicate_count = int(
            df.duplicated().sum()
        )

        if duplicate_count > 0:

            st.warning(
                f"{duplicate_count} duplicate records were found."
            )

            st.write(
                "**Recommendation:** Review duplicate records "
                "before performing analysis or model training."
            )

        else:

            st.success(
                "No duplicate records were found."
            )

        # ---------------------------------------------
        # C. NUMERICAL DATA INSIGHTS
        # ---------------------------------------------

        st.divider()

        st.subheader("3. Numerical Data Insights")

        numeric_df = df.select_dtypes(
            include=np.number
        )

        if not numeric_df.empty:

            numerical_summary = numeric_df.describe().transpose()

            show_table(
numerical_summary
        )

            variability = numeric_df.std(
                numeric_only=True
            ).sort_values(
                ascending=False
            )

            if not variability.empty:

                st.write(
                    f"**Highest variability:** "
                    f"{variability.index[0]} "
                    f"(standard deviation: "
                    f"{variability.iloc[0]:.3f})"
                )

                st.write(
                    "**Recommendation:** Investigate highly variable "
                    "features to understand whether their variation "
                    "is meaningful or caused by unusual observations."
                )

        else:

            st.info(
                "No numerical columns are available for numerical analysis."
            )

        # ---------------------------------------------
        # D. TARGET DISTRIBUTION
        # ---------------------------------------------

        st.divider()

        st.subheader("4. Target Distribution Insights")

        if st.session_state.target in df.columns:

            target_column = st.session_state.target

        else:

            target_column = choice(st, 
                "Choose a target column for distribution analysis",
                df.columns.tolist(),
                key="insight_target"
            )

        target_counts = df[target_column].value_counts(
            dropna=False
        )

        if (
            not pd.api.types.is_numeric_dtype(df[target_column])
            or df[target_column].nunique() <= 15
        ):

            distribution_df = target_counts.reset_index()

            distribution_df.columns = [
                "Category",
                "Count"
            ]

            fig = px.bar(
                distribution_df,
                x="Category",
                y="Count",
                text="Count",
                title=f"Distribution of {target_column}",
                template=PLOT_TEMPLATE
            )

            fig.update_traces(
                marker_color=ACCENT,
                textfont=dict(color=TEXT_COLOR),
                textposition="outside",
                cliponaxis=False
            )

            show_chart(fig)

            if len(target_counts) > 0:

                largest_category = target_counts.index[0]

                largest_percentage = (
                    target_counts.iloc[0] / len(df)
                ) * 100

                st.write(
                    f"**Most frequent category:** "
                    f"{largest_category}"
                )

                st.write(
                    f"**Percentage of records:** "
                    f"{largest_percentage:.2f}%"
                )

                if largest_percentage >= 70:

                    st.warning(
                        "The target distribution is highly concentrated "
                        "in one category. Check for class imbalance "
                        "before classification."
                    )

                else:

                    st.info(
                        "Review the category distribution to understand "
                        "how observations are spread across groups."
                    )

        else:

            show_table(
df[target_column].describe().to_frame()
        )

            st.write(
                "**Recommendation:** Examine the target's distribution "
                "and unusual values before using regression models."
            )

        # ---------------------------------------------
        # E. FEATURE RELATIONSHIPS
        # ---------------------------------------------

        st.divider()

        st.subheader("5. Important Feature Relationships")

        if len(numeric_df.columns) >= 2:

            correlation = numeric_df.corr()

            correlation_pairs = (
                correlation.where(
                    np.triu(
                        np.ones(correlation.shape),
                        k=1
                    ).astype(bool)
                )
                .stack()
                .reset_index()
            )

            correlation_pairs.columns = [
                "Feature 1",
                "Feature 2",
                "Correlation"
            ]

            if not correlation_pairs.empty:

                correlation_pairs["Absolute Correlation"] = (
                    correlation_pairs["Correlation"].abs()
                )

                correlation_pairs = correlation_pairs.sort_values(
                    by="Absolute Correlation",
                    ascending=False
                )

                show_table(
correlation_pairs.drop(
                        columns=["Absolute Correlation"]
                    )
        )

                strongest = correlation_pairs.iloc[0]

                st.write(
                    f"**Strongest numerical relationship:** "
                    f"{strongest['Feature 1']} and "
                    f"{strongest['Feature 2']} "
                    f"(correlation: {strongest['Correlation']:.3f})"
                )

                st.caption(
                    "Correlation shows association, not causation."
                )

            fig = px.imshow(
                correlation,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Feature Correlation Heatmap",
                template=PLOT_TEMPLATE
            )

            show_chart(fig)

        else:

            st.info(
                "At least two numerical features are required "
                "to calculate correlations."
            )

        # ---------------------------------------------
        # F. MACHINE LEARNING MODEL INSIGHTS
        # ---------------------------------------------

        st.divider()

        st.subheader("6. Machine Learning Model Insights")

        if (
            st.session_state.model is not None
            and st.session_state.predictions is not None
        ):

            model = st.session_state.model

            y_test = st.session_state.y_test

            predictions = st.session_state.predictions

            task = st.session_state.task

            st.write(
                "**Selected Model:**",
                st.session_state.model_name
            )

            if task == "Classification":

                accuracy = accuracy_score(
                    y_test,
                    predictions
                )

                precision = precision_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                )

                recall = recall_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                )

                f1 = f1_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                )

                col1, col2, col3, col4 = st.columns(4)

                col1.metric(
                    "Accuracy",
                    f"{accuracy * 100:.2f}%"
                )

                col2.metric(
                    "Precision",
                    round(precision, 4)
                )

                col3.metric(
                    "Recall",
                    round(recall, 4)
                )

                col4.metric(
                    "F1 Score",
                    round(f1, 4)
                )

                if accuracy >= 0.90:

                    st.success(
                        "The model achieved strong accuracy "
                        "on the test dataset."
                    )

                elif accuracy >= 0.70:

                    st.info(
                        "The model achieved moderate accuracy. "
                        "Further evaluation may improve performance."
                    )

                else:

                    st.warning(
                        "The model has relatively low test accuracy. "
                        "Review features, data quality and model settings."
                    )

            else:

                mae = mean_absolute_error(
                    y_test,
                    predictions
                )

                rmse = np.sqrt(
                    mean_squared_error(
                        y_test,
                        predictions
                    )
                )

                r2 = r2_score(
                    y_test,
                    predictions
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "MAE",
                    round(mae, 4)
                )

                col2.metric(
                    "RMSE",
                    round(rmse, 4)
                )

                col3.metric(
                    "R2 Score",
                    round(r2, 4)
                )

                if r2 >= 0.80:

                    st.success(
                        "The model explains a high proportion "
                        "of variation in the test target."
                    )

                elif r2 >= 0.50:

                    st.info(
                        "The model has moderate explanatory performance."
                    )

                else:

                    st.warning(
                        "The model's explanatory performance is limited. "
                        "Review the features and model configuration."
                    )

            # -----------------------------------------
            # FEATURE IMPORTANCE
            # -----------------------------------------

            st.subheader("Feature Importance Analysis")

            try:

                importance_result = permutation_importance(
                    model,
                    st.session_state.X_test,
                    st.session_state.y_test,
                    n_repeats=5,
                    random_state=42,
                    scoring=(
                        "accuracy"
                        if task == "Classification"
                        else "r2"
                    ),
                    n_jobs=-1
                )

                importance_df = pd.DataFrame({
                    "Feature": st.session_state.X_test.columns,
                    "Importance": importance_result.importances_mean
                })

                importance_df = importance_df.sort_values(
                    by="Importance",
                    ascending=False
                )

                show_table(
importance_df
        )

                fig = px.bar(
                    importance_df,
                    x="Importance",
                    y="Feature",
                    orientation="h",
                    title="Feature Importance",
                    template=PLOT_TEMPLATE
                )

                fig.update_traces(marker_color=ACCENT)

                fig.update_yaxes(autorange="reversed")

                show_chart(fig)

                if not importance_df.empty:

                    top_feature = importance_df.iloc[0]["Feature"]

                    st.write(
                        f"**Most influential feature according to "
                        f"permutation importance:** {top_feature}"
                    )

                    st.caption(
                        "Permutation importance measures how model "
                        "performance changes when a feature is shuffled. "
                        "It is not proof of causation."
                    )

            except Exception as e:

                st.info(
                    f"Feature importance could not be calculated: {e}"
                )

        else:

            st.info(
                "Train a machine learning model to see model performance "
                "and feature importance insights here."
            )

        # ---------------------------------------------
        # G. FINAL RECOMMENDATIONS
        # ---------------------------------------------

        st.divider()

        st.subheader("7. Recommendations")

        recommendations = []

        if df.isnull().sum().sum() > 0:

            recommendations.append(
                "Handle missing values before model training."
            )

        if df.duplicated().sum() > 0:

            recommendations.append(
                "Review and remove duplicate records where appropriate."
            )

        if numeric_df.shape[1] >= 2:

            recommendations.append(
                "Review relationships between numerical features "
                "to identify useful patterns."
            )

        if st.session_state.model is None:

            recommendations.append(
                "Train and evaluate machine learning models "
                "to generate prediction-based insights."
            )

        else:

            recommendations.append(
                "Monitor model performance on new data "
                "before using predictions in real decisions."
            )

            recommendations.append(
                "Review the important features and investigate "
                "whether they make sense in the business context."
            )

        recommendations.append(
            "Collect updated and reliable data regularly "
            "to maintain analysis quality."
        )

        for index, recommendation in enumerate(
            recommendations,
            start=1
        ):

            st.write(
                f"**{index}.** {recommendation}"
            )

        st.divider()

        st.success(
            "Business Insights Report Generated Successfully!"
        )

        # ---------------------------------------------
        # DOWNLOAD INSIGHTS REPORT
        # ---------------------------------------------

        report_text = []

        report_text.append(
            "ML AUTOPILOT - BUSINESS INSIGHTS REPORT"
        )

        report_text.append("=" * 50)

        report_text.append(
            f"Dataset Source: {st.session_state.dataset_source}"
        )

        report_text.append(
            f"Total Records: {len(df)}"
        )

        report_text.append(
            f"Total Columns: {df.shape[1]}"
        )

        report_text.append(
            f"Missing Values: {int(df.isnull().sum().sum())}"
        )

        report_text.append(
            f"Duplicate Rows: {int(df.duplicated().sum())}"
        )

        report_text.append("")

        report_text.append("RECOMMENDATIONS")
        report_text.append("-" * 30)

        for index, recommendation in enumerate(
            recommendations,
            start=1
        ):

            report_text.append(
                f"{index}. {recommendation}"
            )

        if st.session_state.model is not None:

            report_text.append("")

            report_text.append("MODEL INFORMATION")

            report_text.append(
                f"Model: {st.session_state.model_name}"
            )

            report_text.append(
                f"Task: {st.session_state.task}"
            )

            if st.session_state.task == "Classification":

                report_text.append(
                    f"Accuracy: {accuracy:.4f}"
                )

                report_text.append(
                    f"Precision: {precision:.4f}"
                )

                report_text.append(
                    f"Recall: {recall:.4f}"
                )

                report_text.append(
                    f"F1 Score: {f1:.4f}"
                )

            else:

                report_text.append(
                    f"MAE: {mae:.4f}"
                )

                report_text.append(
                    f"RMSE: {rmse:.4f}"
                )

                report_text.append(
                    f"R2 Score: {r2:.4f}"
                )

        report_content = "\n".join(
            report_text
        )

        st.download_button(
            "📥 Download Business Insights Report",
            report_content,
            "business_insights_report.txt",
            "text/plain"
        )


# =====================================================
# 17. FOOTER
# =====================================================

st.divider()

st.caption(
    "ML AutoPilot | Automated Machine Learning Platform | UI v4"
)
