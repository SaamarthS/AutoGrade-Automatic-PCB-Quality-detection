# ═══════════════════════════════════════════════════════
# AutoGrade — PCB Quality Inspector Dashboard
# Fixed: conf threshold, label overlap, UI polish
# ═══════════════════════════════════════════════════════


import streamlit as st
from PIL import Image
import numpy as np
import cv2
import tempfile
import os
import pandas as pd
import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.platypus import HRFlowable, KeepTogether
from io import BytesIO
from grading_engine import load_model, grade_pcb, SEVERITY_WEIGHTS
import shutil
import groq_vision
from cloud_logger import log_inspection, load_log


# ── Page config ─────────────────────────────────────────
st.set_page_config(
    page_title="AutoGrade — PCB Inspector",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── Theme state ─────────────────────────────────────────
if 'light_mode' not in st.session_state:
    st.session_state.light_mode = False

# ── CSS custom-property themes ───────────────────────────
# All colours are defined as CSS variables so a single
# class swap on <body> (data-theme) switches the whole UI.
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

  /* ── TOKEN DEFINITIONS ── */
  :root, [data-theme="dark"] {
    --bg-page:        #0a0c10;
    --bg-surface:     #10141c;
    --bg-surface2:    #171c26;
    --bg-elevated:    #1e2436;
    --bg-input:       #10141c;
    --border:         #1e2430;
    --border-strong:  #2d3548;
    --text-primary:   #dce3f0;
    --text-secondary: #7a8799;
    --text-muted:     #4a5568;
    --text-label:     #5a6880;
    --accent:         #3b82f6;
    --accent-dim:     rgba(59,130,246,0.10);
    --accent-hover:   #60a5fa;
    --success:        #22c55e;
    --warning:        #f59e0b;
    --danger:         #ef4444;
    --tab-active-bg:  #0a0c10;
    --sidebar-bg:     #0d1018;
    --hr-color:       #1a2030;
    --metric-value:   #dce3f0;

    --badge-A-bg:     rgba(34,197,94,0.07);  --badge-A-fg: #4ade80;  --badge-A-border: rgba(74,222,128,0.22);
    --badge-B-bg:     rgba(245,158,11,0.07); --badge-B-fg: #fbbf24;  --badge-B-border: rgba(251,191,36,0.22);
    --badge-C-bg:     rgba(249,115,22,0.07); --badge-C-fg: #fb923c;  --badge-C-border: rgba(251,146,60,0.22);
    --badge-D-bg:     rgba(239,68,68,0.07);  --badge-D-fg: #f87171;  --badge-D-border: rgba(248,113,113,0.22);
    --badge-R-bg:     rgba(220,38,38,0.10);  --badge-R-fg: #ef4444;  --badge-R-border: rgba(239,68,68,0.32);
  }

  [data-theme="light"] {
    --bg-page:        #f2f4f8;
    --bg-surface:     #ffffff;
    --bg-surface2:    #edf0f5;
    --bg-elevated:    #e4e8f0;
    --bg-input:       #ffffff;
    --border:         #dce1ea;
    --border-strong:  #c2c9d6;
    --text-primary:   #0f1623;
    --text-secondary: #4b5563;
    --text-muted:     #9ca3af;
    --text-label:     #6b7280;
    --accent:         #2563eb;
    --accent-dim:     rgba(37,99,235,0.08);
    --accent-hover:   #1d4ed8;
    --success:        #16a34a;
    --warning:        #d97706;
    --danger:         #dc2626;
    --tab-active-bg:  #f2f4f8;
    --sidebar-bg:     #f8f9fc;
    --hr-color:       #e0e4ed;
    --metric-value:   #0f1623;

    --badge-A-bg:     rgba(22,163,74,0.08);  --badge-A-fg: #15803d;  --badge-A-border: rgba(21,128,61,0.28);
    --badge-B-bg:     rgba(217,119,6,0.08);  --badge-B-fg: #b45309;  --badge-B-border: rgba(180,83,9,0.28);
    --badge-C-bg:     rgba(234,88,12,0.08);  --badge-C-fg: #c2410c;  --badge-C-border: rgba(194,65,12,0.28);
    --badge-D-bg:     rgba(220,38,38,0.08);  --badge-D-fg: #b91c1c;  --badge-D-border: rgba(185,28,28,0.28);
    --badge-R-bg:     rgba(185,28,28,0.10);  --badge-R-fg: #991b1b;  --badge-R-border: rgba(153,27,27,0.38);
  }

  /* ── BASE RESETS ── */
  html, body, .stApp, [data-testid="stAppViewContainer"] {
    background-color: var(--bg-page) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', sans-serif !important;
  }

  /* ── TYPOGRAPHY ── */
  h1 { color: var(--text-primary) !important; letter-spacing: -0.5px; font-weight: 700 !important; }
  h2, h3, h4, h5 { color: var(--text-primary) !important; font-weight: 600 !important; }
  p, li, span, label, div { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important; }

  /* ── SIDEBAR ── */
  [data-testid="stSidebar"],
  [data-testid="stSidebar"] > div:first-child {
    background: var(--sidebar-bg) !important;
    border-right: 1px solid var(--border) !important;
  }
  [data-testid="stSidebar"] * { color: var(--text-primary) !important; }
  [data-testid="stSidebar"] .stMarkdown h3 {
    font-size: 0.68rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 1.2px !important;
    color: var(--text-label) !important;
    margin: 18px 0 6px !important;
  }
  
  [data-testid="collapsedControl"] svg {
    color: var(--text-primary) !important;
    fill: var(--text-primary) !important;
  }

  /* ── METRIC CARDS ── */
  [data-testid="metric-container"] {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border) !important;
    border-top: 2px solid var(--border-strong) !important;
    border-radius: 8px !important;
    padding: 16px 18px 14px !important;
    box-shadow: 0 1px 4px rgba(0,0,0,0.30) !important;
    transition: border-top-color 0.25s ease, transform 0.25s ease, box-shadow 0.25s ease !important;
  }
  [data-testid="metric-container"]:hover {
    border-top-color: var(--accent) !important;
    transform: translateY(-1px);
    box-shadow: 0 4px 14px rgba(59,130,246,0.10) !important;
  }
  [data-testid="metric-container"] label {
    color: var(--text-label) !important;
    font-size: 10px !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.9px !important;
  }
  [data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: var(--text-primary) !important;
    font-size: 22px !important;
    font-weight: 600 !important;
    font-family: 'JetBrains Mono', monospace !important;
  }
  [data-testid="metric-container"] [data-testid="stMetricDelta"] {
    color: var(--text-muted) !important;
  }

  /* ── GRADE BADGE ── */
  .grade-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 6px 22px 8px;
    border-radius: 6px;
    font-size: 36px;
    font-weight: 700;
    letter-spacing: -1px;
    line-height: 1.1;
    min-width: 68px;
    border-width: 1px;
    border-style: solid;
  }
  .grade-A      { background: var(--badge-A-bg); color: var(--badge-A-fg); border-color: var(--badge-A-border); }
  .grade-B      { background: var(--badge-B-bg); color: var(--badge-B-fg); border-color: var(--badge-B-border); }
  .grade-C      { background: var(--badge-C-bg); color: var(--badge-C-fg); border-color: var(--badge-C-border); }
  .grade-D      { background: var(--badge-D-bg); color: var(--badge-D-fg); border-color: var(--badge-D-border); }
  .grade-Reject { background: var(--badge-R-bg); color: var(--badge-R-fg); border-color: var(--badge-R-border); }

  /* ── VERDICT BOX (grade-aware) ── */
  .verdict-box {
    background: var(--bg-surface);
    border-left: 3px solid var(--border-strong);
    border-radius: 0 6px 6px 0;
    padding: 12px 18px;
    margin: 10px 0;
    font-size: 0.86rem;
    font-weight: 400;
    color: var(--text-secondary);
    box-shadow: 0 1px 3px rgba(0,0,0,0.25);
  }
  .verdict-A      { border-left-color: #22c55e !important; }
  .verdict-B      { border-left-color: #f59e0b !important; }
  .verdict-C      { border-left-color: #f97316 !important; }
  .verdict-D      { border-left-color: #ef4444 !important; }
  .verdict-Reject { border-left-color: #dc2626 !important; }

  /* ── DIVIDER ── */
  hr { border-color: var(--hr-color) !important; }

  /* ── DATAFRAME ── */
  .stDataFrame {
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    overflow: hidden !important;
  }
  .stDataFrame th {
    background: var(--bg-surface2) !important;
    color: var(--text-secondary) !important;
    font-size: 11px !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.4px !important;
  }
  .stDataFrame td { color: var(--text-primary) !important; }

  /* ── FILE UPLOADER ── */
  [data-testid="stFileUploader"],
  [data-testid="stFileUploader"] > section {
    background: var(--bg-surface) !important;
    border: 1px dashed var(--border-strong) !important;
    border-radius: 8px !important;
    padding: 8px !important;
  }
  /* Fix inner dropzone background specifically */
  [data-testid="stFileUploadDropzone"] {
    background: var(--bg-surface2) !important;
  }
  /* Target text nodes explicitly — do NOT use * which leaks into hidden a11y spans */
  [data-testid="stFileUploader"] label,
  [data-testid="stFileUploader"] p,
  [data-testid="stFileUploader"] small,
  [data-testid="stFileUploader"] span:not([hidden]):not([aria-hidden]) {
    color: var(--text-primary) !important;
  }
  /* File uploader "Browse files" button — use theme tokens so it works in both modes */
  [data-testid="stFileUploader"] [data-testid="stBaseButton-secondary"],
  [data-testid="stFileUploader"] button {
    background: var(--bg-surface) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 6px !important;
  }
  [data-testid="stFileUploader"] [data-testid="stBaseButton-secondary"]:hover,
  [data-testid="stFileUploader"] button:hover {
    background: var(--bg-surface2) !important;
    border-color: var(--accent) !important;
  }

  /* ── BOTTOM BAR (Streamlit running indicator) ── */
  [data-testid="stBottom"],
  [data-testid="stBottom"] > div,
  [data-testid="stBottom"] > div > div {
    background: var(--bg-page) !important;
    color: var(--text-secondary) !important;
    border-top: 1px solid var(--border) !important;
  }

  /* ── DOWNLOAD BUTTON ── */
  .stDownloadButton > button {
    background: transparent !important;
    color: var(--accent) !important;
    border: 1px solid rgba(59,130,246,0.38) !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    padding: 10px 0 !important;
    width: 100% !important;
    transition: all 0.15s ease !important;
  }
  .stDownloadButton > button:hover {
    background: var(--accent-dim) !important;
    border-color: var(--accent) !important;
  }

  /* ── BUTTONS ── */
  .stButton > button {
    background: transparent !important;
    color: var(--text-secondary) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 6px !important;
    font-weight: 500 !important;
    font-size: 0.84rem !important;
    transition: all 0.15s ease !important;
  }
  .stButton > button:hover {
    background: var(--bg-surface2) !important;
    color: var(--text-primary) !important;
    border-color: var(--accent) !important;
  }
  .ag-btn-primary .stButton > button {
    background: var(--accent) !important;
    color: #fff !important;
    border: none !important;
    font-weight: 600 !important;
    box-shadow: 0 2px 8px rgba(59,130,246,0.28) !important;
    transition: all 0.2s ease !important;
  }
  .ag-btn-primary .stButton > button:hover {
    background: var(--accent-hover) !important;
    box-shadow: 0 6px 20px rgba(59,130,246,0.45) !important;
    transform: translateY(-2px) !important;
  }

  /* ── SLIDERS ── */
  [data-testid="stSlider"] [data-testid="stMarkdownContainer"] p {
    color: var(--text-secondary) !important;
  }

  /* ── TABS ── */
  .stTabs [data-baseweb="tab-list"] {
    background: var(--bg-surface) !important;
    border-radius: 10px 10px 0 0 !important;
    border-bottom: 1px solid var(--border) !important;
    gap: 0 !important;
    padding: 0 4px !important;
  }
  .stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--text-secondary) !important;
    border-radius: 8px 8px 0 0 !important;
    font-size: 0.9rem !important;
    font-weight: 600 !important;
    padding: 10px 26px !important;
    border: none !important;
    transition: color 0.15s ease !important;
  }
  .stTabs [aria-selected="true"] {
    background: var(--tab-active-bg) !important;
    color: var(--accent) !important;
    border-bottom: 2px solid var(--accent) !important;
  }
  .stTabs [data-baseweb="tab-panel"] {
    background: var(--bg-page) !important;
    border: 1px solid var(--border) !important;
    border-top: none !important;
    border-radius: 0 0 10px 10px !important;
    padding: 20px 18px !important;
  }

  /* ── CAMERA ── */
  [data-testid="stCameraInput"] > div {
    background: var(--bg-surface) !important;
    border-radius: 10px !important;
    border: 1px solid var(--border) !important;
    overflow: hidden !important;
  }
  [data-testid="stCameraInput"] button {
    background: #238636 !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
    margin-top: 8px !important;
  }

  /* ── ALERTS ── */
  .stAlert {
    border-radius: 6px !important;
    border-width: 1px !important;
    font-weight: 400 !important;
    font-size: 0.84rem !important;
  }

  /* ── TOGGLE LABEL ── */
  .theme-toggle-row {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 6px;
  }
  .theme-toggle-label {
    font-size: 0.82rem;
    color: var(--text-secondary);
    font-weight: 600;
    letter-spacing: 0.3px;
  }

  /* ── CAPTIONS ── */
  [data-testid="stCaptionContainer"] p {
    color: var(--text-muted) !important;
    font-size: 0.78rem !important;
  }

  /* ── MAIN CONTENT CONTAINER SPACING ── */
  .block-container {
    padding-top: 2.5rem !important;
    padding-bottom: 4rem !important;
    max-width: 1200px !important;
  }

  /* ── FIX: Hide sidebar collapse/expand keyboard-shortcut tooltip ── */
  /* The JS below strips title attrs; this CSS hides any remaining tooltip popups */
  [data-testid="stSidebarCollapsedControl"] button,
  [data-testid="stSidebarCollapseButton"] button,
  [data-testid="stSidebarNavCollapseButton"] button {
    /* Prevent native title-attribute tooltips via CSS where possible */
  }
  /* Hide the tooltip popup that appears on hover over sidebar controls */
  [data-testid="stSidebarCollapsedControl"] button::after,
  [data-testid="stSidebarCollapseButton"] button::after {
    display: none !important;
  }
  [data-testid="stSidebarCollapsedControl"] [role="tooltip"],
  [data-testid="stSidebarCollapseButton"] [role="tooltip"] {
    display: none !important;
    visibility: hidden !important;
    opacity: 0 !important;
    pointer-events: none !important;
  }

  /* ── FIX: Material icon ligature text showing as "keyboard_double_arrow_right" ── */
  /* Streamlit uses Material Symbols font ligatures for icons. When the font  */
  /* fails to load, the raw ligature name (e.g. "keyboard_double_arrow_right") */
  /* renders as visible text. Force-load the font and ensure the icons render. */
  [data-testid="stIconMaterial"] {
    font-family: 'Material Symbols Rounded', sans-serif !important;
    font-size: 24px !important;
    -webkit-font-smoothing: antialiased;
    overflow: hidden !important;
    /* Fallback: if font still doesn't load, clip the long text */
    max-width: 24px !important;
    max-height: 24px !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
  }

  /* ── FIX: File uploader button — hide extra/garbled text ── */
  /* The Streamlit file uploader button shows raw icon name + "Upload" text */
  [data-testid="stFileUploader"] [data-testid="stBaseButton-secondary"],
  [data-testid="stFileUploader"] button.st-emotion-cache-abpmmt {
    font-size: 0 !important;
    overflow: hidden !important;
  }
  [data-testid="stFileUploader"] [data-testid="stBaseButton-secondary"]::after,
  [data-testid="stFileUploader"] button.st-emotion-cache-abpmmt::after {
    content: "Browse files" !important;
    font-size: 0.875rem !important;
    font-weight: 600 !important;
  }
  /* Hide stray span/p text inside the uploader button */
  [data-testid="stFileUploader"] [data-testid="stBaseButton-secondary"] span,
  [data-testid="stFileUploader"] [data-testid="stBaseButton-secondary"] p,
  [data-testid="stFileUploader"] button.st-emotion-cache-abpmmt span,
  [data-testid="stFileUploader"] button.st-emotion-cache-abpmmt p {
    font-size: 0 !important;
    line-height: 0 !important;
    overflow: hidden !important;
    width: 0 !important;
    height: 0 !important;
    display: inline !important;
  }

  /* ── FIX: Hide "Deploy" button text leak in toolbar ── */
  [data-testid="stToolbar"] [data-testid="stIconMaterial"] {
    max-width: 24px !important;
    overflow: hidden !important;
  }

  /* ── SECTION LABEL ── */
  .ag-section-label {
    display: flex; align-items: center; gap: 10px;
    margin: 22px 0 14px;
  }
  .ag-section-bar {
    width: 3px; height: 12px; background: var(--accent);
    border-radius: 2px; flex-shrink: 0;
  }
  .ag-section-text {
    font-size: 0.68rem; font-weight: 600;
    text-transform: uppercase; letter-spacing: 1.2px;
    color: var(--text-label); white-space: nowrap;
  }
  .ag-section-rule { flex: 1; height: 1px; background: var(--border); }

  /* ── STATUS INDICATOR ── */
  .ag-status {
    display: flex; align-items: center; gap: 10px;
    padding: 10px 14px; border-radius: 6px;
    border: 1px solid var(--border);
    margin: 8px 0; font-size: 0.84rem; color: var(--text-secondary);
  }
  .ag-status-ok   { border-color: rgba(34,197,94,0.20);  background: rgba(34,197,94,0.04);  }
  .ag-status-warn { border-color: rgba(245,158,11,0.22); background: rgba(245,158,11,0.04); }
  .ag-status-err  { border-color: rgba(239,68,68,0.22);  background: rgba(239,68,68,0.04);  }
  .ag-status-dot  { width: 6px; height: 6px; border-radius: 50%; flex-shrink: 0;
                    animation: pulseDot 2s ease-in-out infinite; }
  .ag-status-ok .ag-status-dot   { background: var(--success); }
  .ag-status-warn .ag-status-dot { background: var(--warning); }
  .ag-status-err .ag-status-dot  { background: var(--danger);  }

  /* ── STAT CARDS ── */
  .ag-stat-card {
    background: var(--bg-surface);
    border: 1px solid var(--border); border-top: 2px solid var(--border-strong);
    border-radius: 8px; padding: 20px 18px 16px; text-align: center;
    transition: border-top-color 0.25s ease, transform 0.25s ease, box-shadow 0.25s ease;
    animation: cardEntrance 0.5s ease both;
  }
  .ag-stat-card:hover {
    border-top-color: var(--accent);
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(59,130,246,0.12);
  }
  .ag-stat-value {
    font-size: 1.75rem; font-weight: 600; color: var(--text-primary);
    letter-spacing: -0.5px; line-height: 1;
    font-family: 'JetBrains Mono', monospace;
  }
  .ag-stat-label {
    font-size: 0.68rem; font-weight: 600; text-transform: uppercase;
    letter-spacing: 0.9px; color: var(--text-label); margin-top: 7px;
  }
  .ag-stat-sub { font-size: 0.68rem; color: var(--text-muted); margin-top: 2px; }

  /* ── KEYFRAME ANIMATIONS ── */
  @keyframes fadeSlideIn {
    from { opacity: 0; transform: translateY(10px); }
    to   { opacity: 1; transform: translateY(0); }
  }
  @keyframes floatIcon {
    0%, 100% { transform: translateY(0px); }
    50%       { transform: translateY(-5px); }
  }
  @keyframes scanLine {
    0%   { top: 0%;   opacity: 0.6; }
    50%  { opacity: 1; }
    100% { top: 100%; opacity: 0; }
  }
  @keyframes pulseDot {
    0%, 100% { opacity: 1;   transform: scale(1); }
    50%       { opacity: 0.4; transform: scale(0.75); }
  }
  @keyframes titleGlow {
    0%, 100% { text-shadow: 0 0 20px rgba(59,130,246,0.0); }
    50%       { text-shadow: 0 0 20px rgba(59,130,246,0.25), 0 0 40px rgba(96,165,250,0.12); }
  }
  @keyframes cardEntrance {
    from { opacity: 0; transform: translateY(8px); }
    to   { opacity: 1; transform: translateY(0); }
  }

  /* ── DEFECT LEGEND ── */
  .ag-legend-item {
    display: flex; align-items: center; gap: 11px;
    padding: 10px 14px; border-radius: 6px;
    background: var(--bg-surface); border: 1px solid var(--border);
    transition: border-color 0.2s ease, transform 0.2s ease, box-shadow 0.2s ease;
  }
  .ag-legend-item:hover {
    border-color: var(--border-strong);
    transform: translateX(2px);
    box-shadow: 0 2px 8px rgba(0,0,0,0.15);
  }
  .ag-swatch { width: 3px; height: 32px; border-radius: 2px; flex-shrink: 0; }
</style>
""", unsafe_allow_html=True)

# ── JS Fix: Strip sidebar tooltip title attributes + floating portals ────────
# CSS cannot suppress native browser tooltips from title="..." attributes.
# This script continuously strips them and hides Streamlit tooltip portals.
st.markdown("""
<script>
(function() {
    function stripSidebarTooltips() {
        // Remove title attributes from sidebar collapse/expand buttons
        document.querySelectorAll(
            '[data-testid="stSidebarCollapsedControl"] button, ' +
            '[data-testid="stSidebarCollapseButton"] button, ' +
            '[data-testid="stSidebarNavCollapseButton"] button'
        ).forEach(function(btn) {
            if (btn.hasAttribute('title')) btn.removeAttribute('title');
        });

        // Also strip title from any parent element
        document.querySelectorAll(
            '[data-testid="stSidebarCollapsedControl"] [title], ' +
            '[data-testid="stSidebarCollapseButton"] [title]'
        ).forEach(function(el) {
            el.removeAttribute('title');
        });
    }

    // Run immediately + on every DOM mutation (Streamlit re-renders often)
    stripSidebarTooltips();
    var obs = new MutationObserver(stripSidebarTooltips);
    obs.observe(document.body, {childList: true, subtree: true, attributes: true, attributeFilter: ['title']});
})();
</script>
""", unsafe_allow_html=True)

# ── Apply theme: inject light-mode CSS variable overrides directly onto :root ──
# Streamlit's React architecture wipes DOM attributes on every re-render, so
# JS-based data-theme injection is unreliable. Instead we write the correct
# variable values straight into :root when light mode is active. No JS needed.
if st.session_state.light_mode:
    st.markdown("""
    <style>
      :root {
        --bg-page:        #f2f4f8 !important;
        --bg-surface:     #ffffff !important;
        --bg-surface2:    #edf0f5 !important;
        --bg-elevated:    #e4e8f0 !important;
        --bg-input:       #ffffff !important;
        --border:         #dce1ea !important;
        --border-strong:  #c2c9d6 !important;
        --text-primary:   #0f1623 !important;
        --text-secondary: #4b5563 !important;
        --text-muted:     #9ca3af !important;
        --text-label:     #6b7280 !important;
        --accent:         #2563eb !important;
        --accent-dim:     rgba(37,99,235,0.08) !important;
        --accent-hover:   #1d4ed8 !important;
        --success:        #16a34a !important;
        --warning:        #d97706 !important;
        --danger:         #dc2626 !important;
        --tab-active-bg:  #f2f4f8 !important;
        --sidebar-bg:     #f8f9fc !important;
        --hr-color:       #e0e4ed !important;
        --metric-value:   #0f1623 !important;
        --badge-A-bg:     rgba(22,163,74,0.08) !important;  --badge-A-fg: #15803d !important;  --badge-A-border: rgba(21,128,61,0.28) !important;
        --badge-B-bg:     rgba(217,119,6,0.08) !important;  --badge-B-fg: #b45309 !important;  --badge-B-border: rgba(180,83,9,0.28) !important;
        --badge-C-bg:     rgba(234,88,12,0.08) !important;  --badge-C-fg: #c2410c !important;  --badge-C-border: rgba(194,65,12,0.28) !important;
        --badge-D-bg:     rgba(220,38,38,0.08) !important;  --badge-D-fg: #b91c1c !important;  --badge-D-border: rgba(185,28,28,0.28) !important;
        --badge-R-bg:     rgba(185,28,28,0.10) !important;  --badge-R-fg: #991b1b !important;  --badge-R-border: rgba(153,27,27,0.38) !important;
      }

      .stApp, [data-testid="stAppViewContainer"],
      [data-testid="stHeader"], [data-testid="stMain"] {
        background-color: #f2f4f8 !important;
        color: #0f1623 !important;
      }

      [data-testid="stSidebar"],
      [data-testid="stSidebar"] > div:first-child {
        background: #f8f9fc !important;
        border-right: 1px solid #dce1ea !important;
      }
      [data-testid="stSidebar"] * { color: #0f1623 !important; }

      input, select, textarea,
      [data-baseweb="input"] input,
      [data-baseweb="select"] [data-testid="stSelectbox"] {
        background: #ffffff !important;
        color: #0f1623 !important;
        border-color: #dce1ea !important;
      }

      .stTabs [data-baseweb="tab-panel"] { background: #f2f4f8 !important; }

      .stMarkdown, .stMarkdown p, .stMarkdown li,
      .stMarkdown span, .element-container p {
        color: #0f1623 !important;
      }

      [data-testid="stDataFrame"] td,
      [data-testid="stDataFrame"] th,
      [data-testid="stTable"] td,
      [data-testid="stTable"] th {
        color: #0f1623 !important;
        background: #ffffff !important;
        border-color: #dce1ea !important;
      }
      [data-testid="stDataFrame"] tr:nth-child(even) td,
      [data-testid="stTable"] tr:nth-child(even) td {
        background: #f2f4f8 !important;
      }
      
      /* ── FIX: Browse files button — override dark-theme border/bg in light mode ── */
      [data-testid="stFileUploader"] [data-testid="stBaseButton-secondary"],
      [data-testid="stFileUploader"] button[kind="secondary"],
      [data-testid="stFileUploader"] button {
        color: #0f1623 !important;
        background: #ffffff !important;
        border: 1px solid #c2c9d6 !important;
        border-radius: 6px !important;
      }
      [data-testid="stFileUploader"] [data-testid="stBaseButton-secondary"]:hover,
      [data-testid="stFileUploader"] button:hover {
        background: #edf0f5 !important;
        border-color: #2563eb !important;
      }

      [data-testid="stFileUploader"] [data-testid="stBaseButton-secondary"]::after,
      [data-testid="stFileUploader"] button.st-emotion-cache-abpmmt::after {
        color: #0f1623 !important;
        background-color: transparent !important;
        border: none !important;
        padding: 0 !important;
      }
      [data-testid="stFileUploader"] [data-testid="stBaseButton-secondary"]:hover::after,
      [data-testid="stFileUploader"] button.st-emotion-cache-abpmmt:hover::after {
        background-color: transparent !important;
        border: none !important;
      }

      /* ── FIX: All secondary/native Streamlit buttons ── */
      button[data-testid="baseButton-secondary"],
      [data-testid="stBaseButton-secondary"] {
        color: #0f1623 !important;
        background: #ffffff !important;
        border: 1px solid #c2c9d6 !important;
      }

      /* ── FIX: Black progress/status bar & spinner elements ── */
      [data-testid="stStatusWidget"],
      [data-testid="stStatusWidget"] > div,
      .stSpinner > div,
      [data-testid="stNotification"] {
        background: #ffffff !important;
        color: #0f1623 !important;
        border: 1px solid #dce1ea !important;
      }
      /* Streamlit's running/progress bar at bottom */
      [data-testid="stBottom"],
      [data-testid="stBottom"] > div {
        background: #f2f4f8 !important;
      }
      /* Native Streamlit stProgress track */
      .stProgress > div > div > div {
        background-color: #dce1ea !important;
      }
      .stProgress > div > div > div > div {
        background-color: #2563eb !important;
      }
      /* The fixed bottom bar Streamlit renders while running */
      section[data-testid="stMain"] ~ div,
      .stApp > div:last-child:not([data-testid]) {
        background: #f2f4f8 !important;
        color: #0f1623 !important;
      }
      /* Any remaining dark surfaces */
      [style*="background-color: rgb(14, 17, 23)"],
      [style*="background-color: rgb(11, 12, 16)"],
      [style*="background: rgb(14, 17, 23)"] {
        background-color: #f2f4f8 !important;
      }

      /* Light-mode: fix gradient title so it reads on white */
      h1[style*="-webkit-text-fill-color"],
      h1[style*="background-clip"] {
        background: linear-gradient(135deg, #0f1623 0%, #2563eb 60%, #1d4ed8 100%) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        background-clip: text !important;
      }

      /* Light-mode: fix hero text + sub colours */
      .ag-hero-title { color: #0f1623 !important; }
      .ag-hero-sub   { color: #4b5563 !important; }

      /* Light-mode: sidebar card backgrounds */
      [data-testid="stSidebar"] [style*="background:var(--bg-surface)"] {
        background: #ffffff !important;
        border-color: #dce1ea !important;
      }
    </style>
    """, unsafe_allow_html=True)

# ── Load model ──────────────────────────────────────────
@st.cache_resource
def get_model():
    return load_model('best.pt')

model = get_model()

# ── Annotated image with clean labels ───────────────────
def get_annotated_image_clean(image_path, model, conf=0.45, iou=0.4):
    """
    Runs detection and draws clean, non-overlapping labels.
    """
    results = model.predict(
        source=image_path,
        conf=conf,
        iou=iou,
        verbose=False
    )
    result = results[0]

    img = cv2.imread(image_path)
    if img is None:
        img = np.array(Image.open(image_path).convert('RGB'))
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    CLASS_COLORS = {
        'open_circuit':    (255, 50,  50),
        'short':           (50,  50,  255),
        'mouse_bite':      (50,  200, 50),
        'spur':            (255, 165, 0),
        'spurious_copper': (180, 0,   255),
        'missing_hole':    (0,   200, 220),
        # DeepPCB names
        'open':            (255, 50,  50),
        'mousebite':       (50,  200, 50),
        'copper':          (180, 0,   255),
        'pin-hole':        (0,   200, 220),
    }

    CLASSES = result.names  # use model's class names

    CLASS_CONF_THRESHOLD = {
        'missing_hole':    0.65,
        'open_circuit':    0.40,
        'short':           0.40,
        'mouse_bite':      0.45,
        'spur':             0.40,
        'spurious_copper': 0.40,
    }

    for box in result.boxes:
        cls_id = int(box.cls[0])
        cls_name = CLASSES[cls_id]
        conf_val = float(box.conf[0])

        min_conf = CLASS_CONF_THRESHOLD.get(cls_name, 0.45)
        if conf_val < min_conf:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        color = CLASS_COLORS.get(cls_name, (100, 100, 255))

        # Draw box (thicker = more visible)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        # Draw label background ABOVE the box (not on top of it)
        label = f"{cls_name} {conf_val:.2f}"
        font       = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.45
        thickness  = 1
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)

        # Position label above box, clipped to image boundary
        label_x = max(0, x1)
        label_y = max(th + 4, y1 - 4)

        # Background rectangle for label
        cv2.rectangle(
            img,
            (label_x, label_y - th - 4),
            (label_x + tw + 4, label_y + 2),
            color, -1
        )

        # White text
        cv2.putText(
            img, label,
            (label_x + 2, label_y - 2),
            font, font_scale,
            (255, 255, 255), thickness, cv2.LINE_AA
        )

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ── Preprocessing pipeline ──────────────────────────────
def preprocess_pcb(image_path, use_clahe=True, clahe_clip=2.0, clahe_grid=8,
                   use_sharpen=True, sharpen_strength=1.5,
                   use_denoise=True, denoise_h=6):
    """
    Applies a preprocessing pipeline to a PCB image to improve model detection
    on real-world photos (bridging the domain gap from training data).

    Steps (each individually toggleable):
      1. CLAHE  — boosts local contrast in LAB colour space (reveals defects)
      2. Unsharp mask  — sharpens edges (open circuits, spurs become crisper)
      3. Fast NL-means denoise  — removes camera sensor noise / JPEG artefacts

    Returns: preprocessed BGR numpy array + RGB version for display.
    """
    img = cv2.imread(image_path)
    if img is None:
        img = np.array(Image.open(image_path).convert('RGB'))
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    # Step 1 — CLAHE (Contrast Limited Adaptive Histogram Equalization)
    # Applied to the L channel in LAB space so colours are preserved.
    if use_clahe:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clahe_clip,
                                 tileGridSize=(clahe_grid, clahe_grid))
        l_eq = clahe.apply(l)
        lab_eq = cv2.merge([l_eq, a, b])
        img = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)

    # Step 2 — Unsharp masking (sharpens fine defect edges)
    if use_sharpen:
        blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=2)
        img = cv2.addWeighted(img, 1 + sharpen_strength,
                              blurred, -sharpen_strength, 0)

    # Step 3 — Fast NL-means denoising (reduces graininess / JPEG compression)
    if use_denoise:
        img = cv2.fastNlMeansDenoisingColored(img, None,
                                               h=denoise_h, hColor=denoise_h,
                                               templateWindowSize=7,
                                               searchWindowSize=21)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img, rgb   # (BGR for saving, RGB for display)


# ── PDF Generator (ReportLab) ─────────────────────────────────────────────────
# Premium A4 report with bleed header, structured grade card, two-column images,
# an enhanced defect table (with Source column), and a multi-line footer.
# ──────────────────────────────────────────────────────────────────────────────
def generate_pdf(result, original_path, annotated_path):
    buf  = BytesIO()
    IST  = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    now  = datetime.datetime.now(IST)
    grade = result['grade']
    score = result['score']

    # ── Page geometry ────────────────────────────────────────────────────────
    L_MAR, R_MAR = 18*mm, 18*mm
    T_MAR, B_MAR =  0*mm, 16*mm
    PAGE_W = A4[0]
    PAGE_H = A4[1]
    W = PAGE_W - L_MAR - R_MAR        # usable body width
    BLEED_W = PAGE_W                   # full page width for header/footer

    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        leftMargin=L_MAR, rightMargin=R_MAR,
        topMargin=T_MAR,  bottomMargin=B_MAR,
        title='AutoGrade — PCB Quality Inspection Report',
        author='AutoGrade, RVCE EL Project',
    )

    # ── Colour palette ───────────────────────────────────────────────────────
    C = lambda h: colors.HexColor(h)
    NAVY         = C('#0f1f3d')
    NAVY_MID     = C('#1a3560')
    ACCENT_BLUE  = C('#1e5aa8')
    ACCENT_LIGHT = C('#e8f0fb')
    WHITE        = colors.white
    OFF_WHITE    = C('#f8f9fc')
    LIGHT_GREY   = C('#f2f4f8')
    MID_GREY     = C('#d8dde8')
    DARK_GREY    = C('#4a5568')
    BLACK        = C('#1a202c')

    GRADE_FG = {'A': C('#1a7f37'), 'B': C('#7d5900'), 'C': C('#bc4c00'), 'D': C('#c04b00'), 'Reject': C('#b31d1d')}
    GRADE_BG = {'A': C('#dafbe1'), 'B': C('#fff8c5'), 'C': C('#fff1e5'), 'D': C('#fff0e8'), 'Reject': C('#ffebe9')}
    GRADE_BD = {'A': C('#2da44e'), 'B': C('#d4a72c'), 'C': C('#e16f24'), 'D': C('#e05a20'), 'Reject': C('#f85149')}

    g_fg = GRADE_FG.get(grade, DARK_GREY)
    g_bg = GRADE_BG.get(grade, LIGHT_GREY)
    g_bd = GRADE_BD.get(grade, MID_GREY)

    # ── Style factory ────────────────────────────────────────────────────────
    _uid = [0]
    def PS(base='', **kw):
        _uid[0] += 1
        return ParagraphStyle(f'_s{_uid[0]}_{base}', **kw)

    # base styles
    s_body   = PS('body',  fontSize=8.5, textColor=DARK_GREY,  fontName='Helvetica',      leading=12)
    s_small  = PS('small', fontSize=7.5, textColor=DARK_GREY,  fontName='Helvetica',      leading=10)
    s_foot   = PS('foot',  fontSize=7,   textColor=DARK_GREY,  fontName='Helvetica',      alignment=TA_CENTER, leading=10)
    s_cap    = PS('cap',   fontSize=7.5, textColor=DARK_GREY,  fontName='Helvetica-Oblique', alignment=TA_CENTER, leading=10, spaceBefore=3)

    # header
    s_hdr_title = PS('ht', fontSize=22, textColor=WHITE,         fontName='Helvetica-Bold', alignment=TA_CENTER, leading=28)
    s_hdr_sub   = PS('hs', fontSize=9,  textColor=C('#b0c4e8'), fontName='Helvetica',      alignment=TA_CENTER, leading=13)

    # section heading
    s_sec = PS('sec', fontSize=9.5, textColor=NAVY, fontName='Helvetica-Bold',
               spaceBefore=0, spaceAfter=2, leading=13, borderPadding=(0,0,2,0))

    # table header / cells
    s_th   = PS('th',  fontSize=8,   textColor=WHITE,     fontName='Helvetica-Bold', alignment=TA_CENTER, leading=11)
    s_th_l = PS('thl', fontSize=8,   textColor=WHITE,     fontName='Helvetica-Bold', alignment=TA_LEFT,   leading=11)
    s_td   = PS('td',  fontSize=8,   textColor=BLACK,     fontName='Helvetica',      alignment=TA_CENTER, leading=11)
    s_td_l = PS('tdl', fontSize=8,   textColor=BLACK,     fontName='Helvetica',      alignment=TA_LEFT,   leading=11)
    s_td_r = PS('tdr', fontSize=8,   textColor=DARK_GREY, fontName='Helvetica',      alignment=TA_RIGHT,  leading=11)
    s_mono = PS('mon', fontSize=7.5, textColor=BLACK,     fontName='Courier',        alignment=TA_CENTER, leading=11)

    # grade card
    s_grade_ltr  = PS('gl',  fontSize=44, textColor=g_fg,     fontName='Helvetica-Bold', alignment=TA_CENTER, leading=50)
    s_grade_lbl  = PS('glb', fontSize=7,  textColor=g_fg,     fontName='Helvetica-Bold', alignment=TA_CENTER, leading=10)
    s_score_big  = PS('sb',  fontSize=30, textColor=BLACK,    fontName='Helvetica-Bold', alignment=TA_CENTER, leading=36)
    s_score_lbl  = PS('sbl', fontSize=7,  textColor=DARK_GREY,fontName='Helvetica',      alignment=TA_CENTER, leading=10)
    s_stat_val   = PS('stv', fontSize=18, textColor=BLACK,    fontName='Helvetica-Bold', alignment=TA_CENTER, leading=22)
    s_stat_lbl   = PS('stl', fontSize=7,  textColor=DARK_GREY,fontName='Helvetica',      alignment=TA_CENTER, leading=10)
    s_action     = PS('act', fontSize=8,  textColor=DARK_GREY,fontName='Helvetica-Oblique', alignment=TA_CENTER, leading=11)

    story = []

    # ══════════════════════════════════════════════════════════════════════════
    # 1. FULL-BLEED HEADER BANNER
    # The table is widened to BLEED_W and positioned using negative insets via
    # a wrapper Table that spans the full page width including margins.
    # ══════════════════════════════════════════════════════════════════════════
    hdr_inner = Table(
        [[Paragraph('AutoGrade', s_hdr_title)],
         [Paragraph('PCB Quality Inspection Report', s_hdr_sub)]],
        colWidths=[W]
    )
    hdr_inner.setStyle(TableStyle([
        ('BACKGROUND',    (0,0), (-1,-1), NAVY),
        ('TOPPADDING',    (0,0), (0,0),   16),
        ('BOTTOMPADDING', (0,0), (0,0),    4),
        ('TOPPADDING',    (0,1), (0,1),    0),
        ('BOTTOMPADDING', (0,1), (0,1),   14),
        ('LEFTPADDING',   (0,0), (-1,-1),  0),
        ('RIGHTPADDING',  (0,0), (-1,-1),  0),
    ]))
    # Bleed wrapper: extend left/right by the margin amounts so it touches edges
    bleed_hdr = Table(
        [[Spacer(L_MAR, 1), hdr_inner, Spacer(R_MAR, 1)]],
        colWidths=[L_MAR, W, R_MAR]
    )
    bleed_hdr.setStyle(TableStyle([
        ('BACKGROUND',  (0,0), (-1,-1), NAVY),
        ('LEFTPADDING', (0,0), (-1,-1), 0),
        ('RIGHTPADDING',(0,0), (-1,-1), 0),
        ('TOPPADDING',  (0,0), (-1,-1), 0),
        ('BOTTOMPADDING',(0,0),(-1,-1), 0),
    ]))
    story.append(bleed_hdr)
    story.append(Spacer(1, 5*mm))

    # ══════════════════════════════════════════════════════════════════════════
    # 2. REPORT META INFO BAR  (timestamp · filename · model)
    # ══════════════════════════════════════════════════════════════════════════
    ts_str   = now.strftime('%d %B %Y   %I:%M %p')
    src_name = os.path.basename(original_path) if original_path else 'N/A'
    meta_tbl = Table(
        [[
            Paragraph(f'<b>Generated:</b>  {ts_str}', s_small),
            Paragraph(f'<b>File:</b>  {src_name}',    PS('fn', fontSize=7.5, textColor=DARK_GREY,
                                                          fontName='Helvetica', alignment=TA_CENTER, leading=10)),
            Paragraph('<b>System:</b>  AutoGrade v1.0', PS('sv', fontSize=7.5, textColor=DARK_GREY,
                                                            fontName='Helvetica', alignment=TA_RIGHT, leading=10)),
        ]],
        colWidths=[W*0.45, W*0.28, W*0.27]
    )
    meta_tbl.setStyle(TableStyle([
        ('BACKGROUND',    (0,0), (-1,-1), LIGHT_GREY),
        ('BOX',           (0,0), (-1,-1), 0.5, MID_GREY),
        ('TOPPADDING',    (0,0), (-1,-1), 5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('LEFTPADDING',   (0,0), (-1,-1), 8),
        ('RIGHTPADDING',  (0,0), (-1,-1), 8),
        ('VALIGN',        (0,0), (-1,-1), 'MIDDLE'),
    ]))
    story.append(meta_tbl)
    story.append(Spacer(1, 5*mm))

    # ══════════════════════════════════════════════════════════════════════════
    # 3. GRADE CARD
    # Left: grade letter (colour-coded).  Right: 3 stat boxes side-by-side.
    # Bottom: recommended action text.
    # ══════════════════════════════════════════════════════════════════════════
    action_map = {
        'A':      'Approve for shipping — meets all quality standards.',
        'B':      'Minor rework recommended — re-inspect after correction.',
        'C':      'Mandatory rework required before use.',
        'D':      'Major rework required — multiple significant defects detected.',
        'Reject': 'Critical defects detected — scrap or complete rework.',
    }

    # Grade letter cell
    grade_cell = Table(
        [[Paragraph(grade, s_grade_ltr)],
         [Paragraph('GRADE', s_grade_lbl)]],
        colWidths=[W * 0.20]
    )
    grade_cell.setStyle(TableStyle([
        ('BACKGROUND',    (0,0), (-1,-1), g_bg),
        ('TOPPADDING',    (0,0), (0,0),   12),
        ('BOTTOMPADDING', (0,0), (0,0),    2),
        ('TOPPADDING',    (0,1), (0,1),    0),
        ('BOTTOMPADDING', (0,1), (0,1),   10),
        ('LEFTPADDING',   (0,0), (-1,-1),  4),
        ('RIGHTPADDING',  (0,0), (-1,-1),  4),
        ('ALIGN',         (0,0), (-1,-1), 'CENTER'),
        ('VALIGN',        (0,0), (-1,-1), 'MIDDLE'),
        ('LINEAFTER',     (0,0), (0,-1),  1.5, g_bd),
    ]))

    # Score cell
    score_cell = Table(
        [[Paragraph(str(score), s_score_big)],
         [Paragraph('/100  Quality Score', s_score_lbl)]],
        colWidths=[W * 0.25]
    )
    score_cell.setStyle(TableStyle([
        ('BACKGROUND',    (0,0), (-1,-1), OFF_WHITE),
        ('TOPPADDING',    (0,0), (0,0),   10),
        ('BOTTOMPADDING', (0,0), (0,0),    2),
        ('TOPPADDING',    (0,1), (0,1),    0),
        ('BOTTOMPADDING', (0,1), (0,1),   10),
        ('ALIGN',         (0,0), (-1,-1), 'CENTER'),
        ('VALIGN',        (0,0), (-1,-1), 'MIDDLE'),
        ('LINEAFTER',     (0,0), (0,-1),  0.5, MID_GREY),
    ]))

    # Defect count cell
    def _stat_cell(val, label, width):
        t = Table(
            [[Paragraph(str(val), s_stat_val)],
             [Paragraph(label,    s_stat_lbl)]],
            colWidths=[width]
        )
        t.setStyle(TableStyle([
            ('BACKGROUND',    (0,0), (-1,-1), OFF_WHITE),
            ('TOPPADDING',    (0,0), (0,0),   10),
            ('BOTTOMPADDING', (0,0), (0,0),    2),
            ('TOPPADDING',    (0,1), (0,1),    0),
            ('BOTTOMPADDING', (0,1), (0,1),   10),
            ('ALIGN',         (0,0), (-1,-1), 'CENTER'),
            ('VALIGN',        (0,0), (-1,-1), 'MIDDLE'),
            ('LINEAFTER',     (0,0), (0,-1),  0.5, MID_GREY),
        ]))
        return t

    stat_w = (W - W*0.20 - W*0.25) / 3   # remaining width split evenly into 3 stat cells
    card_row = Table(
        [[grade_cell, score_cell,
          _stat_cell(result['defect_count'], 'Defects Found', stat_w),
          _stat_cell(f"{result['cleanliness']}%", 'Cleanliness', stat_w),
          _stat_cell(result['D'], 'Severity (D)', stat_w)]],
        colWidths=[W*0.20, W*0.25, stat_w, stat_w, stat_w]
    )
    card_row.setStyle(TableStyle([
        ('BOX',           (0,0), (-1,-1), 1.0, g_bd),
        ('TOPPADDING',    (0,0), (-1,-1), 0),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0),
        ('LEFTPADDING',   (0,0), (-1,-1), 0),
        ('RIGHTPADDING',  (0,0), (-1,-1), 0),
        ('VALIGN',        (0,0), (-1,-1), 'MIDDLE'),
    ]))
    story.append(KeepTogether([
        card_row,
        Spacer(1, 2),
        Table(
            [[Paragraph(f'Recommended Action:  {action_map.get(grade, "")}', s_action)]],
            colWidths=[W]
        ),
    ]))
    story.append(Spacer(1, 5*mm))

    # ══════════════════════════════════════════════════════════════════════════
    # 4. SCORE BREAKDOWN TABLE
    # ══════════════════════════════════════════════════════════════════════════
    story.append(HRFlowable(width='100%', thickness=0.5, color=MID_GREY, spaceAfter=3))
    story.append(Paragraph('Score Breakdown', s_sec))
    story.append(HRFlowable(width='100%', thickness=0.5, color=MID_GREY, spaceAfter=4))

    # Compute colour for each score bar (used in value column)
    breakdown_rows = [
        [Paragraph(h, s_th) for h in ['Metric', 'Symbol', 'Value', 'Weight', 'Description']],
        [
            Paragraph('Defect Severity', s_td_l),
            Paragraph('D',   s_mono),
            Paragraph(str(result['D']),   s_td),
            Paragraph('40 %', s_td),
            Paragraph('Weighted sum: severity × confidence × area', s_td_l),
        ],
        [
            Paragraph('Defect Density', s_td_l),
            Paragraph('\u03c1',  s_mono),          # rho
            Paragraph(str(result['rho']), s_td),
            Paragraph('30 %', s_td),
            Paragraph('Defects per 10,000 px\u00b2 of board area', s_td_l),
        ],
        [
            Paragraph('Zone Penalty', s_td_l),
            Paragraph('Z',   s_mono),
            Paragraph(str(result['Z']),   s_td),
            Paragraph('30 %', s_td),
            Paragraph('1.5\u00d7 multiplier for centre-zone defects', s_td_l),
        ],
        [
            Paragraph('<b>Final Score</b>', PS('fs', fontSize=8, textColor=NAVY,
                                              fontName='Helvetica-Bold', alignment=TA_LEFT, leading=11)),
            Paragraph('', s_td),
            Paragraph(f'<b>{score}</b>', PS('fsc', fontSize=9, textColor=g_fg,
                                            fontName='Helvetica-Bold', alignment=TA_CENTER, leading=12)),
            Paragraph('', s_td),
            Paragraph('100 \u2212 (0.40\u00d7D + 0.30\u00d7\u03c1 + 0.30\u00d7Z) \u00d7 100',
                      PS('fo', fontSize=7.5, textColor=DARK_GREY, fontName='Courier',
                         alignment=TA_LEFT, leading=10)),
        ],
    ]
    col_w = [W*0.26, W*0.09, W*0.10, W*0.10, 0]
    col_w[-1] = W - sum(col_w[:-1])   # fill remaining space exactly
    bt = Table(breakdown_rows, colWidths=col_w, repeatRows=1)
    bt.setStyle(TableStyle([
        # header row
        ('BACKGROUND',    (0,0), (-1,0),  ACCENT_BLUE),
        ('TOPPADDING',    (0,0), (-1,0),  6),
        ('BOTTOMPADDING', (0,0), (-1,0),  6),
        # alternating rows
        ('ROWBACKGROUNDS',(0,1), (-1,-2), [WHITE, LIGHT_GREY]),
        # summary/total row
        ('BACKGROUND',    (0,-1), (-1,-1), ACCENT_LIGHT),
        ('TOPPADDING',    (0,-1), (-1,-1), 6),
        ('BOTTOMPADDING', (0,-1), (-1,-1), 6),
        # borders
        ('BOX',           (0,0), (-1,-1), 0.5, MID_GREY),
        ('INNERGRID',     (0,0), (-1,-1), 0.3, MID_GREY),
        # padding
        ('TOPPADDING',    (0,1), (-1,-2), 5),
        ('BOTTOMPADDING', (0,1), (-1,-2), 5),
        ('LEFTPADDING',   (0,0), (-1,-1), 7),
        ('RIGHTPADDING',  (0,0), (-1,-1), 7),
        ('VALIGN',        (0,0), (-1,-1), 'MIDDLE'),
    ]))
    story.append(bt)
    story.append(Spacer(1, 5*mm))

    # ══════════════════════════════════════════════════════════════════════════
    # 5. INSPECTION IMAGES  (two equal columns, with border + caption)
    # ══════════════════════════════════════════════════════════════════════════
    story.append(HRFlowable(width='100%', thickness=0.5, color=MID_GREY, spaceAfter=3))
    story.append(Paragraph('Inspection Images', s_sec))
    story.append(HRFlowable(width='100%', thickness=0.5, color=MID_GREY, spaceAfter=4))

    GAP   = 5*mm
    img_w = (W - GAP) / 2
    img_h = img_w * 0.72           # fixed aspect ratio — proportional will shrink-to-fit

    try:
        orig_img = RLImage(original_path,  width=img_w, height=img_h, kind='proportional')
        ann_img  = RLImage(annotated_path, width=img_w, height=img_h, kind='proportional')

        def _img_box(img_el, caption_txt):
            """Wrap an image in a bordered cell with a caption row below."""
            t = Table(
                [[img_el],
                 [Paragraph(caption_txt, s_cap)]],
                colWidths=[img_w]
            )
            t.setStyle(TableStyle([
                ('BOX',           (0,0), (-1,-1), 0.5, MID_GREY),
                ('BACKGROUND',    (0,0), (0,0),   OFF_WHITE),
                ('BACKGROUND',    (0,1), (0,1),   LIGHT_GREY),
                ('ALIGN',         (0,0), (-1,-1), 'CENTER'),
                ('VALIGN',        (0,0), (-1,-1), 'MIDDLE'),
                ('TOPPADDING',    (0,0), (0,0),   4),
                ('BOTTOMPADDING', (0,0), (0,0),   4),
                ('TOPPADDING',    (0,1), (0,1),   3),
                ('BOTTOMPADDING', (0,1), (0,1),   4),
                ('LEFTPADDING',   (0,0), (-1,-1), 0),
                ('RIGHTPADDING',  (0,0), (-1,-1), 0),
            ]))
            return t

        # Build two image boxes and lay them out with a gap column directly
        orig_box = _img_box(orig_img, 'Original Image')
        ann_box  = _img_box(ann_img,  'Annotated \u2014 YOLO (blue) + VLM (gold)')
        img_with_gap = Table(
            [[orig_box, Spacer(GAP, 1), ann_box]],
            colWidths=[img_w, GAP, img_w]
        )
        img_with_gap.setStyle(TableStyle([
            ('LEFTPADDING',   (0,0), (-1,-1), 0),
            ('RIGHTPADDING',  (0,0), (-1,-1), 0),
            ('TOPPADDING',    (0,0), (-1,-1), 0),
            ('BOTTOMPADDING', (0,0), (-1,-1), 0),
        ]))
        story.append(img_with_gap)
    except Exception as _img_err:
        story.append(Paragraph(f'(Images unavailable: {_img_err})', s_body))

    story.append(Spacer(1, 5*mm))

    # ══════════════════════════════════════════════════════════════════════════
    # 6. DEFECT TABLE  (# | Class | Source | Confidence | Severity | Zone)
    # ══════════════════════════════════════════════════════════════════════════
    story.append(HRFlowable(width='100%', thickness=0.5, color=MID_GREY, spaceAfter=3))
    story.append(Paragraph('Detected Defects', s_sec))
    story.append(HRFlowable(width='100%', thickness=0.5, color=MID_GREY, spaceAfter=4))

    SOLDER_SEVERITY_PDF = {
        'solder_bridge': 0.88, 'lifted_pad': 0.82, 'tombstone': 0.80,
        'solder_burn': 0.75, 'cold_joint': 0.70, 'solder_ball': 0.65,
        'solder_defect': 0.65, 'insufficient_solder': 0.60, 'excess_solder': 0.50,
    }

    hdr_cols = ['#', 'Defect Class', 'Source', 'Confidence', 'Severity', 'Zone']
    defect_rows = [[Paragraph(h, s_th if i > 0 else s_th) for i, h in enumerate(hdr_cols)]]
    defect_rows[0][0] = Paragraph('#', s_th)
    defect_rows[0][1] = Paragraph('Defect Class', s_th_l)

    if result['defects']:
        for i, d in enumerate(result['defects'], 1):
            src     = d.get('source', 'yolo')
            src_lbl = 'VLM' if src == 'groq' else 'YOLO'
            sev     = SEVERITY_WEIGHTS.get(d['class'],
                        SOLDER_SEVERITY_PDF.get(d['class'], 0.50))
            sev_str = f"{sev:.2f}"
            conf_str = f"{d['confidence']:.3f}"
            zone_str = str(d.get('zone', '—'))
            defect_rows.append([
                Paragraph(str(i),          s_td),
                Paragraph(d['class'],       s_td_l),
                Paragraph(src_lbl,          s_td),
                Paragraph(conf_str,         s_mono),
                Paragraph(sev_str,          s_td),
                Paragraph(zone_str,         s_td),
            ])
    else:
        defect_rows.append([
            Paragraph('—', s_td),
            Paragraph('No defects detected — board is clean.', s_td_l),
            Paragraph('', s_td), Paragraph('', s_td),
            Paragraph('', s_td), Paragraph('', s_td),
        ])

    d_col_w = [W*0.055, W*0.30, W*0.09, W*0.12, W*0.11, W*0.125]
    # adjust last col to fill remaining space
    d_col_w[-1] = W - sum(d_col_w[:-1])
    dt = Table(defect_rows, colWidths=d_col_w, repeatRows=1)
    dt.setStyle(TableStyle([
        ('BACKGROUND',    (0,0), (-1,0),  ACCENT_BLUE),
        ('TOPPADDING',    (0,0), (-1,0),  6),
        ('BOTTOMPADDING', (0,0), (-1,0),  6),
        ('ROWBACKGROUNDS',(0,1), (-1,-1), [WHITE, LIGHT_GREY]),
        ('BOX',           (0,0), (-1,-1), 0.5, MID_GREY),
        ('INNERGRID',     (0,0), (-1,-1), 0.3, MID_GREY),
        ('TOPPADDING',    (0,1), (-1,-1), 5),
        ('BOTTOMPADDING', (0,1), (-1,-1), 5),
        ('LEFTPADDING',   (0,0), (-1,-1), 6),
        ('RIGHTPADDING',  (0,0), (-1,-1), 6),
        ('VALIGN',        (0,0), (-1,-1), 'MIDDLE'),
    ]))
    story.append(dt)

    # ══════════════════════════════════════════════════════════════════════════
    # 7. GRADE LEGEND  (compact reference block)
    # ══════════════════════════════════════════════════════════════════════════
    story.append(Spacer(1, 4*mm))
    legend_data = [
        [Paragraph('Grade', s_th),
         Paragraph('Score Range', s_th),
         Paragraph('Meaning', s_th_l),
         Paragraph('Action', s_th_l)],
        [Paragraph('A', PS('lA', fontSize=8, textColor=C('#1a7f37'), fontName='Helvetica-Bold', alignment=TA_CENTER)),
         Paragraph('90 – 100', s_td), Paragraph('Excellent quality', s_td_l), Paragraph('Approve for shipping', s_td_l)],
        [Paragraph('B', PS('lB', fontSize=8, textColor=C('#7d5900'), fontName='Helvetica-Bold', alignment=TA_CENTER)),
         Paragraph('75 – 89',  s_td), Paragraph('Good, minor issues', s_td_l), Paragraph('Minor rework, re-inspect', s_td_l)],
        [Paragraph('C', PS('lC', fontSize=8, textColor=C('#bc4c00'), fontName='Helvetica-Bold', alignment=TA_CENTER)),
         Paragraph('60 – 74',  s_td), Paragraph('Rework required', s_td_l),    Paragraph('Mandatory rework before use', s_td_l)],
        [Paragraph('D', PS('lD', fontSize=8, textColor=C('#c04b00'), fontName='Helvetica-Bold', alignment=TA_CENTER)),
         Paragraph('45 – 59',  s_td), Paragraph('Poor — major rework', s_td_l), Paragraph('Major rework required', s_td_l)],
        [Paragraph('Reject', PS('lR', fontSize=8, textColor=C('#b31d1d'), fontName='Helvetica-Bold', alignment=TA_CENTER)),
         Paragraph('< 45',     s_td), Paragraph('Critical defects', s_td_l),   Paragraph('Scrap or complete rework', s_td_l)],
    ]
    lg = Table(legend_data, colWidths=[W*0.10, W*0.18, W*0.35, W*0.37], repeatRows=1)
    lg.setStyle(TableStyle([
        ('BACKGROUND',    (0,0), (-1,0),  NAVY_MID),
        ('ROWBACKGROUNDS',(0,1), (-1,-1), [WHITE, LIGHT_GREY]),
        ('BOX',           (0,0), (-1,-1), 0.5, MID_GREY),
        ('INNERGRID',     (0,0), (-1,-1), 0.3, MID_GREY),
        ('TOPPADDING',    (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ('LEFTPADDING',   (0,0), (-1,-1), 6),
        ('RIGHTPADDING',  (0,0), (-1,-1), 6),
        ('VALIGN',        (0,0), (-1,-1), 'MIDDLE'),
    ]))
    story.append(lg)

    # ══════════════════════════════════════════════════════════════════════════
    # 8. FOOTER
    # ══════════════════════════════════════════════════════════════════════════
    story.append(Spacer(1, 6*mm))
    story.append(HRFlowable(width='100%', thickness=0.8, color=MID_GREY, spaceAfter=4))
    footer_tbl = Table(
        [[
            Paragraph('AutoGrade  \u2022  RV College of Engineering  \u2022  CSE Dept', s_foot),
            Paragraph(f'Team 110  \u2022  EL Project 2025-26', PS('fr', fontSize=7,
                textColor=DARK_GREY, fontName='Helvetica', alignment=TA_RIGHT, leading=10)),
        ]],
        colWidths=[W*0.60, W*0.40]
    )
    footer_tbl.setStyle(TableStyle([
        ('TOPPADDING',    (0,0), (-1,-1), 0),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0),
        ('LEFTPADDING',   (0,0), (-1,-1), 0),
        ('RIGHTPADDING',  (0,0), (-1,-1), 0),
        ('VALIGN',        (0,0), (-1,-1), 'TOP'),
    ]))
    story.append(footer_tbl)

    doc.build(story)
    return buf.getvalue()

# ═══════════════════════════════════════════════════════
# UI LAYOUT
# ═══════════════════════════════════════════════════════

# ── Header row  (title left · theme toggle right) ────────────
_hcol_l, _hcol_r = st.columns([5, 1])
with _hcol_l:
    st.markdown("""
    <div style='display:flex; align-items:baseline; gap:12px; margin-bottom:3px; margin-top:2px;
                animation: fadeSlideIn 0.6s ease both'>
      <h1 style='font-size:2.1rem; margin:0; letter-spacing:-1px; font-weight:800;
                 font-family:Inter,sans-serif;
                 background: linear-gradient(135deg, var(--text-primary) 0%, var(--accent) 60%, var(--accent-hover) 100%);
                 -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                 background-clip: text;
                 animation: titleGlow 4s ease-in-out infinite;'>AutoGrade</h1>
      <span style='font-size:0.65rem; font-weight:600; color:var(--accent); background:var(--accent-dim);
                   padding:2px 7px; border-radius:4px; letter-spacing:0.4px;
                   border:1px solid rgba(59,130,246,0.22); position:relative; top:-4px;
                   flex-shrink:0'>v1.0</span>
    </div>
    <p style='color:var(--text-label); font-size:0.79rem; margin:0; font-weight:400; letter-spacing:0.1px;
              animation: fadeSlideIn 0.6s 0.15s ease both; opacity:0; animation-fill-mode:both'>
        PCB Surface Defect Detection &amp; Quality Grading &nbsp;&middot;&nbsp; RVCE EL Project 2025&#8211;26
    </p>
    """, unsafe_allow_html=True)
with _hcol_r:
    st.markdown('<div style="padding-top:18px; text-align:right">', unsafe_allow_html=True)
    _lm_new = st.toggle(
        "Light" if not st.session_state.light_mode else "Dark",
        value=st.session_state.light_mode,
        key='_theme_toggle',
        help="Toggle display theme"
    )
    if _lm_new != st.session_state.light_mode:
        st.session_state.light_mode = _lm_new
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<hr style='border:none;border-top:1px solid var(--border);margin:4px 0 0 0'/>", unsafe_allow_html=True)

# ── Sidebar — Settings ──────────────────────────────────
with st.sidebar:
    st.markdown("### Detection Settings")
    conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.20, max_value=0.80,
        value=0.45, step=0.05,
        help="Higher = fewer but more confident detections. Recommended: 0.45"
    )
    iou_threshold = st.slider(
        "IoU Threshold (NMS)",
        min_value=0.20, max_value=0.70,
        value=0.40, step=0.05,
        help="Lower = more aggressive duplicate box removal."
    )
    st.divider()

    # ── Preprocessing controls ──────────────────────────
    st.markdown("### Preprocessing")
    st.caption("Helps real-world photos look more like training data.")

    use_preprocessing = st.toggle("Enable Preprocessing", value=False,
                                   help="Applies CLAHE, sharpening and denoising before detection.")

    if use_preprocessing:
        st.markdown("**CLAHE** — local contrast boost")
        use_clahe     = st.checkbox("Apply CLAHE", value=True)
        clahe_clip    = st.slider("Clip Limit",   1.0, 6.0, 2.0, 0.5,
                                   help="Higher = stronger contrast. 2–3 is usually best.")
        clahe_grid    = st.select_slider("Tile Grid Size", [4, 8, 16], value=8,
                                          help="Smaller tiles = more localised contrast.")

        st.markdown("**Unsharp Mask** — edge sharpening")
        use_sharpen       = st.checkbox("Apply Sharpening", value=True)
        sharpen_strength  = st.slider("Sharpen Strength", 0.5, 3.0, 1.5, 0.25,
                                       help="1.5 is a good starting point.")

        st.markdown("**Denoise** — remove sensor/JPEG noise")
        use_denoise   = st.checkbox("Apply Denoising", value=True)
        denoise_h     = st.slider("Denoise Strength", 3, 15, 6, 1,
                                   help="Higher = smoother. Don't go above 10 or you'll lose real detail.")
    else:
        use_clahe = use_sharpen = use_denoise = False
        clahe_clip = 2.0; clahe_grid = 8
        sharpen_strength = 1.5; denoise_h = 6

    st.divider()
    st.markdown("### Grading Weights")
    for _color, _label, _val, _desc in [
        ("#3b82f6", "Defect Severity", "40%", "Weighted sum of defect severities"),
        ("#14b8a6", "Defect Density",  "30%", "Defect area relative to board"),
        ("#a855f7", "Zone Penalty",    "30%", "Critical zone proximity factor"),
    ]:
        st.markdown(f"""
        <div style='display:flex;align-items:center;gap:10px;padding:7px 10px;
                    background:var(--bg-surface);border:1px solid var(--border);
                    border-radius:6px;margin-bottom:5px'>
            <span style='display:inline-block;width:3px;height:34px;border-radius:2px;
                         background:{_color};flex-shrink:0'></span>
            <div style='flex:1;min-width:0'>
                <div style='font-size:0.80rem;font-weight:700;color:var(--text-primary)'>{_label}</div>
                <div style='font-size:0.68rem;color:var(--text-secondary);white-space:nowrap;overflow:hidden;text-overflow:ellipsis'>{_desc}</div>
            </div>
            <div style='font-size:1.0rem;font-weight:700;color:{_color};flex-shrink:0'>{_val}</div>
        </div>
        """, unsafe_allow_html=True)
    st.divider()
    st.markdown("### Grade Thresholds")
    for _color, _grade, _score, _action in [
        ("#22c55e", "A", "90–100", "Ship"),
        ("#f59e0b", "B", "75–89",  "Minor rework"),
        ("#f97316", "C", "60–74",  "Mandatory rework"),
        ("#ef4444", "D", "45–59",  "Major rework"),
        ("#dc2626", "✕", "< 45",   "Scrap"),
    ]:
        st.markdown(f"""
        <div style='display:flex;align-items:center;gap:10px;padding:7px 10px;
                    background:var(--bg-surface);border:1px solid var(--border);
                    border-radius:6px;margin-bottom:5px'>
            <span style='display:inline-block;width:3px;height:34px;border-radius:2px;
                         background:{_color};flex-shrink:0'></span>
            <div style='display:flex;align-items:center;justify-content:center;
                        width:22px;height:22px;border-radius:4px;flex-shrink:0;
                        background:{_color}22;border:1px solid {_color}55'>
                <span style='font-size:0.72rem;font-weight:800;color:{_color}'>{_grade}</span>
            </div>
            <div style='flex:1'>
                <div style='font-size:0.80rem;font-weight:700;color:var(--text-primary)'>{_action}</div>
                <div style='font-size:0.68rem;color:var(--text-secondary)'>Score: {_score}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    st.divider()
    st.markdown("### Detectable Defects")
    _sidebar_defects = [
        ("#00c8dc", "Missing Hole",    "Absent drill hole"),
        ("#32c832", "Mouse Bite",      "Notch along PCB edge"),
        ("#ff3232", "Open Circuit",    "Broken trace"),
        ("#3232ff", "Short",           "Unintended trace bridge"),
        ("#ffa500", "Spur",            "Protruding copper spike"),
        ("#b400ff", "Spurious Copper", "Excess copper residue"),
    ]
    for _sc, _sn, _sd in _sidebar_defects:
        st.markdown(f"""
        <div style='display:flex;align-items:center;gap:10px;padding:7px 10px;
                    background:var(--bg-surface);border:1px solid var(--border);
                    border-radius:6px;margin-bottom:5px'>
            <span style='display:inline-block;width:3px;height:28px;border-radius:2px;
                         background:{_sc};flex-shrink:0'></span>
            <div>
                <div style='font-size:0.80rem;font-weight:700;color:var(--text-primary)'>{_sn}</div>
                <div style='font-size:0.70rem;color:var(--text-secondary)'>{_sd}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ── Input Tabs ──────────────────────────────────────────
tab_upload, tab_camera = st.tabs(["Upload Image", "Capture PCB"])

if 'uploader_key' not in st.session_state:
    st.session_state.uploader_key = 0
if 'camera_key' not in st.session_state:
    st.session_state.camera_key = 0
if 'use_sample_image' not in st.session_state:
    st.session_state.use_sample_image = False

image_source = None

# ── Handle "Try Sample Image" session state ──────────────────────────────
if st.session_state.get('use_sample_image', False):
    import glob as _glob
    _sample_dir = os.path.join(os.path.dirname(__file__), 'PCB')
    _samples = sorted(_glob.glob(os.path.join(_sample_dir, '*.jpg')))
    if _samples:
        # Pick the 3rd image (index 2) — gives a good chance of detections
        _sample_path = _samples[min(2, len(_samples)-1)]
        with open(_sample_path, 'rb') as _sf:
            _sample_bytes = _sf.read()
        image_source = BytesIO(_sample_bytes)
        image_source.name = os.path.basename(_sample_path)
        # Reset flag so subsequent reruns don't keep reloading
        st.session_state.use_sample_image = False
        st.info(f"🧪 Sample image loaded: `{image_source.name}` — running full inspection…")

with tab_upload:
    uploaded_file = st.file_uploader(
        "Upload PCB Image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, PNG",
        key=f"upload_{st.session_state.uploader_key}"
    )
    if uploaded_file:
        image_source = uploaded_file

with tab_camera:
    st.markdown("""
    <p style='color:var(--text-secondary); font-size:0.88rem; margin:0 0 6px 0'>
        📐 Align your PCB within the <span style='color:var(--accent)'>blue guide rectangle</span>,
        then click <strong style='color:var(--text-primary)'>Take Photo</strong>.
    </p>
    """, unsafe_allow_html=True)

    camera_image = st.camera_input("", label_visibility="collapsed", key=f"camera_{st.session_state.camera_key}")

    # ── Rectangle overlay on live webcam feed ──────────────
    st.markdown("""
    <style>
    @keyframes pulse-border {
      0% { box-shadow: 0 0 0 9999px rgba(0,0,0,0.40), 0 0 0 0 rgba(88,166,255,0.7); }
      50% { box-shadow: 0 0 0 9999px rgba(0,0,0,0.40), 0 0 0 10px rgba(88,166,255,0.0); }
      100% { box-shadow: 0 0 0 9999px rgba(0,0,0,0.40), 0 0 0 0 rgba(88,166,255,0); }
    }
    @keyframes pulse-text {
      0%, 100% { opacity: 1; }
      50% { opacity: 0.5; }
    }
    </style>
    <script>
    (function() {
        function injectOverlay() {
            var videoEl = document.querySelector('[data-testid="stCameraInput"] video');
            if (!videoEl) { setTimeout(injectOverlay, 300); return; }
            if (document.getElementById('ag-pcb-overlay')) return;

            var parent = videoEl.parentElement;
            var cs = window.getComputedStyle(parent);
            if (cs.position === 'static') parent.style.position = 'relative';

            var ov = document.createElement('div');
            ov.id = 'ag-pcb-overlay';
            ov.style.cssText = [
                'position:absolute','top:0','left:0','right:0','bottom:40px',
                'pointer-events:none','z-index:20','display:flex',
                'align-items:center','justify-content:center'
            ].join(';');

            ov.innerHTML = [
                '<div style="position:relative;width:72%;height:62%;',
                'border:2px dashed rgba(88,166,255,0.6);border-radius:8px;',
                'animation: pulse-border 2s infinite;">',
                  /* label */
                  '<div style="position:absolute;top:-28px;left:50%;',
                  'transform:translateX(-50%);color:#58a6ff;font-size:12px;',
                  'font-weight:bold;letter-spacing:3px;white-space:nowrap;',
                  'text-shadow:0 0 8px rgba(88,166,255,0.8); animation: pulse-text 2s infinite;">',
                  'HOLD STEADY ALIGN PCB</div>',
                  /* corners */
                  '<div style="position:absolute;top:-4px;left:-4px;width:24px;height:24px;border-top:4px solid #58a6ff;border-left:4px solid #58a6ff;border-radius:8px 0 0 0;"></div>',
                  '<div style="position:absolute;top:-4px;right:-4px;width:24px;height:24px;border-top:4px solid #58a6ff;border-right:4px solid #58a6ff;border-radius:0 8px 0 0;"></div>',
                  '<div style="position:absolute;bottom:-4px;left:-4px;width:24px;height:24px;border-bottom:4px solid #58a6ff;border-left:4px solid #58a6ff;border-radius:0 0 0 8px;"></div>',
                  '<div style="position:absolute;bottom:-4px;right:-4px;width:24px;height:24px;border-bottom:4px solid #58a6ff;border-right:4px solid #58a6ff;border-radius:0 0 8px 0;"></div>',
                  /* crosshairs */
                  '<div style="position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);width:24px;height:2px;background:rgba(88,166,255,0.6)"></div>',
                  '<div style="position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);width:2px;height:24px;background:rgba(88,166,255,0.6)"></div>',
                '</div>'
            ].join('');

            parent.appendChild(ov);
        }
        var obs = new MutationObserver(function() {
            if (!document.getElementById('ag-pcb-overlay')) injectOverlay();
        });
        obs.observe(document.body, {childList:true, subtree:true});
        injectOverlay();
    })();
    </script>
    """, unsafe_allow_html=True)

    if camera_image and image_source is None:
        image_source = camera_image

if image_source is not None:

    # Save image source (upload or camera) to temp
    with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp:
        tmp.write(image_source.read())
        tmp_path = tmp.name

    # ────────────────────────────────────────────────
    # STEP 0A — Blur Detection
    # ────────────────────────────────────────────────
    img_gray = cv2.imread(tmp_path, cv2.IMREAD_GRAYSCALE)
    if img_gray is not None:
        blur_variance = cv2.Laplacian(img_gray, cv2.CV_64F).var()
        if blur_variance < 40.0:  # Threshold for blurriness
            st.markdown(f"""
            <div style='background:var(--badge-B-bg);border:1px solid var(--badge-B-border);
                        border-radius:10px;padding:18px 24px;margin:12px 0'>
                <h4 style='color:var(--badge-B-fg);margin:0 0 6px 0'>⚠️ Blurry Image Detected</h4>
                <p style='color:var(--text-primary);margin:0 0 12px 0'>
                    The uploaded image appears to be out of focus (variance: {blur_variance:.1f}). 
                    For accurate defect detection, please ensure the PCB is well-lit and in focus.
                </p>
            </div>
            """, unsafe_allow_html=True)
            if st.button("🔄 Retake / Re-upload Image", use_container_width=True):
                st.session_state.uploader_key += 1
                st.session_state.camera_key += 1
                st.rerun()
            os.unlink(tmp_path)
            st.stop()

    # ────────────────────────────────────────────────
    # STEP 0B — PCB Gate Check (VLM)
    # ────────────────────────────────────────────────
    with st.spinner("🔎 Verifying image is a PCB..."):
        is_pcb, pcb_conf, pcb_reason, pcb_model = groq_vision.is_pcb_image(tmp_path)

    if not is_pcb:
        # High-confidence rejection (>=80% — override already happened inside groq_vision.py)
        st.markdown(f"""
        <div style='background:var(--badge-R-bg);border:1px solid var(--badge-R-border);
                    border-radius:10px;padding:18px 24px;margin:12px 0'>
            <h4 style='color:var(--badge-R-fg);margin:0 0 6px 0'>&#10060; Not a PCB Image</h4>
            <p style='color:var(--text-primary);margin:0'>
                VLM validation rejected this image with
                <b>{pcb_conf*100:.0f}% confidence</b>.<br>
                <span style='color:var(--text-secondary)'>{pcb_reason}</span>
            </p>
        </div>
        """, unsafe_allow_html=True)
        os.unlink(tmp_path)
        st.stop()
    elif pcb_conf == 0.0:
        # API failed — show warning but continue
        st.warning(f"⚠️ VLM PCB check skipped ({pcb_reason}). Proceeding with YOLO only.")
    elif "[Low-confidence rejection overridden" in pcb_reason:
        # Was flagged as non-PCB but with low confidence — show soft warning
        st.info(f"ℹ️ VLM was uncertain about this image ({pcb_conf*100:.0f}% confidence). Proceeding with inspection anyway.")

    # ────────────────────────────────────────────────
    # STEP 1 — Preprocessing (optional)
    # ────────────────────────────────────────────────
    if use_preprocessing and any([use_clahe, use_sharpen, use_denoise]):
        prep_bgr, prep_rgb = preprocess_pcb(
            tmp_path,
            use_clahe=use_clahe,       clahe_clip=clahe_clip, clahe_grid=clahe_grid,
            use_sharpen=use_sharpen,   sharpen_strength=sharpen_strength,
            use_denoise=use_denoise,   denoise_h=denoise_h
        )
        proc_path = tmp_path.replace('.jpg', '_proc.jpg')
        cv2.imwrite(proc_path, prep_bgr)
        model_input_path = proc_path
    else:
        prep_rgb         = None
        proc_path        = None
        model_input_path = tmp_path

    # ────────────────────────────────────────────────
    # STEP 2 — YOLO structural defect detection
    # ────────────────────────────────────────────────
    import time as _time
    with st.spinner("🔬 Step 1/2 — YOLO structural analysis..."):
        _yolo_t0 = _time.perf_counter()
        result = grade_pcb(model_input_path, model, conf=conf_threshold, iou=iou_threshold)
        annotated_img = get_annotated_image_clean(
            model_input_path, model,
            conf=conf_threshold, iou=iou_threshold
        )
        _yolo_ms = int((_time.perf_counter() - _yolo_t0) * 1000)

    # ────────────────────────────────────────────────
    # STEP 3 — VLM solder defect detection
    # ────────────────────────────────────────────────
    img_h_px, img_w_px = annotated_img.shape[:2]
    with st.spinner("🤖 Step 2/2 — VLM solder defect analysis..."):
        solder_defects, groq_err = groq_vision.detect_solder_defects(
            model_input_path, img_w_px, img_h_px
        )

    # Merge VLM solder defects into the result
    groq_defect_count = len(solder_defects)
    if solder_defects:
        # Annotate image with gold VLM boxes
        annotated_bgr = cv2.cvtColor(annotated_img, cv2.COLOR_RGB2BGR)
        annotated_bgr = groq_vision.draw_solder_defects(annotated_bgr, solder_defects)
        annotated_img = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        # Build unified defect entries compatible with grade_pcb output
        for sd in solder_defects:
            result['defects'].append({
                'class':      sd['class'],
                'confidence': sd['confidence'],
                'bbox':       sd['bbox'],
                'area':       sd['area'],
                'zone':       sd.get('zone', '—'),
                'source':     'groq',
            })
        result['defect_count'] += groq_defect_count

        # Re-score with merged defects
        from grading_engine import SEVERITY_WEIGHTS, GRADE_THRESHOLDS
        total_D = sum(
            SEVERITY_WEIGHTS.get(d['class'], 0.5) * d['confidence']
            for d in result['defects']
        )
        img_area = img_w_px * img_h_px
        total_area = sum(d.get('area', 0) for d in result['defects'])
        new_rho = round(total_area / img_area * 1e4, 4)
        new_score = max(0, round(100 - (0.40*total_D + 0.30*new_rho + 0.30*result['Z']) * 100, 1))
        result['D']     = round(total_D, 4)
        result['rho']   = new_rho
        result['score'] = new_score
        # Re-grade
        for grade_letter, threshold in sorted(GRADE_THRESHOLDS.items(),
                                             key=lambda x: x[1], reverse=True):
            if new_score >= threshold:
                result['grade'] = grade_letter
                break
        else:
            result['grade'] = 'Reject'

    # Save merged annotated image
    annotated_tmp = tmp_path.replace('.jpg', '_annotated.jpg')
    cv2.imwrite(annotated_tmp, cv2.cvtColor(annotated_img, cv2.COLOR_RGB2BGR))

    # ── Auto-log this inspection (only once per image) ───────
    if 'logged_images' not in st.session_state:
        st.session_state.logged_images = set()
        
    file_uid = getattr(image_source, "file_id", getattr(image_source, "name", "unknown"))
    
    if file_uid not in st.session_state.logged_images:
        _src = 'camera' if (camera_image is not None and image_source is camera_image) else 'upload'
        log_inspection(result, annotated_tmp, source=_src)
        st.session_state.logged_images.add(file_uid)

    # ── VLM status badge ────────────────────────────────
    if groq_err:
        st.markdown(f"""
        <div class='ag-status ag-status-warn'>
            <span class='ag-status-dot'></span>
            VLM solder scan: {groq_err}
        </div>
        """, unsafe_allow_html=True)
    elif groq_defect_count > 0:
        st.markdown(f"""
        <div class='ag-status ag-status-warn'>
            <span class='ag-status-dot'></span>
            VLM detected {groq_defect_count} additional solder defect{"s" if groq_defect_count>1 else ""}
            <span style='color:var(--text-muted);font-size:0.78rem;margin-left:4px'>(shown in gold boxes)</span>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class='ag-status ag-status-ok'>
            <span class='ag-status-dot'></span>
            VLM: No solder defects detected
        </div>
        """, unsafe_allow_html=True)


    # ── Images panel ────────────────────────────────────
    _sec = lambda t: f"<div class='ag-section-label'><span class='ag-section-bar'></span><span class='ag-section-text'>{t}</span><span class='ag-section-rule'></span></div>"
    if prep_rgb is not None:
        # 3-panel: original | preprocessed | detected
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(_sec("Original"), unsafe_allow_html=True)
            st.image(Image.open(tmp_path), use_container_width=True)
        with col2:
            st.markdown(_sec("Preprocessed"), unsafe_allow_html=True)
            st.image(prep_rgb, use_container_width=True)
        with col3:
            st.markdown(_sec("Detected Defects"), unsafe_allow_html=True)
            st.image(annotated_img, use_container_width=True)
    else:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(_sec("Original Image"), unsafe_allow_html=True)
            st.image(Image.open(tmp_path), use_container_width=True)
        with col2:
            st.markdown(_sec("Detected Defects"), unsafe_allow_html=True)
            st.image(annotated_img, use_container_width=True)

    st.markdown("<div class='ag-section-label'><span class='ag-section-bar'></span><span class='ag-section-text'>Quality Grade</span><span class='ag-section-rule'></span></div>", unsafe_allow_html=True)

    # ── Grade display ───────────────────────────────────
    grade = result['grade']
    score = result['score']

    grade_class = f"grade-{grade.replace(' ','')}"
    verdict_class = f"verdict-{grade.replace(' ','')}"
    verdict_map = {
        'A':      'Approve for shipping — meets quality standards.',
        'B':      'Minor rework recommended — re-inspect after fixing.',
        'C':      'Mandatory rework before use.',
        'D':      'Major rework required — multiple significant defects detected.',
        'Reject': 'Critical defects — scrap or complete rework.'
    }

    st.markdown(f"""
    <div style='display:flex; align-items:center; gap:24px; margin-bottom:8px'>
        <div class='grade-badge {grade_class}'>{grade}</div>
        <div>
            <div style='font-size:1.6rem; font-weight:700; color:var(--text-primary); font-family:"JetBrains Mono",monospace'>{score}<span style='font-size:0.85rem; color:var(--text-secondary); font-weight:400'> / 100</span></div>
            <div style='color:var(--text-label); font-size:0.72rem; text-transform:uppercase; letter-spacing:0.8px; font-weight:600'>Quality Score</div>
        </div>
    </div>
    <div class='verdict-box {verdict_class}'>{verdict_map.get(grade,'')}</div>
    """, unsafe_allow_html=True)

    # ── Defect Class Legend (Sidebar) ───────────────────────────────────
    with st.sidebar:
        st.markdown("<div class='ag-section-label'><span class='ag-section-bar'></span><span class='ag-section-text'>Defect Legend</span><span class='ag-section-rule'></span></div>", unsafe_allow_html=True)
        _defect_legend = [
            ("#00c8dc", "Missing Hole",    "Absent drill hole"),
            ("#32c832", "Mouse Bite",      "Notch along edge"),
            ("#ff3232", "Open Circuit",    "Broken trace"),
            ("#3232ff", "Short",           "Unintended bridge"),
            ("#ffa500", "Spur",            "Copper spike"),
            ("#b400ff", "Spurious Copper", "Excess blob"),
        ]
        for _color, _name, _desc in _defect_legend:
            st.markdown(f"""
            <div class='ag-legend-item' style='margin-bottom:8px; display:flex; align-items:center; gap:8px'>
                <span class='ag-swatch' style='background:{_color}; width:12px; height:12px; border-radius:3px; display:inline-block'></span>
                <span style='font-size:0.8rem; font-weight:600'>{_name}</span>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div class='ag-section-label'><span class='ag-section-bar'></span><span class='ag-section-text'>Inspection Metrics</span><span class='ag-section-rule'></span></div>", unsafe_allow_html=True)

    # ── Metrics row ─────────────────────────────────────
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Defects Found",  result['defect_count'])
    m2.metric("Cleanliness",    f"{result['cleanliness']}%")
    m3.metric("Defect Score",   result['D'])
    m4.metric("Zone Penalty",   result['Z'])
    m5.metric("Inference", f"{_yolo_ms} ms", help="YOLO detection time on CPU/GPU")

    # ── Defect table ────────────────────────────────────
    st.markdown("<div class='ag-section-label'><span class='ag-section-bar'></span><span class='ag-section-text'>Defect Breakdown</span><span class='ag-section-rule'></span></div>", unsafe_allow_html=True)
    if result['defects']:
        _solder_sev = {
            'solder_bridge': 0.88, 'lifted_pad': 0.82, 'tombstone': 0.80,
            'solder_burn': 0.75,   'cold_joint': 0.70,  'solder_ball': 0.65,
            'solder_defect': 0.65, 'insufficient_solder': 0.60, 'excess_solder': 0.50,
        }
        df = pd.DataFrame([{
            "Defect Class":    d['class'],
            "Source":          d.get('source', 'yolo').upper(),
            "Confidence":      round(d['confidence'], 3),
            "Severity Weight": SEVERITY_WEIGHTS.get(d['class'],
                                   _solder_sev.get(d['class'], 0.65)),
            "Zone":            d.get('zone', '\u2014'),
            "Area %":          round(d.get('area_pct', 0), 3),
        } for d in result['defects']])
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.markdown("""
        <div class='ag-status ag-status-ok'>
            <span class='ag-status-dot'></span>
            No defects detected — board is clean.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div class='ag-section-label'><span class='ag-section-bar'></span><span class='ag-section-text'>Export Report</span><span class='ag-section-rule'></span></div>", unsafe_allow_html=True)

    # ── PDF Export ──────────────────────────────────────
    pdf_bytes = generate_pdf(result, tmp_path, annotated_tmp)
    st.download_button(
        label="Download PDF Report",
        data=pdf_bytes,
        file_name=f"AutoGrade_{grade}_{score}_{datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5, minutes=30))).strftime('%Y%m%d_%H%M%S')}.pdf",
        mime="application/pdf",
        use_container_width=True
    )

    st.markdown("<div style='margin-top:12px'></div>", unsafe_allow_html=True)

    # ── Model Card Expander ──────────────────────────────
    with st.expander("Model Card — Architecture & Training Details", expanded=False):
        mc1, mc2 = st.columns(2)
        with mc1:
            st.markdown("""
            **Architecture**: YOLOv8n (nano) — Ultralytics

            **Backbone**: CSPDarkNet with C2f modules  
            **Neck**: PANet (Path Aggregation Network)  
            **Head**: Decoupled anchor-free detection head  
            **Parameters**: ~3.2M  
            **Input size**: 640 × 640 px (auto-scaled)

            **Dataset**: Combined (DeepPCB + custom real-world PCB images)  
            **Classes**: 6 defect types  
            **Train / Val split**: 80% / 20%  
            **Val set**: 428 images · 2,163 instances  
            **Epochs**: 45 (best checkpoint)  
            **Augmentation**: Mosaic, flip, HSV jitter, scale
            """)
        with mc2:
            st.markdown("""
            **Per-class Metrics — best.pt (Epoch 45)**

            | Defect Class | P | R | mAP@50 |
            |---|---|---|---|
            | Missing Hole | 0.954 | 0.769 | 0.811 |
            | Mouse Bite | 0.898 | 0.730 | 0.771 |
            | Open Circuit | 0.922 | 0.609 | 0.653 |
            | Short | 0.919 | 0.751 | 0.788 |
            | Spur | 0.916 | 0.655 | 0.707 |
            | Spurious Copper | 0.897 | 0.629 | 0.669 |
            | **Overall** | **0.918** | **0.690** | **0.733** |

            *A Vision Language Model (VLM) handles solder defects not in the YOLO training set.*
            """)
        st.markdown("""
        **Overall Model Metrics**: mAP@50 = 0.733 · mAP@50-95 = 0.485 · Precision = 0.918 · Recall = 0.690 · F1 = 0.789  
        **Inference backend**: Ultralytics YOLO (PyTorch) + Vision Language Model (VLM)  
        **Hardware tested on**: CPU inference ~180-400ms · GPU (T4) ~28ms
        """)

    # Cleanup
    try:
        os.unlink(tmp_path)
        os.unlink(annotated_tmp)
        if proc_path:
            os.unlink(proc_path)
    except:
        pass

else:
    # ── Empty state — model metrics strip + CTA ─────────────────────────────

    # ── Hero ─────────────────────────────────────────────────────────────────
    st.markdown("""
    <style>
      .ag-hero-wrap { animation: fadeSlideIn 0.5s ease both; }
      .ag-hero-icon {
        display: inline-flex; align-items: center; justify-content: center;
        width: 60px; height: 60px; border-radius: 14px;
        background: var(--accent-dim); border: 1px solid rgba(59,130,246,0.22);
        position: relative; overflow: hidden;
        animation: floatIcon 3.5s ease-in-out infinite;
        box-shadow: 0 4px 20px rgba(59,130,246,0.15);
      }
      .ag-hero-icon::after {
        content: '';
        position: absolute; left: 0; right: 0; height: 2px;
        background: linear-gradient(90deg, transparent, rgba(59,130,246,0.7), transparent);
        animation: scanLine 2.5s ease-in-out infinite;
      }
      .ag-hero-title {
        font-size: 1.2rem; font-weight: 700; color: var(--text-primary);
        margin-top: 12px; letter-spacing: -0.3px;
        animation: fadeSlideIn 0.5s 0.1s ease both; opacity: 0; animation-fill-mode: both;
      }
      .ag-hero-sub {
        font-size: 0.82rem; margin-top: 6px; color: var(--text-secondary);
        animation: fadeSlideIn 0.5s 0.2s ease both; opacity: 0; animation-fill-mode: both;
      }
    </style>
    <div class='ag-hero-wrap' style='text-align:center; padding:20px 0 14px 0'>
        <div class='ag-hero-icon'>
            <svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="var(--accent)" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
                <rect x="2" y="4" width="20" height="16" rx="2"/>
                <path d="M6 4V2M10 4V2M14 4V2M18 4V2M6 20v2M10 20v2M14 20v2M18 20v2"/>
                <line x1="6" y1="10" x2="18" y2="10"/>
                <line x1="6" y1="14" x2="18" y2="14"/>
                <line x1="10" y1="8" x2="10" y2="16"/>
                <line x1="14" y1="8" x2="14" y2="16"/>
            </svg>
        </div>
        <div class='ag-hero-title'>Upload a PCB image to begin inspection</div>
        <div class='ag-hero-sub'>Supports JPG &amp; PNG &nbsp;&middot;&nbsp; Real PCBs and dataset images &nbsp;&middot;&nbsp; Dual-engine: YOLO + VLM</div>
    </div>
    """, unsafe_allow_html=True)

    # ── Model Performance Metrics Strip ──────────────────────────────────────
    st.markdown("<div class='ag-section-label' style='justify-content:center'><span class='ag-section-bar'></span><span class='ag-section-text'>Model Performance</span><span class='ag-section-bar'></span></div>", unsafe_allow_html=True)
    _sc1, _sc2, _sc3, _sc4 = st.columns(4)
    with _sc1:
        st.markdown("""
        <div class='ag-stat-card'>
            <div class='ag-stat-value'>73.3%</div>
            <div class='ag-stat-label'>mAP@50</div>
            <div class='ag-stat-sub'>Mean avg. precision</div>
        </div>
        """, unsafe_allow_html=True)
    with _sc2:
        st.markdown("""
        <div class='ag-stat-card'>
            <div class='ag-stat-value'>78.9%</div>
            <div class='ag-stat-label'>F1 Score</div>
            <div class='ag-stat-sub'>Harmonic mean P/R</div>
        </div>
        """, unsafe_allow_html=True)
    with _sc3:
        st.markdown("""
        <div class='ag-stat-card'>
            <div class='ag-stat-value'>91.8%</div>
            <div class='ag-stat-label'>Precision</div>
            <div class='ag-stat-sub'>TP / (TP + FP)</div>
        </div>
        """, unsafe_allow_html=True)
    with _sc4:
        st.markdown("""
        <div class='ag-stat-card'>
            <div class='ag-stat-value'>69.0%</div>
            <div class='ag-stat-label'>Recall</div>
            <div class='ag-stat-sub'>TP / (TP + FN)</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='margin-top:14px'></div>", unsafe_allow_html=True)

    # ── "Try Sample Image" button ─────────────────────────────────────────────
    _btn_col = st.columns([1, 2, 1])[1]
    with _btn_col:
        st.markdown("<div class='ag-btn-primary'>", unsafe_allow_html=True)
        if st.button("Try a sample defective PCB", use_container_width=True,
                     help="Load a built-in PCB image with known defects to demo the system",
                     key="try_sample_btn"):
            st.session_state['use_sample_image'] = True
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

# ── Footer ───────────────────────────────────────────────────────────────────
st.markdown("<div style='margin-top:8px'></div>", unsafe_allow_html=True)
st.markdown("""
<hr style='border-color:var(--border);margin:0 0 12px 0'/>
<div style='text-align:center;font-size:0.78rem;color:var(--text-muted);padding:0 0 18px 0;
            font-family:Inter,sans-serif;line-height:1.8'>
    <span style='color:var(--text-secondary);font-weight:600'>AutoGrade v1.0</span>
    &nbsp;·&nbsp;
    Saamarth S, Pratheeksha M R, Aditya Adiga, Aniruddh N, Stuthi Prabhakar
    &nbsp;·&nbsp;
    <span style='color:var(--text-secondary)'>RV College of Engineering, Bangalore</span>
    &nbsp;·&nbsp;
    EL Project 2025-26
    &nbsp;·&nbsp;
    <a href='https://github.com/SaamarthS/AutoGrade-Automatic-PCB-Quality-detection'
       target='_blank'
       style='color:var(--accent);text-decoration:none;font-weight:600'>GitHub ↗</a>
</div>
""", unsafe_allow_html=True)