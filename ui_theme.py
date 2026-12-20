"""Tombow Kids-Inspired Playful Japanese Stationery Editorial Theme for ClarityBio Studio."""

from __future__ import annotations

import base64
import html
import io
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st


# Playful Japanese stationery mascot SVG logo (MONO-blue + sunny yellow + coral pencil-flask emblem)
TOMBOW_BIO_LOGO_SVG = """
<svg width="44" height="44" viewBox="0 0 56 56" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="ClarityBio Stationery Logo">
  <rect x="2" y="2" width="52" height="52" rx="16" fill="#FFFFFF" stroke="#005DCF" stroke-width="2.5"/>
  <!-- Cute rounded flask body -->
  <path d="M23 13H33V21L41 36C42.2 38.2 40.6 41 38 41H18C15.4 41 13.8 38.2 15 36L23 21V13Z" fill="#E6F6FF" stroke="#1A1A1A" stroke-width="2.2" stroke-linejoin="round"/>
  <!-- Cheerful liquid wave inside flask -->
  <path d="M17.5 32.5C21 30.5 25 34.5 29 32.5C33 30.5 36.5 32.5 38.5 33.5L39.5 36.5C40.1 38 39 39.8 37.3 39.8H18.7C17 39.8 15.9 38 16.5 36.5L17.5 32.5Z" fill="#66CCFF"/>
  <!-- Tiny bar chart inside -->
  <rect x="21.5" y="33" width="3.2" height="5.5" rx="1.2" fill="#FF673E"/>
  <rect x="26.4" y="29.5" width="3.2" height="9" rx="1.2" fill="#FFD43B"/>
  <rect x="31.3" y="31.5" width="3.2" height="7" rx="1.2" fill="#005DCF"/>
  <!-- Flask neck rim -->
  <rect x="20.5" y="10.5" width="15" height="3.6" rx="1.8" fill="#FF673E" stroke="#1A1A1A" stroke-width="1.8"/>
  <!-- Cute floating sparkle -->
  <circle cx="43.5" cy="14.5" r="3" fill="#FFD43B"/>
</svg>
""".strip()

# Cute floating pencil-and-ruler SVG accent for module mastheads (Tombow Kids character vibe)
MASCOT_PENCIL_SVG = """
<svg width="46" height="46" viewBox="0 0 56 56" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <circle cx="28" cy="28" r="25" fill="#FFF9DB" stroke="#FFD43B" stroke-width="2.5"/>
  <g transform="rotate(-32 28 28)">
    <rect x="23" y="12" width="10" height="24" rx="2.5" fill="#FFD43B" stroke="#1A1A1A" stroke-width="2"/>
    <rect x="23" y="12" width="10" height="6" rx="2" fill="#FF673E" stroke="#1A1A1A" stroke-width="2"/>
    <polygon points="23,36 33,36 28,45" fill="#FDE68A" stroke="#1A1A1A" stroke-width="2" stroke-linejoin="round"/>
    <polygon points="26.5,42 29.5,42 28,45" fill="#1A1A1A"/>
    <!-- Cute kawaii eyes -->
    <circle cx="26" cy="25" r="1.2" fill="#1A1A1A"/>
    <circle cx="30" cy="25" r="1.2" fill="#1A1A1A"/>
    <path d="M26.5 28C27.4 29 28.6 29 29.5 28" stroke="#1A1A1A" stroke-width="1.4" stroke-linecap="round"/>
  </g>
</svg>
""".strip()

MODULE_ACCENT_COLORS: Dict[str, str] = {
    "01": "#FF673E",  # Coral Orange
    "02": "#005DCF",  # Tombow MONO Blue
    "03": "#F59E0B",  # Sunny Pencil Yellow-Amber
    "04": "#16A34A",  # Leaf Green
    "05": "#8867A8",  # Tombow Pastel Purple
    "06": "#0284C7",  # Clear Sky Blue
    "07": "#E11D48",  # Strawberry Red
    "08": "#1E40AF",  # Royal Notebook Blue
}


TOMBOW_KIDS_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;600;700&family=M+PLUS+Rounded+1c:wght@400;500;700;800&family=Noto+Sans+TC:wght@400;500;700&display=swap');

:root {
    --tb-sky: #66CCFF;
    --tb-sky-soft: #E8F7FF;
    --tb-sky-deep: #005DCF;
    --tb-coral: #FF673E;
    --tb-coral-dark: #D94822;
    --tb-yellow: #FFD43B;
    --tb-green: #16A34A;
    --tb-purple: #8867A8;
    --tb-red: #B70031;
    --tb-white: #FFFFFF;
    --tb-ink: #1A1A1A;
    --tb-muted: #5C6370;
    --tb-shadow-card: 0 7px 0 rgba(0, 93, 207, 0.14), 0 12px 28px rgba(0, 93, 207, 0.10);
    --tb-font-ui: 'M PLUS Rounded 1c', 'Noto Sans TC', 'Hiragino Maru Gothic Pro', -apple-system, BlinkMacSystemFont, sans-serif;
    --tb-font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
}

/* ===== Smooth Scrolling ===== */
html, body, .stApp, [data-testid="stAppViewContainer"], section.main {
    scroll-behavior: smooth !important;
}

/* ===== Hide Default Streamlit Chrome ===== */
#MainMenu,
footer,
[data-testid="stDecoration"],
[data-testid="stToolbar"],
[data-testid="stStatusWidget"] {
    display: none !important;
    visibility: hidden !important;
}

header[data-testid="stHeader"] {
    background: transparent !important;
    height: 0 !important;
    min-height: 0 !important;
    border: none !important;
}

[data-testid="collapsedControl"] {
    top: 14px !important;
    left: 14px !important;
    background: #FFFFFF !important;
    border: 2.5px solid #005DCF !important;
    border-radius: 14px !important;
    color: #005DCF !important;
    box-shadow: 0 4px 0 rgba(0, 93, 207, 0.2) !important;
    z-index: 999 !important;
}

/* ===== Iconic Tombow Kids Bright Sky-Blue Canvas (#66CCFF) with Playful Soft Dots ===== */
html, body, .stApp {
    background-color: #66CCFF !important;
    color: var(--tb-ink) !important;
    font-family: var(--tb-font-ui);
    -webkit-font-smoothing: antialiased;
}

.stApp {
    background:
        radial-gradient(circle at 14px 14px, rgba(255, 255, 255, 0.24) 2.5px, transparent 0) 0 0 / 34px 34px,
        linear-gradient(180deg, #74D2FF 0%, #66CCFF 55%, #5AC4FA 100%) !important;
    background-attachment: fixed !important;
}

[data-testid="stAppViewContainer"] {
    background: transparent !important;
}

.block-container {
    padding-top: 1.4rem !important;
    padding-bottom: 3rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 1420px !important;
}

/* ===== Friendly Rounded Typography (Strictly Protects Material Symbols Icons!) ===== */
h1, h2, h3, h4, h5, h6,
p, label, button, input, textarea {
    font-family: var(--tb-font-ui);
}

[data-testid="stIconMaterial"],
.material-symbols-rounded,
.material-icons,
span[translate="no"] {
    font-family: 'Material Symbols Rounded', 'Material Icons' !important;
    font-feature-settings: 'liga' !important;
    -webkit-font-feature-settings: 'liga' !important;
}

code, pre, .cb-mono {
    font-family: var(--tb-font-mono) !important;
    font-variant-numeric: tabular-nums !important;
}

/* ===== Crisp White Rounded Notebook Sidebar ===== */
section[data-testid="stSidebar"] {
    background: transparent !important;
    border-right: none !important;
}

section[data-testid="stSidebar"] > div:first-child {
    background: #FFFFFF !important;
    border: 3px solid #FFFFFF !important;
    box-shadow: 0 8px 0 rgba(0, 93, 207, 0.16), 0 14px 28px rgba(0, 93, 207, 0.12) !important;
    border-radius: 26px !important;
    margin: 14px 8px 14px 14px !important;
    height: calc(100vh - 28px) !important;
    padding: 1.2rem 1rem !important;
}

/* ===== Tombow Kids Floating Bob Animation ===== */
@keyframes tbFloat {
    0%, 100% { transform: translateY(0px); }
    50%      { transform: translateY(-6px); }
}

/* ===== Playful White Cloud/Paper Module Masthead + Speech Bubble ===== */
.cb-masthead {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    padding: 1.15rem 1.5rem;
    margin: 0.45rem 0 1.2rem 0;
    border-radius: 26px;
    background: #FFFFFF;
    border: 3px solid #FFFFFF;
    box-shadow: var(--tb-shadow-card);
}

.cb-masthead-left {
    display: flex;
    align-items: center;
    gap: 1rem;
}

.cb-masthead-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 52px;
    height: 52px;
    border-radius: 18px;
    font-family: var(--tb-font-mono) !important;
    font-size: 1.35rem;
    font-weight: 800;
    color: #FFFFFF;
    flex-shrink: 0;
    box-shadow: 0 4px 0 rgba(0, 0, 0, 0.15);
}

.cb-masthead-titles h2 {
    margin: 0 !important;
    font-size: 1.52rem !important;
    font-weight: 800 !important;
    color: #1A1A1A !important;
    line-height: 1.25 !important;
}

.cb-masthead-titles p {
    margin: 0.25rem 0 0 0 !important;
    font-size: 0.88rem !important;
    color: #5C6370 !important;
    line-height: 1.55 !important;
    max-width: 720px;
}

.cb-masthead-right {
    display: flex;
    align-items: center;
    gap: 0.7rem;
}

.cb-speech-bubble {
    position: relative;
    background: #FFF9DB;
    border: 2px solid #FFD43B;
    color: #7C4A03;
    padding: 0.42rem 0.9rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 700;
    white-space: nowrap;
}

.cb-mascot-bob {
    display: inline-flex;
    animation: tbFloat 3.4s ease-in-out infinite;
}

/* ===== 4 Cheerful White Rounded KPI Cards ===== */
.cb-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 1rem;
    margin-bottom: 1.25rem;
}

@media (max-width: 980px) {
    .cb-kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

.cb-kpi-card {
    padding: 1rem 1.2rem;
    border-radius: 22px;
    background: #FFFFFF;
    border: 2.5px solid #E5F5FF;
    box-shadow: var(--tb-shadow-card);
    transition: transform 0.18s ease;
}

.cb-kpi-card:hover {
    transform: translateY(-3px);
}

.cb-kpi-label {
    font-size: 0.76rem;
    font-weight: 700;
    color: #5C6370;
    margin-bottom: 0.35rem;
    display: flex;
    align-items: center;
    gap: 0.42rem;
}

.cb-kpi-dot {
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 50%;
    flex-shrink: 0;
}

.cb-kpi-value {
    font-family: var(--tb-font-mono) !important;
    font-variant-numeric: tabular-nums !important;
    font-size: 1.62rem;
    font-weight: 800;
    color: #1A1A1A;
    line-height: 1.2;
}

.cb-kpi-value.cb-kpi-text {
    font-family: var(--tb-font-ui) !important;
    font-size: 1.05rem;
    font-weight: 800;
    color: #005DCF;
    line-height: 1.38;
}

.cb-kpi-sub {
    margin-top: 0.32rem;
    font-size: 0.75rem;
    color: #767475;
}

/* ===== Bordered Containers -> Crisp White Rounded Stationery Cards ===== */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF !important;
    border: 2.5px solid #FFFFFF !important;
    border-radius: 24px !important;
    box-shadow: var(--tb-shadow-card) !important;
    padding: 1.25rem 1.4rem !important;
    margin-bottom: 1.1rem !important;
}

.cb-panel-title {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.6rem;
    font-size: 1.02rem;
    font-weight: 800;
    color: #1A1A1A;
    margin: 0 0 0.9rem 0;
    padding-bottom: 0.6rem;
    border-bottom: 2.5px dashed #CBEBFF;
}

.cb-panel-kicker {
    font-family: var(--tb-font-mono) !important;
    font-size: 0.72rem;
    font-weight: 700;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    background: #E8F7FF;
    border: 1.5px solid #99DDFF;
    color: #005DCF;
    letter-spacing: 0.04em;
}

/* ===== Playful Rounded Expanders (Zero Icon Overlap!) ===== */
[data-testid="stExpander"] {
    background: #F7FCFF !important;
    border: 2px solid #D1EEFF !important;
    border-radius: 18px !important;
    margin-bottom: 0.68rem !important;
    overflow: visible !important;
}

[data-testid="stExpander"] summary {
    padding: 0.72rem 1rem !important;
    font-weight: 700 !important;
    font-size: 0.88rem !important;
    line-height: 1.45 !important;
    color: #1A1A1A !important;
    background: #F0F9FF !important;
    border-radius: 16px !important;
    display: flex !important;
    align-items: center !important;
    gap: 0.5rem !important;
}

[data-testid="stExpander"] summary > span {
    display: inline-flex !important;
    align-items: center !important;
    gap: 0.45rem !important;
}

[data-testid="stExpander"] summary:hover {
    background: #E0F4FF !important;
    color: #005DCF !important;
}

[data-testid="stExpanderDetails"] {
    padding: 0.7rem 1rem 0.95rem 1rem !important;
    border-top: 1.5px dashed #CBEBFF;
}

/* ===== Cheerful Pill Tabs ===== */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.4rem !important;
    background: #EDF8FF !important;
    padding: 0.32rem !important;
    border-radius: 999px !important;
    border: 2px solid #CBEBFF !important;
    margin-bottom: 1.1rem !important;
    width: fit-content;
}

.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {
    display: none !important;
}

.stTabs button[data-baseweb="tab"] {
    border-radius: 999px !important;
    padding: 0.44rem 1.1rem !important;
    font-size: 0.86rem !important;
    font-weight: 700 !important;
    color: #4B5563 !important;
    background: transparent !important;
    border: none !important;
    white-space: nowrap !important;
    transition: all 0.16s ease !important;
}

.stTabs button[data-baseweb="tab"]:hover {
    color: #005DCF !important;
    background: rgba(255, 255, 255, 0.75) !important;
}

.stTabs button[data-baseweb="tab"][aria-selected="true"] {
    background: #005DCF !important;
    color: #FFFFFF !important;
    box-shadow: 0 3px 0 #003D8F !important;
}

.stTabs button[data-baseweb="tab"][aria-selected="true"] p {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

/* ===== Tactile 3D-Bevel Tombow Buttons (Coral Primary & Sky-White Secondary) ===== */
.stButton > button,
.stDownloadButton > button {
    border-radius: 16px !important;
    font-weight: 700 !important;
    font-size: 0.87rem !important;
    line-height: 1.4 !important;
    padding: 0.56rem 1.05rem !important;
    min-height: 42px !important;
    white-space: nowrap !important;
    transition: all 0.14s ease !important;
}

.stButton > button p,
.stDownloadButton > button p {
    margin: 0 !important;
    line-height: 1.4 !important;
    white-space: nowrap !important;
}

.stButton > button[kind="primary"],
.stDownloadButton > button[kind="primary"] {
    background: #FF673E !important;
    color: #FFFFFF !important;
    border: 2px solid #E04B22 !important;
    box-shadow: 0 4px 0 #C43D18 !important;
}

.stButton > button[kind="primary"] p,
.stDownloadButton > button[kind="primary"] p {
    color: #FFFFFF !important;
    font-weight: 800 !important;
}

.stButton > button[kind="primary"]:hover,
.stDownloadButton > button[kind="primary"]:hover {
    background: #FF7854 !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 0 #C43D18 !important;
}

.stButton > button[kind="primary"]:active,
.stDownloadButton > button[kind="primary"]:active {
    transform: translateY(2px) !important;
    box-shadow: 0 1px 0 #C43D18 !important;
}

.stButton > button[kind="secondary"],
.stDownloadButton > button[kind="secondary"] {
    background: #FFFFFF !important;
    color: #1A1A1A !important;
    border: 2px solid #B8E4FF !important;
    box-shadow: 0 3px 0 #B8E4FF !important;
}

.stButton > button[kind="secondary"]:hover,
.stDownloadButton > button[kind="secondary"]:hover {
    background: #F0F9FF !important;
    border-color: #005DCF !important;
    color: #005DCF !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 0 #93C5FD !important;
}

/* ===== Crisp Light Inputs, Selectboxes & Popovers (Zero Overlap!) ===== */
[data-testid="stFileUploader"] section {
    background: #F4FBFF !important;
    border: 2.5px dashed #66CCFF !important;
    border-radius: 20px !important;
    padding: 1rem !important;
}

[data-baseweb="select"] > div,
[data-baseweb="input"] > div,
[data-testid="stNumberInput"] input,
textarea {
    background-color: #FFFFFF !important;
    border: 2px solid #CBEBFF !important;
    border-radius: 14px !important;
    color: #1A1A1A !important;
    min-height: 42px !important;
    line-height: 1.45 !important;
}

[data-baseweb="select"] [value],
[data-baseweb="select"] div[aria-selected="true"],
[data-baseweb="select"] > div > div:first-child {
    overflow: hidden !important;
    text-overflow: ellipsis !important;
    white-space: nowrap !important;
    line-height: 1.45 !important;
}

[data-baseweb="popover"] ul[role="listbox"],
[data-baseweb="menu"] {
    background-color: #FFFFFF !important;
    border: 2px solid #99DDFF !important;
    border-radius: 16px !important;
    padding: 0.35rem !important;
    box-shadow: 0 14px 32px rgba(0, 93, 207, 0.18) !important;
}

[data-baseweb="popover"] li[role="option"],
[data-baseweb="menu"] li {
    color: #1A1A1A !important;
    font-family: var(--tb-font-ui) !important;
    font-size: 0.86rem !important;
    line-height: 1.48 !important;
    padding: 0.5rem 0.85rem !important;
    border-radius: 10px !important;
    white-space: normal !important;
    word-break: break-word !important;
}

[data-baseweb="popover"] li[role="option"]:hover,
[data-baseweb="popover"] li[role="option"][aria-selected="true"] {
    background-color: #E8F7FF !important;
    color: #005DCF !important;
    font-weight: 700 !important;
}

[data-testid="stWidgetLabel"] p {
    color: #1A1A1A !important;
    font-weight: 700 !important;
    font-size: 0.85rem !important;
}

/* ===== Data Quality Audit Badges ===== */
.cb-audit-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.7rem;
    padding: 0.82rem 1.05rem;
    border-radius: 18px;
    background: #F4FBFF;
    border: 2px solid #D1EEFF;
    margin-bottom: 0.9rem;
}

.cb-audit-pills {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem;
}

.cb-pill-err {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.26rem 0.78rem;
    border-radius: 999px;
    background: #FEE2E2;
    border: 1.5px solid #F87171;
    color: #B70031;
    font-family: var(--tb-font-mono) !important;
    font-size: 0.76rem;
    font-weight: 700;
}

.cb-pill-warn {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.26rem 0.78rem;
    border-radius: 999px;
    background: #FEF3C7;
    border: 1.5px solid #FBBF24;
    color: #92400E;
    font-family: var(--tb-font-mono) !important;
    font-size: 0.76rem;
    font-weight: 700;
}

.cb-pill-info {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.26rem 0.78rem;
    border-radius: 999px;
    background: #E0F2FE;
    border: 1.5px solid #66CCFF;
    color: #005DCF;
    font-family: var(--tb-font-mono) !important;
    font-size: 0.76rem;
    font-weight: 700;
}

.cb-pill-ok {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.28rem 0.88rem;
    border-radius: 999px;
    background: #DCFCE7;
    border: 1.5px solid #4ADE80;
    color: #15803D;
    font-family: var(--tb-font-mono) !important;
    font-size: 0.78rem;
    font-weight: 700;
}

/* ===== Significance Banner ===== */
.cb-sig-banner {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    padding: 0.78rem 1.05rem;
    border-radius: 18px;
    margin-bottom: 0.95rem;
    background: #F4FBFF;
    border: 2px solid #CBEBFF;
}

.cb-sig-pill-yes {
    display: inline-flex;
    align-items: center;
    gap: 0.42rem;
    padding: 0.34rem 0.92rem;
    border-radius: 999px;
    background: #16A34A;
    color: #FFFFFF !important;
    font-weight: 700;
    font-size: 0.82rem;
    box-shadow: 0 3px 0 #15803D;
    font-family: var(--tb-font-mono) !important;
    font-variant-numeric: tabular-nums !important;
}

.cb-sig-pill-no {
    display: inline-flex;
    align-items: center;
    gap: 0.42rem;
    padding: 0.34rem 0.92rem;
    border-radius: 999px;
    background: #E5E7EB;
    color: #374151 !important;
    font-weight: 700;
    font-size: 0.82rem;
    font-family: var(--tb-font-mono) !important;
    font-variant-numeric: tabular-nums !important;
}

.cb-sig-summary {
    font-size: 0.84rem;
    color: #1A1A1A;
}

.cb-sig-summary code {
    color: #005DCF;
    background: #E8F7FF;
    padding: 0.14rem 0.44rem;
    border-radius: 6px;
    font-weight: 600;
}

/* ===== Crisp Notebook Statistical Tables (JetBrains Mono + Tabular Nums) ===== */
.cb-table-caption {
    font-size: 0.9rem;
    font-weight: 800;
    color: #1A1A1A;
    margin: 0.95rem 0 0.48rem 0;
}

.cb-table-wrap {
    width: 100%;
    overflow-x: auto;
    border-radius: 18px;
    border: 2px solid #CBEBFF;
    background: #FFFFFF;
    margin-bottom: 0.85rem;
}

table.cb-stat-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.84rem;
    color: #1A1A1A;
}

table.cb-stat-table thead th {
    background: #EDF8FF;
    color: #005DCF;
    font-weight: 800;
    font-size: 0.76rem;
    padding: 0.66rem 0.85rem;
    text-align: left;
    border-bottom: 2px solid #B8E4FF;
    white-space: nowrap;
}

table.cb-stat-table thead th.cb-num-col {
    text-align: right;
}

table.cb-stat-table tbody td {
    padding: 0.58rem 0.85rem;
    border-bottom: 1px solid #EDF2F7;
    white-space: nowrap;
}

table.cb-stat-table tbody tr:last-child td {
    border-bottom: none;
}

table.cb-stat-table tbody tr:hover td {
    background: #F7FCFF;
}

table.cb-stat-table td.cb-num-cell {
    font-family: var(--tb-font-mono) !important;
    font-variant-numeric: tabular-nums !important;
    text-align: right;
    color: #1A1A1A;
    font-weight: 500;
}

.cb-star-sig {
    display: inline-block;
    padding: 0.14rem 0.56rem;
    border-radius: 999px;
    background: #DCFCE7;
    border: 1.5px solid #4ADE80;
    color: #15803D;
    font-family: var(--tb-font-mono) !important;
    font-weight: 800;
    font-size: 0.75rem;
}

.cb-star-ns {
    display: inline-block;
    padding: 0.14rem 0.56rem;
    border-radius: 999px;
    background: #F3F4F6;
    color: #6B7280;
    font-family: var(--tb-font-mono) !important;
    font-size: 0.75rem;
}

/* ===== Pure White Publication Canvas Frame (#FFFFFF Safeguard) ===== */
.cb-paper-bezel {
    padding: 0;
    border-radius: 22px;
    border: 2.5px dashed #99DDFF;
    background: #FFFFFF;
    margin: 0.4rem 0 1rem 0;
}

.cb-paper-shell {
    background: #FFFFFF !important;
    color: #1A1A1A !important;
    border-radius: 20px;
    padding: 1.2rem 1.35rem 1rem 1.35rem;
}

.cb-paper-meta-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 2px dashed #E0F2FE;
    padding-bottom: 0.55rem;
    margin-bottom: 0.9rem;
    font-size: 0.75rem;
    color: #5C6370 !important;
}

.cb-paper-badge {
    font-family: var(--tb-font-mono) !important;
    font-weight: 700;
    font-size: 0.72rem;
    color: #005DCF !important;
    background: #E8F7FF;
    border: 1.5px solid #99DDFF;
    padding: 0.16rem 0.62rem;
    border-radius: 999px;
}

.cb-paper-img-box {
    display: flex;
    justify-content: center;
    align-items: center;
    background: #FFFFFF !important;
    padding: 0.25rem 0;
}

.cb-paper-img-box img {
    max-width: 100%;
    height: auto;
    display: block;
}

.cb-paper-meta-bottom {
    margin-top: 0.75rem;
    padding-top: 0.55rem;
    border-top: 1.5px solid #F1F5F9;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 0.5rem;
    font-family: var(--tb-font-mono) !important;
    font-size: 0.72rem;
    color: #6B7280 !important;
}

/* ===== Footnote, Inline Brand & Sidebar Meta ===== */
.cb-footnote {
    margin-top: 0.72rem;
    padding: 0.7rem 1rem;
    border-radius: 16px;
    background: #FFFBEB;
    border: 2px solid #FDE68A;
    font-size: 0.8rem;
    color: #78350F;
}

.cb-footnote code {
    color: #005DCF;
    background: #FFFFFF;
    padding: 0.08rem 0.36rem;
    border-radius: 5px;
    font-weight: 700;
}

.cb-inline-brand {
    display: inline-flex;
    align-items: center;
    gap: 0.72rem;
    padding: 0.15rem 0;
}

.cb-inline-brand-title {
    font-size: 1.1rem;
    font-weight: 800;
    color: #005DCF;
    line-height: 1.25;
}

.cb-inline-brand-sub {
    font-size: 0.75rem;
    color: #5C6370;
    font-weight: 600;
    line-height: 1.35;
    margin-top: 2px;
}

.cb-sidebar-meta {
    font-size: 0.8rem;
    color: #374151;
    line-height: 1.78;
    padding: 0.8rem 0.9rem;
    border-radius: 16px;
    background: #F0F9FF;
    border: 2px solid #CBEBFF;
}

.cb-sidebar-meta strong {
    color: #005DCF;
    font-weight: 700;
}

/* Hide off-screen navigation trigger buttons used by the Tombow portal */
.st-key-portal_nav_upload,
.st-key-portal_nav_health,
.st-key-portal_nav_missing,
.st-key-portal_nav_stats,
.st-key-portal_nav_plot,
.st-key-portal_nav_viewer,
.st-key-portal_nav_notebook,
.st-key-portal_nav_report,
.st-key-portal_nav_sample {
    position: fixed !important;
    left: -9999px !important;
    top: -9999px !important;
    width: 1px !important;
    height: 1px !important;
    opacity: 0 !important;
    overflow: hidden !important;
}
</style>
""".strip()


FULLBLEED_TOMBOW_INTRO_CSS = """
<style>
section[data-testid="stSidebar"],
[data-testid="collapsedControl"] {
    display: none !important;
    visibility: hidden !important;
}

html, body, .stApp {
    overflow: hidden !important;
    height: 100vh !important;
    width: 100vw !important;
    background-color: #66CCFF !important;
}

.block-container {
    padding: 0 !important;
    margin: 0 !important;
    max-width: 100vw !important;
}

[data-testid="stIFrame"],
iframe[title="streamlit_components_v1.html"] {
    position: fixed !important;
    inset: 0 !important;
    width: 100vw !important;
    height: 100vh !important;
    border: none !important;
    margin: 0 !important;
    padding: 0 !important;
    z-index: 100 !important;
    display: block !important;
    background: #66CCFF !important;
}
</style>
""".strip()


@st.cache_data(show_spinner=False)
def load_hero_image_b64(image_path_str: str) -> str:
    """Load and resize hero_stickers.jpg for crisp web rendering."""
    path = Path(image_path_str)
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        max_w = 1600
        if rgb.width > max_w:
            new_h = int(round(rgb.height * (max_w / rgb.width)))
            rgb = rgb.resize((max_w, new_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=90, optimize=True)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def inject_glassmorphism_theme() -> None:
    """Inject the Tombow Kids-inspired playful Japanese stationery CSS & Google Fonts."""
    st.markdown(TOMBOW_KIDS_CSS, unsafe_allow_html=True)


def inject_fullbleed_intro_css() -> None:
    """Force edge-to-edge 100vw × 100vh bright sky-blue viewport for the opening screen."""
    st.markdown(FULLBLEED_TOMBOW_INTRO_CSS, unsafe_allow_html=True)


def render_module_masthead(
    step_num: str,
    title: str,
    subtitle: str,
    status_tag: str = "CLARITYBIO STUDIO",
) -> None:
    """Render a cheerful white rounded Tombow-style module card header with colored step badge & floating mascot."""
    accent = MODULE_ACCENT_COLORS.get(step_num, "#005DCF")
    st.markdown(
        f"""
        <div class="cb-masthead">
            <div class="cb-masthead-left">
                <span class="cb-masthead-badge" style="background:{accent};">{html.escape(step_num)}</span>
                <div class="cb-masthead-titles">
                    <h2>{html.escape(title)}</h2>
                    <p>{html.escape(subtitle)}</p>
                </div>
            </div>
            <div class="cb-masthead-right">
                <span class="cb-speech-bubble">{html.escape(status_tag)}</span>
                <span class="cb-mascot-bob">{MASCOT_PENCIL_SVG}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_inline_brand(subtitle: str = "生統視覺化工作站") -> None:
    """Render a cheerful Tombow-inspired stationery logo + title for the sidebar."""
    st.markdown(
        f"""
        <div class="cb-inline-brand">
            {TOMBOW_BIO_LOGO_SVG}
            <div>
                <div class="cb-inline-brand-title">ClarityBio Studio</div>
                <div class="cb-inline-brand-sub">{html.escape(subtitle)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_cards(
    total_rows: int,
    included_n: int,
    excluded_na: int,
    test_label: str,
    na_strategy_note: str = "Drop NA",
) -> None:
    """Render 4 cheerful white rounded stationery KPI cards."""
    kpi_html = f"""
    <div class="cb-kpi-grid">
        <div class="cb-kpi-card">
            <div class="cb-kpi-label"><span class="cb-kpi-dot" style="background:#FF673E;"></span>總筆數 · Total Rows</div>
            <div class="cb-kpi-value">{total_rows:,}</div>
            <div class="cb-kpi-sub">原始資料觀測列數</div>
        </div>
        <div class="cb-kpi-card">
            <div class="cb-kpi-label"><span class="cb-kpi-dot" style="background:#16A34A;"></span>納入分析樣本數 · N</div>
            <div class="cb-kpi-value">{included_n:,}</div>
            <div class="cb-kpi-sub">實際參與運算與繪圖</div>
        </div>
        <div class="cb-kpi-card">
            <div class="cb-kpi-label"><span class="cb-kpi-dot" style="background:#F59E0B;"></span>排除／異常項目</div>
            <div class="cb-kpi-value">{excluded_na:,}</div>
            <div class="cb-kpi-sub">{html.escape(na_strategy_note)}</div>
        </div>
        <div class="cb-kpi-card">
            <div class="cb-kpi-label"><span class="cb-kpi-dot" style="background:#005DCF;"></span>目前模組狀態</div>
            <div class="cb-kpi-value cb-kpi-text">{html.escape(test_label)}</div>
            <div class="cb-kpi-sub">SPSS / Prism 一致引擎</div>
        </div>
    </div>
    """
    st.markdown(kpi_html, unsafe_allow_html=True)


def render_significance_badge(
    is_significant: Optional[bool],
    headline: str,
    detail_html: str,
) -> None:
    """Render a cheerful high-contrast significance badge (bright green when p < 0.05)."""
    if is_significant is True:
        pill_html = f'<span class="cb-sig-pill-yes">★ {html.escape(headline)}</span>'
    elif is_significant is False:
        pill_html = f'<span class="cb-sig-pill-no">○ {html.escape(headline)}</span>'
    else:
        pill_html = f'<span class="cb-sig-pill-no">◇ {html.escape(headline)}</span>'

    st.markdown(
        f"""
        <div class="cb-sig-banner">
            {pill_html}
            <div class="cb-sig-summary">{detail_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_audit_summary_banner(
    error_count: int,
    warning_count: int,
    info_count: int,
) -> None:
    """Render a cheerful high-contrast data audit summary bar."""
    if error_count == 0 and warning_count == 0 and info_count == 0:
        st.markdown(
            """
            <div class="cb-audit-bar">
                <div class="cb-audit-pills">
                    <span class="cb-pill-ok">✓ 資料格式與數值品質檢核通過</span>
                </div>
                <span style="font-size:0.82rem; color:#5C6370;">未偵測到格式錯誤、混雜非數值文字、偽缺失值或極端異常編碼</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    pills: List[str] = []
    if error_count > 0:
        pills.append(f'<span class="cb-pill-err">● 嚴重錯誤 {error_count} 項</span>')
    if warning_count > 0:
        pills.append(f'<span class="cb-pill-warn">▲ 格式警告 {warning_count} 項</span>')
    if info_count > 0:
        pills.append(f'<span class="cb-pill-info">◆ 異常提醒 {info_count} 項</span>')

    st.markdown(
        f"""
        <div class="cb-audit-bar">
            <div class="cb-audit-pills">{"".join(pills)}</div>
            <span style="font-size:0.82rem; color:#374151;">請檢視下方明細，避免錯誤格式或異常值影響統計 p 值與繪圖</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _is_numeric_like_column(col_name: str, series: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(series):
        return True
    mono_keywords = ("p ", "p-value", "p (", "ci", "iqr", "df", "n (", "統計量", "效果量", "勝算比")
    lower = str(col_name).lower()
    return any(k in lower for k in mono_keywords)


def render_glass_stat_table(
    df: pd.DataFrame,
    title: Optional[str] = None,
    show_index: bool = False,
) -> None:
    """Render a crisp white Japanese-notebook statistical table with JetBrains Mono tabular numerals."""
    if title:
        st.markdown(f'<div class="cb-table-caption">{html.escape(title)}</div>', unsafe_allow_html=True)

    table_df = df.reset_index() if show_index else df.copy()
    numeric_flags = [_is_numeric_like_column(str(col), table_df[col]) for col in table_df.columns]

    header_cells = []
    for col, is_num in zip(table_df.columns, numeric_flags):
        cls = ' class="cb-num-col"' if is_num else ""
        header_cells.append(f"<th{cls}>{html.escape(str(col))}</th>")

    body_rows = []
    for _, row in table_df.iterrows():
        cells = []
        for col, is_num in zip(table_df.columns, numeric_flags):
            val = row[col]
            col_str = str(col)
            if col_str == "等級" and isinstance(val, str):
                if val == "錯誤":
                    cell_html = '<td><span class="cb-pill-err">錯誤</span></td>'
                elif val == "警告":
                    cell_html = '<td><span class="cb-pill-warn">警告</span></td>'
                else:
                    cell_html = f'<td><span class="cb-pill-info">{html.escape(val)}</span></td>'
            elif col_str == "顯著性" and isinstance(val, str):
                if val in ("*", "**", "***"):
                    cell_html = f'<td><span class="cb-star-sig">{html.escape(val)}</span></td>'
                elif val == "ns":
                    cell_html = '<td><span class="cb-star-ns">ns</span></td>'
                else:
                    cell_html = f'<td class="cb-num-cell">{html.escape(val)}</td>'
            elif pd.isna(val):
                cell_html = '<td class="cb-num-cell" style="color:#9CA3AF;">—</td>'
            elif isinstance(val, (int, np.integer)):
                cell_html = f'<td class="cb-num-cell">{int(val):,}</td>'
            elif isinstance(val, (float, np.floating)):
                fval = float(val)
                if fval.is_integer() and col_str.lower() in ("df", "df1", "df2", "n"):
                    formatted = f"{int(fval)}"
                else:
                    formatted = f"{fval:.4f}"
                cell_html = f'<td class="cb-num-cell">{formatted}</td>'
            else:
                cls = ' class="cb-num-cell"' if is_num else ""
                cell_html = f"<td{cls}>{html.escape(str(val))}</td>"
            cells.append(cell_html)
        body_rows.append("<tr>" + "".join(cells) + "</tr>")

    table_html = (
        '<div class="cb-table-wrap">'
        '<table class="cb-stat-table">'
        f'<thead><tr>{"".join(header_cells)}</tr></thead>'
        f'<tbody>{"".join(body_rows)}</tbody>'
        "</table>"
        "</div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def render_paper_figure_frame(
    png_bytes: bytes,
    fig_width: float,
    fig_height: float,
    dpi: int,
    font_family: str,
    chart_type: str,
) -> None:
    """Render the publication-ready Seaborn chart inside a crisp pure-white (#FFFFFF) notebook sheet."""
    b64_png = base64.b64encode(png_bytes).decode("ascii")
    frame_html = f"""
    <div class="cb-paper-bezel">
        <div class="cb-paper-shell">
            <div class="cb-paper-meta-top">
                <span class="cb-paper-badge">PUBLICATION CANVAS · PURE WHITE (#FFFFFF)</span>
                <span>{html.escape(chart_type)}</span>
            </div>
            <div class="cb-paper-img-box">
                <img src="data:image/png;base64,{b64_png}" alt="Publication-Ready Seaborn Figure"/>
            </div>
            <div class="cb-paper-meta-bottom">
                <span>SIZE {fig_width:.2f} × {fig_height:.2f} in</span>
                <span>RESOLUTION {dpi} DPI</span>
                <span>FONT {html.escape(font_family)}</span>
                <span>EXPORT bbox_inches='tight'</span>
            </div>
        </div>
    </div>
    """
    st.markdown(frame_html, unsafe_allow_html=True)
