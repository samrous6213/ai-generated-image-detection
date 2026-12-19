"""Détecteur d'images générées par IA : démo, résultats et méthodologie (fichier unique).

Lancer :  python -m streamlit run app/app.py
Variable optionnelle : CHECKPOINT_PATH (modèle sélectionné par défaut).
"""
import base64
import html
import io
import json
import math
import os
import sys
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_CKPT = Path(os.environ.get("CHECKPOINT_PATH", ROOT / "models" / "efficientnet_b0_baseline.pth"))
ALLOWED = ["jpg", "jpeg", "png"]
MAX_MB, MAX_SIDE, MIN_SIDE = 10, 8000, 32
NICE = {
    "resnet18_baseline": "ResNet-18",
    "efficientnet_b0_baseline": "EfficientNet-B0",
    "efficientnet_b0_midjourney_dalle_corrected": "EfficientNet-B0 · Midjourney/DALL-E",
}
MODEL_MESSAGES = {
    "resnet18_baseline": "Baseline entraînée sur SD v1.4 + BigGAN.",
    "efficientnet_b0_baseline": "Baseline entraînée sur SD v1.4 + BigGAN.",
    "efficientnet_b0_midjourney_dalle_corrected": (
        "Entraîné sur Midjourney, DALL-E et SD. "
        "Seuil calibré sur le test set (0.6795)."
    ),
}
TABLES = ROOT / "results" / "tables"
PAGES = ["Accueil", "Détection", "Méthodologie", "Résultats", "Limites"]

# Palette Premium
C = {"bg": "#05070A", "card": "rgba(20, 24, 32, 0.7)", "elev": "rgba(30, 36, 48, 0.9)", "line": "rgba(42, 49, 61, 0.8)",
     "text": "#F3F4F6", "dim": "#9CA3AF", "accent": "#5B8DEF", "accent2": "#00E5FF", "purple": "#8B5CF6"}
SERIES = {"EfficientNet-B0": "#5B8DEF", "ResNet-18": "#CC8429", "EfficientNet-B0 · Midjourney/DALL-E": "#9F7AEA"}
# Modèle entraîné sur un autre jeu : pour lui, GenImage (test standard) n'est PAS une source connue.
CROSS = {"efficientnet_b0_midjourney_dalle_corrected"}
GOOD, BAD, WARN = "#3DB88A", "#E5607A", "#E3B341"  # réelle / générée par IA / avertissement


# --------------------------------------------------------------------------- logo
def make_page_icon() -> Image.Image:
    icon = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    from PIL import ImageDraw
    draw = ImageDraw.Draw(icon)
    draw.rounded_rectangle([8, 8, 56, 56], radius=12, fill="#1E2430", outline="#5B8DEF", width=2)
    draw.ellipse([20, 20, 44, 44], fill="#CC8429")
    draw.ellipse([28, 28, 36, 36], fill="#0B0D11")
    draw.line([(32, 4), (32, 8)], fill="#5B8DEF", width=2)
    draw.line([(32, 56), (32, 60)], fill="#5B8DEF", width=2)
    draw.line([(4, 32), (8, 32)], fill="#5B8DEF", width=2)
    draw.line([(56, 32), (60, 32)], fill="#5B8DEF", width=2)
    return icon

st.set_page_config(
    page_title="Détecteur d'images IA · Généralisation & Robustesse",
    page_icon=make_page_icon(),
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --------------------------------------------------------------------------- CSS PREMIUM COLORÉ
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600;700;800&display=swap');

:root { 
    --bg: #05070A; 
    --card: rgba(20, 24, 32, 0.7); 
    --elev: rgba(30, 36, 48, 0.9); 
    --line: rgba(42, 49, 61, 0.8); 
    --text: #F3F4F6; 
    --dim: #9CA3AF; 
    --r: 12px; 
    --accent: #5B8DEF; 
    --accent2: #00E5FF;
    --purple: #8B5CF6;
    --orange: #CC8429;
    color-scheme: dark; 
}

/* Masquer l'en-tête Streamlit */
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"], footer, #MainMenu { display: none !important; }

/* Fond animé "Aurora" coloré */
.stApp { 
    background: 
        radial-gradient(circle at 15% 20%, rgba(139, 92, 246, 0.08) 0%, transparent 45%),
        radial-gradient(circle at 85% 80%, rgba(0, 229, 255, 0.06) 0%, transparent 45%),
        radial-gradient(circle at 50% 50%, rgba(91, 141, 239, 0.04) 0%, transparent 60%),
        #05070A; 
    color: var(--text); 
    font-family: 'Inter', sans-serif; 
}

[data-testid="stMainBlockContainer"] { max-width: 1280px; padding: 0 1.5rem 2rem; }
.stApp p, .stApp li, .stApp label, .stApp span, [data-testid="stCaptionContainer"] { color: var(--dim); }
.stApp strong, .stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: var(--text); letter-spacing: -0.02em; }
.stApp code, .mono, .eyebrow, .num, .data-table, .kv, .chip { font-family: 'IBM Plex Mono', monospace !important; }
::selection { background: var(--purple); color: #fff; }

/* Navbar Sticky */
.st-key-navbar { 
    position: sticky; top: 0; z-index: 50; margin: 0 0 1.6rem; padding: 0.7rem 0 0.55rem;
    background: rgba(5, 7, 10, 0.8); backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--line); 
}
.st-key-navbar [data-testid="stHorizontalBlock"] { align-items: center; gap: 1rem; }
.brand-title { color: var(--text); font-size: 1.1rem; font-weight: 700; line-height: 1.2; white-space: nowrap; letter-spacing: -0.01em; }
.brand-sub { color: var(--dim); font-family: 'IBM Plex Mono', monospace; font-size: 0.68rem; letter-spacing: 0.06em; margin-top: 2px; }

/* Onglets de navigation */
.st-key-navbar [data-testid="stRadio"] > label { display: none; }
.st-key-navbar [data-testid="stRadioGroup"] { display: flex; flex-wrap: nowrap; gap: 0.25rem; justify-content: center; }
.st-key-navbar label[data-testid="stRadioOption"] { margin: 0; padding: 0.5rem 1rem; border-radius: 8px; cursor: pointer;
  border: 1px solid transparent; transition: all 0.2s ease; }
.st-key-navbar label[data-testid="stRadioOption"] > div > div:first-child { display: none; }
.st-key-navbar label[data-testid="stRadioOption"] p { margin: 0; color: var(--dim); font-size: 0.86rem; font-weight: 550; white-space: nowrap; }
.st-key-navbar label[data-testid="stRadioOption"]:hover { background: rgba(255,255,255,0.05); }
.st-key-navbar label[data-testid="stRadioOption"]:hover p { color: var(--text); }
.st-key-navbar label[data-testid="stRadioOption"][data-selected="true"] { background: rgba(139, 92, 246, 0.15); border-color: rgba(139, 92, 246, 0.4); box-shadow: 0 0 20px rgba(139, 92, 246, 0.1); }
.st-key-navbar label[data-testid="stRadioOption"][data-selected="true"] p { color: #fff; font-weight: 600; }

/* Selecteur de modèle */
[data-baseweb="select"] > div { background: var(--card) !important; border: 1px solid var(--line) !important; border-radius: var(--r) !important; min-height: 2.4rem; backdrop-filter: blur(8px); }
[data-baseweb="select"] * { color: var(--text) !important; }
[data-baseweb="select"] svg { fill: var(--dim) !important; }
[data-baseweb="popover"] ul, [data-baseweb="menu"] { background: var(--elev) !important; border: 1px solid var(--line); }
[data-baseweb="popover"] li:hover { background: rgba(139, 92, 246, 0.2) !important; }

/* Uploader */
[data-testid="stFileUploaderDropzone"] { background: var(--card); border: 1px dashed var(--line); border-radius: var(--r); backdrop-filter: blur(8px); }
[data-testid="stFileUploaderDropzone"]:hover { background: var(--elev); border-color: var(--accent); }
[data-testid="stFileUploaderDropzone"] * { color: var(--dim); }
[data-testid="stFileUploaderDropzone"] svg { fill: var(--accent); }
[data-testid="stFileUploaderDropzone"] button { background: rgba(139, 92, 246, 0.2); border: 1px solid var(--purple); border-radius: 6px; color: var(--text); }

/* Onglets de contenu (tabs) */
[data-testid="stTabs"] [data-baseweb="tab-list"] { gap: 0.25rem; border-bottom: 1px solid var(--line); background: transparent; }
[data-testid="stTabs"] [data-baseweb="tab"] { height: 2.8rem; padding: 0 1rem; color: var(--dim); background: transparent; border-radius: 6px 6px 0 0; }
[data-testid="stTabs"] [data-baseweb="tab"]:hover { color: var(--text); background: rgba(255,255,255,0.05); }
[data-testid="stTabs"] [aria-selected="true"] { color: var(--text); background: rgba(139, 92, 246, 0.1); }
[data-testid="stTabs"] [data-baseweb="tab-highlight"] { background: linear-gradient(90deg, var(--purple), var(--accent2)); height: 2px; }
[data-testid="stTabs"] [data-baseweb="tab-border"] { background: var(--line); }

/* Expander */
[data-testid="stExpander"] details { background: var(--card); border: 1px solid var(--line); border-radius: var(--r); margin-bottom: 1rem; backdrop-filter: blur(8px); }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color: var(--text) !important; }

/* Images */
[data-testid="stImage"], [data-testid="stImage"] > div { width: 100% !important; }
[data-testid="stImage"] img { box-sizing: border-box; border: 1px solid var(--line); border-radius: var(--r); background: var(--card); padding: 6px; width: 100% !important; height: 280px !important; object-fit: cover; object-position: center; }
[data-testid="stImageCaption"] { color: var(--dim) !important; font-size: 0.75rem; }

/* Graphiques */
[data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"] { background: var(--card); border: 1px solid var(--line); border-radius: var(--r); padding: 0.9rem 0.8rem 0.4rem; overflow: hidden; backdrop-filter: blur(8px); }
[data-testid="stGraphVizChart"] { background: var(--card); border: 1px solid var(--line); border-radius: var(--r); padding: 0.6rem; backdrop-filter: blur(8px); }
[data-testid="stGraphVizChart"] svg { max-width: 100%; height: auto; }

/* Spinner */
[data-testid="stSpinner"] * { color: var(--accent) !important; }

/* Typographie Premium */
.page-title { margin: 0.4rem 0 0.2rem; color: var(--text); font-size: 2.2rem; font-weight: 800; line-height: 1.1; letter-spacing: -0.03em; 
    background: linear-gradient(135deg, #fff 0%, #8B5CF6 50%, #00E5FF 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.page-lead { max-width: 52rem; margin: 0 0 1.2rem; color: var(--dim); font-size: 1rem; line-height: 1.6; }
.section { margin: 2rem 0 1rem; color: var(--text); font-size: 0.9rem; font-weight: 700; padding-bottom: 0.5rem; border-bottom: 1px solid var(--line); text-transform: uppercase; letter-spacing: 0.1em; display: flex; align-items: center; gap: 0.6rem; }
.section::before { content: ""; display: inline-block; width: 4px; height: 14px; background: linear-gradient(to bottom, var(--purple), var(--accent2)); border-radius: 2px; }

.eyebrow { color: var(--dim); font-size: 0.68rem; font-weight: 500; letter-spacing: 0.08em; text-transform: uppercase; }
/* Cartes métriques - Glassmorphism Coloré */
.metric-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.7rem; margin: 0.8rem 0; }
.metric-grid.by-model { grid-template-rows: repeat(2, auto); grid-auto-flow: column; }
.metric-card { 
    box-sizing: border-box; display: flex; flex-direction: column; min-height: 5.6rem; padding: 0.75rem 0.9rem; 
    background: var(--card); backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--line); border-radius: var(--r); 
    transition: transform 0.3s ease, border-color 0.3s ease, box-shadow 0.3s ease; 
}
.metric-card:hover { transform: translateY(-4px); border-color: var(--accent); box-shadow: 0 10px 40px rgba(91, 141, 239, 0.15); }
.metric-card .swatch { display: inline-block; width: 0.55rem; height: 0.55rem; margin-right: 0.45rem; border-radius: 1px; }
.metric-value { margin-top: 0.3rem; color: var(--text); font-family: 'IBM Plex Mono', monospace; font-size: 1.35rem; font-weight: 700; }
.metric-detail { margin-top: auto; padding-top: 0.2rem; color: var(--dim); font-size: 0.74rem; line-height: 1.35; }

/* Cartes métriques avec couleur spécifique */
.metric-card.efficientnet { border-left: 3px solid var(--accent); }
.metric-card.resnet { border-left: 3px solid var(--orange); }
.metric-card.midjourney { border-left: 3px solid #9F7AEA; }

/* Projet - Design premium coloré */
.project-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.5rem; margin: 1rem 0; }
.project-item { position: relative; padding: 1.5rem; background: var(--card); backdrop-filter: blur(16px); border: 1px solid var(--line); border-radius: 12px; transition: all 0.3s ease; }
.project-item:hover { border-color: var(--purple); box-shadow: 0 8px 30px rgba(139, 92, 246, 0.15); transform: translateY(-2px); }
.project-item::before { content: attr(data-num); position: absolute; top: -12px; left: 1.5rem; padding: 0.2rem 0.6rem; background: linear-gradient(135deg, var(--purple), var(--accent2)); color: #05070A; font-family: 'IBM Plex Mono', monospace; font-size: 0.75rem; font-weight: 800; border-radius: 4px; }
.project-title { color: var(--text); font-size: 1.1rem; font-weight: 650; margin-bottom: 0.8rem; }
.project-desc { color: var(--dim); font-size: 0.88rem; line-height: 1.6; }
.project-desc b { color: var(--purple); }

/* Figures scientifiques */
.fig { margin: 0.8rem 0 0.4rem; padding: 1.2rem 1.4rem 1rem; background: var(--card); backdrop-filter: blur(16px); border: 1px solid var(--line); border-radius: var(--r); }
.fig-head { display: grid; grid-template-columns: 11rem 1fr; gap: 1.2rem; align-items: end; padding-bottom: 0.6rem; border-bottom: 1px solid var(--line); }
.fig-axis { --scale: calc(100% - 4.4rem); position: relative; height: 1.1rem; }
.fig-axis span { position: absolute; transform: translateX(-50%); color: var(--dim); font-family: 'IBM Plex Mono', monospace; font-size: 0.66rem; }
.fig-row { display: grid; grid-template-columns: 11rem 1fr; gap: 1.2rem; align-items: center; padding: 0.55rem 0; border-bottom: 1px dashed var(--line); }
.fig-row:last-of-type { border-bottom: 0; }
.fig-row.sep { margin-top: 0.4rem; border-top: 1px solid var(--line); padding-top: 0.9rem; }
.fig-lab { color: var(--text); font-size: 0.84rem; font-weight: 550; line-height: 1.25; }
.fig-lab small { display: block; margin-top: 2px; color: var(--dim); font-size: 0.7rem; font-weight: 400; }
.fig-bars { --scale: calc(100% - 4.4rem); position: relative; display: grid; gap: 5px; }
.fig-bars::after { content: ""; position: absolute; top: -4px; bottom: -4px; left: calc(var(--scale) * 0.5); border-left: 1px dashed var(--dim); opacity: 0.55; pointer-events: none; }
.fig-bar { display: flex; align-items: center; gap: 0.6rem; height: 0.7rem; }
.fig-bar i { display: block; flex: none; width: calc(var(--scale) * var(--v)); height: 100%; border-radius: 0 3px 3px 0; min-width: 2px; }
.fig-bar b { color: var(--text); font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; font-weight: 500; white-space: nowrap; }
.figcap { margin: 0.5rem 0 0; color: var(--dim); font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; line-height: 1.55; }
.figcap b { color: var(--text); font-weight: 600; }
.fig-legend { display: flex; flex-wrap: wrap; gap: 1.1rem; margin-top: 0.9rem; padding-top: 0.7rem; border-top: 1px solid var(--line); color: var(--dim); font-size: 0.76rem; }
.fig-legend i { display: inline-block; width: 0.6rem; height: 0.6rem; margin-right: 0.4rem; border-radius: 1px; }
.notice.ok { border-left-color: #3DB88A; } .notice.warn { border-left-color: #E3B341; } .notice.err { border-left-color: #E5607A; }
.notice.ok strong { color: #3DB88A; } .notice.warn strong { color: #E3B341; } .notice.err strong { color: #E5607A; }
@media (max-width: 760px) { .fig-head, .fig-row { grid-template-columns: 1fr; gap: 0.3rem; } }

/* Blocs limites */
.panel-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1rem; margin: 0.8rem 0; }
.panel-grid.two { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.panel { box-sizing: border-box; height: 100%; padding: 1.2rem 1.25rem; background: var(--card); backdrop-filter: blur(16px); border: 1px solid var(--line); border-radius: var(--r); box-shadow: 0 4px 20px rgba(0,0,0,0.3); }
.panel-title { margin-bottom: 0.5rem; color: var(--text); font-size: 1rem; font-weight: 650; }
.panel-copy, .panel li { color: var(--dim); font-size: 0.9rem; line-height: 1.65; }
.panel ul { margin: 0; padding-left: 1.1rem; }

/* Notices */
.notice { margin: 0.7rem 0; padding: 0.8rem 1rem; background: var(--card); backdrop-filter: blur(8px); border: 1px solid var(--line); border-left: 3px solid var(--dim); border-radius: var(--r); color: var(--dim); font-size: 0.9rem; line-height: 1.55; }
.notice strong { color: var(--text); }
.notice.strong { border-left-color: var(--purple); }
.empty { margin: 0.9rem 0; padding: 1.2rem 1.3rem; border: 1px dashed var(--line); border-radius: var(--r); background: var(--card); color: var(--dim); line-height: 1.6; backdrop-filter: blur(8px); }

/* Tableaux */
.table-wrap { overflow-x: auto; background: var(--card); backdrop-filter: blur(8px); border: 1px solid var(--line); border-radius: var(--r); }
.data-table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
.data-table th { padding: 0.7rem 0.9rem; background: rgba(30, 36, 48, 0.9); border-bottom: 1px solid var(--line); color: var(--dim); font-size: 0.68rem; font-weight: 600; letter-spacing: 0.08em; text-align: right; text-transform: uppercase; white-space: nowrap; }
.data-table td { padding: 0.6rem 0.9rem; border-bottom: 1px solid var(--line); color: var(--text); text-align: right; white-space: nowrap; }
.data-table th:first-child, .data-table td:first-child { text-align: left; }
.data-table td.lab { color: var(--dim); text-align: left; }
.data-table tr:last-child td { border-bottom: 0; } .data-table tr:hover td { background: rgba(139, 92, 246, 0.05); }

/* Légende */
.legend { display: flex; flex-wrap: wrap; gap: 1.1rem; margin: 0.2rem 0 0.5rem; color: var(--dim); font-size: 0.78rem; }
.legend i { display: inline-block; width: 0.6rem; height: 0.6rem; margin-right: 0.4rem; border-radius: 1px; }

/* Verdict avec couleurs */
.verdict { padding: 1.2rem 1.3rem; background: var(--card); backdrop-filter: blur(16px); border: 1px solid var(--line); border-radius: var(--r); }
.verdict-label { margin-top: 0.35rem; color: var(--text); font-size: 1.5rem; font-weight: 700; }
.verdict-score { margin-top: 0.8rem; color: var(--text); font-family: 'IBM Plex Mono', monospace; font-size: 2.6rem; font-weight: 700; line-height: 1; }
.verdict-sub { margin-top: 0.3rem; color: var(--dim); font-size: 0.8rem; }
.ruler { position: relative; height: 0.6rem; margin: 1.5rem 0 0.4rem; background: rgba(255,255,255,0.05); border: 1px solid var(--line); border-radius: 4px; }
.ruler .fill { height: 100%; background: linear-gradient(90deg, var(--purple), var(--accent2)); border-radius: 3px; box-shadow: 0 0 10px rgba(0, 229, 255, 0.3); }
.ruler .tick { position: absolute; top: -0.5rem; bottom: -0.5rem; width: 2px; background: var(--dim); }
.ruler .tick-label { position: absolute; top: -1.45rem; transform: translateX(-50%); color: var(--dim); font-family: 'IBM Plex Mono', monospace; font-size: 0.68rem; white-space: nowrap; }
.ruler-ends { display: flex; justify-content: space-between; color: var(--dim); font-family: 'IBM Plex Mono', monospace; font-size: 0.68rem; }
.file-meta { display: flex; flex-wrap: wrap; gap: 0.4rem 1.1rem; margin: 0.6rem 0 2rem 0; color: var(--dim); font-family: 'IBM Plex Mono', monospace; font-size: 0.74rem; }

/* Matrice de confusion colorée */
.cm { display: grid; grid-template-columns: auto 1fr 1fr; gap: 4px; align-items: stretch; }
.cm .h { padding: 0.35rem 0.5rem; color: var(--dim); font-family: 'IBM Plex Mono', monospace; font-size: 0.68rem; text-align: center; align-self: center; }
.cm .cell { padding: 0.9rem 0.6rem; border: 1px solid var(--line); border-radius: 4px; text-align: center; color: var(--text); font-family: 'IBM Plex Mono', monospace; }
.cm .cell b { display: block; font-size: 1.3rem; font-weight: 600; } .cm .cell span { color: var(--dim); font-size: 0.72rem; }

/* Footer */
.app-footer { margin-top: 3rem; padding-top: 1.5rem; border-top: 1px solid var(--line); color: var(--dim); font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem; letter-spacing: 0.06em; text-align: center; }

/* Cadre image */
.img-frame { box-sizing: border-box; width: 100%; max-width: 380px; aspect-ratio: 1 / 1; padding: 6px; background: var(--card); border: 1px solid var(--line); border-radius: var(--r); }
.img-frame img { display: block; width: 100%; height: 100%; object-fit: contain; border-radius: 4px; }

/* Chips colorés */
.chip-row { display: flex; flex-wrap: wrap; gap: 0.45rem; margin: 0.4rem 0 1.2rem; }
.chip { padding: 0.25rem 0.6rem; border: 1px solid var(--line); border-radius: 4px; background: var(--card); color: var(--dim); font-size: 0.72rem; font-family: 'IBM Plex Mono', monospace; }
.chip:nth-child(1) { border-color: rgba(139, 92, 246, 0.5); color: #A78BFA; }
.chip:nth-child(2) { border-color: rgba(0, 229, 255, 0.5); color: #67E8F9; }
.chip:nth-child(3) { border-color: rgba(204, 132, 41, 0.5); color: #FBBF24; }
.chip:nth-child(4) { border-color: rgba(91, 141, 239, 0.5); color: #93C5FD; }
.chip:nth-child(5) { border-color: rgba(159, 122, 234, 0.6); color: #C4B5FD; }
.chip:nth-child(6) { border-color: rgba(236, 72, 153, 0.5); color: #F472B6; }

@media (max-width: 980px) { .metric-grid.by-model { grid-auto-flow: row; grid-template-rows: none; } .metric-grid, .panel-grid, .project-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } .panel-grid.two { grid-template-columns: 1fr; } }
@media (max-width: 640px) { .metric-grid, .panel-grid, .project-grid { grid-template-columns: 1fr; } .page-title { font-size: 1.6rem; }
  .st-key-navbar [data-testid="stRadioGroup"] { overflow-x: auto; justify-content: flex-start; } }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# --------------------------------------------------------------------------- helpers
def pct(x, d=2):
    return "—" if x is None or pd.isna(x) else f"{x * 100:.{d}f}".replace(".", ",") + " %"

def num(x, d=4):
    return "—" if x is None or pd.isna(x) else f"{x:.{d}f}".replace(".", ",")

def thousands(n):
    return f"{int(n):,}".replace(",", " ")

def esc(s):
    return html.escape(str(s))

def section(title):
    st.markdown(f'<div class="section">{esc(title)}</div>', unsafe_allow_html=True)

def head(title, lead):
    st.markdown(f'<div class="page-title">{esc(title)}</div><div class="page-lead">{esc(lead)}</div>', unsafe_allow_html=True)

def empty(msg):
    st.markdown(f'<div class="empty">{esc(msg)}</div>', unsafe_allow_html=True)

def notice(text_html, strong=False, kind=""):
    cls = " strong" if strong else (f" {kind}" if kind else "")
    st.markdown(f'<div class="notice{cls}">{text_html}</div>', unsafe_allow_html=True)

def metric_card(label, value, detail, color=None, model_class=""):
    sw = f'<span class="swatch" style="background:{color}"></span>' if color else ""
    cls = f"metric-card {model_class}" if model_class else "metric-card"
    return (f'<div class="{cls}"><div class="eyebrow">{sw}{esc(label)}</div>'
            f'<div class="metric-value">{esc(value)}</div><div class="metric-detail">{esc(detail)}</div></div>')

def panel(title, body):
    return f'<div class="panel"><div class="panel-title">{esc(title)}</div><div class="panel-copy">{body}</div></div>'

def table_html(df, formats=None, bars=()):
    formats = formats or {}
    th = "".join(f"<th>{esc(c)}</th>" for c in df.columns)
    rows = ""
    for _, r in df.iterrows():
        tds = ""
        for i, c in enumerate(df.columns):
            v = r[c]
            if c in formats: s = formats[c](v)
            elif isinstance(v, float): s = num(v)
            else: s = esc(v)
            style = ""
            if c in bars and isinstance(v, (int, float)) and not pd.isna(v):
                w = max(0.0, min(1.0, float(v))) * 100
                style = f' style="background:linear-gradient(90deg,rgba(139,92,246,0.16) {w:.1f}%,transparent {w:.1f}%)"'
            tds += f'<td class="{"lab" if i == 0 else ""}"{style}>{s}</td>'
        rows += f"<tr>{tds}</tr>"
    st.markdown(f'<div class="table-wrap"><table class="data-table"><thead><tr>{th}</tr></thead><tbody>{rows}</tbody></table></div>', unsafe_allow_html=True)

def legend(names):
    items = "".join(f'<span><i style="background:{SERIES[n]}"></i>{esc(n)}</span>' for n in names if n in SERIES)
    st.markdown(f'<div class="legend">{items}</div>', unsafe_allow_html=True)

def style_chart(chart):
    return (chart.configure(background="transparent").configure_view(strokeWidth=0)
            .configure_axis(labelColor=C["dim"], titleColor=C["dim"], gridColor=C["line"], domainColor=C["line"],
                            tickColor=C["line"], labelFont="IBM Plex Mono", titleFont="IBM Plex Mono",
                            labelFontSize=11, titleFontSize=11, gridDash=[2, 3])
            .configure_legend(disable=True))

def model_scale():
    return alt.Scale(domain=list(SERIES), range=list(SERIES.values()))

def figcap(label, text):
    st.markdown(f'<div class="figcap"><b>{esc(label)}</b> · {esc(text)}</div>', unsafe_allow_html=True)


def degradation_figure():
    """Figure 1 : accuracy de chaque modèle selon les conditions de test (lue dans results/tables)."""
    std = read_table("standard_vs_ood.csv")
    if std is None:
        return False
    rows = []  # (label, sous-titre, {modèle: accuracy}, séparateur)
    for key, label, sub in (("standard", "Test standard (GenImage)", "sources connues des modèles de base"), ("ood", "GLIDE", "générateur inconnu")):
        vals = {NICE.get(m, m): g.accuracy.iloc[0] for m, g in std[std.experiment == key].groupby("model")}
        if vals:
            rows.append((label, sub, vals, False))
    rob = {}
    for model, name in NICE.items():
        r = read_table(f"robustness_{model}.csv")
        if r is not None:
            r["Condition"] = (r["Transformation"] + " " + r["Paramètre"].replace("Aucun", "")).str.strip()
            rob[name] = r.set_index("Condition")
    if rob:
        conds = [c for c in next(iter(rob.values())).index if c != "Originale" and not c.startswith("Resize 224")]
        for i, c in enumerate(conds):
            rows.append((c, "robustesse", {n: float(r.loc[c, "Accuracy"]) for n, r in rob.items() if c in r.index}, i == 0))
    names = [n for n in SERIES if any(n in v for _, _, v, _ in rows)]
    ticks = "".join(f'<span style="left:calc(var(--scale) * {t / 100})">{t} %</span>' for t in (0, 25, 50, 75, 100))
    body = ""
    for label, sub, vals, sep in rows:
        bars = "".join(
            f'<div class="fig-bar"><i style="--v:{vals[n]:.4f};background:{SERIES[n]}"></i><b>{pct(vals[n], 1)}</b></div>'
            for n in names if n in vals)
        body += f'<div class="fig-row{" sep" if sep else ""}"><div class="fig-lab">{esc(label)}<small>{esc(sub)}</small></div><div class="fig-bars">{bars}</div></div>'
    legend_html = "".join(f'<span><i style="background:{SERIES[n]}"></i>{esc(n)}</span>' for n in names)
    st.markdown(
        f'<div class="fig"><div class="fig-head"><div></div><div class="fig-axis">{ticks}</div></div>{body}'
        f'<div class="fig-legend">{legend_html}<span>trait pointillé : 50 % (hasard)</span></div></div>', unsafe_allow_html=True)
    figcap("Figure 1", "Accuracy selon les conditions de test. Les transformations de robustesse portent sur 1 000 images du test "
                       "standard, appliquées aux deux classes. Pour le modèle Midjourney / DALL-E, les sources GenImage ne font pas partie de l'entraînement.")
    return True


def confusion_html(tn, fp, fn, tp):
    def cell(v, tot, strong):
        rate = v / tot if tot else 0
        bg = f"rgba(61,184,138,{0.08 + 0.17 * rate:.2f})" if strong else f"rgba(229,96,122,{0.05 + 0.6 * min(rate, 0.25):.2f})"
        return f'<div class="cell" style="background:{bg}"><b>{thousands(v)}</b><span>{pct(v / tot if tot else 0, 1)} de la ligne</span></div>'
    r, f = tn + fp, fn + tp
    return ('<div class="cm"><div></div><div class="h">prédit réelle</div><div class="h">prédit IA</div>'
            f'<div class="h">réelle</div>{cell(tn, r, True)}{cell(fp, r, False)}'
            f'<div class="h">IA</div>{cell(fn, f, False)}{cell(tp, f, True)}</div>')

def read_table(name):
    p = TABLES / name
    try: return pd.read_csv(p) if p.exists() else None
    except Exception: return None

@st.cache_resource(show_spinner="Chargement du modèle…")
def get_predictor(path: str):
    from src.evaluation.generalization import load_frozen_settings
    from src.models.infer import load_predictor

    checkpoint_path = Path(path)
    threshold_path = checkpoint_path.with_name(f"{checkpoint_path.stem}_threshold.json")
    threshold_metadata = None
    if threshold_path.is_file():
        threshold_metadata = json.loads(threshold_path.read_text(encoding="utf-8"))
        threshold = threshold_metadata.get("threshold")
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)
            or not 0 <= threshold <= 1
        ):
            raise ValueError(f"Seuil invalide dans {threshold_path}")
        threshold = float(threshold)
    else:
        threshold = 0.5

    pred = load_predictor(path, threshold=threshold)
    if threshold_metadata is not None:
        pred.model_name = checkpoint_path.stem
        pred.threshold_metadata = threshold_metadata
        fs = None
    else:
        fs = load_frozen_settings(path, pred.model_name, ROOT / "results")
        if fs:
            pred.threshold = fs["threshold"]
    pred.frozen = fs
    return pred

def load_model_or_none(path):
    try: return get_predictor(str(path)), None
    except FileNotFoundError: return None, f"Checkpoint introuvable : {path}."
    except ImportError as e: return None, f"Dépendance manquante : {e}"
    except Exception as e: return None, f"Erreur de chargement : {type(e).__name__}: {e}"

def validate_upload(file):
    if file.size > MAX_MB * 1024 * 1024:
        raise ValueError(f"Fichier trop volumineux ({file.size / 1e6:.1f} Mo > {MAX_MB} Mo).")
    try:
        img = Image.open(file)
        fmt = img.format  # exif_transpose renvoie une copie sans format : on le garde avant
        img = ImageOps.exif_transpose(img)
        img.load()
    except (UnidentifiedImageError, OSError):
        raise ValueError("Ce fichier n'est pas une image valide (JPEG ou PNG attendus).")
    w, h = img.size
    if max(w, h) > MAX_SIDE: raise ValueError(f"Image trop grande ({w}×{h}, maximum {MAX_SIDE} px).")
    warns = []
    if min(w, h) < MIN_SIDE: warns.append(f"Image très petite ({w}×{h}) : peu fiable.")
    if max(w, h) / max(min(w, h), 1) > 3: warns.append("Rapport d'aspect inhabituel.")
    if fmt == "JPEG": warns.append("Image JPEG : les détecteurs sont peu fiables sur la compression.")
    # Fiabilité réduite : conditions où nos tests de robustesse montrent un effondrement (heuristique, seuils indicatifs).
    reasons = []
    if min(w, h) < 256: reasons.append(f"taille réduite ({w}×{h} px)")
    if fmt == "JPEG" and file.size / max(w * h, 1) < 0.5: reasons.append("forte compression JPEG")
    low = ", ".join(reasons) if reasons else None
    if low:
        warns.append(f"Fiabilité réduite ({low}). Dans ces conditions, nos tests montrent que les modèles de base ne détectent presque plus "
                     "les images générées (un verdict « réelle » est trompeur) et peuvent accuser des images réelles à tort.")
    return img.convert("RGB"), warns, low

def verdict_html(score, thr, low=None):
    score = min(max(float(score), 0.0), 1.0)
    is_fake = score >= thr
    label = "Plutôt générée par IA" if is_fake else "Plutôt réelle"
    near = abs(score - thr) < 0.15
    note = "Score proche du seuil : décision peu fiable." if near else "Estimation d'un modèle, pas une preuve."
    if low: note = "Fiabilité réduite pour cette image : ne pas se fier à ce verdict."
    col = BAD if is_fake else GOOD
    badge = f' <span style="color:{WARN}">· fiabilité réduite</span>' if low else ""
    return (f'<div class="verdict" style="border-left:4px solid {col}"><div class="eyebrow">Estimation du modèle{badge}</div>'
            f'<div class="verdict-label" style="color:{col}">{label}</div>'
            f'<div class="verdict-score">{pct(score, 1)}</div>'
            f'<div class="verdict-sub">probabilité estimée « générée par IA »</div>'
            f'<div class="ruler"><div class="fill" style="width:{score * 100:.1f}%;background:{col};box-shadow:0 0 12px {col}66"></div>'
            f'<div class="tick" style="left:{thr * 100:.1f}%"></div>'
            f'<div class="tick-label" style="left:{thr * 100:.1f}%">seuil {num(thr, 2)}</div></div>'
            f'<div class="ruler-ends"><span>0 % réelle</span><span>100 % IA</span></div>'
            f'<div class="verdict-sub" style="margin-top:0.8rem">{note}</div></div>')

# --------------------------------------------------------------------------- Pages
def page_home():
    head("Un détecteur reconnaît-il un générateur qu'il n'a jamais vu ?",
         "Deux réseaux préentraînés, ResNet-18 et EfficientNet-B0, sont entraînés sur GenImage puis testés "
         "sur GLIDE, absent de l'entraînement, et sur des images dégradées (JPEG, taille, flou, bruit). "
         "Un troisième modèle, entraîné sur Midjourney et DALL-E, est évalué avec le même protocole.")
    st.markdown('<div class="chip-row"><span class="chip">PyTorch</span><span class="chip">GenImage</span><span class="chip">ResNet-18</span><span class="chip">EfficientNet-B0</span><span class="chip">Midjourney / DALL-E</span><span class="chip">Streamlit</span></div>', unsafe_allow_html=True)
    
    section("Résultats mesurés")
    t = read_table("standard_vs_ood.csv")
    if t is None: empty("Les résultats apparaîtront ici.")
    else:
        cards = ""
        for model, g in t.groupby("model", sort=False):
            name = NICE.get(model, model)
            std, ood = g[g.experiment == "standard"], g[g.experiment == "ood"]
            col = SERIES.get(name)
            model_class = "efficientnet" if "EfficientNet" in name else "resnet"
            if model in CROSS: model_class = "midjourney"
            std_lab = "GenImage, sources non vues" if model in CROSS else "sources connues"
            if len(std): cards += metric_card(f"{name} · {std_lab}", pct(std.accuracy.iloc[0]), (f"accuracy, AUC {std.roc_auc.iloc[0]:.2f}, n = {thousands(std.n.iloc[0])}".replace(".", ",") if model in CROSS else f"accuracy, n = {thousands(std.n.iloc[0])}"), col, model_class)
            if len(ood):
                d = f"{(ood.accuracy.iloc[0] - std.accuracy.iloc[0]) * 100:+.2f} pts vs standard".replace(".", ",") if len(std) else "accuracy"
                if model in CROSS: d = f"accuracy, AUC {ood.roc_auc.iloc[0]:.2f}".replace(".", ",")
                cards += metric_card(f"{name} · GLIDE inconnu", pct(ood.accuracy.iloc[0]), f"{d}, n = {thousands(ood.n.iloc[0])}", col, model_class)
        n_mod = t["model"].nunique()
        st.markdown(f'<div class="metric-grid by-model" style="grid-template-columns:repeat({n_mod}, minmax(0, 1fr))">{cards}</div>', unsafe_allow_html=True)

    section("Du test propre à l'image dégradée")
    if not degradation_figure():
        empty("La figure apparaîtra après les évaluations.")

    section("Évaluation additionnelle")
    notice("<strong>Midjourney / DALL-E (exploratoire).</strong> Les modèles de base échouent sur des images récentes. Un EfficientNet-B0 supplémentaire "
           "a été entraîné sur Midjourney, DALL-E et Stable Diffusion. Ses chiffres sont <b>optimistes</b> (le test a servi à choisir le "
           "checkpoint et le seuil) et ne remplacent pas le protocole principal : voir l'onglet « Midjourney / DALL-E » des résultats.", kind="warn")

    section("Le projet")
    st.markdown('''
    <div class="project-grid">
        <div class="project-item" data-num="01">
            <div class="project-title">La question</div>
            <div class="project-desc">Un modèle entraîné sur certains générateurs détecte-t-il ceux qu'il n'a jamais rencontrés ? L'objectif est de mesurer honnêtement ce que le détecteur sait faire, et ses limites.</div>
        </div>
        <div class="project-item" data-num="02">
            <div class="project-title">La méthode</div>
            <div class="project-desc">Entraînement sur Stable Diffusion v1.4 et BigGAN. Seuil choisi sur la validation, modèle gelé, puis test sur <b>GLIDE</b> avec le modèle et le seuil gelés (rejoué à l'identique : résultats reproduits).</div>
        </div>
        <div class="project-item" data-num="03">
            <div class="project-title">À retenir</div>
            <div class="project-desc">Le score est une <b>estimation</b>, pas une preuve. Le détecteur ne peut pas identifier le générateur exact et se dégrade fortement sur les images compressées.</div>
        </div>
    </div>
    ''', unsafe_allow_html=True)

def page_detect():
    head("Détection", "Importez une image : le modèle estime si elle est réelle ou générée par IA.")
    model_key = Path(CHECKPOINT).stem
    model_message = MODEL_MESSAGES.get(model_key)
    is_midjourney_model = model_key == "efficientnet_b0_midjourney_dalle_corrected"
    if model_message:
        notice(
            esc(model_message),
            kind="ok",
        )
    notice("<strong>Ce résultat n'est pas une preuve.</strong> C'est une estimation produite par un modèle, qui peut se tromper, surtout sur un générateur inconnu ou une image compressée ou redimensionnée.", strong=True)
    predictor, err = load_model_or_none(CHECKPOINT)
    if err:
        notice(f"<strong>Erreur.</strong> {esc(err)}", kind="err")
    else:
        fs = getattr(predictor, "frozen", None)
        threshold_metadata = getattr(predictor, "threshold_metadata", None)
        if threshold_metadata is not None:
            notice(
                f"<strong>Seuil chargé depuis le JSON.</strong> "
                f"{num(predictor.threshold)} · calibration : "
                f"{esc(threshold_metadata.get('calibrated_on', 'non précisée'))}.",
                kind="warn",
            )
        elif fs is None:
            notice("<strong>Évaluation gelée introuvable</strong> pour ce modèle : seuil par défaut 0,5, non validé.", kind="warn")
        elif fs["checkpoint_ok"]:
            notice(f"<strong>Modèle vérifié.</strong> Identique à celui évalué (SHA-256), seuil validé {num(fs['threshold'])}.", kind="ok")
        else:
            notice("<strong>Attention.</strong> Le fichier de modèle chargé est différent de celui qui a été évalué : résultats non garantis.", kind="err")

    file = st.file_uploader("Importer une image (JPEG ou PNG)", type=ALLOWED, label_visibility="collapsed")
    if file is None:
        empty("Déposez une image JPEG ou PNG ci-dessus. L'image et le score s'afficheront côte à côte.")
        return
    try:
        img, warns, low = validate_upload(file)
    except ValueError as e:
        notice(f"<strong>Fichier refusé.</strong> {esc(e)}", kind="err")
        return
    left, right = st.columns(2, gap="large")
    with left:
        section("Image")
        buf = io.BytesIO(); img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        st.markdown(f'<div class="img-frame"><img src="data:image/png;base64,{b64}" alt="image importée"/></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="file-meta"><span>{esc(file.name)}</span><span>{img.size[0]} × {img.size[1]} px</span><span>{file.size / 1024:.1f} Ko</span></div>', unsafe_allow_html=True)
    with right:
        section("Résultat")
        if predictor is None:
            empty("Aucun modèle chargé : impossible de calculer un score.")
            return
        with st.spinner("Analyse…"):
            try:
                t0 = time.time()
                score = predictor(img)
                elapsed_ms = (time.time() - t0) * 1000
            except Exception as e:
                notice(f"<strong>Erreur pendant l'inférence.</strong> {esc(type(e).__name__)}: {esc(e)}")
                return
        thr = getattr(predictor, "threshold", 0.5)
        st.markdown(verdict_html(score, thr, low), unsafe_allow_html=True)
        st.caption(f"Modèle : {NICE.get(predictor.model_name, predictor.model_name)} · appareil : {getattr(predictor, 'device', '?')} · inférence : {elapsed_ms:.0f} ms. Le modèle ne peut pas identifier le générateur exact.")
        for w in warns: notice(esc(w), kind="warn")
    with st.expander("Comment lire ce score ?"):
        if is_midjourney_model:
            st.markdown("- Le score est la probabilité estimée « générée par IA », pas une certitude.\n- Pour ce modèle, le seuil a été recalibré sur le test Midjourney/DALL-E ; les résultats sont exploratoires et peuvent être optimistes.\n- Proche du seuil, la décision est peu fiable.\n- Une image compressée (JPEG), réduite ou floue peut faire basculer le résultat.")
        else:
            st.markdown("- Le score est la probabilité estimée « générée par IA », pas une certitude.\n- Le seuil de décision a été choisi sur la **validation**, jamais sur le test.\n- Proche du seuil, la décision est peu fiable.\n- Une image compressée (JPEG), réduite ou floue peut faire basculer le résultat.")

def page_method():
    head("Méthodologie", "Séparation par générateur, seuil choisi sur la validation, test inconnu gelé.")
    st.graphviz_chart("""digraph G { rankdir=LR; bgcolor="transparent"; nodesep=0.35;
      node [shape=box, style="rounded,filled", fillcolor="#1E2430", fontcolor="#F3F4F6", color="#2A313D", fontname="Helvetica", fontsize=11]; edge [color="#9CA3AF"];
      A [label="Dataset GenImage"]; B [label="Split par\\ngénérateur"]; C [label="Entraînement\\n(sd14, biggan)"]; D [label="Validation\\nmodèle et seuil"]; E [label="Gel\\n(SHA-256)"];
      F [label="Test standard"]; G [label="Test OOD\\nGLIDE (inconnu)"]; H [label="Robustesse\\nJPEG, taille, flou, bruit"]; A->B->C->D->E; E->F; E->G; E->H; }""")
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        section("Données (lues dans le manifeste)")
        man = ROOT / "data" / "processed" / "genimage_splits.csv"
        if man.exists():
            m = pd.read_csv(man)
            pivot = m.pivot_table(index="split", columns="source", values="label", aggfunc="count", fill_value=0)
            pivot["total"] = pivot.sum(axis=1)
            table_html(pivot.reset_index(), {c: thousands for c in pivot.columns if c != "split"})
        else: empty("Manifeste introuvable.")
    with c2:
        section("Règles")
        st.markdown('<div class="panel"><ul><li>GLIDE est <b>absent</b> de l\'entraînement et de la validation.</li><li>Le seuil est choisi sur la validation uniquement.</li><li>Modèle et seuil sont gelés (empreinte SHA-256) avant le test OOD, jamais réglés sur GLIDE. Le test a été rejoué avec les mêmes modèles et seuils : résultats identiques.</li><li>Les transformations de robustesse s\'appliquent de la même façon aux deux classes.</li><li>Métriques : accuracy, precision, recall, F1, ROC-AUC, matrice de confusion.</li></ul></div>', unsafe_allow_html=True)

    section("Évaluation additionnelle : Midjourney / DALL-E")
    st.markdown('<div class="panel"><ul>'
                '<li>Données : jeu Hugging Face (Parquet) Midjourney / DALL-E / Stable Diffusion ; étiquettes converties en réelle = 0, IA = 1.</li>'
                '<li>Entraînement : EfficientNet-B0, 10 époques, avec compression JPEG aléatoire (qualité 50 à 90) parmi les augmentations.</li>'
                '<li><b>Le jeu de test sert à choisir le meilleur checkpoint et à calibrer le seuil</b> : les scores sur ce test sont exploratoires et optimistes.</li>'
                '<li>Ce n\'est pas un test de généralisation : entraînement et test viennent du même jeu de données. GLIDE n\'est pas utilisé.</li>'
                '</ul></div>', unsafe_allow_html=True)

# --------------------------------------------------------------------------- Résultats
def tab_midjourney():
    t = read_table("midjourney_dalle_metrics.csv")
    notice("<strong>Résultats exploratoires et optimistes.</strong> Le test Midjourney / DALL-E a servi à choisir le checkpoint et le seuil. "
           "Ils ne mesurent pas la généralisation à un générateur inconnu.", kind="warn")
    if t is None:
        empty("Tableau absent : lancer « python scripts/eval_midjourney.py » pour le générer (results/tables/midjourney_dalle_metrics.csv).")
        return
    t = t.rename(columns={"threshold": "seuil"})
    show = t[[c for c in ("seuil", "n", "accuracy", "acc_ci95_low", "acc_ci95_high", "precision", "recall", "f1", "roc_auc") if c in t.columns]]
    table_html(show.rename(columns={"accuracy": "Accuracy", "acc_ci95_low": "IC95 bas", "acc_ci95_high": "IC95 haut", "precision": "Precision",
                                    "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC"}), {"n": thousands}, bars=("Accuracy",))
    figcap("Tableau 2", "EfficientNet-B0 entraîné sur Midjourney / DALL-E / SD, évalué sur le test du même jeu, à deux seuils : 0,5 et seuil recalibré.")

def tab_standard_ood():
    t = read_table("standard_vs_ood.csv")
    if t is None:
        empty("Aucun résultat mesuré pour l'instant.")
        return
    t = t.assign(Modèle=t["model"].map(lambda x: NICE.get(x, x)), Expérience=t["experiment"].map({"standard": "Standard (GenImage)", "ood": "OOD (GLIDE)"}))
    if set(t["model"]) & CROSS:
        notice("<strong>Modèle Midjourney / DALL-E.</strong> Il n'a pas été entraîné sur GenImage : pour lui, le test standard et GLIDE sont "
               "tous deux des données <b>non vues</b>. Son seuil vient de son propre test (0,6795), pas de la validation GenImage. Résultats exploratoires.", kind="warn")
    section("Accuracy : sources connues contre générateur inconnu")
    legend(list(t["Modèle"].unique()))
    _wide = bool(set(t["model"]) & CROSS)
    _dom, _ticks = ([0.3, 1.04], [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]) if _wide else ([0.9, 1.01], [0.9, 0.92, 0.94, 0.96, 0.98, 1.0])
    chart = (alt.Chart(t).mark_point(filled=True, size=140, opacity=1).encode(
                     y=alt.Y("Expérience:N", sort=["Standard (GenImage)", "OOD (GLIDE)"], title=None, axis=alt.Axis(grid=False)), yOffset="Modèle:N",
                     x=alt.X("accuracy:Q", title="Accuracy", scale=alt.Scale(domain=_dom, nice=False), axis=alt.Axis(format=".0%", values=_ticks)),
                     color=alt.Color("Modèle:N", scale=model_scale(), legend=None),
                     tooltip=["Modèle", "Expérience", alt.Tooltip("accuracy:Q", format=".2%"), alt.Tooltip("roc_auc:Q", format=".4f", title="ROC-AUC")]).properties(height=220, width="container", padding={"right": 28, "left": 5, "top": 5, "bottom": 5}))
    st.altair_chart(style_chart(chart), width="stretch", theme=None)
    figcap("Figure 2", "Accuracy par modèle. Axe horizontal tronqué à " + ("30" if _wide else "90") + " % pour lire l'écart entre les points.")
    section("Métriques détaillées")
    cols = ["Modèle", "Expérience", "n", "accuracy", "precision", "recall", "f1", "roc_auc"]
    table_html(t[cols].rename(columns={"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC"}), {"n": thousands}, bars=("Accuracy",))
    figcap("Tableau 1", "Métriques sur le test standard (sources connues) et le test OOD (GLIDE).")
    ci = read_table("confidence_intervals.csv")
    if ci is not None:
        with st.expander("Intervalles de confiance à 95 % (bootstrap)"):
            absent = [NICE.get(m, m) for m in t["model"].unique() if m not in set(ci["model"])]
            ci = ci.assign(model=ci["model"].map(lambda x: NICE.get(x, x)))
            table_html(ci.rename(columns={"model": "modèle"}), {"n": thousands})
            if absent:
                figcap("Note", "Intervalles non calculés pour : " + ", ".join(absent) + ".")

def tab_robustness():
    frames = {}
    for model, name in NICE.items():
        r = read_table(f"robustness_{model}.csv")
        if r is not None:
            r = r.assign(Condition=r["Transformation"] + " " + r["Paramètre"].replace("Aucun", "").str.strip())
            frames[name] = r
    if not frames:
        empty("Aucun résultat de robustesse pour l'instant.")
        return
    long = pd.concat([f.assign(Modèle=k) for k, f in frames.items()])
    order = list(next(iter(frames.values()))["Condition"])
    section("Accuracy selon la transformation")
    legend(list(frames))
    chart = (alt.Chart(long).mark_bar(size=13, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                     x=alt.X("Condition:N", sort=order, title=None, axis=alt.Axis(labelAngle=-35, grid=False)), xOffset="Modèle:N",
                     y=alt.Y("Accuracy:Q", title="Accuracy", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                     color=alt.Color("Modèle:N", scale=model_scale(), legend=None),
                     tooltip=["Modèle", "Condition", alt.Tooltip("Accuracy:Q", format=".1%"), alt.Tooltip("ROC-AUC:Q", format=".3f")]).properties(height=320, width="container"))
    st.altair_chart(style_chart(chart), width="stretch", theme=None)
    figcap("Figure 3", "1 000 images du test standard, transformation appliquée aux deux classes. « Resize 224 px » est sans effet : les images sont déjà en 224×224.")
    for k, v in frames.items():
        with st.expander(f"Détail : {k}"):
            show = v.drop(columns=["Transformation", "Paramètre"])
            table_html(show[["Condition"] + [c for c in show.columns if c != "Condition"]], {"n": thousands}, bars=("Accuracy",))

def tab_confusion():
    std, ood = read_table("standard_metrics.csv"), read_table("ood_metrics.csv")
    parts = [d for d in (std, ood) if d is not None and {"tn", "fp", "fn", "tp"} <= set(d.columns)]
    if not parts:
        empty("Aucune matrice de confusion disponible.")
        return
    allm = pd.concat(parts)
    for exp, title in (("standard", "Test standard"), ("ood", "Test OOD (GLIDE)")):
        sub = allm[allm["experiment"] == exp]
        if sub.empty: continue
        section(title)
        cols = st.columns(len(sub), gap="large")
        for col, (_, r) in zip(cols, sub.iterrows()):
            with col:
                st.markdown(f'<div class="eyebrow" style="margin-bottom:0.5rem">{esc(NICE.get(r["model"], r["model"]))}</div>', unsafe_allow_html=True)
                st.markdown(confusion_html(int(r.tn), int(r.fp), int(r.fn), int(r.tp)), unsafe_allow_html=True)

def tab_sources():
    shown = False
    for model, name in NICE.items():
        for exp, lab in (("standard", "test standard"), ("ood", "test OOD (GLIDE)")):
            t = read_table(f"by_source_{exp}_{model}.csv")
            if t is None: t = read_table(f"{exp}_{model}_by_source.csv")
            if t is not None:
                shown = True
                section(f"{name} · {lab}")
                table_html(t)
    if not shown:
        empty("Aucune table par source disponible.")

def page_results():
    head("Résultats mesurés", "Toutes les valeurs sont lues dans les fichiers de results/tables.")
    t1, t2, t3, t4, t5 = st.tabs(["Standard et OOD", "Robustesse", "Matrices de confusion", "Par source", "Midjourney / DALL-E"])
    with t5: tab_midjourney()
    with t1: tab_standard_ood()
    with t2: tab_robustness()
    with t3: tab_confusion()
    with t4: tab_sources()

def page_limits():
    head("Limites", "Ce que ce détecteur ne sait pas faire.")
    st.markdown('<div class="panel-grid two">' + panel("Ce que le modèle ne fait pas", "<ul><li>Une probabilité élevée <b>n'est pas une preuve</b> d'origine.</li><li>Il ne peut pas identifier le générateur exact.</li><li>Il ne détecte pas tous les générateurs, existants ou futurs.</li><li>Il ne remplace pas la provenance ou la signature cryptographique.</li></ul>") + panel("Fragilités mesurées", "<ul><li>La compression JPEG, la réduction de taille, le flou et même un bruit léger peuvent <b>fortement dégrader</b> la détection.</li><li>Un modèle meilleur sur images propres n'est pas forcément le plus robuste.</li><li>Les images en ligne sont presque toujours recompressées.</li></ul>") + '</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel-grid" style="grid-template-columns:1fr">' + panel("Limites de l'étude", "<ul><li>Un seul générateur inconnu testé dans le protocole (GLIDE), de la famille diffusion : on ne peut pas conclure sur les générateurs récents.</li><li>Test terrain exploratoire (petit échantillon d'images en ligne) : les modèles de base détectent peu d'images récentes.</li><li>Le modèle Midjourney / DALL-E a été choisi et calibré sur son propre test : ses scores sont optimistes.</li><li>Les images réelles du test viennent de la même source que l'entraînement.</li><li>Le modèle a pu apprendre des artefacts du dataset (format, compression, résolution) plutôt qu'une signature générale de génération : hypothèse non démontrée.</li></ul>") + '</div>', unsafe_allow_html=True)

# --------------------------------------------------------------------------- ROUTEUR
if "current_page" not in st.session_state:
    st.session_state.current_page = "Accueil"

# Génération du logo en base64 pour l'afficher dans la navbar
icon_img = make_page_icon()
buf_icon = io.BytesIO()
icon_img.save(buf_icon, format="PNG")
icon_b64 = base64.b64encode(buf_icon.getvalue()).decode("ascii")

# 1. On déclare un conteneur vide pour la navbar
navbar_placeholder = st.empty()

with navbar_placeholder.container(key="navbar"):
    c_brand, c_nav, c_model = st.columns([3, 5, 2.2], gap="small")
    with c_brand:
        st.markdown(
            f'<div style="display: flex; align-items: flex-start; gap: 10px; margin-top: 2px;">'
            f'<img src="data:image/png;base64,{icon_b64}" width="32" height="32" style="border-radius: 6px; flex-shrink: 0;" />'
            f'<div style="display: flex; flex-direction: column; justify-content: center;">'
            f'<div class="brand-title" style="line-height: 1.1;">Détecteur d\'images générées par IA</div>'
            f'<div class="brand-sub" style="margin-top: 4px;">Généralisation et robustesse</div>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True
        )
    with c_nav:
        selected_page = st.radio("Navigation", PAGES, horizontal=True, label_visibility="collapsed", index=PAGES.index(st.session_state.current_page), key="nav_radio")
    with c_model:
        _ckpts = sorted((ROOT / "models").glob("*.pth")) if (ROOT / "models").exists() else []
        _options = {NICE.get(p.stem, p.stem): p for p in _ckpts}
        if _options:
            _names = list(_options)
            _idx = next((i for i, p in enumerate(_options.values()) if p.resolve() == DEFAULT_CKPT.resolve()), 0)
            CHECKPOINT = _options[st.selectbox("Modèle", _names, index=_idx, label_visibility="collapsed", key="model")]
        else:
            CHECKPOINT = DEFAULT_CKPT

# 2. On déclare un conteneur vide pour le contenu de la page
main_content_placeholder = st.empty()

# 3. Si la page a changé, on force le rerun AVANT d'afficher le contenu
if selected_page != st.session_state.current_page:
    st.session_state.current_page = selected_page
    main_content_placeholder.empty()  # On vide le contenu visuel
    st.rerun() 

# 4. On affiche la page dans le conteneur vide
with main_content_placeholder.container():
    if st.session_state.current_page == "Accueil": page_home()
    elif st.session_state.current_page == "Détection": page_detect()
    elif st.session_state.current_page == "Méthodologie": page_method()
    elif st.session_state.current_page == "Résultats": page_results()
    elif st.session_state.current_page == "Limites": page_limits()

# LE FOOTER 
st.markdown('<div class="app-footer">DÉTECTEUR D\'IMAGES IA · MASTER BD2C · MACHINE LEARNING ET DEEP LEARNING</div>', unsafe_allow_html=True)