"""app.py - Soft glassmorphic Streamlit UI for the English–French translator.

Run from either the repository root or the translator directory:
    streamlit run translator/app.py
    streamlit run app.py
"""

from __future__ import annotations

import html
import json
import os
import re
import sys

import streamlit as st
from streamlit import runtime

# "python3 app.py" also works: if not started by Streamlit, restart through "streamlit run".
if __name__ == "__main__" and not runtime.exists():
    os.execv(sys.executable, [sys.executable, "-m", "streamlit", "run", os.path.abspath(__file__)])

import streamlit.components.v1 as components

# Ensure sibling modules (preprocess.py, lm.py, translate.py) are importable
# regardless of whether Streamlit is launched from the repo root or translator/.
APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from lm import END, START, tokens_of, score as lm_score
from translate import (
    CORPUS,
    DICTIONARY,
    LM,
    apply_reorder_rules,
    candidates,
    english_rules,
    english_tokens,
    lm_pick,
    pos_of,
)

# ---------------------------------------------------------------------------
# Constants & defaults
# ---------------------------------------------------------------------------

MAX_CHARS = 2000
DEFAULT_SENTENCE = "The girl has a red car."
INPUT_PLACEHOLDER = "Welcome, how can I help you with your translation today?"

# ---------------------------------------------------------------------------
# Page configuration (single centered card, no sidebar)
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="English–French Translator",
    page_icon="💬",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Inline SVG assets (crisp on Windows, macOS, and Linux)
# ---------------------------------------------------------------------------

TITLE_ICON_SVG = """
<svg class="title-bubble-icon" viewBox="0 0 36 32" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <rect x="2" y="2" width="19" height="17" rx="4.5" fill="#FFFFFF" stroke="#1F2124" stroke-width="2.1"/>
  <path d="M6.5 19V23.2L11.2 19" fill="#FFFFFF" stroke="#1F2124" stroke-width="2.1" stroke-linejoin="round"/>
  <path d="M7.6 10.6L11.5 10.6M11.5 6.4L11.5 8.1M7.9 8.1H15.1M13.5 8.1C12.9 10.8 11.1 13.1 8.4 14.3M9.8 10.6C10.9 12.1 12.4 13.4 14.3 14.1" stroke="#1F2124" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
  <rect x="15" y="10" width="19" height="17" rx="4.5" fill="#1F2124" stroke="#1F2124" stroke-width="2.1"/>
  <path d="M29.5 27V30.8L24.8 27" fill="#1F2124" stroke="#1F2124" stroke-width="2.1" stroke-linejoin="round"/>
  <path d="M20.6 22.1L24.5 14.3L28.4 22.1M21.9 19.6H27.1" stroke="#FFFFFF" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
""".strip()

UK_FLAG_SVG = """
<svg class="lang-flag" viewBox="0 0 28 20" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <clipPath id="uk-clip"><rect width="28" height="20" rx="3"/></clipPath>
  <g clip-path="url(#uk-clip)">
    <rect width="28" height="20" fill="#012169"/>
    <path d="M0 0L28 20M28 0L0 20" stroke="#FFFFFF" stroke-width="4"/>
    <path d="M0 0L28 20M28 0L0 20" stroke="#C8102E" stroke-width="2"/>
    <path d="M14 0V20M0 10H28" stroke="#FFFFFF" stroke-width="6.5"/>
    <path d="M14 0V20M0 10H28" stroke="#C8102E" stroke-width="3.8"/>
  </g>
</svg>
""".strip()

FR_FLAG_SVG = """
<svg class="lang-flag" viewBox="0 0 28 20" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <clipPath id="fr-clip"><rect width="28" height="20" rx="3"/></clipPath>
  <g clip-path="url(#fr-clip)">
    <rect width="9.34" height="20" x="0" fill="#002654"/>
    <rect width="9.34" height="20" x="9.33" fill="#FFFFFF"/>
    <rect width="9.34" height="20" x="18.66" fill="#CE1126"/>
  </g>
</svg>
""".strip()

MIC_ICON_SVG = """
<svg class="card-header-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <rect x="9" y="2.8" width="6" height="10.8" rx="3"/>
  <path d="M5.5 10.5a6.5 6.5 0 0 0 13 0"/>
  <path d="M12 17v4.2"/>
  <path d="M8.8 21.2h6.4"/>
</svg>
""".strip()

SPARKLE_ICON_SVG = """
<svg class="sparkle-icon" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
  <path d="M12 2.4L14.25 9.15L21 11.4L14.25 13.65L12 20.4L9.75 13.65L3 11.4L9.75 9.15L12 2.4Z"/>
</svg>
""".strip()

# Encoded tiny line icon for the Translate button ::before pseudo-element
TRANSLATE_BTN_ICON_URI = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' "
    "fill='none' stroke='%231F2124' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E"
    "%3Cpath d='M5 8l6 6'/%3E%3Cpath d='M4 14l6-6 2-3'/%3E%3Cpath d='M2 5h12'/%3E%3Cpath d='M7 2h1'/%3E"
    "%3Cpath d='M22 22l-5-10-5 10'/%3E%3Cpath d='M14 18h6'/%3E%3C/svg%3E"
)

BACK_BTN_ICON_URI = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' "
    "fill='none' stroke='%233A3B40' stroke-width='2.1' stroke-linecap='round' stroke-linejoin='round'%3E"
    "%3Cpath d='M15 18l-6-6 6-6'/%3E%3C/svg%3E"
)

INFO_BTN_ICON_URI = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' "
    "fill='none' stroke='%233A3B40' stroke-width='1.9' stroke-linecap='round' stroke-linejoin='round'%3E"
    "%3Ccircle cx='12' cy='12' r='9'/%3E%3Cpath d='M12 16v-4.2'/%3E%3Ccircle cx='12' cy='8.3' r='0.6' fill='%233A3B40'/%3E%3C/svg%3E"
)

CLEAR_BTN_ICON_URI = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' "
    "fill='none' stroke='%237A7782' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E"
    "%3Cpath d='M18 6L6 18M6 6l12 12'/%3E%3C/svg%3E"
)


# ---------------------------------------------------------------------------
# Translation + real LM insight computation
# ---------------------------------------------------------------------------

def empty_insights() -> dict:
    return {
        "confidence": 0.0,
        "coverage": 0.0,
        "reordered": False,
        "spelling_fixed": [],
        "unknown_tokens": [],
        "pos_tags": [],
        "word_by_word": "",
        "lm_stage": "",
        "final": "",
        "known_count": 0,
        "total_tokens": 0,
    }


def run_smt_pipeline(sentence: str) -> dict:
    """Run the repository's real English->French pipeline and compute metrics."""
    raw = (sentence or "").strip()
    if not raw:
        return empty_insights()

    raw_cleaned = raw[:MAX_CHARS]
    pre_tokens = english_tokens(raw_cleaned)
    if not pre_tokens:
        return empty_insights()

    # Track spelling fixes compared against simple whitespace lower tokens
    from preprocess import clean as raw_clean

    orig_tokens = raw_clean(raw_cleaned)
    spelling_fixed = [
        f"{o} → {n}"
        for o, n in zip(orig_tokens, pre_tokens)
        if o.lower() != n.lower()
    ]

    rule_tokens = english_rules(pre_tokens)
    word_by_word = " ".join(candidates(tok)[0] for tok in pre_tokens)
    with_lm = lm_pick(rule_tokens, verbose=False)
    final = apply_reorder_rules(with_lm)
    if final and raw_cleaned[:1].isupper():
        final = final[0].upper() + final[1:]

    # Identify unknown tokens produced by candidates()
    unknown_tokens = [
        tok for tok in rule_tokens if candidates(tok)[0].startswith("[") and candidates(tok)[0].endswith("?]")
    ]
    total_tokens = len(rule_tokens)
    known_count = total_tokens - len(unknown_tokens)
    coverage = known_count / total_tokens if total_tokens else 0.0

    # Measure bigram transition coverage on the final French sentence using the real LM
    fr_tokens = tokens_of(final)
    bigram_counts = LM["bigram_counts"]
    if fr_tokens:
        padded = [START] + fr_tokens + [END]
        hits = sum(
            1
            for w1, w2 in zip(padded, padded[1:])
            if bigram_counts.get(w1, {}).get(w2, 0) > 0
        )
        bigram_seen_ratio = hits / (len(padded) - 1)
    else:
        bigram_seen_ratio = 0.0

    # Measure average winning candidate posterior when words have >1 French candidate
    best_words = with_lm.split()
    padded_lm = [START] + best_words + [END]
    choice_scores = []
    for i, tok in enumerate(rule_tokens, start=1):
        cands = candidates(tok)
        if len(cands) > 1 and i - 1 < len(best_words):
            prev_w, nxt_w = padded_lm[i - 1], padded_lm[i + 1]
            weights = [lm_score(c, prev_w, LM) * lm_score(nxt_w, c, LM) for c in cands]
            total_w = sum(weights)
            chosen = best_words[i - 1]
            if total_w > 0 and chosen in cands:
                choice_scores.append(weights[cands.index(chosen)] / total_w)
    avg_choice_conf = sum(choice_scores) / len(choice_scores) if choice_scores else 1.0

    # Weighted confidence score in [0.0, 99.8]
    raw_conf = 100.0 * (0.45 * coverage + 0.35 * bigram_seen_ratio + 0.20 * avg_choice_conf)
    confidence = round(max(0.0, min(99.8, raw_conf)), 1)

    reordered = (
        rule_tokens != pre_tokens
        or with_lm.strip().lower() != final.strip().lower()
    )

    return {
        "confidence": confidence,
        "coverage": coverage,
        "reordered": reordered,
        "spelling_fixed": spelling_fixed,
        "unknown_tokens": unknown_tokens,
        "pos_tags": [f"{t}/{pos_of(t)}" for t in pre_tokens],
        "word_by_word": word_by_word,
        "lm_stage": with_lm,
        "final": final,
        "known_count": known_count,
        "total_tokens": total_tokens,
    }


def format_french_output(text: str) -> str:
    """Safely escape French output and softly highlight any [unknown?] tokens."""
    if not text:
        return '<span class="fr-placeholder">Your French translation will appear here…</span>'
    parts = []
    idx = 0

    for match in re.finditer(r"\[[^\[\]]+\?\]", text):
        if match.start() > idx:
            parts.append(html.escape(text[idx : match.start()]))
        parts.append(f'<span class="oov-chip">{html.escape(match.group(0))}</span>')
        idx = match.end()
    if idx < len(text):
        parts.append(html.escape(text[idx:]))
    return "".join(parts)


# ---------------------------------------------------------------------------
# Session state initialization & callbacks
# ---------------------------------------------------------------------------

if "source_text" not in st.session_state:
    st.session_state.source_text = DEFAULT_SENTENCE
if "last_translated_input" not in st.session_state:
    st.session_state.last_translated_input = DEFAULT_SENTENCE
if "insights" not in st.session_state:
    st.session_state.insights = run_smt_pipeline(DEFAULT_SENTENCE)
if "show_info" not in st.session_state:
    st.session_state.show_info = False


def on_translate() -> None:
    src = st.session_state.get("source_text", "")
    st.session_state.insights = run_smt_pipeline(src)
    st.session_state.last_translated_input = src


def on_clear() -> None:
    st.session_state.source_text = ""
    st.session_state.last_translated_input = ""
    st.session_state.insights = empty_insights()


def on_back_reset() -> None:
    st.session_state.show_info = False
    if st.session_state.get("source_text", "").strip() == DEFAULT_SENTENCE:
        st.session_state.source_text = ""
        st.session_state.last_translated_input = ""
        st.session_state.insights = empty_insights()
    else:
        st.session_state.source_text = DEFAULT_SENTENCE
        st.session_state.last_translated_input = DEFAULT_SENTENCE
        st.session_state.insights = run_smt_pipeline(DEFAULT_SENTENCE)


def on_toggle_info() -> None:
    st.session_state.show_info = not st.session_state.show_info


# ---------------------------------------------------------------------------
# Global Glassmorphic CSS
# ---------------------------------------------------------------------------

CUSTOM_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {{
    --ink: #1F2124;
    --ink-soft: #4B4E54;
    --ink-muted: #7A7782;
    --glass-card: linear-gradient(
        160deg,
        rgba(255, 252, 250, 0.72) 0%,
        rgba(250, 245, 247, 0.56) 52%,
        rgba(252, 246, 242, 0.64) 100%
    );
    --glass-sub: rgba(255, 255, 255, 0.60);
    --glass-border: rgba(255, 255, 255, 0.88);
    --glass-shadow: 0 6px 20px rgba(154, 134, 152, 0.11);
}}

/* -------- Reset Streamlit chrome -------- */
#MainMenu,
header,
footer,
[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
[data-testid="collapsedControl"],
[data-testid="stSidebar"],
section[data-testid="stSidebar"] {{
    display: none !important;
    visibility: hidden !important;
    height: 0 !important;
    min-height: 0 !important;
}}

/* -------- Full-page dreamy pastel mesh gradient -------- */
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
    color: var(--ink) !important;
    background:
        radial-gradient(ellipse 68% 58% at 10% 10%, rgba(249, 214, 189, 0.96) 0%, rgba(249, 214, 189, 0) 64%),
        radial-gradient(ellipse 62% 58% at 92% 10%, rgba(213, 211, 244, 0.94) 0%, rgba(213, 211, 244, 0) 64%),
        radial-gradient(ellipse 65% 62% at 8% 88%, rgba(232, 211, 237, 0.92) 0%, rgba(232, 211, 237, 0) 65%),
        radial-gradient(ellipse 66% 62% at 92% 88%, rgba(251, 223, 200, 0.94) 0%, rgba(251, 223, 200, 0) 65%),
        linear-gradient(135deg, #f8e7dc 0%, #f5eef5 50%, #eee9f4 100%) !important;
    background-attachment: fixed !important;
}}

[data-testid="stAppViewContainer"] > .main {{
    background: transparent !important;
}}

/* -------- Single centered floating frosted-glass card -------- */
[data-testid="stMainBlockContainer"],
.main .block-container {{
    max-width: 424px !important;
    width: calc(100% - 28px) !important;
    margin: 26px auto 34px auto !important;
    padding: 20px 22px 24px 22px !important;
    border-radius: 28px !important;
    background: var(--glass-card) !important;
    backdrop-filter: blur(22px) saturate(132%) !important;
    -webkit-backdrop-filter: blur(22px) saturate(132%) !important;
    border: 1.5px solid var(--glass-border) !important;
    box-shadow:
        0 26px 64px rgba(152, 132, 150, 0.24),
        0 6px 18px rgba(152, 132, 150, 0.11),
        inset 0 1px 0 rgba(255, 255, 255, 0.96) !important;
}}

/* Tighten Streamlit's internal vertical block spacing */
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"],
.main .block-container > div > [data-testid="stVerticalBlock"],
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] {{
    gap: 11px !important;
}}

/* Eliminate stray bottom margin on markdown containers */
[data-testid="stMarkdownContainer"] {{
    margin-bottom: 0 !important;
}}
[data-testid="stMarkdownContainer"] > p {{
    margin: 0 !important;
}}

/* Keep horizontal column blocks aligned cleanly (including on mobile) */
[data-testid="stHorizontalBlock"] {{
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: center !important;
    gap: 8px !important;
}}

/* -------- Top navigation row (< and i) -------- */
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] button,
.st-key-back_btn button,
.st-key-info_btn button {{
    width: 34px !important;
    min-width: 34px !important;
    height: 34px !important;
    min-height: 34px !important;
    padding: 0 !important;
    border-radius: 50% !important;
    background: rgba(255, 255, 255, 0.72) !important;
    border: 1px solid rgba(255, 255, 255, 0.95) !important;
    box-shadow: 0 3px 10px rgba(152, 132, 150, 0.14), inset 0 1px 0 rgba(255, 255, 255, 1) !important;
    color: transparent !important;
    font-size: 0 !important;
    position: relative !important;
    transition: transform 0.18s ease, box-shadow 0.18s ease, background 0.18s ease !important;
}}

[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] button:hover,
.st-key-back_btn button:hover,
.st-key-info_btn button:hover {{
    background: rgba(255, 255, 255, 0.94) !important;
    box-shadow: 0 5px 14px rgba(152, 132, 150, 0.22) !important;
    transform: translateY(-1px) !important;
}}

[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] button:focus,
.st-key-back_btn button:focus,
.st-key-info_btn button:focus {{
    box-shadow: 0 3px 10px rgba(152, 132, 150, 0.16) !important;
    outline: none !important;
}}

[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:first-child button::before,
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] > [data-testid="column"]:first-child button::before,
.st-key-back_btn button::before {{
    content: "";
    width: 17px;
    height: 17px;
    display: block;
    position: absolute;
    left: 50%;
    top: 50%;
    transform: translate(-54%, -50%);
    background: url("{BACK_BTN_ICON_URI}") center / contain no-repeat;
}}

[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child button,
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] > [data-testid="column"]:last-child button {{
    margin-left: auto !important;
    display: flex !important;
}}

[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child button::before,
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] > [data-testid="column"]:last-child button::before,
.st-key-info_btn button::before {{
    content: "";
    width: 19px;
    height: 19px;
    display: block;
    position: absolute;
    left: 50%;
    top: 50%;
    transform: translate(-50%, -50%);
    background: url("{INFO_BTN_ICON_URI}") center / contain no-repeat;
}}

/* Right-align the info button inside its column */
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child .stButton,
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] > [data-testid="column"]:last-child .stButton {{
    display: flex !important;
    justify-content: flex-end !important;
}}

/* Hide Streamlit button inner text paragraphs on icon-only buttons */
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] button p,
[data-testid="stVerticalBlockBorderWrapper"] button p,
.st-key-back_btn button p,
.st-key-info_btn button p,
.st-key-clear_btn button p {{
    display: none !important;
}}

/* -------- Hero title & subtitle pill -------- */
.hero-header {{
    text-align: center;
    padding: 0 4px 2px 4px;
}}

.hero-title {{
    margin: 0;
    font-size: 25px;
    font-weight: 700;
    line-height: 1.18;
    letter-spacing: -0.025em;
    color: var(--ink);
}}

.hero-title-row {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
}}

.title-bubble-icon {{
    width: 31px;
    height: 28px;
    flex-shrink: 0;
    transform: translateY(1px);
}}

.subtitle-pill {{
    display: inline-block;
    margin-top: 10px;
    padding: 5px 14px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 0.005em;
    color: var(--ink-soft);
    background: rgba(255, 255, 255, 0.62);
    border: 1px solid rgba(255, 255, 255, 0.92);
    box-shadow: 0 2px 10px rgba(152, 132, 150, 0.11);
}}

/* -------- Optional info drawer (collapsed by default) -------- */
.info-drawer {{
    padding: 12px 14px;
    border-radius: 16px;
    background: rgba(255, 255, 255, 0.72);
    border: 1px solid rgba(255, 255, 255, 0.95);
    box-shadow: 0 4px 16px rgba(152, 132, 150, 0.10);
    font-size: 11.5px;
    line-height: 1.5;
    color: var(--ink-soft);
}}
.info-drawer-title {{
    font-size: 12px;
    font-weight: 600;
    color: var(--ink);
    margin-bottom: 5px;
}}
.info-stat-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px;
    margin: 7px 0;
}}
.info-stat {{
    background: rgba(255, 255, 255, 0.78);
    border: 1px solid rgba(255, 255, 255, 0.95);
    border-radius: 10px;
    padding: 6px 8px;
}}
.info-stat strong {{
    display: block;
    font-size: 12.5px;
    color: var(--ink);
}}
.info-stat span {{
    font-size: 10px;
    color: var(--ink-muted);
}}
.info-note {{
    margin-top: 6px;
    padding-top: 6px;
    border-top: 1px solid rgba(180, 170, 185, 0.22);
    font-size: 10.6px;
    color: var(--ink-muted);
}}

/* -------- Unidirectional language pill -------- */
.lang-pill {{
    width: 100%;
    height: 44px;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 11px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.66);
    border: 1px solid rgba(255, 255, 255, 0.94);
    box-shadow:
        0 4px 14px rgba(152, 132, 150, 0.11),
        inset 0 1px 0 rgba(255, 255, 255, 0.95);
    font-size: 13.5px;
    font-weight: 600;
    color: var(--ink);
}}

.lang-item {{
    display: inline-flex;
    align-items: center;
    gap: 7px;
}}

.lang-flag {{
    width: 22px;
    height: 15px;
    border-radius: 3px;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.14);
    flex-shrink: 0;
}}

.lang-arrow {{
    color: #8C8994;
    font-size: 15px;
    font-weight: 500;
    line-height: 1;
}}

/* -------- English Source frosted sub-card (border=True container) -------- */
[data-testid="stVerticalBlockBorderWrapper"] {{
    background: var(--glass-sub) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: 16px !important;
    padding: 13px 15px 9px 15px !important;
    box-shadow:
        var(--glass-shadow),
        inset 0 1px 0 rgba(255, 255, 255, 0.95) !important;
    backdrop-filter: blur(14px) !important;
    -webkit-backdrop-filter: blur(14px) !important;
}}

[data-testid="stVerticalBlockBorderWrapper"] > div,
[data-testid="stVerticalBlockBorderWrapper"] > div > [data-testid="stVerticalBlock"] {{
    border: none !important;
    gap: 4px !important;
    padding: 0 !important;
}}

/* Streamlit 1.44+ inner border wrapper reset */
.st-key-source_card {{
    background: var(--glass-sub) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: 16px !important;
    padding: 13px 15px 9px 15px !important;
    box-shadow:
        var(--glass-shadow),
        inset 0 1px 0 rgba(255, 255, 255, 0.95) !important;
}}

.subcard-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 2px;
}}

.subcard-title {{
    font-size: 13px;
    font-weight: 600;
    color: var(--ink);
    letter-spacing: -0.01em;
}}

.card-header-icon {{
    width: 17px;
    height: 17px;
    color: #8E8A96;
    transition: color 0.15s ease;
}}

.card-header-icon:hover {{
    color: var(--ink);
}}

/* Clean borderless transparent textarea inside English Source */
[data-testid="stTextArea"] {{
    margin: 0 !important;
}}
[data-testid="stTextArea"] label {{
    display: none !important;
}}
[data-testid="stTextArea"] > div,
[data-testid="stTextArea"] > div > div,
[data-testid="stTextArea"] [data-baseweb="textarea"],
[data-testid="stTextArea"] [data-baseweb="base-input"] {{
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}}
[data-testid="stTextArea"] textarea {{
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 3px 0 0 0 !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    font-size: 14px !important;
    font-weight: 400 !important;
    line-height: 1.48 !important;
    color: #2B2D32 !important;
    resize: none !important;
    caret-color: #6B6580 !important;
}}
[data-testid="stTextArea"] textarea::placeholder {{
    color: #9A96A2 !important;
}}
[data-testid="stTextArea"] textarea:focus {{
    outline: none !important;
    box-shadow: none !important;
}}
/* Hide Streamlit's built-in "Press Ctrl+Enter to apply" caption & char badge */
[data-testid="InputInstructions"] {{
    display: none !important;
}}

/* Counter & subtle clear X inside English Source */
.char-counter {{
    text-align: right;
    font-size: 11px;
    font-weight: 500;
    color: #7E7B86;
    letter-spacing: 0.01em;
    padding-top: 2px;
    user-select: none;
}}

[data-testid="stVerticalBlockBorderWrapper"] .stButton,
.st-key-clear_btn {{
    display: flex !important;
    justify-content: flex-end !important;
}}

[data-testid="stVerticalBlockBorderWrapper"] button,
.st-key-clear_btn button {{
    width: 24px !important;
    min-width: 24px !important;
    height: 24px !important;
    min-height: 24px !important;
    padding: 0 !important;
    border-radius: 50% !important;
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
    position: relative !important;
    color: transparent !important;
    font-size: 0 !important;
    transition: background 0.15s ease, transform 0.15s ease !important;
}}

[data-testid="stVerticalBlockBorderWrapper"] button::before,
.st-key-clear_btn button::before {{
    content: "";
    width: 14px;
    height: 14px;
    position: absolute;
    left: 50%;
    top: 50%;
    transform: translate(-50%, -50%);
    background: url("{CLEAR_BTN_ICON_URI}") center / contain no-repeat;
    opacity: 0.85;
}}

[data-testid="stVerticalBlockBorderWrapper"] button:hover,
.st-key-clear_btn button:hover {{
    background: rgba(185, 175, 195, 0.22) !important;
    transform: scale(1.06) !important;
}}

/* -------- Glowing frosted pill "Translate" button -------- */
.st-key-translate_btn button,
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] .stButton > button,
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > .element-container .stButton > button {{
    width: 100% !important;
    height: 46px !important;
    min-height: 46px !important;
    border-radius: 999px !important;
    border: 1.5px solid rgba(255, 255, 255, 0.96) !important;
    background: linear-gradient(
        102deg,
        rgba(225, 223, 249, 0.82) 0%,
        rgba(255, 255, 255, 0.94) 36%,
        rgba(255, 250, 245, 0.94) 64%,
        rgba(249, 224, 208, 0.84) 100%
    ) !important;
    box-shadow:
        0 10px 26px rgba(196, 175, 196, 0.34),
        0 0 18px rgba(255, 255, 255, 0.82),
        inset 0 1.5px 1px rgba(255, 255, 255, 1),
        inset 0 -1px 2px rgba(205, 190, 205, 0.22) !important;
    color: var(--ink) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    font-size: 14.5px !important;
    font-weight: 600 !important;
    letter-spacing: -0.01em !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 8px !important;
    transition: transform 0.18s ease, box-shadow 0.2s ease, filter 0.18s ease !important;
}}

.st-key-translate_btn button::before,
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] .stButton > button::before,
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > .element-container .stButton > button::before {{
    content: "";
    width: 17px;
    height: 17px;
    display: inline-block;
    flex-shrink: 0;
    background: url("{TRANSLATE_BTN_ICON_URI}") center / contain no-repeat;
}}

.st-key-translate_btn button:hover,
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] .stButton > button:hover,
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > .element-container .stButton > button:hover {{
    transform: translateY(-1px) !important;
    box-shadow:
        0 12px 30px rgba(190, 168, 194, 0.44),
        0 0 22px rgba(255, 255, 255, 0.92),
        inset 0 1.5px 1px rgba(255, 255, 255, 1) !important;
    filter: brightness(1.02) !important;
}}

.st-key-translate_btn button:active,
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] .stButton > button:active,
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > .element-container .stButton > button:active {{
    transform: translateY(0px) scale(0.992) !important;
    box-shadow:
        0 5px 14px rgba(190, 168, 194, 0.28),
        inset 0 1px 4px rgba(170, 155, 175, 0.18) !important;
}}

.st-key-translate_btn button p,
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] .stButton > button p,
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > .element-container .stButton > button p {{
    margin: 0 !important;
    font-size: 14.5px !important;
    font-weight: 600 !important;
    color: var(--ink) !important;
}}

/* -------- French Translation frosted sub-card -------- */
.fr-card {{
    position: relative;
    z-index: 1;
    background: var(--glass-sub);
    border: 1px solid var(--glass-border);
    border-radius: 16px;
    padding: 13px 15px 44px 15px;
    min-height: 118px;
    box-shadow:
        var(--glass-shadow),
        inset 0 1px 0 rgba(255, 255, 255, 0.95);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
}}

.fr-output {{
    margin-top: 6px;
    font-size: 14px;
    font-weight: 400;
    line-height: 1.5;
    color: #2B2D32;
    word-wrap: break-word;
    overflow-wrap: break-word;
}}

.fr-placeholder {{
    color: #9A96A2;
    font-style: normal;
}}

.oov-chip {{
    display: inline-block;
    padding: 0 5px;
    border-radius: 6px;
    background: rgba(235, 175, 185, 0.28);
    border: 1px solid rgba(215, 130, 145, 0.35);
    color: #7E3F4D;
    font-size: 13px;
}}

/* Seamlessly tuck the single utility-icons iframe into bottom-right of French card */
[data-testid="stElementContainer"]:has(iframe),
.element-container:has(iframe) {{
    margin-top: -50px !important;
    margin-bottom: 8px !important;
    padding-right: 10px !important;
    position: relative !important;
    z-index: 5 !important;
    height: 32px !important;
    overflow: hidden !important;
    background: transparent !important;
}}
[data-testid="stElementContainer"]:has(iframe) iframe,
.element-container:has(iframe) iframe {{
    background: transparent !important;
    border: none !important;
}}

/* -------- SMT Insights frosted sub-card -------- */
.insights-card {{
    background: var(--glass-sub);
    border: 1px solid var(--glass-border);
    border-radius: 16px;
    padding: 13px 15px 14px 15px;
    box-shadow:
        var(--glass-shadow),
        inset 0 1px 0 rgba(255, 255, 255, 0.95);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
}}

.insights-header {{
    display: flex;
    align-items: center;
    gap: 6px;
    margin-bottom: 9px;
}}

.sparkle-icon {{
    width: 15px;
    height: 15px;
    color: #9A93B2;
    flex-shrink: 0;
}}

.insights-title {{
    font-size: 13px;
    font-weight: 600;
    color: var(--ink);
    letter-spacing: -0.01em;
}}

.confidence-line {{
    font-size: 12.2px;
    color: var(--ink-soft);
    margin-bottom: 7px;
}}

.confidence-line strong {{
    color: var(--ink);
    font-weight: 700;
}}

.progress-track {{
    width: 100%;
    height: 8px;
    border-radius: 999px;
    background: rgba(212, 206, 218, 0.42);
    overflow: hidden;
    box-shadow: inset 0 1px 2px rgba(130, 120, 140, 0.14);
    margin-bottom: 12px;
}}

.progress-fill {{
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #C7C2EE 0%, #DFC6DC 48%, #F3CBB8 100%);
    transition: width 0.45s cubic-bezier(0.22, 1, 0.36, 1);
}}

.badge-row {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
}}

.smt-badge {{
    display: inline-flex;
    align-items: center;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 10.6px;
    font-weight: 500;
    color: var(--ink-soft);
    background: rgba(255, 255, 255, 0.72);
    border: 1px solid rgba(255, 255, 255, 0.96);
    box-shadow: 0 1px 4px rgba(152, 132, 150, 0.10);
    white-space: nowrap;
}}

.smt-badge.dimmed {{
    opacity: 0.62;
}}

@media (max-width: 480px) {{
    [data-testid="stMainBlockContainer"],
    .main .block-container {{
        width: calc(100% - 16px) !important;
        margin: 12px auto 20px auto !important;
        padding: 18px 16px 20px 16px !important;
    }}
    .hero-title {{
        font-size: 22px;
    }}
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
    [data-testid="stHorizontalBlock"] > [data-testid="column"] {{
        min-width: 0 !important;
        width: auto !important;
    }}
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:first-child,
    [data-testid="stHorizontalBlock"] > [data-testid="column"]:first-child {{
        flex: 1 1 auto !important;
    }}
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child,
    [data-testid="stHorizontalBlock"] > [data-testid="column"]:last-child {{
        flex: 0 0 auto !important;
    }}
}}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Auto-sync if user presses Ctrl+Enter inside the text area
# ---------------------------------------------------------------------------

if st.session_state.source_text != st.session_state.last_translated_input:
    st.session_state.insights = run_smt_pipeline(st.session_state.source_text)
    st.session_state.last_translated_input = st.session_state.source_text

# ---------------------------------------------------------------------------
# 1. Header Row (< and ⓘ)
# ---------------------------------------------------------------------------

nav_left, nav_mid, nav_right = st.columns([1, 4, 1])
with nav_left:
    st.button("Back", key="back_btn", help="Reset / toggle sample sentence", on_click=on_back_reset)
with nav_right:
    st.button("Info", key="info_btn", help="Pipeline details", on_click=on_toggle_info)

# ---------------------------------------------------------------------------
# 2. Title & Subtle Subtitle Pill
# ---------------------------------------------------------------------------

st.markdown(
    f"""
    <div class="hero-header">
      <div class="hero-title">English–French</div>
      <div class="hero-title hero-title-row">Translator {TITLE_ICON_SVG}</div>
      <div>
        <span class="subtitle-pill">Trigram Viterbi SMT • POS Reordering</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Optional frosted Info Drawer (hidden by default so initial screen matches mockup)
if st.session_state.show_info:
    ins_info = st.session_state.insights
    oov_text = (
        f"{len(ins_info['unknown_tokens'])} unknown"
        if ins_info["unknown_tokens"]
        else "All words covered"
    )
    spelling_line = (
        f"<br/><strong>Spelling fixes:</strong> {html.escape(', '.join(ins_info['spelling_fixed']))}"
        if ins_info["spelling_fixed"]
        else ""
    )
    st.markdown(
        f"""
        <div class="info-drawer">
          <div class="info-drawer-title">Engine Snapshot</div>
          <div class="info-stat-grid">
            <div class="info-stat"><strong>{len(DICTIONARY):,}</strong><span>Dictionary words</span></div>
            <div class="info-stat"><strong>{len(CORPUS):,}</strong><span>French corpus lines</span></div>
            <div class="info-stat"><strong>k = {LM['k']}</strong><span>Add-k smoothing</span></div>
            <div class="info-stat"><strong>{oov_text}</strong><span>Current sentence</span></div>
          </div>
          <div><strong>Pipeline:</strong> clean &rarr; edit-distance spell fix &rarr; bilingual lookup &rarr; LM beam search &rarr; POS regex rules.{spelling_line}</div>
          <div class="info-note">Note: UI labels follow the requested mockup. The current backend in <code>translate.py</code> / <code>lm.py</code> runs a bigram LM with beam search (width 10) and POS reordering rules.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# 3. Unidirectional Language Indicator Pill
# ---------------------------------------------------------------------------

st.markdown(
    f"""
    <div class="lang-pill" role="status" aria-label="Translating from English to French">
      <span class="lang-item">{UK_FLAG_SVG}<span>English</span></span>
      <span class="lang-arrow">&rarr;</span>
      <span class="lang-item">{FR_FLAG_SVG}<span>French</span></span>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 4. English Source Frosted Input Card
# ---------------------------------------------------------------------------

with st.container(border=True):
    st.markdown(
        f"""
        <div class="subcard-header">
          <span class="subcard-title">English Source</span>
          <span title="Type your English sentence below">{MIC_ICON_SVG}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.text_area(
        label="English Source",
        key="source_text",
        height=72,
        max_chars=MAX_CHARS,
        placeholder=INPUT_PLACEHOLDER,
        label_visibility="collapsed",
    )

    current_text = st.session_state.source_text or ""
    char_count = len(current_text)
    word_count = len(current_text.split()) if current_text.strip() else 0

    cnt_col, clr_col = st.columns([6.5, 0.9])
    with cnt_col:
        st.markdown(
            f'<div class="char-counter" title="{word_count} word(s)">{char_count} / {MAX_CHARS}</div>',
            unsafe_allow_html=True,
        )
    with clr_col:
        st.button("Clear", key="clear_btn", help="Clear text", on_click=on_clear)

# ---------------------------------------------------------------------------
# 5. Glowing Frosted "Translate" Pill Button
# ---------------------------------------------------------------------------

st.button(
    "Translate",
    key="translate_btn",
    use_container_width=True,
    on_click=on_translate,
)

# ---------------------------------------------------------------------------
# 6. French Translation Frosted Output Card + Utility Icons
# ---------------------------------------------------------------------------

insights = st.session_state.insights
french_text = insights.get("final", "")
french_html = format_french_output(french_text)

st.markdown(
    f"""
    <div class="fr-card">
      <div class="subcard-header">
        <span class="subcard-title">French Translation</span>
      </div>
      <div class="fr-output">{french_html}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Safe JSON embedding for Speaker (TTS), Copy to Clipboard, and Bookmark/Favorite
safe_fr_json = json.dumps(french_text).replace("</", "<\\/")
safe_en_json = json.dumps(current_text.strip()).replace("</", "<\\/")

UTILITY_ICONS_HTML = f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    background: transparent !important;
    overflow: hidden;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  }}
  .bar {{
    height: 30px;
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 5px;
    padding-right: 2px;
  }}
  .icon-btn {{
    width: 28px;
    height: 28px;
    border-radius: 8px;
    border: none;
    background: transparent;
    color: #7D7985;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    transition: background 0.16s ease, color 0.16s ease, transform 0.14s ease;
  }}
  .icon-btn:hover:not(:disabled) {{
    background: rgba(185, 175, 198, 0.22);
    color: #1F2124;
  }}
  .icon-btn:active:not(:disabled) {{
    transform: scale(0.92);
  }}
  .icon-btn:disabled {{
    opacity: 0.35;
    cursor: default;
  }}
  .icon-btn.speaking {{
    color: #6B5FA8;
    background: rgba(199, 194, 238, 0.28);
  }}
  .icon-btn.copied {{
    color: #3E8E68;
    background: rgba(175, 230, 200, 0.28);
  }}
  .icon-btn.saved svg {{
    fill: #DFAA52;
    stroke: #C98E32;
  }}
  svg {{
    width: 17px;
    height: 17px;
    stroke: currentColor;
    fill: none;
    stroke-width: 1.7;
    stroke-linecap: round;
    stroke-linejoin: round;
  }}
</style>
</head>
<body>
  <div class="bar">
    <button id="ttsBtn" class="icon-btn" title="Listen (French TTS)" aria-label="Listen">
      <svg viewBox="0 0 24 24">
        <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/>
        <path d="M15.5 8.5a5 5 0 0 1 0 7"/>
        <path d="M18.8 5.8a9 9 0 0 1 0 12.4"/>
      </svg>
    </button>
    <button id="copyBtn" class="icon-btn" title="Copy translation" aria-label="Copy">
      <svg id="copyIcon" viewBox="0 0 24 24">
        <rect x="9" y="9" width="12" height="12" rx="2.5"/>
        <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>
      </svg>
    </button>
    <button id="starBtn" class="icon-btn" title="Save to favorites" aria-label="Bookmark">
      <svg viewBox="0 0 24 24">
        <polygon points="12 2.8 14.9 8.7 21.4 9.6 16.7 14.2 17.8 20.6 12 17.6 6.2 20.6 7.3 14.2 2.6 9.6 9.1 8.7 12 2.8"/>
      </svg>
    </button>
  </div>
  <script>
    const FR_TEXT = {safe_fr_json};
    const EN_TEXT = {safe_en_json};
    const STORAGE_KEY = "ef_translator_favorites_v1";

    const ttsBtn = document.getElementById("ttsBtn");
    const copyBtn = document.getElementById("copyBtn");
    const copyIcon = document.getElementById("copyIcon");
    const starBtn = document.getElementById("starBtn");

    const hasText = FR_TEXT && FR_TEXT.trim().length > 0;
    ttsBtn.disabled = !hasText;
    copyBtn.disabled = !hasText;
    starBtn.disabled = !hasText;

    const COPY_SVG = `<rect x="9" y="9" width="12" height="12" rx="2.5"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>`;
    const CHECK_SVG = `<path d="M20 6L9 17l-5-5"/>`;

    function readFavs() {{
      try {{ return JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]"); }}
      catch {{ return []; }}
    }}
    function writeFavs(items) {{
      try {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(items)); }}
      catch {{}}
    }}
    function pairKey() {{
      return EN_TEXT + "||" + FR_TEXT;
    }}
    function syncStar() {{
      const favs = readFavs();
      const saved = hasText && favs.some(f => f.key === pairKey());
      starBtn.classList.toggle("saved", saved);
      starBtn.title = saved ? "Remove from favorites" : "Save to favorites";
    }}
    syncStar();

    ttsBtn.addEventListener("click", () => {{
      if (!hasText || !("speechSynthesis" in window)) return;
      const synth = window.speechSynthesis;
      if (synth.speaking) {{
        synth.cancel();
        ttsBtn.classList.remove("speaking");
        return;
      }}
      const u = new SpeechSynthesisUtterance(FR_TEXT);
      u.lang = "fr-FR";
      u.rate = 0.96;
      const voices = synth.getVoices();
      const frVoice = voices.find(v => v.lang && v.lang.toLowerCase().startsWith("fr"));
      if (frVoice) u.voice = frVoice;
      u.onstart = () => ttsBtn.classList.add("speaking");
      u.onend = () => ttsBtn.classList.remove("speaking");
      u.onerror = () => ttsBtn.classList.remove("speaking");
      synth.speak(u);
    }});

    function fallbackCopy(text) {{
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      try {{ document.execCommand("copy"); }} catch {{}}
      document.body.removeChild(ta);
    }}

    copyBtn.addEventListener("click", async () => {{
      if (!hasText) return;
      try {{
        if (navigator.clipboard && navigator.clipboard.writeText) {{
          await navigator.clipboard.writeText(FR_TEXT);
        }} else {{
          fallbackCopy(FR_TEXT);
        }}
      }} catch {{
        fallbackCopy(FR_TEXT);
      }}
      copyBtn.classList.add("copied");
      copyBtn.title = "Copied!";
      copyIcon.innerHTML = CHECK_SVG;
      setTimeout(() => {{
        copyBtn.classList.remove("copied");
        copyBtn.title = "Copy translation";
        copyIcon.innerHTML = COPY_SVG;
      }}, 1500);
    }});

    starBtn.addEventListener("click", () => {{
      if (!hasText) return;
      const favs = readFavs();
      const key = pairKey();
      const idx = favs.findIndex(f => f.key === key);
      if (idx >= 0) {{
        favs.splice(idx, 1);
      }} else {{
        favs.unshift({{ key, en: EN_TEXT, fr: FR_TEXT, ts: Date.now() }});
      }}
      writeFavs(favs.slice(0, 50));
      syncStar();
    }});
  </script>
</body>
</html>
"""

components.html(UTILITY_ICONS_HTML, height=32, scrolling=False)

# ---------------------------------------------------------------------------
# 7. SMT Insights Sub-Card
# ---------------------------------------------------------------------------

conf = float(insights.get("confidence", 0.0))
conf_str = f"{conf:.1f}%"
reordered = bool(insights.get("reordered", False))
known_count = int(insights.get("known_count", 0))
total_tokens = int(insights.get("total_tokens", 0))

lm_tooltip = f"Language model scoring (corpus: {len(CORPUS):,} sentences, k={LM['k']})"
pos_tooltip = (
    "POS-aware reordering & agreement rules applied"
    if reordered
    else "No word-order or agreement changes needed"
)
dict_tooltip = (
    f"{len(DICTIONARY):,} English words • {known_count}/{total_tokens} tokens known"
    if total_tokens
    else f"{len(DICTIONARY):,} English words loaded"
)

pos_badge_class = "smt-badge" if (reordered or not total_tokens) else "smt-badge dimmed"

st.markdown(
    f"""
    <div class="insights-card">
      <div class="insights-header">
        {SPARKLE_ICON_SVG}
        <span class="insights-title">SMT Insights</span>
      </div>
      <div class="confidence-line">
        Viterbi Confidence: <strong>{conf_str}</strong>
      </div>
      <div class="progress-track" role="progressbar" aria-valuenow="{conf:.1f}" aria-valuemin="0" aria-valuemax="100">
        <div class="progress-fill" style="width: {conf:.1f}%;"></div>
      </div>
      <div class="badge-row">
        <span class="smt-badge" title="{html.escape(lm_tooltip)}">Trigram LM</span>
        <span class="{pos_badge_class}" title="{html.escape(pos_tooltip)}">POS Reordered</span>
        <span class="smt-badge" title="{html.escape(dict_tooltip)}">Bilingual Dictionary</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 8. Footer: team, supervisor, faculty
# ---------------------------------------------------------------------------

TEAM = ["Ahmed Ayman", "Omar Mohamed", "Mariam Waleed", "Aya Nor el-deen"]


def _initials(name):
    return "".join(part[0] for part in name.replace("-", " ").split()[:2]).upper()


_members = "".join(
    f'<div class="tf-member"><span class="tf-avatar">{_initials(n)}</span>'
    f'<span class="tf-name">{html.escape(n)}</span></div>'
    for n in TEAM
)

st.markdown(
    f"""
    <style>
      .tf-wrap {{ margin-top: 26px; padding: 18px 16px 14px; border-radius: 18px;
                  background: var(--glass-sub); border: 1.5px solid var(--glass-border);
                  box-shadow: var(--glass-shadow); text-align: center; }}
      .tf-kicker {{ font-size: .72rem; letter-spacing: .12em; text-transform: uppercase;
                    color: var(--ink-muted); margin-bottom: 10px; }}
      .tf-team {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }}
      .tf-member {{ display: flex; align-items: center; gap: 8px; padding: 7px 10px; border-radius: 12px;
                    background: rgba(255,255,255,.55); text-align: left; min-width: 0; }}
      .tf-avatar {{ flex: none; width: 28px; height: 28px; border-radius: 50%; display: grid; place-items: center;
                    font-size: .7rem; font-weight: 700; color: #fff;
                    background: linear-gradient(135deg, #b9a7e6, #e9b8a3); }}
      .tf-name {{ font-size: .86rem; color: var(--ink); font-weight: 600; overflow-wrap: anywhere; }}
      .tf-staff {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; margin-top: 12px; }}
      .tf-role {{ padding: 8px 10px; border-radius: 12px; border: 1px dashed rgba(120,110,140,.35); }}
      .tf-role small {{ display: block; font-size: .7rem; letter-spacing: .06em; text-transform: uppercase;
                        color: var(--ink-muted); }}
      .tf-role b {{ font-size: .9rem; color: var(--ink); }}
      .tf-faculty {{ margin-top: 12px; font-size: .8rem; line-height: 1.45; color: var(--ink-soft); }}
      .tf-version {{ display: inline-block; margin-top: 8px; padding: 2px 10px; border-radius: 999px;
                     font-size: .7rem; color: var(--ink-soft); background: rgba(255,255,255,.6); }}
    </style>
    <div class="tf-wrap">
      <div class="tf-kicker">Project team</div>
      <div class="tf-team">{_members}</div>
      <div class="tf-staff">
        <div class="tf-role"><small>Supervisor</small><b>Dr. Fatma Gadelrab</b></div>
        <div class="tf-role"><small>Assistant Lecturer</small><b>Badr Gamal</b></div>
      </div>
      <div class="tf-faculty">Faculty of Computers and Artificial Intelligence<br>Matrouh University</div>
      <span class="tf-version">With Dataset - V3</span>
    </div>
    """,
    unsafe_allow_html=True,
)
