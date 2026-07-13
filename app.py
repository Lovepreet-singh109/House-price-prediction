import json

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="wide")

# ------------------------------------------------------------------
# Design system — architectural glass: charcoal/navy base, brass glow,
# blueprint motif carried over as the signature accent
# ------------------------------------------------------------------
PALETTE = {
    "bg_a": "#0E1420",
    "bg_b": "#141B29",
    "glass": "rgba(255,255,255,0.045)",
    "glass_border": "rgba(196,163,110,0.22)",
    "glass_hi": "rgba(255,255,255,0.08)",
    "text": "#EDEDE7",
    "muted": "#98A0AC",
    "brass": "#D4A85B",
    "brass_soft": "rgba(212,168,91,0.16)",
    "slate": "#5B8A99",
    "slate_soft": "rgba(91,138,153,0.18)",
    "low": "#4FBF8B",
    "low_bg": "rgba(79,191,139,0.14)",
    "moderate": "#D4A85B",
    "moderate_bg": "rgba(212,168,91,0.16)",
    "high": "#E0714E",
    "high_bg": "rgba(224,113,78,0.16)",
}

REG_MODEL_FILES = {
    "Linear Regression": "house_linreg.pkl",
    "Decision Tree": "house_dtree.pkl",
    "Random Forest": "house_rf.pkl",
}
MODEL_ACCENTS = {
    "Linear Regression": "#D4A85B",
    "Decision Tree": "#E0714E",
    "Random Forest": "#5B8A99",
    "Logistic Regression": "#B48CD8",
}


# ------------------------------------------------------------------
# Global CSS
# ------------------------------------------------------------------
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@500;600;700&family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@500;600&display=swap');

html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}

:root {{
    --primary-color: {PALETTE['brass']} !important;
}}

.stApp {{
    background: radial-gradient(ellipse 75% 55% at 15% -10%, rgba(212,168,91,0.10), transparent 60%),
                radial-gradient(ellipse 70% 60% at 90% 15%, rgba(91,138,153,0.12), transparent 60%),
                linear-gradient(180deg, {PALETTE['bg_a']} 0%, {PALETTE['bg_b']} 100%);
    background-attachment: fixed;
}}
.stApp::before {{
    content: "";
    position: fixed; inset: 0; pointer-events: none; z-index: 0;
    background: radial-gradient(circle at 12% 25%, rgba(212,168,91,0.08), transparent 35%),
                radial-gradient(circle at 88% 80%, rgba(91,138,153,0.08), transparent 35%);
    animation: drift 20s ease-in-out infinite alternate;
}}
@keyframes drift {{
    0%   {{ transform: translate(0,0) scale(1); }}
    100% {{ transform: translate(-25px, 20px) scale(1.06); }}
}}

h1, h2, h3, h4 {{
    font-family: 'Fraunces', serif !important;
    color: {PALETTE['text']} !important;
    letter-spacing: -0.01em;
}}
p, span, div, label {{ color: {PALETTE['text']}; }}
[data-testid="stCaptionContainer"] {{ color: {PALETTE['muted']} !important; }}

[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, rgba(14,20,32,0.98) 0%, rgba(10,14,22,0.98) 100%);
    border-right: 1px solid {PALETTE['glass_border']};
}}
[data-testid="stSidebar"] * {{ color: {PALETTE['text']} !important; }}
[data-testid="stSidebar"] h1 {{
    font-size: 1.25rem !important;
    background: linear-gradient(90deg, {PALETTE['brass']}, {PALETTE['slate']});
    -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent;
}}

[role="radiogroup"] label {{
    background: {PALETTE['glass']};
    border: 1px solid {PALETTE['glass_border']};
    border-radius: 10px;
    padding: 0.5rem 0.75rem !important;
    transition: all 0.2s ease;
}}
[role="radiogroup"] label:hover {{
    background: {PALETTE['glass_hi']};
    border-color: {PALETTE['brass']};
    transform: translateX(2px);
}}
[role="radiogroup"] label[data-baseweb="radio"] > div:first-child {{ display: none; }}

[data-testid="stAlert"] {{
    border-radius: 12px;
    background: {PALETTE['glass']} !important;
    border: 1px solid {PALETTE['glass_border']};
    backdrop-filter: blur(10px);
}}

.hero {{
    position: relative;
    border-radius: 20px;
    padding: 2.3rem 2.5rem;
    margin-bottom: 1.8rem;
    background: linear-gradient(135deg, rgba(212,168,91,0.14), rgba(91,138,153,0.12));
    border: 1px solid {PALETTE['glass_border']};
    backdrop-filter: blur(18px);
    overflow: hidden;
    box-shadow: 0 20px 60px rgba(0,0,0,0.35);
}}
.hero::after {{
    content: ""; position: absolute; top: -60%; right: -20%; width: 60%; height: 220%;
    background: radial-gradient(circle, rgba(255,255,255,0.06), transparent 65%);
    transform: rotate(15deg);
}}
.hero h1 {{
    font-size: 2.2rem !important; margin-bottom: 0.4rem;
    background: linear-gradient(90deg, #FFFFFF 25%, {PALETTE['brass']} 100%);
    -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent;
}}
.hero p {{ color: #C9D2D8; font-size: 1.03rem; margin: 0; max-width: 640px; }}

[data-testid="stVerticalBlockBorderWrapper"] {{
    background: {PALETTE['glass']} !important;
    border-radius: 18px !important;
    border: 1px solid {PALETTE['glass_border']} !important;
    backdrop-filter: blur(14px);
    transition: border-color 0.25s ease;
}}
[data-testid="stVerticalBlockBorderWrapper"]:hover {{ border-color: rgba(212,168,91,0.42) !important; }}

[data-testid="stMetric"] {{
    background: {PALETTE['glass']};
    border: 1px solid {PALETTE['glass_border']};
    border-radius: 14px;
    padding: 0.9rem 1rem 0.7rem 1rem;
    backdrop-filter: blur(10px);
}}
[data-testid="stMetricValue"] {{ font-family: 'IBM Plex Mono', monospace !important; color: {PALETTE['brass']} !important; }}
[data-testid="stMetricLabel"] {{ color: {PALETTE['muted']} !important; }}

.eyebrow {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem; letter-spacing: 0.14em; text-transform: uppercase;
    color: {PALETTE['brass']}; font-weight: 600; margin-bottom: 0.35rem;
}}

.chip {{
    display: inline-flex; align-items: center; gap: 0.4rem;
    background: {PALETTE['glass_hi']}; border: 1px solid {PALETTE['glass_border']};
    border-radius: 999px; padding: 0.35rem 0.85rem; font-size: 0.85rem;
    margin: 0.2rem 0.35rem 0.2rem 0;
}}
.chip b {{ color: {PALETTE['brass']}; }}

.tier-badge {{
    display: inline-flex; align-items: center; gap: 0.5rem;
    font-family: 'Fraunces', serif; font-weight: 600; font-size: 1.05rem;
    padding: 0.5rem 1.2rem; border-radius: 999px; border: 1px solid currentColor;
}}
.tier-premium {{ background: {PALETTE['high_bg']}; color: {PALETTE['high']}; }}
.tier-standard {{ background: {PALETTE['low_bg']}; color: {PALETTE['low']}; }}

[data-testid="stButton"] button {{
    background: linear-gradient(90deg, {PALETTE['brass']}, {PALETTE['slate']}) !important;
    color: #14202A !important; border: none !important; border-radius: 12px !important;
    font-weight: 700 !important; padding: 0.7rem 1.4rem !important;
    transition: transform 0.15s ease, box-shadow 0.2s ease;
    box-shadow: 0 6px 20px rgba(212,168,91,0.22);
}}
[data-testid="stButton"] button:hover {{
    transform: translateY(-2px) scale(1.01);
    box-shadow: 0 10px 30px rgba(212,168,91,0.38);
}}

[data-testid="stSlider"] [role="slider"] {{
    background-color: {PALETTE['brass']} !important;
    box-shadow: 0 0 0 6px {PALETTE['brass_soft']} !important;
}}

/* ---------- Kill Streamlit's default white header/toolbar/decoration ---------- */
[data-testid="stHeader"] {{
    background: transparent !important;
    background-color: transparent !important;
}}
[data-testid="stDecoration"] {{ display: none !important; }}
[data-testid="stToolbar"] {{ background: transparent !important; }}
header[data-testid="stHeader"]::before {{
    content: "";
    position: absolute; inset: 0;
    background: linear-gradient(180deg, {PALETTE['bg_a']} 0%, transparent 100%);
    opacity: 0.9;
}}
[data-testid="stAppViewContainer"] {{ background: transparent !important; }}
[data-testid="stMainMenu"] {{ opacity: 0.6; }}
#MainMenu {{ background: transparent !important; }}
footer {{ visibility: hidden; }}

/* ---------- Card hover lift, a bit more "alive" ---------- */
[data-testid="stVerticalBlockBorderWrapper"] {{
    transition: border-color 0.25s ease, transform 0.25s ease, box-shadow 0.25s ease;
}}
[data-testid="stVerticalBlockBorderWrapper"]:hover {{
    transform: translateY(-2px);
    box-shadow: 0 12px 34px rgba(0,0,0,0.32);
}}

::-webkit-scrollbar {{ width: 10px; height: 10px; }}
::-webkit-scrollbar-track {{ background: {PALETTE['bg_a']}; }}
::-webkit-scrollbar-thumb {{ background: {PALETTE['glass_border']}; border-radius: 8px; }}

/* ---------- Entrance animation for freshly-rendered blocks ---------- */
@keyframes fadeInUp {{
    0%   {{ opacity: 0; transform: translateY(14px); }}
    100% {{ opacity: 1; transform: translateY(0); }}
}}
.hero, [data-testid="stVerticalBlockBorderWrapper"] {{
    animation: fadeInUp 0.55s cubic-bezier(.2,.9,.2,1);
}}

/* ---------- Chip hover ---------- */
.chip {{ transition: transform 0.2s ease, background 0.2s ease, box-shadow 0.2s ease; cursor: default; }}
.chip:hover {{
    transform: translateY(-2px) scale(1.04);
    background: {PALETTE['brass_soft']};
    box-shadow: 0 6px 16px rgba(212,168,91,0.25);
}}

/* ---------- Tier badge: gentle pop-in + hover scale ---------- */
.tier-badge {{ transition: transform 0.2s ease, box-shadow 0.2s ease; animation: fadeInUp 0.5s ease; }}
.tier-badge:hover {{ transform: scale(1.06); }}

/* ---------- Metric card hover glow ---------- */
[data-testid="stMetric"] {{ transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease; }}
[data-testid="stMetric"]:hover {{
    transform: translateY(-2px);
    border-color: {PALETTE['brass']};
    box-shadow: 0 8px 22px rgba(212,168,91,0.20);
}}

/* ---------- Eyebrow tint on hover of its parent card ---------- */
[data-testid="stVerticalBlockBorderWrapper"]:hover .eyebrow {{
    color: #E9C989;
}}

/* ---------- Selectbox / number input focus glow ---------- */
[data-baseweb="select"] > div, [data-baseweb="input"] > div {{
    transition: box-shadow 0.2s ease, border-color 0.2s ease;
}}
[data-baseweb="select"]:hover > div, [data-baseweb="input"]:hover > div {{
    border-color: {PALETTE['brass']} !important;
    box-shadow: 0 0 0 3px {PALETTE['brass_soft']};
}}
/* Swap Streamlit's default red focus ring for the brass accent */
[data-baseweb="select"] > div:focus-within, [data-baseweb="input"] > div:focus-within {{
    border-color: {PALETTE['brass']} !important;
    box-shadow: 0 0 0 3px {PALETTE['brass_soft']} !important;
}}

/* ---------- Dropdown menu (rendered in a portal, so it needs its own dark theme) ---------- */
div[data-testid="stSelectboxVirtualDropdown"],
div[data-testid="stVirtualDropdown"],
ul[role="listbox"],
[data-baseweb="popover"] [data-baseweb="menu"],
[data-baseweb="popover"] ul {{
    background: {PALETTE['bg_b']} !important;
    border: 1px solid {PALETTE['glass_border']} !important;
    border-radius: 12px !important;
    box-shadow: 0 16px 40px rgba(0,0,0,0.45) !important;
}}
div[data-testid="stSelectboxVirtualDropdown"] *,
div[data-testid="stVirtualDropdown"] *,
ul[role="listbox"] *,
li[role="option"],
[data-baseweb="popover"] li {{
    color: {PALETTE['text']} !important;
    background: transparent !important;
    -webkit-text-fill-color: {PALETTE['text']} !important;
}}
li[role="option"]:hover,
div[data-testid="stSelectboxVirtualDropdown"] li:hover,
[data-baseweb="popover"] li:hover {{
    background: {PALETTE['brass_soft']} !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}}
li[aria-selected="true"],
div[data-testid="stSelectboxVirtualDropdown"] li[aria-selected="true"] {{
    background: {PALETTE['glass_hi']} !important;
    color: {PALETTE['brass']} !important;
    -webkit-text-fill-color: {PALETTE['brass']} !important;
    font-weight: 600;
}}

/* ---------- Popup modal ---------- */
@keyframes popupPop {{
    0%   {{ opacity: 0; transform: translate(-50%, -50%) scale(0.85); }}
    100% {{ opacity: 1; transform: translate(-50%, -50%) scale(1); }}
}}
@keyframes overlayFade {{
    0% {{ opacity: 0; }}
    100% {{ opacity: 1; }}
}}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------
# Falling gold-dust particle overlay — injected into the parent
# document once, since components.html only gives us a small iframe
# ------------------------------------------------------------------
def render_falling_particles():
    html = f"""
    <script>
    (function() {{
        const doc = window.parent.document;
        if (doc.getElementById('dust-canvas')) return;  // already running, don't stack another

        const canvas = doc.createElement('canvas');
        canvas.id = 'dust-canvas';
        canvas.style.position = 'fixed';
        canvas.style.top = '0';
        canvas.style.left = '0';
        canvas.style.width = '100vw';
        canvas.style.height = '100vh';
        canvas.style.pointerEvents = 'none';
        canvas.style.zIndex = '999999';
        doc.body.appendChild(canvas);

        const ctx = canvas.getContext('2d');
        function resize() {{
            canvas.width = doc.documentElement.clientWidth;
            canvas.height = doc.documentElement.clientHeight;
        }}
        resize();
        window.parent.addEventListener('resize', resize);

        const COLORS = ['{PALETTE["brass"]}', '{PALETTE["slate"]}', '#EDEDE7'];
        const N = 40;
        const particles = Array.from({{length: N}}, () => ({{
            x: Math.random() * canvas.width,
            y: Math.random() * canvas.height,
            r: Math.random() * 4 + 2.5,
            speedY: Math.random() * 0.7 + 0.25,
            speedX: (Math.random() - 0.5) * 0.4,
            drift: Math.random() * Math.PI * 2,
            color: COLORS[Math.floor(Math.random() * COLORS.length)],
            opacity: Math.random() * 0.45 + 0.25,
        }}));

        function tick() {{
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            for (const p of particles) {{
                p.drift += 0.01;
                p.y += p.speedY;
                p.x += p.speedX + Math.sin(p.drift) * 0.15;
                if (p.y > canvas.height + 5) {{ p.y = -5; p.x = Math.random() * canvas.width; }}
                if (p.x > canvas.width + 5) p.x = -5;
                if (p.x < -5) p.x = canvas.width + 5;
                ctx.beginPath();
                ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
                ctx.fillStyle = p.color;
                ctx.globalAlpha = p.opacity;
                ctx.shadowColor = p.color;
                ctx.shadowBlur = p.r * 2.5;
                ctx.fill();
                ctx.shadowBlur = 0;
            }}
            ctx.globalAlpha = 1;
            requestAnimationFrame(tick);
        }}
        tick();
    }})();
    </script>
    """
    components.html(html, height=0)


render_falling_particles()


# ------------------------------------------------------------------
# HTML helpers
# ------------------------------------------------------------------
def render_hero(title: str, subtitle: str):
    st.markdown(f'<div class="hero"><h1>🏠 {title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def eyebrow(text: str):
    st.markdown(f'<div class="eyebrow">{text}</div>', unsafe_allow_html=True)


def blueprint_divider():
    st.markdown(f"""
    <svg viewBox="0 0 600 22" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg"
         style="width:100%; height:22px; margin:1.6rem 0; opacity:0.55;">
        <line x1="0" y1="11" x2="600" y2="11" stroke="{PALETTE['brass']}" stroke-width="1.5"/>
        <line x1="0" y1="4" x2="0" y2="18" stroke="{PALETTE['brass']}" stroke-width="1.5"/>
        <line x1="300" y1="4" x2="300" y2="18" stroke="{PALETTE['brass']}" stroke-width="1.5"/>
        <line x1="600" y1="4" x2="600" y2="18" stroke="{PALETTE['brass']}" stroke-width="1.5"/>
        <polygon points="0,11 8,8 8,14" fill="{PALETTE['brass']}"/>
        <polygon points="600,11 592,8 592,14" fill="{PALETTE['brass']}"/>
    </svg>
    """, unsafe_allow_html=True)


def render_price_counter(target_price: float, accent: str):
    """Animated odometer-style counting price, replaces a static number."""
    html = f"""
    <div style="text-align:center; padding:8px 0;">
      <div id="priceLabel" style="font-family:'Fraunces',serif; font-weight:700; font-size:2.7rem; color:{accent};">$0</div>
      <div style="font-family:'Inter',sans-serif; font-size:0.85rem; color:#98A0AC; letter-spacing:0.04em; text-transform:uppercase; margin-top:4px;">Estimated Sale Price</div>
    </div>
    <script>
      (function() {{
        const target = {target_price:.2f};
        const label = document.getElementById('priceLabel');
        let start = null;
        const duration = 1200;
        function ease(t) {{ return 1 - Math.pow(1 - t, 3); }}
        function step(ts) {{
          if (!start) start = ts;
          const progress = Math.min((ts - start) / duration, 1);
          const current = target * ease(progress);
          label.textContent = '$' + current.toLocaleString(undefined, {{maximumFractionDigits:0}});
          if (progress < 1) requestAnimationFrame(step);
        }}
        requestAnimationFrame(step);
      }})();
    </script>
    """
    components.html(html, height=110)


def render_range_bar(low, mid, high, accent):
    span = max(high - low, 1)
    marker_pct = (mid - low) / span * 100
    html = f"""
    <div style="padding:10px 4px 4px 4px;">
      <div style="position:relative; height:10px; border-radius:999px;
                  background:linear-gradient(90deg, rgba(91,138,153,0.35), {accent}55, rgba(224,113,78,0.35));
                  margin-bottom:10px;">
        <div id="rangeMarker" style="position:absolute; top:-5px; left:0%; width:20px; height:20px;
                  margin-left:-10px; border-radius:50%; background:{accent};
                  border:3px solid #141B29; box-shadow:0 0 12px {accent}aa;
                  transition:left 1s cubic-bezier(.2,.9,.2,1);"></div>
      </div>
      <div style="display:flex; justify-content:space-between; font-family:'IBM Plex Mono',monospace; font-size:0.82rem; color:#98A0AC;">
        <span>${low:,.0f}</span><span style="color:{accent};">${mid:,.0f}</span><span>${high:,.0f}</span>
      </div>
    </div>
    <script>
      requestAnimationFrame(() => {{
        setTimeout(() => {{
          document.getElementById('rangeMarker').style.left = '{marker_pct:.1f}%';
        }}, 50);
      }});
    </script>
    """
    components.html(html, height=80)


def render_premium_gauge(prob_pct: float, color: str, label: str):
    radius = 70
    circumference = 2 * 3.14159265 * radius
    html = f"""
    <div style="display:flex; justify-content:center; align-items:center; padding:4px 0;">
      <div style="position:relative; width:190px; height:190px;">
        <svg width="190" height="190" viewBox="0 0 190 190">
          <defs>
            <linearGradient id="premGrad" x1="0%" y1="0%" x2="100%" y2="100%">
              <stop offset="0%" stop-color="{color}" stop-opacity="0.35"/>
              <stop offset="100%" stop-color="{color}" stop-opacity="1"/>
            </linearGradient>
            <filter id="glow2" x="-60%" y="-60%" width="220%" height="220%">
              <feGaussianBlur stdDeviation="4" result="blur"/>
              <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
            </filter>
          </defs>
          <circle cx="95" cy="95" r="{radius}" fill="none" stroke="rgba(255,255,255,0.08)" stroke-width="12"/>
          <circle id="premRing" cx="95" cy="95" r="{radius}" fill="none" stroke="url(#premGrad)"
                  stroke-width="12" stroke-linecap="round" filter="url(#glow2)"
                  stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{circumference:.2f}"
                  transform="rotate(-90 95 95)"/>
        </svg>
        <div style="position:absolute; inset:0; display:flex; flex-direction:column; align-items:center; justify-content:center;">
          <div id="premPct" style="font-family:'IBM Plex Mono',monospace; font-size:1.8rem; font-weight:600; color:{color};">0%</div>
          <div style="font-family:'Inter',sans-serif; font-size:0.72rem; color:#98A0AC; text-transform:uppercase; letter-spacing:0.04em; margin-top:2px; text-align:center; max-width:120px;">{label}</div>
        </div>
      </div>
    </div>
    <script>
      (function() {{
        const target = {prob_pct:.2f};
        const circumference = {circumference:.2f};
        const ring = document.getElementById('premRing');
        const label = document.getElementById('premPct');
        let start = null;
        const duration = 1100;
        function ease(t) {{ return 1 - Math.pow(1 - t, 3); }}
        function step(ts) {{
          if (!start) start = ts;
          const progress = Math.min((ts - start) / duration, 1);
          const current = target * ease(progress);
          const offset = circumference - (current / 100) * circumference;
          ring.style.strokeDashoffset = offset;
          label.textContent = current.toFixed(1) + '%';
          if (progress < 1) requestAnimationFrame(step);
        }}
        requestAnimationFrame(step);
      }})();
    </script>
    """
    components.html(html, height=220)


def render_contribution_chart(contributions: dict, accent: str):
    items = sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)[:8]
    max_abs = max(abs(v) for _, v in items) or 1e-9
    rows_html = []
    for i, (name, val) in enumerate(items):
        pct = abs(val) / max_abs * 100
        is_pos = val >= 0
        bar_color = PALETTE["high"] if is_pos else PALETTE["slate"]
        side = "right" if is_pos else "left"
        rows_html.append(f"""
        <div style="display:flex; align-items:center; gap:10px; margin:9px 0;">
          <div style="width:170px; font-size:0.82rem; color:#C9D2D8; text-align:right;">{name}</div>
          <div style="flex:1; position:relative; height:16px; background:rgba(255,255,255,0.06); border-radius:8px; overflow:hidden;">
            <div class="bar-fill" data-target="{pct:.2f}" data-side="{side}"
                 style="position:absolute; top:0; {side}:50%; height:100%; width:0%;
                        background:{bar_color}; border-radius:8px; transition: width 0.9s cubic-bezier(.2,.9,.2,1);
                        transition-delay:{i * 60}ms; box-shadow:0 0 10px {bar_color}80;"></div>
            <div style="position:absolute; left:50%; top:0; bottom:0; width:1px; background:rgba(255,255,255,0.25);"></div>
          </div>
          <div style="width:80px; font-family:'IBM Plex Mono',monospace; font-size:0.78rem; color:{bar_color};">{val:+,.0f}</div>
        </div>
        """)
    html = f"""
    <div style="padding:4px 2px;">
      <div style="display:flex; justify-content:space-between; font-size:0.72rem; color:#98A0AC; margin-bottom:6px; font-family:'IBM Plex Mono',monospace; text-transform:uppercase; letter-spacing:0.06em;">
        <span>◀ lowers estimate</span><span>raises estimate ▶</span>
      </div>
      {''.join(rows_html)}
    </div>
    <script>
      const fills = document.querySelectorAll('.bar-fill');
      requestAnimationFrame(() => {{ setTimeout(() => {{ fills.forEach(el => {{ el.style.width = el.dataset.target + '%'; }}); }}, 50); }});
    </script>
    """
    components.html(html, height=44 * len(items) + 50)


def render_popup(title: str, message: str, accent: str, celebrate: bool = False):
    """Animated popup/modal injected into the parent document. Auto-dismisses
    after a few seconds, or can be closed early with the × button."""
    confetti_js = ""
    if celebrate:
        confetti_js = f"""
        const cCanvas = doc.createElement('canvas');
        cCanvas.id = 'confetti-canvas';
        cCanvas.style.position = 'fixed'; cCanvas.style.top = '0'; cCanvas.style.left = '0';
        cCanvas.style.width = '100vw'; cCanvas.style.height = '100vh';
        cCanvas.style.pointerEvents = 'none'; cCanvas.style.zIndex = '2147483646';
        doc.body.appendChild(cCanvas);
        const cx = cCanvas.getContext('2d');
        cCanvas.width = win.innerWidth; cCanvas.height = win.innerHeight;
        const colors = ['{accent}', '{PALETTE["brass"]}', '{PALETTE["slate"]}', '#EDEDE7'];
        const pieces = Array.from({{length: 90}}, () => ({{
            x: Math.random() * cCanvas.width,
            y: -20 - Math.random() * 200,
            w: 6 + Math.random() * 6,
            h: 4 + Math.random() * 8,
            rot: Math.random() * Math.PI * 2,
            vRot: (Math.random() - 0.5) * 0.25,
            vy: 2 + Math.random() * 3,
            vx: (Math.random() - 0.5) * 2,
            color: colors[Math.floor(Math.random() * colors.length)],
        }}));
        let cFrame = 0;
        function confettiTick() {{
            cFrame++;
            cx.clearRect(0, 0, cCanvas.width, cCanvas.height);
            let alive = false;
            for (const p of pieces) {{
                p.x += p.vx; p.y += p.vy; p.rot += p.vRot;
                if (p.y < cCanvas.height + 20) alive = true;
                cx.save();
                cx.translate(p.x, p.y);
                cx.rotate(p.rot);
                cx.fillStyle = p.color;
                cx.fillRect(-p.w / 2, -p.h / 2, p.w, p.h);
                cx.restore();
            }}
            if (alive && cFrame < 240) {{
                win.requestAnimationFrame(confettiTick);
            }} else {{
                cCanvas.remove();
            }}
        }}
        win.requestAnimationFrame(confettiTick);
        """
    html = f"""
    <script>
    (function() {{
        const doc = window.parent.document;
        const win = window.parent;

        // Clear out any popup left over from a previous render
        const oldOverlay = doc.getElementById('popup-overlay');
        if (oldOverlay) oldOverlay.remove();
        const oldConfetti = doc.getElementById('confetti-canvas');
        if (oldConfetti) oldConfetti.remove();

        const overlay = doc.createElement('div');
        overlay.id = 'popup-overlay';
        overlay.style.cssText = `
            position: fixed; inset: 0; z-index: 2147483647;
            background: rgba(6,9,15,0.55); backdrop-filter: blur(3px);
            animation: overlayFade 0.25s ease;
        `;

        const modal = doc.createElement('div');
        modal.style.cssText = `
            position: fixed; top: 50%; left: 50%;
            transform: translate(-50%, -50%);
            min-width: 300px; max-width: 90vw;
            background: linear-gradient(135deg, rgba(20,27,41,0.98), rgba(14,20,32,0.98));
            border: 1px solid {accent}66;
            border-radius: 18px;
            padding: 1.6rem 1.8rem;
            box-shadow: 0 25px 70px rgba(0,0,0,0.5), 0 0 0 1px rgba(255,255,255,0.04);
            font-family: 'Inter', sans-serif; color: #EDEDE7;
            animation: popupPop 0.35s cubic-bezier(.2,.9,.2,1);
        `;
        modal.innerHTML = `
            <div style="display:flex; align-items:center; justify-content:space-between; gap:1rem; margin-bottom:0.5rem;">
                <div style="font-family:'Fraunces',serif; font-weight:700; font-size:1.25rem; color:{accent};">{title}</div>
                <button id="popup-close" style="background:none; border:none; color:#98A0AC; font-size:1.3rem; line-height:1; cursor:pointer; padding:0 0.2rem;">&times;</button>
            </div>
            <div style="font-size:0.95rem; color:#C9D2D8; line-height:1.5;">{message}</div>
        `;

        overlay.appendChild(modal);
        doc.body.appendChild(overlay);

        function closePopup() {{
            overlay.style.animation = 'overlayFade 0.2s ease reverse';
            setTimeout(() => overlay.remove(), 180);
        }}
        doc.getElementById('popup-close').addEventListener('click', closePopup);
        overlay.addEventListener('click', (e) => {{ if (e.target === overlay) closePopup(); }});
        setTimeout(closePopup, 4200);

        {confetti_js}
    }})();
    </script>
    """
    components.html(html, height=0)


# ------------------------------------------------------------------
# Load artifacts
# ------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    try:
        reg_models = {name: joblib.load(path) for name, path in REG_MODEL_FILES.items()}
        logreg = joblib.load("house_logreg.pkl")
        numerical_cols = joblib.load("house_numerical_cols.pkl")
        categorical_cols = joblib.load("house_categorical_cols.pkl")
        category_options = joblib.load("house_category_options.pkl")
        baseline_row = joblib.load("house_baseline_row.pkl")
        with open("house_model_metrics.json") as f:
            meta = json.load(f)
        return reg_models, logreg, numerical_cols, categorical_cols, category_options, baseline_row, meta
    except FileNotFoundError as e:
        st.error(f"Missing required file: {e}. Make sure all .pkl and .json artifacts from the notebook are in the same folder as app.py.")
        st.stop()


reg_models, logreg_model, numerical_cols, categorical_cols, category_options, baseline_row, META = load_artifacts()
REG_METRICS = META["reg_metrics"]
CLS_METRICS = META["cls_metrics"]
CLS_ROC = META["cls_roc"]
SCATTER_DATA = META["scatter_data"]
FEATURE_IMPORTANCE = META["feature_importance"]
MEDIAN_PRICE = META["median_price"]

KEY_NUMERICAL = [
    'OverallQual', 'GrLivArea', 'TotalBsmtSF', 'GarageCars', 'GarageArea',
    'YearBuilt', 'YearRemodAdd', 'FullBath', 'TotRmsAbvGrd', 'Fireplaces',
    'LotArea', 'BsmtFinSF1', '1stFlrSF', '2ndFlrSF'
]
KEY_CATEGORICAL = [
    'Neighborhood', 'HouseStyle', 'ExterQual', 'KitchenQual',
    'BsmtQual', 'GarageType', 'SaleCondition'
]
KEY_NUMERICAL = [c for c in KEY_NUMERICAL if c in numerical_cols]
KEY_CATEGORICAL = [c for c in KEY_CATEGORICAL if c in categorical_cols]


def build_default_row():
    row = dict(baseline_row)
    return row


def add_engineered_features(row: dict) -> dict:
    row = dict(row)
    row['TotalSF'] = row.get('TotalBsmtSF', 0) + row.get('1stFlrSF', 0) + row.get('2ndFlrSF', 0)
    row['HouseAge'] = row.get('YrSold', 2010) - row.get('YearBuilt', 2000)
    row['YearsSinceRemodel'] = row.get('YrSold', 2010) - row.get('YearRemodAdd', 2000)
    row['TotalBath'] = (row.get('FullBath', 0) + 0.5 * row.get('HalfBath', 0) +
                         row.get('BsmtFullBath', 0) + 0.5 * row.get('BsmtHalfBath', 0))
    row['HasPool'] = int(row.get('PoolArea', 0) > 0)
    row['HasGarage'] = int(row.get('GarageArea', 0) > 0)
    row['HasBasement'] = int(row.get('TotalBsmtSF', 0) > 0)
    row['HasFireplace'] = int(row.get('Fireplaces', 0) > 0)
    return row


ALL_COLS = numerical_cols + categorical_cols


def row_to_df(row: dict) -> pd.DataFrame:
    ordered = {col: row[col] for col in ALL_COLS}
    return pd.DataFrame([ordered])


def explain_prediction(pipe, row_df: pd.DataFrame, is_regression=True, baseline=None, top_n=8):
    baseline = baseline or {}

    def predict_fn(r):
        pred = pipe.predict(r)[0]
        return np.expm1(pred) if is_regression else pred

    full_pred = predict_fn(row_df)
    contributions = {}
    for col in row_df.columns:
        if col not in baseline:
            continue
        perturbed = row_df.copy()
        perturbed[col] = baseline[col]
        contributions[col] = full_pred - predict_fn(perturbed)
    top = dict(sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_n])
    return top, full_pred


# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
st.sidebar.title("🏠 House Price")
page = st.sidebar.radio("Navigate", ["Predictor", "Model Comparison", "About"], label_visibility="collapsed")

st.sidebar.markdown('<div class="eyebrow" style="margin-top:1.2rem;">Active regressor</div>', unsafe_allow_html=True)
selected_model_name = st.sidebar.radio("Model", list(REG_MODEL_FILES.keys()), label_visibility="collapsed")
accent = MODEL_ACCENTS[selected_model_name]
st.sidebar.markdown(
    f"""<div style="font-family:'IBM Plex Mono',monospace; font-size:0.78rem; color:{accent};
    background:rgba(255,255,255,0.05); border:1px solid rgba(255,255,255,0.1); border-radius:10px;
    padding:0.5rem 0.7rem; margin-top:0.4rem;">
    R²: {REG_METRICS[selected_model_name]['r2']:.3f} &nbsp;|&nbsp; RMSE: ${REG_METRICS[selected_model_name]['rmse']:,.0f}
    </div>""",
    unsafe_allow_html=True,
)
st.sidebar.caption("A 4th model, Logistic Regression, always runs alongside to flag whether this looks like a premium (above-median) home — a different question than price itself.")

st.sidebar.markdown("<div style='margin-top:1.3rem'></div>", unsafe_allow_html=True)
st.sidebar.warning(
    "This tool gives an estimated price based on historical data patterns. "
    "It isn't a substitute for a professional appraisal or real estate advice."
)

active_model = reg_models[selected_model_name]


# ------------------------------------------------------------------
# Predictor page
# ------------------------------------------------------------------
if page == "Predictor":
    render_hero(
        "House Price Predictor",
        f"Enter the key details below to get an estimated sale price with "
        f"<b style='color:{accent}'>{selected_model_name}</b>, plus a read on whether it looks like a premium home."
    )

    row = build_default_row()

    info_col1, info_col2 = st.columns([5, 1])
    with info_col2:
        if st.button("ℹ️ How it works", use_container_width=True):
            render_popup(
                "How this predictor works",
                "Fill in the home's size, quality, and location details below, then hit "
                "<b>Predict Price</b>. The selected regressor estimates a sale price while a "
                "Logistic Regression model separately flags whether the home looks premium "
                "(above the training set's median price).",
                accent,
            )

    with st.container(border=True):
        eyebrow("Size & quality")
        col1, col2 = st.columns(2)
        with col1:
            row['OverallQual'] = st.slider("Overall Quality (1=Poor, 10=Excellent)", 1, 10, 6)
            row['GrLivArea'] = st.number_input("Above Ground Living Area (sq ft)", 300, 6000, 1500)
            row['TotalBsmtSF'] = st.number_input("Total Basement Area (sq ft)", 0, 3000, 800)
            row['1stFlrSF'] = st.number_input("1st Floor Area (sq ft)", 300, 4000, 1200)
            row['2ndFlrSF'] = st.number_input("2nd Floor Area (sq ft)", 0, 3000, 0)
            row['LotArea'] = st.number_input("Lot Area (sq ft)", 1000, 50000, 9000)
        with col2:
            row['FullBath'] = st.slider("Full Bathrooms", 0, 4, 2)
            row['TotRmsAbvGrd'] = st.slider("Total Rooms Above Ground", 2, 14, 6)
            row['Fireplaces'] = st.slider("Fireplaces", 0, 3, 1)
            row['GarageCars'] = st.slider("Garage Capacity (cars)", 0, 4, 2)
            row['GarageArea'] = st.number_input("Garage Area (sq ft)", 0, 1500, 400)
            row['YearBuilt'] = st.slider("Year Built", 1870, 2025, 2000)
            row['YearRemodAdd'] = st.slider("Year Remodeled", 1870, 2025, 2005)

    st.markdown("<div style='margin-top:1.1rem'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        eyebrow("Location & condition")
        cat_cols_ui = st.columns(len(KEY_CATEGORICAL)) if KEY_CATEGORICAL else []
        for col, feature in zip(cat_cols_ui, KEY_CATEGORICAL):
            with col:
                options = category_options.get(feature, ["None"])
                default_idx = options.index(row[feature]) if row[feature] in options else 0
                row[feature] = st.selectbox(feature, options, index=default_idx)

        st.markdown("<div style='margin-top:0.5rem'></div>", unsafe_allow_html=True)
        predict_clicked = st.button("⚡ Predict Price", use_container_width=True)

    if predict_clicked:
        row = add_engineered_features(row)
        input_df = row_to_df(row)

        pred_log = active_model.predict(input_df)[0]
        predicted_price = float(np.expm1(pred_log))
        premium_prob = float(logreg_model.predict_proba(input_df)[0][1])
        tier = "Premium" if premium_prob >= 0.5 else "Standard"

        render_popup(
            "✨ Prediction Ready" if tier == "Standard" else "🏆 Premium Home Detected",
            f"<b style='color:{accent}'>{selected_model_name}</b> estimates this home at "
            f"<b>${predicted_price:,.0f}</b>, with a {premium_prob*100:.1f}% chance it's a "
            f"premium (above-median) property.",
            accent if tier == "Standard" else PALETTE["high"],
            celebrate=(tier == "Premium"),
        )

        blueprint_divider()

        res_col1, res_col2 = st.columns([1.2, 1])
        with res_col1:
            with st.container(border=True):
                eyebrow("Price estimate")
                render_price_counter(predicted_price, accent)
                render_range_bar(predicted_price * 0.9, predicted_price, predicted_price * 1.1, accent)
                st.caption("Typical estimate range shown above (±10%).")

        with res_col2:
            with st.container(border=True):
                eyebrow("Premium home likelihood")
                render_premium_gauge(premium_prob * 100, PALETTE["high"] if tier == "Premium" else PALETTE["low"], f"{tier} tier")
                st.markdown(
                    f'<div style="text-align:center;"><span class="tier-badge tier-{"premium" if tier=="Premium" else "standard"}">● {tier} Home</span></div>',
                    unsafe_allow_html=True,
                )
                st.caption(f"Above median (${MEDIAN_PRICE:,.0f}) per Logistic Regression")

        blueprint_divider()
        eyebrow("Explainability")
        st.subheader("What's driving this estimate?")

        with st.container(border=True):
            contributions, _ = explain_prediction(active_model, input_df, is_regression=True, baseline=baseline_row)
            render_contribution_chart(contributions, accent)
            st.caption(
                "Each feature's training-set median (or most common category) is swapped in one at "
                "a time and the model is re-run; the resulting change in predicted price is that "
                "feature's contribution. Warm bars raise the estimate, cool bars lower it."
            )

# ------------------------------------------------------------------
# Model Comparison page
# ------------------------------------------------------------------
elif page == "Model Comparison":
    render_hero(
        "Model Comparison",
        "Linear Regression, Decision Tree, and Random Forest predicting price, plus Logistic "
        "Regression classifying premium vs. standard homes — all on the same held-out test set."
    )

    eyebrow("Price regressors — test set metrics")
    cols = st.columns(3)
    for col, name in zip(cols, REG_MODEL_FILES.keys()):
        with col:
            with st.container(border=True):
                st.markdown(
                    f'<div style="font-family:\'Fraunces\',serif; font-weight:600; color:{MODEL_ACCENTS[name]}; font-size:0.98rem;">{name}</div>',
                    unsafe_allow_html=True,
                )
                m = REG_METRICS[name]
                st.metric("R² Score", f"{m['r2']:.3f}")
                st.metric("RMSE", f"${m['rmse']:,.0f}")
                st.caption(f"MAE ${m['mae']:,.0f}")

    blueprint_divider()

    col_a, col_b = st.columns(2)
    with col_a:
        with st.container(border=True):
            eyebrow("Actual vs. predicted price")
            fig = go.Figure()
            for name in REG_MODEL_FILES.keys():
                sd = SCATTER_DATA[name]
                fig.add_trace(go.Scatter(
                    x=sd["actual"], y=sd["predicted"], mode="markers", name=name,
                    marker=dict(color=MODEL_ACCENTS[name], size=6, opacity=0.55)
                ))
            lo, hi = min(SCATTER_DATA["Linear Regression"]["actual"]), max(SCATTER_DATA["Linear Regression"]["actual"])
            fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                                      line=dict(color="rgba(255,255,255,0.3)", dash="dash"), showlegend=False))
            fig.update_layout(
                height=380, margin=dict(l=10, r=10, t=20, b=10),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color=PALETTE["text"], family="Inter"),
                legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
                xaxis=dict(title="Actual Price", gridcolor="rgba(255,255,255,0.08)"),
                yaxis=dict(title="Predicted Price", gridcolor="rgba(255,255,255,0.08)"),
            )
            st.plotly_chart(fig, use_container_width=True)

    with col_b:
        with st.container(border=True):
            eyebrow("RMSE comparison")
            fig2 = go.Figure(go.Bar(
                x=list(REG_MODEL_FILES.keys()),
                y=[REG_METRICS[n]["rmse"] for n in REG_MODEL_FILES.keys()],
                marker_color=[MODEL_ACCENTS[n] for n in REG_MODEL_FILES.keys()]
            ))
            fig2.update_layout(
                height=380, margin=dict(l=10, r=10, t=20, b=10),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color=PALETTE["text"], family="Inter"),
                yaxis=dict(title="RMSE ($, lower is better)", gridcolor="rgba(255,255,255,0.08)"),
            )
            st.plotly_chart(fig2, use_container_width=True)

    blueprint_divider()

    eyebrow("Bonus classifier — Logistic Regression (premium vs. standard home)")
    col_c, col_d = st.columns([1, 1.4])
    with col_c:
        with st.container(border=True):
            m = CLS_METRICS
            st.metric("Accuracy", f"{m['accuracy']:.3f}")
            st.metric("ROC-AUC", f"{m['roc_auc']:.3f}")
            st.caption(f"Precision {m['precision']:.2f} · Recall {m['recall']:.2f} · F1 {m['f1']:.2f}")
    with col_d:
        with st.container(border=True):
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=CLS_ROC["fpr"], y=CLS_ROC["tpr"], mode="lines",
                                       line=dict(color=MODEL_ACCENTS["Logistic Regression"], width=2.5),
                                       name=f"AUC={m['roc_auc']:.3f}"))
            fig3.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                       line=dict(color="rgba(255,255,255,0.25)", dash="dash"), showlegend=False))
            fig3.update_layout(
                height=260, margin=dict(l=10, r=10, t=20, b=10),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color=PALETTE["text"], family="Inter"),
                xaxis=dict(title="False Positive Rate", gridcolor="rgba(255,255,255,0.08)"),
                yaxis=dict(title="True Positive Rate", gridcolor="rgba(255,255,255,0.08)"),
                legend=dict(bgcolor="rgba(0,0,0,0)"),
            )
            st.plotly_chart(fig3, use_container_width=True)

    blueprint_divider()

    with st.container(border=True):
        eyebrow("Feature importance (permutation-based, raw columns)")
        st.write("Pick a model to see which raw features it relies on most:")
        fi_model = st.selectbox("Model", list(MODEL_ACCENTS.keys()), label_visibility="collapsed")
        fi = FEATURE_IMPORTANCE[fi_model]
        sorted_items = sorted(fi.items(), key=lambda kv: kv[1])[-12:]
        fig4 = go.Figure(go.Bar(
            x=[v for _, v in sorted_items], y=[k for k, _ in sorted_items],
            orientation="h", marker_color=MODEL_ACCENTS[fi_model]
        ))
        fig4.update_layout(
            height=380, margin=dict(l=10, r=10, t=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color=PALETTE["text"], family="Inter"),
            xaxis=dict(title="Permutation importance", gridcolor="rgba(255,255,255,0.08)"),
        )
        st.plotly_chart(fig4, use_container_width=True)
        if fi_model == "Linear Regression":
            st.caption(
                "Note: unregularized Linear Regression can give outsized importance to rare features "
                "(e.g. PoolArea) because a handful of extreme values swing its coefficients disproportionately. "
                "Worth keeping in mind when reading this particular chart."
            )

# ------------------------------------------------------------------
# About page
# ------------------------------------------------------------------
elif page == "About":
    render_hero("About This Project", "The data, methodology, and limitations behind this predictor.")

    with st.container(border=True):
        eyebrow("What this is")
        st.markdown("""
        Three models that estimate a house's sale price from its size, quality, and location,
        plus a fourth model — Logistic Regression — that answers a related but different
        question: does this look like a premium (above-median) home?
        """)

    blueprint_divider()

    col_a, col_b = st.columns(2)
    with col_a:
        with st.container(border=True):
            eyebrow("Data")
            st.markdown("""
            - Ames Housing Dataset (Kaggle: House Prices - Advanced Regression Techniques)
            - 1,460 house records, 80+ raw features covering size, quality, location, condition
            """)
    with col_b:
        with st.container(border=True):
            eyebrow("How it was built")
            st.markdown("""
            - Missing values handled by meaning (e.g. "no garage" vs. genuinely missing)
            - Engineered features: total square footage, house age, years since remodel,
              total bathrooms, has-pool/garage/basement/fireplace flags
            - Target (SalePrice) log-transformed to correct right-skew
            - **Linear Regression, Decision Tree, and Random Forest** compared as price
              regressors; **Logistic Regression** trained on a derived above/below-median label
            - Feature importance via permutation importance on raw columns (works the same
              way across all 4 models, no SHAP/XGBoost install required)
            - Explanations generated with a dependency-free, leave-one-out-from-baseline method
            """)

    blueprint_divider()

    with st.container(border=True):
        eyebrow("Limitations worth knowing")
        st.markdown("""
        - Trained on homes sold in Ames, Iowa (2006-2010) — prices won't transfer directly
          to other cities or time periods without retraining
        - Doesn't account for current market conditions, interest rates, or recent
          renovations not reflected in the training data
        - Linear Regression is included as a genuine contender here (it happens to have the
          best test R² of the three), not just a baseline — but it can be sensitive to rare,
          extreme-valued features
        """)
        st.markdown("---")
        st.caption(
            "This is a learning project, not a valuation tool. It shouldn't replace advice "
            "from a licensed real estate professional or appraiser."
        )

    st.markdown("<div style='margin-top:1rem'></div>", unsafe_allow_html=True)
    st.caption("Built with scikit-learn, Plotly, and Streamlit.")