"""
style.py — the "Neural Pulse" look of the BrainView app (only appearance; no AI here).

Why a separate file: app.py stays about the AI pipeline, and all colours/effects live in one place.
How it works: Streamlit lets us add our own CSS (the web language for colours and layout) with
st.markdown(..., unsafe_allow_html=True). The basic colours come from .streamlit/config.toml;
this file adds what the theme file cannot do: glow, gradients, the moving EEG line and card styles.

Cards: a box made with st.container(key="card_...") gets the CSS class "st-key-card_...", so every
container whose key starts with "card_" is styled as a glowing card, and "winner_..." as the green winner card.
"""
import streamlit as st

# The palette (same values as .streamlit/config.toml, repeated here for the CSS effects)
CYAN, VIOLET, GREEN = "#00E5FF", "#8B5CF6", "#22E39A"
BG, CARD, TEXT, MUTED = "#070B18", "#111833", "#E6EAF5", "#8A93B2"

_CSS = f"""
<style>
/* ---------- page background: a faint glow in two corners, like light behind the brain ---------- */
[data-testid="stAppViewContainer"] {{
  background:
    radial-gradient(1200px 600px at 100% -10%, rgba(139,92,246,0.14), transparent 60%),
    radial-gradient(900px 500px at -10% 110%, rgba(0,229,255,0.10), transparent 60%),
    {BG};
}}
[data-testid="stHeader"] {{ background: transparent; }}

/* ---------- sidebar: thin glowing line on its right edge ---------- */
[data-testid="stSidebar"] {{ border-right: 1px solid rgba(0,229,255,0.25); box-shadow: 4px 0 24px rgba(0,229,255,0.06); }}

/* ---------- hero banner at the top of each page ---------- */
.bv-hero {{
  position: relative; overflow: hidden;
  padding: 1.6rem 1.8rem 1.2rem; margin-bottom: 1.2rem; border-radius: 18px;
  background: linear-gradient(120deg, rgba(0,229,255,0.16), rgba(139,92,246,0.22));
  border: 1px solid rgba(0,229,255,0.35);
  box-shadow: 0 0 40px rgba(0,229,255,0.12), inset 0 0 60px rgba(139,92,246,0.10);
}}
.bv-hero h1 {{
  margin: 0; padding: 0; font-size: clamp(2rem, 5vw, 3.2rem); font-weight: 800; letter-spacing: 0.5px;
  background: linear-gradient(90deg, {CYAN}, {VIOLET}); -webkit-background-clip: text; background-clip: text; color: transparent;
}}
.bv-hero .bv-brain {{ display: inline-block; animation: bv-pulse 2.4s ease-in-out infinite; -webkit-text-fill-color: initial; }}
.bv-hero .bv-tag {{ color: {TEXT}; font-size: clamp(0.95rem, 2vw, 1.15rem); margin-top: 0.3rem; opacity: 0.92; }}
.bv-hero .bv-sub {{ color: {MUTED}; font-size: 0.85rem; margin-top: 0.2rem; }}

/* the brain emoji "beats" like a signal */
@keyframes bv-pulse {{
  0%, 100% {{ transform: scale(1);    filter: drop-shadow(0 0 4px rgba(0,229,255,0.4)); }}
  50%      {{ transform: scale(1.12); filter: drop-shadow(0 0 14px rgba(0,229,255,0.9)); }}
}}

/* the moving EEG line: an SVG wave twice as wide as the banner that slides left forever */
.bv-eeg {{ width: 100%; height: 46px; margin-top: 0.6rem; overflow: hidden; }}
.bv-eeg svg {{ width: 200%; height: 46px; animation: bv-scroll 6s linear infinite; }}
.bv-eeg path {{ fill: none; stroke: {CYAN}; stroke-width: 2; filter: drop-shadow(0 0 4px {CYAN}); }}
@keyframes bv-scroll {{ from {{ transform: translateX(0); }} to {{ transform: translateX(-50%); }} }}

/* ---------- section headings: gradient text with a glowing number badge ---------- */
.bv-section {{ display: flex; align-items: center; gap: 0.7rem; margin: 2rem 0 0.8rem; }}
.bv-section .bv-num {{
  flex: 0 0 auto; width: 2.2rem; height: 2.2rem; border-radius: 50%;
  display: flex; align-items: center; justify-content: center; font-weight: 800; color: {BG};
  background: radial-gradient(circle at 35% 35%, #8ff4ff, {CYAN});
  box-shadow: 0 0 14px rgba(0,229,255,0.7);
}}
.bv-section .bv-title {{ font-size: clamp(1.3rem, 3vw, 1.8rem); font-weight: 700; color: {TEXT}; }}
.bv-section .bv-line {{ flex: 1 1 auto; height: 1px; background: linear-gradient(90deg, rgba(0,229,255,0.6), transparent); }}

/* ---------- glowing cards (containers with key "card_...") ---------- */
[class*="st-key-card_"] {{
  background: {CARD}; border: 1px solid rgba(0,229,255,0.22); border-radius: 16px; padding: 0.9rem;
  box-shadow: 0 0 18px rgba(0,229,255,0.07);
  transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
}}
[class*="st-key-card_"]:hover {{ transform: translateY(-3px); border-color: rgba(0,229,255,0.6); box-shadow: 0 0 28px rgba(0,229,255,0.25); }}

/* the winner card (key "winner_..."): green glow that slowly breathes */
[class*="st-key-winner_"] {{
  background: linear-gradient(160deg, rgba(34,227,154,0.10), {CARD} 55%);
  border: 1.5px solid {GREEN}; border-radius: 16px; padding: 0.9rem;
  animation: bv-breathe 3s ease-in-out infinite;
}}
@keyframes bv-breathe {{
  0%, 100% {{ box-shadow: 0 0 12px rgba(34,227,154,0.25); }}
  50%      {{ box-shadow: 0 0 30px rgba(34,227,154,0.55); }}
}}
.bv-badge {{
  display: inline-block; padding: 0.15rem 0.6rem; border-radius: 999px; font-size: 0.75rem; font-weight: 700;
  color: {BG}; background: {GREEN}; box-shadow: 0 0 10px rgba(34,227,154,0.6); margin-left: 0.4rem;
}}

/* ---------- big score numbers (st.metric): neon cyan with a soft glow ---------- */
[data-testid="stMetric"] {{
  background: rgba(7,11,24,0.55); border: 1px solid rgba(0,229,255,0.18); border-radius: 14px; padding: 0.7rem 0.9rem;
}}
[data-testid="stMetricValue"] {{
  color: {CYAN}; font-weight: 800; font-size: clamp(1.4rem, 3.2vw, 2.3rem); text-shadow: 0 0 14px rgba(0,229,255,0.55);
}}
[data-testid="stMetricLabel"] {{ color: {MUTED}; }}

/* ---------- score bars: one glowing bar per method, filled to its brain similarity ---------- */
.bv-bars {{ margin: 1rem 0 1.1rem; }}
.bv-bar-row {{ display: grid; grid-template-columns: minmax(7rem, 11rem) 1fr 3.2rem; align-items: center; gap: 0.7rem; margin: 0.45rem 0; }}
.bv-bar-name {{ color: {TEXT}; font-size: 0.92rem; }}
.bv-bar-track {{ height: 12px; border-radius: 999px; background: rgba(255,255,255,0.06); overflow: hidden; }}
.bv-bar-fill {{
  height: 100%; border-radius: 999px; background: linear-gradient(90deg, {VIOLET}, {CYAN});
  box-shadow: 0 0 10px rgba(0,229,255,0.6); animation: bv-grow 1.1s ease-out;
}}
.bv-bar-row.win .bv-bar-fill {{ background: linear-gradient(90deg, #12b981, {GREEN}); box-shadow: 0 0 12px rgba(34,227,154,0.8); }}
.bv-bar-row.win .bv-bar-name, .bv-bar-row.win .bv-bar-pct {{ color: {GREEN}; font-weight: 700; }}
.bv-bar-pct {{ color: {CYAN}; font-weight: 700; text-align: right; }}
@keyframes bv-grow {{ from {{ width: 0; }} }}

/* ---------- pictures: rounded corners and a soft frame ---------- */
[data-testid="stImage"] img {{ border-radius: 12px; border: 1px solid rgba(0,229,255,0.18); }}

/* ---------- small screens (phones): tighter padding, columns stack (Streamlit does that itself) ---------- */
@media (max-width: 640px) {{
  .bv-hero {{ padding: 1.1rem 1rem 0.9rem; }}
  .bv-eeg, .bv-eeg svg {{ height: 34px; }}
}}

/* people who switch off animations in their system settings get a calm page */
@media (prefers-reduced-motion: reduce) {{
  .bv-hero .bv-brain, .bv-eeg svg, [class*="st-key-winner_"], .bv-bar-fill {{ animation: none; }}
}}
</style>
"""


def _eeg_path(width: int = 1200, height: int = 46, period: int = 300) -> str:
    """An SVG path that looks like an EEG trace: flat, a small dip, a sharp spike, a slow wave, flat again.
    The same beat repeats, so when the line slides by exactly half its width the loop is seamless."""
    mid = height / 2
    beat = [(0, 0), (60, 0), (75, 4), (90, -3), (105, -18), (118, 16), (132, -6), (160, 6), (190, -4), (220, 0), (300, 0)]
    pts = []
    for start in range(0, 2 * width, period):  # 2 x width: the SVG is twice as wide as the banner
        pts += [(start + x, mid + y) for x, y in beat]
    return "M " + " L ".join(f"{x:.0f} {y:.1f}" for x, y in pts)


def apply():
    """Inject the CSS once at the top of every page."""
    st.markdown(_CSS, unsafe_allow_html=True)


def hero(title: str, tagline: str, sub: str = ""):
    """The big banner: gradient title, a pulsing brain, a tagline and a moving EEG line."""
    st.markdown(
        f"""<div class="bv-hero">
              <h1><span class="bv-brain">🧠</span> {title}</h1>
              <div class="bv-tag">{tagline}</div>
              {f'<div class="bv-sub">{sub}</div>' if sub else ''}
              <div class="bv-eeg"><svg viewBox="0 0 2400 46" preserveAspectRatio="none"><path d="{_eeg_path()}"/></svg></div>
            </div>""",
        unsafe_allow_html=True,
    )


def section(number, title: str):
    """A section heading with a glowing number badge (like a node in a neural network) and a fading line."""
    st.markdown(f'<div class="bv-section"><div class="bv-num">{number}</div>'
                f'<div class="bv-title">{title}</div><div class="bv-line"></div></div>', unsafe_allow_html=True)


def badge(text: str) -> str:
    """A small green pill, e.g. '✓ RECOMMENDED', to put inside markdown text."""
    return f'<span class="bv-badge">{text}</span>'


def score_bars(rows) -> str:
    """HTML for glowing horizontal bars, one per method: rows = [(name, percent, is_winner), ...].
    The bar is filled to the brain similarity (clipped to 0-100 %, because the score can be slightly below 0);
    the number next to it is the real, unclipped score. The bars grow in when the page loads."""
    html = ['<div class="bv-bars">']
    for name, pct, win in rows:
        width = max(0.0, min(100.0, pct))
        html.append(f'<div class="bv-bar-row{" win" if win else ""}"><div class="bv-bar-name">{"✓ " if win else ""}{name}</div>'
                    f'<div class="bv-bar-track"><div class="bv-bar-fill" style="width:{width:.0f}%"></div></div>'
                    f'<div class="bv-bar-pct">{pct:.0f}%</div></div>')
    html.append("</div>")
    return "".join(html)


# Line colours for the plots (bright, so they glow on the dark background)
LINE_ORIGINAL, LINE_RECOMMENDED, LINE_OTHER_1, LINE_OTHER_2 = "#E6EAF5", CYAN, VIOLET, GREEN


def dark_plots():
    """Make every matplotlib figure match the app: dark card background, soft-white text, faint grid.
    Called once; rcParams are matplotlib's global defaults, so the plotting code itself stays unchanged."""
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.facecolor": CARD, "axes.facecolor": CARD, "savefig.facecolor": CARD,
        "axes.edgecolor": "#3A4670", "axes.labelcolor": TEXT, "axes.titlecolor": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
        "legend.labelcolor": TEXT, "axes.grid": True, "grid.color": "#FFFFFF", "grid.alpha": 0.06,
    })
