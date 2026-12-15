"""Design tokens for the MolForge Streamlit workbench."""
from __future__ import annotations

import base64
from pathlib import Path

TEAL = "#0D8A82"
NAVY = "#16304a"
MUTED = "#5b7080"
BG = "#f4f7fa"
PANEL = "#ffffff"
PANEL2 = "#eef4f7"
LINE = "#d3dee6"
GOOD = "#1a7a5c"
WARN = "#c4842a"
BAD = "#c44a52"

ACCENT = TEAL
PRIMARY_TEXT = NAVY
SECONDARY_TEXT = MUTED
SURFACE_BG = PANEL
SURFACE_BG_ALT = PANEL2
SURFACE_BORDER = LINE
STATUS_GOOD = GOOD
STATUS_WARN = WARN
STATUS_BAD = BAD

BRAND_PRODUCT = "MolForge"
BRAND_TAGLINE = "Cheminformatics, without the coding"
BRAND_CREDIT = "Open-source cheminformatics workbench (MIT License)"


def tokens_as_dict() -> dict[str, str]:
    return {
        "TEAL": TEAL, "NAVY": NAVY, "MUTED": MUTED,
        "BG": BG, "PANEL": PANEL, "PANEL2": PANEL2, "LINE": LINE,
        "GOOD": GOOD, "WARN": WARN, "BAD": BAD,
    }


def _watermark_rule() -> str:
    """Embed the faint transparent logo without requiring static-file serving."""
    path = Path(__file__).resolve().parents[1] / "assets" / "molforge_watermark.png"
    if not path.is_file():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"""
    .stApp {{
        background-image: url("data:image/png;base64,{encoded}");
        background-repeat: no-repeat;
        background-position: calc(50% + 7rem) center;
        background-size: min(54rem, 68vw) auto;
        background-attachment: fixed;
    }}
    """


CSS = f"""<style>
    .stApp {{ background: {BG}; color: {NAVY}; }}
    [data-testid="stMainBlockContainer"] {{
        padding-top: 3.25rem; padding-bottom: 2.5rem; max-width: 1400px;
    }}
    section[data-testid="stSidebar"] {{ background: {PANEL}; border-right: 1px solid {LINE}; }}
    [data-testid="stSidebarHeader"] img {{ height: 2.75rem; max-width: 100%; }}

    /* Page title bar */
    .cmd-topbar {{
        display: flex; flex-wrap: wrap; align-items: flex-end;
        justify-content: space-between; gap: 6px 24px;
        padding-bottom: .85rem; margin-bottom: 1.25rem; border-bottom: 1px solid {LINE};
    }}
    .cmd-title {{ font-size: 1.5rem; font-weight: 700; line-height: 1.2; color: {NAVY};
        letter-spacing: -.01em; }}
    .cmd-note {{ margin-top: .2rem; font-size: .9rem; color: {MUTED}; }}
    .cmd-tagline {{ font-size: .7rem; font-weight: 600; color: {MUTED};
        text-transform: uppercase; letter-spacing: .09em; white-space: nowrap; }}

    /* Cards: st.container(border=True, key="card_...") */
    [class*="st-key-card_"] {{ background: {PANEL}; border-color: {LINE}; border-radius: 14px; }}
    /* Streamlit pulls the next element up by 1rem after a markdown block (it
       expects a trailing paragraph margin), so custom blocks carry their own. */
    .cmd-card-title {{ display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 10px;
        margin-bottom: .5rem; font-size: .98rem; font-weight: 650; color: {NAVY}; }}
    .cmd-card-title span {{ font-size: .8rem; font-weight: 400; color: {MUTED}; }}
    .cmd-section {{ display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 10px;
        margin: .6rem 0 .9rem; font-size: 1.05rem; font-weight: 700; color: {NAVY}; }}
    .cmd-section span {{ font-size: .82rem; font-weight: 400; color: {MUTED}; }}
    .cmd-side-label {{ margin: .4rem 0 .5rem; font-size: .7rem; font-weight: 650;
        color: {MUTED}; text-transform: uppercase; letter-spacing: .09em; }}
    .cmd-muted {{ margin: 0 0 1rem; color: {MUTED}; font-size: .88rem; }}

    /* Stat row */
    .cmd-stats {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 12px; margin-bottom: 1rem; }}
    .cmd-stat {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 12px;
        padding: 12px 16px; }}
    .cmd-stat .v {{ font-size: 1.55rem; font-weight: 700; line-height: 1.2; color: {NAVY}; }}
    .cmd-stat .l {{ margin-top: 2px; font-size: .7rem; font-weight: 600; color: {MUTED};
        text-transform: uppercase; letter-spacing: .06em; }}

    /* Compound properties */
    .cmd-props {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
        gap: 10px; margin-bottom: 1rem; }}
    .cmd-prop {{ background: {PANEL2}; border: 1px solid {LINE}; border-radius: 10px;
        padding: 9px 11px; }}
    .cmd-prop .k {{ font-size: .7rem; color: {MUTED}; text-transform: uppercase;
        letter-spacing: .05em; }}
    .cmd-prop .x {{ font-size: .95rem; font-weight: 650; color: {NAVY}; word-break: break-word; }}

    /* Structures */
    .cmd-mol {{ display: flex; justify-content: center; }}
    .cmd-mol img, .cmd-mol-card img {{ max-width: 100%; height: auto; }}
    .cmd-smiles {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
        margin-bottom: 1rem; font-size: .76rem; color: {MUTED}; word-break: break-all; }}
    .cmd-mol-card {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 10px;
        padding: 8px; margin-bottom: 1rem; text-align: center; }}
    .cmd-mol-card .n {{ margin-top: 4px; font-size: .76rem; font-weight: 650; color: {NAVY};
        word-break: break-word; }}

    /* Status chips */
    .cmd-chips {{ margin-bottom: .6rem; }}
    .cmd-chip {{ display: inline-block; padding: 3px 10px; border-radius: 99px;
        font-size: .78rem; font-weight: 600; margin: 0 6px 6px 0; }}
    .cmd-chip.ok {{ background: #d8f3ee; color: {GOOD}; }}
    .cmd-chip.warn {{ background: #f8ead0; color: #8a5a12; }}
    .cmd-chip.bad {{ background: #f8dcdf; color: #9b2c35; }}

    /* Floating calculation timer: out of flow, so it cannot cover results after
       the run because the app removes it as soon as the run finishes. */
    .st-key-run_clock {{ position: fixed; right: 1rem; bottom: 1rem;
        z-index: 100002; width: max-content; }}
    .cmd-run-clock {{ display: flex; align-items: center; gap: 12px; padding: 11px 16px;
        background: rgba(255,255,255,.97); border: 1px solid {TEAL}; border-radius: 14px;
        box-shadow: 0 8px 30px rgba(22,48,74,.18); }}
    .cmd-clock-label {{ margin-bottom: 2px; color: {MUTED}; font-size: .68rem;
        font-weight: 650; letter-spacing: .06em; text-transform: uppercase; }}
    .cmd-clock-digits {{ display: flex; align-items: baseline; color: {NAVY};
        font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
        font-size: 1.65rem; font-weight: 700; font-variant-numeric: tabular-nums;
        line-height: 1.1; letter-spacing: .04em; }}
    .cmd-flask {{ width: 42px; height: 42px; overflow: visible; }}
    .cmd-flask-glass {{ fill: none; stroke: {NAVY}; stroke-width: 2.2;
        stroke-linecap: round; stroke-linejoin: round; }}
    .cmd-flask-liquid {{ fill: #bce8e2; stroke: {TEAL}; stroke-width: 1.2; }}
    .cmd-bubble {{ fill: {TEAL}; animation: cmd-bubble-rise 2.1s ease-in infinite; }}
    .cmd-bubble-two {{ animation-delay: .65s; }}
    .cmd-bubble-three {{ animation-delay: 1.25s; }}
    @keyframes cmd-bubble-rise {{
        0% {{ transform: translateY(5px); opacity: 0; }}
        25% {{ opacity: .9; }}
        100% {{ transform: translateY(-17px); opacity: 0; }}
    }}
    @property --mf-tick {{ syntax: "<integer>"; initial-value: 0; inherits: true; }}
    .cmd-clock-unit {{ --mf-tick: 0; }}
    .cmd-clock-unit::after {{ counter-reset: mf-tick var(--mf-tick);
        content: counter(mf-tick, decimal-leading-zero); }}
    .cmd-clock-seconds {{ animation: mf-seconds 60s steps(60, end) infinite; }}
    .cmd-clock-minutes {{ animation: mf-minutes 3600s steps(60, end) infinite; }}
    .cmd-clock-hours {{ animation: mf-hours 360000s steps(100, end) infinite; }}
    @keyframes mf-seconds {{ from {{ --mf-tick: 0; }} to {{ --mf-tick: 59; }} }}
    @keyframes mf-minutes {{ from {{ --mf-tick: 0; }} to {{ --mf-tick: 59; }} }}
    @keyframes mf-hours {{ from {{ --mf-tick: 0; }} to {{ --mf-tick: 99; }} }}
    @media (prefers-reduced-motion: reduce) {{
        .cmd-bubble {{ animation: none; opacity: .45; }}
    }}

    /* Footer: one quiet line at the end of the page */
    .cmd-footer {{ margin-top: 2rem; padding-top: .9rem; border-top: 1px solid {LINE};
        font-size: .75rem; color: {MUTED}; text-align: center; }}
    .cmd-footer b {{ color: {NAVY}; }}
    .cmd-footer a {{ color: {TEAL}; text-decoration: none; }}
    .cmd-footer a:hover {{ text-decoration: underline; }}
    a, .stMarkdown a {{ color: {TEAL}; }}
    @media (max-width: 900px) {{
        .cmd-stats {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
        .cmd-run-clock {{ padding: 8px 11px; }}
        .cmd-clock-digits {{ font-size: 1.35rem; }}
        .cmd-flask {{ width: 34px; height: 34px; }}
    }}
    {_watermark_rule()}
</style>
"""
