"""
Generate a Nature/Cell/Briefings-in-Bioinformatics editorial Graphical Abstract
as pure vector SVG, compiled via headless Chromium/Edge to vector PDF, vector EPS,
300-DPI PNG, 300-DPI JPEG, and 600-DPI LZW TIFF.

Design principles (Cell Press / Nature Methods / OUP BiB):
  - Pure white canvas, zero dark slide header bar, zero "Graphical Abstract" banner
  - Seamless 3-act left-to-right visual story connected by organic gradient ribbons
  - 2.5D translucent nucleated cells, biological perturbation icons (CRISPR, drug,
    cytokine), tilted vs. level physical balance scales, isometric equal-budget
    calibration gate, layered paired U-statistic cards, optical debiasing lens,
    4 circular modality medallions, verified fair leaderboard, and 2 high-legibility
    real-data proofs from frozen JSONs (8-Screen Bias dumbbell + Retention & Manski).
"""

import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent
DATA_DIR = HERE / "frozen_results"
FIG_DIR = BUNDLE / "paper_source" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load real frozen benchmark JSON data (zero fabricated numbers)
# ---------------------------------------------------------------------------
trackab = json.loads((DATA_DIR / "tcbb_trackab.json").read_text(encoding="utf-8"))
manski = json.loads((DATA_DIR / "reb6_manski_summary.json").read_text(encoding="utf-8"))

ta = trackab["track_a_factorial_ols_k100"]
tb = trackab["track_b_factorial"]

SCREENS = [
    ("K562",   ta["k562"]["delta_alloc_cross_pp"]),
    ("RPE1",   ta["rpe1"]["delta_alloc_cross_pp"]),
    ("HepG2",  ta["hepg2"]["delta_alloc_cross_pp"]),
    ("Jurkat", ta["jurkat"]["delta_alloc_cross_pp"]),
    ("OP3",    tb["OP3_PBMC"]["delta_alloc_cross_pp"]),
    ("Sriv20", tb["Srivatsan20_MCF7"]["delta_alloc_cross_pp"]),
    ("Norm19", tb["Norman19_CRISPRa"]["delta_alloc_cross_pp"]),
    ("Fran21", tb["Frangieh21_Melanoma"]["delta_alloc_cross_pp"]),
]

K562_RET = [
    manski["k562"]["matched_budget"][f"b{b}"]["retention_frac_M_test"] for b in (4, 16, 48)
]
K562_MANSKI = []
for _b in (4, 16, 48):
    _fc = manski["k562"]["matched_budget"][f"b{_b}"]["ref_plugin_ipw_manski"]["focus_contrasts"][
        "CrossLine_Mean_minus_STATE_Official"
    ]
    _lo, _hi = _fc["uncond_M_test"]["worst_case_bounds"]
    K562_MANSKI.append((_b, _fc["obs_diff"], _lo, _hi))

# ---------------------------------------------------------------------------
# 2. Refined Nature/Cell/BiB editorial palette
# ---------------------------------------------------------------------------
C_TEAL       = "#1E7F74"
C_TEAL_LT    = "#4FB3A6"
C_TEAL_PALE  = "#E6F5F3"
C_CORAL      = "#D46252"
C_CORAL_LT   = "#EE9A8D"
C_CORAL_PALE = "#FCEEEB"
C_BLUE       = "#3E6FA0"
C_BLUE_LT    = "#7FA9D2"
C_BLUE_PALE  = "#EBF2F9"
C_AMBER      = "#D49642"
C_AMBER_LT   = "#EBC282"
C_PLUM       = "#7362A3"
C_PLUM_LT    = "#A799CC"
C_INK        = "#1E293B"
C_SLATE      = "#475569"
C_MUTED      = "#64748B"
C_LINE       = "#CBD5E1"
C_GRID       = "#E2E8F0"

W, H = 1600, 740


def svg_cell(cx, cy, r, tone="blue", opacity=0.92):
    """Render a BioRender-grade 2.5D translucent nucleated single cell."""
    grad = f"cell_{tone}"
    nuc = f"nuc_{tone}"
    stroke = {"blue": "#36628E", "coral": "#BD5243", "teal": "#196B62", "amber": "#B87E31"}[tone]
    nx, ny, nr = cx + r * 0.08, cy + r * 0.06, r * 0.42
    hx, hy, hr = cx - r * 0.30, cy - r * 0.30, r * 0.24
    return (
        f'<g opacity="{opacity:.2f}">'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="url(#{grad})" '
        f'stroke="{stroke}" stroke-width="1.15" stroke-opacity="0.65"/>'
        f'<circle cx="{nx:.1f}" cy="{ny:.1f}" r="{nr:.1f}" fill="url(#{nuc})" opacity="0.88"/>'
        f'<circle cx="{nx - nr*0.25:.1f}" cy="{ny - nr*0.25:.1f}" r="{nr*0.28:.1f}" fill="#FFFFFF" opacity="0.55"/>'
        f'<ellipse cx="{hx:.1f}" cy="{hy:.1f}" rx="{hr*1.25:.1f}" ry="{hr*0.75:.1f}" '
        f'transform="rotate(-32 {hx:.1f} {hy:.1f})" fill="#FFFFFF" opacity="0.62"/>'
        f'</g>'
    )


def svg_arc(cx, cy, r, frac, stroke_w, color):
    """Clockwise circular progress arc starting at 12 o'clock."""
    angle = min(0.999, max(0.01, frac)) * 2 * math.pi
    x0, y0 = cx, cy - r
    x1 = cx + r * math.sin(angle)
    y1 = cy - r * math.cos(angle)
    large = 1 if angle > math.pi else 0
    return (
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="none" '
        f'stroke="#E6ECF2" stroke-width="{stroke_w:.1f}"/>'
        f'<path d="M {x0:.2f} {y0:.2f} A {r:.2f} {r:.2f} 0 {large} 1 {x1:.2f} {y1:.2f}" '
        f'fill="none" stroke="{color}" stroke-width="{stroke_w:.1f}" stroke-linecap="round"/>'
    )


def build_svg() -> str:
    parts = []
    parts.append(f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
<defs>
  <style>
    text {{ font-family: Arial, Helvetica, "Segoe UI", sans-serif; }}
    .act-title {{ font-size: 18px; font-weight: 700; letter-spacing: -0.2px; }}
    .sub-lbl {{ font-size: 13px; font-weight: 700; }}
    .micro-lbl {{ font-size: 11.5px; font-weight: 600; }}
    .tick-lbl {{ font-size: 10.5px; font-weight: 600; fill: {C_SLATE}; }}
    .hero-brand {{ font-size: 24px; font-weight: 800; letter-spacing: 0.4px; }}
  </style>

  <!-- Soft drop shadows & luminous glows -->
  <filter id="cardShadow" x="-10%" y="-10%" width="125%" height="130%">
    <feDropShadow dx="0" dy="6" stdDeviation="10" flood-color="#0F172A" flood-opacity="0.075"/>
  </filter>
  <filter id="softShadow" x="-12%" y="-12%" width="128%" height="132%">
    <feDropShadow dx="0" dy="3" stdDeviation="5" flood-color="#0F172A" flood-opacity="0.08"/>
  </filter>
  <filter id="tealGlow" x="-20%" y="-20%" width="140%" height="140%">
    <feDropShadow dx="0" dy="8" stdDeviation="14" flood-color="{C_TEAL}" flood-opacity="0.16"/>
  </filter>
  <filter id="coralGlow" x="-25%" y="-25%" width="150%" height="150%">
    <feGaussianBlur stdDeviation="8" result="blur"/>
    <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
  </filter>

  <!-- Ambient zone halos -->
  <radialGradient id="haloLeft" cx="50%" cy="42%" r="55%">
    <stop offset="0%" stop-color="#FCE8E4" stop-opacity="0.65"/>
    <stop offset="62%" stop-color="#EDF4FA" stop-opacity="0.38"/>
    <stop offset="100%" stop-color="#FFFFFF" stop-opacity="0"/>
  </radialGradient>
  <radialGradient id="haloCenter" cx="50%" cy="46%" r="55%">
    <stop offset="0%" stop-color="#D5F1EC" stop-opacity="0.72"/>
    <stop offset="68%" stop-color="#EBF8F6" stop-opacity="0.32"/>
    <stop offset="100%" stop-color="#FFFFFF" stop-opacity="0"/>
  </radialGradient>
  <radialGradient id="haloRight" cx="50%" cy="44%" r="55%">
    <stop offset="0%" stop-color="#E4F0FA" stop-opacity="0.62"/>
    <stop offset="68%" stop-color="#EDF8F5" stop-opacity="0.30"/>
    <stop offset="100%" stop-color="#FFFFFF" stop-opacity="0"/>
  </radialGradient>

  <!-- 2.5D cell body & nucleus radial gradients -->
  <radialGradient id="cell_blue" cx="35%" cy="32%" r="68%">
    <stop offset="0%" stop-color="#E2EFFA"/>
    <stop offset="55%" stop-color="#8CB6DC"/>
    <stop offset="100%" stop-color="#4A7CAC"/>
  </radialGradient>
  <radialGradient id="nuc_blue" cx="35%" cy="35%" r="65%">
    <stop offset="0%" stop-color="#608FBE"/>
    <stop offset="100%" stop-color="#274E75"/>
  </radialGradient>

  <radialGradient id="cell_coral" cx="35%" cy="32%" r="68%">
    <stop offset="0%" stop-color="#FDE8E4"/>
    <stop offset="55%" stop-color="#EA9B8E"/>
    <stop offset="100%" stop-color="#C85B4B"/>
  </radialGradient>
  <radialGradient id="nuc_coral" cx="35%" cy="35%" r="65%">
    <stop offset="0%" stop-color="#D97262"/>
    <stop offset="100%" stop-color="#8C3327"/>
  </radialGradient>

  <radialGradient id="cell_teal" cx="35%" cy="32%" r="68%">
    <stop offset="0%" stop-color="#DCF5F1"/>
    <stop offset="55%" stop-color="#6AC0B4"/>
    <stop offset="100%" stop-color="#1E7F74"/>
  </radialGradient>
  <radialGradient id="nuc_teal" cx="35%" cy="35%" r="65%">
    <stop offset="0%" stop-color="#3A998D"/>
    <stop offset="100%" stop-color="#114F48"/>
  </radialGradient>

  <radialGradient id="cell_amber" cx="35%" cy="32%" r="68%">
    <stop offset="0%" stop-color="#FEF3DC"/>
    <stop offset="55%" stop-color="#E9BE78"/>
    <stop offset="100%" stop-color="#C58833"/>
  </radialGradient>
  <radialGradient id="nuc_amber" cx="35%" cy="35%" r="65%">
    <stop offset="0%" stop-color="#D19541"/>
    <stop offset="100%" stop-color="#85581A"/>
  </radialGradient>

  <!-- Variance halo gradients -->
  <radialGradient id="varHaloCoral" cx="50%" cy="50%" r="50%">
    <stop offset="0%" stop-color="{C_CORAL}" stop-opacity="0.28"/>
    <stop offset="65%" stop-color="{C_CORAL}" stop-opacity="0.11"/>
    <stop offset="100%" stop-color="{C_CORAL}" stop-opacity="0.01"/>
  </radialGradient>
  <radialGradient id="varHaloBlue" cx="50%" cy="50%" r="50%">
    <stop offset="0%" stop-color="{C_BLUE}" stop-opacity="0.22"/>
    <stop offset="70%" stop-color="{C_BLUE}" stop-opacity="0.08"/>
    <stop offset="100%" stop-color="{C_BLUE}" stop-opacity="0.0"/>
  </radialGradient>

  <!-- Engine glass & ribbons -->
  <linearGradient id="engineGlass" x1="0%" y1="0%" x2="0%" y2="100%">
    <stop offset="0%" stop-color="#FFFFFF" stop-opacity="0.98"/>
    <stop offset="55%" stop-color="#F4FBFA" stop-opacity="0.96"/>
    <stop offset="100%" stop-color="#EBF7F5" stop-opacity="0.98"/>
  </linearGradient>
  <linearGradient id="engineHeader" x1="0%" y1="0%" x2="100%" y2="0%">
    <stop offset="0%" stop-color="#186E65"/>
    <stop offset="55%" stop-color="#228B7F"/>
    <stop offset="100%" stop-color="#2E9D90"/>
  </linearGradient>
  <linearGradient id="tealBar" x1="0%" y1="0%" x2="0%" y2="100%">
    <stop offset="0%" stop-color="#3AA699"/>
    <stop offset="100%" stop-color="#1A756B"/>
  </linearGradient>
  <linearGradient id="ghostBar" x1="0%" y1="0%" x2="0%" y2="100%">
    <stop offset="0%" stop-color="#CBD5E1" stop-opacity="0.32"/>
    <stop offset="100%" stop-color="#94A3B8" stop-opacity="0.16"/>
  </linearGradient>
  <linearGradient id="ribbon1" x1="0%" y1="0%" x2="100%" y2="0%">
    <stop offset="0%" stop-color="{C_CORAL}" stop-opacity="0.18"/>
    <stop offset="50%" stop-color="{C_BLUE}" stop-opacity="0.16"/>
    <stop offset="100%" stop-color="{C_TEAL}" stop-opacity="0.28"/>
  </linearGradient>
  <linearGradient id="ribbon2" x1="0%" y1="0%" x2="100%" y2="0%">
    <stop offset="0%" stop-color="{C_TEAL}" stop-opacity="0.30"/>
    <stop offset="100%" stop-color="{C_BLUE}" stop-opacity="0.20"/>
  </linearGradient>
  <linearGradient id="lensGlass" x1="20%" y1="15%" x2="85%" y2="85%">
    <stop offset="0%" stop-color="#FFFFFF" stop-opacity="0.95"/>
    <stop offset="55%" stop-color="#D7F3EE" stop-opacity="0.88"/>
    <stop offset="100%" stop-color="#87CFC5" stop-opacity="0.72"/>
  </linearGradient>
  <linearGradient id="goldRibbon" x1="0%" y1="0%" x2="100%" y2="0%">
    <stop offset="0%" stop-color="#E4B052"/>
    <stop offset="100%" stop-color="#C88B2E"/>
  </linearGradient>
</defs>

<!-- Pure crisp white editorial canvas -->
<rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>

<!-- Organic atmospheric background washes (subtle, airy, Nature/Cell style) -->
<ellipse cx="265" cy="370" rx="265" ry="335" fill="url(#haloLeft)"/>
<ellipse cx="790" cy="370" rx="280" ry="350" fill="url(#haloCenter)"/>
<ellipse cx="1325" cy="370" rx="275" ry="340" fill="url(#haloRight)"/>

<!-- Sweeping curved narrative flow ribbons linking the 3 acts -->
<path d="M 445 270 C 495 270, 505 300, 548 300 L 548 390 C 505 390, 495 420, 445 420 Z" fill="url(#ribbon1)"/>
<path d="M 468 345 L 525 345" stroke="{C_TEAL}" stroke-width="3.2" stroke-linecap="round"/>
<polygon points="538,345 521,335 521,355" fill="{C_TEAL}"/>

<path d="M 1030 290 C 1072 290, 1082 268, 1122 268 L 1122 418 C 1082 418, 1072 396, 1030 396 Z" fill="url(#ribbon2)"/>
<path d="M 1044 345 L 1102 345" stroke="{C_TEAL}" stroke-width="3.2" stroke-linecap="round"/>
<polygon points="1115,345 1098,335 1098,355" fill="{C_TEAL}"/>
''')

    # =========================================================================
    # ACT 1 (LEFT, x=30..465): UNEQUAL PERTURBATION POOLS -> BIASED RANKING
    # =========================================================================
    parts.append(f'''
<!-- ACT 1 HEADER (clean editorial typography, NO box border!) -->
<text x="248" y="42" text-anchor="middle" class="act-title" fill="{C_CORAL}">Unequal Single-Cell Pools</text>
<line x1="150" y1="53" x2="346" y2="53" stroke="{C_CORAL_LT}" stroke-width="2.2" stroke-linecap="round"/>

<!-- Biological perturbation input icons row (CRISPR, Chemical Drug, Cytokine/Neuron) -->
<g transform="translate(88, 86)">
  <circle cx="0" cy="0" r="22" fill="#FFFFFF" stroke="{C_BLUE_LT}" stroke-width="1.5" filter="url(#softShadow)"/>
  <!-- Stylized DNA double helix + CRISPR scissor cut -->
  <path d="M -10 -10 C -3 -5, 3 -5, 10 -10 M -10 0 C -3 5, 3 5, 10 0 M -10 10 C -3 5, 3 5, 10 10"
        fill="none" stroke="{C_BLUE}" stroke-width="2.0" stroke-linecap="round"/>
  <path d="M -10 10 C -3 5, 3 5, 10 -10" fill="none" stroke="{C_TEAL}" stroke-width="1.6" stroke-dasharray="2.5 2"/>
  <circle cx="8" cy="-8" r="3" fill="{C_CORAL}"/>
  <text x="0" y="37" text-anchor="middle" class="tick-lbl">CRISPRi/a</text>
</g>

<g transform="translate(248, 86)">
  <circle cx="0" cy="0" r="22" fill="#FFFFFF" stroke="{C_AMBER_LT}" stroke-width="1.5" filter="url(#softShadow)"/>
  <!-- Clean chemical benzene/small molecule structure -->
  <polygon points="0,-11 10,-5.5 10,5.5 0,11 -10,5.5 -10,-5.5" fill="{C_AMBER}" fill-opacity="0.16"
           stroke="{C_AMBER}" stroke-width="2.0" stroke-linejoin="round"/>
  <circle cx="0" cy="0" r="4.5" fill="none" stroke="{C_AMBER}" stroke-width="1.3" stroke-dasharray="2 1.8"/>
  <line x1="10" y1="-5.5" x2="15" y2="-9" stroke="{C_AMBER}" stroke-width="1.8" stroke-linecap="round"/>
  <circle cx="15.5" cy="-9.5" r="2.2" fill="{C_CORAL}"/>
  <text x="0" y="37" text-anchor="middle" class="tick-lbl">Chemical</text>
</g>

<g transform="translate(408, 86)">
  <circle cx="0" cy="0" r="22" fill="#FFFFFF" stroke="{C_PLUM_LT}" stroke-width="1.5" filter="url(#softShadow)"/>
  <!-- Cytokine droplet / immune signaling icon -->
  <path d="M 0 -12 C 7 -3, 10 2, 10 6 A 10 10 0 0 1 -10 6 C -10 2, -7 -3, 0 -12 Z"
        fill="{C_PLUM}" fill-opacity="0.22" stroke="{C_PLUM}" stroke-width="1.9"/>
  <circle cx="-3" cy="5" r="2.4" fill="#FFFFFF" opacity="0.8"/>
  <text x="0" y="37" text-anchor="middle" class="tick-lbl">Cytokine / iPSC</text>
</g>

<!-- Gentle converging input dashes -->
<path d="M 108 118 Q 160 142 185 152" fill="none" stroke="{C_LINE}" stroke-width="1.6" stroke-dasharray="4 3"/>
<path d="M 248 128 L 248 148" fill="none" stroke="{C_LINE}" stroke-width="1.6" stroke-dasharray="4 3"/>
<path d="M 388 118 Q 345 142 325 152" fill="none" stroke="{C_LINE}" stroke-width="1.6" stroke-dasharray="4 3"/>

<!-- UNEQUAL CELL POOLS VISUAL (High n vs Low n) -->
<g id="unequal-pools">
  <!-- High n pool (left, dense, tight uncertainty ring) -->
  <circle cx="145" cy="258" r="76" fill="url(#varHaloBlue)" stroke="{C_BLUE_LT}" stroke-width="1.4" stroke-dasharray="5 4"/>
  <circle cx="145" cy="258" r="33" fill="none" stroke="{C_BLUE}" stroke-width="1.3" stroke-opacity="0.45"/>
''')

    # Dense 15-cell cluster for High n
    hi_cells = [
        (114, 230, 13.5), (146, 214, 14.0), (178, 231, 13.0),
        (100, 261, 12.5), (128, 251, 14.5), (160, 249, 14.0), (190, 262, 13.0),
        (112, 288, 13.5), (140, 278, 14.0), (170, 282, 13.5),
        (130, 304, 12.5), (162, 302, 12.0), (125, 228, 11.5), (165, 230, 11.5), (145, 260, 13.0),
    ]
    for cx, cy, rr in hi_cells:
        parts.append(svg_cell(cx, cy, rr, tone="blue", opacity=0.92))

    # Centroid diamond + badge for High n
    parts.append(f'''
  <polygon points="145,250 153,258 145,266 137,258" fill="#1D4E7A" stroke="#FFFFFF" stroke-width="2.0"/>
  <rect x="93" y="150" width="104" height="25" rx="12.5" fill="{C_BLUE_PALE}" stroke="{C_BLUE}" stroke-width="1.3"/>
  <text x="145" y="167" text-anchor="middle" class="micro-lbl" fill="{C_BLUE}">High count (<tspan font-style="italic">n</tspan><tspan baseline-shift="sub" font-size="8.5">H</tspan>)</text>

  <!-- Low n pool (right, ONLY 3 cells + massive glowing coral variance halo!) -->
  <circle cx="348" cy="258" r="90" fill="url(#varHaloCoral)" stroke="{C_CORAL}" stroke-width="1.6" stroke-dasharray="6 4"/>
  <circle cx="348" cy="258" r="62" fill="none" stroke="{C_CORAL}" stroke-width="1.1" stroke-opacity="0.35" stroke-dasharray="3 3"/>
''')

    # Sparse 3-cell cluster for Low n (pushed far out to show centroid variance!)
    lo_cells = [(307, 220, 14.5), (392, 230, 14.0), (366, 307, 14.2)]
    for cx, cy, rr in lo_cells:
        parts.append(f'<line x1="355" y1="253" x2="{cx}" y2="{cy}" stroke="{C_CORAL}" stroke-width="1.4" stroke-opacity="0.55"/>')
        parts.append(svg_cell(cx, cy, rr, tone="coral", opacity=0.96))

    parts.append(f'''
  <polygon points="355,245 363,253 355,261 347,253" fill="{C_CORAL}" stroke="#FFFFFF" stroke-width="2.0"/>
  <rect x="296" y="150" width="104" height="25" rx="12.5" fill="{C_CORAL_PALE}" stroke="{C_CORAL}" stroke-width="1.3"/>
  <text x="348" y="167" text-anchor="middle" class="micro-lbl" fill="{C_CORAL}">Low count (<tspan font-style="italic">n</tspan><tspan baseline-shift="sub" font-size="8.5">L</tspan>)</text>

  <!-- Query point x connecting unevenly to both centroids -->
  <line x1="234" y1="362" x2="148" y2="263" stroke="{C_BLUE}" stroke-width="2.0" stroke-dasharray="4 3"/>
  <line x1="234" y1="362" x2="351" y2="258" stroke="{C_CORAL}" stroke-width="2.2" stroke-dasharray="4 3"/>
  <circle cx="234" cy="362" r="10.5" fill="{C_INK}" stroke="#FFFFFF" stroke-width="2.0"/>
  <text x="234" y="366" text-anchor="middle" font-size="11.5" font-weight="700" font-style="italic" fill="#FFFFFF">x</text>
  <text x="322" y="328" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_CORAL}">+Var / <tspan font-style="italic">n</tspan></text>

  <!-- Subtle downward logical connector from Unequal Pools to Raw Scoring consequence -->
  <path d="M 234 377 L 234 397" stroke="{C_CORAL}" stroke-width="2.2" stroke-linecap="round"/>
  <polygon points="234,405 227.5,394 240.5,394" fill="{C_CORAL}"/>
</g>

<!-- BOTTOM-LEFT: TILTED BALANCE SCALE + BIASED RANKING FLIP CARD -->
<g transform="translate(46, 408)" filter="url(#cardShadow)">
  <rect x="0" y="0" width="404" height="288" rx="20" fill="#FFFFFF" stroke="#F1D4CE" stroke-width="1.6"/>
  <!-- Soft warning strip top -->
  <path d="M 20 0 L 384 0 A 20 20 0 0 1 404 20 L 404 42 L 0 42 L 0 20 A 20 20 0 0 1 20 0 Z" fill="{C_CORAL_PALE}"/>
  <circle cx="24" cy="21" r="8.5" fill="{C_CORAL}"/>
  <text x="24" y="25" text-anchor="middle" font-size="11" font-weight="800" fill="#FFFFFF">!</text>
  <text x="42" y="26" class="sub-lbl" fill="{C_CORAL}">Raw Scoring: Count-Biased Leaderboard</text>

  <!-- Left Half inside card: Physics-accurate tilted balance scale (plumb-vertical pans!) -->
  <g transform="translate(96, 152)">
    <!-- Pedestal & fulcrum -->
    <polygon points="0,-16 -12,48 12,48" fill="#94A3B8"/>
    <rect x="-34" y="48" width="68" height="9" rx="4.5" fill="#64748B"/>
    <!-- Tilted beam (-15 deg: heavy High n drops down on LEFT, light Low n rises on RIGHT!) -->
    <g transform="rotate(-15 0 -16)">
      <rect x="-62" y="-19.2" width="124" height="6.4" rx="3.2" fill="{C_INK}"/>
    </g>
    <!-- Left pan hanging plumb-vertical from (-52*cos15, -16+52*sin15) = (-50.2, -2.5) -->
    <line x1="-50.2" y1="-2.5" x2="-60.2" y2="30.5" stroke="#94A3B8" stroke-width="1.5"/>
    <line x1="-50.2" y1="-2.5" x2="-40.2" y2="30.5" stroke="#94A3B8" stroke-width="1.5"/>
    <path d="M -69.2 30.5 Q -50.2 44.5 -31.2 30.5 Z" fill="{C_BLUE}"/>
    <circle cx="-55.2" cy="24.5" r="5.5" fill="url(#cell_blue)"/>
    <circle cx="-45.2" cy="24.5" r="5.5" fill="url(#cell_blue)"/>
    <circle cx="-50.2" cy="17.5" r="5.5" fill="url(#cell_blue)"/>
    <!-- Right pan hanging plumb-vertical from (+52*cos15, -16-52*sin15) = (+50.2, -29.5) -->
    <line x1="50.2" y1="-29.5" x2="40.2" y2="3.5" stroke="#94A3B8" stroke-width="1.5"/>
    <line x1="50.2" y1="-29.5" x2="60.2" y2="3.5" stroke="#94A3B8" stroke-width="1.5"/>
    <path d="M 31.2 3.5 Q 50.2 17.5 69.2 3.5 Z" fill="{C_CORAL}"/>
    <circle cx="50.2" cy="-2.5" r="5.5" fill="url(#cell_coral)"/>
    <circle cx="0" cy="-16" r="5.5" fill="{C_CORAL}" stroke="#FFFFFF" stroke-width="1.8"/>
    <text x="0" y="84" text-anchor="middle" class="micro-lbl" fill="{C_SLATE}">Asymmetric Variance</text>
  </g>

  <!-- Subtle vertical divider -->
  <line x1="194" y1="64" x2="194" y2="262" stroke="{C_GRID}" stroke-width="1.3"/>

  <!-- Right Half inside card: Crossed Rank Reversal Schematic -->
  <g transform="translate(214, 72)">
    <text x="16" y="14" text-anchor="middle" class="tick-lbl">True</text>
    <text x="144" y="14" text-anchor="middle" class="tick-lbl" fill="{C_CORAL}">Raw Rank</text>
    <!-- 4 Rank crossing curves (true #1 drops to #3; #2 jumps to #1!) -->
    <path d="M 32 42 C 74 42, 84 114, 126 114" fill="none" stroke="{C_TEAL}" stroke-width="3.6" stroke-linecap="round"/>
    <path d="M 32 78 C 74 78, 84 42, 126 42" fill="none" stroke="{C_BLUE}" stroke-width="3.6" stroke-linecap="round"/>
    <path d="M 32 114 C 74 114, 84 150, 126 150" fill="none" stroke="{C_AMBER}" stroke-width="3.2" stroke-linecap="round"/>
    <path d="M 32 150 C 74 150, 84 78, 126 78" fill="none" stroke="{C_CORAL}" stroke-width="3.6" stroke-linecap="round"/>
    <!-- Left nodes -->
    <circle cx="32" cy="42" r="7" fill="{C_TEAL}" stroke="#FFFFFF" stroke-width="2"/>
    <circle cx="32" cy="78" r="7" fill="{C_BLUE}" stroke="#FFFFFF" stroke-width="2"/>
    <circle cx="32" cy="114" r="7" fill="{C_AMBER}" stroke="#FFFFFF" stroke-width="2"/>
    <circle cx="32" cy="150" r="7" fill="{C_CORAL}" stroke="#FFFFFF" stroke-width="2"/>
    <!-- Right nodes -->
    <circle cx="126" cy="42" r="7" fill="{C_BLUE}" stroke="#FFFFFF" stroke-width="2"/>
    <circle cx="126" cy="78" r="7" fill="{C_CORAL}" stroke="#FFFFFF" stroke-width="2"/>
    <circle cx="126" cy="114" r="7" fill="{C_TEAL}" stroke="#FFFFFF" stroke-width="2"/>
    <circle cx="126" cy="150" r="7" fill="{C_AMBER}" stroke="#FFFFFF" stroke-width="2"/>
    <!-- Rank numbers -->
    <text x="10" y="46" text-anchor="middle" class="tick-lbl">#1</text>
    <text x="10" y="82" text-anchor="middle" class="tick-lbl">#2</text>
    <text x="10" y="118" text-anchor="middle" class="tick-lbl">#3</text>
    <text x="10" y="154" text-anchor="middle" class="tick-lbl">#4</text>
    <text x="150" y="46" text-anchor="middle" class="tick-lbl" fill="{C_CORAL}">#1</text>
    <text x="150" y="82" text-anchor="middle" class="tick-lbl" fill="{C_CORAL}">#2</text>
    <text x="150" y="118" text-anchor="middle" class="tick-lbl" fill="{C_CORAL}">#3</text>
    <text x="150" y="154" text-anchor="middle" class="tick-lbl" fill="{C_CORAL}">#4</text>
    <text x="80" y="188" text-anchor="middle" class="micro-lbl" fill="{C_CORAL}">Rank Reversals</text>
  </g>
</g>
''')

    # =========================================================================
    # ACT 2 (CENTER HERO, x=546..1034): BS-EVAL CALIBRATION ENGINE
    # =========================================================================
    parts.append(f'''
<g id="bseval-hero" filter="url(#tealGlow)">
  <!-- Outer frosted-glass teal hero frame -->
  <rect x="548" y="34" width="484" height="664" rx="28" fill="url(#engineGlass)" stroke="{C_TEAL}" stroke-width="2.4"/>
  <!-- Luminous teal pill crown -->
  <rect x="652" y="18" width="276" height="44" rx="22" fill="url(#engineHeader)" filter="url(#softShadow)"/>
  <text x="790" y="47" text-anchor="middle" class="hero-brand" fill="#FFFFFF">BS-Eval Protocol</text>
</g>

<!-- STAGE A INSIDE HERO: 4-TIER ISOLATION (F / Q / D / R) -->
<g transform="translate(580, 96)">
  <text x="210" y="0" text-anchor="middle" class="micro-lbl" fill="{C_MUTED}">Leakage-Free Biological Splits</text>
''')
    petri_specs = [
        (46,  "F", C_AMBER, "amber", [(-8, -3), (6, -5), (1, 7)]),
        (155, "Q", C_BLUE,  "blue",  [(-7, 4), (5, -6), (7, 6)]),
        (264, "D", C_TEAL,  "teal",  [(-6, -5), (7, -3), (-1, 7), (5, 7)]),
        (373, "R", C_PLUM,  "blue",  [(-6, 3), (6, -4), (0, -7)]),
    ]
    for px, lbl, col, tone, offs in petri_specs:
        parts.append(f'''
  <g transform="translate({px}, 42)">
    <circle cx="0" cy="0" r="27" fill="#FFFFFF" stroke="{col}" stroke-width="2.2" filter="url(#softShadow)"/>
    <circle cx="0" cy="0" r="21" fill="{col}" fill-opacity="0.09" stroke="{col}" stroke-width="0.9" stroke-dasharray="2.5 2"/>
''')
        for ox, oy in offs:
            parts.append(svg_cell(ox, oy, 5.2, tone=tone, opacity=0.92))
        parts.append(f'''
    <rect x="-13" y="21" width="26" height="18" rx="9" fill="{col}"/>
    <text x="0" y="34" text-anchor="middle" font-size="11.5" font-weight="800" fill="#FFFFFF">{lbl}</text>
  </g>
''')
    # Delicate dashed separators between F/Q/D/R
    for sx in (100, 210, 319):
        parts.append(f'<line x1="{sx}" y1="22" x2="{sx}" y2="66" stroke="{C_LINE}" stroke-width="1.2" stroke-dasharray="3 3"/>')
    parts.append('</g>')

    # Downward glowing chevron
    parts.append(f'''
<path d="M 790 184 L 790 204" stroke="{C_TEAL}" stroke-width="2.6" stroke-linecap="round"/>
<polygon points="790,213 782,201 798,201" fill="{C_TEAL}"/>

<!-- STAGE B INSIDE HERO: EQUAL-BUDGET CALIBRATION GATE + PAIRED U-STAT + DEBIASED LENS -->
<g transform="translate(578, 224)">
  <!-- Perspective layered translucent U-statistic cards behind the equalizer -->
  <rect x="26" y="-8" width="276" height="196" rx="18" fill="#DCEEEB" fill-opacity="0.58" stroke="{C_TEAL_LT}" stroke-width="1.1"/>
  <rect x="13" y="-4" width="276" height="196" rx="18" fill="#EAF6F4" fill-opacity="0.78" stroke="{C_TEAL_LT}" stroke-width="1.2"/>
  <rect x="0" y="0" width="276" height="196" rx="18" fill="#FFFFFF" stroke="{C_TEAL}" stroke-width="1.6" filter="url(#softShadow)"/>

  <text x="138" y="24" text-anchor="middle" class="sub-lbl" fill="{C_TEAL}">Paired U-Statistic (<tspan font-style="italic">K</tspan><tspan baseline-shift="sub" font-size="9">MC</tspan> Draws)</text>

  <!-- 5 unequal cell columns cleanly sliced at identical horizontal Budget b plane -->
''')
    col_xs = [32, 80, 128, 176, 224]
    col_raw_h = [126, 78, 138, 102, 118]
    base_y = 178
    cut_h = 62
    cut_y = base_y - cut_h
    for cx, rh in zip(col_xs, col_raw_h):
        top_y = base_y - rh
        # Ghosted excess above budget b
        parts.append(
            f'<rect x="{cx - 14}" y="{top_y}" width="28" height="{rh - cut_h}" rx="5" '
            f'fill="url(#ghostBar)" stroke="#B8C5D4" stroke-width="1.0" stroke-dasharray="3 2"/>'
        )
        # Active equal-budget teal column below budget b
        parts.append(
            f'<rect x="{cx - 14}" y="{cut_y}" width="28" height="{cut_h}" rx="5" '
            f'fill="url(#tealBar)" stroke="#FFFFFF" stroke-width="1.2"/>'
        )
        # Tiny glowing cell beads inside the calibrated block
        for by in (cut_y + 14, cut_y + 31, cut_y + 48):
            parts.append(f'<circle cx="{cx - 5}" cy="{by}" r="3.6" fill="#C9F2EC" opacity="0.82"/>')
            parts.append(f'<circle cx="{cx + 5}" cy="{by}" r="3.6" fill="#9EE2D8" opacity="0.82"/>')

    # Glowing horizontal calibration plane "Budget b"
    parts.append(f'''
  <rect x="8" y="{cut_y - 3}" width="260" height="6" rx="3" fill="{C_TEAL}" fill-opacity="0.16"/>
  <line x1="10" y1="{cut_y}" x2="266" y2="{cut_y}" stroke="{C_INK}" stroke-width="2.0" stroke-dasharray="6 4"/>
  <rect x="200" y="{cut_y - 26}" width="66" height="22" rx="11" fill="{C_INK}"/>
  <text x="233" y="{cut_y - 11}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#FFFFFF">Budget <tspan font-style="italic">b</tspan></text>

  <!-- Right side of Stage B: Optical Variance-Debiasing Lens Badge -->
  <g transform="translate(358, 96)">
    <!-- Connector plus sign -->
    <circle cx="-54" cy="0" r="13" fill="{C_TEAL_PALE}" stroke="{C_TEAL}" stroke-width="1.5"/>
    <path d="M -59 0 L -49 0 M -54 -5 L -54 5" stroke="{C_TEAL}" stroke-width="2.2" stroke-linecap="round"/>

    <!-- Sleek frosted glass circular debiasing lens -->
    <circle cx="8" cy="-8" r="46" fill="url(#lensGlass)" stroke="{C_TEAL}" stroke-width="2.4" filter="url(#softShadow)"/>
    <path d="M -20 -34 A 36 36 0 0 1 18 -40" fill="none" stroke="#FFFFFF" stroke-width="4" stroke-linecap="round" opacity="0.85"/>
    <!-- Handle of optical lens -->
    <line x1="40" y1="25" x2="56" y2="41" stroke="#186E65" stroke-width="7.5" stroke-linecap="round"/>
    <line x1="40" y1="25" x2="56" y2="41" stroke="{C_TEAL_LT}" stroke-width="2.5" stroke-linecap="round"/>
    <!-- Crisp vector widehat D^2 typography inside lens -->
    <path d="M -3 -29 L 5 -34 L 13 -29" fill="none" stroke="{C_INK}" stroke-width="2.0" stroke-linecap="round" stroke-linejoin="round"/>
    <text x="5" y="-11" text-anchor="middle" font-size="18" font-weight="800" font-style="italic" fill="{C_INK}">D</text>
    <text x="16" y="-19" text-anchor="middle" font-size="11.5" font-weight="800" fill="{C_INK}">2</text>
    <text x="8" y="8" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_TEAL}">Variance</text>
    <text x="8" y="21" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_TEAL}">Debiased</text>
    <text x="8" y="66" text-anchor="middle" class="micro-lbl" fill="{C_SLATE}">Optional Exact</text>
    <text x="8" y="81" text-anchor="middle" class="micro-lbl" fill="{C_SLATE}">2nd-Moment Lens</text>
  </g>
</g>

<!-- Downward chevron to 4 modalities -->
<path d="M 790 432 L 790 456" stroke="{C_TEAL}" stroke-width="2.6" stroke-linecap="round"/>
<polygon points="790,466 782,454 798,454" fill="{C_TEAL}"/>

<!-- STAGE C INSIDE HERO: 4 MODALITY MEDALLIONS (Centroid, Cloud OT, Donor, DEG) -->
<g transform="translate(578, 480)">
  <text x="212" y="4" text-anchor="middle" class="sub-lbl" fill="{C_INK}">Four Unified Evaluation Modalities</text>
''')

    mod_specs = [
        (54,  "Centroid", C_TEAL,  "centroid"),
        (160, "Cloud OT", C_BLUE,  "cloud"),
        (266, "Donor",    C_PLUM,  "donor"),
        (372, "DEG",      C_CORAL, "deg"),
    ]
    for mx, mlbl, mcol, kind in mod_specs:
        parts.append(f'''
  <g transform="translate({mx}, 82)">
    <circle cx="0" cy="0" r="44" fill="#FFFFFF" stroke="{mcol}" stroke-width="2.2" filter="url(#softShadow)"/>
    <circle cx="0" cy="0" r="37" fill="{mcol}" fill-opacity="0.06"/>
''')
        if kind == "centroid":
            for sx, sy in [(-20, -18), (22, -16), (-22, 16), (19, 18), (0, -25)]:
                parts.append(f'<line x1="0" y1="0" x2="{sx}" y2="{sy}" stroke="{C_TEAL}" stroke-width="1.6" stroke-opacity="0.7"/>')
                parts.append(f'<circle cx="{sx}" cy="{sy}" r="4.5" fill="{C_BLUE}" stroke="#FFFFFF" stroke-width="1"/>')
            parts.append(f'<polygon points="0,-8 8,0 0,8 -8,0" fill="{C_TEAL}" stroke="#FFFFFF" stroke-width="1.6"/>')
        elif kind == "cloud":
            for y1, y2 in [(-15, -12), (0, 2), (16, 13)]:
                parts.append(f'<path d="M -18 {y1} Q 0 {(y1+y2)/2 - 5} 18 {y2}" fill="none" stroke="{C_AMBER}" stroke-width="1.8" stroke-dasharray="3.5 2.5"/>')
                parts.append(f'<circle cx="-19" cy="{y1}" r="5.2" fill="{C_BLUE}" stroke="#FFFFFF" stroke-width="1.1"/>')
                parts.append(f'<circle cx="19" cy="{y2}" r="5.2" fill="{C_TEAL}" stroke="#FFFFFF" stroke-width="1.1"/>')
        elif kind == "donor":
            for dy, dc in [(-18, C_PLUM), (0, C_BLUE), (18, C_TEAL)]:
                parts.append(f'<rect x="-24" y="{dy - 6.5}" width="48" height="13" rx="6.5" fill="{dc}" fill-opacity="0.22" stroke="{dc}" stroke-width="1.3"/>')
                for dx in (-12, 0, 12):
                    parts.append(f'<circle cx="{dx}" cy="{dy}" r="3.4" fill="{dc}"/>')
        else:
            parts.append(f'<line x1="-24" y1="6" x2="24" y2="6" stroke="{C_LINE}" stroke-width="1.2" stroke-dasharray="2.5 2"/>')
            parts.append(f'<line x1="0" y1="-24" x2="0" y2="24" stroke="{C_LINE}" stroke-width="1.2" stroke-dasharray="2.5 2"/>')
            for vx, vy, vc in [(-20, -14, C_BLUE), (-13, -6, C_BLUE), (-17, -20, C_BLUE),
                               (19, -18, C_CORAL), (13, -10, C_CORAL), (22, -8, C_CORAL),
                               (-5, 14, C_AMBER), (4, 17, C_AMBER), (0, 11, C_AMBER)]:
                parts.append(f'<circle cx="{vx}" cy="{vy}" r="4.0" fill="{vc}" stroke="#FFFFFF" stroke-width="0.9"/>')
        parts.append(f'''
    <rect x="-42" y="54" width="84" height="24" rx="12" fill="{mcol}" fill-opacity="0.12" stroke="{mcol}" stroke-width="1.1"/>
    <text x="0" y="70" text-anchor="middle" class="micro-lbl" fill="{mcol}">{mlbl}</text>
  </g>
''')
    parts.append('''
  <text x="212" y="192" text-anchor="middle" class="tick-lbl">UMVUE Symmetry • MIT-Licensed 4-Mode CLI</text>
</g>
''')

    # =========================================================================
    # ACT 3 (RIGHT, x=1120..1575): FAIR VIRTUAL CELL LEADERBOARD + REAL PROOFS
    # =========================================================================
    parts.append(f'''
<!-- ACT 3 HEADER -->
<text x="1348" y="42" text-anchor="middle" class="act-title" fill="{C_TEAL}">Fair Virtual Cell Leaderboard</text>
<line x1="1238" y1="53" x2="1458" y2="53" stroke="{C_TEAL_LT}" stroke-width="2.2" stroke-linecap="round"/>

<!-- TOP-RIGHT HERO CARD: LEVEL BALANCE SCALE + VERIFIED LEADERBOARD -->
<g transform="translate(1124, 72)" filter="url(#cardShadow)">
  <rect x="0" y="0" width="446" height="210" rx="20" fill="#FFFFFF" stroke="#CBE9E4" stroke-width="1.7"/>
  <!-- Soft emerald top bar -->
  <path d="M 20 0 L 426 0 A 20 20 0 0 1 446 20 L 446 40 L 0 40 L 0 20 A 20 20 0 0 1 20 0 Z" fill="{C_TEAL_PALE}"/>
  <!-- Verified green checkmark badge -->
  <circle cx="24" cy="20" r="9" fill="{C_TEAL}"/>
  <path d="M 19.5 20 L 22.8 23.2 L 28.8 16.8" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
  <text x="42" y="25" class="sub-lbl" fill="{C_TEAL}">Zero Expected Swap Bias &amp; Lower Ref. MSE</text>

  <!-- Left side: PERFECTLY LEVEL teal balance scale -->
  <g transform="translate(98, 128)">
    <polygon points="0,-16 -11,42 11,42" fill="#94A3B8"/>
    <rect x="-32" y="42" width="64" height="8" rx="4" fill="#64748B"/>
    <!-- Perfectly horizontal beam -->
    <rect x="-60" y="-19" width="120" height="6" rx="3" fill="{C_TEAL}"/>
    <!-- Left equal-budget pan (b cells) -->
    <line x1="-50" y1="-14" x2="-59" y2="18" stroke="#94A3B8" stroke-width="1.5"/>
    <line x1="-50" y1="-14" x2="-41" y2="18" stroke="#94A3B8" stroke-width="1.5"/>
    <path d="M -68 18 Q -50 31 -32 18 Z" fill="{C_TEAL}"/>
    <circle cx="-55" cy="12" r="5" fill="url(#cell_teal)"/>
    <circle cx="-45" cy="12" r="5" fill="url(#cell_teal)"/>
    <!-- Right equal-budget pan (b cells) -->
    <line x1="50" y1="-14" x2="41" y2="18" stroke="#94A3B8" stroke-width="1.5"/>
    <line x1="50" y1="-14" x2="59" y2="18" stroke="#94A3B8" stroke-width="1.5"/>
    <path d="M 32 18 Q 50 31 68 18 Z" fill="{C_TEAL}"/>
    <circle cx="45" cy="12" r="5" fill="url(#cell_teal)"/>
    <circle cx="55" cy="12" r="5" fill="url(#cell_teal)"/>
    <circle cx="0" cy="-16" r="5.5" fill="{C_TEAL}" stroke="#FFFFFF" stroke-width="1.8"/>
    <text x="0" y="67" text-anchor="middle" class="micro-lbl" fill="{C_TEAL}">Equalized Budget (<tspan font-style="italic">b</tspan>)</text>
  </g>

  <line x1="196" y1="54" x2="196" y2="194" stroke="{C_GRID}" stroke-width="1.3"/>

  <!-- Right side: Clean Stabilized Leaderboard Ranking Card -->
  <g transform="translate(216, 56)">
    <!-- Row #1 (Gold/Teal Winner) -->
    <rect x="0" y="6" width="208" height="32" rx="10" fill="{C_TEAL_PALE}" stroke="{C_TEAL_LT}" stroke-width="1.2"/>
    <circle cx="18" cy="22" r="10.5" fill="url(#goldRibbon)"/>
    <text x="18" y="26" text-anchor="middle" font-size="11" font-weight="800" fill="#FFFFFF">1</text>
    <rect x="38" y="16" width="136" height="11" rx="5.5" fill="{C_TEAL}"/>
    <path d="M 186 22 L 190 26 L 198 17" fill="none" stroke="{C_TEAL}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>

    <!-- Row #2 -->
    <rect x="0" y="46" width="208" height="30" rx="10" fill="#F6F9FC" stroke="#DCE6F1" stroke-width="1.1"/>
    <circle cx="18" cy="61" r="9.5" fill="{C_BLUE}"/>
    <text x="18" y="65" text-anchor="middle" font-size="10.5" font-weight="800" fill="#FFFFFF">2</text>
    <rect x="38" y="56" width="108" height="10" rx="5" fill="{C_BLUE_LT}"/>

    <!-- Row #3 -->
    <rect x="0" y="84" width="208" height="30" rx="10" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1.0"/>
    <circle cx="18" cy="99" r="9.5" fill="#94A3B8"/>
    <text x="18" y="103" text-anchor="middle" font-size="10.5" font-weight="800" fill="#FFFFFF">3</text>
    <rect x="38" y="94" width="80" height="10" rx="5" fill="#CBD5E1"/>

    <text x="104" y="139" text-anchor="middle" class="micro-lbl" fill="{C_INK}">Stabilized Model Ranking</text>
  </g>
</g>

<!-- BOTTOM-RIGHT PROOF 1: 8-SCREEN REAL BIAS COLLAPSE DUMBBELL (from tcbb_trackab.json) -->
<g transform="translate(1124, 304)" filter="url(#cardShadow)">
  <rect x="0" y="0" width="268" height="392" rx="20" fill="#FFFFFF" stroke="#DCE6F1" stroke-width="1.5"/>
  <text x="134" y="29" text-anchor="middle" class="sub-lbl" fill="{C_INK}">8-Screen Bias Collapse</text>

  <!-- Mini legend pills inside card -->
  <g transform="translate(30, 44)">
    <circle cx="8" cy="6" r="4.8" fill="{C_CORAL}"/>
    <text x="18" y="10" font-size="10.5" font-weight="700" fill="{C_SLATE}">Raw</text>
    <rect x="64" y="1.5" width="9" height="9" rx="1.8" fill="{C_AMBER}"/>
    <text x="79" y="10" font-size="10.5" font-weight="700" fill="{C_SLATE}">Raw-Deb</text>
    <polygon points="151,1 156.5,6 151,11 145.5,6" fill="{C_TEAL}"/>
    <text x="162" y="10" font-size="10.5" font-weight="700" fill="{C_TEAL}">BS-Eval</text>
  </g>
''')

    # Coordinate mapping for 8-screen real dumbbell: x in [-14, 108] -> px [74, 248]
    x_min, x_max = -14.0, 108.0
    px_l, px_r = 74.0, 248.0

    def map_x(val):
        return px_l + (val - x_min) / (x_max - x_min) * (px_r - px_l)

    x0 = map_x(0.0)
    x50 = map_x(50.0)
    x100 = map_x(100.0)

    # Vertical grid & glowing zero target line
    parts.append(f'''
  <rect x="{x0 - 4.5:.1f}" y="70" width="9" height="276" rx="4.5" fill="{C_TEAL}" fill-opacity="0.12"/>
  <line x1="{x0:.1f}" y1="70" x2="{x0:.1f}" y2="348" stroke="{C_TEAL}" stroke-width="1.8" stroke-dasharray="4 3"/>
  <line x1="{x50:.1f}" y1="70" x2="{x50:.1f}" y2="348" stroke="{C_GRID}" stroke-width="1.0"/>
  <line x1="{x100:.1f}" y1="70" x2="{x100:.1f}" y2="348" stroke="{C_GRID}" stroke-width="1.0"/>
  <line x1="{px_l:.1f}" y1="348" x2="{px_r:.1f}" y2="348" stroke="{C_LINE}" stroke-width="1.2"/>
''')

    for idx, (sname, d) in enumerate(SCREENS):
        yy = 88 + idx * 34.5
        xr = map_x(d["raw"])
        xrd = map_x(d["raw_debiased"])
        xbs = map_x(d["bs_debiased"])
        if idx % 2 == 1:
            parts.append(f'<rect x="14" y="{yy - 16:.1f}" width="240" height="32" rx="6" fill="#F8FAFC"/>')
        parts.append(f'<text x="62" y="{yy + 4:.1f}" text-anchor="end" font-size="11.5" font-weight="700" fill="{C_INK}">{sname}</text>')
        parts.append(f'<line x1="{xbs:.1f}" y1="{yy:.1f}" x2="{xr:.1f}" y2="{yy:.1f}" stroke="#94A3B8" stroke-width="2.4" stroke-linecap="round"/>')
        # Raw coral circle
        parts.append(f'<circle cx="{xr:.1f}" cy="{yy:.1f}" r="6.0" fill="{C_CORAL}" stroke="#FFFFFF" stroke-width="1.5"/>')
        # Raw-Debiased amber square
        parts.append(f'<rect x="{xrd - 4.5:.1f}" y="{yy - 4.5:.1f}" width="9" height="9" rx="1.8" fill="{C_AMBER}" stroke="#FFFFFF" stroke-width="1.1"/>')
        # BS-Eval teal diamond
        parts.append(
            f'<polygon points="{xbs:.1f},{yy - 6.8:.1f} {xbs + 6.8:.1f},{yy:.1f} {xbs:.1f},{yy + 6.8:.1f} {xbs - 6.8:.1f},{yy:.1f}" '
            f'fill="{C_TEAL}" stroke="#FFFFFF" stroke-width="1.5"/>'
        )

    parts.append(f'''
  <text x="{x0:.1f}" y="365" text-anchor="middle" class="tick-lbl">0</text>
  <text x="{x50:.1f}" y="365" text-anchor="middle" class="tick-lbl">50</text>
  <text x="{x100:.1f}" y="365" text-anchor="middle" class="tick-lbl">100</text>
  <text x="158" y="383" text-anchor="middle" class="micro-lbl" fill="{C_SLATE}">Count Distortion Δ<tspan baseline-shift="sub" font-size="8.5">alloc</tspan> (pp)</text>
</g>

<!-- BOTTOM-RIGHT PROOF 2: RETENTION HALO + MANSKI SAFEGUARD (from reb6_manski_summary.json) -->
<g transform="translate(1408, 304)" filter="url(#cardShadow)">
  <rect x="0" y="0" width="162" height="392" rx="20" fill="#FFFFFF" stroke="#DCE6F1" stroke-width="1.5"/>

  <!-- Top half: Concentric Retention Ring (real K562 b=4, 16, 48) -->
  <text x="81" y="29" text-anchor="middle" class="sub-lbl" fill="{C_INK}">Eligibility</text>
  {svg_arc(81, 108, 52, K562_RET[0], 10.5, C_TEAL)}
  {svg_arc(81, 108, 37, K562_RET[1], 10.5, C_BLUE)}
  {svg_arc(81, 108, 22, K562_RET[2], 10.5, C_CORAL)}
  <text x="81" y="112" text-anchor="middle" font-size="11.5" font-weight="800" fill="{C_INK}"><tspan font-style="italic">n</tspan> ≥ <tspan font-style="italic">b</tspan></text>
  <text x="81" y="182" text-anchor="middle" class="tick-lbl">K562 <tspan font-style="italic">b</tspan>: 4 / 16 / 48</text>

  <line x1="18" y1="199" x2="144" y2="199" stroke="{C_GRID}" stroke-width="1.3"/>

  <!-- Bottom half: Manski Partial-ID Forest Plot + Shield Icon -->
  <g transform="translate(0, 206)">
    <!-- Mini safeguard shield icon -->
    <path d="M 32 14 L 40 17 L 40 24 C 40 29, 36 32, 32 34 C 28 32, 24 29, 24 24 L 24 17 Z"
          fill="{C_PLUM}" fill-opacity="0.18" stroke="{C_PLUM}" stroke-width="1.5"/>
    <text x="94" y="27" text-anchor="middle" class="sub-lbl" fill="{C_INK}">Manski CI</text>
''')

    # Manski coordinate map [-0.70, +0.70] -> px [34, 148]
    def map_mx(val):
        return 34.0 + (val - (-0.72)) / 1.44 * (148.0 - 34.0)

    mx0 = map_mx(0.0)
    parts.append(f'''
    <rect x="{mx0 - 3.5:.1f}" y="44" width="7" height="106" rx="3.5" fill="{C_PLUM}" fill-opacity="0.14"/>
    <line x1="{mx0:.1f}" y1="44" x2="{mx0:.1f}" y2="152" stroke="{C_INK}" stroke-width="1.5" stroke-dasharray="4 3"/>
    <line x1="34" y1="152" x2="148" y2="152" stroke="{C_LINE}" stroke-width="1.2"/>
''')

    mk_cols = [C_TEAL, C_BLUE, C_CORAL]
    for j, ((bval, obs, lo, hi), col) in enumerate(zip(K562_MANSKI, mk_cols)):
        my = 64 + j * 34
        if j == 1:
            parts.append(f'<rect x="12" y="{my - 15}" width="138" height="30" rx="6" fill="#F8FAFC"/>')
        x_lo, x_obs, x_hi = map_mx(lo), map_mx(obs), map_mx(hi)
        parts.append(f'<text x="27" y="{my + 4}" text-anchor="end" font-size="11" font-weight="700" fill="{C_INK}">{bval}</text>')
        parts.append(f'<line x1="{x_lo:.1f}" y1="{my}" x2="{x_hi:.1f}" y2="{my}" stroke="{col}" stroke-width="3.2" stroke-linecap="round"/>')
        parts.append(f'<line x1="{x_lo:.1f}" y1="{my - 5.5}" x2="{x_lo:.1f}" y2="{my + 5.5}" stroke="{col}" stroke-width="2.0" stroke-linecap="round"/>')
        parts.append(f'<line x1="{x_hi:.1f}" y1="{my - 5.5}" x2="{x_hi:.1f}" y2="{my + 5.5}" stroke="{col}" stroke-width="2.0" stroke-linecap="round"/>')
        parts.append(f'<circle cx="{x_obs:.1f}" cy="{my}" r="5.2" fill="{col}" stroke="#FFFFFF" stroke-width="1.5"/>')

    parts.append(f'''
    <text x="{map_mx(-0.5):.1f}" y="168" text-anchor="middle" class="tick-lbl">−.5</text>
    <text x="{mx0:.1f}" y="168" text-anchor="middle" class="tick-lbl">0</text>
    <text x="{map_mx(0.5):.1f}" y="168" text-anchor="middle" class="tick-lbl">+.5</text>
  </g>
</g>

</svg>''')
    return "\n".join(parts)


def render_outputs(svg_text: str):
    svg_path = FIG_DIR / "BS_Eval_BiB_Graphical_Abstract.svg"
    svg_path.write_text(svg_text, encoding="utf-8")

    html_doc = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  @page {{ size: {W}px {H}px; margin: 0; }}
  html, body {{ margin: 0; padding: 0; width: {W}px; height: {H}px; overflow: hidden; background: #FFFFFF; }}
  svg {{ display: block; width: {W}px; height: {H}px; }}
</style>
</head>
<body>
{svg_text}
</body>
</html>"""

    pdf_main = BUNDLE / "BS Eval BiB Graphical Abstract.pdf"
    pdf_fig = FIG_DIR / "BS_Eval_BiB_Graphical_Abstract.pdf"
    png_main = BUNDLE / "BS Eval BiB Graphical Abstract.png"
    png_fig = FIG_DIR / "BS_Eval_BiB_Graphical_Abstract.png"
    tif_main = BUNDLE / "BS Eval BiB Graphical Abstract.tif"
    jpg_main = BUNDLE / "BS Eval BiB Graphical Abstract.jpg"
    eps_main = BUNDLE / "BS Eval BiB Graphical Abstract.eps"

    with tempfile.TemporaryDirectory() as td:
        html_path = Path(td) / "ga.html"
        html_path.write_text(html_doc, encoding="utf-8")
        hi_png = Path(td) / "ga_hi.png"

        # Render via Playwright Chromium (true vector PDF + crisp 4x retina PNG -> 600 DPI TIFF & 300 DPI PNG/JPG)
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=4)
            page.goto(html_path.as_uri(), wait_until="load")
            page.screenshot(path=str(hi_png), clip={"x": 0, "y": 0, "width": W, "height": H})
            page.pdf(
                path=str(pdf_main),
                width=f"{W}px",
                height=f"{H}px",
                print_background=True,
                margin={"top": "0px", "right": "0px", "bottom": "0px", "left": "0px"},
            )
            browser.close()

        shutil.copy2(pdf_main, pdf_fig)

        # High-resolution raster derivatives (OUP Word portal accepts TIFF / JPEG / EPS; no PDF)
        with Image.open(hi_png) as im:
            rgb = im.convert("RGB")
            # 600 DPI LZW TIFF (~6.4 x 2.96 in at 600 DPI = 3840 x 1776 px; scale smoothly from 6400x2960!)
            tiff_img = rgb.resize((3840, 1776), Image.Resampling.LANCZOS)
            tiff_img.save(tif_main, format="TIFF", compression="tiff_lzw", dpi=(600, 600))
            # 300 DPI PNG & JPEG (2400 x 1110 px = 8.0 x 3.7 in @ 300 DPI)
            png_img = rgb.resize((2400, 1110), Image.Resampling.LANCZOS)
            png_img.save(png_main, format="PNG", dpi=(300, 300))
            png_img.save(png_fig, format="PNG", dpi=(300, 300))
            png_img.save(jpg_main, format="JPEG", quality=95, dpi=(300, 300))

    # Vector EPS via TeX Live pdftops (for OUP LaTeX upload path)
    pdftops = shutil.which("pdftops")
    if pdftops:
        subprocess.run([pdftops, "-eps", str(pdf_main), str(eps_main)], check=True)
    print(
        f"Generated top-journal SVG Graphical Abstract:\n"
        f"  PDF: {pdf_main} ({pdf_main.stat().st_size:,} B)\n"
        f"  EPS: {eps_main} ({eps_main.stat().st_size if eps_main.exists() else 0:,} B)\n"
        f"  PNG: {png_main} ({png_main.stat().st_size:,} B)\n"
        f"  TIF: {tif_main} ({tif_main.stat().st_size:,} B)\n"
        f"  JPG: {jpg_main} ({jpg_main.stat().st_size:,} B)"
    )


if __name__ == "__main__":
    svg_str = build_svg()
    render_outputs(svg_str)
