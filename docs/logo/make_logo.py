# /// script
# requires-python = ">=3.12"
# dependencies = ["fonttools", "cairosvg"]
# ///
"""Write the mdsystems logo files into docs/assets.

Usage: uv run docs/logo/make_logo.py JetBrainsMono-Medium.ttf docs/assets
"""

import sys
from pathlib import Path

import cairosvg
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

FONT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

LIGHT = {"wall": "#1E3A8A", "mol": "#0F766E", "site": "#D97706", "slate": "#475569"}
DARK = {"wall": "#93C5FD", "mol": "#2DD4BF", "site": "#FBBF24", "slate": "#CBD5E1"}

# Molecules inside the pore, in the 64 x 64 mark box: (x, y, role)
ATOMS = [
    (20, 25, "mol"),
    (26, 20.5, "mol"),
    (24, 40, "mol"),
    (30, 44.5, "mol"),
    (44, 36, "mol"),
    (41, 42.5, "mol"),
    (34, 29, "site"),
    (41, 26, "site"),
]


def mark_body(c: dict, dx: float = 0, dy: float = 0, scale: float = 1) -> str:
    parts = [f'<g transform="translate({dx:g} {dy:g}) scale({scale:g})">']
    parts.append(
        f'<circle cx="32" cy="32" r="26" fill="none" stroke="{c["wall"]}" stroke-width="6"/>'
    )
    parts += [
        f'<circle cx="{x:g}" cy="{y:g}" r="4.5" fill="{c[role]}"/>'
        for x, y, role in ATOMS
    ]
    parts.append("</g>")
    return "".join(parts)


font = TTFont(FONT)
glyphs = font.getGlyphSet()
cmap = font.getBestCmap()
upm = font["head"].unitsPerEm


def text_path(text: str, size: float, tracking: float = -0.02):
    """Outline text as one SVG path with its baseline at y=0; return (d, xmin, xmax, ymin, ymax)."""
    s = size / upm
    pen = SVGPathPen(glyphs)
    bounds = BoundsPen(glyphs)
    x = 0.0
    for ch in text:
        name = cmap[ord(ch)]
        t = (s, 0, 0, -s, x, 0)
        glyphs[name].draw(TransformPen(pen, t))
        glyphs[name].draw(TransformPen(bounds, t))
        x += (glyphs[name].width + tracking * upm) * s
    xmin, ymin, xmax, ymax = bounds.bounds
    return pen.getCommands(), xmin, xmax, ymin, ymax


def svg(w: float, h: float, body: str, label: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:g} {h:g}" '
        f'width="{w:g}" height="{h:g}" role="img" aria-label="{label}">{body}</svg>\n'
    )


# Mark: 64 x 64
for name, c in (("logo.svg", LIGHT), ("logo-dark.svg", DARK)):
    (OUT / name).write_text(svg(64, 64, mark_body(c), "mdsystems"))

# Lockup: mark plus the name, text centred on the mark's centre line
SIZE, GAP = 46.8, 17
d, xmin, xmax, ymin, ymax = text_path("mdsystems", SIZE)
# centre on the x-height band so descenders hang below as in set type
xh = font["OS/2"].sxHeight * SIZE / upm
ty = 32 + xh / 2
tx = 64 + GAP - xmin
width = round(tx + xmax + 2)
for name, c in (("lockup.svg", LIGHT), ("lockup-dark.svg", DARK)):
    body = (
        mark_body(c)
        + f'<path transform="translate({tx:.2f} {ty:.2f})" fill="{c["wall"]}" d="{d}"/>'
    )
    (OUT / name).write_text(svg(width, 64, body, "mdsystems"))

# Social preview: 1280 x 640, lockup scaled 2.6x, tagline below
W, H, K = 1280, 640, 2.6
lock_w = width * K
lx, ly = (W - lock_w) / 2, 272 - 32 * K
tag, txmin, txmax, _, _ = text_path(
    "Analysis of molecular dynamics trajectories", 34, 0
)
tag_x = (W - (txmax - txmin)) / 2 - txmin
body = (
    f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>'
    + mark_body(LIGHT, lx, ly, K)
    + f'<path transform="translate({lx + tx * K:.2f} {ly + ty * K:.2f}) scale({K})" fill="{LIGHT["wall"]}" d="{d}"/>'
    + f'<path transform="translate({tag_x:.2f} 420)" fill="{LIGHT["slate"]}" d="{tag}"/>'
)
social_svg = svg(W, H, body, "mdsystems: analysis of molecular dynamics trajectories")
cairosvg.svg2png(bytestring=social_svg.encode(), write_to=str(OUT / "social.png"))

for p in sorted(OUT.iterdir()):
    print(p.name, p.stat().st_size)
