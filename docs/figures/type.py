"""Set text as vector paths, so figures look the same everywhere.

An SVG shown through a README's ``<img>`` tag cannot load web fonts. Shaping the text
here with HarfBuzz and drawing the glyph outlines keeps the editorial typography on every
machine. Fonts are open (SIL OFL) and fetched into ``docs/figures/.fonts`` on first use.
"""

from __future__ import annotations

import io
import urllib.request
from functools import cache
from pathlib import Path

import uharfbuzz as hb
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

FONT_DIR = Path(__file__).parent / ".fonts"
_BASE = "https://raw.githubusercontent.com/google/fonts/main/ofl/"
_SOURCES = {
    "serif": "fraunces/Fraunces%5BSOFT%2CWONK%2Copsz%2Cwght%5D.ttf",
    "italic": "fraunces/Fraunces-Italic%5BSOFT%2CWONK%2Copsz%2Cwght%5D.ttf",
    "sans": "inter/Inter%5Bopsz%2Cwght%5D.ttf",
    "mono": "jetbrainsmono/JetBrainsMono%5Bwght%5D.ttf",
}

# style name -> (file, variation axes)
STYLES = {
    "display": ("serif", {"wght": 560, "opsz": 144, "SOFT": 0, "WONK": 0}),
    "display-italic": ("italic", {"wght": 420, "opsz": 144, "SOFT": 0, "WONK": 1}),
    "head": ("serif", {"wght": 600, "opsz": 36, "SOFT": 0, "WONK": 0}),
    "head-italic": ("italic", {"wght": 450, "opsz": 36, "SOFT": 0, "WONK": 0}),
    "body": ("sans", {"wght": 450, "opsz": 14}),
    "bold": ("sans", {"wght": 700, "opsz": 14}),
    "mono": ("mono", {"wght": 500}),
    "mono-bold": ("mono", {"wght": 750}),
}


def _fetch(key: str) -> Path:
    FONT_DIR.mkdir(exist_ok=True)
    path = FONT_DIR / f"{key}.ttf"
    if not path.exists():
        urllib.request.urlretrieve(_BASE + _SOURCES[key], path)
    return path


@cache
def _face(style: str):
    file, axes = STYLES[style]
    static = instancer.instantiateVariableFont(TTFont(_fetch(file)), axes)
    buffer = io.BytesIO()
    static.save(buffer)
    static = TTFont(io.BytesIO(buffer.getvalue()))
    face = hb.Face(buffer.getvalue())
    return static, hb.Font(face), face.upem


class Typesetter:
    """Sets text for one SVG document, defining each glyph once."""

    def __init__(self) -> None:
        self._glyphs: dict[str, str] = {}

    def _shape(self, text: str, style: str):
        _, font, upem = _face(style)
        buffer = hb.Buffer()
        buffer.add_str(text)
        buffer.guess_segment_properties()
        hb.shape(font, buffer, {"kern": True, "liga": True})
        return buffer.glyph_infos, buffer.glyph_positions, upem

    def width(self, text: str, style: str, size: float, tracking: float = 0.0) -> float:
        _, positions, upem = self._shape(text, style)
        advance = sum(p.x_advance for p in positions) * size / upem
        return advance + tracking * max(0, len(positions) - 1)

    def text(
        self,
        x: float,
        y: float,
        text: str,
        style: str = "body",
        size: float = 16,
        fill: str = "#14140F",
        anchor: str = "start",
        tracking: float = 0.0,
        extra: str = "",
    ) -> str:
        infos, positions, upem = self._shape(text, style)
        total = self.width(text, style, size, tracking)
        x -= {"start": 0.0, "middle": total / 2, "end": total}[anchor]
        font = _face(style)[0]
        glyph_set, order = font.getGlyphSet(), font.getGlyphOrder()
        scale = size / upem
        pen_x, uses = 0.0, []
        for info, pos in zip(infos, positions, strict=True):
            key = f"{style}-{info.codepoint}"
            if key not in self._glyphs:
                pen = SVGPathPen(glyph_set)
                glyph_set[order[info.codepoint]].draw(pen)
                self._glyphs[key] = pen.getCommands()
            if self._glyphs[key]:
                gx = pen_x + pos.x_offset
                uses.append(f'<use href="#{key}" x="{gx:.0f}" y="{pos.y_offset:.0f}"/>')
            pen_x += pos.x_advance + tracking / scale
        return (
            f'<g transform="translate({x:.2f} {y:.2f}) scale({scale:.5f} {-scale:.5f})" '
            f'fill="{fill}" {extra}>{"".join(uses)}</g>'
        )

    def defs(self) -> str:
        return "".join(f'<path id="{k}" d="{d}"/>' for k, d in self._glyphs.items() if d)
