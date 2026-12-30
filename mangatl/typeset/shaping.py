"""Font packs loaded for HarfBuzz, which shapes and measures text, and Skia, which draws it."""

from __future__ import annotations

from functools import cache, lru_cache
from typing import NamedTuple

import skia
from uharfbuzz import Buffer, shape  # type: ignore[attr-defined]
from uharfbuzz import Face as HbFace  # type: ignore[attr-defined]
from uharfbuzz import Font as HbFont  # type: ignore[attr-defined]

from mangatl.settings import ROOT
from mangatl.typeset.fonts import font_files, read_font
from mangatl.typeset.text import segments

SYMBOL_FONT = ROOT / "assets" / "symbols" / "DejaVuSans-Bold.ttf"
UNIT = 64.0  # HarfBuzz's positions are in 1/64 px


class Face(NamedTuple):
    typeface: skia.Typeface
    hb: HbFace
    data: bytes  # Skia reads it in place

    def sized(self, size: float) -> HbFont:
        font = HbFont(self.hb)
        font.ptem = float(size)
        font.scale = (int(size * UNIT), int(size * UNIT))
        return font


class Run(NamedTuple):
    """Text of one face, shaped."""

    glyphs: list[int]
    points: list[tuple[float, float]]  # each glyph's place from the run's start (px, y down)
    advance: float


class FontPack:
    """A pack's faces. A style it lacks is set in the regular one."""

    def __init__(self, name: str):
        files = font_files(name)
        if not files:
            raise FileNotFoundError(f"no font pack {name!r} in fonts/")
        regular = read_font(files["regular"])
        self.chars, self.cap_height, self.features = regular.chars, regular.cap_height, regular.features
        self.faces = {}
        for style, path in {**files, "symbol": SYMBOL_FONT}.items():
            data = read_font(path).data
            typeface = skia.Typeface.MakeFromData(skia.Data.MakeWithoutCopy(data))
            self.faces[style] = Face(typeface, HbFace(data), data)
        ascent, descent, leading = self.metrics(100)
        self.line_em = (-ascent + descent + leading) / 100 or 1.0  # its built-in line height

    def face(self, style: str) -> Face:
        return self.faces.get(style) or self.faces["regular"]

    def metrics(self, size: float) -> tuple[float, float, float]:
        """(ascent, negative; descent; leading) of the regular face."""
        m = skia.Font(self.face("regular").typeface, size).getMetrics()
        return m.fAscent, m.fDescent, m.fLeading

    def shape(self, text: str, style: str, size: float) -> Run:
        buffer = Buffer()
        buffer.add_str(text)
        buffer.guess_segment_properties()
        shape(self.face(style).sized(size), buffer, self.features)
        x, points = 0.0, []
        for pos in buffer.glyph_positions:
            points.append((x + pos.x_offset / UNIT, -pos.y_offset / UNIT))
            x += pos.x_advance / UNIT
        return Run([info.codepoint for info in buffer.glyph_infos], points, x)

    @lru_cache(maxsize=50_000)  # noqa: B019 (packs live as long as the process)
    def width(self, line: str, size: int) -> float:
        """A line's width, its style markers taken into account."""
        return sum(self.shape(text, style, size).advance for text, style in segments(line))

    def ink(self, runs: list[tuple[str, str]], size: int) -> skia.Path:
        """The outlines of a line's letters, from its start on the baseline."""
        path, x = skia.Path(), 0.0
        for text, style in runs:
            font, run = skia.Font(self.face(style).typeface, size), self.shape(text, style, size)
            font.setSubpixel(True)
            font.setHinting(skia.FontHinting.kNone)
            for glyph, (gx, gy) in zip(run.glyphs, run.points, strict=True):
                outline = font.getPath(glyph)
                if outline is not None:
                    path.addPath(outline, x + gx, gy)
            x += run.advance
        return path


@cache
def font_pack(name: str) -> FontPack:
    return FontPack(name)
