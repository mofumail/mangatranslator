"""Font packs: the folders of fonts/, one file per style, told apart by the files' names. Which
characters a font has, and text made drawable with it."""

from __future__ import annotations

import io
import re
import unicodedata
from functools import cache
from pathlib import Path
from typing import Any, NamedTuple

from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont

from mangatl.common.log import log_message
from mangatl.settings import FONTS_DIR
from mangatl.typeset.text import SYMBOLS

_BOLD = ("bold", "heavy", "black")
_ITALIC = ("italic", "oblique", "slanted", "inclined")
_REGULAR = ("regular", "normal", "roman", "medium")
# Words naming a weight or width other than the regular one
_SPECIFIC = ("light", "thin", "condensed", "expanded", "semi", "demi", "extra", "ultra", "book")

# Closest stand-ins for characters lettering fonts often lack, tried in order
_STAND_INS = {
    "–": ["-"],
    "―": ["—", "–", "--"],
    "〜": ["~"],
    "‘": ["'"],
    "’": ["'"],
    "“": ['"'],
    "”": ['"'],
}


def _named(file: Path, words: tuple[str, ...]) -> bool:
    return any(word in file.stem.lower() for word in words)


def _style(file: Path) -> str:
    bold, italic = _named(file, _BOLD), _named(file, _ITALIC)
    return "bold_italic" if bold and italic else "bold" if bold else "italic" if italic else "regular"


@cache
def font_files(pack: str) -> dict[str, Path]:
    """A pack's file per style it has ("regular" always, "bold", "italic", "bold_italic"); empty
    when there is no such pack."""
    files = sorted((FONTS_DIR / pack).glob("*.[ot]tf"), key=lambda f: len(f.name), reverse=True)
    if not pack or not files:
        return {}
    found: dict[str, Path] = {}
    for f in files:
        found.setdefault(_style(f), f)
    plain = [f for f in files if _style(f) == "regular"]
    # the one named so, else one that names no other weight, else whatever there is
    found["regular"] = min(
        plain or files, key=lambda f: 0 if _named(f, _REGULAR) else 2 if _named(f, _SPECIFIC) else 1
    )
    return found


def font_packs() -> dict[str, list[str]]:
    """The packs, and the styles each has."""
    names = sorted(p.name for p in FONTS_DIR.iterdir() if p.is_dir())
    return {name: sorted(files) for name in names if (files := font_files(name))}


class Font(NamedTuple):
    data: bytes  # the file, repaired
    chars: frozenset[int]
    cap_height: float  # of a capital's outline, in em (the font's own field is often wrong)
    features: dict[str, bool]  # HarfBuzz features to shape with


def _head(font: TTFont) -> Any:
    return font["head"]


@cache
def read_font(path: Path) -> Font:
    font = TTFont(path, fontNumber=0)
    chars = font.getBestCmap() or {}
    cap_height = 0.7
    if ord("H") in chars:
        glyphs = font.getGlyphSet()
        pen = BoundsPen(glyphs)
        glyphs[chars[ord("H")]].draw(pen)
        cap_height = (pen.bounds[3] - pen.bounds[1]) / _head(font).unitsPerEm

    def has(table: str, feature: str) -> bool:
        records = getattr(getattr(font.get(table), "table", None), "FeatureList", None)
        return records is not None and any(r.FeatureTag == feature for r in records.FeatureRecord)

    features = {"kern": has("GPOS", "kern"), "liga": False, "calt": has("GSUB", "calt")}
    return Font(_repaired(font, path), frozenset(chars), cap_height, features)


def _repaired(font: TTFont, path: Path) -> bytes:
    """The font's data without a corrupt kern table, and with its em set to 1000 when its letters
    are wider than they claim (Bangers is)."""
    changed = False
    if "kern" in font:
        try:
            _ = font["kern"].tables[0].kernTable  # type: ignore[attr-defined]
        except Exception:
            del font["kern"]
            changed = True
    m = (font.getBestCmap() or {}).get(ord("M"))
    if m and "glyf" in font and "hmtx" in font:
        overhang = 1.3 if _head(font).macStyle & 0b10 else 1.0  # italics lean out
        if getattr(font["glyf"][m], "xMax", 0) > font["hmtx"][m][0] * overhang:
            _head(font).unitsPerEm = 1000
            changed = True
    if not changed:
        return path.read_bytes()
    out = io.BytesIO()
    font.save(out)
    return out.getvalue()


def drawable(text: str, chars: frozenset[int]) -> str:
    """The text in characters the font or the symbol font has: what they lack is swapped for a
    stand-in (_STAND_INS; accented letters fall back to their plain form), else dropped."""
    if ord("~") not in chars:
        # A wave dash ("PLEASE~!", "Ahh~♡") has no good stand-in in the font: as "-" it reads as a
        # cut-off word. The symbol font has it, as the tilde operator
        text = re.sub(r"[~〜]+", lambda m: "∼" * min(len(m.group()), 2), text)
    out, dropped = [], set()
    for ch in text.replace("♡", "♥"):  # the outline heart is too thin next to lettering
        if ord(ch) in chars or ch in SYMBOLS or ch in " \n*":
            out.append(ch)
            continue
        plain = "".join(c for c in unicodedata.normalize("NFKD", ch) if not unicodedata.combining(c))
        options = [*_STAND_INS.get(ch, []), plain]
        stand_in = next((o for o in options if o and all(ord(c) in chars for c in o)), "")
        out.append(stand_in)
        if not stand_in:
            dropped.add(ch)
    if dropped:
        log_message(f"No glyphs for {' '.join(sorted(dropped))}: left out", show=True)
    return "".join(out)
