"""How one region's text is lettered, beyond the automatic fit: font, size, case, emphasis,
alignment, spacing, rotation, colour, outline and placement.

A region's style (Region.style in the page document) names a preset of the chapter's style sheet
(typesetting.presets) and overrides any of its fields; unset fields fall through to the preset,
then to the automatic lettering. A region without a style renders exactly as before.

    LetterStyle(preset="shout")                       # the sheet's shout lettering
    LetterStyle(preset="dialogue", scale=1.2, align="left")
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

HEX = r"^#[0-9a-fA-F]{6}$"
# A bubble's text under this share of its size cap (the source dialogue's size) reads as crowded:
# long words are then broken with a hyphen (typeset.layout), and what is still small is a problem
# for the letterer (studio.workspace)
SMALL_TEXT = 0.75
_SOUND = re.compile(r"[゠-ヿ\W]*[ァ-ヺ][゠-ヿ\W]*[ァ-ヺ][゠-ヿ\W]*")  # two or more katakana, no other letters


class LetterStyle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preset: str | None = None  # a preset of the chapter's style sheet
    font: str | None = None  # font pack in fonts/
    size: float | None = Field(default=None, gt=0)  # the largest size (px) the text is fitted at
    scale: float | None = Field(default=None, gt=0)  # ...or that size relative to the page's dialogue size
    caps: bool | None = None  # set in capitals
    bold: bool | None = None  # the whole text bold (spans: **...** in the text)
    italic: bool | None = None  # the whole text italic (spans: *...*)
    align: Literal["center", "left", "right"] | None = None
    line_spacing: float | None = Field(default=None, gt=0)  # multiple of the font's line height
    rotation: float | None = Field(default=None, ge=-180, le=180)  # degrees, clockwise
    # "stacked": one letter per line, as big as the area allows (unless size / scale), the way a
    # word drawn in a tall column is lettered; "horizontal" (the default) undoes a preset's
    layout: Literal["horizontal", "stacked"] | None = None
    color: str | None = Field(default=None, pattern=HEX)  # text colour, "#rrggbb"
    outline: float | None = Field(default=None, ge=0)  # outline width in px (0: none)
    outline_color: str | None = Field(default=None, pattern=HEX)
    # a solid rectangle of this colour under text on the art: its `box`, else what the source
    # lettering covered (set when drafting for text on dark plates)
    backing: str | None = Field(default=None, pattern=HEX)
    box: tuple[int, int, int, int] | None = (
        None  # the text area on the page (x1, y1, x2, y2), not the bubble's
    )
    offset: tuple[float, float] | None = None  # move the text block by (dx, dy) px
    padding: float | None = Field(default=None, ge=0)  # margin to the bubble's edge (px)
    # break a word too long for its line with a hyphen ("APOTHE-/CARY") where the text would come out
    # small without; the studio does it in bubbles (typesetting.hyphenate_narrow), as letterers avoid
    # it elsewhere. true: also on the art; false: never
    hyphenate: bool | None = None

    def over(self, base: LetterStyle | None) -> LetterStyle:
        """This style on top of `base`: fields set here win."""
        if base is None:
            return self
        return base.model_copy(update=self.model_dump(exclude_none=True))


def default_preset(kind: str, speaker: str | None, source: str = "") -> str:
    """The preset of a region that names none: "dialogue" for what somebody says, in a bubble or
    drawn on the art; "outside" for the rest of the text on the art (sound effects), "sfx" for a
    sound in a bubble: katakana nobody says."""
    if speaker:
        return "dialogue"
    return "outside" if kind == "outside" else "sfx" if _SOUND.fullmatch(source) else "dialogue"


def resolve(
    own: LetterStyle | None,
    presets: dict[str, LetterStyle],
    kind: str,
    speaker: str | None = None,
    source: str = "",
) -> LetterStyle:
    """The style a region renders with: its own fields over its preset (or the default one, when the
    sheet has it; a sheet without "sfx" letters a sound in a bubble as dialogue)."""
    own = own or LetterStyle()
    preset = own.preset or default_preset(kind, speaker, source)
    return own.over(presets.get(preset) or (presets.get("dialogue") if preset == "sfx" else None))


def styled_text(text: str, style: LetterStyle, em_dash: bool) -> str:
    """The text as drawn: "--" as an em dash (without em_dash, dashes as hyphens, which wrap better),
    capitals, whole-text emphasis (unless the text marks its own spans)."""
    text = re.sub(r"(?<!-)--(?!-)", "—", text) if em_dash else text.replace("—", "-")
    if style.caps:
        text = text.upper()
    if "*" not in text:
        marker = "***" if style.bold and style.italic else "**" if style.bold else "*" if style.italic else ""
        if marker:
            text = "\n".join(f"{marker}{line}{marker}" if line.strip() else line for line in text.split("\n"))
    return text


def is_dark(color: tuple[int, ...]) -> bool:
    """Whether text on this colour (RGB) is white rather than black."""
    r, g, b = color[:3]
    return 0.299 * r + 0.587 * g + 0.114 * b < 128


def rgb(color: str | None) -> tuple[int, int, int] | None:
    if color is None:
        return None
    return int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
