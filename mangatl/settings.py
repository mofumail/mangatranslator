"""Settings: one typed object that describes how pages are drafted and lettered.

The defaults are the studio's; `--set` overrides them, and every page document keeps the settings
it was made with. What isn't a choice (thresholds, model inputs) is a constant beside its use.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from mangatl.typeset.style import LetterStyle

ROOT = Path(__file__).resolve().parent.parent
FONTS_DIR = ROOT / "fonts"

# The style sheet new projects start with: lettering in capitals, as in English manga
PRESETS = {
    "dialogue": LetterStyle(font="CC Wild Words", caps=True),
    "shout": LetterStyle(font="CC Wild Words", caps=True, bold=True, scale=1.3),
    "thought": LetterStyle(font="CC Wild Words", caps=True, italic=True),
    "whisper": LetterStyle(font="CC Wild Words", caps=True, scale=0.85),
    "narration": LetterStyle(font="Anime Ace", caps=True),
    "sfx": LetterStyle(font="Bangers", caps=True),
}


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RuntimeSettings(_Section):
    # VRAM the models may hold (MB; None: whatever is free). Idle models are unloaded to stay
    # under it, e.g. to leave room for a game or a local model driving the studio.
    vram_budget_mb: float | None = Field(default=None, ge=0)


class OcrSettings(_Section):
    # Pages that print a Chinese translation next to the Japanese: the Chinese block is erased
    # and left untranslated, unless this is set
    keep_other_language: bool = False


class BubbleText(_Section):
    font: str = "Comic Neue"  # a font pack in fonts/, for text whose style names none


class OutsideText(_Section):
    font: str = "Bangers"


class TypesettingSettings(_Section):
    bubbles: BubbleText = BubbleText()
    outside: OutsideText = OutsideText()
    # Sound effects: keep the artist's lettering with an English label beside it, or redraw
    sfx: Literal["label", "redraw"] = "label"
    # The chapter's style sheet: named lettering that regions refer to (Region.style). "dialogue"
    # applies to bubbles, "outside" to text on the art and "sfx" to a sound in a bubble unless a region
    # names another preset.
    presets: dict[str, LetterStyle] = PRESETS
    base_size: float | None = Field(default=None, gt=0)  # the chapter's dialogue size (px); None: per page
    synthetic_styles: bool = True  # bold / italic drawn from the regular font when a pack lacks them
    em_dash: bool = True  # "--" becomes an em dash and dashes are drawn as such (else as hyphens)
    grow_short_text: bool = True  # short text left small in a big bubble is lettered bigger
    hyphenate_before_scaling: bool = False  # break long words before making the text smaller
    # A bubble too narrow for a word, so its text would come out small, gets the word broken with a
    # hyphen, names included (typeset.layout)
    hyphenate_narrow: bool = True
    # Text that would still come out small in its bubble is set closer to the outline (typeset.page)
    tighten_narrow: bool = True


class OutputSettings(_Section):
    png_compression: int = Field(default=2, ge=0, le=6)


class Settings(_Section):
    runtime: RuntimeSettings = RuntimeSettings()
    ocr: OcrSettings = OcrSettings()
    typesetting: TypesettingSettings = TypesettingSettings()
    output: OutputSettings = OutputSettings()

    def updated(self, changes: dict[str, Any]) -> Settings:
        """A validated copy with changes given as dotted paths: {"typesetting.sfx": "redraw"}."""
        data = self.model_dump()
        for path, value in changes.items():
            *sections, name = path.split(".")
            node: Any = data
            for section in sections:
                node = node.get(section) if isinstance(node, dict) else None
            if not isinstance(node, dict) or name not in node:
                raise KeyError(f"unknown setting {path!r}")
            node[name] = value
        return Settings.model_validate(data)

    def overridden(self, assignments: list[str]) -> Settings:
        """With `--set path=value` assignments applied (a value is JSON when it parses as such)."""
        changes = {}
        for a in assignments:
            path, eq, raw = a.partition("=")
            if not eq:
                raise ValueError(f"--set expects path=value, got {a!r}")
            try:
                changes[path.strip()] = json.loads(raw)
            except json.JSONDecodeError:
                changes[path.strip()] = raw
        return self.updated(changes)
