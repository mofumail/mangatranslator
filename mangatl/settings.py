"""Settings: one typed object that describes how pages are drafted and lettered.

The studio builds it (its defaults plus `--set` overrides), each page's project document keeps
the settings it was drafted with (secrets excluded), and the pipeline reads nothing else: no
environment switches, no flag chains. Sections follow the pipeline stages.

Runtime-only state (the engine's models) lives in a private attribute that is never serialised.
The Hugging Face token is resolved from the environment at load time and excluded from every
dump.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from mangatl.typeset.style import LetterStyle

ROOT = Path(__file__).resolve().parent.parent
FONTS_DIR = ROOT / "fonts"


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class RuntimeSettings(_Section):
    """How the process runs; does not change what the pages look like."""

    models_dir: Path = ROOT / "models"
    device: Literal["auto", "cpu"] = "auto"
    hf_cache: bool = False  # load Hugging Face models from the default HF cache
    hf_token: str = Field(default="", exclude=True, repr=False)  # gated downloads; from HF_TOKEN / token file
    # VRAM the pipeline's models may hold (MB; None: whatever is free). Idle models are unloaded
    # to stay under it, e.g. to leave room for a game or a local model driving the studio.
    vram_budget_mb: float | None = Field(default=None, ge=0)
    verbose: bool = False


class OutsideTextDetection(_Section):
    """Text outside speech bubbles (narration, sound effects, signs)."""

    enabled: bool = True
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    text_free_only: bool = False  # use only the RT-DETR text_free class as source
    # Letters the text segmentation model finds outside bubbles and boxes, kept where the
    # detector confirms them on crops
    recover_missed_text: bool = True
    cover_with_bubbles: bool = True  # grow bubble boxes to fully cover detected text
    filter_page_numbers: bool = True  # small text in a page margin that reads as a number is left as drawn
    page_filter_margin: float = Field(default=0.1, ge=0.0, le=0.3)
    page_filter_min_area: float = Field(default=0.05, ge=0.0, le=0.2)
    min_area_ignore_ratio: float = Field(default=0.0, ge=0.0, le=0.05)
    bbox_expansion_width: float = Field(default=0.1, ge=0.0, le=1.0)
    bbox_expansion_height: float = Field(default=0.1, ge=0.0, le=1.0)
    text_box_proximity_ratio: float = Field(default=0.02, ge=0.01, le=0.1)  # share of the shorter image side


class DetectionSettings(_Section):
    bubble_model: Literal["yolo_1", "yolo_2"] = "yolo_2"
    confidence: float = Field(default=0.6, ge=0.1, le=1.0)
    conjoined: bool = True  # RT-DETR detector for conjoined bubbles
    conjoined_confidence: float = Field(default=0.35, ge=0.1, le=1.0)
    panel_sorting: bool = True  # reading order by panels
    panel_confidence: float = Field(default=0.25, ge=0.05, le=1.0)
    reading_direction: Literal["rtl", "ltr"] = "rtl"
    outside_text: OutsideTextDetection = Field(default_factory=lambda: OutsideTextDetection())


class OcrSettings(_Section):
    source_language: str = "Japanese"
    method: Literal["manga-ocr", "paddleocr-vl-1.6"] = "manga-ocr"
    upscale: Literal["model", "model_lite", "lanczos", "none"] = "model_lite"  # small crops
    bubble_min_side: int = Field(default=128, ge=64, le=512)
    outside_min_side: int = Field(default=128, ge=64, le=512)
    whiteout_neighbors: bool = True  # blank neighbouring bubbles in conjoined crops
    # Pages that print a Chinese translation next to the Japanese: the Chinese block is erased
    # and left untranslated, unless this is set
    keep_other_language: bool = False


class CleaningSettings(_Section):
    threshold: int = Field(default=200, ge=0, le=255)
    otsu: bool = False
    auto_threshold: bool = True
    roi_shrink_px: int = Field(default=5, ge=0, le=10)
    # SAM-TS-L text segmentation; off, fills miss edge-hugging text and erase all ink enclosed
    # by paper (blush lines, frames), tilt and text colour fall back to ink heuristics
    text_segmentation: bool = True
    inpaint_colored_bubbles: bool = True  # only while outside-text detection is on
    inpainter: Literal["lama_manga", "opencv", "none"] = "lama_manga"
    luminance_correction: bool = True  # match inpainted patches to their surroundings
    seed: int = 1  # -1 = random


class TextStyle(_Section):
    """Lettering of one kind of text."""

    font: str  # font pack name in fonts/, or a folder path
    max_font_size: int
    min_font_size: int
    line_spacing: float = 1.0
    ligatures: bool = False
    padding: float = 4.0
    vertical_line_spacing: float = 1.0  # a stacked layout's (LetterStyle.layout) line spacing
    vertical_font_size: float = 1.0

    @property
    def font_dir(self) -> str:
        p = Path(self.font)
        return str(p if p.is_dir() else FONTS_DIR / self.font)


class BubbleText(TextStyle):
    font: str = "Comic Neue"
    max_font_size: int = 32
    min_font_size: int = 8
    auto_font_size: bool = True  # size to the page's source lettering


class OutsideText(TextStyle):
    font: str = "Bangers"
    max_font_size: int = 64
    min_font_size: int = 10
    outline_ratio: float = 0.15  # outline around text on the art (and in colored bubbles)
    # Narrow/tall or tiny regions (vertical Japanese asides) may grow so English fits
    expansion_narrow: float = Field(default=2.0, ge=1.0, le=3.0)
    expansion_tiny: float = Field(default=1.0, ge=1.0, le=3.0)
    expansion_aspect_threshold: float = Field(default=0.4, ge=0.05, le=1.0)
    expansion_area_threshold: float = Field(default=0.005, ge=0.0, le=0.05)
    follow_tilt: bool = True
    max_tilt: float = 20.0
    min_tilt: float = 3.0
    tilt_confidence: float = 0.5


class TypesettingSettings(_Section):
    target_language: str = "English"  # hyphenation patterns, vertical stacking for CJK
    bubbles: BubbleText = Field(default_factory=lambda: BubbleText())
    outside: OutsideText = Field(default_factory=lambda: OutsideText())
    hyphenate_before_scaling: bool = True
    hyphenation_min_word_length: int = Field(default=8, ge=4, le=10)
    badness_exponent: float = Field(default=3.0, ge=2.0, le=4.0)
    supersampling: int = Field(default=4, ge=1, le=16)
    detach_trailing_punctuation: bool = True
    # Sound effects: keep the artist's lettering with an English label beside it, or redraw
    sfx: Literal["label", "redraw"] = "label"
    # The chapter's style sheet: named lettering that regions refer to (Region.style). "dialogue"
    # applies to bubbles and "outside" to text on the art unless a region names another preset.
    presets: dict[str, LetterStyle] = Field(default_factory=dict)
    base_size: float | None = Field(default=None, gt=0)  # the chapter's dialogue size (px); None: per page
    synthetic_styles: bool = False  # bold / italic drawn from the regular font when a pack lacks them
    em_dash: bool = False  # "--" becomes an em dash and dashes are drawn as such (else as hyphens)
    # Short text left small in a big bubble is lettered bigger (typeset.page._grow_short_text)
    grow_short_text: bool = False
    # A bubble too narrow for a word, so its text would come out small, gets the word broken with a
    # hyphen, names included (typeset.layout.find_optimal_layout)
    hyphenate_narrow: bool = False


class OutputSettings(_Section):
    format: Literal["auto", "png", "jpeg"] = "png"
    jpeg_quality: int = Field(default=95, ge=1, le=100)
    png_compression: int = Field(default=2, ge=0, le=6)


class PreprocessingSettings(_Section):
    upscale: bool = False  # upscale source pages before processing
    upscale_factor: float = Field(default=2.0, ge=1.0, le=8.0)
    upscale_model: Literal["model", "model_lite"] = "model_lite"
    auto_scale: bool = True  # scale kernels and font sizes to the page size (relative to 1 MP)
    processing_scale: float = 1.0  # the fixed scale when auto_scale is off
    split_long_strips: bool = True  # webtoons: drafted section by section


class Settings(_Section):
    runtime: RuntimeSettings = Field(default_factory=lambda: RuntimeSettings())
    detection: DetectionSettings = Field(default_factory=lambda: DetectionSettings())
    ocr: OcrSettings = Field(default_factory=lambda: OcrSettings())
    cleaning: CleaningSettings = Field(default_factory=lambda: CleaningSettings())
    typesetting: TypesettingSettings = Field(default_factory=lambda: TypesettingSettings())
    output: OutputSettings = Field(default_factory=lambda: OutputSettings())
    preprocessing: PreprocessingSettings = Field(default_factory=lambda: PreprocessingSettings())

    _models: Any = PrivateAttr(default=None)

    # --- runtime-only state -------------------------------------------------------------
    @property
    def verbose(self) -> bool:
        return self.runtime.verbose

    @property
    def models(self):
        """The engine's models this run calls (mangatl.engine.Models), attached by whoever runs
        it: with_models()."""
        if self._models is None:
            raise RuntimeError("no engine attached to these settings (Settings.with_models)")
        return self._models

    def with_models(self, models) -> Settings:
        """A copy whose pipeline calls go to `models` (an engine at a priority)."""
        new = self.model_copy()
        new._models = models
        return new

    @property
    def device(self):
        """The torch device the engine runs models on."""
        return self.models.device

    # --- persistence --------------------------------------------------------------------
    def resolve_secrets(self) -> Settings:
        """Fill secrets from the environment (they are never stored)."""
        if not self.runtime.hf_token:
            token = os.environ.get("HF_TOKEN", "")
            if not token:
                token_file = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "token"
                if token_file.is_file():
                    token = token_file.read_text().strip()
            self.runtime.hf_token = token
        return self

    def to_json(self) -> str:
        return self.model_dump_json(indent=1)

    def updated(self, **changes: Any) -> Settings:
        """Copy with changes given as dotted paths, e.g. updated(**{"typesetting.sfx": "redraw"}).
        A cheap nested copy (runtime state carried over, values not re-validated); use
        validated() for values from users."""
        new: BaseModel = self
        for dotted, value in changes.items():
            new = _with_path(new, dotted.split("."), value, dotted)
        return cast(Settings, new)

    def validated(self) -> Settings:
        """Re-validate every value (e.g. after --set), keeping secrets and runtime state."""
        new = type(self).model_validate(self.model_dump())
        new.runtime.hf_token = self.runtime.hf_token
        new._models = self._models
        return new

    def overridden(self, assignments: list[str]) -> Settings:
        """With `--set path=value` assignments applied (a value is parsed as JSON when it can
        be, else taken as a string), validated."""
        changes: dict[str, Any] = {}
        for a in assignments:
            if "=" not in a:
                raise ValueError(f"--set expects path=value, got {a!r}")
            path, raw = a.split("=", 1)
            try:
                changes[path.strip()] = json.loads(raw)
            except json.JSONDecodeError:
                changes[path.strip()] = raw
        return self.updated(**changes).validated() if changes else self


def _with_path(model: BaseModel, path: list[str], value: Any, dotted: str) -> BaseModel:
    head, *rest = path
    if head not in type(model).model_fields:
        raise KeyError(f"unknown setting {dotted!r}")
    if rest:
        value = _with_path(getattr(model, head), rest, value, dotted)
    return model.model_copy(update={head: value})
