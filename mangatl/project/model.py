"""The page document: everything known about one page, shared by drafting, the studio and the
agent.

A page holds its images (as differences from the source file) and its regions, in reading order. A
region is one piece of text, a speech bubble or text on the art, with a stable id that is never
reused: its place in the reading order may change while the region underneath stays the same.

The same Region is worked on and stored. While a page is worked on (mangatl.pipeline.work) its
masks are arrays the size of the page (uint8, 0 / 255); in the project file they are references to
blobs (`map_masks` swaps one for the other).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Annotated, Any, Literal

from pydantic import BeforeValidator, TypeAdapter

from mangatl.settings import Settings
from mangatl.typeset.style import LetterStyle

Box = tuple[int, int, int, int]
Color = tuple[int, ...]


@dataclass(frozen=True)
class MaskRef:
    """A mask stored as a 1-bit PNG of its bounding crop, placed at (x, y) on a page of `size`."""

    blob: str  # sha256 of the PNG
    x: int
    y: int
    size: tuple[int, int]


_REF = TypeAdapter(MaskRef)
Mask = Annotated[Any, BeforeValidator(lambda v: _REF.validate_python(v) if isinstance(v, dict) else v)]


@dataclass(frozen=True)
class Patch:
    """Pixels that differ from a base image: a PNG crop pasted at (x, y) through `mask` (a 1-bit
    PNG of the pixels that changed; the crop's other pixels are blank, so they cost nothing)."""

    blob: str
    x: int
    y: int
    mask: str | None = None  # None: the whole crop


@dataclass
class Cleaning:
    """How a speech bubble was cleaned; its text is drawn inside `mask`."""

    mask: Mask
    color: Color  # what it was filled with (BGR)
    is_colored: bool = False
    text_color_bgr: Color | None = None


@dataclass
class Fill:
    """A solid fill over the source lettering, painted with the translation."""

    color: Color
    keep_out: Mask | None = None  # what it must not cover: bubbles, art in the box


@dataclass
class OnArt:
    """What text on the art (outside the bubbles) carries beyond a bubble's fields."""

    detected: Box  # the detection, before its box grew for rendering
    text_color: Color  # the source lettering's (RGB)
    tilt: float = 0.0  # degrees, clockwise
    fill: Fill | None = None  # None: inpainted


@dataclass
class Region:
    bbox: Box
    id: str = ""  # stable, never reused within the page
    confidence: float = 1.0
    label: str | None = None  # detector class
    panel: int | None = None
    mask: Mask | None = None  # a bubble's outline, as detected
    neighbors: list[Box] = field(default_factory=list)  # bubbles conjoined with this one
    cleaning: Cleaning | None = None  # None: text on the art, or a bubble that couldn't be cleaned
    art: OnArt | None = None  # None: a bubble
    ocr: str = ""
    ocr_alt: str | None = None  # the other OCR pass's read, when the two disagree
    glyph: tuple[float, int] | None = None  # the source lettering's size, and the parts it was read from
    translation: str = ""
    style: LetterStyle | None = None  # lettering beyond the automatic fit (mangatl.typeset.style)
    speaker: str | None = None
    dismissed: str | None = None  # why it isn't text (a false detection): drawn as the original art
    link: str | None = None  # regions sharing a link are one sentence split across bubbles

    @property
    def kind(self) -> Literal["bubble", "outside"]:
        return "outside" if self.art else "bubble"

    @property
    def inside(self) -> Mask:
        """A bubble's inside: as cleaned, else as detected."""
        return self.cleaning.mask if self.cleaning else self.mask


@dataclass
class Source:
    path: str  # where the image was read from
    blob: str  # the file's bytes, as read
    crop: Box | None = None  # a strip's section: this part of the image


@dataclass
class Page:
    id: str  # the source path relative to the project's folder ("<id>#<n>": a strip's section)
    source: Source
    settings: Settings
    erased: list[Patch] = field(default_factory=list)  # text on the art erased from the source
    cleaned: list[Patch] = field(default_factory=list)  # ...and the bubbles: what text is drawn on
    regions: list[Region] = field(default_factory=list)  # in reading order
    next_region: int = 1
    panels: list[Box] = field(default_factory=list)
    dialogue_size: int | None = None  # the size cap of its bubbles' text (px)
    glyph_size: float | None = None  # the source lettering's typical size (None: not measured)
    sections: list[str] = field(default_factory=list)  # a long strip: the pages of its sections
    output: str | None = None  # where the rendered page is written

    def region(self, region_id: str) -> Region:
        return next(r for r in self.regions if r.id == region_id)


_PAGE = TypeAdapter(Page)


def to_json(page: Page, indent: int | None = None) -> str:
    return _PAGE.dump_json(page, exclude_none=True, indent=indent).decode()


def from_json(doc: str) -> Page:
    return _PAGE.validate_json(doc)


_MASKS = {"mask", "keep_out"}


def map_masks[T](node: T, swap: Callable[[Any], Any]) -> T:
    """A copy of a region with `swap` applied to every mask in it."""
    changes = {}
    for f in fields(node):  # type: ignore[arg-type]
        value = getattr(node, f.name)
        if f.name in _MASKS and value is not None:
            changes[f.name] = swap(value)
        elif is_dataclass(value):
            changes[f.name] = map_masks(value, swap)
    return replace(node, **changes)  # type: ignore[type-var]
