"""A page being worked on: its document with the masks as arrays, and its images. Drafting makes
one from a file, the studio loads one from the project; every stage changes it in place.

    w = load(project, "ch1/002.jpg", models)   # as drafting or the last edit left it
    read(w, [w.page.region("r7")])             # read one region again
    save(project, w, "edit")
"""

from __future__ import annotations

import io
import math
from collections.abc import Iterable
from dataclasses import dataclass, replace
from functools import cached_property, partial

import numpy as np
from PIL import Image

from mangatl.detect.glyphs import GlyphMap
from mangatl.engine import Model, Models
from mangatl.ml.text_lines import TextLine
from mangatl.pipeline.strip import TARGET_RATIO
from mangatl.project import blobs
from mangatl.project.model import Page, Region, map_masks
from mangatl.project.store import Project
from mangatl.settings import Settings


@dataclass
class WorkPage:
    page: Page  # its masks are arrays (uint8, 0 / 255) here
    models: Models
    original: Image.Image  # the source; every image is RGBA
    lossy: bool  # the source was a JPEG or the like
    image: Image.Image  # ...with the text on the art erased (bar flat fills: OnArt.fill)
    canvas: Image.Image | None = None  # ...and the bubbles cleaned: what text is drawn on

    @property
    def regions(self) -> list[Region]:
        return self.page.regions

    @property
    def config(self) -> Settings:
        return self.page.settings

    @property
    def scale(self) -> float:
        """The page's size against 1 MP, which kernels and font sizes are set for. A strip's
        sections share one (that of a nominal section), so the text stays the same size."""
        w, h = self.image.size
        return math.sqrt(TARGET_RATIO) * w / 1000 if self.page.source.crop else math.sqrt(w * h / 1_000_000)

    @cached_property
    def glyphs(self) -> GlyphMap:
        return GlyphMap(self.original, self.models)

    @cached_property
    def text_lines(self) -> list[TextLine]:
        with self.models.use(Model.TEXT_LINES) as detector:
            return detector.detect(self.original)

    def add(self, regions: Iterable[Region]) -> None:
        """Number new regions and put them last on the page."""
        for region in regions:
            region.id = f"r{self.page.next_region}"
            self.page.next_region += 1
            self.page.regions.append(region)


def opened(page: Page, data: bytes, models: Models) -> WorkPage:
    """A page as its source file (`data`) has it."""
    with Image.open(io.BytesIO(data)) as source:
        image, lossy = source.convert("RGBA"), source.format != "PNG" and not page.source.crop
    image = image.crop(page.source.crop) if page.source.crop else image
    return WorkPage(page, models, image, lossy, image)


def load(project: Project, page_id: str, models: Models) -> WorkPage:
    page = project.load_page(page_id)
    w = opened(page, project.get_blob(page.source.blob), models)
    w.image = blobs.apply_patches(project, w.original, page.erased)
    w.canvas = blobs.apply_patches(project, w.image, page.cleaned)
    page.regions = [map_masks(r, partial(blobs.get_mask, project)) for r in page.regions]
    return w


def save(project: Project, w: WorkPage, label: str | None = None) -> None:
    """Store the page. `label`: see Project.save_page."""
    known: dict[int, object] = {}  # regions share masks (OnArt.fill's)

    def put(mask: np.ndarray):
        if id(mask) not in known:
            known[id(mask)] = blobs.put_mask(project, mask)
        return known[id(mask)]

    with project.batch():
        page = replace(
            w.page,
            erased=blobs.diff_patches(project, w.original, w.image),
            cleaned=blobs.diff_patches(project, w.image, w.canvas or w.image),
            regions=[map_masks(r, put) for r in w.regions],
        )
        project.save_page(page, label)
