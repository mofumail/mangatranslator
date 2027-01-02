"""Reading a page's regions: manga-ocr and Hayai OCR together.

- Bubbles: both read the bubble's crop. Hayai matches manga-ocr on regular dialogue (OpenMantra
  ground truth: 0.9% character error rate for both) but reads hand-drawn moans that manga-ocr turns
  into unrelated words ("ぅ" -> "そして、"); when one read contains the other the longer is kept.
- Text on the art: manga-ocr squashes its input to 224x224, so a narration block with many lines
  turns into a few pixels per glyph and it "reads" fluent but invented text. Instead, as
  manga-image-translator and BallonsTranslator do, the text lines are detected on the whole page
  (mangatl.ml.text_lines), and Hayai, which keeps a crop's aspect ratio, reads each line. Regions
  with fewer lines (sound effects, short asides) are read whole: Hayai was trained on onomatopoeia.
- Pages carrying both the Japanese and a Chinese translation of it: the Chinese block is skipped
  (erased, not translated), unless ocr.keep_other_language is set.
"""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from mangatl.common.boxes import clip
from mangatl.common.images import to_bgr
from mangatl.common.log import log_message
from mangatl.engine import Model, Models
from mangatl.ml.text_lines import TextLine
from mangatl.ocr import reads
from mangatl.project.model import Box, Region

if TYPE_CHECKING:
    from mangatl.pipeline.work import WorkPage

MIN_SIDE = 128  # px: smaller crops are upscaled to it (never downscaled: the models read full size)
MIN_LINES = 2  # regions with at least this many detected lines are read line by line
LIST_SEP = " / "  # line breaks the translator keeps (chat comments, credits, status screens)
SKIPPED, FAILED = "(no text)", "[OCR FAILED]"


# ------------------------------------------------------------------ crops
def _upscaled(crop: Image.Image, models: Models) -> Image.Image:
    if min(crop.size) >= MIN_SIDE:
        return crop
    while min(crop.size) < MIN_SIDE:
        with models.use(Model.UPSCALE) as net, torch.no_grad():
            pixels = torch.from_numpy(np.asarray(crop).astype(np.float32) / 255.0)
            out = net(pixels.permute(2, 0, 1)[None].to(models.engine.device))
            crop = Image.fromarray((out[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
    scale = MIN_SIDE / min(crop.size)
    size = (max(1, round(crop.width * scale)), max(1, round(crop.height * scale)))
    return crop if size == crop.size else crop.resize(size, Image.Resampling.LANCZOS)


def _prepared(crop: Image.Image, lossy: bool, models: Models) -> Image.Image:
    """A crop as the recognizers get it: upscaled, and through a JPEG when the source page was one
    (what the reads were tuned on)."""
    crop = _upscaled(crop.convert("RGB"), models)
    if not lossy:
        return crop
    _, data = cv2.imencode(".jpg", to_bgr(crop))
    return Image.open(io.BytesIO(data.tobytes())).convert("RGB")


def _bubble_crop(w: WorkPage, region: Region, masks: dict[Box, np.ndarray]) -> Image.Image:
    """The bubble (its box and all of its mask), its conjoined neighbours whited out."""
    x1, y1, x2, y2 = region.bbox
    own = masks[region.bbox]
    x, y, mw, mh = cv2.boundingRect(own)
    if mw and mh:
        x1, y1, x2, y2 = min(x1, x), min(y1, y), max(x2, x + mw), max(y2, y + mh)
    x1, y1, x2, y2 = box = clip((x1, y1, x2, y2), w.image.size)
    crop = np.array(w.image.crop(box).convert("RGB"))
    for neighbor in region.neighbors:
        if neighbor in masks:
            crop[(masks[neighbor][y1:y2, x1:x2] > 0) & (own[y1:y2, x1:x2] == 0)] = 255
    return Image.fromarray(crop)


def detection_crop(page: Image.Image, bbox: Box, detected: Box, lossy: bool, models: Models) -> Image.Image:
    """Text on the art as detected (the box it was grown to, when that is nothing)."""
    box = clip(detected, page.size)
    if box[2] <= box[0] or box[3] <= box[1]:
        box = clip(bbox, page.size)
    return _prepared(page.crop(box), lossy, models)


# ------------------------------------------------------------------ readers
def manga_ocr(crop: Image.Image, models: Models) -> str:
    try:
        with models.use(Model.MANGA_OCR) as manga_ocr:
            return manga_ocr(crop).strip()
    except Exception as e:
        log_message(f"manga-ocr failed: {e}", warn=True)
        return ""


def _hayai(crops: list[Image.Image], models: Models, max_new_tokens: int) -> list[str]:
    with models.use(Model.HAYAI) as hayai:
        return [t.strip() for t in hayai.read(crops, max_new_tokens=max_new_tokens)]


def _read_bubbles(w: WorkPage, bubbles: list[Region], models: Models) -> None:
    masks = {r.bbox: r.inside for r in w.regions if not r.art}
    crops = [_prepared(_bubble_crop(w, r, masks), w.lossy, models) for r in bubbles]
    first = [manga_ocr(crop, models) for crop in crops]
    for region, a, b in zip(bubbles, first, _hayai(crops, models, 160), strict=True):
        region.ocr = reads.pick_read(a, b)
        region.ocr_alt = reads.other_read(a, b, region.ocr)


def _read_on_art(w: WorkPage, region: Region, models: Models) -> None:
    assert region.art is not None
    page, box = w.original.convert("RGB"), region.art.detected
    lines = _reading_order([line for line in w.text_lines if _mostly_in(line, box)])
    region.ocr, region.ocr_alt = "", None
    if len(lines) >= MIN_LINES:
        crops = [page.crop(clip(_padded(line), page.size)) for line in lines]
        texts = [t for t in _hayai(crops, models, 160) if t]
        if reads.is_list(lines, texts):
            region.ocr = LIST_SEP.join(texts)
        else:
            cjk = sum(sum(reads.script_ratios(t)[1:]) for t in texts) > 0.5 * len(texts)
            region.ocr = ("" if cjk else " ").join(texts)
    elif box[2] - box[0] >= 4 and box[3] - box[1] >= 4:
        # A tight crop of a hand-drawn sound effect is misread (むに -> むり, ん -> き); a margin in
        # its mean color fixes most, but the read sometimes stops early (ドクッ -> ド)
        crop = page.crop(clip(box, page.size))
        fill = crop.resize((1, 1)).getpixel((0, 0))
        padded = ImageOps.expand(crop, int(max(crop.size) * 0.25), fill=fill)  # type: ignore[arg-type]
        a, b = _hayai([crop, padded], models, 64)
        region.ocr = reads.pick_read(a, b)
        region.ocr_alt = reads.other_read(a, b, region.ocr)
    if not region.ocr:
        region.ocr = manga_ocr(detection_crop(w.original, region.bbox, box, w.lossy, models), models)


def read(w: WorkPage, regions: list[Region]) -> None:
    """Read these regions of the page: their `ocr` and its doubt (`ocr_alt`). A block in
    another language beside the Japanese reads as SKIPPED: it is erased, not translated."""
    models = w.models
    if bubbles := [r for r in regions if not r.art]:
        _read_bubbles(w, bubbles, models)
    for region in regions:
        if region.art:
            _read_on_art(w, region, models)
        region.ocr = region.ocr or FAILED
    if not w.config.ocr.keep_other_language and any(reads.is_japanese(r.ocr) for r in regions):
        for region in regions:
            if reads.is_other_cjk(region.ocr):
                region.ocr = SKIPPED
    log_message("Read:\n" + "\n".join(f"  {r.id} ({r.kind}): {r.ocr}" for r in regions))


# ------------------------------------------------------------------ lines
def _mostly_in(line: TextLine, box: Box) -> bool:
    """Whether at least 60% of a line lies inside the region's box."""
    ix = max(0, min(box[2], line.x2) - max(box[0], line.x1))
    iy = max(0, min(box[3], line.y2) - max(box[1], line.y1))
    return ix * iy >= 0.6 * (line.x2 - line.x1) * (line.y2 - line.y1)


def _padded(line: TextLine) -> Box:
    pad = max(2, int(0.1 * line.thickness))
    return line.x1 - pad, line.y1 - pad, line.x2 + pad, line.y2 + pad


def _reading_order(lines: list[TextLine]) -> list[TextLine]:
    """One block's lines: columns right to left (vertical) or rows top to bottom. They are
    clustered into columns / rows first, so a column split in two by a gap is still read top to
    bottom before moving to the next column."""
    if not lines:
        return []
    vertical = sum(line.vertical for line in lines) * 2 >= len(lines)
    tolerance = 0.5 * float(np.median([line.thickness for line in lines]))

    def across(line: TextLine) -> float:
        return line.center[0 if vertical else 1]

    groups: list[list[TextLine]] = []
    for line in sorted(lines, key=across, reverse=vertical):
        if groups and abs(across(line) - np.mean([across(g) for g in groups[-1]])) <= tolerance:
            groups[-1].append(line)
        else:
            groups.append([line])
    return [line for g in groups for line in sorted(g, key=lambda line: line.center[1 if vertical else 0])]
