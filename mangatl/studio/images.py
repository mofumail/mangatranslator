"""The pictures agents look at: a page with its regions marked, the original beside the rendered
page, regions close up, the chapter side by side."""

from __future__ import annotations

import io
from collections import defaultdict
from collections.abc import Sequence
from typing import TYPE_CHECKING

from PIL import Image, ImageDraw, ImageFont

from mangatl.studio.book import StudioError
from mangatl.typeset.fonts import font_files, font_packs

if TYPE_CHECKING:
    from mangatl.studio.workspace import StudioProject

LAYERS = ("original", "cleaned", "rendered")
GRAY, WHITE = (128, 128, 128), (255, 255, 255)
BLUE, RED, ORANGE, MAGENTA = (90, 140, 230), (220, 40, 40), (230, 140, 20), (255, 0, 255)
OUTCOME_COLORS = {
    "fit": (46, 160, 67),
    "below_min_font": ORANGE,
    "kept_original_no_fit": RED,
    "kept_original": (140, 90, 200),
}
FLAG_COLORS = {"problem": RED, "hint": ORANGE, "untranslated": BLUE}

MAX_SIDE = 1568  # px: what an agent sees at full size
MAX_VIEW_REGIONS = 8
RULER_STEP = 100  # page px between ruler ticks (labelled every other tick)
CLOSEUP = 480  # px: a close-up's longer side
REVIEW_AREA = 450_000  # px per side: a 1125x1600 page at 562x800; a strip section stays readable
SHEET_COLS, SHEET_GAP = 6, 8


def _font(size: float):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", round(size))
    except OSError:
        return ImageFont.load_default()


def _resized(image: Image.Image, scale: float) -> Image.Image:
    size = max(1, round(image.width * scale)), max(1, round(image.height * scale))
    return image if size == image.size else image.resize(size, Image.Resampling.LANCZOS)


def fit(image: Image.Image, max_side: int) -> Image.Image:
    return _resized(image, min(1.0, max_side / max(image.size)))


def encode(image: Image.Image, quality: int = 88) -> bytes:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


# --- regions marked on a page ---------------------------------------------------------------------
class _Pen:
    """Draws on a scaled view of a page, in page pixels."""

    def __init__(self, image: Image.Image, page_size: Sequence[int]):
        self.sx, self.sy = image.width / page_size[0], image.height / page_size[1]
        self.draw = ImageDraw.Draw(image)

    def box(self, box: Sequence[float], color: tuple, width: int = 1) -> tuple[float, float]:
        x1, y1, x2, y2 = box[0] * self.sx, box[1] * self.sy, box[2] * self.sx, box[3] * self.sy
        self.draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
        return x1, y1

    def tag(self, at: tuple[float, float], text: str, color: tuple, font) -> None:
        left, top, right, bottom = self.draw.textbbox(at, text, font=font)
        self.draw.rectangle((left - 2, top - 2, right + 2, bottom + 2), fill=color)
        self.draw.text(at, text, fill=WHITE, font=font)

    def ruler(self, page_size: Sequence[int], width: int) -> None:
        """Ticks in page pixels along the top and left edges, so boxes for fix_regions and styles
        can be read off a scaled view."""
        font, long_tick = _font(max(11, width / 80)), max(8, round(width / 90))
        for axis, scale in enumerate((self.sx, self.sy)):
            for at in range(RULER_STEP, page_size[axis], RULER_STEP):
                labelled = at % (2 * RULER_STEP) == 0
                n, p = long_tick if labelled else long_tick // 2, at * scale
                self.draw.line((0, p, n, p) if axis else (p, 0, p, n), fill=MAGENTA, width=2)
                if labelled:
                    place = (n + 2, p - 6) if axis else (p + 2, n - 2)
                    self.draw.text(
                        place, str(at), fill=MAGENTA, font=font, stroke_width=2, stroke_fill="white"
                    )


def overlay(image: Image.Image, page_size: Sequence[int], regions: list[dict]) -> Image.Image:
    """Region boxes with their reading order and id, coloured by outcome, and the ruler."""
    image = image.convert("RGB")
    pen, font = _Pen(image, page_size), _font(max(14, image.width / 55))
    for r in regions:
        color = OUTCOME_COLORS.get(r["outcome"], (200, 200, 200)) if r["translation"] else BLUE
        at = pen.box(r["bbox"], color, max(2, round(image.width / 400)))
        pen.tag(at, f"{r['order']} {r['id']}", color, font)
    pen.ruler(page_size, image.width)
    return image


def _flag(region: dict) -> str | None:
    if region.get("dismissed"):
        return None
    if not region["translation"]:
        return "untranslated"
    return "problem" if region.get("problem") else "hint" if region.get("hint") else None


def review_image(project: StudioProject, page_id: str) -> tuple[Image.Image, dict[str, list[str]]]:
    """The original beside the rendered page at a reviewing size: on the original every region
    boxed with its reading order and id, and the ruler; on the rendered side the regions that need
    a look (red problem, orange hint, blue untranslated). One image for lettering a page and for
    checking it."""
    info = project.page_info(page_id)
    original, rendered = (project.image(page_id, layer) for layer in ("original", "rendered"))
    w, h = rendered.size
    scale = min(1.0, (REVIEW_AREA / (w * h)) ** 0.5, MAX_SIDE / h)
    original, rendered = _resized(original, scale), _resized(rendered, scale)
    pen, flags = _Pen(rendered, info["size"]), defaultdict(list)
    for r in info["regions"]:
        if flag := _flag(r):
            flags[flag].append(r["id"])
            pen.tag(pen.box(r["bbox"], FLAG_COLORS[flag], 2), r["id"], FLAG_COLORS[flag], _font(14))
    return _grid([[overlay(original, info["size"], info["regions"]), rendered]], 10), dict(flags)


# --- images put together --------------------------------------------------------------------------
def _grid(rows: list[list[Image.Image]], gap: int) -> Image.Image:
    """Images in rows from the top left, on gray."""
    widths = [sum(im.width for im in row) + gap * (len(row) - 1) for row in rows]
    heights = [max(im.height for im in row) for row in rows]
    out = Image.new("RGB", (max(widths), sum(heights) + gap * (len(rows) - 1)), GRAY)
    y = 0
    for row, height in zip(rows, heights, strict=True):
        x = 0
        for im in row:
            out.paste(im, (x, y))
            x += im.width + gap
        y += height + gap
    return out


def side_by_side(images: list[Image.Image], labels: list[str], max_side: int = 900) -> Image.Image:
    """Images in a row, each under its label; small ones are enlarged, up to 3x."""
    label_h, gap = 22, 10
    width = sum(im.width for im in images) + gap * (len(images) - 1)
    scale = min(max_side / max(width, *(im.height for im in images)), 3.0)
    captioned = []
    for im, label in zip(images, labels, strict=True):
        im = _resized(im, scale)
        out = Image.new("RGB", (im.width, im.height + label_h), GRAY)
        out.paste(im, (0, label_h))
        ImageDraw.Draw(out).text((4, 2), label, fill=WHITE, font=_font(16))
        captioned.append(out)
    return _grid([captioned], gap)


def crop_around(image: Image.Image, boxes: list[Sequence[float]], pad: int = 16) -> Image.Image:
    x1, y1, x2, y2 = (f(b[k] for b in boxes) for k, f in enumerate((min, min, max, max)))
    box = max(0, x1 - pad), max(0, y1 - pad), min(image.width, x2 + pad), min(image.height, y2 + pad)
    return image.crop(box).convert("RGB")


def _shelves(tiles: list[Image.Image], width: int = MAX_SIDE) -> Image.Image:
    """Tiles of all sizes in rows, as many side by side as fit."""
    rows: list[list[Image.Image]] = [[]]
    for tile in tiles:
        if rows[-1] and sum(im.width + 10 for im in rows[-1]) + tile.width > width:
            rows.append([])
        rows[-1].append(tile)
    return fit(_grid(rows, 10), MAX_SIDE)


def closeups(
    project: StudioProject,
    regions: list[tuple[str, str]],
    layers: Sequence[str] = ("original", "rendered"),
    zoom: float = 1.0,
    boxes: bool = False,
) -> list[Image.Image]:
    """Regions ((page, id) each) close up, with some context, in each layer side by side, up to
    MAX_VIEW_REGIONS to an image; `boxes` draws the region's box (blue) and where its text landed
    (green)."""
    if not layers or set(layers) - set(LAYERS):
        raise StudioError(f"layers are {', '.join(map(repr, LAYERS))}")
    tiles, several = [], len({page for page, _ in regions}) > 1
    for page_id in dict.fromkeys(page for page, _ in regions):
        info = project.page_info(page_id)
        images = {layer: project.image(page_id, layer) for layer in layers}
        outcomes = project.page(page_id).get("outcomes") or {}
        by_id = {r["id"]: r for r in info["regions"]}
        for rid in [rid for page, rid in regions if page == page_id]:
            box, text_box = by_id[rid]["bbox"], outcomes.get(rid, {}).get("text_box")
            pad = max(16, round(0.15 * max(box[2] - box[0], box[3] - box[1])))
            crops = []
            for layer, image in images.items():
                if boxes:
                    image = image.copy()
                    pen = _Pen(image, info["size"])
                    pen.box(box, (60, 120, 255))
                    if layer == "rendered" and text_box:
                        pen.box(text_box, (40, 180, 70))
                crops.append(crop_around(image, [box, text_box] if text_box else [box], pad))
            name = f"{page_id} {rid}" if several else rid
            labels = [name, *layers[1:]]
            tiles.append(side_by_side(crops, labels, max_side=round(CLOSEUP * max(0.5, min(zoom, 3.0)))))
    return [_shelves(tiles[k : k + MAX_VIEW_REGIONS]) for k in range(0, len(tiles), MAX_VIEW_REGIONS)]


def boxes_view(project: StudioProject, page_id: str, boxes: list[list[int]]) -> Image.Image:
    """Boxes that were cleaned, close up: the original beside the rendered page."""
    pages, labels = (
        [project.image(page_id, layer) for layer in ("original", "rendered")],
        ["original", "rendered"],
    )
    return _shelves(
        [side_by_side([crop_around(p, [b]) for p in pages], labels, max_side=CLOSEUP) for b in boxes]
    )


def contact_sheet(
    project: StudioProject, pages: list[str], layer: str = "original", per_image: int = 12
) -> list[Image.Image]:
    """The pages side by side, `per_image` per image (12: thumbnails, the chapter's layout at a
    glance; 3: big enough to read faces and follow the action), each drafted page's regions
    labelled by id, above them where the lettering is to be read (the rendered layer: only regions
    with a problem, red, or a hint, orange, are boxed there; the text itself is in get_script)."""
    per_image = max(1, min(per_image, 12))
    cols = min(per_image, SHEET_COLS)
    width = (MAX_SIDE - SHEET_GAP * (cols - 1)) // cols
    label_h = max(13, width // 28)
    font = _font(label_h)
    thumbs = []
    for page_id in pages:
        image = project.image(page_id, layer)
        thumb = _resized(image, width / image.width)
        pen = _Pen(thumb, image.size)
        for r in project.page_info(page_id)["regions"] if project.is_drafted(page_id) else []:
            color, at = (140, 140, 140) if r.get("dismissed") else BLUE, [v * pen.sx for v in r["bbox"][:2]]
            if layer == "rendered":
                if r.get("dismissed"):
                    continue
                if flag := _flag(r):
                    color = FLAG_COLORS[flag]
                    pen.box(r["bbox"], color)
                at[1] = max(0, at[1] - label_h - 3)
            else:
                pen.box(r["bbox"], color)
            pen.draw.text(
                (at[0] + 1, at[1]), r["id"], fill=color, font=font, stroke_width=2, stroke_fill=WHITE
            )
        titled = Image.new("RGB", (width, thumb.height + 20))
        titled.paste(thumb, (0, 20))
        ImageDraw.Draw(titled).text((4, 2), f"{page_id}  {layer}", fill=WHITE, font=_font(15))
        thumbs.append(titled)
    sheets = [thumbs[k : k + per_image] for k in range(0, len(thumbs), per_image)]
    return [
        fit(_grid([sheet[k : k + cols] for k in range(0, len(sheet), cols)], SHEET_GAP), MAX_SIDE)
        for sheet in sheets
    ]


def font_samples(width: int = 900, height: int = 76) -> Image.Image:
    """One line of sample lettering per font pack, with the styles it has."""
    rows = []
    for name, styles in font_packs().items():
        row = Image.new("RGB", (width, height), "white")
        d = ImageDraw.Draw(row)
        d.text((10, 4), f"{name}  ({', '.join(styles)})", fill=(110, 110, 110), font=_font(14))
        face = ImageFont.truetype(str(font_files(name)["regular"]), 34)
        d.text((10, 26), "WHAT?! I'm not going... Hey, wait!", fill=(0, 0, 0), font=face)
        rows.append([row])
    return _grid(rows, 0)
