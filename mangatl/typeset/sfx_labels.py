"""Sound-effect labels (typesetting.sfx = "label").

Like a professional scanlation, keep the artist's sound-effect lettering and add a small outlined
English label beside it, instead of erasing it and drawing the English over the cleaned art.
"""

from __future__ import annotations

import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mangatl.common.boxes import Box, overlap
from mangatl.typeset.fonts import font_files

# Sound effects: source all kana (plus small-tsu, long marks, hearts, punctuation)
_KANA_SFX = re.compile(r"^[ぁ-ゖァ-ヺーヽヾ・ッっー〜~♡♥!！?？.…、。\s]+$")
SCALE = (1.1, 2.2)  # label size range, relative to the page's dialogue font size
SHARE = 0.28  # ...within which it follows the effect's size (share of its longer side)
RANK_COST = 6  # how much calmer (gray levels) a less usual side must be to be taken


def sfx_label(ocr: str, translation: str) -> str | None:
    """The label for a sound effect on the art, or None for anything else. The translator styles
    sound effects as **BOLD** and mimetic effects as *italic*; a label needs that styling, a
    kana-only source, and one English word (possibly repeated: "twitch twitch"). Spoken short
    lines ("*No way...*", "*Guh...*") don't qualify."""
    source = ocr.strip()
    if not _KANA_SFX.match(source) or not re.search(r"[ぁ-ヺ]", source):
        return None
    m = re.fullmatch(r"(\*{1,3})([^*]+)\1[♡♥!]*", translation.strip())
    if not m:
        return None
    text = m.group(2).strip()
    if re.search(r"[^A-Za-z'\-\s,]", text):
        return None
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", text)
    return text.upper() if len({w.lower() for w in words}) == 1 else None


def _place(size: tuple[int, int], box: Box, taken: list[Box], gray: np.ndarray) -> tuple[int, int]:
    """Top-left corner for a label beside an effect: the side with no other text and the calmest
    background, preferring right or left of tall effects and below or above wide ones. Falls back
    to the centre of the effect."""
    w, h = size
    x0, y0, x1, y1 = box
    height, width = gray.shape
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    gap = max(4, h // 4)
    beside = [(x1 + gap, cy - h // 2), (x0 - gap - w, cy - h // 2)]
    along = [(cx - w // 2, y1 + gap), (cx - w // 2, y0 - gap - h)]

    def crosses_border(x: int, y: int) -> bool:
        """A panel border between the effect and the label: a row (or column) that is dark nearly
        all the way across the label, from the effect's edge to the label's far side. Gutters are
        plain white and would otherwise look like the calmest spot."""
        vertical = (x, y) in along
        if vertical:
            strip = gray[y1 : y + h, x : x + w] if y >= y1 else gray[y:y0, x : x + w]
        else:
            strip = gray[y : y + h, x1 : x + w] if x >= x1 else gray[y : y + h, x:x0]
        return strip.size > 0 and float((strip < 80).mean(axis=1 if vertical else 0).max()) > 0.9

    best = None
    for rank, (x, y) in enumerate(beside + along if y1 - y0 > x1 - x0 else along + beside):
        if x < 0 or y < 0 or x + w > width or y + h > height:
            continue
        if any(overlap((x, y, x + w, y + h), t) for t in taken) or crosses_border(x, y):
            continue
        cost = float(np.std(gray[y : y + h, x : x + w])) + RANK_COST * rank
        if best is None or cost < best[0]:
            best = cost, (x, y)
    if best:
        return best[1]
    return min(max(0, cx - w // 2), width - w), min(max(0, cy - h // 2), height - h)


def draw_labels(
    image: Image.Image, labels: list[tuple[Box, str]], taken: list[Box], font: str, dialogue_size: float
) -> None:
    """Draw the labels beside their effects, sized to the effect, away from other text."""
    files = font_files(font)
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    draw = ImageDraw.Draw(image)
    for box, label in labels:
        # big effects get big labels, like a letterer's
        side = max(box[2] - box[0], box[3] - box[1])
        size = round(min(max(side * SHARE, dialogue_size * SCALE[0]), dialogue_size * SCALE[1]))
        face = ImageFont.truetype(str(files.get("bold") or files["regular"]), size)
        stroke = max(2, round(size * 0.14))
        l, t, r, b = (int(v) for v in draw.textbbox((0, 0), label, font=face, stroke_width=stroke))
        x, y = _place((r - l, b - t), box, taken, gray)
        draw.text((x - l, y - t), label, "black", face, stroke_width=stroke, stroke_fill="white")
        taken = [*taken, (x, y, x + r - l, y + b - t)]
