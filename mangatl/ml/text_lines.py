"""Text-line detection with comic-text-detector (CTD), as used by manga-image-translator,
BallonsTranslator and Koharu. Runs the ONNX export on CPU with onnxruntime.

Post-processing mirrors theirs (DBNet-style): threshold the line probability map at 0.3,
take contours, keep boxes whose mean probability is >= 0.6, and grow each box by
area * 1.5 / perimeter ("unclip") so the glyph edges are inside it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

INPUT = 1024
BINARY_THRESHOLD = 0.3
SCORE_THRESHOLD = 0.6
UNCLIP_RATIO = 1.5


@dataclass(frozen=True)
class TextLine:
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def vertical(self) -> bool:
        return self.y2 - self.y1 > self.x2 - self.x1

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2

    @property
    def thickness(self) -> int:
        return min(self.x2 - self.x1, self.y2 - self.y1)


class LineDetector:
    def __init__(self, path: Path):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    def detect(self, image: Image.Image) -> list[TextLine]:
        """A whole page's lines (what the detector was trained on, at 1024 px)."""
        rgb = np.asarray(image.convert("RGB"))
        h, w = rgb.shape[:2]
        scale = INPUT / max(h, w)
        nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
        canvas = np.full((INPUT, INPUT, 3), 114, np.uint8)  # YOLO letterbox grey, padded right/bottom
        canvas[:nh, :nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        blob = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        prob = np.asarray(self.session.run(None, {"images": blob})[2])[0, 0, :nh, :nw]

        bitmap = (prob > BINARY_THRESHOLD).astype(np.uint8)
        contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        lines = []
        for c in contours[:1000]:
            if len(c) < 4:
                continue
            (cx, cy), (rw, rh), angle = cv2.minAreaRect(c)
            if min(rw, rh) < 3:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            local = np.zeros((bh, bw), np.uint8)
            cv2.fillPoly(local, [c - [x, y]], 1)
            if not local.any() or prob[y : y + bh, x : x + bw][local > 0].mean() < SCORE_THRESHOLD:
                continue
            d = rw * rh * UNCLIP_RATIO / (2 * (rw + rh))
            box = cv2.boxPoints(((cx, cy), (rw + 2 * d, rh + 2 * d), angle)) / scale
            x1, y1 = np.clip(box.min(0), 0, [w, h]).astype(int)
            x2, y2 = np.clip(box.max(0), 0, [w, h]).astype(int)
            if x2 - x1 >= 2 and y2 - y1 >= 2:
                lines.append(TextLine(int(x1), int(y1), int(x2), int(y2)))
        return lines
