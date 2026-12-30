"""Running the YOLO detectors on a page (BGR)."""

from typing import Any

import numpy as np

from mangatl.engine import Model, Models


def detect(
    models: Models, model: Model, bgr: np.ndarray, confidence: float, size: int = 640, **options
) -> Any:
    """The ultralytics results: boxes (xyxy, conf, cls), names, and masks from a segmentation model."""
    with models.use(model) as yolo:
        return yolo(bgr, conf=confidence, device=models.engine.device, verbose=False, imgsz=size, **options)[
            0
        ]


def boxes(results: Any) -> list[tuple[tuple[float, float, float, float], float]]:
    """(box, confidence) of each detection."""
    return [
        (tuple(b), c) for b, c in zip(results.boxes.xyxy.tolist(), results.boxes.conf.tolist(), strict=True)
    ]
