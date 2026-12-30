"""RT-DETR-v2 (the comic text and bubble detector), called on an RGB page."""

from pathlib import Path

import numpy as np
import torch
from transformers import RTDetrImageProcessor, RTDetrV2ForObjectDetection


class RTDetr:
    def __init__(self, path: Path, device: torch.device):
        self.processor = RTDetrImageProcessor.from_pretrained(str(path))
        self.model = RTDetrV2ForObjectDetection.from_pretrained(str(path)).to(device).eval()  # type: ignore[arg-type]

    @torch.inference_mode()
    def detect(self, rgb: np.ndarray, confidence: float, size: int = 640) -> list[tuple[str, float, tuple]]:
        """(class, confidence, box) of each detection, the most confident first."""
        h, w = rgb.shape[:2]
        inputs = self.processor(images=rgb, return_tensors="pt", size={"height": size, "width": size})
        outputs = self.model(**inputs.to(self.model.device))
        found = self.processor.post_process_object_detection(
            outputs, threshold=confidence, target_sizes=[(h, w)], use_focal_loss=True
        )[0]
        boxes = found["boxes"].float()
        boxes[:, 0::2].clamp_(0, w)
        boxes[:, 1::2].clamp_(0, h)
        names = self.model.config.id2label or {}
        rows = zip(found["labels"].tolist(), found["scores"].tolist(), boxes.tolist(), strict=True)
        return [(names[label], score, tuple(box)) for label, score, box in rows]
