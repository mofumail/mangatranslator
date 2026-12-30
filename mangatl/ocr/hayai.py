"""Hayai OCR v2.5 Nova: crop-level manga OCR that keeps the crop's aspect ratio.

The model code is vendored (vendor/hayai, audited, pinned revision) and imported locally, so
no `trust_remote_code` is used; only weights, tokenizer and JSON configs are downloaded.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image


class HayaiOCR:
    def __init__(self, weights: Path, siglip: Path, device: str = "cuda"):
        """weights: the model's snapshot at the pinned revision; siglip: the SigLIP2 configs its
        vision tower and processor use."""
        from transformers import PreTrainedTokenizerFast, Siglip2ImageProcessor

        from vendor.hayai.configuration_hayai import HayaiConfig
        from vendor.hayai.modeling_hayai import HayaiModel

        cfg = HayaiConfig.from_pretrained(weights)
        cfg.vision_config = json.loads((siglip / "config.json").read_text())["vision_config"]
        self.device = device
        self.model = HayaiModel.from_pretrained(weights, config=cfg).to(device).eval()  # type: ignore[arg-type]
        self.tokenizer = PreTrainedTokenizerFast.from_pretrained(weights)
        self.processor = Siglip2ImageProcessor.from_pretrained(siglip)

    @torch.inference_mode()
    def read(self, images: list[Image.Image], max_new_tokens: int) -> list[str]:
        inp = self.processor(images=images, max_num_patches=512, return_tensors="pt").to(self.device)  # type: ignore[call-arg]
        # Plain PyTorch path: the fused engine records CUDA graphs, which crashed the GPU context
        # ("illegal memory access") while another thread inpainted (calls are serialised by the
        # engine's GPU slot now, but graphs would also pin memory between calls).
        return self.model.generate(
            pixel_values=inp["pixel_values"],
            pixel_attention_mask=inp["pixel_attention_mask"],
            spatial_shapes=inp["spatial_shapes"],
            tokenizer=self.tokenizer,
            max_new_tokens=max_new_tokens,
            repetition_penalty=1.0,
            use_cuda_graph=False,
            fast_engine=False,
        )
