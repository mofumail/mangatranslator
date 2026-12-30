# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# From Hi-SAM (https://github.com/ymy-k/Hi-SAM, commit 6900943) and the Segment Anything code it
# includes, both Apache-2.0 (its text: mangatl/LICENSE-MangaTranslator). Changed: one module with the
# parts SAM-TS inference runs, at ViT-L's sizes; global attention runs as one fused kernel.
"""SAM-TS text segmentation (Hi-SAM), inference only, for Koharu's manga fine-tune.

The modules keep Hi-SAM's names, which are the checkpoint's (mayocream/koharu-text-sam-ts-l).
"""

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

IMAGE_SIZE = 1024
PAD_VALUE = 128
PATCH = 16
GRID = IMAGE_SIZE // PATCH  # tokens per side
VIT_DIM, VIT_HEADS, VIT_DEPTH = 1024, 16, 24
GLOBAL_BLOCKS = (5, 11, 17, 23)  # the others attend within windows
WINDOW = 14
DIM = 256  # the decoder's
PROMPTS = 12


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: Tensor) -> Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + 1e-6)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class MLPBlock(nn.Module):
    def __init__(self, dim: int, hidden: int, act: type[nn.Module]) -> None:
        super().__init__()
        self.lin1 = nn.Linear(dim, hidden)
        self.lin2 = nn.Linear(hidden, dim)
        self.act = act()

    def forward(self, x: Tensor) -> Tensor:
        return self.lin2(self.act(self.lin1(x)))


# ---------------------------------------------------------------- the image encoder
class Adapter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.D_fc1 = nn.Linear(VIT_DIM, VIT_DIM // 4)
        self.D_fc2 = nn.Linear(VIT_DIM // 4, VIT_DIM)

    def forward(self, x: Tensor) -> Tensor:
        return self.D_fc2(F.gelu(self.D_fc1(x)))


class RelPosAttention(nn.Module):
    """Self-attention over a size x size grid with decomposed relative positions."""

    def __init__(self, size: int, fused: bool) -> None:
        super().__init__()
        head = VIT_DIM // VIT_HEADS
        self.size, self.fused, self.scale = size, fused, head**-0.5
        self.qkv = nn.Linear(VIT_DIM, VIT_DIM * 3)
        self.proj = nn.Linear(VIT_DIM, VIT_DIM)
        self.rel_pos_h = nn.Parameter(torch.zeros(2 * size - 1, head))
        self.rel_pos_w = nn.Parameter(torch.zeros(2 * size - 1, head))

    def forward(self, x: Tensor) -> Tensor:
        b, n = x.shape[0], self.size
        qkv = self.qkv(x).reshape(b, n * n, 3, VIT_HEADS, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.reshape(3, b * VIT_HEADS, n * n, -1).unbind(0)
        steps = torch.arange(n)
        relative = steps[:, None] - steps[None, :] + n - 1
        rows, cols = self.rel_pos_h[relative], self.rel_pos_w[relative]
        attend = self._fused if self.fused else self._windowed
        out = attend(q, k, v, rows, cols)
        out = out.view(b, VIT_HEADS, n, n, -1).permute(0, 2, 3, 1, 4).reshape(b, n, n, -1)
        return self.proj(out)

    def _windowed(self, q: Tensor, k: Tensor, v: Tensor, rows: Tensor, cols: Tensor) -> Tensor:
        n, batch = self.size, q.shape[0]
        attn = (q * self.scale) @ k.transpose(-2, -1)
        r_q = q.reshape(batch, n, n, -1)
        rel_h = torch.einsum("bhwc,hkc->bhwk", r_q, rows)
        rel_w = torch.einsum("bhwc,wkc->bhwk", r_q, cols)
        attn = attn.view(batch, n, n, n, n) + rel_h[:, :, :, :, None] + rel_w[:, :, :, None, :]
        return attn.view(batch, n * n, n * n).softmax(dim=-1) @ v

    def _fused(self, q: Tensor, k: Tensor, v: Tensor, rows: Tensor, cols: Tensor) -> Tensor:
        """The same without materializing the scores.

        The bias is folded into the dot product: queries gain their per-row and per-column
        position terms, keys a one-hot of their row and column, so
        [q * scale, rel_h, rel_w] . [k, onehot(row), onehot(col)] is the biased score and
        scaled_dot_product_attention can run as one kernel. On the 64 x 64 token grid this avoids
        four ~1 GiB score tensors per block, and it keeps the sum in fp32 instead of rounding the
        scores to the autocast dtype before the bias.
        """
        n, batch = self.size, q.shape[0]
        r_q = q.reshape(batch, n, n, -1)
        rel_h = torch.einsum("bhwc,hkc->bhwk", r_q, rows.to(q.dtype)).reshape(batch, n * n, n)
        rel_w = torch.einsum("bhwc,wkc->bhwk", r_q, cols.to(q.dtype)).reshape(batch, n * n, n)
        tokens = torch.arange(n * n, device=q.device)
        key_rows = F.one_hot(tokens // n, n).to(q.dtype).expand(batch, -1, -1)
        key_cols = F.one_hot(tokens % n, n).to(q.dtype).expand(batch, -1, -1)
        q = torch.cat([q * self.scale, rel_h, rel_w], dim=-1)
        k = torch.cat([k, key_rows, key_cols], dim=-1)
        # A leading batch dim of 1 makes these (1, heads, tokens, dim) for the fused kernels
        return F.scaled_dot_product_attention(q[None], k[None], v[None], scale=1.0)[0]


class Block(nn.Module):
    def __init__(self, windowed: bool) -> None:
        super().__init__()
        self.windowed = windowed
        self.norm1 = nn.LayerNorm(VIT_DIM, eps=1e-6)
        self.attn = RelPosAttention(WINDOW if windowed else GRID, fused=not windowed)
        self.Space_Adapter = Adapter()
        self.MLP_Adapter = Adapter()
        self.norm2 = nn.LayerNorm(VIT_DIM, eps=1e-6)
        self.mlp = MLPBlock(VIT_DIM, VIT_DIM * 4, nn.GELU)

    def forward(self, x: Tensor) -> Tensor:
        y = self.norm1(x)
        y = _windows(y) if self.windowed else y
        y = self.attn(y)
        y = y + self.Space_Adapter(y)
        x = x + (_unwindow(y) if self.windowed else y)
        y = self.norm2(x)
        return x + self.mlp(y) + 0.5 * self.MLP_Adapter(y)


_PER_SIDE = math.ceil(GRID / WINDOW)


def _windows(x: Tensor) -> Tensor:
    """B x GRID x GRID x C, padded, as (B * windows) x WINDOW x WINDOW x C."""
    b, n = x.shape[0], _PER_SIDE
    pad = n * WINDOW - GRID
    x = F.pad(x, (0, 0, 0, pad, 0, pad)).view(b, n, WINDOW, n, WINDOW, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b * n * n, WINDOW, WINDOW, -1)


def _unwindow(x: Tensor) -> Tensor:
    n = _PER_SIDE
    x = x.view(-1, n, n, WINDOW, WINDOW, x.shape[-1]).permute(0, 1, 3, 2, 4, 5).contiguous()
    return x.view(-1, n * WINDOW, n * WINDOW, x.shape[-1])[:, :GRID, :GRID].contiguous()


class PatchEmbed(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, VIT_DIM, kernel_size=PATCH, stride=PATCH)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x).permute(0, 2, 3, 1)


class ImageEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch_embed = PatchEmbed()
        self.pos_embed = nn.Parameter(torch.zeros(1, GRID, GRID, VIT_DIM))
        self.blocks = nn.ModuleList(Block(windowed=i not in GLOBAL_BLOCKS) for i in range(VIT_DEPTH))
        self.neck = nn.Sequential(
            nn.Conv2d(VIT_DIM, DIM, kernel_size=1, bias=False),
            LayerNorm2d(DIM),
            nn.Conv2d(DIM, DIM, kernel_size=3, padding=1, bias=False),
            LayerNorm2d(DIM),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.patch_embed(x) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.neck(x.permute(0, 3, 1, 2))


# ---------------------------------------------------------------- its own prompts
class AlignerBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(DIM, 8, batch_first=True)
        self.norm1 = nn.LayerNorm(DIM)
        self.cross_attn = nn.MultiheadAttention(DIM, 8, batch_first=True)
        self.norm2 = nn.LayerNorm(DIM)
        self.ffn = nn.Sequential(nn.Linear(DIM, DIM * 4), nn.GELU(), nn.Linear(DIM * 4, DIM))

    def forward(self, prompts: Tensor, image: Tensor) -> Tensor:
        prompts = self.norm1(prompts + self.self_attn(prompts, prompts, prompts)[0])
        tokens = image.flatten(2).transpose(1, 2)
        prompts = prompts + self.cross_attn(prompts, tokens, tokens)[0]
        return prompts + self.ffn(self.norm2(prompts))


class ModalAligner(nn.Module):
    """The prompt tokens SAM-TS makes from the image itself."""

    def __init__(self) -> None:
        super().__init__()
        convs: list[nn.Module] = [nn.Conv2d(DIM, PROMPTS, kernel_size=3, padding=1, bias=False)]
        for _ in range(3):
            convs += [nn.GELU(), nn.Conv2d(PROMPTS, PROMPTS, kernel_size=3, padding=1, bias=False)]
        self.conv = nn.Sequential(*convs)
        self.transformer_layers = nn.ModuleList([AlignerBlock()])

    def forward(self, image: Tensor) -> Tensor:
        b, c = image.shape[:2]
        attention = F.sigmoid(self.conv(image).reshape(b, PROMPTS, -1))[..., None]
        features = image.reshape(b, c, -1).permute(0, 2, 1)[:, None, ...]
        return self.transformer_layers[0]((features * attention).mean(dim=2), image)


# ---------------------------------------------------------------- the mask decoder
class Attention(nn.Module):
    def __init__(self, inner: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(DIM, inner)
        self.k_proj = nn.Linear(DIM, inner)
        self.v_proj = nn.Linear(DIM, inner)
        self.out_proj = nn.Linear(inner, DIM)

    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        def heads(x: Tensor) -> Tensor:
            return x.reshape(x.shape[0], x.shape[1], 8, -1).transpose(1, 2)

        q, k, v = heads(self.q_proj(q)), heads(self.k_proj(k)), heads(self.v_proj(v))
        attn = torch.softmax(q @ k.permute(0, 1, 3, 2) / math.sqrt(q.shape[-1]), dim=-1)
        out = (attn @ v).transpose(1, 2)
        return self.out_proj(out.reshape(*out.shape[:2], -1))


class TwoWayBlock(nn.Module):
    def __init__(self, first: bool) -> None:
        super().__init__()
        self.first = first
        self.self_attn = Attention(DIM)
        self.norm1 = nn.LayerNorm(DIM)
        self.cross_attn_token_to_image = Attention(DIM // 2)
        self.norm2 = nn.LayerNorm(DIM)
        self.mlp = MLPBlock(DIM, 2048, nn.ReLU)
        self.norm3 = nn.LayerNorm(DIM)
        self.norm4 = nn.LayerNorm(DIM)
        self.cross_attn_image_to_token = Attention(DIM // 2)

    def forward(self, queries: Tensor, keys: Tensor, query_pe: Tensor, key_pe: Tensor):
        if self.first:
            queries = self.self_attn(queries, queries, queries)
        else:
            q = queries + query_pe
            queries = queries + self.self_attn(q, q, queries)
        queries = self.norm1(queries)
        k = keys + key_pe
        queries = self.norm2(queries + self.cross_attn_token_to_image(queries + query_pe, k, keys))
        queries = self.norm3(queries + self.mlp(queries))
        keys = self.norm4(keys + self.cross_attn_image_to_token(k, queries + query_pe, queries))
        return queries, keys


class TwoWayTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([TwoWayBlock(first=True), TwoWayBlock(first=False)])
        self.final_attn_token_to_image = Attention(DIM // 2)
        self.norm_final_attn = nn.LayerNorm(DIM)

    def forward(self, image: Tensor, image_pe: Tensor, tokens: Tensor) -> tuple[Tensor, Tensor]:
        keys = image.flatten(2).permute(0, 2, 1)
        image_pe = image_pe.flatten(2).permute(0, 2, 1)
        queries = tokens
        for layer in self.layers:
            queries, keys = layer(queries, keys, tokens, image_pe)
        found = self.final_attn_token_to_image(queries + tokens, keys + image_pe, keys)
        return self.norm_final_attn(queries + found), keys


class MLP(nn.Module):
    def __init__(self, out: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(DIM, DIM), nn.Linear(DIM, DIM), nn.Linear(DIM, out)])

    def forward(self, x: Tensor) -> Tensor:
        return self.layers[2](F.relu(self.layers[1](F.relu(self.layers[0](x)))))


class MaskDecoder(nn.Module):
    """SAM's decoder with Hi-SAM's high-resolution head, the only one read here."""

    def __init__(self) -> None:
        super().__init__()
        self.transformer = TwoWayTransformer()
        self.iou_token = nn.Embedding(1, DIM)
        self.mask_tokens = nn.Embedding(4, DIM)
        self.output_upscaling = nn.Sequential(
            nn.ConvTranspose2d(DIM, DIM // 4, kernel_size=2, stride=2),
            LayerNorm2d(DIM // 4),
            nn.GELU(),
            nn.ConvTranspose2d(DIM // 4, DIM // 8, kernel_size=2, stride=2),
            nn.GELU(),
        )
        hr = DIM // 16
        layers: list[nn.Module] = []
        for n in (DIM // 8, hr):
            layers += [nn.ConvTranspose2d(n, hr, kernel_size=2, stride=2), LayerNorm2d(hr), nn.GELU()]
        for _ in range(3):
            layers += [nn.Conv2d(hr, hr, kernel_size=3, padding=1), LayerNorm2d(hr), nn.GELU()]
        layers += [nn.Conv2d(hr, hr, kernel_size=3, padding=1), nn.GELU()]
        self.output_upscaling_hr = nn.Sequential(*layers)
        self.output_hypernetworks_mlps_hr = MLP(hr)

    def forward(self, image: Tensor, image_pe: Tensor, prompts: Tensor) -> Tensor:
        """Text logits, 1 x 1 x 1024 x 1024, for one image's embedding."""
        own = torch.cat([self.iou_token.weight, self.mask_tokens.weight], dim=0)[None]
        tokens = torch.cat((own, prompts), dim=1)
        hs, src = self.transformer(image, image_pe, tokens)
        src = src.transpose(1, 2).view(image.shape)
        upscaled = self.output_upscaling_hr(self.output_upscaling(src))
        weights = self.output_hypernetworks_mlps_hr(hs[:, 1, :])
        b, c, h, w = upscaled.shape
        return (weights.unsqueeze(1) @ upscaled.view(b, c, h * w)).view(b, -1, h, w)


class PositionEmbedding(nn.Module):
    """Positional encoding of the token grid with random spatial frequencies."""

    positional_encoding_gaussian_matrix: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("positional_encoding_gaussian_matrix", torch.zeros(2, DIM // 2))

    def forward(self) -> Tensor:
        frequencies = self.positional_encoding_gaussian_matrix
        grid = torch.ones((GRID, GRID), device=frequencies.device, dtype=torch.float32)
        y = (grid.cumsum(dim=0) - 0.5) / GRID
        x = (grid.cumsum(dim=1) - 0.5) / GRID
        coords = 2 * math.pi * ((2 * torch.stack([x, y], dim=-1) - 1) @ frequencies)
        return torch.cat([torch.sin(coords), torch.cos(coords)], dim=-1).permute(2, 0, 1)[None]


class PromptEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.pe_layer = PositionEmbedding()


class TextSam(nn.Module):
    pixel_mean: Tensor
    pixel_std: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.image_encoder = ImageEncoder()
        self.modal_aligner = ModalAligner()
        self.prompt_encoder = PromptEncoder()
        self.mask_decoder = MaskDecoder()
        mean, std = [123.675, 116.28, 103.53], [58.395, 57.12, 57.375]
        self.register_buffer("pixel_mean", torch.tensor(mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.tensor(std).view(-1, 1, 1), False)

    def forward(self, image: Tensor) -> Tensor:
        """Text logits (1 x 1 x 1024 x 1024) for a 1 x 3 x 1024 x 1024 RGB image in 0-255."""
        embedding = self.image_encoder((image - self.pixel_mean) / self.pixel_std)
        return self.mask_decoder(embedding, self.prompt_encoder.pe_layer(), self.modal_aligner(embedding))

    def text_probability(self, window: np.ndarray) -> np.ndarray:
        """Per-pixel text probability for an RGB uint8 window of at most 1024 x 1024."""
        height, width = window.shape[:2]
        canvas = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), PAD_VALUE, dtype=np.uint8)
        canvas[:height, :width] = window
        device = self.pixel_mean.device
        image = torch.from_numpy(canvas).to(device).permute(2, 0, 1)[None].float()
        gpu = device.type == "cuda"
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16, enabled=gpu):
            logits = self(image)
        return torch.sigmoid(logits[0, 0, :height, :width].float()).cpu().numpy()


def load_text_sam(state: dict, device: torch.device) -> TextSam:
    """The model from the checkpoint. On the GPU it runs under fp16 autocast (about 6x closer to
    fp32 than bf16 on 14 sample pages, no overflow), so its Linear and conv weights are stored as
    fp16, which halves them; norms and position embeddings stay fp32, as autocast runs them."""
    model = TextSam()
    missing, _ = model.load_state_dict(state, strict=False)  # unused heads of the checkpoint
    if missing:
        raise RuntimeError(f"the text segmentation checkpoint lacks {missing[:3]}")
    if device.type == "cuda":
        for module in model.modules():  # before the move: fp32 copies never occupy the GPU
            if isinstance(module, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
                module.to(torch.float16)
    return model.to(device).eval()
