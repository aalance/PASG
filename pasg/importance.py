"""Saliency map -> tile priority map (high / mid / low regions).

PASG is agnostic to where the importance map comes from: anything that gives a
per-pixel score in [0, 1] works. The paper uses MDSAM salient-object detection
(see ``tools/compute_saliency_mdsam.py``).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# Priority labels stored in the priority map.
HIGH, MID, LOW = 2, 1, 0
REGION_PRIORITY = {"high": HIGH, "mid": MID, "low": LOW}


def ensure_bchw(mask, *, device=None, dtype=None) -> torch.Tensor:
    """Return an importance map as a ``[B,1,H,W]`` tensor normalized to ``[0,1]``."""
    if not torch.is_tensor(mask):
        mask = torch.as_tensor(mask)
    mask = mask.to(device=device) if device is not None else mask
    mask = mask.to(dtype=dtype or torch.float32)

    if mask.ndim == 2:
        mask = mask[None, None]
    elif mask.ndim == 3:
        mask = mask[:1][None] if mask.shape[0] in (1, 3) else mask[:, None]
    elif mask.ndim == 4:
        if mask.shape[1] != 1:
            mask = mask[:, :1]
    else:
        raise ValueError(f"importance map must have 2-4 dims, got shape={tuple(mask.shape)}")

    # Only the relative ranking matters, so maps outside [0,1] are min-max scaled.
    mn = mask.amin(dim=(-2, -1), keepdim=True)
    mx = mask.amax(dim=(-2, -1), keepdim=True)
    already_unit = (mn >= 0) & (mx <= 1)
    dynamic = (mx - mn) > 1e-8
    normalized = torch.where(dynamic, (mask - mn) / (mx - mn).clamp_min(1e-8), (mx > 0).to(mask.dtype))
    return torch.where(already_unit, mask, normalized).clamp_(0, 1)


def load_saliency(path: str | Path) -> np.ndarray:
    """Load a saliency map from ``.npy`` (float HxW) or a grayscale image."""
    path = Path(path)
    if path.suffix.lower() == ".npy":
        arr = np.load(path).astype(np.float32)
    else:
        arr = np.asarray(Image.open(path).convert("L")).astype(np.float32) / 255.0
    if arr.ndim != 2:
        raise ValueError(f"saliency map must be HxW, got {arr.shape}: {path}")
    return arr


def downsample_importance(mask_x: torch.Tensor, latent_size: tuple[int, int]) -> torch.Tensor:
    """Resize an image-space importance map to the latent grid."""
    mask_x = ensure_bchw(mask_x)
    return F.interpolate(mask_x, size=latent_size, mode="bilinear", align_corners=False).clamp_(0, 1)


def tile_scores(mask_y: torch.Tensor, tile_size: int = 4) -> torch.Tensor:
    """Mean latent importance of each non-overlapping ``tile_size`` tile, ``[B,Th,Tw]``."""
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    mask_y = ensure_bchw(mask_y)
    h, w = mask_y.shape[-2:]
    pad_h = (tile_size - h % tile_size) % tile_size
    pad_w = (tile_size - w % tile_size) % tile_size
    if pad_h or pad_w:
        mask_y = F.pad(mask_y, (0, pad_w, 0, pad_h), mode="replicate")
    return F.avg_pool2d(mask_y, kernel_size=tile_size, stride=tile_size)[:, 0]


def priority_from_scores(scores: torch.Tensor, *, high_ratio: float, mid_ratio: float) -> torch.Tensor:
    """Rank tiles by score: top ``high_ratio`` -> 2, next ``mid_ratio`` -> 1, rest -> 0."""
    if scores.ndim != 3:
        raise ValueError(f"scores must be [B,H,W], got {tuple(scores.shape)}")
    if high_ratio < 0 or mid_ratio < 0 or high_ratio + mid_ratio > 1:
        raise ValueError("high_ratio and mid_ratio must be non-negative and sum to <= 1")
    b, h, w = scores.shape
    flat = scores.reshape(b, -1)
    n = flat.shape[1]
    high_n = int(round(n * high_ratio))
    mid_n = int(round(n * mid_ratio))
    order = torch.argsort(flat, dim=1, descending=True)
    out = torch.zeros_like(flat, dtype=torch.uint8)
    for i in range(b):
        out[i, order[i, :high_n]] = HIGH
        out[i, order[i, high_n: high_n + mid_n]] = MID
    return out.reshape(b, h, w)


def priority_map(
    importance_x: torch.Tensor,
    y_shape: tuple[int, int],
    *,
    tile_size: int = 4,
    high_ratio: float = 3 / 16,
    mid_ratio: float = 5 / 16,
) -> torch.Tensor:
    """Image-space importance -> tile priority map ``[1,Th,Tw]`` with labels {0,1,2}."""
    importance_y = downsample_importance(ensure_bchw(importance_x), y_shape)
    return priority_from_scores(tile_scores(importance_y, tile_size), high_ratio=high_ratio, mid_ratio=mid_ratio)


def region_mask(priority: torch.Tensor, region: str, y_shape: tuple[int, int], tile_size: int) -> torch.Tensor:
    """Expand the tile priority map to a boolean latent mask ``[1,1,H,W]`` for one region."""
    if region not in REGION_PRIORITY:
        raise ValueError(f"unknown region {region!r}; expected one of {tuple(REGION_PRIORITY)}")
    if priority.ndim == 2:
        priority = priority[None]
    mask = (priority == REGION_PRIORITY[region]).unsqueeze(1).float()
    mask = mask.repeat_interleave(tile_size, dim=-2).repeat_interleave(tile_size, dim=-1)
    return mask[..., : y_shape[0], : y_shape[1]].bool()


# ----------------------------------------------------------------------------
# 2-bit priority side stream (transmitted as a control stream)
# ----------------------------------------------------------------------------

def encode_priority_map(priority: torch.Tensor | np.ndarray) -> bytes:
    """Pack priority labels into a compact 2-bit side stream."""
    arr = priority.detach().cpu().to(torch.uint8).numpy() if torch.is_tensor(priority) else np.asarray(priority, dtype=np.uint8)
    if arr.ndim == 2:
        arr = arr[None]
    if arr.ndim != 3:
        raise ValueError(f"priority map must be [B,H,W] or [H,W], got {arr.shape}")
    if arr.max(initial=0) > 3:
        raise ValueError("priority labels must fit in 2 bits")
    flat = arr.reshape(-1).astype(np.uint8)
    payload = bytearray(math.ceil(flat.size / 4))
    for i, value in enumerate(flat):
        payload[i // 4] |= int(value & 0x03) << ((i % 4) * 2)
    header = bytearray(b"IPM1")
    header.append(3)
    for dim in arr.shape:
        header.extend(int(dim).to_bytes(2, "big"))
    return bytes(header + payload)


def decode_priority_map(data: bytes) -> torch.Tensor:
    """Inverse of :func:`encode_priority_map`."""
    if len(data) < 11 or data[:4] != b"IPM1" or data[4] != 3:
        raise ValueError("invalid priority map stream")
    shape = tuple(int.from_bytes(data[5 + i * 2: 7 + i * 2], "big") for i in range(3))
    n = shape[0] * shape[1] * shape[2]
    payload = data[11:]
    out = np.zeros(n, dtype=np.uint8)
    for i in range(n):
        out[i] = (payload[i // 4] >> ((i % 4) * 2)) & 0x03
    return torch.from_numpy(out.reshape(shape))
