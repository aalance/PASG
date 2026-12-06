"""Image I/O and quality metrics (global and per-saliency-region PSNR)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .codec import PASGBitstream
from .importance import REGION_PRIORITY, decode_priority_map


def load_image(path: str | Path, device: str | torch.device = "cpu") -> tuple[np.ndarray, torch.Tensor]:
    """Return ``(uint8 HxWx3 array, [1,3,H,W] float tensor in [0,1])``."""
    ref = np.array(Image.open(path).convert("RGB"))
    x = torch.from_numpy(ref).float().div(255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    return ref, x


def to_uint8(x: torch.Tensor) -> np.ndarray:
    arr = x.detach().float().cpu().clamp(0, 1)[0].permute(1, 2, 0).numpy()
    return (arr * 255.0).round().astype(np.uint8)


def save_image(x: torch.Tensor, path: str | Path) -> None:
    Image.fromarray(to_uint8(x)).save(path)


def gray_image(height: int, width: int, device: str | torch.device = "cpu") -> torch.Tensor:
    """Flat mid-gray image, used as the reconstruction when control data is lost."""
    return torch.full((1, 3, height, width), 0.5, device=device)


def psnr(ref: np.ndarray, rec: np.ndarray) -> float:
    """PSNR between two uint8 images."""
    mse = np.mean((ref.astype(np.float64) - rec.astype(np.float64)) ** 2)
    return float("inf") if mse <= 0 else 10.0 * math.log10(255.0 ** 2 / mse)


def region_masks(bs: PASGBitstream) -> dict[str, torch.Tensor]:
    """Pixel-level high / mid / low masks ``[1,1,H,W]`` of an encoded image."""
    h, w = bs.image_size
    left, right, top, bottom = bs.pad
    pr = decode_priority_map(bs.priority)[:, None].float()
    pr = F.interpolate(pr, size=(h + top + bottom, w + left + right), mode="nearest")
    pr = pr[..., top: top + h, left: left + w]
    return {name: pr == label for name, label in REGION_PRIORITY.items()}


def region_psnr(x_hat: torch.Tensor, x: torch.Tensor, masks: dict[str, torch.Tensor]) -> dict[str, float]:
    """PSNR restricted to each region mask (float images in [0,1])."""
    err = (x_hat.float().cpu() - x.float().cpu()).pow(2).mean(dim=1, keepdim=True)
    out = {}
    for name, mask in masks.items():
        m = mask.float().cpu()
        mse = (err * m).sum() / m.sum().clamp_min(1.0)
        out[name] = float(10.0 * torch.log10(1.0 / mse.clamp_min(1e-12)))
    return out


def evaluate(x_hat: torch.Tensor, ref: np.ndarray, x: torch.Tensor, masks: dict[str, torch.Tensor]) -> dict[str, float]:
    """``{"psnr", "high", "mid", "low"}`` for one reconstruction."""
    out = {"psnr": psnr(ref, to_uint8(x_hat))}
    out.update(region_psnr(x_hat, x, masks))
    return out
