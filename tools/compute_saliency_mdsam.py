#!/usr/bin/env python3
"""Compute MDSAM saliency maps, the importance source used in the paper.

PASG itself only needs a per-pixel importance map in [0, 1]; any saliency or
task-specific map can be used instead. This script reproduces the maps used in
the paper with the MDSAM salient-object detector:

    resize to 512x512 (cv2 INTER_LINEAR) -> ImageNet normalization
    -> MDSAM -> sigmoid -> bilinear resize back to the image size

cv2 is required: other resamplers give slightly different maps.

Setup (MDSAM is not redistributed here):

    git clone https://github.com/BellyBeauty/MDSAM.git
    # download the 512x512 checkpoint (see the MDSAM README) to
    # MDSAM/weights/mdsam_512.pth

Usage:

    python tools/compute_saliency_mdsam.py --images data/kodak --out saliency/kodak \
        --mdsam-dir /path/to/MDSAM

Writes one float32 ``<stem>_saliency.npy`` (H x W, values in [0, 1]) per image.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_mdsam(mdsam_dir: Path, device: str):
    ckpt_path = mdsam_dir / "weights" / "mdsam_512.pth"
    if not (mdsam_dir / "model" / "mdsam.py").exists():
        raise SystemExit(f"MDSAM repository not found at {mdsam_dir} (pass --mdsam-dir or set MDSAM_DIR)")
    if not ckpt_path.exists():
        raise SystemExit(f"MDSAM checkpoint not found at {ckpt_path}")
    sys.path.insert(0, str(mdsam_dir))
    from model.mdsam import MDSAM  # noqa: E402  (external repository)

    net = MDSAM(512).to(device)
    ckpt = torch.load(str(ckpt_path), map_location=device)
    if "model" in ckpt:
        ckpt = ckpt["model"]
    state = OrderedDict((k[7:] if k.startswith("module.") else k, v) for k, v in ckpt.items())
    net.load_state_dict(state, strict=False)
    return net.eval()


@torch.no_grad()
def saliency(net, img_bgr: np.ndarray, device: str) -> np.ndarray:
    import cv2

    h, w = img_bgr.shape[:2]
    im = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), (512, 512), interpolation=cv2.INTER_LINEAR)
    im = (im.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    t = torch.from_numpy(im).permute(2, 0, 1).unsqueeze(0).to(device, torch.float32)
    out, _ = net(t)
    out = F.interpolate(torch.sigmoid(out), size=(h, w), mode="bilinear", align_corners=False)
    return out.squeeze().cpu().numpy().astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute MDSAM saliency maps for PASG.")
    ap.add_argument("--images", required=True, type=Path, help="directory of input images")
    ap.add_argument("--out", required=True, type=Path, help="output directory for <stem>_saliency.npy")
    ap.add_argument("--mdsam-dir", type=Path, default=os.environ.get("MDSAM_DIR"),
                    help="clone of https://github.com/BellyBeauty/MDSAM (default: $MDSAM_DIR)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.mdsam_dir is None:
        ap.error("--mdsam-dir is required (or set MDSAM_DIR)")
    try:
        import cv2
    except ImportError:
        raise SystemExit("opencv-python is required: pip install opencv-python")

    paths = sorted(p for p in args.images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise SystemExit(f"no images found in {args.images}")
    args.out.mkdir(parents=True, exist_ok=True)
    net = load_mdsam(Path(args.mdsam_dir), args.device)

    done = 0
    t0 = time.perf_counter()
    for p in paths:
        dst = args.out / f"{p.stem}_saliency.npy"
        if dst.exists() and not args.overwrite:
            continue
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            print(f"skipping unreadable image {p}")
            continue
        np.save(dst, saliency(net, img, args.device))
        done += 1
    print(f"wrote {done} saliency maps to {args.out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
