#!/usr/bin/env python3
"""End-to-end PASG demo on one image.

1. Encode the image into 15 ROI-first groups on a frozen TCM codec.
2. Clean channel: decode the progressive prefixes (high / +mid / full).
3. Packet erasures: send the same frames in uniform and in ROI-first order over
   the same simulated channel, stop at a fixed airtime budget, and decode what
   arrived.

Example::

    python demo.py --image assets/kodim24.png --saliency assets/kodim24_saliency.npy \
        --checkpoint checkpoints/mse_lambda_0.05.pth.tar
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from pasg import ErasureTrace, PASGCodec, depacketize, packetize, simulate
from pasg.channel import CHANNELS
from pasg.importance import load_saliency
from pasg.metrics import evaluate, gray_image, load_image, region_masks, save_image
from pasg.schedule import decodable_groups, protection_class
from pasg.transport import RETRY_PROFILES


def transmit(codec, bs, packets, channel, seed, order, profile, budget_frac, rule):
    """Simulate one transmission; returns (x_hat, info)."""
    trace = lambda: ErasureTrace.preset(channel, seed=seed)  # noqa: E731  same bits for every call
    r0 = simulate(packets, trace(), order="roi_first", profile=None).airtime_s  # single-pass airtime
    res = simulate(packets, trace(), order=order, profile=profile)
    budget = None if budget_frac is None else budget_frac * r0
    rbs, received = depacketize(res.frames_within(budget))
    h, w = bs.image_size
    if rbs is None:  # header / priority map / z missing: nothing decodable
        return gray_image(h, w, codec.device), {"decoded": "control lost", "budget_s": budget}
    used = decodable_groups(received | _empty_groups(bs), bs.num_slices, rule)
    x_hat = codec.decode(rbs, received, rule=rule)
    return x_hat, {"decoded": f"{len(used)}/15 groups", "budget_s": budget}


def _empty_groups(bs):
    return {n for n, s in bs.groups.items() if not s}


def make_figure(path, ref, overlay, panels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = 2 + len(panels)
    h, w = ref.shape[:2]
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.2 * h / w + 0.6), dpi=150)
    items = [("Original", ref), ("Saliency regions", overlay)] + panels
    for ax, (title, img) in zip(axes, items):
        ax.imshow(img)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def region_overlay(ref, masks):
    """Tint high (red) and mid (amber) regions."""
    img = ref.astype(np.float32) / 255.0
    for name, color, alpha in (("high", (0.90, 0.20, 0.20), 0.45), ("mid", (0.95, 0.70, 0.15), 0.35)):
        m = masks[name][0, 0].numpy()[..., None]
        img = img * (1 - alpha * m) + np.array(color) * alpha * m
    return (img * 255).round().astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--image", required=True, type=Path)
    ap.add_argument("--saliency", required=True, type=Path, help=".npy (HxW float) or grayscale image")
    ap.add_argument("--checkpoint", required=True, type=Path, help="TCM checkpoint (N=128, lambda=0.05)")
    ap.add_argument("--channel", default="ge_severe", choices=sorted(CHANNELS))
    ap.add_argument("--profile", default="medium", choices=["none"] + sorted(RETRY_PROFILES))
    ap.add_argument("--budget", type=float, default=0.5,
                    help="airtime budget as a fraction of one no-retransmission pass (<=0: unlimited)")
    ap.add_argument("--rule", default="closure", choices=["closure", "prefix"], help="receiver rule (both are bit-exact)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=Path("outputs/demo"))
    args = ap.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(max(4, torch.get_num_threads()))  # see README, "Determinism"
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.image.stem
    profile = None if args.profile == "none" else args.profile
    budget = args.budget if args.budget > 0 else None

    codec = PASGCodec.from_checkpoint(args.checkpoint, device=args.device)
    ref, x = load_image(args.image, args.device)
    bs = codec.encode(x, load_saliency(args.saliency))
    masks = region_masks(bs)

    # ---- 1. streams --------------------------------------------------------
    print(f"\n{stem}: {bs.image_size[1]}x{bs.image_size[0]}, {bs.num_bytes()} bytes ({bs.bpp():.3f} bpp)")
    print(f"  {'stream':10s} {'bytes':>7s}  class")
    for name in bs.stream_names():
        print(f"  {name:10s} {len(bs.stream_bytes(name)):7d}  {protection_class(name)}")

    # ---- 2. clean progressive decoding -------------------------------------
    print("\nClean channel (ROI-first prefix)")
    print(f"  {'received':16s} {'bpp':>6s} {'PSNR':>7s} {'hi-ROI':>7s} {'mid':>7s} {'low':>7s}")
    for k, label in ((5, "high"), (10, "high+mid"), (15, "all groups")):
        x_hat = codec.decode(bs, k)
        m = evaluate(x_hat, ref, x, masks)
        save_image(x_hat, args.out / f"{stem}_clean_{k:02d}groups.png")
        print(f"  {label:16s} {bs.bpp(k):6.3f} {m['psnr']:7.2f} {m['high']:7.2f} {m['mid']:7.2f} {m['low']:7.2f}")

    # ---- 3. packet erasures --------------------------------------------------
    packets = packetize(bs)
    btxt = "unlimited" if budget is None else f"{budget:.2f} x single-pass airtime"
    print(f"\nErasure channel: {args.channel}, protection={args.profile}, budget={btxt}, "
          f"{len(packets)} frames, seed={args.seed}")
    print(f"  {'order':10s} {'decoded':>14s} {'PSNR':>7s} {'hi-ROI':>7s} {'mid':>7s} {'low':>7s}")
    panels = []
    for order, label in (("uniform", "Uniform"), ("roi_first", "PASG (ROI-first)")):
        x_hat, info = transmit(codec, bs, packets, args.channel, args.seed, order, profile, budget, args.rule)
        m = evaluate(x_hat, ref, x, masks)
        save_image(x_hat, args.out / f"{stem}_{args.channel}_{order}.png")
        print(f"  {order:10s} {info['decoded']:>14s} {m['psnr']:7.2f} {m['high']:7.2f} {m['mid']:7.2f} {m['low']:7.2f}")
        img = (x_hat.detach().cpu().clamp(0, 1)[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        panels.append((f"{label}\nhi-ROI {m['high']:.2f} dB", img))

    fig_path = args.out / f"{stem}_{args.channel}_comparison.png"
    make_figure(fig_path, ref, region_overlay(ref, masks), panels)
    print(f"\nwrote images and {fig_path}")


if __name__ == "__main__":
    main()
