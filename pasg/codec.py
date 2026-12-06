"""PASG encoder / decoder on top of a frozen TCM codec.

Encoding
--------
1. The frozen analysis transform gives the latent ``y`` (5 channel slices) and
   the hyperprior ``z``.
2. A saliency map is pooled into 4x4-latent tiles (64x64 pixels) and split
   3/16 : 5/16 : 8/16 into high / mid / low regions.
3. The 15 groups (region x slice) are entropy-coded in ROI-first order, each as
   an independently flushed rANS stream. Before coding a group, the encoder
   builds the *replay tensor*: symbols already committed keep their value,
   every other position holds the quantized conditional mean. Entropy
   parameters are derived only from this replay tensor, so the receiver can
   rebuild them exactly from what it has received.

Decoding
--------
The receiver rebuilds the same replay tensors group by group. A group is
decoded only if it was received completely *and* every group its entropy
parameters depend on was decoded too (see
:func:`pasg.schedule.decodable_groups`). All other positions keep the
conditional mean (mean-fill), and the completed latent goes through
the frozen synthesis transform. With every group received, the output matches
the full-quality reconstruction of the frozen codec (the per-group contexts
shift the quantization offsets slightly; the PSNR difference is well under
0.01 dB).
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .entropy import (
    apply_lrp,
    decode_symbols,
    encode_symbols,
    gaussian_tables,
    masked_values,
    predict_slice_params,
    replay_fill,
)
from .importance import decode_priority_map, encode_priority_map, ensure_bchw, priority_map
from .schedule import Group, decodable_groups, roi_first_groups, stage_masks

PAD_MULTIPLE = 256


# ----------------------------------------------------------------------------
# Model loading
# ----------------------------------------------------------------------------

def load_tcm(checkpoint: str | Path, device: str | torch.device = "cuda",
             entropy_precision_bits: int = 12) -> nn.Module:
    """Load an official TCM checkpoint (https://github.com/jmliu206/LIC_TCM)."""
    from .models.tcm import TCM

    ckpt = torch.load(str(checkpoint), map_location=device, weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    state = {k.replace("module.", ""): v for k, v in state.items()}
    n = int(state["g_a.0.conv1.weight"].shape[0]) // 2  # TCM width N
    model = TCM(config=[2, 2, 2, 2, 2, 2], head_dim=[8, 16, 32, 32, 16, 8],
                drop_path_rate=0.0, N=n, M=320).to(device)
    model.load_state_dict(state)
    model.set_entropy_precision_bits(int(entropy_precision_bits))
    model.update(force=True)
    return model.eval()


def pad_to_multiple(x: torch.Tensor, multiple: int = PAD_MULTIPLE):
    """Centre-pad (reflect) so height and width are multiples of ``multiple``."""
    h, w = x.shape[-2:]
    nh = (h + multiple - 1) // multiple * multiple
    nw = (w + multiple - 1) // multiple * multiple
    left = (nw - w) // 2
    right = nw - w - left
    top = (nh - h) // 2
    bottom = nh - h - top
    if left or right or top or bottom:
        x = F.pad(x, (left, right, top, bottom), mode="reflect")
    return x, (left, right, top, bottom)


# ----------------------------------------------------------------------------
# Bitstream container
# ----------------------------------------------------------------------------

_MAGIC = b"PASG"
_VERSION = 1
_HEAD = struct.Struct(">4sBBBB HH HHHH HH HH")
_ENTRY = struct.Struct(">II")  # (length, crc32) per stream


@dataclass
class PASGBitstream:
    """All streams of one encoded image.

    ``groups`` maps group name (``"high_s0"`` ...) to its rANS stream, in
    ROI-first order. A decoder-side bitstream may contain only a subset of the
    groups (the ones that were received).
    """

    image_size: tuple[int, int]
    pad: tuple[int, int, int, int]
    y_shape: tuple[int, int]
    z_shape: tuple[int, int]
    tile_size: int
    num_slices: int
    priority: bytes
    z: bytes
    groups: dict[str, bytes] = field(default_factory=dict)
    # Stream table (length, crc32) as announced by the header; filled on both sides.
    table: dict[str, tuple[int, int]] = field(default_factory=dict)

    # -- stream bookkeeping -------------------------------------------------
    @property
    def group_names(self) -> list[str]:
        return [g.name for g in roi_first_groups(self.num_slices)]

    def stream_names(self) -> list[str]:
        """All transmitted streams in ROI-first order (control streams first)."""
        return ["header", "priority", "z"] + self.group_names

    def stream_bytes(self, name: str) -> bytes:
        if name == "header":
            return self.header()
        if name == "priority":
            return self.priority
        if name == "z":
            return self.z
        return self.groups.get(name, b"")

    def num_bytes(self, upto: int | None = None, include_header: bool = True) -> int:
        """Bytes of the control streams plus the first ``upto`` groups (all if None)."""
        names = self.group_names if upto is None else self.group_names[:upto]
        head = len(self.header()) if include_header else 0
        return (head + len(self.priority) + len(self.z)
                + sum(len(self.groups.get(n, b"")) for n in names))

    def bpp(self, upto: int | None = None, include_header: bool = True) -> float:
        h, w = self.image_size
        return 8.0 * self.num_bytes(upto, include_header) / (h * w)

    # -- header serialization -----------------------------------------------
    def header(self) -> bytes:
        names = ["priority", "z"] + self.group_names
        head = _HEAD.pack(_MAGIC, _VERSION, self.num_slices, self.tile_size, len(names),
                          *self.image_size, *self.pad, *self.y_shape, *self.z_shape)
        body = bytearray(head)
        for n in names:
            if n in self.table:
                length, crc = self.table[n]
            else:
                data = self.stream_bytes(n)
                length, crc = len(data), zlib.crc32(data) & 0xFFFFFFFF
            body += _ENTRY.pack(length, crc)
        return bytes(body) + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    @classmethod
    def from_header(cls, data: bytes) -> "PASGBitstream":
        """Parse a header; returns an empty bitstream carrying the stream table."""
        body, crc = data[:-4], struct.unpack(">I", data[-4:])[0]
        if zlib.crc32(body) & 0xFFFFFFFF != crc:
            raise ValueError("PASG header CRC mismatch")
        (magic, version, num_slices, tile, n_streams, h, w, pl, pr, pt, pb,
         yh, yw, zh, zw) = _HEAD.unpack_from(body)
        if magic != _MAGIC or version != _VERSION:
            raise ValueError("not a PASG v1 header")
        bs = cls(image_size=(h, w), pad=(pl, pr, pt, pb), y_shape=(yh, yw), z_shape=(zh, zw),
                 tile_size=tile, num_slices=num_slices, priority=b"", z=b"")
        names = ["priority", "z"] + bs.group_names
        if n_streams != len(names):
            raise ValueError("stream count mismatch in PASG header")
        off = _HEAD.size
        for n in names:
            bs.table[n] = _ENTRY.unpack_from(body, off)
            off += _ENTRY.size
        return bs

    def check_stream(self, name: str, data: bytes) -> bool:
        """True if ``data`` matches the length and CRC announced in the header."""
        length, crc = self.table[name]
        return len(data) == length and (zlib.crc32(data) & 0xFFFFFFFF) == crc


# ----------------------------------------------------------------------------
# Codec
# ----------------------------------------------------------------------------

class PASGCodec(nn.Module):
    """ROI-first, packet-progressive wrapper around a frozen TCM model.

    Args:
        base_model: a frozen channel-autoregressive codec (TCM).
        tile_size: tile side in latent cells (4 -> 64x64-pixel tiles).
        high_ratio, mid_ratio: fraction of tiles in the high / mid region.
    """

    def __init__(self, base_model: nn.Module, tile_size: int = 4,
                 high_ratio: float = 3 / 16, mid_ratio: float = 5 / 16):
        super().__init__()
        self.base = base_model.eval()
        self.tile_size = int(tile_size)
        self.high_ratio = float(high_ratio)
        self.mid_ratio = float(mid_ratio)

    @classmethod
    def from_checkpoint(cls, checkpoint: str | Path, device: str | torch.device = "cuda", **kwargs) -> "PASGCodec":
        return cls(load_tcm(checkpoint, device=device), **kwargs).to(device)

    @property
    def device(self) -> torch.device:
        return next(self.base.parameters()).device

    @property
    def num_slices(self) -> int:
        return int(self.base.num_slices)

    # ------------------------------------------------------------------ encode
    @torch.no_grad()
    def encode(self, x: torch.Tensor, saliency) -> PASGBitstream:
        """Encode one image.

        Args:
            x: ``[1,3,H,W]`` float tensor in ``[0,1]``.
            saliency: ``HxW`` importance map (array or tensor), any range.
        """
        if x.ndim != 4 or x.shape[0] != 1:
            raise ValueError("PASG encodes one image at a time: expected x of shape [1,3,H,W]")
        base = self.base
        x = x.to(self.device)
        h, w = x.shape[-2:]
        x_pad, pad = pad_to_multiple(x)
        imp = torch.as_tensor(np.asarray(saliency, dtype=np.float32)) if not torch.is_tensor(saliency) else saliency.float()
        imp = imp.reshape(1, 1, *imp.shape[-2:]).to(self.device)
        if tuple(imp.shape[-2:]) != (h, w):
            raise ValueError(f"saliency map {tuple(imp.shape[-2:])} does not match image {(h, w)}")
        if any(pad):
            imp = F.pad(imp, pad, mode="reflect")
        importance_x = ensure_bchw(imp, device=x.device, dtype=x.dtype)

        y = base.g_a(x_pad)
        y_shape = tuple(int(v) for v in y.shape[-2:])
        z = base.h_a(y)
        z_strings = base.entropy_bottleneck.compress(z)
        z_hat = base.entropy_bottleneck.decompress(z_strings, z.size()[-2:])
        latent_scales = base.h_scale_s(z_hat)
        latent_means = base.h_mean_s(z_hat)

        priority = priority_map(importance_x, y_shape, tile_size=self.tile_size,
                                high_ratio=self.high_ratio, mid_ratio=self.mid_ratio).to(y.device)
        stages = stage_masks(priority, y_shape, self.tile_size, base.num_slices)
        cdf, cdf_lengths, offsets = gaussian_tables(base)

        y_slices = y.chunk(base.num_slices, dim=1)
        stored = [None] * base.num_slices
        available = [None] * base.num_slices
        groups: dict[str, bytes] = {}
        for name, masks in stages:
            state: list[torch.Tensor] = []
            for si, y_slice in enumerate(y_slices):
                mask = masks[si]
                # Entropy parameters from the pre-group replay tensor only.
                ms, mu, scale = predict_slice_params(base, latent_means, latent_scales, state, si, y_shape)
                index = base.gaussian_conditional.build_indexes(scale)
                y_symbols = base.gaussian_conditional.quantize(y_slice, "symbols", mu)
                if mask.any():
                    groups[name] = encode_symbols(masked_values(y_symbols, mask), masked_values(index, mask),
                                                  cdf, cdf_lengths, offsets)
                # Commit this group's true symbols; everything else stays mean-filled.
                pre = replay_fill(mu, stored[si], available[si]).clone()
                mc = mask.expand_as(pre)
                pre[mc] = y_symbols[mc] + mu[mc]
                stored[si] = pre.detach()
                available[si] = mask if available[si] is None else (available[si] | mask)
                state.append(apply_lrp(base, ms, pre, si))
            groups.setdefault(name, b"")

        return PASGBitstream(
            image_size=(int(h), int(w)), pad=tuple(int(v) for v in pad), y_shape=y_shape,
            z_shape=tuple(int(v) for v in z.shape[-2:]), tile_size=self.tile_size,
            num_slices=int(base.num_slices), priority=encode_priority_map(priority),
            z=z_strings[0], groups=groups,
        )

    # ------------------------------------------------------------------ decode
    @torch.no_grad()
    def decode(self, bitstream: PASGBitstream, received: Iterable[str] | int | None = None,
               rule: str = "closure") -> torch.Tensor:
        """Reconstruct an image from the control streams and a set of groups.

        Args:
            bitstream: needs ``priority`` and ``z``; ``groups`` may be partial.
            received: names of completely received groups, an integer ``k``
                (the first ``k`` groups in ROI-first order, i.e. a clean
                progressive prefix), or ``None`` (every group present in
                ``bitstream.groups``).
            rule: which received groups to decode, see
                :func:`pasg.schedule.decodable_groups` (``"prefix"`` or
                ``"closure"``). Both are bit-exact; everything else is mean-filled.

        Returns:
            ``[1,3,H,W]`` reconstruction in ``[0,1]``, cropped to the image size.
        """
        bs = bitstream
        base = self.base
        dev = self.device
        S = base.num_slices
        if bs.num_slices != S:
            raise ValueError(f"bitstream has {bs.num_slices} slices, model has {S}")
        if isinstance(received, int):
            received = bs.group_names[:received]
        elif received is None:
            received = list(bs.groups)

        y_shape = tuple(bs.y_shape)
        priority = decode_priority_map(bs.priority).to(dev)
        stages = stage_masks(priority, y_shape, bs.tile_size, S)
        # A group of an empty region carries no symbols and is trivially complete.
        empty = {name for name, masks in stages if not masks[Group.parse(name).slice_index].any()}
        received = {n for n in received if bs.groups.get(n)} | empty
        received = set(decodable_groups(received, S, rule)) - empty

        # Per-tile contiguous prefix (always satisfied by a decodable set; kept
        # as a guard): slice s of a position is placed only if slices 0..s are.
        H, W = y_shape
        delivered = [torch.zeros((1, 1, H, W), dtype=torch.bool, device=dev) for _ in range(S)]
        for name, masks in stages:
            if name in received:
                si = Group.parse(name).slice_index
                delivered[si] = delivered[si] | masks[si]
        usable = []
        prefix_ok = torch.ones((1, 1, H, W), dtype=torch.bool, device=dev)
        for si in range(S):
            prefix_ok = prefix_ok & delivered[si]
            usable.append(prefix_ok)

        z_hat = base.entropy_bottleneck.decompress([bs.z], tuple(bs.z_shape))
        latent_scales = base.h_scale_s(z_hat)
        latent_means = base.h_mean_s(z_hat)
        cdf, cdf_lengths, offsets = gaussian_tables(base)
        stored = [None] * S
        available = [None] * S
        state: list[torch.Tensor] = []
        for name, masks in stages:
            state = []
            gsi = Group.parse(name).slice_index
            stream = bs.groups.get(name, b"")
            for si in range(S):
                mask = masks[si]
                ms, mu, scale = predict_slice_params(base, latent_means, latent_scales, state, si, y_shape)
                pre = replay_fill(mu, stored[si], available[si]).clone()
                place = mask & usable[si]
                if si == gsi and name in received and place.any():
                    index = base.gaussian_conditional.build_indexes(scale)
                    vals = decode_symbols(stream, masked_values(index, mask), cdf, cdf_lengths, offsets)
                    vals = vals.to(device=mu.device, dtype=mu.dtype)
                    if vals.numel():
                        full = torch.zeros_like(pre)
                        mc = mask.expand_as(pre)
                        full[mc] = vals + mu[mc]
                        pc = place.expand_as(pre)
                        pre[pc] = full[pc]
                        available[si] = place if available[si] is None else (available[si] | place)
                stored[si] = pre.detach()
                state.append(apply_lrp(base, ms, pre, si))

        y_hat = torch.cat(state, dim=1).clamp(-256.0, 256.0)
        x_hat = base.g_s(y_hat).clamp_(0, 1)
        left, _, top, _ = bs.pad
        h, w = bs.image_size
        return x_hat[..., top: top + h, left: left + w]

    def decode_progressive(self, bitstream: PASGBitstream) -> list[tuple[str, float, torch.Tensor]]:
        """Clean-channel progressive decode after every group: ``[(group, bpp, x_hat)]``."""
        out = []
        for k, name in enumerate(bitstream.group_names, start=1):
            out.append((name, bitstream.bpp(k), self.decode(bitstream, k)))
        return out
