"""Group schedule and protection classes.

A *group* is the set of latent symbols of one channel slice ``s`` inside one
saliency region (``high`` / ``mid`` / ``low``). With TCM's ``S = 5`` slices this
gives ``3 x 5 = 15`` data groups, each entropy-coded as its own rANS stream.

ROI-first (the PASG schedule, used for encoding and replay)::

    high_s0 .. high_s4, mid_s0 .. mid_s4, low_s0 .. low_s4

Every tile therefore always holds a contiguous slice prefix ``0..d``, which
keeps the channel-autoregressive context of each tile valid.

The *uniform* baseline sends the very same 15 streams slice-major
(``s0: high, mid, low``, ``s1: ...``). Only the transmission order differs; the
bytes on the wire are identical.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .importance import region_mask

REGIONS = ("high", "mid", "low")
CONTROL_STREAMS = ("header", "priority", "z")

# Protection classes, most to least critical.
P0C, P0S, P1, P2 = "P0c", "P0s", "P1", "P2"
CLASS_ORDER = (P0C, P0S, P1, P2)
CLASS_RANK = {c: i for i, c in enumerate(CLASS_ORDER)}


@dataclass(frozen=True)
class Group:
    region: str
    slice_index: int

    @property
    def name(self) -> str:
        return f"{self.region}_s{self.slice_index}"

    @staticmethod
    def parse(name: str) -> "Group":
        region, s = name.rsplit("_s", 1)
        return Group(region, int(s))


def roi_first_groups(num_slices: int) -> list[Group]:
    """PASG order: each region to full slice depth, high -> mid -> low."""
    return [Group(r, s) for r in REGIONS for s in range(num_slices)]


def uniform_groups(num_slices: int) -> list[Group]:
    """Baseline order: slice-major, regions interleaved within a slice."""
    return [Group(r, s) for s in range(num_slices) for r in REGIONS]


def protection_class(stream: str) -> str:
    """Protection class of a stream (control stream name or group name).

    * ``P0c``: header, priority map, hyperprior ``z`` and each region's
      slice-0 root group (losing any of these blocks the region's prefix);
    * ``P0s``: remaining high-saliency groups;
    * ``P1``: remaining mid-saliency groups;
    * ``P2``: remaining low-saliency groups.
    """
    if stream in CONTROL_STREAMS:
        return P0C
    g = Group.parse(stream)
    if g.slice_index == 0:
        return P0C
    return {"high": P0S, "mid": P1, "low": P2}[g.region]


def decodable_groups(received: set[str], num_slices: int, rule: str = "prefix") -> list[str]:
    """Groups that can be decoded *exactly* from a set of completely received groups.

    ``prefix``: the longest ROI-first prefix of received groups (the receiver
    accepts nothing after the first missing group).

    ``closure``: the entropy parameters of group ``(r, s)`` depend only on
    slices ``< s``, so the group is exact whenever it arrived and every group
    sent before it with a lower slice index is itself decodable. This keeps
    e.g. ``mid_s0`` when ``high_s3`` is lost. It is never worse than
    ``prefix`` and is also bit-exact.

    Decoding a group whose context is incomplete would desynchronize its rANS
    stream, so no other rule is offered.
    """
    order = roi_first_groups(num_slices)
    if rule == "prefix":
        out = []
        for g in order:
            if g.name not in received:
                break
            out.append(g.name)
        return out
    if rule == "closure":
        ok: list[Group] = []
        for i, g in enumerate(order):
            deps = [h for h in order[:i] if h.slice_index < g.slice_index]
            if g.name in received and all(h in ok for h in deps):
                ok.append(g)
        return [g.name for g in ok]
    raise ValueError(f"unknown rule {rule!r}; expected 'prefix' or 'closure'")


def stage_masks(priority: torch.Tensor, y_shape: tuple[int, int], tile_size: int,
                num_slices: int) -> list[tuple[str, list[torch.Tensor]]]:
    """Per-group latent masks in ROI-first order.

    Returns ``[(group_name, [mask_slice0, ..., mask_slice{S-1}])]``; for group
    ``(r, s)`` only ``mask[s]`` is non-empty and equals region ``r``.
    """
    empty = torch.zeros((1, 1, *y_shape), dtype=torch.bool, device=priority.device)
    regions = {r: region_mask(priority, r, y_shape, tile_size) for r in REGIONS}
    stages = []
    for g in roi_first_groups(num_slices):
        masks = [empty for _ in range(num_slices)]
        masks[g.slice_index] = regions[g.region]
        stages.append((g.name, masks))
    return stages
