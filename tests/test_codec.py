"""End-to-end codec tests. Skipped unless a TCM checkpoint is available.

Set ``PASG_CHECKPOINT`` or place ``checkpoints/mse_lambda_0.05.pth.tar``.
"""
import os
from pathlib import Path

import pytest
import torch

from pasg import PASGBitstream, PASGCodec, depacketize, packetize
from pasg.importance import load_saliency
from pasg.metrics import evaluate, load_image, region_masks
from pasg.schedule import decodable_groups

ROOT = Path(__file__).resolve().parents[1]
CKPT = Path(os.environ.get("PASG_CHECKPOINT", ROOT / "checkpoints" / "mse_lambda_0.05.pth.tar"))
pytestmark = pytest.mark.skipif(not CKPT.is_file(), reason=f"no TCM checkpoint at {CKPT}")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def setup():
    if DEVICE == "cpu":
        torch.set_num_threads(max(4, torch.get_num_threads()))
    codec = PASGCodec.from_checkpoint(CKPT, device=DEVICE)
    ref, x = load_image(ROOT / "assets" / "kodim24.png", DEVICE)
    sal = load_saliency(ROOT / "assets" / "kodim24_saliency.npy")
    # 256x320 crop: small and exercises the reflect padding path.
    ys, xs = slice(128, 384), slice(192, 512)
    ref, x, sal = ref[ys, xs].copy(), x[..., ys, xs].contiguous(), sal[ys, xs].copy()
    bs = codec.encode(x, sal)
    return codec, ref, x, bs, region_masks(bs)


def test_bitstream_layout(setup):
    codec, ref, x, bs, _ = setup
    assert bs.image_size == (256, 320) and any(bs.pad)
    assert bs.group_names == list(bs.groups)
    head = PASGBitstream.from_header(bs.header())
    assert all(head.check_stream(n, bs.stream_bytes(n)) for n in ["priority", "z"] + bs.group_names)
    assert bs.num_bytes(0) < bs.num_bytes(5) < bs.num_bytes()


def test_decode_is_deterministic_and_survives_framing(setup):
    codec, ref, x, bs, _ = setup
    a = codec.decode(bs)
    b = codec.decode(bs)
    rx, received = depacketize(packetize(bs))
    c = codec.decode(rx, received)
    assert a.shape == x.shape
    assert torch.equal(a, b) and torch.equal(a, c)


def test_progressive_quality(setup):
    codec, ref, x, bs, masks = setup
    m0 = evaluate(codec.decode(bs, 0), ref, x, masks)
    m5 = evaluate(codec.decode(bs, 5), ref, x, masks)
    m15 = evaluate(codec.decode(bs, 15), ref, x, masks)
    assert m5["high"] > m0["high"] + 5.0           # the ROI is refined first
    assert m15["psnr"] > m5["psnr"] + 5.0          # the rest follows
    assert m15["high"] - m5["high"] < 3.0          # ROI is near final quality after 5 groups


def test_closure_decoding_with_a_gap(setup):
    codec, ref, x, bs, masks = setup
    received = set(bs.group_names) - {"high_s3"}
    used = decodable_groups(received, bs.num_slices, "closure")
    full = codec.decode(bs, received, rule="closure")
    same = codec.decode(bs, used, rule="prefix" if used == bs.group_names[:len(used)] else "closure")
    assert torch.isfinite(full).all()
    assert torch.equal(full, same)                 # only the decodable set matters
    m_closure = evaluate(full, ref, x, masks)
    m_prefix = evaluate(codec.decode(bs, received, rule="prefix"), ref, x, masks)
    assert m_closure["psnr"] > m_prefix["psnr"]    # closure keeps mid/low groups after the gap


def test_rejects_wrong_input(setup):
    codec, ref, x, bs, _ = setup
    with pytest.raises(ValueError):
        codec.encode(x, torch.zeros(10, 10))
    with pytest.raises(ValueError):
        codec.decode(bs, rule="anything")
