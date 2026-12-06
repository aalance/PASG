"""Schedule, receiver rules, framing, channels and ARQ (no checkpoint needed)."""
import random

import pytest

from pasg import ErasureTrace, PASGBitstream, depacketize, packetize, send_order, simulate
from pasg.packets import FRAME_HEADER_BYTES
from pasg.schedule import (
    P0C, P0S, P1, P2, decodable_groups, protection_class, roi_first_groups, uniform_groups,
)
from pasg.transport import lora_airtime_s

S = 5
NAMES = [g.name for g in roi_first_groups(S)]


def fake_bitstream(seed=0, empty=()):
    rng = random.Random(seed)
    rand = lambda n: bytes(rng.getrandbits(8) for _ in range(n))  # noqa: E731
    groups = {n: (b"" if n in empty else rand(rng.randint(50, 900))) for n in NAMES}
    return PASGBitstream(image_size=(512, 768), pad=(0, 0, 0, 0), y_shape=(32, 48), z_shape=(8, 12),
                         tile_size=4, num_slices=S, priority=rand(30), z=rand(700), groups=groups)


# -- schedule -------------------------------------------------------------------

def test_orders_cover_the_same_groups():
    roi, uni = roi_first_groups(S), uniform_groups(S)
    assert len(roi) == 15 and set(roi) == set(uni)
    assert [g.name for g in roi[:6]] == ["high_s0", "high_s1", "high_s2", "high_s3", "high_s4", "mid_s0"]
    assert [g.name for g in uni[:4]] == ["high_s0", "mid_s0", "low_s0", "high_s1"]


def test_protection_classes():
    for s in ("header", "priority", "z", "high_s0", "mid_s0", "low_s0"):
        assert protection_class(s) == P0C
    assert protection_class("high_s3") == P0S
    assert protection_class("mid_s1") == P1
    assert protection_class("low_s4") == P2


# -- receiver rules -------------------------------------------------------------

@pytest.mark.parametrize("rule", ["prefix", "closure"])
def test_everything_received(rule):
    assert decodable_groups(set(NAMES), S, rule) == NAMES


def test_single_loss_example():
    received = set(NAMES) - {"high_s3"}
    assert decodable_groups(received, S, "prefix") == ["high_s0", "high_s1", "high_s2"]
    lost = set(NAMES) - set(decodable_groups(received, S, "closure"))
    assert lost == {"high_s3", "high_s4", "mid_s4", "low_s4"}


def test_closure_is_superset_and_dependency_closed():
    rng = random.Random(0)
    order = roi_first_groups(S)
    for _ in range(500):
        received = {n for n in NAMES if rng.random() < 0.7}
        prefix = decodable_groups(received, S, "prefix")
        closure = decodable_groups(received, S, "closure")
        assert set(prefix) <= set(closure) <= received
        for i, g in enumerate(order):
            if g.name in closure:
                deps = [h.name for h in order[:i] if h.slice_index < g.slice_index]
                assert set(deps) <= set(closure)


def test_unknown_rule():
    with pytest.raises(ValueError):
        decodable_groups(set(NAMES), S, "anything")


# -- framing --------------------------------------------------------------------

def test_header_roundtrip():
    bs = fake_bitstream()
    back = PASGBitstream.from_header(bs.header())
    assert back.image_size == bs.image_size and back.y_shape == bs.y_shape
    for name in ["priority", "z"] + NAMES:
        assert back.check_stream(name, bs.stream_bytes(name))
    bad = bytearray(bs.header())
    bad[10] ^= 0xFF
    with pytest.raises(ValueError):
        PASGBitstream.from_header(bytes(bad))


def test_packet_roundtrip_and_losses():
    bs = fake_bitstream(empty={"low_s4"})
    packets = packetize(bs)
    assert all(p.nbytes <= 232 for p in packets)
    assert [p.seq for p in packets] == list(range(len(packets)))

    rx, received = depacketize([p.to_bytes() for p in packets])
    assert rx.z == bs.z and rx.priority == bs.priority
    assert received == {n for n in NAMES if bs.groups[n]}
    assert all(rx.groups[n] == bs.groups[n] for n in received)

    # A group with one missing frame is dropped; others survive.
    victim = next(p for p in packets if p.stream == "mid_s2")
    _, received = depacketize([p for p in packets if p is not victim])
    assert "mid_s2" not in received and "mid_s1" in received

    # A corrupted frame counts as missing.
    frames = [p.to_bytes() for p in packets]
    i = next(k for k, p in enumerate(packets) if p.stream == "high_s1")
    frames[i] = frames[i][:FRAME_HEADER_BYTES] + bytes([frames[i][FRAME_HEADER_BYTES] ^ 1]) + frames[i][FRAME_HEADER_BYTES + 1:]
    _, received = depacketize(frames)
    assert "high_s1" not in received

    # Losing any control stream makes the image undecodable.
    for stream in ("header", "priority", "z"):
        lost = next(p for p in packets if p.stream == stream)
        assert depacketize([p for p in packets if p is not lost]) == (None, set())


def test_send_orders():
    packets = packetize(fake_bitstream())
    roi = send_order(packets, "roi_first")
    uni = send_order(packets, "uniform")
    assert sorted(p.seq for p in uni) == [p.seq for p in roi]
    first_group = next(i for i, p in enumerate(uni) if "_s" in p.stream)
    control = [p.stream for p in uni[:first_group]]
    assert sorted(set(control), key=control.index) == ["header", "priority", "z"]
    slices = [int(p.stream.rsplit("_s", 1)[1]) for p in uni if "_s" in p.stream]
    assert slices == sorted(slices)
    with pytest.raises(ValueError):
        send_order(packets, "random")


# -- channels -------------------------------------------------------------------

@pytest.mark.parametrize("name", ["per0.15", "per0.30", "ge_severe"])
def test_trace_is_reproducible(name):
    a, b = ErasureTrace.preset(name, seed=3), ErasureTrace.preset(name, seed=3)
    assert [a.erased(k) for k in range(2000)] == [b.erased(k) for k in range(2000)]
    c = ErasureTrace.preset(name, seed=4)
    assert [a.erased(k) for k in range(2000)] != [c.erased(k) for k in range(2000)]


def test_erasure_rates():
    n = 50_000
    iid = ErasureTrace.preset("per0.30", seed=0)
    assert abs(sum(iid.erased(k) for k in range(n)) / n - 0.30) < 0.01
    ge = ErasureTrace.preset("ge_severe", seed=0)
    expected = 0.75 * 0.02 + 0.25 * 0.70  # stationary: P(bad) = 0.1 / (0.1 + 0.3)
    assert abs(sum(ge.erased(k) for k in range(n)) / n - expected) < 0.02


# -- ARQ ------------------------------------------------------------------------

def test_lossless_channel_delivers_everything():
    packets = packetize(fake_bitstream())
    res = simulate(packets, ErasureTrace("iid", 0, per=0.0), order="uniform", profile="bad")
    assert res.received == {p.seq for p in packets}
    assert res.frames_sent == len(packets) and res.retransmissions == 0 and res.dropped_p2 == 0


@pytest.mark.parametrize("profile", [None, "good", "medium", "bad"])
@pytest.mark.parametrize("order", ["roi_first", "uniform"])
def test_matched_airtime_accounting(order, profile):
    packets = packetize(fake_bitstream())
    res = simulate(packets, ErasureTrace.preset("ge_severe", seed=1), order=order, profile=profile)
    assert res.frames_sent == len(packets) - res.dropped_p2 + res.retransmissions
    assert res.dropped_p2 <= res.retransmissions
    if profile in (None, "good"):
        assert res.retransmissions == 0 and res.frames_sent == len(packets)
    assert res.received <= {p.seq for p in packets}
    times = sorted(res.delivered_at.values())
    assert times and times[-1] <= res.airtime_s + 1e-9


def test_budget_truncation():
    packets = packetize(fake_bitstream())
    res = simulate(packets, ErasureTrace.preset("per0.15", seed=0), profile="medium")
    full = res.frames_within(None)
    half = res.frames_within(res.airtime_s / 2)
    assert {p.seq for p in half} < {p.seq for p in full}
    assert res.frames_within(0.0) == []


def test_lora_airtime_monotone():
    t = [lora_airtime_s(n) for n in (10, 50, 120, 232)]
    assert all(x > 0 for x in t) and t == sorted(t)
    assert lora_airtime_s(232, sf=9) > lora_airtime_s(232, sf=8)
