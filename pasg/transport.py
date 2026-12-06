"""Windowed selective-repeat transmission with class-based protection.

The sender transmits windows of ``W`` frames. After each window the receiver
reports which frames are missing; lost frames are re-queued at the head of the
next window (most critical class first) as long as their class has send budget
left. Protection profiles give the *total* number of sends per class
``(P0c, P0s, P1, P2)``:

    good   (1, 1, 1, 1)   no retransmission
    medium (3, 3, 2, 1)
    bad    (4, 4, 2, 1)

To keep airtime matched, every queued retransmission drops one not-yet-sent
``P2`` frame from the tail of the schedule, so protection reallocates a fixed
budget instead of enlarging it. Window probe / feedback frames are charged
airtime but assumed lossless.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from .channel import ErasureTrace
from .packets import Packet, class_rank, send_order
from .schedule import P0C, P0S, P1, P2

RETRY_PROFILES = {
    "good":   {P0C: 1, P0S: 1, P1: 1, P2: 1},
    "medium": {P0C: 3, P0S: 3, P1: 2, P2: 1},
    "bad":    {P0C: 4, P0S: 4, P1: 2, P2: 1},
}


def lora_airtime_s(payload_bytes: int, sf: int = 8, bw_hz: int = 125_000, coding_rate_offset: int = 1,
                   preamble_symbols: int = 8, crc_enabled: int = 1, implicit_header: int = 0) -> float:
    """Semtech LoRa time-on-air of one frame."""
    if sf < 6 or bw_hz <= 0:
        return 0.0
    low_data_rate_opt = 1 if (sf >= 11 and bw_hz == 125_000) else 0
    t_sym = (2 ** sf) / bw_hz
    t_preamble = (preamble_symbols + 4.25) * t_sym
    numerator = 8 * payload_bytes - 4 * sf + 28 + 16 * crc_enabled - 20 * implicit_header
    denominator = 4 * (sf - 2 * low_data_rate_opt)
    if denominator <= 0:
        return 0.0
    payload_symbols = 8 + max(math.ceil(numerator / denominator) * (coding_rate_offset + 4), 0)
    return t_preamble + payload_symbols * t_sym


def _win_end_bytes(members: int) -> int:   # window-end probe
    return 6 + 2 * members


def _feedback_bytes(missing: int) -> int:  # receiver feedback (missing list)
    return 11 + 2 * missing


@dataclass
class TransmissionResult:
    received: set[int]                    # seq of every frame that arrived
    delivered_at: dict[int, float]        # seq -> cumulative airtime (s) when it first arrived
    airtime_s: float                      # total airtime incl. probe / feedback frames
    frames_sent: int
    retransmissions: int
    dropped_p2: int                       # P2 frames never sent to fund retransmissions
    packets: list[Packet] = field(repr=False, default_factory=list)

    def frames_within(self, budget_s: float | None = None) -> list[Packet]:
        """Frames delivered within an airtime budget (all if ``None``)."""
        by_seq = {p.seq: p for p in self.packets}
        if budget_s is None:
            return [by_seq[s] for s in sorted(self.received)]
        return [by_seq[s] for s, t in sorted(self.delivered_at.items()) if t <= budget_s]


def simulate(packets: list[Packet], trace: ErasureTrace, *, order: str = "roi_first",
             profile: str | None = None, window: int = 24, sf: int = 8,
             bw_hz: int = 125_000) -> TransmissionResult:
    """Send ``packets`` over ``trace``.

    Args:
        order: ``"roi_first"`` (PASG) or ``"uniform"`` (slice-major baseline).
        profile: ``None`` (single pass, no retransmission) or a key of
            :data:`RETRY_PROFILES`.
    """
    rows = {p.seq: p for p in packets}
    pending = deque(send_order(packets, order))
    prof = RETRY_PROFILES[profile] if profile else None

    retx: list[int] = []
    sent_count: dict[int, int] = {}
    dropped: set[int] = set()
    received: set[int] = set()
    delivered_at: dict[int, float] = {}
    slot = frames = retx_frames = 0
    airtime_data = airtime_ctrl = 0.0

    def drop_tail_p2(n: int) -> None:
        victims = 0
        for p in reversed(pending):
            if victims == n:
                break
            if p.protection_class == P2 and p.seq not in dropped:
                dropped.add(p.seq)
                victims += 1

    while True:
        # Window: queued retransmissions first (most critical class first), then fresh frames.
        retx.sort(key=lambda s: (class_rank(rows[s]), s))
        members: list[int] = []
        is_retx: dict[int, bool] = {}
        while retx and len(members) < window:
            seq = retx.pop(0)
            if seq not in members:
                members.append(seq)
                is_retx[seq] = True
        while pending and len(members) < window:
            p = pending.popleft()
            if p.seq in dropped or p.seq in members:
                continue
            members.append(p.seq)
            is_retx[p.seq] = False
        if not members:
            break

        for seq in members:
            lost = trace.erased(slot)
            slot += 1
            frames += 1
            retx_frames += int(is_retx[seq])
            sent_count[seq] = sent_count.get(seq, 0) + 1
            airtime_data += lora_airtime_s(rows[seq].nbytes, sf, bw_hz)
            if not lost:
                received.add(seq)

        missing = [s for s in members if s not in received]
        airtime_ctrl += lora_airtime_s(_win_end_bytes(len(members)), sf, bw_hz)
        airtime_ctrl += lora_airtime_s(_feedback_bytes(len(missing)), sf, bw_hz)
        now = airtime_data + airtime_ctrl
        for seq in members:
            if seq in received and seq not in delivered_at:
                delivered_at[seq] = now

        if prof is not None:
            queued = 0
            for seq in missing:
                if sent_count[seq] < prof[rows[seq].protection_class] and seq not in retx:
                    retx.append(seq)
                    queued += 1
            drop_tail_p2(queued)

    return TransmissionResult(received=received, delivered_at=delivered_at,
                              airtime_s=airtime_data + airtime_ctrl,
                              frames_sent=frames, retransmissions=retx_frames,
                              dropped_p2=len(dropped), packets=list(packets))
