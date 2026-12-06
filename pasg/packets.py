"""Packetization: split every stream into fixed-size, CRC-protected frames.

Frame layout (10-byte header + payload, 232 bytes on air by default)::

    magic u16 | stream_id u8 | chunk u16 | n_chunks u16 | reserved u8 | crc16 u16 | payload

``stream_id`` 0/1/2 are the header, priority map and hyperprior ``z``; data
groups follow in ROI-first order. A group is usable only if all of its frames
arrive (an rANS stream is not randomly accessible).
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from typing import Iterable

from .codec import PASGBitstream
from .schedule import CLASS_RANK, CONTROL_STREAMS, Group, REGIONS, protection_class

FRAME_MAGIC = 0x5047  # "PG"
_FRAME = struct.Struct(">HBHHB")  # without crc
FRAME_HEADER_BYTES = _FRAME.size + 2
DEFAULT_PAYLOAD_BYTES = 222  # 232-byte LoRa frame


@dataclass(frozen=True)
class Packet:
    seq: int          # position in the ROI-first send order
    stream: str       # "header" | "priority" | "z" | group name
    stream_id: int
    chunk: int
    n_chunks: int
    payload: bytes

    @property
    def protection_class(self) -> str:
        return protection_class(self.stream)

    @property
    def nbytes(self) -> int:
        """On-air frame size in bytes."""
        return FRAME_HEADER_BYTES + len(self.payload)

    def to_bytes(self) -> bytes:
        head = _FRAME.pack(FRAME_MAGIC, self.stream_id, self.chunk, self.n_chunks, 0)
        crc = zlib.crc32(head + self.payload) & 0xFFFF
        return head + struct.pack(">H", crc) + self.payload


def parse_frame(frame: bytes) -> tuple[int, int, int, bytes] | None:
    """Parse a frame; returns ``(stream_id, chunk, n_chunks, payload)`` or None if corrupt."""
    if len(frame) < FRAME_HEADER_BYTES:
        return None
    magic, sid, chunk, n_chunks, _ = _FRAME.unpack_from(frame)
    (crc,) = struct.unpack_from(">H", frame, _FRAME.size)
    payload = frame[FRAME_HEADER_BYTES:]
    if magic != FRAME_MAGIC or zlib.crc32(frame[: _FRAME.size] + payload) & 0xFFFF != crc:
        return None
    return sid, chunk, n_chunks, payload


def packetize(bs: PASGBitstream, payload_bytes: int = DEFAULT_PAYLOAD_BYTES) -> list[Packet]:
    """All frames of a bitstream, in ROI-first send order (control first)."""
    packets: list[Packet] = []
    for sid, name in enumerate(bs.stream_names()):
        data = bs.stream_bytes(name)
        if not data:
            continue
        chunks = [data[i: i + payload_bytes] for i in range(0, len(data), payload_bytes)]
        for ci, chunk in enumerate(chunks):
            packets.append(Packet(len(packets), name, sid, ci, len(chunks), chunk))
    return packets


def _uniform_key(p: Packet) -> tuple:
    if p.stream in CONTROL_STREAMS:
        return (0, CONTROL_STREAMS.index(p.stream), 0, p.chunk)
    g = Group.parse(p.stream)
    return (1, g.slice_index, REGIONS.index(g.region), p.chunk)


def send_order(packets: list[Packet], order: str = "roi_first") -> list[Packet]:
    """``roi_first`` (PASG) or ``uniform`` (slice-major baseline) send order."""
    if order == "roi_first":
        return sorted(packets, key=lambda p: p.seq)
    if order == "uniform":
        return sorted(packets, key=_uniform_key)
    raise ValueError(f"unknown order {order!r}")


def class_rank(p: Packet) -> int:
    return CLASS_RANK[p.protection_class]


def depacketize(frames: Iterable[bytes | Packet]) -> tuple[PASGBitstream | None, set[str]]:
    """Receiver side: rebuild the bitstream from whatever frames arrived.

    Returns ``(bitstream, received_groups)``. ``bitstream`` is None when a
    control stream (header, priority map or ``z``) is incomplete, because then
    nothing can be decoded. Groups with missing or corrupt frames are left out.
    """
    chunks: dict[int, dict[int, bytes]] = {}
    totals: dict[int, int] = {}
    for f in frames:
        parsed = parse_frame(f.to_bytes() if isinstance(f, Packet) else f)
        if parsed is None:
            continue
        sid, ci, n, payload = parsed
        chunks.setdefault(sid, {})[ci] = payload
        totals[sid] = n

    def assemble(sid: int) -> bytes | None:
        got = chunks.get(sid, {})
        n = totals.get(sid)
        if n is None or len(got) != n:
            return None
        return b"".join(got[i] for i in range(n))

    head = assemble(0)
    if head is None:
        return None, set()
    try:
        bs = PASGBitstream.from_header(head)
    except ValueError:
        return None, set()
    names = bs.stream_names()
    streams = {}
    for sid, name in enumerate(names[1:], start=1):
        data = assemble(sid)
        if data is not None and bs.check_stream(name, data):
            streams[name] = data
    if "priority" not in streams or "z" not in streams:
        return None, set()
    bs.priority, bs.z = streams["priority"], streams["z"]
    bs.groups = {n: streams[n] for n in bs.group_names if n in streams}
    return bs, set(bs.groups)
