"""PASG: ROI-first, packet-progressive transmission for a frozen learned image codec."""
from .channel import CHANNELS, ErasureTrace
from .codec import PASGBitstream, PASGCodec, load_tcm
from .packets import Packet, depacketize, packetize, send_order
from .schedule import protection_class, roi_first_groups, uniform_groups
from .transport import RETRY_PROFILES, TransmissionResult, lora_airtime_s, simulate

__version__ = "1.0.0"

__all__ = [
    "CHANNELS", "ErasureTrace",
    "PASGBitstream", "PASGCodec", "load_tcm",
    "Packet", "depacketize", "packetize", "send_order",
    "protection_class", "roi_first_groups", "uniform_groups",
    "RETRY_PROFILES", "TransmissionResult", "lora_airtime_s", "simulate",
]
