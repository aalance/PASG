"""Packet-erasure channels.

An :class:`ErasureTrace` is a reproducible sequence of per-slot erasure bits.
Every transmission slot ``k`` (first sends and retransmissions alike) reads bit
``k``, so different send orders or protection profiles can be compared on the
*same* channel realization (paired design).
"""
from __future__ import annotations

import numpy as np

# Operating points used in the paper.
CHANNELS = {
    "per0.15": ("iid", {"per": 0.15}),
    "per0.30": ("iid", {"per": 0.30}),
    # Gilbert-Elliott: good->bad 0.10, bad->good 0.30, erasure 2% / 70%.
    "ge_severe": ("ge", {"p_gb": 0.10, "r_bg": 0.30, "e_good": 0.02, "e_bad": 0.70}),
}


class ErasureTrace:
    """Lazily extended erasure sequence for an i.i.d. or Gilbert-Elliott channel.

    Args:
        kind: ``"iid"`` or ``"ge"``.
        seed: integer seed or ``np.random.SeedSequence``.
        per: erasure probability (``iid``).
        p_gb, r_bg, e_good, e_bad: GE transition / erasure probabilities. The
            chain starts from its stationary distribution.
    """

    def __init__(self, kind: str = "iid", seed=0, *, per: float = 0.0, p_gb: float = 0.1,
                 r_bg: float = 0.3, e_good: float = 0.02, e_bad: float = 0.7, init_len: int = 256):
        if kind not in ("iid", "ge"):
            raise ValueError(f"unknown channel kind {kind!r}")
        self.kind = kind
        self.rng = np.random.default_rng(seed)
        self.per = per
        self.p_gb, self.r_bg, self.e_good, self.e_bad = p_gb, r_bg, e_good, e_bad
        self.bits: list[bool] = []
        if kind == "ge":
            pi_bad = p_gb / (p_gb + r_bg)
            self.state = 1 if self.rng.random() < pi_bad else 0
        self._extend(max(1, init_len))

    @classmethod
    def preset(cls, name: str, seed=0, **kwargs) -> "ErasureTrace":
        """One of :data:`CHANNELS` (``per0.15``, ``per0.30``, ``ge_severe``)."""
        kind, params = CHANNELS[name]
        return cls(kind, seed, **params, **kwargs)

    def _extend(self, n: int) -> None:
        if self.kind == "iid":
            self.bits.extend((self.rng.random(n) < self.per).tolist())
            return
        for _ in range(n):
            pe = self.e_good if self.state == 0 else self.e_bad
            self.bits.append(bool(self.rng.random() < pe))
            if self.state == 0:
                if self.rng.random() < self.p_gb:
                    self.state = 1
            elif self.rng.random() < self.r_bg:
                self.state = 0

    def erased(self, k: int) -> bool:
        """True if transmission slot ``k`` is erased."""
        if k >= len(self.bits):
            self._extend(max(256, k + 1 - len(self.bits)))
        return self.bits[k]
