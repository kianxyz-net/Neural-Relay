"""Ring buffer of the most recent grid samples (filtered + raw + validity flags)."""
from __future__ import annotations

import numpy as np


class RingBuffer:
    """Fixed-capacity ring buffer indexed by absolute grid sample index.

    Stores, per grid sample: filtered selected channels (n_sel), raw channels (n_raw, used for
    rail checks), ``valid``, ``interp`` and ``glitch`` (repaired glitch row / channel spike) flags.
    """

    def __init__(self, n_sel: int, n_raw: int, capacity: int):
        self.cap = int(capacity)
        self.f = np.zeros((n_sel, self.cap))
        self.r = np.zeros((n_raw, self.cap))
        self.valid = np.zeros(self.cap, bool)
        self.interp = np.zeros(self.cap, bool)
        self.glitch = np.zeros(self.cap, bool)
        self.n_total = 0                       # absolute index of the next sample to write

    def append(self, f: np.ndarray, r: np.ndarray, valid: np.ndarray, interp: np.ndarray,
               glitch: np.ndarray | None = None):
        k = f.shape[1]
        if k == 0:
            return
        if glitch is None:
            glitch = np.zeros(k, bool)
        if k > self.cap:                        # only the last cap samples can be kept
            f, r, valid, interp, glitch = f[:, -self.cap:], r[:, -self.cap:], \
                valid[-self.cap:], interp[-self.cap:], glitch[-self.cap:]
            self.n_total += k - self.cap
            k = self.cap
        idx = (self.n_total + np.arange(k)) % self.cap
        self.f[:, idx] = f
        self.r[:, idx] = r
        self.valid[idx] = valid
        self.interp[idx] = interp
        self.glitch[idx] = glitch
        self.n_total += k

    @property
    def oldest(self) -> int:
        return max(0, self.n_total - self.cap)

    def get(self, end: int, length: int):
        """Samples with absolute indices [end-length+1, end] (inclusive end)."""
        start = end - length + 1
        if start < self.oldest or end >= self.n_total or start < 0:
            raise IndexError(f"window [{start},{end}] not in buffer "
                             f"[{self.oldest},{self.n_total - 1}]")
        idx = np.arange(start, end + 1) % self.cap
        return self.f[:, idx], self.r[:, idx], self.valid[idx], self.interp[idx], self.glitch[idx]
