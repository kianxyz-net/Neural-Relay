"""Cheap per-window online signal-quality checks (thresholds in config/online/default.yaml).

Deliberately independent of bci.qc (Subagent B); the orchestrator may swap it later.
Checks, per selected channel, on the current window:
  flat     : std of the filtered signal < ``flat_std_uv`` (in every band)
  rail     : |raw| >= ``rail_uv`` anywhere (ADS1299 at gain 1 saturates at ±4.5e6 µV)
  p2p      : filtered peak-to-peak > ``p2p_uv`` (in any band)
  interp   : fraction of interpolated samples in the window > ``max_interp_frac``
  invalid  : fraction of invalid (long gap) samples > ``max_invalid_frac``
  noise    : median (over channels) filtered std of band 1 > ``max_med_sd_uv`` (optional)
  common   : mean pairwise channel correlation of band 1 > ``max_mean_corr`` (optional).
             Together these catch reference/bias faults and broadband interference that
             stay under the p2p limit but are far outside the training data (out-of-
             distribution windows otherwise saturate the classifier).
The window is ``ok`` when no window-level flag is set and at most ``max_bad_channels``
channels are flagged.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DEFAULTS = {
    "flat_std_uv": 0.05,
    "rail_uv": 4.0e6,
    "p2p_uv": 250.0,
    "max_interp_frac": 0.15,
    "max_invalid_frac": 0.03,   # same rule as offline epochs.make_windows (orchestrator decision)
    "max_bad_channels": 0,      # flagged channels tolerated before the window is bad
    "max_med_sd_uv": None,      # set per model from its training windows (None = off)
    "max_mean_corr": None,
}


@dataclass
class Quality:
    ok: bool
    flags: list = field(default_factory=list)          # e.g. ["p2p", "interp"]
    bad_channels: list = field(default_factory=list)   # indices into the selected channels
    interp_frac: float = 0.0
    invalid_frac: float = 0.0

    def label(self) -> str:
        return "ok" if self.ok else "+".join(self.flags) or "bad"


class QualityChecker:
    def __init__(self, params: dict | None = None, n_bands: int = 1,
                 raw_idx: list[int] | None = None):
        self.p = {**DEFAULTS, **(params or {})}
        self.n_bands = n_bands
        self.raw_idx = raw_idx

    def __call__(self, f: np.ndarray, raw: np.ndarray, valid: np.ndarray,
                 interp: np.ndarray) -> Quality:
        """f: filtered window (n_bands*K, s); raw: raw window (8, s) µV."""
        p = self.p
        K = f.shape[0] // self.n_bands
        fb = f.reshape(self.n_bands, K, -1)
        std = fb.std(axis=2)                           # (n_bands, K)
        p2p = np.ptp(fb, axis=2)
        r = raw if self.raw_idx is None else raw[self.raw_idx]
        flat = (std < p["flat_std_uv"]).all(axis=0)
        big = (p2p > p["p2p_uv"]).any(axis=0)
        rail = (np.abs(r) >= p["rail_uv"]).any(axis=1)
        if len(rail) != K:
            rail = np.zeros(K, bool)
        ch_flags = {"flat": flat, "p2p": big, "rail": rail}
        bad_ch = flat | big | rail
        flags = [n for n, m in ch_flags.items() if m.any()]
        ifrac = float(interp.mean())
        vfrac = float(1 - valid.mean())
        win_bad = False
        if ifrac > p["max_interp_frac"]:
            flags.append("interp"); win_bad = True
        if vfrac > p["max_invalid_frac"]:
            flags.append("invalid"); win_bad = True
        if p.get("max_med_sd_uv") is not None and float(np.median(std[0])) > p["max_med_sd_uv"]:
            flags.append("noise"); win_bad = True
        if p.get("max_mean_corr") is not None and K > 1:
            c = np.corrcoef(fb[0])
            if float(c[np.triu_indices(K, 1)].mean()) > p["max_mean_corr"]:
                flags.append("common"); win_bad = True
        ok = bool((not win_bad) and bad_ch.sum() <= int(p["max_bad_channels"]))
        return Quality(ok, flags, np.where(bad_ch)[0].tolist(), ifrac, vfrac)
