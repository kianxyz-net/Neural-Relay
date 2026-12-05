"""Preprocessing (orchestrator-owned). See SPEC.md (Preprocessing).

The deployment chain is causal and stateful, so it gives identical results whether it is applied
offline to a whole recording or online chunk by chunk:
    DC removal (causal 1st-order high-pass at ``dc_hz``, or only the band-pass high edge)
    -> 60 Hz notch (iirnotch, Q=30) -> Butterworth band-pass (order 4, SOS).
These stages are combined into a single SOS cascade, which ``CausalFilter`` runs with carried
``zi``. Zero-phase filtering (``sosfiltfilt``) is available ONLY for comparison and is marked
non-deployable.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import signal

from .io import FS, CH_NAMES

WARMUP_S = 5.0


@dataclass(frozen=True)
class FilterSpec:
    band: tuple[float, float] | None = (8.0, 30.0)   # None -> no band-pass
    order: int = 4
    notch_hz: float | None = 60.0
    notch_q: float = 30.0
    highpass_hz: float | None = 0.5                   # applied in addition to the band (DC/drift)
    fs: float = FS

    def key(self) -> str:
        return f"bp{self.band}_o{self.order}_n{self.notch_hz}q{self.notch_q}_hp{self.highpass_hz}"


def design_sos(spec: FilterSpec) -> np.ndarray:
    parts = []
    nyq = spec.fs / 2
    if spec.highpass_hz:
        parts.append(signal.butter(2, spec.highpass_hz / nyq, btype="highpass", output="sos"))
    if spec.notch_hz and spec.notch_hz < nyq:
        b, a = signal.iirnotch(spec.notch_hz, spec.notch_q, fs=spec.fs)
        parts.append(signal.tf2sos(b, a))
        h2 = 2 * spec.notch_hz
        if h2 < nyq - 1 and (spec.band is None or spec.band[1] > h2 - 5):
            b, a = signal.iirnotch(h2, spec.notch_q, fs=spec.fs)
            parts.append(signal.tf2sos(b, a))
    if spec.band is not None:
        lo, hi = spec.band
        if lo is None or lo <= 0:
            parts.append(signal.butter(spec.order, hi / nyq, btype="lowpass", output="sos"))
        elif hi is None or hi >= nyq:
            parts.append(signal.butter(spec.order, lo / nyq, btype="highpass", output="sos"))
        else:
            parts.append(signal.butter(spec.order, [lo / nyq, hi / nyq], btype="bandpass",
                                       output="sos"))
    if not parts:
        return np.array([[1, 0, 0, 1, 0, 0]], float)
    return np.vstack(parts)


class CausalFilter:
    """Stateful multichannel causal SOS filter (identical offline and online)."""

    def __init__(self, spec: FilterSpec, n_ch: int = len(CH_NAMES)):
        self.spec = spec
        self.sos = design_sos(spec)
        self.n_ch = n_ch
        self.zi = None

    def reset(self, x0: np.ndarray | None = None):
        """Initialise state. If ``x0`` (n_ch,) is given, start in steady state for a constant
        input equal to x0 (removes the DC-offset step transient)."""
        base = signal.sosfilt_zi(self.sos)                    # (n_sections, 2)
        if x0 is None:
            self.zi = np.zeros((self.sos.shape[0], self.n_ch, 2))
        else:
            self.zi = base[:, None, :] * np.asarray(x0, float)[None, :, None]

    def process(self, x: np.ndarray) -> np.ndarray:
        """x: (n_ch, k) -> filtered (n_ch, k). Carries state between calls."""
        if self.zi is None:
            self.reset(x[:, 0])
        y, self.zi = signal.sosfilt(self.sos, x, axis=1, zi=self.zi)
        return y


def filter_causal(x: np.ndarray, spec: FilterSpec) -> np.ndarray:
    f = CausalFilter(spec, x.shape[0])
    f.reset(x[:, 0])
    return f.process(x)


def filter_zerophase(x: np.ndarray, spec: FilterSpec) -> np.ndarray:
    """NON-DEPLOYABLE comparison only."""
    x = x - np.median(x, axis=1, keepdims=True)
    return signal.sosfiltfilt(design_sos(spec), x, axis=1)


def reference(x: np.ndarray, kind: str, ch_idx: list[int]) -> np.ndarray:
    """Re-reference using only the channels in ``ch_idx`` (indices into x's channel axis,
    i.e. into the full 8-channel order). Returns the same shape as x; channels outside ch_idx are
    left unchanged. ``lap_c3`` replaces C3 with C3 - mean(available neighbours FC3, CP3, C5, Cz)."""
    if kind in (None, "none"):
        return x
    y = x.copy()
    if kind == "car":
        y[ch_idx] = x[ch_idx] - x[ch_idx].mean(axis=0, keepdims=True)
        return y
    if kind == "lap_c3":
        c3 = CH_NAMES.index("C3")
        nb = [CH_NAMES.index(n) for n in ("FC3", "CP3", "C5", "Cz")]
        nb = [n for n in nb if n in ch_idx]
        if c3 in ch_idx and nb:
            y[c3] = x[c3] - x[nb].mean(axis=0)
        return y
    raise ValueError(kind)


def warmup_mask(n: int, fs: float = FS, warmup_s: float = WARMUP_S) -> np.ndarray:
    m = np.ones(n, bool)
    m[: int(round(warmup_s * fs))] = False
    return m


def group_delay_s(spec: FilterSpec, f_hz: float) -> float:
    """Group delay of the causal cascade at frequency f (s)."""
    w, gd = signal.group_delay(signal.sos2tf(design_sos(spec)), w=[f_hz], fs=spec.fs)
    return float(gd[0] / spec.fs)
