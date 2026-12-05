"""Start-of-session calibration for the online decoder (label-free, causal).

The participant rests quietly for the first ``end_s`` seconds (default 20 s; the filter warm-up
covers the first 5 s). Every decoder window lying entirely inside [start_s, end_s] that passes
the quality check is kept. When the first window ending after ``end_s`` arrives, the calibration
is computed from those windows and then frozen for the rest of the session.

Modes
  none        no calibration (the original decoder; outputs start right after warm-up)
  bias        output re-centering: subtract the median logit(p) of the calibration windows,
              so the participant's own rest sits at p ~= 0.5 before the decision layer
  align       Riemannian re-centering / Euclidean alignment of the signal: every window is
              multiplied by W = M^(-1/2), M = mean covariance of the calibration windows (per
              band). The model must have been trained on windows aligned the same way (each
              training recording with its own M from its own first 20 s; see ``aligned``).
              Zanini et al. 2018; He & Wu 2020.
  align_bias  both (bias computed on aligned windows with the aligned model)

Offline training uses ``recording_calibration``: it replays the start of a recording through the
real Decoder, so training and live calibration are computed by exactly the same code.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

MODES = ("none", "bias", "align", "align_bias")


@dataclass(frozen=True)
class CalibConfig:
    mode: str = "none"
    start_s: float = 5.0        # = filter warm-up
    end_s: float = 20.0         # calibration windows must end at or before this time
    mean: str = "riemann"       # riemann | euclid (reference covariance)
    min_windows: int = 8        # fewer clean windows -> calibration FAILED (identity / no shift)

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"calibration mode {self.mode!r} not in {MODES}")

    @property
    def active(self) -> bool:
        return self.mode != "none"

    @property
    def align(self) -> bool:
        return self.mode in ("align", "align_bias")

    @property
    def bias(self) -> bool:
        return self.mode in ("bias", "align_bias")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_any(cls, c) -> "CalibConfig":
        if c is None:
            return cls()
        if isinstance(c, cls):
            return c
        return cls(**dict(c))


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _inv_sqrt(M: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh((M + M.T) / 2)
    w = np.maximum(w, w.max() * 1e-10)
    return (V / np.sqrt(w)) @ V.T


def reference_whitener(windows: np.ndarray, n_bands: int, mean: str = "riemann") -> np.ndarray:
    """windows (n, n_bands*K, T) -> block-diagonal W (n_bands*K, n_bands*K), W = M_b^(-1/2)."""
    n, C, T = windows.shape
    K = C // n_bands
    W = np.zeros((C, C))
    for b in range(n_bands):
        x = windows[:, b * K:(b + 1) * K]
        covs = np.einsum("nct,ndt->ncd", x, x) / T
        if mean == "riemann":
            from pyriemann.utils.mean import mean_riemann
            M = mean_riemann(covs)
        elif mean == "euclid":
            M = covs.mean(0)
        else:
            raise ValueError(mean)
        W[b * K:(b + 1) * K, b * K:(b + 1) * K] = _inv_sqrt(M)
    return W


def apply(W: np.ndarray | None, X: np.ndarray) -> np.ndarray:
    """Align one window (C, T) or a batch (n, C, T)."""
    if W is None:
        return X
    return np.einsum("cd,...dt->...ct", W, X)


class Calibrator:
    """Collects calibration windows inside the Decoder and computes W / bias once."""

    def __init__(self, cfg: CalibConfig, n_bands: int, fs: float, win: int):
        self.cfg, self.n_bands, self.fs, self.win = cfg, n_bands, fs, win
        self.windows: list[np.ndarray] = []
        self.n_seen = 0
        self.done = not cfg.active
        self.failed = False
        self.W: np.ndarray | None = None
        self.shift = 0.0

    # window end e (grid index); start = e - win + 1
    def in_span(self, e: int) -> bool:
        return (e - self.win + 1) >= round(self.cfg.start_s * self.fs) - 1e-9 and \
            e / self.fs <= self.cfg.end_s + 1e-9

    def is_calibrating(self, e: int) -> bool:
        return not self.done and e / self.fs <= self.cfg.end_s + 1e-9

    def add(self, e: int, fw: np.ndarray, ok: bool):
        if self.in_span(e):
            self.n_seen += 1
            if ok:
                self.windows.append(np.array(fw, copy=True))

    def finish(self, model=None):
        """Compute W (align) and the logit shift (bias; needs ``model``). Idempotent."""
        if self.done:
            return
        self.done = True
        if len(self.windows) < self.cfg.min_windows:
            self.failed = True          # identity alignment, no shift; the UI asks to redo
            return
        X = np.stack(self.windows)
        if self.cfg.align:
            self.W = reference_whitener(X, self.n_bands, self.cfg.mean)
        if self.cfg.bias and model is not None:
            p = model.predict_proba(apply(self.W, X))[:, 1]
            self.shift = float(np.median(_logit(p)))
        self.windows = []               # free memory

    def transform_p(self, p: float) -> float:
        if not self.cfg.bias or self.shift == 0.0:
            return p
        return float(_sigmoid(_logit(p) - self.shift))

    def status(self) -> dict:
        return {"mode": self.cfg.mode, "done": self.done, "failed": self.failed,
                "n_clean": len(self.windows) if not self.done else None,
                "n_seen": self.n_seen, "end_s": self.cfg.end_s, "shift": self.shift,
                "aligned": self.W is not None}


# ----------------------------------------------------------------------------- offline
_W_MEMO: dict = {}


def recording_calibration(rec: str, prep, win_s: float, step_s: float, cfg: CalibConfig,
                          quality: dict | None = None) -> Calibrator:
    """Replay the first ``cfg.end_s`` s of ``rec`` through the real Decoder (no model needed:
    the decoder does not call the model while calibrating) and return the finished Calibrator
    (alignment only; the bias needs the model and is never used for training)."""
    from .decoder import Decoder
    from .sources import CsvReplaySource
    key = (rec, prep, win_s, step_s, cfg.start_s, cfg.end_s, cfg.mean, cfg.min_windows,
           repr(sorted((quality or {}).items())))
    if key in _W_MEMO:
        return _W_MEMO[key]
    align_cfg = CalibConfig("align", cfg.start_s, cfg.end_s, cfg.mean, cfg.min_windows)
    dec = Decoder(None, prep, win_s, step_s, quality=quality, decision={"type": "threshold"},
                  calib=align_cfg)
    src = CsvReplaySource(rec, chunk=256)
    while not dec.calib.done and (r := src.read()) is not None:
        dec.push(*r, stop_after_calib=True)
    if not dec.calib.done:
        dec.calib.finish()
    _W_MEMO[key] = dec.calib
    return dec.calib
