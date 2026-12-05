"""Windowing (orchestrator-owned). See SPEC.md (Windows / epochs).

Preprocessing is applied to the WHOLE recording (causal, label-free, not learned) before
windowing, exactly as it would be online; windows are then cut from the filtered signal.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, asdict, field

import numpy as np
import pandas as pd

from . import io, labels as L, preprocess as P

CACHE = io.CACHE_DIR


@dataclass(frozen=True)
class PrepConfig:
    band: tuple | None = (8.0, 30.0)
    order: int = 4
    notch_hz: float | None = 60.0
    highpass_hz: float | None = 0.5
    causal: bool = True
    reference: str = "none"            # none | car | lap_c3
    channels: tuple = ("FC4", "FC3", "CP3", "FCz", "C4", "Cz", "C5", "C3")
    # filter bank: if set, overrides ``band``; output channels are stacked band-major:
    # [band0: ch0..chK-1, band1: ch0..chK-1, ...]  -> X shape (n, n_bands*K, samp)
    bands: tuple | None = None

    def filter_spec(self, band="__default__") -> P.FilterSpec:
        b = self.band if band == "__default__" else band
        return P.FilterSpec(band=tuple(b) if b else None, order=self.order,
                            notch_hz=self.notch_hz, highpass_hz=self.highpass_hz)

    def band_list(self) -> list:
        return [tuple(b) for b in self.bands] if self.bands else [self.band]

    @property
    def n_bands(self) -> int:
        return len(self.band_list())

    def key(self) -> str:
        return hashlib.sha1(repr(asdict(self)).encode()).hexdigest()[:10]


@dataclass(frozen=True)
class LabelConfig:
    lag: float = L.DEFAULT_LAG
    mi_skip: float = L.DEFAULT_MI_SKIP
    rest_skip: float = L.DEFAULT_REST_SKIP
    use_baseline: bool = True


def preprocessed(rec: io.Recording, prep: PrepConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return (x_filtered (n_sel_ch, n), valid (n,)) for the selected channels."""
    idx = io.ch_index(prep.channels)
    outs = []
    for b in prep.band_list():
        spec = prep.filter_spec(b)
        xb = P.filter_causal(rec.x, spec) if prep.causal else P.filter_zerophase(rec.x, spec)
        outs.append(P.reference(xb, prep.reference, idx)[idx])
    x = np.concatenate(outs, axis=0)
    valid = rec.valid & P.warmup_mask(rec.n)
    return x, valid


def _window_ends(n: int, win: int, step: int, start: int = 0) -> np.ndarray:
    first = max(win - 1, start)
    return np.arange(first, n, step)


def make_windows(rec_id: str, prep: PrepConfig, win_s: float, step_s: float,
                 lab: LabelConfig = LabelConfig(), mode: str = "sustained",
                 min_purity: float = 1.0, max_invalid_frac: float = 0.03):
    """Cut windows.

    mode='sustained': only windows entirely inside one sustained class (REST/BASELINE vs MI),
                      all samples valid. For offline classification.
    mode='continuous': every window end on a regular grid after warm-up (online evaluation);
                      label = instructed state at the window end (may be -1).
    Returns X (n_win, n_ch, n_samp) float32->float64, meta DataFrame.
    """
    rec = io.load_recording(rec_id)
    x, valid = preprocessed(rec, prep)
    tr = L.label_track(rec_id, rec.n, lag=lab.lag, mi_skip=lab.mi_skip, rest_skip=lab.rest_skip)
    ycls = L.class_of_state(tr.state, lab.use_baseline)
    win, step = int(round(win_s * io.FS)), int(round(step_s * io.FS))
    ends = _window_ends(rec.n, win, step)
    # cumulative sums for fast purity / validity
    c_valid = np.concatenate([[0], np.cumsum(~valid)])
    c_mi = np.concatenate([[0], np.cumsum(ycls == 1)])
    c_rest = np.concatenate([[0], np.cumsum(ycls == 0)])
    s = ends - win + 1
    n_invalid = c_valid[ends + 1] - c_valid[s]
    n_mi = c_mi[ends + 1] - c_mi[s]
    n_rest = c_rest[ends + 1] - c_rest[s]
    purity = np.maximum(n_mi, n_rest) / win
    if mode == "sustained":
        keep = (n_invalid <= max_invalid_frac * win) & (purity >= min_purity) & \
            (s >= int(P.WARMUP_S * io.FS))
        label = np.where(n_mi > n_rest, 1, 0)
    elif mode == "continuous":
        keep = np.ones(len(ends), bool)
        label = tr.instr[ends].astype(int)
    else:
        raise ValueError(mode)
    ends_k, s_k = ends[keep], s[keep]
    X = np.stack([x[:, a:b + 1] for a, b in zip(s_k, ends_k)]) if len(ends_k) else \
        np.empty((0, x.shape[0], win))
    # trial index = index of the schedule segment containing the window end
    seg = tr.segments
    t_end = ends_k / io.FS
    seg_idx = np.searchsorted(seg["onset"].to_numpy(), t_end, side="right") - 1
    m = rec.meta
    meta = pd.DataFrame({
        "rec_id": rec_id, "block": m["block"], "session": m["session"],
        "t_end": t_end, "label": label[keep], "purity": purity[keep],
        "state_end": tr.state[ends_k], "seg_idx": seg_idx,
        "trial": np.where(seg_idx >= 0, seg["trial"].to_numpy()[np.clip(seg_idx, 0, None)], -1),
        "valid": n_invalid[keep] <= max_invalid_frac * win,
        "invalid_frac": n_invalid[keep] / win, "sample_end": ends_k,
    })
    return X, meta


def build(rec_ids: list[str], prep: PrepConfig, win_s: float, step_s: float,
          lab: LabelConfig = LabelConfig(), mode: str = "sustained",
          max_invalid_frac: float = 0.03):
    Xs, metas = [], []
    for r in rec_ids:
        X, m = make_windows(r, prep, win_s, step_s, lab, mode,
                            max_invalid_frac=max_invalid_frac)
        Xs.append(X); metas.append(m)
    return np.concatenate(Xs), pd.concat(metas, ignore_index=True)
