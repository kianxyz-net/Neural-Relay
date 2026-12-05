"""Streaming decoder: raw rows -> grid -> causal filter -> buffer -> windows -> model -> decision.

Window-end schedule (aligned by GRID SAMPLE INDEX, identical to
``epochs.make_windows(mode='continuous')``): window ends are ``e = win - 1 + j * step``
(``win``/``step`` in samples). An output is produced for every such ``e`` whose window starts
at or after the warm-up (``e - win + 1 >= round(warmup_s * fs)``), i.e. the first output is at
>= 5 s + one window. Each window end is processed as soon as grid sample ``e`` has been emitted
by the gridder (2 raw rows of lookahead, more inside a dropped-sample gap).

The decoder never sees labels; it only uses samples up to the window end.

Optional start-of-session calibration (``calib``, see calibration.py): windows ending at or
before ``calib.end_s`` are only collected (state CALIBRATING, p = NaN, decision layer not
updated); the alignment / bias is computed at the first window after that and frozen. With
``calib=None`` (or mode 'none') the decoder is unchanged (bit-exact with the earlier version).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict

import numpy as np

from .. import io, preprocess as P
from ..epochs import PrepConfig
from . import decision as D
from .calibration import CalibConfig, Calibrator, apply as calib_apply
from .buffer import RingBuffer
from .gridder import StreamingGridder
from .quality import QualityChecker


@dataclass
class Output:
    t: float                 # window-end time, s from the first sample (grid time e / fs)
    p_raw: float
    p_smooth: float
    state: str               # REST | CANDIDATE | GRIP | UNCERTAIN
    quality: str             # "ok" or "+"-joined flags
    latency_ms: float        # compute latency (quality + model + decision) for this window
    sample_end: int = 0      # grid index of the window's last sample
    t_unix: float = 0.0      # t0_unix + t (Pi clock)
    quality_ok: bool = True
    bad_channels: list = field(default_factory=list)
    interp_frac: float = 0.0
    wall_time: float = 0.0   # host time.time() when the output was produced
    glitch_frac: float = 0.0  # fraction of window samples from repaired glitch rows / spikes

    def to_dict(self) -> dict:
        return asdict(self)


class Decoder:
    def __init__(self, model, prep: PrepConfig, win_s: float, step_s: float,
                 quality: dict | None = None, decision: dict | D.DecisionLayer | None = None,
                 warmup_s: float = P.WARMUP_S, buffer_s: float = 6.0, fs: float = io.FS,
                 calib: dict | CalibConfig | None = None):
        if not prep.causal:
            raise ValueError("online decoding requires a causal PrepConfig")
        self.model, self.prep, self.fs = model, prep, fs
        self.win = int(round(win_s * fs))
        self.step = int(round(step_s * fs))
        self.win_s, self.step_s = win_s, step_s
        self.warmup = int(round(warmup_s * fs))
        self.idx = io.ch_index(prep.channels)
        # one CausalFilter per band (filter bank), outputs stacked band-major as in
        # epochs.preprocessed
        self.specs = [prep.filter_spec(b) for b in prep.band_list()]
        self.filters = [P.CausalFilter(s, io.N_CH) for s in self.specs]
        self.n_bands = len(self.specs)
        n_sel = self.n_bands * len(self.idx)
        cap = max(int(round(buffer_s * fs)), self.win + self.step)
        self.buf = RingBuffer(n_sel, io.N_CH, cap)
        self.gridder = StreamingGridder()
        self.qc = QualityChecker(quality, self.n_bands, self.idx)
        self.decision = decision if isinstance(decision, D.DecisionLayer) else D.build(decision)
        self.calib = Calibrator(CalibConfig.from_any(calib), self.n_bands, fs, self.win)
        self._stop_after_calib = False
        first = self.win - 1
        while first - self.win + 1 < self.warmup:
            first += self.step
        self.next_end = first
        self.t0_unix: float | None = None
        self.latencies: list[float] = []
        self.n_grid = 0

    # ------------------------------------------------------------------ helpers
    def _filter(self, x: np.ndarray) -> np.ndarray:
        outs = []
        for f in self.filters:
            if f.zi is None:
                f.reset(x[:, 0])          # identical to preprocess.filter_causal
            y = f.process(x)
            outs.append(P.reference(y, self.prep.reference, self.idx)[self.idx])
        return np.concatenate(outs, axis=0)

    def _ingest(self, g) -> list[Output]:
        x, valid, interp, glitch, g0 = g
        n = x.shape[1]
        if n == 0:
            return []
        assert g0 == self.n_grid, "grid discontinuity"
        f = self._filter(x)
        outs = []
        pos = 0
        while pos < n:
            # append up to (and including) the next window end, then decode it
            stop = min(n, self.next_end - g0 + 1)
            if stop > pos:
                self.buf.append(f[:, pos:stop], x[:, pos:stop], valid[pos:stop],
                                interp[pos:stop], glitch[pos:stop])
                pos = stop
            if self.buf.n_total - 1 == self.next_end:
                outs.append(self._decode(self.next_end))
                self.next_end += self.step
                if self._stop_after_calib and self.calib.done:
                    break
        self.n_grid += n
        return outs

    def _decode(self, e: int) -> Output:
        c0 = time.perf_counter()
        fw, rw, vw, iw, gw = self.buf.get(e, self.win)
        q = self.qc(fw, rw, vw, iw)
        cal = self.calib
        if cal.is_calibrating(e):
            cal.add(e, fw, q.ok)
            p, ps, st = float("nan"), float("nan"), "CALIBRATING"
        else:
            if not cal.done:
                cal.finish(self.model)
            if self._stop_after_calib:
                p, ps, st = float("nan"), float("nan"), "CALIBRATING"
            else:
                p = float(self.model.predict_proba(calib_apply(cal.W, fw)[None])[0, 1])
                p = cal.transform_p(p)
                ps, st = self.decision.update(p, q.ok, e / self.fs)
        lat = (time.perf_counter() - c0) * 1e3
        self.latencies.append(lat)
        t = e / self.fs
        return Output(t, p, float(ps), st, q.label(), lat, int(e),
                      (self.t0_unix or 0.0) + t, q.ok, q.bad_channels, q.interp_frac,
                      time.time(), float(gw.mean()))

    # ------------------------------------------------------------------ public API
    def push(self, samples: np.ndarray, timestamps: np.ndarray,
             stop_after_calib: bool = False) -> list[Output]:
        self._stop_after_calib = stop_after_calib
        if self.t0_unix is None and len(timestamps):
            self.t0_unix = float(timestamps[0])
        return self._ingest(self.gridder.push(samples, timestamps))

    def finalize(self) -> list[Output]:
        return self._ingest(self.gridder.finalize())

    @property
    def lookahead_rows(self) -> int:
        return self.gridder.latency_rows
