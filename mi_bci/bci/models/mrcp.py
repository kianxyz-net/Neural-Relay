"""Low-frequency time-domain (MRCP-like) classifier (subagent D). See SPEC.md (Models).

``mrcp_slda``: Ofner et al. (2017, PLoS ONE 12(8):e0182578)-style features. The input is expected to
be causally low-pass / band-passed at about 0.3-3 Hz (PrepConfig(band=(0.3, 3), highpass_hz=None)).
The last ``last_s`` seconds of each window are averaged in non-overlapping bins down to ``out_hz``
samples per second (anti-aliased decimation is unnecessary after the 3 Hz low-pass; bin-averaging
is a further boxcar low-pass), optionally referenced to the window's first sample-bin, flattened,
then shrinkage LDA.

Caveat: MRCP/ERP features are time-locked to movement (or cue) onset. In a self-paced,
asynchronous BCI there is no cue, and in sustained-state windows the "last second" is at an
arbitrary latency after the cue. The decodable information is then mostly slow DC shifts, so the
asynchronous applicability is doubtful; results are reported for completeness (blocks C/D, and
session-1 A/B as allowed).
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import register

FS = 250.0


class LowFreqDecimate(BaseEstimator, TransformerMixin):
    def __init__(self, last_s: float = 1.0, out_hz: float = 10.0, baseline: str = "first",
                 fs: float = FS):
        self.last_s = last_s
        self.out_hz = out_hz
        self.baseline = baseline
        self.fs = fs

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        n, c, t = X.shape
        L = min(int(round(self.last_s * self.fs)), t)
        step = int(round(self.fs / self.out_hz))
        L = (L // step) * step
        seg = X[:, :, t - L:].reshape(n, c, L // step, step).mean(axis=3)
        if self.baseline == "first":
            seg = seg - X[:, :, :step].mean(axis=2, keepdims=True)
        elif self.baseline == "mean":
            seg = seg - X.mean(axis=2, keepdims=True)
        return seg.reshape(n, -1)


@register("mrcp_slda")
def mrcp_slda(last_s: float = 1.0, out_hz: float = 10.0, baseline: str = "first"):
    return make_pipeline(LowFreqDecimate(last_s, out_hz, baseline), StandardScaler(),
                         LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
