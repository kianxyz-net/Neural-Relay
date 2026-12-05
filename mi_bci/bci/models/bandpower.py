"""Band-power and PSD classifiers (subagent D). See SPEC.md (Models).

- ``bp_slda`` / ``bp_lr``: log band power per channel and sub-band -> StandardScaler -> shrinkage
  LDA / L2 logistic regression.
  * ``method='var'`` (default, deployable, same as online): input is a band-major filter bank
    (PrepConfig.bands, ``n_bands`` given); power = variance of each band-passed channel.
  * ``method='welch'``: input is broadband (e.g. 1-45 Hz) and power is integrated from a Welch PSD
    inside the window over ``bands``.
  * ``relative=True``: band power divided by the total power over all bands of that channel (with
    bands tiling 4-40 Hz this is band / total 4-40 Hz power). Then log.
- ``psd_svm``: Welch log-PSD 4-40 Hz (1 Hz bins for nperseg=fs, 2 Hz for fs/2) -> StandardScaler ->
  linear SVM (LinearSVC) with Platt probabilities (``clf='svm'``) or logistic regression (``clf='lr'``).

Baseline-normalised log power (log P - log P_calibration) is NOT a learned step: it needs the
label-free calibration period of the *same* recording, which the estimator never sees. It is
implemented as a per-recording, label-free input scaling ``calibration_scale`` used by the
experiment script (dividing each band-passed channel by its RMS during the calibration period is
exactly subtracting the calibration log-variance). Online it is computed once from the initial
rest/calibration period.
"""
from __future__ import annotations

import numpy as np
from scipy import signal
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC

from . import register

FS = 250.0
DEFAULT_BANDS = ((8, 13), (13, 20), (20, 30))


class FilterBankLogPower(BaseEstimator, TransformerMixin):
    """Stateless: (n, n_bands*K, samp) -> log variance per band/channel (n, n_bands*K)."""

    def __init__(self, n_bands: int = 3, relative: bool = False):
        self.n_bands = n_bands
        self.relative = relative

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        n, c, _ = X.shape
        v = np.var(X, axis=2).reshape(n, self.n_bands, c // self.n_bands)
        if self.relative:
            v = v / v.sum(axis=1, keepdims=True)
        return np.log(v.reshape(n, c) + 1e-30)


class WelchBandPower(BaseEstimator, TransformerMixin):
    """Stateless: Welch PSD inside the window, integrated over ``bands``; log."""

    def __init__(self, bands=DEFAULT_BANDS, relative: bool = False, total=(4, 40),
                 nperseg: int = 250, fs: float = FS):
        self.bands = bands
        self.relative = relative
        self.total = total
        self.nperseg = nperseg
        self.fs = fs

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        nps = min(self.nperseg, X.shape[2])
        f, P = signal.welch(X, fs=self.fs, nperseg=nps, noverlap=nps // 2, axis=2)
        df = f[1] - f[0]
        feats = [P[:, :, (f >= lo) & (f < hi)].sum(axis=2) * df for lo, hi in self.bands]
        F = np.stack(feats, axis=1)                                   # (n, n_bands, ch)
        if self.relative:
            lo, hi = self.total
            tot = P[:, :, (f >= lo) & (f < hi)].sum(axis=2) * df
            F = F / tot[:, None, :]
        return np.log(F.reshape(len(X), -1) + 1e-30)


class WelchLogPSD(BaseEstimator, TransformerMixin):
    def __init__(self, fmin: float = 4, fmax: float = 40, nperseg: int = 250, fs: float = FS):
        self.fmin = fmin
        self.fmax = fmax
        self.nperseg = nperseg
        self.fs = fs

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        nps = min(self.nperseg, X.shape[2])
        f, P = signal.welch(X, fs=self.fs, nperseg=nps, noverlap=nps // 2, axis=2)
        sel = (f >= self.fmin) & (f <= self.fmax)
        return np.log(P[:, :, sel].reshape(len(X), -1) + 1e-30)


def _features(method, n_bands, bands, relative):
    if method == "var":
        return FilterBankLogPower(n_bands=n_bands, relative=relative)
    if method == "welch":
        return WelchBandPower(bands=tuple(bands), relative=relative)
    raise ValueError(method)


@register("bp_slda")
def bp_slda(method: str = "var", n_bands: int = 3, bands=DEFAULT_BANDS, relative: bool = False):
    return make_pipeline(_features(method, n_bands, bands, relative), StandardScaler(),
                         LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))


@register("bp_lr")
def bp_lr(method: str = "var", n_bands: int = 3, bands=DEFAULT_BANDS, relative: bool = False,
          C: float = 1.0):
    return make_pipeline(_features(method, n_bands, bands, relative), StandardScaler(),
                         LogisticRegression(C=C, max_iter=2000))


@register("psd_svm")
def psd_svm(fmin: float = 4, fmax: float = 40, nperseg: int = 250, clf: str = "svm",
            C: float = 0.01):
    if clf == "svm":
        # Platt (sigmoid) calibration on internal 3-fold predictions of the TRAINING windows only
        # (window-level folds -> calibration slightly over-confident; ranking/AUROC unaffected).
        c = _CalibratedSVM(LinearSVC(C=C, max_iter=20000), method="sigmoid", cv=3,
                                   ensemble=False)
    elif clf == "lr":
        c = LogisticRegression(C=C, max_iter=3000)
    else:
        raise ValueError(clf)
    return make_pipeline(WelchLogPSD(fmin, fmax, nperseg), StandardScaler(), c)


class _CalibratedSVM(CalibratedClassifierCV):
    """CalibratedClassifierCV exposing ``decision_function`` (logit of p) as SPEC requires."""

    def decision_function(self, X):
        p = np.clip(self.predict_proba(X)[:, 1], 1e-12, 1 - 1e-12)
        return np.log(p / (1 - p))


# ----------------------------------------------------------------------------- baseline norm
def calibration_scale(X: np.ndarray, meta, rec_signals: dict, cal_span=(5.0, 35.0),
                      fs: float = FS) -> np.ndarray:
    """Label-free per-recording baseline normalisation of the INPUT signal.

    ``rec_signals[rec_id]`` is the preprocessed continuous signal (n_ch_total, n) of that recording
    (same PrepConfig as X). Each channel of every window is divided by that channel's RMS over
    ``cal_span`` seconds of its own recording (the initial calibration period, which online is
    recorded before use; no labels are used). For log-variance features this equals
    log P - log P_cal. Windows overlapping the calibration span should be excluded from scoring.
    """
    Xn = np.array(X, float, copy=True)
    a, b = int(cal_span[0] * fs), int(cal_span[1] * fs)
    for r, idx in meta.groupby("rec_id").indices.items():
        x = rec_signals[r][:, a:b]
        rms = np.sqrt(np.mean((x - x.mean(axis=1, keepdims=True)) ** 2, axis=1))
        Xn[idx] /= rms[None, :, None]
    return Xn
