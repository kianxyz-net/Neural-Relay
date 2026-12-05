"""Riemannian-geometry classifiers (Subagent C). See SPEC.md (Models) and PLAN.md Phase 4.

Every registered factory returns an UNFITTED sklearn estimator on X (n, ch, samp). All learned
steps (Riemannian mean / tangent-space reference, scaler, classifier) live inside the estimator.

Covariance estimation
---------------------
Per-window covariances (scm | lwf | oas) are computed with a vectorised implementation that
matches sklearn's ``empirical_covariance`` / ``ledoit_wolf`` / ``oas`` (verified in
tests/test_riemann.py). Per-window estimation is NOT learned across windows, so it is a pure
function of one window. An optional in-process memo (``cache=True``) only avoids recomputing that
pure function; it cannot leak information between folds.

Numerical stability: after estimation every covariance gets an eigenvalue floor through a
trace-scaled identity blend ``C <- (1-reg) C + reg * tr(C)/p * I`` (default reg=1e-3, i.e. the
condition number is bounded by about p/reg). This is how rank deficiency from CAR (rank p-1) or
from near-duplicate channels (C3 ~ C5 in trials 1-4) is handled: by shrinkage, NOT by dropping a
channel. ``condition_numbers`` reports condition numbers for logging.

Filter bank: X is band-major ``[band0: ch0..chK-1, band1: ...]`` (PrepConfig.bands); with
``n_bands=b`` a covariance and a tangent space are computed per band and concatenated.

Transfer / alignment (Zanini et al. 2018 re-centering; He & Wu 2020 Euclidean alignment)
----------------------------------------------------------------------------------------
The harness passes only X to ``fit``/``predict_proba``, so recording identity travels through a
side channel: ``attach_rec_index`` appends ONE extra constant row to every window holding an
integer recording index. ``ts_lr_recenter`` strips that row, looks up the recording's reference
matrix in ``refs`` (dict index -> (n_bands, p, p)) and whitens each covariance
``C <- R^-1/2 C R^-1/2`` before the tangent space. References are computed by
``calibration_refs`` from the label-free calibration period of each recording ONLY:
``[WARMUP_S, WARMUP_S + calib_s]`` seconds, which is asserted to lie entirely in the instructed
BASELINE rest (no MI, no labels used). ``method='riemann'`` gives the Riemannian mean (RA,
re-centering), ``method='euclid'`` the arithmetic mean (EA, which for SCM is identical to
He & Wu's signal-space ``R^-1/2 X``). The same rule is used for training and test recordings, so
it is computable online after a calibration rest at the start of every session.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from pyriemann.classification import MDM
from pyriemann.geometry.mean import mean_riemann
from pyriemann.tangentspace import TangentSpace

from . import register

ESTIMATORS = ("scm", "lwf", "oas")
DEFAULT_REG = 1e-3
DEFAULT_CALIB_S = 10.0


# ----------------------------------------------------------------------------- covariances
def cov_batch(X: np.ndarray, estimator: str = "lwf", reg: float = DEFAULT_REG) -> np.ndarray:
    """Vectorised per-window covariance. X (n, p, T) -> (n, p, p)."""
    X = np.asarray(X, float)
    n, p, T = X.shape
    Xc = X - X.mean(axis=2, keepdims=True)
    S = np.einsum("npt,nqt->npq", Xc, Xc) / T          # empirical (biased, as sklearn)
    mu = np.trace(S, axis1=1, axis2=2) / p             # (n,)
    if estimator == "scm":
        s = np.zeros(n)
    elif estimator == "lwf":
        X2 = Xc ** 2
        emp_tr = X2.sum(axis=2) / T                    # (n, p)
        beta_ = np.einsum("npt,nqt->n", X2, X2)        # sum <X2.T, X2>
        delta_ = (np.einsum("npt,nqt->npq", Xc, Xc) ** 2).sum(axis=(1, 2)) / T ** 2
        beta = (beta_ / T - delta_) / (p * T)
        delta = (delta_ - 2.0 * mu * emp_tr.sum(1) + p * mu ** 2) / p
        beta = np.minimum(beta, delta)
        s = np.where(beta == 0, 0.0, beta / np.where(delta == 0, 1.0, delta))
    elif estimator == "oas":
        alpha = (S ** 2).mean(axis=(1, 2))
        num = alpha + mu ** 2
        den = (T + 1) * (alpha - mu ** 2 / p)
        s = np.where(den == 0, 1.0, np.minimum(num / np.where(den == 0, 1.0, den), 1.0))
    else:
        raise ValueError(f"unknown covariance estimator {estimator!r}")
    eye = np.eye(p)[None]
    C = (1.0 - s)[:, None, None] * S + (s * mu)[:, None, None] * eye
    if reg:
        mu2 = np.trace(C, axis1=1, axis2=2) / p
        C = (1.0 - reg) * C + (reg * mu2)[:, None, None] * eye
    return C


def condition_numbers(C: np.ndarray) -> np.ndarray:
    ev = np.linalg.eigvalsh(C)
    return ev[..., -1] / np.maximum(ev[..., 0], 1e-300)


_COV_CACHE: dict = {}
_CACHE_MAX = 400_000


def _window_keys(X):
    # fingerprint of each window: shape + a strided subsample of its samples (continuous noisy
    # EEG -> collisions are practically impossible); used only to memoise a pure function.
    T = X.shape[-1]
    idx = np.unique(np.linspace(0, T - 1, 12).astype(int))
    sub = np.ascontiguousarray(X[:, :, idx])
    return [(X.shape[1:], sub[i].tobytes()) for i in range(len(X))]


def cov_bands(X, n_bands=1, estimator="lwf", reg=DEFAULT_REG, cache=False):
    """X (n, n_bands*p, T) band-major -> covariances (n, n_bands, p, p)."""
    X = np.asarray(X, float)
    n, ch, T = X.shape
    if ch % n_bands:
        raise ValueError(f"{ch} channels not divisible by n_bands={n_bands}")
    p = ch // n_bands
    Xb = X.reshape(n, n_bands, p, T)
    if not cache:
        return cov_batch(Xb.reshape(n * n_bands, p, T), estimator, reg).reshape(n, n_bands, p, p)
    keys = _window_keys(X)
    tag = (estimator, float(reg), n_bands)
    miss = [i for i, k in enumerate(keys) if (tag, k) not in _COV_CACHE]
    if miss:
        Cm = cov_batch(Xb[miss].reshape(len(miss) * n_bands, p, T), estimator, reg)
        Cm = Cm.reshape(len(miss), n_bands, p, p)
        if len(_COV_CACHE) + len(miss) > _CACHE_MAX:
            _COV_CACHE.clear()
        for j, i in enumerate(miss):
            _COV_CACHE[(tag, keys[i])] = Cm[j]
    return np.stack([_COV_CACHE[(tag, k)] for k in keys])


def _isqrtm_spd(R):
    w, V = np.linalg.eigh(R)
    return (V * (1.0 / np.sqrt(w))[..., None, :]) @ np.swapaxes(V, -1, -2)


class BandCovariances(BaseEstimator, TransformerMixin):
    """Stateless: X (n, n_bands*p, T) -> (n, n_bands, p, p); squeeze=True drops the band axis
    when n_bands == 1 (for MDM)."""

    def __init__(self, n_bands=1, estimator="lwf", reg=DEFAULT_REG, cache=True, squeeze=False):
        self.n_bands = n_bands
        self.estimator = estimator
        self.reg = reg
        self.cache = cache
        self.squeeze = squeeze

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        C = cov_bands(X, self.n_bands, self.estimator, self.reg, self.cache)
        return C[:, 0] if (self.squeeze and self.n_bands == 1) else C


class RecordingRecenter(BaseEstimator, TransformerMixin):
    """Covariances of windows carrying a trailing recording-index row (see attach_rec_index),
    whitened by that recording's calibration reference. Stateless w.r.t. training data:
    the references were computed beforehand from calibration rest only."""

    def __init__(self, refs=None, n_bands=1, estimator="lwf", reg=DEFAULT_REG, cache=True):
        self.refs = refs
        self.n_bands = n_bands
        self.estimator = estimator
        self.reg = reg
        self.cache = cache

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if self.refs is None:
            raise ValueError("ts_lr_recenter needs refs (see calibration_refs)")
        X = np.asarray(X, float)
        rid = np.rint(X[:, -1, 0]).astype(int)
        C = cov_bands(X[:, :-1], self.n_bands, self.estimator, self.reg, self.cache)
        out = np.empty_like(C)
        for r in np.unique(rid):
            if r not in self.refs:
                raise KeyError(f"no calibration reference for recording index {r}")
            W = _isqrtm_spd(np.asarray(self.refs[r]))           # (n_bands, p, p)
            m = rid == r
            out[m] = W[None] @ C[m] @ W[None]
        return out


def _fun_spd(C, f):
    w, V = np.linalg.eigh(C)
    return (V * f(w)[..., None, :]) @ np.swapaxes(V, -1, -2)


def fast_mean_riemann(C, tol=1e-6, maxiter=50):
    """Affine-invariant (Karcher) mean via the standard fixed-point iteration, initialised at the
    log-Euclidean mean; batched eigh. Matches pyriemann.mean_riemann to ~tol (tested)."""
    M = _fun_spd(np.mean(_fun_spd(C, np.log), axis=0), np.exp)
    for _ in range(maxiter):
        Mh, Mih = _fun_spd(M, np.sqrt), _isqrtm_spd(M)
        J = np.mean(_fun_spd(Mih @ C @ Mih, np.log), axis=0)
        M = Mh @ _fun_spd(J, np.exp) @ Mh
        if np.linalg.norm(J) < tol:
            break
    return M


def _ts_vec(C, M):
    """Tangent vectors at M (pyriemann convention: upper triangle, off-diagonals * sqrt(2))."""
    p = M.shape[-1]
    W = _isqrtm_spd(M)
    L = _fun_spd(W @ C @ W, np.log)
    iu = np.triu_indices(p)
    coef = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    return L[:, iu[0], iu[1]] * coef


class MultiBandTangentSpace(BaseEstimator, TransformerMixin):
    """Tangent space per band (reference = Riemannian mean of the TRAINING covariances of that
    band), concatenated. Input (n, n_bands, p, p). Equivalent to pyriemann
    TangentSpace(metric='riemann') per band (tested), but batched for speed."""

    def __init__(self, metric="riemann"):
        self.metric = metric

    def fit(self, X, y=None):
        if self.metric != "riemann":
            self.ts_ = [TangentSpace(metric=self.metric).fit(X[:, b]) for b in range(X.shape[1])]
        else:
            self.ref_ = np.stack([fast_mean_riemann(X[:, b]) for b in range(X.shape[1])])
        return self

    def transform(self, X):
        if self.metric != "riemann":
            return np.concatenate([t.transform(X[:, b]) for b, t in enumerate(self.ts_)], 1)
        return np.concatenate([_ts_vec(X[:, b], M) for b, M in enumerate(self.ref_)], axis=1)


class SigmoidSVC(BaseEstimator, ClassifierMixin):
    """Linear SVM; predict_proba = sigmoid(decision_function). Monotone, so AUROC is that of the
    SVM margin and the 0.5 threshold is the SVM decision boundary (no internal CV needed)."""

    def __init__(self, C=1.0, class_weight="balanced"):
        self.C = C
        self.class_weight = class_weight

    def fit(self, X, y):
        self.svc_ = LinearSVC(C=self.C, class_weight=self.class_weight, dual="auto",
                              max_iter=20000).fit(X, y)
        self.classes_ = self.svc_.classes_
        return self

    def decision_function(self, X):
        return self.svc_.decision_function(X)

    def predict_proba(self, X):
        p1 = 1.0 / (1.0 + np.exp(-self.decision_function(X)))
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]


class MDMProba(BaseEstimator, ClassifierMixin):
    """pyriemann MDM (predict_proba = softmax(-d^2)), plus decision_function = log-odds."""

    def __init__(self, metric="riemann"):
        self.metric = metric

    def fit(self, X, y):
        self.mdm_ = MDM(metric=self.metric).fit(X, y)
        self.classes_ = self.mdm_.classes_
        return self

    def predict_proba(self, X):
        return self.mdm_.predict_proba(X)

    def decision_function(self, X):
        P = np.clip(self.predict_proba(X), 1e-12, 1)
        return np.log(P[:, 1]) - np.log(P[:, 0])

    def predict(self, X):
        return self.mdm_.predict(X)


def _clf(kind, C):
    if kind == "lr":
        return LogisticRegression(C=C, class_weight="balanced", max_iter=5000)
    if kind == "slda":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    if kind == "svm":
        return SigmoidSVC(C=C)
    raise ValueError(kind)


def _ts_pipe(cov_step, kind, C, scale):
    steps = [("cov", cov_step), ("ts", MultiBandTangentSpace())]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("clf", _clf(kind, C)))
    return Pipeline(steps)


# ----------------------------------------------------------------------------- registry
@register("ts_lr")
def ts_lr(estimator="lwf", C=1.0, scale=True, reg=DEFAULT_REG, n_bands=1, cache=True):
    return _ts_pipe(BandCovariances(n_bands, estimator, reg, cache), "lr", C, scale)


@register("ts_slda")
def ts_slda(estimator="lwf", scale=True, reg=DEFAULT_REG, n_bands=1, cache=True, C=None):
    return _ts_pipe(BandCovariances(n_bands, estimator, reg, cache), "slda", C, scale)


@register("ts_svm")
def ts_svm(estimator="lwf", C=0.1, scale=True, reg=DEFAULT_REG, n_bands=1, cache=True):
    return _ts_pipe(BandCovariances(n_bands, estimator, reg, cache), "svm", C, scale)


@register("mdm")
def mdm(estimator="lwf", reg=DEFAULT_REG, cache=True, C=None):
    return Pipeline([("cov", BandCovariances(1, estimator, reg, cache, squeeze=True)),
                     ("clf", MDMProba(metric="riemann"))])


@register("fb_ts_lr")
def fb_ts_lr(n_bands=3, estimator="lwf", C=1.0, scale=True, reg=DEFAULT_REG, cache=True):
    return _ts_pipe(BandCovariances(n_bands, estimator, reg, cache), "lr", C, scale)


@register("ts_lr_recenter")
def ts_lr_recenter(refs=None, estimator="lwf", C=1.0, scale=True, reg=DEFAULT_REG, n_bands=1,
                   cache=True):
    """X must carry the trailing recording-index row (attach_rec_index); refs from
    calibration_refs (method 'riemann' = Zanini re-centering, 'euclid' = Euclidean alignment)."""
    return _ts_pipe(RecordingRecenter(refs, n_bands, estimator, reg, cache), "lr", C, scale)


# ----------------------------------------------------------------------------- alignment helpers
def calibration_windows(rec_id, prep, win_s=2.0, step_s=0.5, calib_s=DEFAULT_CALIB_S):
    """Label-free calibration windows: the first ``calib_s`` seconds after filter warm-up.

    Returns (Xc (m, ch, T), (t_start, t_stop)). Raises if the period is not entirely instructed
    BASELINE rest (so it can never contain MI). Only the instructed schedule (not class labels of
    windows, not MI data) is consulted, to *verify* the period, never to build the reference."""
    from .. import io, labels as L, epochs as E, preprocess as P
    rec = io.load_recording(rec_id)
    x, valid = E.preprocessed(rec, prep)
    a, b = int(round(P.WARMUP_S * io.FS)), int(round((P.WARMUP_S + calib_s) * io.FS))
    seg = L.label_track(rec_id, rec.n).segments
    base = seg[seg["kind"] == "baseline"].iloc[0]
    # raw (un-lagged) schedule must also be baseline throughout: onset-lag <= start, stop <= offset-lag
    lag = L.DEFAULT_LAG
    if not (b / io.FS <= base["offset"] - lag + 1e-9):
        raise ValueError(f"{rec_id}: calibration period extends beyond BASELINE rest")
    w, st = int(round(win_s * io.FS)), int(round(step_s * io.FS))
    starts = np.arange(a, b - w + 1, st)
    starts = [s for s in starts if valid[s:s + w].mean() >= 0.97]
    if not starts:
        raise ValueError(f"{rec_id}: no valid calibration window")
    Xc = np.stack([x[:, s:s + w] for s in starts])
    return Xc, (a / io.FS, b / io.FS)


def reference_from_windows(Xc, n_bands=1, estimator="lwf", reg=DEFAULT_REG, method="riemann"):
    C = cov_bands(Xc, n_bands, estimator, reg, cache=False)            # (m, nb, p, p)
    if method == "riemann":
        return np.stack([mean_riemann(C[:, b]) for b in range(n_bands)])
    if method == "euclid":
        return C.mean(axis=0)
    raise ValueError(method)


def calibration_refs(rec_ids, prep, win_s=2.0, calib_s=DEFAULT_CALIB_S, method="riemann",
                     estimator="lwf", reg=DEFAULT_REG, n_bands=None):
    """Per-recording reference matrices from calibration rest only.
    Returns (refs {index: (nb,p,p)}, index {rec_id: int}, periods {rec_id: (t0, t1)})."""
    nb = prep.n_bands if n_bands is None else n_bands
    refs, index, periods = {}, {}, {}
    for i, r in enumerate(rec_ids):
        Xc, per = calibration_windows(r, prep, win_s, 0.5, calib_s)
        refs[i] = reference_from_windows(Xc, nb, estimator, reg, method)
        index[r], periods[r] = i, per
    return refs, index, periods


def attach_rec_index(X, meta, index):
    """Append one constant row per window = recording index (side channel for ts_lr_recenter)."""
    rid = meta["rec_id"].map(index).to_numpy()
    if np.isnan(rid.astype(float)).any():
        raise KeyError("recording without calibration reference")
    extra = np.broadcast_to(rid[:, None, None].astype(float), (len(X), 1, X.shape[2]))
    return np.concatenate([X, extra], axis=1)
