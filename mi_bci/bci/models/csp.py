"""CSP-family classifiers (subagent D). See SPEC.md (Models).

Models registered here (all sklearn estimators on X (n, ch, samp); every learned step is inside
the pipeline, so it is refit per CV fold):

- ``csp_lda``    CSP (n_components = 2/4/6) -> log-variance -> LDA (Ramoser et al. 2000;
                 Blankertz et al. 2008).
- ``csp_slda``   same, with shrinkage LDA (Ledoit-Wolf, ``solver='lsqr', shrinkage='auto'``).
- ``rcsp_slda``  regularised CSP: the class covariances are shrunk (``cov='lwf'|'oas'``) and/or
                 Tikhonov-regularised (``tikhonov`` alpha added to the denominator matrix, TRCSP),
                 following Lotte & Guan (2011), IEEE TBME 58(2):355-362.
- ``fbcsp_slda`` filter-bank CSP (Ang et al. 2008 IJCNN; Ang et al. 2012 Front. Neurosci.):
                 band-major filter-bank input, CSP per band, log-variance, mutual-information-based
                 best-individual-feature selection (MIBIF, with optional pair completion) inside
                 ``fit``, then shrinkage LDA.

The CSP itself is implemented here (a generalised eigenproblem on trace-normalised class-mean
covariances) instead of ``mne.decoding.CSP``: this keeps everything float64, gives direct access to
filters and patterns, and lets the Lotte & Guan regularisers be expressed exactly.

Visualisation: ``patterns_from_filters`` (Haufe et al. 2014, NeuroImage 87:96-110:
A = Sigma W (W^T Sigma W)^-1) and ``plot_patterns`` on a schematic 2-D layout of the 8 electrodes.
"""
from __future__ import annotations

import numpy as np
from scipy import linalg
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.covariance import ledoit_wolf, oas
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import mutual_info_classif
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import register

CH_NAMES = ("FC4", "FC3", "CP3", "FCz", "C4", "Cz", "C5", "C3")
# approximate 10-20 positions (x: left(-)/right(+), y: front(+)/back(-)), arbitrary units
LAYOUT_XY = {"FC3": (-1.0, 1.0), "FCz": (0.0, 1.0), "FC4": (1.0, 1.0),
             "C5": (-2.0, 0.0), "C3": (-1.0, 0.0), "Cz": (0.0, 0.0), "C4": (1.0, 0.0),
             "CP3": (-1.0, -1.0)}


# ----------------------------------------------------------------------------- covariance
def _trial_covs(X: np.ndarray) -> np.ndarray:
    """Trace-normalised per-window covariances (n, ch, ch), float64."""
    X = np.asarray(X, float)
    Xc = X - X.mean(axis=2, keepdims=True)
    C = np.einsum("nct,ndt->ncd", Xc, Xc) / X.shape[2]
    tr = np.trace(C, axis1=1, axis2=2)
    return C / np.maximum(tr, 1e-30)[:, None, None]


def _class_cov(X: np.ndarray, cov: str) -> np.ndarray:
    """Class covariance. 'scm' = mean of trace-normalised window covariances (classic CSP);
    'lwf'/'oas' = shrinkage estimators on the concatenated, trace-normalised class data
    (Lotte & Guan 2011, 'CSP with covariance-matrix shrinkage')."""
    if cov == "scm":
        return _trial_covs(X).mean(axis=0)
    X = np.asarray(X, float)
    Xc = X - X.mean(axis=2, keepdims=True)
    # normalise every window to unit total power so long/strong windows do not dominate
    pw = np.sqrt(np.einsum("nct,nct->n", Xc, Xc) / X.shape[2])
    Xc = Xc / np.maximum(pw, 1e-30)[:, None, None]
    Z = Xc.transpose(1, 0, 2).reshape(X.shape[1], -1).T     # (n*t, ch)
    est = {"lwf": ledoit_wolf, "oas": oas}[cov]
    C, _ = est(Z, assume_centered=True)
    return C


def _shrink(C: np.ndarray, r: float) -> np.ndarray:
    if not r:
        return C
    n = C.shape[0]
    return (1 - r) * C + r * np.trace(C) / n * np.eye(n)


# ----------------------------------------------------------------------------- CSP
class CSP(BaseEstimator, TransformerMixin):
    """Binary CSP with log-variance output.

    Parameters
    ----------
    n_components : number of spatial filters (even; n/2 taken from each end of the spectrum).
    cov : 'scm' | 'lwf' | 'oas' class-covariance estimator.
    reg : convex shrinkage of each class covariance toward a scaled identity (0 = none).
    tikhonov : TRCSP alpha; the denominator becomes C0 + C1 + alpha * I_scaled (penalises
               large-norm filters, Lotte & Guan 2011 sec. III-B).
    log : return log-variance (else variance).
    """

    def __init__(self, n_components: int = 4, cov: str = "scm", reg: float = 0.0,
                 tikhonov: float = 0.0, log: bool = True, side: str = "both"):
        self.n_components = n_components
        self.side = side      # "both" | "erd" (MI<rest power only) | "ers" (MI>rest only)
        self.cov = cov
        self.reg = reg
        self.tikhonov = tikhonov
        self.log = log

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y)
        classes = np.unique(y)
        if len(classes) != 2:
            raise ValueError("CSP needs exactly two classes")
        C0 = _shrink(_class_cov(X[y == classes[0]], self.cov), self.reg)
        C1 = _shrink(_class_cov(X[y == classes[1]], self.cov), self.reg)
        n = C0.shape[0]
        den = C0 + C1
        if self.tikhonov:
            den = den + self.tikhonov * np.trace(den) / n * np.eye(n)
        # generalised eigenproblem  C1 w = lambda (C0 + C1 [+ aI]) w ; lambda in (0, 1).
        # Solved by whitening with den restricted to its numerical range, so rank-deficient
        # inputs (CAR, Laplacian re-referencing) are handled: null directions are dropped.
        d, U = linalg.eigh(den)
        keep = d > 1e-10 * d.max()
        P = U[:, keep] / np.sqrt(d[keep])
        evals, V = linalg.eigh(P.T @ C1 @ P)
        evecs = P @ V
        n = evecs.shape[1]
        order = np.argsort(evals)[::-1]                 # largest = more power in class 1 (MI)
        evals, evecs = evals[order], evecs[:, order]
        k = min(self.n_components, n)
        if self.side == "erd":                         # smallest lambda: power decreases in MI
            idx = list(range(n - k, n))
        elif self.side == "ers":
            idx = list(range(k))
        else:
            half = k // 2
            idx = list(range(half)) + list(range(n - (k - half), n))
        self.filters_ = evecs[:, idx].T                 # (k, ch): rows are spatial filters w
        self.eigenvalues_ = evals[idx]
        self.all_filters_ = evecs.T
        self.all_eigenvalues_ = evals
        self.cov_ = 0.5 * (C0 + C1)                     # composite covariance (for patterns)
        self.patterns_ = patterns_from_filters(self.filters_, self.cov_)
        self.classes_ = classes
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        Xc = X - X.mean(axis=2, keepdims=True)
        S = np.einsum("kc,nct->nkt", self.filters_, Xc)
        v = np.mean(S ** 2, axis=2)
        return np.log(v + 1e-30) if self.log else v


def patterns_from_filters(W: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Haufe et al. (2014) activation patterns. W: (k, ch) filters (rows); returns (k, ch).

    A = Sigma W^T (W Sigma W^T)^-1 with W stored row-wise (equivalent to Sigma W (W^T Sigma W)^-1
    for column-wise filters)."""
    Wt = W.T                                            # (ch, k)
    A = cov @ Wt @ np.linalg.pinv(Wt.T @ cov @ Wt)
    return A.T


def _lda(shrinkage):
    if shrinkage:
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    return LinearDiscriminantAnalysis(solver="svd")


@register("csp_lda")
def csp_lda(n_components: int = 4, log: bool = True):
    return make_pipeline(CSP(n_components=n_components, log=log), _lda(False))


@register("csp_slda")
def csp_slda(n_components: int = 4, log: bool = True):
    return make_pipeline(CSP(n_components=n_components, log=log), _lda(True))


@register("csp_erd_slda")
def csp_erd_slda(n_components: int = 2, log: bool = True):
    """Physiologically constrained CSP: keep only filters whose power DECREASES during MI
    (ERD side of the spectrum). Sensitivity model against MI-related muscle-power increases
    (orchestrator addition after review item M2)."""
    return make_pipeline(CSP(n_components=n_components, log=log, side="erd"), _lda(True))


@register("rcsp_slda")
def rcsp_slda(n_components: int = 4, cov: str = "lwf", reg: float = 0.0, tikhonov: float = 0.0):
    """Regularised CSP (Lotte & Guan 2011) -> shrinkage LDA."""
    return make_pipeline(CSP(n_components=n_components, cov=cov, reg=reg, tikhonov=tikhonov),
                         _lda(True))


# ----------------------------------------------------------------------------- FBCSP
class FilterBankCSP(BaseEstimator, TransformerMixin):
    """CSP per band on band-major filter-bank input (n, n_bands*K, samp)."""

    def __init__(self, n_bands: int = 9, n_components: int = 4, cov: str = "scm",
                 reg: float = 0.0):
        self.n_bands = n_bands
        self.n_components = n_components
        self.cov = cov
        self.reg = reg

    def _split(self, X):
        X = np.asarray(X, float)
        n, c, t = X.shape
        if c % self.n_bands:
            raise ValueError(f"{c} channels not divisible by n_bands={self.n_bands}")
        return X.reshape(n, self.n_bands, c // self.n_bands, t)

    def fit(self, X, y):
        Xb = self._split(X)
        self.csps_ = [CSP(self.n_components, cov=self.cov, reg=self.reg).fit(Xb[:, b], y)
                      for b in range(self.n_bands)]
        return self

    def transform(self, X):
        Xb = self._split(X)
        return np.concatenate([c.transform(Xb[:, b]) for b, c in enumerate(self.csps_)], axis=1)


class MIBIF(BaseEstimator, TransformerMixin):
    """Mutual-information-based best individual feature selection (Ang et al. 2008/2012).

    Selects the ``k`` features with the highest estimated MI with the label, computed ON THE
    TRAINING DATA ONLY in ``fit``. With ``pair=True`` and ``n_per_band`` set, the CSP partner of each
    selected filter (the filter from the opposite end of the same band) is added, as in Ang's
    FBCSP. ``fit_calls_`` counts fits (used by tests to prove selection happens inside fit)."""

    fit_calls_ = 0

    def __init__(self, k: int = 4, pair: bool = True, n_per_band: int | None = 4,
                 random_state: int = 42):
        self.k = k
        self.pair = pair
        self.n_per_band = n_per_band
        self.random_state = random_state

    def fit(self, X, y):
        MIBIF.fit_calls_ += 1
        mi = mutual_info_classif(X, y, random_state=self.random_state)
        self.mi_ = mi
        top = list(np.argsort(mi)[::-1][: min(self.k, X.shape[1])])
        sel = set(top)
        if self.pair and self.n_per_band:
            m = self.n_per_band
            for f in top:
                b, j = divmod(f, m)
                sel.add(b * m + (m - 1 - j))
        self.support_ = np.array(sorted(sel))
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.support_]


@register("fbcsp_slda")
def fbcsp_slda(n_bands: int = 9, n_components: int = 4, k: int = 4, pair: bool = True,
               cov: str = "scm", reg: float = 0.0):
    return make_pipeline(FilterBankCSP(n_bands, n_components, cov=cov, reg=reg),
                         MIBIF(k=k, pair=pair, n_per_band=n_components),
                         StandardScaler(),
                         LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))


# ----------------------------------------------------------------------------- plotting
def plot_patterns(patterns: np.ndarray, ch_names=CH_NAMES, titles=None, path=None,
                  suptitle: str | None = None, eigenvalues=None):
    """Plot CSP activation patterns on a schematic 2-D 8-electrode layout.

    patterns: (k, n_ch). Each pattern is sign-normalised (largest |value| positive) and scaled to
    max |a| = 1, interpolated on a grid (scipy griddata, linear) and overlaid with labelled
    electrodes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.interpolate import griddata

    ch_names = list(ch_names)
    xy = np.array([LAYOUT_XY[c] for c in ch_names])
    k = len(patterns)
    fig, axes = plt.subplots(1, k, figsize=(2.6 * k, 2.9), squeeze=False)
    gx, gy = np.meshgrid(np.linspace(-2.4, 1.4, 120), np.linspace(-1.4, 1.4, 90))
    for i, ax in enumerate(axes[0]):
        a = np.asarray(patterns[i], float)
        a = a * np.sign(a[np.argmax(np.abs(a))])
        a = a / (np.abs(a).max() + 1e-30)
        z = griddata(xy, a, (gx, gy), method="linear")
        ax.contourf(gx, gy, z, levels=np.linspace(-1, 1, 21), cmap="RdBu_r", extend="both")
        ax.scatter(xy[:, 0], xy[:, 1], c=a, cmap="RdBu_r", vmin=-1, vmax=1, s=140,
                   edgecolors="k", zorder=3)
        for (x0, y0), n, v in zip(xy, ch_names, a):
            ax.annotate(f"{n}\n{v:+.2f}", (x0, y0), textcoords="offset points", xytext=(0, 9),
                        ha="center", fontsize=7, zorder=4)
        ax.set_xlim(-2.6, 1.6); ax.set_ylim(-1.6, 1.7)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        t = titles[i] if titles else f"pattern {i}"
        if eigenvalues is not None:
            t += f"\nλ={eigenvalues[i]:.2f}"
        ax.set_title(t, fontsize=8)
        ax.text(0, 1.55, "front", ha="center", fontsize=6, color="0.4")
    if suptitle:
        fig.suptitle(suptitle, fontsize=9)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
        plt.close(fig)
    return fig
