"""Tests for the CSP family, band-power, PSD and MRCP models (subagent D)."""
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from bci.models import build, available
from bci.models.csp import CSP, MIBIF, FilterBankCSP, patterns_from_filters

C3 = 7


def _synthetic(n=200, ch=8, t=250, target=C3, gain=2.0, seed=0, mix=True):
    """Correlated background noise; class 1 has extra variance on channel ``target`` only."""
    rng = np.random.default_rng(seed)
    M = np.eye(ch) + (0.3 * rng.normal(size=(ch, ch)) if mix else 0)
    X = np.einsum("cd,ndt->nct", M, rng.normal(size=(n, ch, t)))
    y = np.repeat([0, 1], n // 2)
    X[y == 1, target] += gain * rng.normal(size=((y == 1).sum(), t))
    return X, y


@pytest.mark.parametrize("name,kw", [
    ("csp_lda", {"n_components": 2}), ("csp_slda", {"n_components": 4}),
    ("csp_slda", {"n_components": 6}), ("rcsp_slda", {"cov": "lwf"}),
    ("rcsp_slda", {"cov": "oas", "reg": 0.1}), ("rcsp_slda", {"cov": "scm", "tikhonov": 0.1}),
    ("bp_slda", {"method": "welch"}), ("bp_lr", {"method": "welch"}),
    ("psd_svm", {"clf": "lr"}), ("psd_svm", {"clf": "svm"}),
])
def test_fit_predict_synthetic(name, kw):
    X, y = _synthetic()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.5, stratify=y, random_state=0)
    m = build(name, **kw).fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]
    assert p.shape == (len(Xte),)
    assert np.all((p >= 0) & (p <= 1))
    assert m.decision_function(Xte).shape == (len(Xte),)
    assert roc_auc_score(yte, p) > 0.9


def test_registry_has_all_models():
    for n in ["csp_lda", "csp_slda", "rcsp_slda", "fbcsp_slda", "bp_slda", "bp_lr", "psd_svm",
              "mrcp_slda"]:
        assert n in available()


@pytest.mark.parametrize("target", [2, 7])
def test_csp_pattern_recovery(target):
    X, y = _synthetic(n=400, target=target, gain=1.5, seed=1)
    csp = CSP(n_components=2).fit(X, y)
    # first filter = most MI-power; its activation pattern must peak at the source channel
    a = csp.patterns_[0]
    assert np.argmax(np.abs(a)) == target
    assert csp.eigenvalues_[0] > 0.5 > csp.eigenvalues_[-1]
    # Haufe identity: W A^T = I
    assert np.allclose(csp.filters_ @ csp.patterns_.T, np.eye(2), atol=1e-8)


def test_patterns_formula_matches_inverse_for_full_rank():
    rng = np.random.default_rng(0)
    W = rng.normal(size=(8, 8))
    S = np.cov(rng.normal(size=(8, 500)))
    A = patterns_from_filters(W, S)
    assert np.allclose(A.T, np.linalg.inv(W), atol=1e-8)


def test_fbcsp_band_major_handling():
    """Information only in band 1 (of 3), channel C3: FBCSP must find it via band-major reshape."""
    rng = np.random.default_rng(2)
    n, K, t, nb = 300, 8, 250, 3
    X = rng.normal(size=(n, nb * K, t))
    y = np.repeat([0, 1], n // 2)
    X[y == 1, 1 * K + C3] *= 3.0                        # band 1, channel C3 (band-major index)
    fb = FilterBankCSP(n_bands=nb, n_components=2).fit(X, y)
    assert len(fb.csps_) == nb
    assert fb.transform(X).shape == (n, nb * 2)
    assert np.argmax(np.abs(fb.csps_[1].patterns_[0])) == C3
    lam = [abs(c.eigenvalues_[0] - 0.5) for c in fb.csps_]
    assert np.argmax(lam) == 1
    # MIBIF selects band-1 features
    m = build("fbcsp_slda", n_bands=nb, n_components=2, k=1, pair=False).fit(X, y)
    sel = m.named_steps["mibif"].support_
    assert set(sel // 2) == {1}
    with pytest.raises(ValueError):
        FilterBankCSP(n_bands=5).fit(X, y)                # 24 channels not divisible by 5


def test_feature_selection_inside_fit():
    """The selector is a pipeline step and re-fits on every fit call, using only the fit data."""
    X, y = _synthetic(n=200)
    Xfb = np.concatenate([X, X[:, ::-1]], axis=1)       # 2 bands
    m = build("fbcsp_slda", n_bands=2, n_components=2, k=2)
    assert any(isinstance(s, MIBIF) for _, s in m.steps)
    before = MIBIF.fit_calls_
    idx = np.r_[0:50, 100:150]
    m.fit(Xfb[idx], y[idx])
    assert MIBIF.fit_calls_ == before + 1
    # predicting does not refit the selector
    m.predict_proba(Xfb)
    assert MIBIF.fit_calls_ == before + 1
    # selection depends on the training labels: permuting them changes the MI estimates
    mi1 = m.named_steps["mibif"].mi_.copy()
    yp = np.random.default_rng(0).permutation(y[idx])
    m.fit(Xfb[idx], yp)
    assert MIBIF.fit_calls_ == before + 2
    assert not np.allclose(mi1, m.named_steps["mibif"].mi_)


def test_bandpower_filterbank_relative():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(10, 3 * 8, 200))
    X[:, 8:16] *= 2                                      # band 1 has 4x power
    from bci.models.bandpower import FilterBankLogPower
    F = FilterBankLogPower(n_bands=3).transform(X)
    assert F.shape == (10, 24)
    R = np.exp(FilterBankLogPower(n_bands=3, relative=True).transform(X)).reshape(10, 3, 8)
    assert np.allclose(R.sum(axis=1), 1.0)
    assert (R[:, 1] > R[:, 0]).all()


def test_mrcp_slda_shapes_and_signal():
    rng = np.random.default_rng(0)
    n, ch, t = 200, 8, 500
    X = rng.normal(size=(n, ch, t)) * 0.5
    y = np.repeat([0, 1], n // 2)
    X[y == 1, C3, -250:] += np.linspace(0, -3, 250)      # slow negative shift at the end (MI)
    m = build("mrcp_slda").fit(X[::2], y[::2])
    assert m.named_steps["lowfreqdecimate"].transform(X[:3]).shape == (3, ch * 10)
    assert roc_auc_score(y[1::2], m.predict_proba(X[1::2])[:, 1]) > 0.9


def test_calibration_scale_equals_logpower_subtraction():
    import pandas as pd
    from bci.models.bandpower import calibration_scale
    rng = np.random.default_rng(0)
    sig = {"a": rng.normal(size=(8, 20000)) * 3, "b": rng.normal(size=(8, 20000)) * 0.5}
    X = np.stack([sig["a"][:, 10000:10500], sig["b"][:, 10000:10500]])
    meta = pd.DataFrame({"rec_id": ["a", "b"]})
    Xn = calibration_scale(X, meta, sig, cal_span=(5, 35))
    lv = np.log(Xn.var(axis=2))
    assert np.abs(lv).max() < 0.2                       # normalised power ~1 in both recordings


def test_csp_rank_deficient_car_input():
    """CAR makes the covariance rank n-1; CSP must not fail and must drop the null direction."""
    X, y = _synthetic(n=200)
    X = X - X.mean(axis=1, keepdims=True)
    csp = CSP(n_components=6).fit(X, y)
    assert csp.all_filters_.shape[0] == 7
    assert np.isfinite(csp.transform(X)).all()
    assert np.argmax(np.abs(csp.patterns_[0])) == C3


def test_erd_side_selects_only_mi_decrease_filters():
    import numpy as np
    from bci.models.csp import CSP
    rng = np.random.default_rng(0)
    n, ch, T = 200, 6, 250
    X = rng.normal(size=(n, ch, T)); y = np.r_[np.zeros(n // 2), np.ones(n // 2)].astype(int)
    X[y == 1, 0] *= 0.4      # ERD on ch0
    X[y == 1, 3] *= 2.5      # MI power increase (EMG-like) on ch3
    c = CSP(n_components=2, side="erd").fit(X, y)
    assert np.all(c.eigenvalues_ < 0.5)
    assert np.argmax(np.abs(c.patterns_[-1])) == 0
