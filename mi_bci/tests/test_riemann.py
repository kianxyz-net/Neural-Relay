import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.covariance import empirical_covariance, ledoit_wolf, oas

from bci import epochs as E, evaluate as ev
from bci.models import build, riemann as R

P = 6


def _synth(n=120, p=P, T=200, n_bands=1, seed=0):
    """Class 1 = reduced power on channel 0 (ERD-like) in every band."""
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1], n // 2)
    A = rng.normal(size=(p, p)) + 2 * np.eye(p)
    Xs = []
    for _ in range(n_bands):
        Z = rng.normal(size=(n, p, T))
        Z[y == 1, 0] *= 0.5
        Xs.append(np.einsum("pq,nqt->npt", A, Z))
    return np.concatenate(Xs, axis=1), y


@pytest.mark.parametrize("est,fn", [("scm", None), ("lwf", ledoit_wolf), ("oas", oas)])
def test_cov_batch_matches_sklearn(est, fn):
    X, _ = _synth(n=4)
    C = R.cov_batch(X, est, reg=0.0)
    for i in range(len(X)):
        ref = empirical_covariance(X[i].T) if fn is None else fn(X[i].T)[0]
        assert np.allclose(C[i], ref, atol=1e-10)


def test_reg_floor_handles_car_rank_deficiency():
    X, _ = _synth(n=10)
    X = X - X.mean(axis=1, keepdims=True)          # CAR -> rank p-1
    assert np.linalg.matrix_rank(R.cov_batch(X, "scm", reg=0.0)[0]) == P - 1
    C = R.cov_batch(X, "scm")                       # default floor
    assert np.all(np.linalg.eigvalsh(C) > 0)
    assert R.condition_numbers(C).max() < P / R.DEFAULT_REG * 1.01


@pytest.mark.parametrize("name", ["ts_lr", "ts_slda", "ts_svm", "mdm"])
def test_models_fit_predict(name):
    X, y = _synth()
    m = clone(build(name, estimator="oas", cache=False)).fit(X[::2], y[::2])
    p = m.predict_proba(X[1::2])[:, 1]
    assert p.shape == (60,) and np.all((p >= 0) & (p <= 1))
    assert np.isfinite(m.decision_function(X[1::2])).all()
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y[1::2], p) > 0.8


def test_fb_ts_lr_band_major():
    X, y = _synth(n_bands=3)
    m = build("fb_ts_lr", n_bands=3, cache=False).fit(X, y)
    assert m.named_steps["ts"].transform(m.named_steps["cov"].transform(X)).shape[1] == \
        3 * P * (P + 1) // 2
    # band-major: covariance of band b is computed from channels b*P..(b+1)*P-1 only
    C = R.cov_bands(X, 3, "scm", 0.0)
    assert np.allclose(C[:, 1], R.cov_batch(X[:, P:2 * P], "scm", 0.0))
    with pytest.raises(ValueError):
        R.cov_bands(X[:, :-1], 3)


def test_cov_cache_is_pure():
    X, _ = _synth(n=8)
    a = R.cov_bands(X, 1, "lwf", cache=True)
    b = R.cov_bands(X, 1, "lwf", cache=True)
    X2 = X.copy(); X2[3] *= 2
    c = R.cov_bands(X2, 1, "lwf", cache=True)
    assert np.allclose(a, b) and np.allclose(c[3], 4 * a[3]) and np.allclose(c[0], a[0])


def test_recenter_model_and_reference_identity():
    X, y = _synth()
    meta = pd.DataFrame({"rec_id": np.where(np.arange(len(y)) % 2, "r1", "r0")})
    refs = {i: R.reference_from_windows(X[(meta.rec_id == r).to_numpy() & (y == 0)][:10])
            for i, r in enumerate(["r0", "r1"])}
    Xa = R.attach_rec_index(X, meta, {"r0": 0, "r1": 1})
    assert Xa.shape[1] == P + 1
    m = build("ts_lr_recenter", refs=refs, cache=False).fit(Xa, y)
    assert m.predict_proba(Xa).shape == (len(y), 2)
    # whitening a reference by itself gives the identity
    C = m.named_steps["cov"].transform(Xa)
    W = R._isqrtm_spd(refs[0][0])
    assert np.allclose(W @ refs[0][0] @ W, np.eye(P), atol=1e-8)
    assert C.shape == (len(y), 1, P, P)


def test_calibration_reference_ignores_mi_data(monkeypatch):
    """The reference must depend only on the calibration period [5, 5+calib_s] s of BASELINE
    rest: corrupting every sample after it (incl. all MI) must leave it unchanged."""
    from bci import io
    rid = ev.view("within_D")["recordings"][0]
    prep = E.PrepConfig()
    refs0, _, per = R.calibration_refs([rid], prep, calib_s=10.0)
    t1 = per[rid][1]
    orig = io.load_recording

    import dataclasses

    def corrupt_from(t):
        def f(r):
            rec = orig(r)
            x = rec.x.copy()
            k = int(round(t * io.FS))
            x[:, k:] = np.random.default_rng(1).normal(0, 500, x[:, k:].shape)
            return dataclasses.replace(rec, x=x)        # never mutate a cached object
        return f

    monkeypatch.setattr(io, "load_recording", corrupt_from(t1))
    refs1, _, _ = R.calibration_refs([rid], prep, calib_s=10.0)
    assert np.allclose(refs0[0], refs1[0])
    # negative control: corrupting inside the calibration period does change it
    monkeypatch.setattr(io, "load_recording", corrupt_from(t1 - 3.0))
    refs2, _, _ = R.calibration_refs([rid], prep, calib_s=10.0)
    assert not np.allclose(refs0[0], refs2[0])
    monkeypatch.setattr(io, "load_recording", orig)
    # and the calibration period never reaches the first MI cue (raw schedule)
    from bci import labels as L
    seg = L.label_track(rid).segments
    first_mi = seg[seg["kind"] == "mi"]["onset"].min() - L.DEFAULT_LAG
    assert t1 <= first_mi


def test_calibration_too_long_raises():
    rid = ev.view("within_A")["recordings"][1]     # 15 s baseline
    with pytest.raises(ValueError):
        R.calibration_windows(rid, E.PrepConfig(), calib_s=20.0)


def test_fast_tangent_space_matches_pyriemann():
    from pyriemann.tangentspace import TangentSpace
    X, _ = _synth(n=50)
    C = R.cov_batch(X, "lwf")
    ref = TangentSpace(metric="riemann").fit(C)
    mine = R.MultiBandTangentSpace().fit(C[:, None])
    assert np.allclose(mine.ref_[0], ref.reference_, atol=1e-6)
    assert np.allclose(mine.transform(C[:, None]), ref.transform(C), atol=1e-5)
