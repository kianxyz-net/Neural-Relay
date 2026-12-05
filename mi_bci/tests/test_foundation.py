import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin

from bci import io, labels as L, preprocess as P, epochs as E, evaluate as ev


def test_raw_unchanged():
    io.verify_raw()


def test_glitch_detection_synthetic():
    rng = np.random.default_rng(0)
    v = rng.normal(0, 10, (1000, 8)) + 5000
    v[100] = 4.5e6
    v[200, 2:] = v[200, :-2]          # channel shifted
    v[200, 2:] += 20000
    bad = io.detect_glitch_rows(v)
    assert bad[100] and bad[200]
    assert bad.sum() <= 4


def test_grid_wallclock_anchor_and_gap():
    T = 1 / io.FS
    k_true = np.arange(2000)
    k_true = np.delete(k_true, [500, 501, 1200])           # 3 drops
    jitter = np.abs(np.random.default_rng(1).normal(0, 0.0008, len(k_true)))
    jitter[::50] += 0.003                                   # occasional late reads (7 ms + 1 ms)
    ts = 1000 + k_true * T + jitter
    k = io.grid_indices(ts)
    assert np.all(np.diff(k) >= 1)
    assert abs(int(k[-1]) - int(k_true[-1])) <= 1
    assert np.abs(k - k_true).max() <= 1


def test_label_track_counts():
    for r in ["trial_1", "long_2", "s2_run01"]:
        tr = L.label_track(r)
        assert (tr.segments["label"] == 1).sum() == 10
        on = tr.segments["onset"].to_numpy()
        assert np.all(np.diff(on) > 0)
        assert np.isclose(on[0], tr.lag)


def test_causal_filter_chunk_equivalence_and_causality():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 20, (8, 5000)) + 1e4
    spec = P.FilterSpec()
    y = P.filter_causal(x, spec)
    f = P.CausalFilter(spec); f.reset(x[:, 0])
    parts, i = [], 0
    while i < x.shape[1]:
        k = int(rng.integers(1, 64)); parts.append(f.process(x[:, i:i + k])); i += k
    assert np.allclose(np.hstack(parts), y, atol=1e-9)
    x2 = x.copy(); x2[:, 3000:] = 0
    assert np.allclose(P.filter_causal(x2, spec)[:, :3000], y[:, :3000], atol=1e-12)


def test_splits_integrity():
    s = ev.load_splits()
    assert set(s["dev"]).isdisjoint(s["locked_test"])
    # DATA_SPLITS v1 covers sessions 1-2; later live sessions (block E) are outside it
    orig = [r for r in io.rec_ids() if io.rec_meta(r)["session"] <= 2]
    assert len(s["dev"]) + len(s["locked_test"]) == len(orig)
    for name, v in s["views"].items():
        ids = v.get("recordings", []) + v.get("train", []) + v.get("test", [])
        assert set(ids) <= set(s["dev"]), name
        if v["type"] == "transfer":
            assert set(v["train"]).isdisjoint(v["test"])
    with pytest.raises(PermissionError):
        ev.assert_no_locked(["trial_10"])
    with pytest.raises(PermissionError):
        ev.load_locked_test()


class _Spy(BaseEstimator, ClassifierMixin):
    seen: list = []

    def fit(self, X, y):
        _Spy.seen.append(set(np.round(X.reshape(len(X), -1)[:, :5].sum(1), 6)))
        self.classes_ = np.array([0, 1]); return self

    def predict_proba(self, X):
        return np.tile([0.5, 0.5], (len(X), 1))


def test_loro_never_fits_on_test_recording():
    ids = ev.view("within_D")["recordings"]
    X, m = ev.dataset(ids, E.PrepConfig(), 2.0, 0.5)
    _Spy.seen = []
    ev.loro_oof(_Spy(), X, m, ids)
    fp = np.round(X.reshape(len(X), -1)[:, :5].sum(1), 6)
    for r, seen in zip(ids, _Spy.seen):
        test_fp = set(fp[(m["rec_id"] == r).to_numpy()])
        assert not (test_fp & seen)


def test_windows_do_not_cross_recordings_and_are_pure():
    ids = ev.view("within_D")["recordings"]
    X, m = ev.dataset(ids, E.PrepConfig(), 2.0, 0.5)
    assert (m["purity"] == 1.0).all()
    assert (m["t_end"] >= P.WARMUP_S + 2.0 - 1 / io.FS).all()


def test_block_permutation_preserves_structure():
    ids = ev.view("within_D")["recordings"]
    X, m = ev.dataset(ids, E.PrepConfig(), 2.0, 0.5)
    yp = ev.block_permuted_labels(m, np.random.default_rng(0))
    for r, d in m.groupby("rec_id"):
        # constant within segment
        assert (pd.Series(yp[d.index]).groupby(d["seg_idx"].to_numpy()).nunique() == 1).all()
        segs = d.groupby("seg_idx")["label"].first()
        segp = pd.Series(yp[d.index]).groupby(d["seg_idx"].to_numpy()).first()
        assert sorted(segs) == sorted(segp)


def test_shuffled_label_cv_is_chance():
    from bci.models import build
    ids = ev.view("within_D")["recordings"]
    X, m = ev.dataset(ids, E.PrepConfig(), 2.0, 0.5)
    aucs = []
    for s in range(5):
        yp = ev.block_permuted_labels(m, np.random.default_rng(s))
        oof = ev.loro_oof(build("logvar_slda"), X, m, ids, y=yp)
        aucs.append(ev.summarize(oof)["recording_level"]["auroc_mean"])
    assert 0.3 < np.mean(aucs) < 0.7
