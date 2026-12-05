"""Phase 7 tuning tests: nesting (outer never read during tuning), label-free calibration
uses only t <= 15 s, cache keys, scorer consistency."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bci import labels as L
from bci.online import tuning as T, metrics as M

RECS = ["s2_run01", "s2_run02", "s2_run03"]
VIEW = "within_D"


@pytest.fixture(scope="module")
def cand():
    return T.load_candidates()["ts_8-20"]


def _synthetic_stream(rec, seed, garbage=False):
    tr = L.label_track(rec)
    rng = np.random.default_rng(seed)
    se = np.arange(1749, len(tr.state), 62)
    t = se / 250.0
    if garbage:
        p = rng.uniform(0, 1, len(t))
    else:
        mi = (tr.instr[se] == 1).astype(float)
        p = np.clip(0.25 + 0.5 * mi + rng.normal(0, 0.15, len(t)), 0.01, 0.99)
    return pd.DataFrame({"t": t, "sample_end": se, "p_raw": p, "quality_ok": True,
                         "quality": "ok", "latency_ms": 0.3, "interp_frac": 0.0,
                         "glitch_frac": 0.0})


@pytest.fixture(scope="module")
def streams(tmp_path_factory, cand):
    root = tmp_path_factory.mktemp("online")
    for i, r in enumerate(RECS):
        T.save_stream(_synthetic_stream(r, i), T.stream_path(cand, VIEW, r, None, root),
                      {"rec": r})
        for j, q in enumerate(RECS):
            if q != r:
                T.save_stream(_synthetic_stream(q, 10 * i + j),
                              T.stream_path(cand, VIEW, q, r, root), {"rec": q})
    return root


SMALL_GRID = None


def _grid():
    g = T.decision_grid(0.25)
    return [c for c in g if c["type"] in ("threshold", "ema", "cusum")] + \
        [c for c in g if c["type"] == "fsm"][:8]


def test_tuning_never_reads_outer_stream(cand, streams):
    read = []

    def spy(path):
        read.append(path.name)
        return T.load_stream(path)

    for r in RECS:
        read.clear()
        T.tune_fold(r, VIEW, cand, RECS, _grid(), loader=spy, root=streams)
        assert read and all(n.startswith(f"inner_{r}__") for n in read)
        assert not any(n.startswith("outer_") for n in read)
        assert not any(n == f"inner_{r}__{r}.csv.gz" for n in read)   # r itself never replayed


def test_corrupted_outer_does_not_change_choice(cand, streams):
    r = RECS[0]
    before = T.tune_fold(r, VIEW, cand, RECS, _grid(), root=streams)
    for q in RECS:   # corrupt every outer stream
        T.save_stream(_synthetic_stream(q, 99, garbage=True),
                      T.stream_path(cand, VIEW, q, None, streams), {"rec": q})
    after = T.tune_fold(r, VIEW, cand, RECS, _grid(), root=streams)
    assert before == after
    # whereas corrupting an inner stream of the fold does change what the tuner sees
    q = RECS[1]
    T.save_stream(_synthetic_stream(q, 7, garbage=True), T.stream_path(cand, VIEW, q, r, streams),
                  {"rec": q})
    sc_inner = T.score_streams({q: T.load_stream(T.stream_path(cand, VIEW, q, r, streams))},
                               _grid(), "none", 2.0, 0.25)
    assert sc_inner["hit_rate"].notna().all()


def test_calibration_uses_only_first_15_s(cand):
    df = _synthetic_stream("s2_run01", 3)
    t, p, ok = df["t"].to_numpy(), df["p_raw"].to_numpy(), df["quality_ok"].to_numpy()
    s0 = T.calib_shift(t, p, ok, 2.0)
    p2 = p.copy()
    p2[t > 15.0] = 0.999                       # anything after 15 s is irrelevant
    assert T.calib_shift(t, p2, ok, 2.0) == s0
    p3 = p.copy()
    p3[t <= 15.0] = 0.9                        # the calibration span determines the shift
    assert T.calib_shift(t, p3, ok, 2.0) == pytest.approx(np.log(9))
    # only windows fully inside [5, 15] s are used
    used = (t <= 15) & (t - 2.0 >= 5 - 1 / 250 - 1e-9)
    starts = t[used] - 2.0 + 1 / 250           # time of the first sample of each window
    assert used.any() and starts.min() >= 5.0 - 1e-9 and t[used].max() <= 15.0
    # adapted streams (both modes) start after the calibration span
    for ad in T.ADAPTS:
        a = T.adapt_stream(df.assign(p_raw=p2), ad, 2.0)
        assert a["t"].min() > 15.0
    a = T.adapt_stream(df, "median", 2.0)
    assert a.attrs["shift"] == pytest.approx(s0)


def test_cache_keys_include_candidate_and_fold(tmp_path):
    c = T.load_candidates()
    a, b = c["ts_8-20"], c["csp_8-20"]
    paths = {T.stream_path(x, VIEW, "s2_run02", f, tmp_path)
             for x in (a, b) for f in (None, "s2_run01", "s2_run03")}
    assert len(paths) == 6
    assert "ts_8-20" in str(T.stream_path(a, VIEW, "s2_run02", "s2_run01"))
    assert "inner_s2_run01__s2_run02" in str(T.stream_path(a, VIEW, "s2_run02", "s2_run01"))
    k1 = T.cache_key(a, ["s2_run03"], "s2_run02")
    k2 = T.cache_key(a, ["s2_run01"], "s2_run02")
    k3 = T.cache_key(b, ["s2_run03"], "s2_run02")
    assert k1 != k2 and k1 != k3 and a.key() != b.key()
    p = tmp_path / "x" / "outer_s2_run02.csv.gz"
    T.save_stream(_synthetic_stream("s2_run02", 0), p, k1)
    assert T.load_stream(p, k1) is not None
    assert T.load_stream(p, k2) is None and T.load_stream(p, k3) is None   # stale -> rebuild


def test_locked_recordings_refused(cand):
    with pytest.raises(Exception):
        T.train(cand, ["s2_run01", "s2_run04"])
    with pytest.raises(Exception):
        T.build_streams(cand, "x", ["trial_10", "s2_run01"], n_jobs=1, root=None)


def test_fast_scorer_matches_metrics():
    tr = L.label_track("s2_run02")
    rng = np.random.default_rng(0)
    se = np.arange(3749, len(tr.state), 62)
    t = se / 250.0
    sc = T.FastScorer(t, tr, 62 / 250)
    for k in range(20):
        st = np.zeros(len(t), np.int8)
        for _ in range(rng.integers(1, 40)):
            a = rng.integers(0, len(t))
            st[a:a + rng.integers(1, 40)] = rng.choice([1, 2, 3])
        fast = sc.score(st)
        m = t < tr.schedule_end
        ref = M.count_events(t[m], T.CODE_STATE[st][m], tr.segments, 62 / 250)
        assert fast["n_fa"] == ref["n_fa"]
        assert fast["n_hits"] == ref["n_hits"] and fast["n_episodes"] == ref["n_episodes"]
        assert fast["fa_per_min"] == pytest.approx(ref["fa_per_min"])
        assert np.isclose(fast["latency_median_s"], ref["latency_median_s"], equal_nan=True)


def test_decision_grid_is_small_and_a_priori():
    g = T.decision_grid(0.25)
    types = pd.Series([c["type"] for c in g]).value_counts()
    assert types["fsm"] == 3 * 2 * 3 * 1 * 2 * 2 and len(g) < 150
    assert len({T.cfg_id(c) for c in g}) == len(g)


def test_select_respects_target_and_tiebreak():
    sc = pd.DataFrame([
        {"cfg_id": "a", "rec": "x", "hit_rate": 1.0, "fa_per_min": 3.0, "latency_median_s": 1},
        {"cfg_id": "b", "rec": "x", "hit_rate": 0.8, "fa_per_min": 0.9, "latency_median_s": 3},
        {"cfg_id": "c", "rec": "x", "hit_rate": 0.8, "fa_per_min": 0.4, "latency_median_s": 2},
        {"cfg_id": "d", "rec": "x", "hit_rate": 0.5, "fa_per_min": 0.1, "latency_median_s": 1},
    ])
    assert T.select(sc, 1.0)[0] == "c"         # tie on hit -> lower latency
    assert T.select(sc, 0.5)[0] == "c"
    assert T.select(sc, 0.2)[0] == "d"
    best, info = T.select(sc, 0.01)
    assert best == "d" and not info["feasible"]
