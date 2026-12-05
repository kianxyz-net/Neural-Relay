"""Phase 6/7 online pipeline tests (Subagent E)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bci import io, epochs as E
from bci.online import decision as D
from bci.online import metrics as M
from bci.online.decoder import Decoder
from bci.online.gridder import StreamingGridder, LOOKAHEAD_ROWS
from bci.online.sources import ArraySource, CsvReplaySource


# ------------------------------------------------------------------------------ helpers
def _run_gridder(ts, v, chunk, seed=0):
    src = ArraySource(ts, v, chunk=chunk, seed=seed)
    G = StreamingGridder()
    outs = []
    while (r := src.read()) is not None:
        outs.append(G.push(*r))
    outs.append(G.finalize())
    x = np.concatenate([o[0] for o in outs], axis=1)
    valid = np.concatenate([o[1] for o in outs])
    interp = np.concatenate([o[2] for o in outs])
    glitch = np.concatenate([o[3] for o in outs])
    starts = [o[4] for o in outs if o[0].shape[1]]
    assert starts == sorted(starts)
    return x, valid, interp, glitch


def _io_reference(ts, v):
    g = io.detect_glitch_rows(v)
    sp = io.detect_channel_spikes(v, g)
    x, valid, interp, info, gg = io.reconstruct(ts, v, g, spikes=sp)
    return x, valid, interp, gg, info


def _check_equal(ts, v, chunk, seed=0):
    x, valid, interp, gg, info = _io_reference(ts, v)
    xs, vs, its, gs = _run_gridder(ts, v, chunk, seed)
    assert xs.shape == x.shape
    np.testing.assert_allclose(xs, x, rtol=0, atol=1e-9)
    assert np.array_equal(vs, valid)
    assert np.array_equal(its, interp)
    assert np.array_equal(gs, gg)
    return info


# ------------------------------------------------------------------------------ gridder
@pytest.mark.parametrize("rec,chunks", [
    ("trial_2", ["realistic", 1, 250]),
    ("trial_3", ["realistic", 3]),
    ("long_4", ["realistic", 37]),
    ("s2_run03", ["realistic", 7]),
    ("trial_5", ["realistic"]),
])
def test_gridder_equals_io_on_real_recordings(rec, chunks):
    ts, v = io.read_raw_csv(io.raw_path(rec))
    for i, c in enumerate(chunks):
        _check_equal(ts, v, c, seed=i)


def test_gridder_timestamp_batches():
    src = CsvReplaySource("trial_2", chunk="timestamp", batch_s=0.05)
    ts, v = io.read_raw_csv(io.raw_path("trial_2"))
    x, valid, interp, gg, _ = _io_reference(ts, v)
    G = StreamingGridder()
    outs = []
    while (r := src.read()) is not None:
        outs.append(G.push(*r))
    outs.append(G.finalize())
    np.testing.assert_allclose(np.concatenate([o[0] for o in outs], 1), x, atol=1e-9, rtol=0)
    assert np.array_equal(np.concatenate([o[3] for o in outs]), gg)


def test_gridder_synthetic_edge_cases():
    rng = np.random.default_rng(1)
    m = 400
    ts = 1000.0 + np.cumsum(np.full(m, 0.004) + rng.uniform(-0.0015, 0.0015, m))
    ts[150:] += 0.004 * 6                      # 6 dropped conversions (> MAX_INTERP -> invalid)
    ts[250:] += 0.004 * 2                      # 2 dropped (valid interpolation)
    v = rng.normal(0, 20, (m, 8)) + 5000
    v[0, :] = 2e6                              # glitch on the very first row
    v[1, 3] = 2e6
    v[100, [1, 2]] += 5000                     # channel-shift style glitch
    v[-1, :] = 3e6                             # glitch on the last row (trailing hold)
    v[-2, 0] = -2e6
    for c in ("realistic", 1, 3, 1000):
        _check_equal(ts, v, c)
    _, valid, interp, _ = _run_gridder(ts, v, "realistic")
    assert (~valid).sum() >= 6 and interp.sum() >= 8


def test_gridder_single_channel_spikes():
    rng = np.random.default_rng(2)
    m = 300
    ts = 1000.0 + np.arange(m) * 0.004 + rng.uniform(-0.001, 0.001, m)
    ts[120:] += 0.004 * 2                      # a short gap right before a spike
    v = rng.normal(0, 20, (m, 8)) - 3000
    v[50, 7] += 9000                           # C3 spike (one channel, > SPIKE_UV)
    v[51, 7] -= 8000                           # consecutive spikes on the same channel
    v[121, 2] += 7000                          # spike just after a gap
    v[200, 4] += 7000                          # two channels spiking on different rows
    v[201, 1] -= 7000
    v[-2, 7] += 9000                           # spike on the 2nd-last row (edge padding at end;
    #                                           a last-row spike is undetectable in io too)
    v[2, 0] += 9000                            # spike near the start (edge padding)
    g = io.detect_glitch_rows(v)
    sp = io.detect_channel_spikes(v, g)
    assert not g.any() and sp.sum() == 7
    for c in ("realistic", 1, 2, 5, 1000):
        info = _check_equal(ts, v, c)
    assert info["channel_spikes"] == 7
    x, valid, interp, gl = _run_gridder(ts, v, 1)
    k = io.grid_indices(ts)
    assert gl[k[[50, 51, 121, 200, 201, m - 2, 2]]].all() and gl.sum() == 7
    assert not interp[k[50]]                   # row present; only channel 7 repaired
    assert x[0, k[50]] == v[50, 0] and x[7, k[50]] != v[50, 7]


def test_real_recordings_contain_spikes():
    for rec, n_min in (("trial_3", 2), ("trial_2", 1)):
        ts, v = io.read_raw_csv(io.raw_path(rec))
        assert io.detect_channel_spikes(v, io.detect_glitch_rows(v)).sum() >= n_min


def test_gridder_lookahead_is_two_rows():
    ts, v = io.read_raw_csv(io.raw_path("s2_run03"))
    k = io.grid_indices(ts[:500])
    assert not io.detect_glitch_rows(v[:500]).any()
    G = StreamingGridder()
    n_out = 0
    for i in range(500):
        n_out += G.push(v[i:i + 1].T, ts[i:i + 1])[0].shape[1]
        if i >= 4:   # after row i, the grid is complete up to row i-2's index
            assert n_out == k[i - LOOKAHEAD_ROWS] + 1


# ------------------------------------------------------------------------------ decoder
def _fit_model(prep, rec="trial_3", win_s=2.0):
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    X, m = E.make_windows(rec, prep, win_s, 0.5)
    return make_pipeline(Covariances("oas"), TangentSpace(),
                         LogisticRegression(max_iter=1000)).fit(X, m["label"])


def _decode(dec, src):
    outs = []
    while (r := src.read()) is not None:
        outs += dec.push(*r)
    return outs + dec.finalize()


@pytest.mark.parametrize("prep", [
    E.PrepConfig(reference="car"),
    E.PrepConfig(bands=((8, 13), (13, 20), (20, 30)), channels=("FC3", "C3", "Cz", "C4"),
                 reference="car"),
    E.PrepConfig(reference="lap_c3", channels=("FC3", "CP3", "Cz", "C5", "C3", "C4")),
])
def test_decoder_matches_offline_windows(prep):
    win_s, step_s = 2.0, 0.25
    mdl = _fit_model(prep, win_s=win_s)
    Xc, mc = E.make_windows("trial_2", prep, win_s, step_s, mode="continuous")
    ref = dict(zip(mc["sample_end"].to_numpy(), mdl.predict_proba(Xc)[:, 1]))
    dec = Decoder(mdl, prep, win_s, step_s)
    outs = _decode(dec, CsvReplaySource("trial_2", chunk="realistic", seed=3))
    se = np.array([o.sample_end for o in outs])
    p = np.array([o.p_raw for o in outs])
    win, step, warm = 500, 62, 1250
    # schedule: every offline continuous end whose window starts after warm-up
    expected = [e for e in mc["sample_end"] if e - win + 1 >= warm]
    assert list(se) == expected
    assert se[0] - win + 1 >= warm and (se[0] - (win - 1)) % step == 0
    assert np.max(np.abs(p - np.array([ref[e] for e in se]))) < 1e-9
    assert all(np.isclose(o.t, o.sample_end / io.FS) for o in outs)
    assert all(o.latency_ms > 0 for o in outs)


def test_decoder_causality():
    """Outputs with t_end <= t_cut are all emitted once the row at t_cut plus the gridder
    lookahead has been pushed, and are unaffected by arbitrary changes to later rows."""
    prep = E.PrepConfig()
    mdl = _fit_model(prep)
    ts, v = io.read_raw_csv(io.raw_path("trial_2"))
    ts, v = ts[:12000], v[:12000]
    k = io.grid_indices(ts)
    cut_row = 9000
    t_cut = k[cut_row] / io.FS
    upto = cut_row + 1 + LOOKAHEAD_ROWS

    def run(vv):
        dec = Decoder(mdl, prep, 2.0, 0.25, decision={"type": "ema"})
        early = []
        src = ArraySource(ts[:upto], vv[:upto], chunk="realistic", seed=5)
        while (r := src.read()) is not None:
            early += dec.push(*r)
        late = dec.push(vv[upto:].T, ts[upto:]) + dec.finalize()
        return early, late

    e1, l1 = run(v)
    v2 = v.copy()
    rng = np.random.default_rng(0)
    v2[upto:] = rng.normal(0, 5e4, v2[upto:].shape) + 3e6 * (rng.random((len(v2) - upto, 1)) < .01)
    e2, l2 = run(v2)
    before = [o for o in e1 + l1 if o.t <= t_cut]
    assert len(before) > 10
    assert all(o.t <= t_cut for o in before) and len([o for o in e1 if o.t <= t_cut]) == len(before)
    for a, b in zip(e1, e2):
        assert a.sample_end == b.sample_end and a.p_raw == b.p_raw and a.state == b.state \
            and a.p_smooth == pytest.approx(b.p_smooth, nan_ok=True)
    assert len(e1) == len(e2)
    assert any(a.p_raw != b.p_raw for a, b in zip(l1, l2))   # sanity: perturbation matters


def test_sources_expose_no_labels():
    src = CsvReplaySource("trial_2")
    r = src.read()
    assert isinstance(r, tuple) and len(r) == 2 and r[0].shape[0] == 8
    assert not any("label" in a or "track" in a for a in vars(src))


def test_locked_recordings_refused():
    from bci.online import replay as R
    for rec in ("trial_10", "long_6", "s2_run04"):
        with pytest.raises(PermissionError):
            R.guard(rec)
    R.guard("trial_10", final_test=True)


# ------------------------------------------------------------------------------ decision
def _feed(layer, ps, oks=None, step=0.25):
    oks = oks if oks is not None else [True] * len(ps)
    return [layer.update(p, ok, i * step)[1] for i, (p, ok) in enumerate(zip(ps, oks))]


def test_fsm_dwell_and_hysteresis():
    fsm = D.HysteresisFSM({"alpha": 1.0, "on": 0.6, "off": 0.4, "dwell_n": 3, "off_dwell_n": 1,
                           "min_on_s": 0.0, "refractory_s": 0.0})
    st = _feed(fsm, [0.7, 0.7, 0.3, 0.7, 0.7, 0.7, 0.5, 0.5, 0.45, 0.3, 0.2])
    assert st[:3] == ["CANDIDATE", "CANDIDATE", "REST"]         # broken evidence resets
    assert st[3:6] == ["CANDIDATE", "CANDIDATE", "GRIP"]        # 3 consecutive -> GRIP
    assert st[6:9] == ["GRIP"] * 3                              # between off and on: hold
    assert st[9] == "REST"


def test_fsm_min_on_and_refractory():
    fsm = D.HysteresisFSM({"alpha": 1.0, "on": 0.6, "off": 0.4, "dwell_n": 1, "off_dwell_n": 1,
                           "min_on_s": 1.0, "refractory_s": 1.0})
    st = _feed(fsm, [0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9])
    assert st[0] == "GRIP"
    assert st[1:4] == ["GRIP"] * 3                 # min_on 1 s = 4 ticks of 0.25 s
    assert st[4] == "REST"                         # t=1.0: released, refractory until 2.0
    assert st[6:8] == ["REST", "REST"]             # t=1.5, 1.75 refractory blocks activation
    assert st[8] == "GRIP"                         # t=2.0


def test_fsm_uncertain_on_bad_quality():
    fsm = D.HysteresisFSM({"alpha": 1.0, "dwell_n": 1, "min_on_s": 0, "refractory_s": 0})
    st = _feed(fsm, [0.9, 0.9, 0.9, 0.9], [True, False, False, True])
    assert st == ["GRIP", "UNCERTAIN", "UNCERTAIN", "GRIP"]
    hold = D.HysteresisFSM({"alpha": 1.0, "dwell_n": 1, "bad_quality": "hold"})
    assert _feed(hold, [0.9, 0.1, 0.9], [True, False, True])[1] == "GRIP"


def test_simple_layers():
    assert _feed(D.build({"type": "threshold", "params": {"on": 0.5}}), [0.4, 0.6]) == \
        ["REST", "GRIP"]
    ma = D.build({"type": "ma", "params": {"n": 2, "on": 0.6}})
    assert _feed(ma, [1.0, 0.0, 1.0, 1.0]) == ["GRIP", "REST", "REST", "GRIP"]
    vote = D.build({"type": "vote", "params": {"n": 3}})
    assert _feed(vote, [0.9, 0.1, 0.9, 0.1, 0.1]) == ["GRIP", "REST", "GRIP", "REST", "REST"]
    med = D.build({"type": "median", "params": {"n": 3, "on": 0.5}})
    assert _feed(med, [0.9, 0.0, 0.9, 0.0, 0.0])[-1] == "REST"
    ema = D.build({"type": "ema", "params": {"alpha": 0.5, "on": 0.6}})
    assert _feed(ema, [1, 0, 0, 0])[0] == "GRIP" and _feed(ema, [0])[0] == "REST"


def test_hmm_and_cusum_accumulate_evidence():
    hmm = D.build({"type": "hmm", "params": {"on": 0.8, "off": 0.5}})
    st = _feed(hmm, [0.7] * 10 + [0.2] * 10)
    assert st[0] == "REST" and "GRIP" in st[:10] and st[-1] == "REST"
    cus = D.build({"type": "cusum", "params": {"drift": 0.0, "drift_off": 0.0, "h": 2.0, "h_off": 2.0}})
    st = _feed(cus, [0.75] * 3 + [0.25] * 3)   # logit ~ ±1.1
    assert st == ["REST", "GRIP", "GRIP", "GRIP", "REST", "REST"]
    for name in D.LAYERS:
        assert D.build({"type": name}).update(0.5, True, 0.0)[1] in D.STATES


# ------------------------------------------------------------------------------ metrics
def _segments():
    # baseline 0-20, MI 20-30, rest 30-44, MI 44-54, rest 54-70
    return pd.DataFrame({"onset": [0, 20, 30, 44, 54], "offset": [20, 30, 44, 54, 70],
                         "label": [0, 1, 0, 1, 0],
                         "kind": ["baseline", "mi", "rest", "mi", "rest"],
                         "trial": [0, 1, 1, 2, 2]})


def _states(spans, t):
    s = np.array(["REST"] * len(t), dtype=object)
    for a, b, st in spans:
        s[(t >= a) & (t < b)] = st
    return s


T = np.arange(0, 70, 0.25)


def test_metrics_long_false_segment_counts_once():
    st = _states([(5, 15, "GRIP"), (22, 31, "GRIP"), (46, 55, "GRIP")], T)
    r = M.count_events(T, st, _segments(), 0.25)
    assert r["n_fa"] == 1 and r["_fa"][0]["duration"] == pytest.approx(10.0)
    assert r["n_hits"] == 2 and r["hit_rate"] == 1.0
    assert r["latency_median_s"] == pytest.approx(2.0)
    assert r["deact_latency_median_s"] == pytest.approx(1.0)


def test_metrics_grace_and_late_hit():
    # onset 1 s after rest cue (inside grace) -> not FA, counts as a (late) hit for episode 1
    st = _states([(31, 33, "GRIP"), (47, 49, "GRIP"), (56.5, 57, "GRIP")], T)
    r = M.count_events(T, st, _segments(), 0.25, grace_s=2.0)
    assert r["n_fa"] == 1                          # 56.5 is outside the 54-56 grace
    assert r["n_hits"] == 2
    assert sorted(r["_episodes"]["latency"]) == pytest.approx([3.0, 11.0])
    # rest minutes exclude grace: (20 + 14 + 16 - 2*2) s
    assert r["rest_minutes"] == pytest.approx(46 / 60)
    assert r["fa_per_min"] == pytest.approx(1 / (46 / 60))


def test_metrics_miss_flicker_and_active_at_cue():
    st = _states([(18, 25, "GRIP"),                # FA in baseline, active at cue 1
                  (60, 60.25, "GRIP"), (61, 61.25, "GRIP")], T)   # two separate FAs
    r = M.count_events(T, st, _segments(), 0.25)
    assert r["n_fa"] == 3
    assert r["n_hits"] == 0 and r["n_missed"] == 2 and r["n_active_at_cue"] == 1
    st = _states([(20, 30, "UNCERTAIN")], T)
    assert M.count_events(T, st, _segments(), 0.25)["n_fa"] == 0


def test_evaluate_continuous_metrics():
    from bci import labels as L
    n = 70 * 250
    t = np.arange(0, n, 62) / io.FS
    seg = _segments().copy()
    state = np.full(n, L.REST, np.int8)
    instr = np.zeros(n, np.int8)
    for _, s in seg.iterrows():
        a, b = int(s.onset * 250), int(s.offset * 250)
        if s.label == 1:
            instr[a:b] = 1; state[a:b] = L.MI; state[a:a + 250] = L.TRANS_IN
    tr = L.LabelTrack("syn", seg, state, instr, 0.0, 1.0, 2.0, 70.0)
    st = _states([(21, 30, "GRIP"), (45, 54, "GRIP")], t)
    st[(t >= 60) & (t < 62)] = "UNCERTAIN"
    out = pd.DataFrame({"t": t, "sample_end": (t * 250).round().astype(int), "state": st,
                        "p_raw": (st == "GRIP").astype(float), "p_smooth": 0.0,
                        "quality_ok": st != "UNCERTAIN", "latency_ms": 0.5})
    r = M.evaluate(out, tr, 62 / 250)
    assert r["n_hits"] == 2 and r["n_fa"] == 0
    assert r["fp_rate_windows_rest"] == 0.0
    assert r["acc_sustained"] == 1.0 and r["acc_all"] < 1.0
    assert r["pct_uncertain"] == pytest.approx(100 * (st == "UNCERTAIN").mean())
    assert r["compute_ms_p95"] == pytest.approx(0.5)


# ------------------------------------------------------------------------------ live path (Phase 8)
# Localhost only: the fake pieeg-server replays a DEV recording; no real device is contacted.
def _live_rows(rec="trial_2", n=15000):
    ts, v = io.read_raw_csv(io.raw_path(rec))
    return ts[:n], v[:n]


def test_fake_server_livesource_equals_csv_replay():
    from bci.online.fake_server import FakePieegServer
    from bci.online.sources import LiveSource
    prep = E.PrepConfig(channels=("FC4", "FC3", "CP3", "FCz", "C4", "Cz", "C3"), band=(8, 20))
    mdl = _fit_model(prep)
    ts, v = _live_rows()
    ref = _decode(Decoder(mdl, prep, 2.0, 0.25), ArraySource(ts, v, chunk="realistic", seed=4))
    with FakePieegServer(ts=ts, values=v, speed=0) as srv:
        src = LiveSource(srv.url, stop_on_end=True, timeout=0.5)
        live = _decode(Decoder(mdl, prep, 2.0, 0.25), src)
        assert src.status["received"] == len(ts) and src.status["refused"] is None
    assert len(live) == len(ref) > 100
    for a, b in zip(live, ref):
        assert a.sample_end == b.sample_end and a.p_raw == b.p_raw and a.state == b.state
        assert a.quality == b.quality


def test_livesource_refuses_filtered_stream():
    from bci.online.fake_server import FakePieegServer
    from bci.online.sources import LiveSource
    ts, v = _live_rows(n=2000)
    with FakePieegServer(ts=ts, values=v, speed=0, filter_on=True) as srv:
        src = LiveSource(srv.url, stop_on_end=True, timeout=0.5)
        n = 0
        while (r := src.read()) is not None:
            n += r[1].size
    assert n == 0 and src.status["refused"] and src.status["dropped_non_raw"] == 2000
    # non-LSB values (server-side processing, unannounced) are refused as well
    with FakePieegServer(ts=ts, values=v + 0.123, speed=0) as srv:
        src = LiveSource(srv.url, stop_on_end=True, timeout=0.5)
        n = 0
        while (r := src.read()) is not None:
            n += r[1].size
    assert n < 60 and src.status["refused"]


def test_reconnect_restarts_decoder_without_crash(tmp_path):
    import json as _json
    from bci.online.fake_server import FakePieegServer
    from bci.online.sources import LiveSource
    from bci.online.monitor.runner import Bundle, DecoderRunner
    from bci.online.monitor.app import clean
    from bci.online.replay import save_model
    from dataclasses import asdict
    prep = E.PrepConfig(channels=("FC4", "FC3", "CP3", "FCz", "C4", "Cz", "C3"), band=(8, 20))
    mdl = _fit_model(prep)
    save_model(mdl, {"prep": asdict(prep), "win_s": 2.0, "step_s": 0.25,
                     "decision": {"type": "fsm", "params": {}}}, tmp_path / "m.joblib")
    ts, v = _live_rows(n=9000)
    with FakePieegServer(ts=ts, values=v, speed=0, disconnect_after=4500) as srv:
        src = LiveSource(srv.url, stop_on_end=True, timeout=0.2)
        run = DecoderRunner(src, Bundle(tmp_path / "m.joblib"), tmp_path / "sess").start()
        run._thread.join(timeout=60)
        snap = run.snapshot()
        run.stop()
    assert run.error is None and run.ended
    assert src.status["disconnects"] == 1 and run.n_decoders == 2
    _json.dumps(clean(snap), allow_nan=False)                    # browser-safe JSON
    lines = (tmp_path / "sess" / "predictions.jsonl").read_text().splitlines()
    sess = {_json.loads(l)["decoder_session"] for l in lines}
    assert sess == {1, 2}


def test_export_round_trip(tmp_path):
    import importlib.util
    import joblib
    import json as _json
    from bci.online import tuning as T
    spec = importlib.util.spec_from_file_location("export", io.ROOT / "scripts" / "25_export_model.py")
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    train = ["long_4", "s2_run01", "s2_run02", "s2_run03"]
    p = ex.export("csp_8-20", train, out_dir=tmp_path, n_jobs=2)
    side = _json.loads(p.with_suffix(".json").read_text())
    assert side["trained_on"] == sorted(train) and side["decision"]["type"] in D.LAYERS
    assert side["splits"]["sha256"] and side["code_hash"]
    assert side["decision_selection"]["target_fa_per_min"] == 1.0
    m = joblib.load(p)
    cand = T.load_candidates()["csp_8-20"]
    X, _ = T._windows(cand, "s2_run02")
    np.testing.assert_array_equal(m.predict_proba(X), T.train(cand, train).predict_proba(X))
    with pytest.raises(Exception):
        ex.export("csp_8-20", train + ["s2_run04"], out_dir=tmp_path)


def test_onset_exactly_at_grace_end_is_fa_not_hit():
    """Reviewer F boundary case: an onset exactly at rest_cue + grace must count once (as FA)."""
    import pandas as pd
    from bci.online import metrics as Mx
    seg = pd.DataFrame({"onset": [0.0, 10.0, 20.0], "offset": [10.0, 20.0, 40.0],
                        "label": [0, 1, 0], "kind": ["baseline", "mi", "rest"], "trial": [0, 1, 1]})
    step = 0.25
    t = np.arange(0, 40, step)
    state = np.array(["REST"] * len(t), dtype=object)
    state[(t >= 22.0) & (t < 25.0)] = "GRIP"          # onset exactly at rest cue (20) + grace (2)
    out = Mx.count_events(t, state, seg, step, grace_s=2.0)
    n_fa = out["n_fa"] if isinstance(out, dict) else out[0]["n_fa"]
    ep = out["episodes"] if isinstance(out, dict) and "episodes" in out else None
    assert n_fa == 1
    if ep is not None:
        assert not bool(ep["hit"].iloc[0])
