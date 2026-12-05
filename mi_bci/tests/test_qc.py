"""Unit tests for bci.qc on synthetic data (subagent B)."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest
from scipy import signal

from bci import io, qc

FS = io.FS


def _band_noise(rng, n, lo=1.0, hi=40.0, n_ch=1):
    sos = signal.butter(4, [lo, hi], btype="bandpass", fs=FS, output="sos")
    return signal.sosfiltfilt(sos, rng.standard_normal((n_ch, n)), axis=1)


def _synthetic(seed=0, dur_s=60.0):
    """8 EEG-like channels: strong common source + private noise + common 60 Hz + DC offsets."""
    rng = np.random.default_rng(seed)
    n = int(dur_s * FS)
    t = np.arange(n) / FS
    common = _band_noise(rng, n)[0]
    common *= 20.0 / common.std()
    priv = _band_noise(rng, n, n_ch=8)
    priv *= 8.0 / priv.std(axis=1, keepdims=True)
    x = common[None] + priv + 30.0 * np.sin(2 * np.pi * 60.0 * t)[None]
    x += rng.uniform(-2e4, 2e4, size=(8, 1))
    return x, rng


def _rec(x, rec_id="synthetic"):
    n = x.shape[1]
    return io.Recording(rec_id, x, np.arange(n) / FS, 0.0, np.ones(n, bool), np.zeros(n, bool),
                        {"block": "X"}, {})


def _verdicts(x):
    return qc.channel_verdicts(qc.channel_metrics(_rec(x))).set_index("ch_name")


def test_clean_recording_all_good():
    x, _ = _synthetic()
    v = _verdicts(x)
    assert (v.verdict == "good").all(), v[["verdict", "reasons"]]


def test_flat_channel_is_bad():
    x, rng = _synthetic(1)
    x[2] = 1234.0 + 0.1 * rng.standard_normal(x.shape[1])   # CP3 disconnected/flat
    v = _verdicts(x)
    assert v.at["CP3", "verdict"] == "bad"
    assert "flat" in v.at["CP3", "reasons"]
    assert (v.drop("CP3").verdict != "bad").all()


def test_railed_channel_is_bad():
    x, _ = _synthetic(2)
    x[1] += 187000.0                                         # FC3 floating near the rail
    v = _verdicts(x)
    assert v.at["FC3", "verdict"] == "bad"
    assert "near rail" in v.at["FC3", "reasons"]


def test_noisy_channel_is_bad():
    x, rng = _synthetic(3)
    x[6] += 300.0 * rng.standard_normal(x.shape[1])          # C5: large broadband noise
    v = _verdicts(x)
    assert v.at["C5", "verdict"] == "bad"
    r = v.at["C5", "reasons"]
    assert "amplitude" in r and "30-45Hz" in r
    assert (v.drop("C5").verdict == "good").all()


def test_bridged_pair_flagged():
    x, rng = _synthetic(4)
    # C3 and C5 share a private source that the other channels do not see (bridge / shared
    # contact); both are then coupled to each other much more than to the rest.
    shared = _band_noise(rng, x.shape[1])[0]
    shared *= 60.0 / shared.std()
    x[6] += shared
    x[7] += shared
    v = _verdicts(x)
    for ch, partner in (("C5", "C3"), ("C3", "C5")):
        assert v.at[ch, "verdict"] in ("suspicious", "bad")
        assert f"isolated pair with {partner}" in v.at[ch, "reasons"]


def test_electrical_bridge_flagged():
    x, rng = _synthetic(5)
    x[5] = x[3] + 0.5 * rng.standard_normal(x.shape[1])     # Cz ~ FCz (gel bridge)
    v = _verdicts(x)
    assert "isolated pair" in v.at["Cz", "reasons"]
    assert "isolated pair" in v.at["FCz", "reasons"]


def test_despike_removes_short_spikes():
    x, _ = _synthetic(6, dur_s=10)
    x0 = x.copy()
    x[7, 1000:1003] -= 280000.0
    y, m = qc.despike(x)
    assert m[7, 1000:1003].all() and m[:7].sum() == 0
    assert np.abs(y[7, 990:1010] - x0[7, 990:1010]).max() < 200
    v = _verdicts(x)
    assert v.at["C3", "verdict"] == "suspicious" and "spikes" in v.at["C3", "reasons"]


def test_good_channels_strict(tmp_path):
    cq = {"r1": {c: {"verdict": "good", "reasons": []} for c in io.CH_NAMES}}
    cq["r1"]["C5"] = {"verdict": "bad", "reasons": ["x"]}
    cq["r1"]["C3"] = {"verdict": "suspicious",
                      "reasons": ["isolated pair with C5 (r=0.88): bridge/shared contact"]}
    assert qc.good_channels("r1", cq=cq) == [0, 1, 2, 3, 4, 5, 7]
    assert qc.good_channels("r1", cq=cq, strict=True) == [0, 1, 2, 3, 4, 5]


# ---------------------------------------------------------------------------------- windows
def _windows(rng, n_win, scale=10.0):
    return _band_noise(rng, n_win * 500, lo=8, hi=30, n_ch=8).reshape(8, n_win, 500) \
        .transpose(1, 0, 2) * scale / 0.3


def test_window_features_shapes():
    rng = np.random.default_rng(0)
    X = _windows(rng, 5)
    F = qc.window_features(X, valid=np.ones((5, 500), bool))
    for k in ("maxabs", "p2p", "hf_pow", "kurtosis"):
        assert F[k].shape == (5, 8)
    assert F["invalid_frac"].shape == (5,)
    F1 = qc.window_features(X[0])
    assert F1["p2p"].shape == (1, 8)


def test_rejector_separates_clean_and_artifact():
    rng = np.random.default_rng(1)
    X_rest = _windows(rng, 300)
    rj = qc.ArtifactRejector(k=5.0, abs_p2p_uv=1e9).fit(X_rest)
    X_clean = _windows(rng, 200)
    X_art = _windows(rng, 200)
    X_art[:, 3, 200:260] += 400.0 * np.hanning(60)                 # blink-like bump
    X_emg = _windows(rng, 200)
    X_emg[:, 0] += 40.0 * rng.standard_normal((200, 500))         # broadband / EMG
    assert rj.predict(X_clean).mean() < 0.05
    assert rj.predict(X_art).mean() > 0.95
    assert rj.predict(X_emg).mean() > 0.95
    # monitoring only channels without the artifact -> not rejected
    assert rj.predict(X_emg, channels=[1, 2, 3, 4, 5, 6, 7]).mean() < 0.05


def test_rejector_absolute_fallback_and_invalid_without_fit():
    rng = np.random.default_rng(2)
    X = _windows(rng, 10)
    rj = qc.ArtifactRejector(abs_p2p_uv=150.0)
    assert not rj.predict(X).any()
    X[0, 2, 100] += 500.0
    valid = np.ones((10, 500), bool)
    valid[1, :100] = False
    r = rj.predict(X, valid=valid)
    assert r[0] and r[1] and not r[2:].any()


def test_rejector_fit_uses_rest_thresholds_only():
    rng = np.random.default_rng(3)
    small = qc.ArtifactRejector(abs_p2p_uv=1e9).fit(_windows(rng, 200, scale=5))
    large = qc.ArtifactRejector(abs_p2p_uv=1e9).fit(_windows(rng, 200, scale=20))
    X = _windows(rng, 100, scale=12)
    assert small.predict(X).mean() > 0.9 and large.predict(X).mean() < 0.05


def test_rejector_is_fast():
    rng = np.random.default_rng(4)
    rj = qc.ArtifactRejector().fit(_windows(rng, 100))
    x1 = _windows(rng, 1)
    for _ in range(10):
        rj.predict(x1)
    t0 = time.perf_counter()
    for _ in range(200):
        rj.predict(x1)
    assert (time.perf_counter() - t0) / 200 < 1e-3


def test_rejection_table():
    meta = pd.DataFrame({"rec_id": ["a"] * 4 + ["b"] * 4, "block": ["A"] * 4 + ["D"] * 4,
                         "label": [0, 0, 1, 1, 0, 1, 1, 1]})
    rej = np.array([1, 0, 1, 1, 0, 0, 0, 1], bool)
    t = qc.rejection_table(meta, rej)
    row = t[(t.level == "recording") & (t.key == "a") & (t.label == 1)].iloc[0]
    assert row.n == 2 and row.n_reject == 2 and row.pct_reject == 100.0
    allr = t[(t.level == "all") & (t.label == "any")].iloc[0]
    assert allr.n == 8 and allr.n_reject == 4
    blk = t[(t.level == "block") & (t.key == "D") & (t.label == 1)].iloc[0]
    assert blk.n == 3 and blk.n_reject == 1


def test_thresholds_in_yaml_match_module():
    cq = qc.load_channel_quality()
    if cq is None:
        pytest.skip("config/channel_quality.yaml not generated yet")
    assert cq["thresholds"] == pytest.approx({k: float(v) for k, v in qc.THRESHOLDS.items()})
    for key in ("recommended_global_excluded", "recommended_by_block"):
        assert key in cq
