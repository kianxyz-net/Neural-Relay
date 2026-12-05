"""Channel- and window-level quality control (subagent B). Label-free unless stated otherwise.

Two layers:

1. **Channel QC** (offline, per recording): ``channel_metrics(rec)`` computes label-free metrics per
   channel; ``channel_verdicts(metrics)`` applies the FIXED rules below and returns
   good / suspicious / bad + reasons. The thresholds were set once by inspecting the label-free
   distribution of the metrics over all 18 recordings x 8 channels (robust z = (v - median) /
   (1.4826 * MAD) over all 144 file-channels, see reports/qc_report.md). They were never tuned on
   classification performance or on class labels.

2. **Window QC** (offline and online): ``window_features(X)`` is a cheap per-window feature set;
   ``ArtifactRejector`` learns robust thresholds (median + k*MAD) from TRAINING REST windows only
   and also applies a fixed absolute peak-to-peak fallback. ``rejection_table`` summarises
   rejections per class / block / recording.

All signal values are µV on the 250 Hz grid produced by ``bci.io``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import signal, stats

from . import io
from . import preprocess as P

# ----------------------------------------------------------------------------------------------
# Fixed thresholds (also written to config/channel_quality.yaml by scripts/02_qc.py)
# ----------------------------------------------------------------------------------------------
THRESHOLDS = {
    # metric computation
    "rail_uv": 180000.0,
    "spike_uv": 5000.0,             # single-channel |x - 9-pt median| above this = unmasked glitch            # |x| above this (raw, DC included) = near the ADS1299 rail
    "p2p_win_s": 1.0,               # window for the p2p-exceedance metric
    "p2p_uv": 200.0,                # p2p (1-40 Hz) above this in a 1 s window = artifact window
    "flat_std_uv": 1.0,             # 1 s window with std (0.5 Hz HP) below this = flat
    # verdict rules -- BAD
    "bad_rail_frac": 0.01,          # > 1 % samples near rail
    "bad_flat_frac": 0.05,          # > 5 % flat 1 s windows
    "bad_p2p_frac": 0.30,           # > 30 % of 1 s windows exceed p2p_uv
    "bad_mad_z": 3.5,               # robust z of log10(MAD) > 3.5 (way too large amplitude)
    "bad_hf_z": 3.5,                # robust z of 30-45 Hz log power > 3.5
    "bad_medcorr": 0.20,            # median correlation with others (1-40 Hz) < 0.2 = disconnected
    # verdict rules -- SUSPICIOUS
    "susp_p2p_frac": 0.10,
    "susp_mad_z": 2.0,
    "susp_hf_z": 2.0,
    "susp_line_ratio_db_rel": 6.0,  # 60 Hz peak/neighbour ratio differs > 6 dB from the
                                    # recording's channel median (line noise is common-mode here)
    "susp_medcorr": 0.50,
    "pair_min_corr": 0.60,          # isolated-pair (bridge / shared contact) rule
    "pair_excess": 0.35,            #   max_corr - med_corr > 0.35
    "bridge_ed_ratio": 0.05,        # var(xi - xj) / mean(var xi, var xj) < 0.05 => bridged pair
                                    # (electrical-distance criterion, Tenke & Kayser 2001)
    # exclusion recommendation
    "global_bad_frac": 0.5,         # channel BAD in >= 50 % of all recordings -> exclude globally
    "block_bad_frac": 0.5,          # channel BAD in >= 50 % of a block's recordings -> exclude there
}

# Reference scale for the robust z of the within-recording relative metrics: normal-consistent
# MAD of (metric - recording median) over all 18 recordings x 8 channels = 144 file-channels,
# computed label-free on 2026-11-28 (scripts/02_qc.py re-computes and reports it). Frozen so that
# verdicts are reproducible for a single new recording. Units: log10(µV) and log10(µV²/Hz).
REF_STATS = {
    "log_mad": {"scale": 0.1414},
    "hf_logpow": {"scale": 0.1028},
}

BANDS_QC = {"hp": 0.5, "broad": (1.0, 40.0), "hf": (30.0, 45.0)}


def _hp(x: np.ndarray) -> np.ndarray:
    return P.filter_zerophase(x, P.FilterSpec(band=None, notch_hz=None, highpass_hz=0.5))


def _bp_1_40(x: np.ndarray) -> np.ndarray:
    return P.filter_zerophase(x, P.FilterSpec(band=(1.0, 40.0), notch_hz=60.0, highpass_hz=None))


def _win_view(x: np.ndarray, w: int) -> np.ndarray:
    """(ch, n) -> (ch, n_win, w) non-overlapping."""
    n = (x.shape[1] // w) * w
    return x[:, :n].reshape(x.shape[0], -1, w)


def despike(x: np.ndarray, thr_uv: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Replace short spikes (|x - 9-point running median| > thr, mask dilated by 1 sample) by the
    running median. Spikes can be 1-3 samples wide because ``bci.io`` interpolates across
    neighbouring missing grid points.

    ``bci.io`` masks glitch rows that hit >= 2 channels; this catches the remaining single-channel
    SPI corruptions (seen almost only on C3, the last channel of the frame). Returns
    (clean copy, bool spike mask (ch, n))."""
    from scipy.ndimage import median_filter
    thr = THRESHOLDS["spike_uv"] if thr_uv is None else thr_uv
    from scipy.ndimage import binary_dilation
    med = median_filter(x, size=(1, 9), mode="nearest")
    m = np.abs(x - med) > thr
    if m.any():
        m = binary_dilation(m, structure=np.ones((1, 3), bool))
    y = x.copy()
    y[m] = med[m]
    return y, m


def channel_metrics(rec: io.Recording, skip_s: float = 5.0) -> pd.DataFrame:
    """Label-free per-channel metrics for one recording (offline; zero-phase filters are fine here
    because nothing is deployed from this function). Single-sample spikes are removed first
    (``despike``) and counted in ``n_spikes``; all other metrics use the despiked signal."""
    fs = rec.fs
    s0 = int(skip_s * fs)
    xd, spikes = despike(rec.x)
    raw = xd[:, s0:]
    valid = rec.valid[s0:]
    hp = _hp(xd)[:, s0:]
    bp = _bp_1_40(xd)[:, s0:]
    w = int(THRESHOLDS["p2p_win_s"] * fs)
    vwin = _win_view(valid[None].astype(float), w)[0].min(axis=1) > 0   # fully valid windows
    bpw = _win_view(bp, w)[:, vwin]
    hpw = _win_view(hp, w)[:, vwin]
    p2p = bpw.max(axis=2) - bpw.min(axis=2)
    flat = hpw.std(axis=2) < THRESHOLDS["flat_std_uv"]
    # spectra on raw (DC removed) valid-ish signal; interpolated short gaps are negligible
    f, pxx = signal.welch(raw - raw.mean(axis=1, keepdims=True), fs=fs, nperseg=1024, axis=1,
                          average="median")
    def band(lo, hi):
        return pxx[:, (f >= lo) & (f <= hi)].mean(axis=1)
    line = band(59.5, 60.5)
    neigh = 0.5 * (band(55, 58) + band(62, 65))
    hf = band(30, 45)
    # correlations (1-40 Hz, valid samples)
    xb = bp[:, valid]
    C = np.corrcoef(xb)
    np.fill_diagonal(C, np.nan)
    var = xb.var(axis=1)
    rows = []
    for c in range(io.N_CH):
        others = [j for j in range(io.N_CH) if j != c]
        j = int(np.nanargmax(C[c]))
        ed = np.array([np.var(xb[c] - xb[k]) / (0.5 * (var[c] + var[k]) + 1e-12) for k in others])
        k_ed = others[int(np.argmin(ed))]
        mad = stats.median_abs_deviation(hp[c, valid], scale="normal")
        rows.append({
            "rec_id": rec.rec_id, "ch": c, "ch_name": io.CH_NAMES[c],
            "dc_uv": float(np.median(raw[c])),
            "n_spikes": int(np.sum(np.diff(np.concatenate([[0], spikes[c].astype(int)])) == 1)),
            "mad_uv": float(mad), "log_mad": float(np.log10(mad + 1e-6)),
            "line_ratio_db": float(10 * np.log10(line[c] / neigh[c])),
            "line_uv_rms": float(np.sqrt(pxx[c, (f >= 59.5) & (f <= 60.5)].sum() * (f[1] - f[0]))),
            "flat_frac": float(flat[c].mean()) if flat.shape[1] else 0.0,
            "rail_frac": float((np.abs(raw[c]) > THRESHOLDS["rail_uv"]).mean()),
            "p2p_frac": float((p2p[c] > THRESHOLDS["p2p_uv"]).mean()) if p2p.shape[1] else 0.0,
            "p2p_median_uv": float(np.median(p2p[c])) if p2p.shape[1] else np.nan,
            "med_corr": float(np.nanmedian(C[c])),
            "max_corr": float(C[c, j]), "max_corr_with": io.CH_NAMES[j],
            "min_ed_ratio": float(ed.min()), "min_ed_with": io.CH_NAMES[k_ed],
            "hf_logpow": float(np.log10(hf[c])),
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# Channel verdicts
# ----------------------------------------------------------------------------------------------
def _robust_scale(v: np.ndarray) -> float:
    return float(stats.median_abs_deviation(v, scale="normal"))


def add_relative_metrics(metrics: pd.DataFrame, ref: dict | None = None) -> pd.DataFrame:
    """Within-recording relative metrics + robust z.

    rel_* = value - median over the recording's 8 channels (removes session/block level
    differences, e.g. the lower overall 30-45 Hz power in C/D). z_* = rel_* / scale, where scale is
    the normal-consistent MAD of rel_* over ALL file-channels (``REF_STATS`` if frozen, else
    computed from ``metrics``)."""
    m = metrics.copy()
    ref = ref or REF_STATS
    for col in ("log_mad", "hf_logpow", "line_ratio_db"):
        m["rel_" + col] = m[col] - m.groupby("rec_id")[col].transform("median")
    for col in ("log_mad", "hf_logpow"):
        sc = ref.get(col, {}).get("scale") if ref else None
        sc = sc if sc else _robust_scale(m["rel_" + col].to_numpy())
        m["z_" + col] = m["rel_" + col] / sc
    m["corr_excess"] = m["max_corr"] - m["med_corr"]
    return m


def channel_verdicts(metrics: pd.DataFrame, thr: dict | None = None,
                     ref: dict | None = None) -> pd.DataFrame:
    """Apply the fixed rules to ``channel_metrics`` output (one or many recordings).

    Returns the metrics with added columns ``verdict`` (good|suspicious|bad) and ``reasons``
    (';'-separated). Rules (thresholds in ``THRESHOLDS``):

    BAD if any of
      - rail_frac > bad_rail_frac                      (channel near the ADC rail / floating)
      - flat_frac > bad_flat_frac                      (flat / disconnected)
      - p2p_frac  > bad_p2p_frac                       (persistent large-amplitude activity)
      - z_log_mad > bad_mad_z                          (amplitude far above the other channels)
      - z_hf_logpow > bad_hf_z                         (30-45 Hz noise far above the others)
      - med_corr  < bad_medcorr                        (no shared EEG / common mode)
    SUSPICIOUS if any of
      - p2p_frac > susp_p2p_frac, z_log_mad > susp_mad_z, z_hf_logpow > susp_hf_z
      - |rel_line_ratio_db| > susp_line_ratio_db_rel   (60 Hz peak differs from the other
                                                        channels: masked by broadband noise or
                                                        excess pickup)
      - med_corr < susp_medcorr
      - n_spikes > 0                                   (unmasked single-channel glitches)
      - isolated pair: max_corr > pair_min_corr and max_corr - med_corr > pair_excess
        (the channel is coupled to ONE other channel far more than to the rest: gel bridge or
        shared bad contact), or min_ed_ratio < bridge_ed_ratio (electrical distance);
        the partner gets the same flag; a good channel coupled to a BAD channel this way is
        'suspicious: shares signal with bad X'.
    """
    t = {**THRESHOLDS, **(thr or {})}
    m = add_relative_metrics(metrics, ref)
    verdict, reasons = [], []
    for _, r in m.iterrows():
        bad, sus = [], []
        if r.rail_frac > t["bad_rail_frac"]:
            bad.append(f"near rail {100 * r.rail_frac:.0f}% (DC {r.dc_uv / 1e3:.0f} mV)")
        if r.flat_frac > t["bad_flat_frac"]:
            bad.append(f"flat {100 * r.flat_frac:.0f}% of 1 s windows")
        if r.p2p_frac > t["bad_p2p_frac"]:
            bad.append(f"p2p>{t['p2p_uv']:.0f}uV in {100 * r.p2p_frac:.0f}% windows")
        elif r.p2p_frac > t["susp_p2p_frac"]:
            sus.append(f"p2p>{t['p2p_uv']:.0f}uV in {100 * r.p2p_frac:.0f}% windows")
        if r.z_log_mad > t["bad_mad_z"]:
            bad.append(f"amplitude z={r.z_log_mad:.1f} (MAD {r.mad_uv:.0f}uV)")
        elif r.z_log_mad > t["susp_mad_z"]:
            sus.append(f"amplitude z={r.z_log_mad:.1f}")
        if r.z_hf_logpow > t["bad_hf_z"]:
            bad.append(f"30-45Hz power z={r.z_hf_logpow:.1f}")
        elif r.z_hf_logpow > t["susp_hf_z"]:
            sus.append(f"30-45Hz power z={r.z_hf_logpow:.1f}")
        if r.med_corr < t["bad_medcorr"]:
            bad.append(f"median corr {r.med_corr:.2f}")
        elif r.med_corr < t["susp_medcorr"]:
            sus.append(f"median corr {r.med_corr:.2f}")
        if abs(r.rel_line_ratio_db) > t["susp_line_ratio_db_rel"]:
            sus.append(f"60Hz ratio {r.rel_line_ratio_db:+.0f}dB vs other channels")
        if r.n_spikes > 0:
            sus.append(f"{int(r.n_spikes)} short spikes (unmasked glitches)")
        verdict.append("bad" if bad else ("suspicious" if sus else "good"))
        reasons.append(bad + sus)
    m["verdict"] = verdict
    m["reasons"] = reasons
    # pair rules need the whole recording
    for rec_id, g in m.groupby("rec_id"):
        for i, r in g.iterrows():
            pair = (r.max_corr > t["pair_min_corr"] and r.corr_excess > t["pair_excess"]) or \
                   (r.min_ed_ratio < t["bridge_ed_ratio"])
            if not pair:
                continue
            partner = r.max_corr_with if r.corr_excess > t["pair_excess"] else r.min_ed_with
            j = g.index[g.ch_name == partner][0]
            msg = f"isolated pair with {partner} (r={r.max_corr:.2f}, others {r.med_corr:.2f}):" \
                  f" bridge/shared contact"
            for a, b in ((i, partner), (j, r.ch_name)):
                txt = msg if a == i else (f"isolated pair with {b} (r={r.max_corr:.2f}):"
                                          f" bridge/shared contact")
                if m.at[a, "verdict"] == "good":
                    m.at[a, "verdict"] = "suspicious"
                if not any("isolated pair" in s for s in m.at[a, "reasons"]):
                    m.at[a, "reasons"] = m.at[a, "reasons"] + [txt]
    m["reasons"] = m["reasons"].apply(lambda v: "; ".join(v))
    return m


def recommend_exclusions(verdicts: pd.DataFrame, blocks: dict[str, str]) -> dict:
    """Exclusion recommendation from verdicts (label-free).

    - global: channel BAD in >= global_bad_frac of all recordings.
    - per block: channel BAD in >= block_bad_frac of that block's recordings (union with global).
    - per recording: every BAD channel (for recordings where a block-level choice keeps it).
    """
    t = THRESHOLDS
    v = verdicts.assign(block=verdicts.rec_id.map(blocks))
    isbad = v.assign(b=(v.verdict == "bad")).pivot(index="rec_id", columns="ch_name", values="b")
    frac = isbad.mean()
    glob = [c for c in io.CH_NAMES if frac.get(c, 0) >= t["global_bad_frac"]]
    by_block = {}
    for blk in sorted(set(blocks.values())):
        ids = [r for r, b in blocks.items() if b == blk and r in isbad.index]
        fb = isbad.loc[ids].mean()
        by_block[blk] = [c for c in io.CH_NAMES if c in glob or fb.get(c, 0) >= t["block_bad_frac"]]
    per_rec = {r: [c for c in io.CH_NAMES if isbad.at[r, c]] for r in isbad.index}
    return {"global": glob, "by_block": by_block, "by_recording": per_rec}


# ----------------------------------------------------------------------------------------------
# Window-level artifact detection (offline + online)
# ----------------------------------------------------------------------------------------------
WINDOW_FEATURES = ("maxabs", "p2p", "hf_pow", "kurtosis")


def window_features(X: np.ndarray, fs: float = io.FS, valid: np.ndarray | None = None,
                    hf_band: tuple[float, float] = (30.0, 45.0)) -> dict:
    """Cheap per-window, per-channel features. X: (n_win, n_ch, n_samp) or (n_ch, n_samp), µV,
    already filtered (DC removed). Returns dict of (n_win, n_ch) arrays for maxabs, p2p, hf_pow
    (mean |FFT|^2 density in ``hf_band`` with a Hann taper, µV²/Hz; only meaningful if X still
    contains that band) and kurtosis (excess), plus ``invalid_frac`` (n_win,) from the optional
    ``valid`` mask (n_win, n_samp)."""
    X = np.asarray(X, float)
    if X.ndim == 2:
        X = X[None]
        if valid is not None:
            valid = np.asarray(valid)[None]
    n_s = X.shape[-1]
    Xc = X - X.mean(axis=-1, keepdims=True)
    win = _hann(n_s)
    F = np.fft.rfft(Xc * win, axis=-1)
    f = np.fft.rfftfreq(n_s, 1 / fs)
    sel = (f >= hf_band[0]) & (f <= hf_band[1])
    hf = (np.abs(F[..., sel]) ** 2).mean(axis=-1) * 2.0 / (fs * (win ** 2).sum())
    var = (Xc ** 2).mean(axis=-1)
    kurt = (Xc ** 4).mean(axis=-1) / (var ** 2 + 1e-12) - 3.0
    inv = np.zeros(X.shape[0]) if valid is None else 1.0 - np.asarray(valid, float).mean(axis=-1)
    return {"maxabs": np.abs(Xc).max(axis=-1), "p2p": X.max(axis=-1) - X.min(axis=-1),
            "hf_pow": hf, "kurtosis": kurt, "invalid_frac": inv}


_HANN = {}


def _hann(n: int) -> np.ndarray:
    if n not in _HANN:
        _HANN[n] = np.hanning(n)
    return _HANN[n]


class ArtifactRejector:
    """Window artifact rejector, sklearn-style.

    ``fit(X_rest_train)`` learns per-channel robust thresholds thr = median + k * MAD (normal-
    consistent MAD; on log10 scale for maxabs / p2p / hf_pow, linear for kurtosis) from TRAINING
    REST windows only (the caller is responsible for passing only rest windows of the training
    fold). Thresholds are learned for every channel of X; ``channels`` (constructor, or the
    ``channels`` argument of predict) selects which channels are MONITORED, so recordings with
    different bad channels can share one fitted rejector.

    ``predict(X)`` returns True (= reject) when, on any monitored channel, any feature exceeds its
    learned threshold, OR p2p exceeds the fixed absolute fallback ``abs_p2p_uv`` (meant for
    band-passed data, default 150 µV), OR the invalid fraction exceeds ``max_invalid_frac``.
    Without ``fit`` only the absolute fallback and invalid rules apply. Cost: one rFFT of the
    window, typically < 0.1 ms for 8 x 500 samples (measured in scripts/02_qc.py).
    """

    _LOG = ("maxabs", "p2p", "hf_pow")

    def __init__(self, k: float = 5.0, abs_p2p_uv: float = 150.0, max_invalid_frac: float = 0.03,
                 features: tuple = WINDOW_FEATURES, channels: list[int] | None = None,
                 fs: float = io.FS):
        self.k = k
        self.abs_p2p_uv = abs_p2p_uv
        self.max_invalid_frac = max_invalid_frac
        self.features = features
        self.channels = channels
        self.fs = fs

    def _feat(self, X, valid=None):
        F = window_features(X, self.fs, valid)
        out = {k: (np.log10(F[k] + 1e-12) if k in self._LOG else F[k]) for k in self.features}
        return out, F

    def fit(self, X_rest, y=None, valid=None):
        if len(X_rest) < 10:
            raise ValueError("ArtifactRejector.fit needs >= 10 rest windows")
        F, _ = self._feat(X_rest, valid)
        self.center_ = {k: np.median(v, axis=0) for k, v in F.items()}
        self.scale_ = {k: stats.median_abs_deviation(v, axis=0, scale="normal") + 1e-9
                       for k, v in F.items()}
        self.thresholds_ = {k: self.center_[k] + self.k * self.scale_[k] for k in F}
        self.n_fit_ = len(X_rest)
        return self

    def predict_reasons(self, X, valid=None, channels: list[int] | None = None) -> pd.DataFrame:
        F, raw = self._feat(X, valid)
        ch = channels if channels is not None else self.channels
        ch = list(range(raw["p2p"].shape[1])) if ch is None else list(ch)
        out = {"abs_p2p": (raw["p2p"][:, ch] > self.abs_p2p_uv).any(axis=1),
               "invalid": raw["invalid_frac"] > self.max_invalid_frac}
        if hasattr(self, "thresholds_"):
            for k, v in F.items():
                out[k] = (v[:, ch] > self.thresholds_[k][ch]).any(axis=1)
        return pd.DataFrame(out)

    def predict(self, X, valid=None, channels: list[int] | None = None) -> np.ndarray:
        return self.predict_reasons(X, valid, channels).any(axis=1).to_numpy()


def rejection_table(meta: pd.DataFrame, reject: np.ndarray) -> pd.DataFrame:
    """Counts and % rejected per class, per block and per recording.

    meta needs columns rec_id, block, label (0/1 or -1). Returns long table with columns
    level (all|block|recording), key, label, n, n_reject, pct_reject."""
    d = meta[["rec_id", "block", "label"]].copy()
    d["reject"] = np.asarray(reject, bool)
    rows = []
    for level, keycol in (("all", None), ("block", "block"), ("recording", "rec_id")):
        groups = [("all", d)] if keycol is None else d.groupby(keycol)
        for key, g in groups:
            for lab, gg in list(g.groupby("label")) + [("any", g)]:
                rows.append({"level": level, "key": key, "label": lab, "n": len(gg),
                             "n_reject": int(gg.reject.sum()),
                             "pct_reject": 100.0 * gg.reject.mean() if len(gg) else np.nan})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# Convenience accessors for downstream code
# ----------------------------------------------------------------------------------------------
CHANNEL_QUALITY_YAML = io.CONFIG_DIR / "channel_quality.yaml"


def all_verdicts(rec_ids: list[str] | None = None) -> pd.DataFrame:
    """Metrics + verdicts for the given (default: all) recordings, computed from the raw data."""
    rec_ids = rec_ids or io.rec_ids()
    met = pd.concat([channel_metrics(io.load_recording(r)) for r in rec_ids], ignore_index=True)
    return channel_verdicts(met)


def load_channel_quality() -> dict | None:
    import yaml
    if not CHANNEL_QUALITY_YAML.exists():
        return None
    with open(CHANNEL_QUALITY_YAML) as f:
        return yaml.safe_load(f)


def good_channels(rec_id: str, exclude: tuple = ("bad",), cq: dict | None = None,
                  strict: bool = False) -> list[int]:
    """Indices (CH_NAMES order) of channels whose verdict is not in ``exclude`` for ``rec_id``.

    ``strict=True`` additionally drops channels flagged 'isolated pair with X' where X is BAD in
    the same recording (e.g. C3 carrying the bad C5 signal in trial_2-4). Uses
    config/channel_quality.yaml when present, otherwise recomputes the verdicts."""
    cq = cq if cq is not None else load_channel_quality()
    if cq is not None and rec_id in cq:
        v = {c: (cq[rec_id][c]["verdict"], "; ".join(cq[rec_id][c]["reasons"]))
             for c in io.CH_NAMES}
    else:
        m = channel_verdicts(channel_metrics(io.load_recording(rec_id)))
        v = {r.ch_name: (r.verdict, r.reasons) for _, r in m.iterrows()}
    out = []
    for i, c in enumerate(io.CH_NAMES):
        verdict, reasons = v[c]
        if verdict in exclude:
            continue
        if strict and any(v[o][0] == "bad" and f"isolated pair with {o}" in reasons
                          for o in io.CH_NAMES if o != c):
            continue
        out.append(i)
    return out
