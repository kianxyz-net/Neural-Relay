"""Raw PiEEG CSV loading, glitch masking and uniform-grid reconstruction.

Raw files are never modified. See SPEC.md (Signal) for the contract.

Time-base rationale: each CSV row is one ADS1299 conversion; the timestamp is the Pi
``time.time()`` taken after the SPI read, so it carries read-latency jitter (~0.3-16 ms) that is
NOT sampling jitter. We therefore place samples on the ADC grid by counting conversions:
``k_i = k_{i-1} + max(1, round(dt_i / T))`` with T = 4 ms, so that dropped conversions show up as
missing grid points (filled by linear interpolation and flagged) while jitter is ignored.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"
CACHE_DIR = ROOT / "cache"
MANIFEST = CONFIG_DIR / "raw_manifest.json"
N_CH = 8
CH_NAMES = ["FC4", "FC3", "CP3", "FCz", "C4", "Cz", "C5", "C3"]
FS = 250.0

# Glitch detection parameters (documented in reports/inventory.md)
GLITCH_ABS_UV = 1.0e6          # |x| above this is impossible for a connected/near-rail channel
GLITCH_DEV_UV = 2000.0         # deviation from local median (Hampel) on >= 2 channels
GLITCH_MIN_CH = 2
SPIKE_UV = 5000.0              # single-channel deviation from the same 5-row local median
MAX_INTERP = 3                 # gaps of <= 3 missing samples are interpolated and considered valid


@dataclass
class Recording:
    rec_id: str
    x: np.ndarray                  # (8, n) µV
    t: np.ndarray                  # (n,) seconds from first sample
    t0_unix: float
    valid: np.ndarray              # (n,) bool
    interp: np.ndarray             # (n,) bool
    meta: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)
    glitch: np.ndarray | None = None   # (n,) bool: grid sample came from a glitch row/spike

    @property
    def fs(self) -> float:
        return FS

    @property
    def n(self) -> int:
        return self.x.shape[1]


@lru_cache(maxsize=1)
def dataset_config() -> dict:
    with open(CONFIG_DIR / "dataset.yaml") as f:
        return yaml.safe_load(f)


def rec_ids(block: str | None = None) -> list[str]:
    recs = dataset_config()["recordings"]
    return [r for r, m in recs.items() if block is None or m["block"] in block]


def rec_meta(rec_id: str) -> dict:
    m = dict(dataset_config()["recordings"][rec_id])
    m["rec_id"] = rec_id
    return m


def raw_path(rec_id: str) -> Path:
    return Path(dataset_config()["raw_dir"]) / rec_meta(rec_id)["file"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest() -> dict:
    man = {r: {"file": rec_meta(r)["file"], "sha256": sha256(raw_path(r)),
               "bytes": raw_path(r).stat().st_size} for r in rec_ids()}
    cfg = dataset_config()
    for key in ("manual", "longer", "extended"):
        p = Path(cfg["raw_dir"]) / cfg["schedules"][key]["file"]
        man[f"schedule_{key}"] = {"file": p.name, "sha256": sha256(p), "bytes": p.stat().st_size}
    MANIFEST.write_text(json.dumps(man, indent=2))
    return man


def verify_raw() -> None:
    """Raise if any raw file changed since the manifest was written."""
    man = json.loads(MANIFEST.read_text())
    raw_dir = Path(dataset_config()["raw_dir"])
    bad = [k for k, v in man.items() if sha256(raw_dir / v["file"]) != v["sha256"]]
    if bad:
        raise RuntimeError(f"Raw data changed since manifest: {bad}")


def read_raw_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (timestamps (m,), values (m, 8)) exactly as stored."""
    df = pd.read_csv(path, usecols=range(1 + N_CH), dtype=np.float64)
    arr = df.to_numpy()
    return arr[:, 0].copy(), arr[:, 1:1 + N_CH].copy()


def _local_dev(v: np.ndarray) -> np.ndarray:
    m = len(v)
    if m < 5:
        return np.zeros_like(v)
    pad = np.pad(v, ((2, 2), (0, 0)), mode="edge")
    stack = np.stack([pad[i:i + m] for i in range(5)], axis=0)
    return np.abs(v - np.median(stack, axis=0))


def detect_glitch_rows(v: np.ndarray) -> np.ndarray:
    """Single-row SPI corruptions: impossible magnitudes or a row that departs from the local
    5-sample median by > GLITCH_DEV_UV on >= GLITCH_MIN_CH channels (channel-shifted rows)."""
    bad = (np.abs(v) > GLITCH_ABS_UV).any(axis=1)
    bad |= (_local_dev(v) > GLITCH_DEV_UV).sum(axis=1) >= GLITCH_MIN_CH
    return bad


def detect_channel_spikes(v: np.ndarray, glitch_rows: np.ndarray) -> np.ndarray:
    """Single-channel single-row corruptions (seen on C3, last channel of the SPI frame):
    deviation from the same 5-row local median > SPIKE_UV on one channel only. Returns (m, 8)
    bool, excluding rows already flagged as whole-row glitches. Same 2-row lookahead as
    detect_glitch_rows, so the online gridder latency is unchanged."""
    sp = _local_dev(v) > SPIKE_UV
    sp[glitch_rows] = False
    return sp


def grid_indices(ts: np.ndarray, period: float = 1.0 / FS, tol: float = 1.5) -> np.ndarray:
    """Assign each row to an ADC grid index.

    Step proposal from the inter-timestamp interval (so dropped conversions are placed where the
    timestamp jumps), constrained so the grid never drifts more than ``tol`` samples from the
    Pi wall clock (prevents read-latency jitter pairs, e.g. 7 ms + 1 ms, from creating phantom
    gaps, and absorbs any ADC-vs-wall-clock rate mismatch). Labels are defined in wall-clock
    time, so wall-clock anchoring is what matters for label alignment.
    """
    n = len(ts)
    k = np.zeros(n, np.int64)
    rel = (ts - ts[0]) / period
    prev = 0
    for i in range(1, n):
        step = max(1, int(round((ts[i] - ts[i - 1]) / period)))
        cand = prev + step
        err = cand - rel[i]                     # >0: grid ahead of wall clock
        if err > tol or err < -tol:
            cand = max(prev + 1, int(round(rel[i])))
        k[i] = cand
        prev = cand
    return k


def reconstruct(ts: np.ndarray, v: np.ndarray, glitch: np.ndarray, max_interp: int = MAX_INTERP,
                spikes: np.ndarray | None = None):
    """Place samples on the ADC grid; fill missing points / glitch rows (all channels) and
    single-channel spikes (that channel only) by linear interpolation."""
    k = grid_indices(ts)
    n = int(k[-1]) + 1
    good = ~glitch
    kg = k[good]
    x = np.empty((N_CH, n))
    grid = np.arange(n)
    if spikes is None:
        spikes = np.zeros(v.shape, bool)
    for c in range(N_CH):
        gc = good & ~spikes[:, c]
        x[c] = np.interp(grid, k[gc], v[gc, c])
    glitch_grid = np.zeros(n, bool)
    glitch_grid[k[glitch | spikes.any(axis=1)]] = True
    present = np.zeros(n, bool)
    present[kg] = True
    interp = ~present
    # runs of missing samples longer than max_interp -> invalid
    valid = np.ones(n, bool)
    if interp.any():
        d = np.diff(np.concatenate([[0], interp.astype(np.int8), [0]]))
        starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
        for s, e in zip(starts, ends):
            if e - s > max_interp:
                valid[s:e] = False
        run_lengths = ends - starts
    else:
        run_lengths = np.array([], int)
    # clock drift between ADC grid and Pi wall-clock
    drift = (ts - ts[0]) - k / FS
    info = {
        "rows": int(len(ts)),
        "grid_samples": n,
        "duration_s": n / FS,
        "wall_duration_s": float(ts[-1] - ts[0]),
        "effective_rate_hz": float((len(ts) - 1) / (ts[-1] - ts[0])),
        "median_dt_ms": float(np.median(np.diff(ts)) * 1e3),
        "dt_std_ms": float(np.std(np.diff(ts)) * 1e3),
        "max_dt_ms": float(np.max(np.diff(ts)) * 1e3),
        "nonmonotonic": int((np.diff(ts) <= 0).sum()),
        "glitch_rows": int(glitch.sum()),
        "channel_spikes": int(spikes.sum()),
        "channel_spikes_per_ch": spikes.sum(axis=0).astype(int).tolist(),
        "missing_samples": int(n - good.sum()),
        "missing_frac": float(1 - good.sum() / n),
        "gap_runs": int(len(run_lengths)),
        "gap_runs_gt_maxinterp": int((run_lengths > max_interp).sum()),
        "longest_gap_samples": int(run_lengths.max()) if len(run_lengths) else 0,
        "invalid_frac": float(1 - valid.mean()),
        "drift_end_ms": float(drift[-1] * 1e3),
        "drift_maxabs_ms": float(np.abs(drift).max() * 1e3),
    }
    return x, valid, interp, info, glitch_grid


def load_recording(rec_id: str, use_cache: bool = True) -> Recording:
    path = raw_path(rec_id)
    CACHE_DIR.mkdir(exist_ok=True)
    key = hashlib.sha1(f"{path.stat().st_size}-{path.stat().st_mtime_ns}-{GLITCH_ABS_UV}-"
                       f"{GLITCH_DEV_UV}-{GLITCH_MIN_CH}-{MAX_INTERP}-{SPIKE_UV}-v3".encode()).hexdigest()[:12]
    cpath = CACHE_DIR / f"rec_{rec_id}_{key}.npz"
    if use_cache and cpath.exists():
        z = np.load(cpath, allow_pickle=False)
        info = json.loads(str(z["info"]))
        return Recording(rec_id, z["x"], np.arange(z["x"].shape[1]) / FS, float(z["t0"]),
                         z["valid"], z["interp"], rec_meta(rec_id), info, z["glitch"])
    ts, v = read_raw_csv(path)
    glitch = detect_glitch_rows(v)
    spikes = detect_channel_spikes(v, glitch)
    x, valid, interp, info, gg = reconstruct(ts, v, glitch, spikes=spikes)
    if use_cache:
        np.savez(cpath, x=x, valid=valid, interp=interp, glitch=gg, t0=ts[0],
                 info=json.dumps(info))
    return Recording(rec_id, x, np.arange(x.shape[1]) / FS, float(ts[0]), valid, interp,
                     rec_meta(rec_id), info, gg)


def ch_index(names_or_idx) -> list[int]:
    out = []
    for c in names_or_idx:
        out.append(CH_NAMES.index(c) if isinstance(c, str) else int(c))
    return out
