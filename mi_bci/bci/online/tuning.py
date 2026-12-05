"""Phase 7: nested replay evaluation and decision-layer tuning.

Design (decision parameters are never tuned on the stream they are scored on):
  outer stream r  : model trained on R \\ {r}, recording r replayed through the real Decoder.
  inner stream r,q: model trained on R \\ {r, q}, recording q replayed. Used ONLY to choose the
                    decision parameters of outer fold r. (The model trained on R \\ {r, q}
                    serves both inner streams (r, q) and (q, r).)
Streams (p_raw + quality per window end) are cached as CSV.gz with a JSON sidecar holding the
cache key (candidate spec hash, training set, replayed recording).

Decision layers are causal functions of (p_raw, quality_ok, t), so running them on a cached
stream is identical to running them inside the Decoder.

Calibration / warm-up: decisions start only after CALIB_END_S (15 s). Bias adaptation 'median'
subtracts the median of logit(p_raw) over windows with t_end in [CALIB_START_S + win_s,
CALIB_END_S] (data within [5, 15] s, quality-ok windows only) - label-free and online-feasible.
Adaptation 'none' uses the same warm-up so both are scored on identical spans.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .. import io, labels as L, evaluate as EV
from ..epochs import PrepConfig, LabelConfig
from . import decision as Dm, metrics as M
from .calibration import CalibConfig, recording_calibration, apply as calib_apply
from .decoder import Decoder
from .sources import CsvReplaySource

ROOT = io.ROOT
OUT_ROOT = ROOT / "results" / "online"
CAND_CFG = ROOT / "config" / "online" / "candidates.yaml"
CALIB_START_S, CALIB_END_S = 5.0, 15.0
STATE_CODE = {"REST": 0, "CANDIDATE": 1, "GRIP": 2, "UNCERTAIN": 3}
CODE_STATE = np.array(["REST", "CANDIDATE", "GRIP", "UNCERTAIN"], dtype=object)
TARGETS = (1.0, 0.5)
ADAPTS = ("none", "median")


# ----------------------------------------------------------------------------- candidates
@dataclass(frozen=True)
class Candidate:
    name: str
    model: str
    params: tuple                 # sorted (key, value) pairs
    prep: PrepConfig
    win_s: float
    step_s: float
    lab: LabelConfig = LabelConfig()      # training-window labelling (e.g. use_baseline=False)
    calib: CalibConfig = CalibConfig()    # start-of-session calibration (mode 'none' = off)

    @property
    def score_from_s(self) -> float:
        """Decisions are scored only after warm-up/calibration (same span for all candidates
        compared together: callers may pass a later common value)."""
        return max(CALIB_END_S, self.calib.end_s) if self.calib.active else CALIB_END_S

    def build(self):
        from ..models import build
        return build(self.model, **dict(self.params))

    def key(self) -> str:
        d = {"model": self.model, "params": list(self.params), "prep": asdict(self.prep),
             "win_s": self.win_s, "step_s": self.step_s}
        if self.lab != LabelConfig():
            d["lab"] = asdict(self.lab)
        if self.calib.active:
            d["calib"] = asdict(self.calib)
        return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:10]


def load_candidates(path=CAND_CFG) -> dict[str, Candidate]:
    with open(path) as f:
        raw = yaml.safe_load(f)
    out = {}
    for name, c in raw.items():
        p = dict(c.get("prep", {}))
        for k in ("band", "channels"):
            if p.get(k) is not None:
                p[k] = tuple(p[k])
        if p.get("bands"):
            p["bands"] = tuple(tuple(b) for b in p["bands"])
        out[name] = Candidate(name, c["model"], tuple(sorted((c.get("params") or {}).items())),
                              PrepConfig(**p), float(c["win_s"]), float(c["step_s"]),
                              LabelConfig(**(c.get("label") or {})),
                              CalibConfig.from_any(c.get("calib")))
    return out


# ----------------------------------------------------------------------------- training
_WIN_MEMO: dict = {}


def _windows(cand: Candidate, rec: str):
    """Sustained windows of one recording via evaluate.dataset (default LabelConfig), memoised
    per process (label-free preprocessing; concatenating per-recording sets is identical to
    dataset(R), which builds per recording and concatenates)."""
    k = (rec, cand.prep, cand.win_s, cand.step_s, cand.lab, cand.calib if cand.calib.align else None)
    if k not in _WIN_MEMO:
        X, meta = EV.dataset([rec], cand.prep, cand.win_s, cand.step_s, cand.lab)
        if cand.calib.align:
            # each training recording aligned with ITS OWN first-20-s reference (label-free),
            # computed by the real Decoder exactly as it will be live
            cal = recording_calibration(rec, cand.prep, cand.win_s, cand.step_s, cand.calib)
            X = calib_apply(cal.W, X)
        _WIN_MEMO[k] = (X, meta["label"].to_numpy())
    return _WIN_MEMO[k]


def train(cand: Candidate, train_ids) -> object:
    train_ids = sorted(train_ids)
    EV.assert_no_locked(train_ids)
    Xs, ys = [], []
    for r in train_ids:
        X, y = _windows(cand, r)
        Xs.append(X); ys.append(y)
    est = cand.build()
    est.fit(np.concatenate(Xs), np.concatenate(ys))
    return est


# ----------------------------------------------------------------------------- streams
def stream_path(cand: Candidate, view: str, rec: str, fold: str | None = None,
                root: Path = OUT_ROOT) -> Path:
    """outer: fold=None -> outer_<rec>; inner: fold=r -> inner_<r>__<rec>."""
    d = Path(root) / cand.name / view
    name = f"outer_{rec}" if fold is None else f"inner_{fold}__{rec}"
    return d / f"{name}.csv.gz"


def cache_key(cand: Candidate, train_ids, rec: str) -> dict:
    return {"candidate": cand.name, "cand_key": cand.key(), "train": sorted(train_ids),
            "rec": rec}


STREAM_COLS = ["t", "sample_end", "p_raw", "quality_ok", "quality", "latency_ms",
               "interp_frac", "glitch_frac"]


def make_stream(model, cand: Candidate, rec: str, chunk=64) -> pd.DataFrame:
    """Replay ``rec`` through the real Decoder (raw-threshold decision; only p_raw/quality are
    kept)."""
    EV.assert_no_locked([rec])
    dec = Decoder(model, cand.prep, cand.win_s, cand.step_s, decision={"type": "threshold"},
                  calib=cand.calib)
    src = CsvReplaySource(rec, chunk=chunk)
    outs = []
    while (r := src.read()) is not None:
        outs += dec.push(*r)
    outs += dec.finalize()
    df = pd.DataFrame([o.to_dict() for o in outs])
    return df[STREAM_COLS]


def save_stream(df: pd.DataFrame, path: Path, key: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.17g")
    path.with_suffix("").with_suffix(".json").write_text(json.dumps(key))


def load_stream(path: Path, key: dict | None = None) -> pd.DataFrame | None:
    """Return the cached stream, or None if missing / its key does not match."""
    side = path.with_suffix("").with_suffix(".json")
    if not path.exists() or not side.exists():
        return None
    if key is not None and json.loads(side.read_text()) != key:
        return None
    return pd.read_csv(path)


def _stream_task(cand: Candidate, train_ids, jobs, root):
    """Train once on ``train_ids`` and produce every stream in ``jobs`` [(path, rec)]."""
    todo = [(p, r) for p, r in jobs if load_stream(p, cache_key(cand, train_ids, r)) is None]
    if not todo:
        return 0
    model = train(cand, train_ids)
    for p, r in todo:
        save_stream(make_stream(model, cand, r), p, cache_key(cand, train_ids, r))
    return len(todo)


def build_streams(cand: Candidate, view: str, recs: list[str], n_jobs: int = 6,
                  root: Path = OUT_ROOT, inner: bool = True) -> int:
    EV.assert_no_locked(recs)
    tasks = []
    for r in recs:
        tasks.append((tuple(sorted(set(recs) - {r})), [(stream_path(cand, view, r, None, root), r)]))
    if inner:
        for i, r in enumerate(recs):
            for q in recs[i + 1:]:
                tr = tuple(sorted(set(recs) - {r, q}))
                tasks.append((tr, [(stream_path(cand, view, q, r, root), q),
                                   (stream_path(cand, view, r, q, root), r)]))
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=n_jobs, verbose=0)(delayed(_stream_task)(cand, list(tr), jobs, root)
                                             for tr, jobs in tasks)
    return int(sum(res))


# ----------------------------------------------------------------------------- adaptation
def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calib_shift(t: np.ndarray, p: np.ndarray, ok: np.ndarray, win_s: float,
                calib=(CALIB_START_S, CALIB_END_S)) -> float:
    """Median logit(p) over windows lying entirely within the calibration span (t_end <= 15 s,
    window start >= 5 s), quality-ok only (falls back to all such windows)."""
    sel = (t <= calib[1] + 1e-9) & (t - win_s >= calib[0] - 1 / io.FS - 1e-9)
    s_ok = sel & ok
    use = s_ok if s_ok.any() else sel
    if not use.any():
        return 0.0
    return float(np.median(_logit(p[use])))


def adapt_stream(df: pd.DataFrame, adapt: str, win_s: float,
                 score_from: float = CALIB_END_S) -> pd.DataFrame:
    """Apply bias adaptation and drop the calibration / warm-up span (t <= score_from)."""
    t = df["t"].to_numpy(float)
    p = df["p_raw"].to_numpy(float)
    ok = df["quality_ok"].to_numpy(bool)
    out = df.loc[t > score_from].copy()
    if adapt == "median":
        sh = calib_shift(t, p, ok, win_s)
        out["p_raw"] = 1 / (1 + np.exp(-(_logit(out["p_raw"].to_numpy(float)) - sh)))
        out.attrs["shift"] = sh
    elif adapt != "none":
        raise ValueError(adapt)
    return out.reset_index(drop=True)


# ----------------------------------------------------------------------------- decision grid
def decision_grid(step_s: float) -> list[dict]:
    """Small a-priori grid (see Phase 7 brief)."""
    a = lambda tau: float(1 - np.exp(-step_s / tau))           # EMA time constant -> alpha
    n = lambda sec: max(1, int(round(sec / step_s)))
    g = []
    for on in (0.5, 0.6, 0.7, 0.8, 0.9):
        g.append({"type": "threshold", "params": {"on": on}})
    for tau in (0.5, 1.0, 2.0):
        for on in (0.5, 0.6, 0.7, 0.8):
            g.append({"type": "ema", "params": {"alpha": a(tau), "on": on, "tau_s": tau}})
    for sec in (1.0, 2.0):
        for pt in (0.5, 0.7):
            g.append({"type": "vote", "params": {"n": n(sec), "p_thr": pt, "on": 0.51,
                                                 "win_s": sec}})
    for tau in (0.5, 1.0):
        for on in (0.6, 0.7, 0.8):
            for off in (0.4, 0.5):
                for dwell in (0.5, 1.0, 1.5):
                    for refr in (0.0, 2.0):
                        g.append({"type": "fsm", "params": {
                            "alpha": a(tau), "tau_s": tau, "on": on, "off": off,
                            "dwell_n": n(dwell), "dwell_s": dwell, "off_dwell_n": 2,
                            "min_on_s": 1.0, "refractory_s": refr}})
    for ps in (0.98, 0.995):
        for on, off in ((0.6, 0.4), (0.8, 0.5)):
            g.append({"type": "hmm", "params": {"p_stay_rest": ps, "p_stay_mi": ps,
                                                "on": on, "off": off}})
    for drift in (0.5, 1.0):
        for h in (3.0, 6.0):
            g.append({"type": "cusum", "params": {"drift": drift, "drift_off": drift,
                                                  "h": h, "h_off": h}})
    return g


def cfg_id(cfg: dict) -> str:
    p = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in cfg["params"].items()
         if k not in ("alpha", "dwell_n", "n")}
    return cfg["type"] + ":" + ",".join(f"{k}={v}" for k, v in sorted(p.items()))


def run_decision(df: pd.DataFrame, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    layer = Dm.build({"type": cfg["type"],
                      "params": {k: v for k, v in cfg["params"].items()
                                 if k not in ("tau_s", "dwell_s", "win_s")}})
    t = df["t"].to_numpy(float)
    p = df["p_raw"].to_numpy(float)
    ok = df["quality_ok"].to_numpy(bool)
    st = np.empty(len(t), np.int8)
    ps = np.empty(len(t))
    upd = layer.update
    for i in range(len(t)):
        s, state = upd(p[i], ok[i], t[i])
        ps[i] = s
        st[i] = STATE_CODE[state]
    return st, ps


# ----------------------------------------------------------------------------- fast scorer
class FastScorer:
    """Vectorised hit rate / FA/min / latency for one stream (same rules as
    metrics.count_events, restricted to ticks before the schedule end)."""

    def __init__(self, t: np.ndarray, track: L.LabelTrack, step_s: float, grace_s: float = 2.0):
        self.mask = t < track.schedule_end
        t = t[self.mask]
        self.t, self.step = t, step_s
        seg = track.segments.sort_values("onset").reset_index(drop=True)
        self.seg_on = seg["onset"].to_numpy(float)
        self.seg_off = seg["offset"].to_numpy(float)
        self.seg_lab = seg["label"].to_numpy(int)
        mi = seg[seg["label"] == 1].reset_index(drop=True)
        self.grace = np.c_[mi["offset"].to_numpy(float), mi["offset"].to_numpy(float) + grace_s]
        rest_tick = self._in_rest(t) & ~self._in_grace(t)
        self.rest_min = rest_tick.sum() * step_s / 60
        cov0, cov1 = (t[0], t[-1] + step_s) if len(t) else (0, 0)
        cues = mi["onset"].to_numpy(float)
        rcs = mi["offset"].to_numpy(float)
        nxt = np.r_[cues[1:], np.inf]
        ev = (cues >= cov0) & (cues < cov1)
        self.cue, self.h_end = cues[ev], np.minimum(rcs + grace_s, nxt)[ev]

    def _in_rest(self, x):
        i = np.searchsorted(self.seg_on, x, side="right") - 1
        ok = i >= 0
        ic = np.clip(i, 0, None)
        return ok & (x < self.seg_off[ic]) & (self.seg_lab[ic] == 0)

    def _in_grace(self, x):
        if len(self.grace) == 0:
            return np.zeros(len(x), bool)
        i = np.searchsorted(self.grace[:, 0], x, side="right") - 1
        ic = np.clip(i, 0, None)
        return (i >= 0) & (x < self.grace[ic, 1])

    def score(self, state_codes: np.ndarray) -> dict:
        g = (state_codes[self.mask] == STATE_CODE["GRIP"]).astype(np.int8)
        d = np.diff(np.r_[0, g, 0])
        on_t = self.t[np.where(d == 1)[0]]
        fa = int((self._in_rest(on_t) & ~self._in_grace(on_t)).sum()) if len(on_t) else 0
        j = np.searchsorted(on_t, self.cue, side="left")
        jc = np.clip(j, 0, max(len(on_t) - 1, 0))
        hit = (j < len(on_t)) & (on_t[jc] < self.h_end) if len(on_t) else \
            np.zeros(len(self.cue), bool)
        lat = (on_t[jc] - self.cue)[hit] if len(on_t) else np.array([])
        n_ep = len(self.cue)
        return {"hit_rate": hit.mean() if n_ep else np.nan, "n_hits": int(hit.sum()),
                "n_episodes": n_ep, "n_fa": fa,
                "fa_per_min": fa / self.rest_min if self.rest_min > 0 else np.nan,
                "latency_median_s": float(np.median(lat)) if len(lat) else np.nan}


# ----------------------------------------------------------------------------- selection
def select(scores: pd.DataFrame, target: float) -> tuple[str, dict]:
    """scores: rows (cfg_id, rec, hit_rate, fa_per_min, latency_median_s). Maximise mean hit
    rate s.t. mean FA/min <= target; tie-break lower median latency, then lower FA/min. If no
    config meets the target, choose the one with the lowest mean FA/min (flagged)."""
    agg = scores.groupby("cfg_id").agg(hit=("hit_rate", "mean"), fa=("fa_per_min", "mean"),
                                       lat=("latency_median_s", "median"))
    agg["lat"] = agg["lat"].fillna(np.inf)
    feas = agg[agg["fa"] <= target + 1e-12]
    if len(feas):
        best = feas.sort_values(["hit", "lat", "fa"], ascending=[False, True, True]).index[0]
        info = {"feasible": True}
    else:
        best = agg.sort_values(["fa", "hit"], ascending=[True, False]).index[0]
        info = {"feasible": False}
    info.update({"inner_hit": float(agg.loc[best, "hit"]), "inner_fa": float(agg.loc[best, "fa"]),
                 "inner_lat": float(agg.loc[best, "lat"])})
    return best, info


def score_streams(streams: dict, grid: list[dict], adapt: str, win_s: float,
                  step_s: float, score_from: float = CALIB_END_S) -> pd.DataFrame:
    """streams: {rec: stream df}. Returns per (cfg, rec) scores."""
    rows = []
    for rec, df in streams.items():
        a = adapt_stream(df, adapt, win_s, score_from)
        n = int(df["sample_end"].max()) + 1
        tr = L.label_track(rec, max(n, int(a["sample_end"].max()) + 1))
        sc = FastScorer(a["t"].to_numpy(float), tr, step_s)
        for cfg in grid:
            st, _ = run_decision(a, cfg)
            rows.append({"cfg_id": cfg_id(cfg), "rec": rec, **sc.score(st)})
    return pd.DataFrame(rows)


def tune_fold(fold: str, view: str, cand: Candidate, recs: list[str], grid: list[dict],
              loader=None, root: Path = OUT_ROOT, adapts=ADAPTS,
              score_from: float = CALIB_END_S) -> dict:
    """Choose decision parameters for outer fold ``fold`` using ONLY its inner streams
    (inner_<fold>__<q>, q in recs \\ {fold}). Returns {(adapt, target): (cfg_id, info)}."""
    loader = loader or (lambda p: load_stream(p))
    streams = {}
    for q in recs:
        if q == fold:
            continue
        df = loader(stream_path(cand, view, q, fold, root))
        if df is None:
            raise FileNotFoundError(f"inner stream {fold}/{q} missing")
        streams[q] = df
    out = {}
    for adapt in adapts:
        sc = score_streams(streams, grid, adapt, cand.win_s, cand.step_s, score_from)
        for target in TARGETS:
            out[(adapt, target)] = select(sc, target)
    return out
