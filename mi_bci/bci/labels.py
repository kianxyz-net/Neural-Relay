"""Cue schedules (.xlsx) -> per-recording label tracks. See SPEC.md (Labels).

Ground truth = PLANNED spoken-cue times (actual cue times were never recorded); schedule t=0 is
taken as the first sample (user-confirmed). A fixed a-priori ``lag`` models reaction to spoken
cues; it is NOT tuned on data (sensitivity is reported instead).
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

from . import io

REST, MI, TRANS_IN, TRANS_OUT, BASELINE, UNKNOWN = 0, 1, 2, 3, 4, 5
STATE_NAMES = {REST: "REST", MI: "MI", TRANS_IN: "TRANS_IN", TRANS_OUT: "TRANS_OUT",
               BASELINE: "BASELINE", UNKNOWN: "UNKNOWN"}
DEFAULT_LAG = 0.5
DEFAULT_MI_SKIP = 1.0
DEFAULT_REST_SKIP = 2.0


def _sec(v) -> float:
    if isinstance(v, _dt.timedelta):
        return v.total_seconds()
    if isinstance(v, _dt.time):
        return v.hour * 3600 + v.minute * 60 + v.second
    if isinstance(v, str) and ":" in v:
        mm, ss = v.split(":")
        return int(mm) * 60 + float(ss)
    return float(v)


def _label_of(say: str) -> int:
    s = str(say).strip().lower()
    if s.startswith("imagine"):
        return 1
    if s.startswith("rest"):
        return 0
    raise ValueError(f"unknown cue {say!r}")


def _find_header(rows, first_col: str) -> int:
    for i, r in enumerate(rows):
        if r and r[0] is not None and str(r[0]).strip().lower() == first_col.lower():
            return i
    raise ValueError(f"header {first_col!r} not found")


def _segments_from_rows(onsets, durs, labels, trials) -> pd.DataFrame:
    df = pd.DataFrame({"onset": onsets, "duration": durs, "label": labels, "trial": trials})
    df = df.sort_values("onset").reset_index(drop=True)
    df["offset"] = df["onset"] + df["duration"]
    # consistency: contiguous schedule
    gaps = (df["onset"].iloc[1:].to_numpy() - df["offset"].iloc[:-1].to_numpy())
    if np.any(np.abs(gaps) > 1e-6):
        raise ValueError(f"schedule not contiguous: {gaps}")
    kind = np.where(df["label"] == 1, "mi", "rest").astype(object)
    if df["label"].iloc[0] == 0 and df["onset"].iloc[0] == 0:
        kind[0] = "baseline"
    df["kind"] = kind
    return df[["onset", "offset", "duration", "label", "kind", "trial"]]


@lru_cache(maxsize=None)
def schedule(name: str, run: int) -> pd.DataFrame:
    """Planned segments (no lag) for schedule ``name`` and run number ``run``."""
    cfg = io.dataset_config()
    path = Path(cfg["raw_dir"]) / cfg["schedules"][name]["file"]
    fmt = cfg["schedules"][name]["format"]
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    if fmt == "manual":
        rows = list(wb["Cue schedule"].iter_rows(values_only=True))
        h = _find_header(rows, "Run")
        ons, durs, labs, trs = [], [], [], []
        for r in rows[h + 1:]:
            if r[0] is None or int(r[0]) != run:
                continue
            if str(r[7]).upper() == "EXCLUDE" or str(r[5]).lower().startswith("end"):
                continue
            ons.append(float(r[3])); durs.append(float(r[4]))
            labs.append(_label_of(r[6])); trs.append(int(r[1]) if r[1] is not None else 0)
        return _segments_from_rows(ons, durs, labs, trs)
    ws = wb[f"Run {run:02d}"]
    rows = list(ws.iter_rows(values_only=True))
    if fmt == "longer":
        h = _find_header(rows, "Trial")
        ons, durs, labs, trs = [], [], [], []
        for r in rows[h + 1:]:
            if r[1] is None or r[2] is None or r[3] in (None, 0):
                continue
            say = str(r[2]).strip().lower()
            if not (say.startswith("rest") or say.startswith("imagine")):
                continue
            ons.append(_sec(r[1])); durs.append(float(r[3]))
            labs.append(_label_of(r[2])); trs.append(int(r[0]) if r[0] is not None else 0)
        return _segments_from_rows(ons, durs, labs, trs)
    if fmt == "extended":
        h = _find_header(rows, "Cue time")
        ons, durs, labs, trs = [], [], [], []
        for r in rows[h + 1:]:
            if r[0] is None or r[3] is None or r[2] in (None, 0):
                continue
            say = str(r[3]).strip().lower()
            if not (say.startswith("rest") or say.startswith("imagine")):
                continue
            ons.append(_sec(r[0])); durs.append(float(r[2]))
            labs.append(_label_of(r[3])); trs.append(int(r[5]) if r[5] is not None else 0)
        return _segments_from_rows(ons, durs, labs, trs)
    raise ValueError(fmt)


@dataclass
class LabelTrack:
    rec_id: str
    segments: pd.DataFrame      # onset/offset already shifted by lag
    state: np.ndarray           # int8 per grid sample
    instr: np.ndarray           # int8 per grid sample: 0/1, -1 unknown
    lag: float
    mi_skip: float
    rest_skip: float
    schedule_end: float         # seconds (with lag)

    def mi_episodes(self) -> pd.DataFrame:
        return self.segments[self.segments["label"] == 1].reset_index(drop=True)


def label_track(rec_id: str, n_samples: int | None = None, lag: float = DEFAULT_LAG,
                mi_skip: float = DEFAULT_MI_SKIP, rest_skip: float = DEFAULT_REST_SKIP,
                fs: float = io.FS) -> LabelTrack:
    m = io.rec_meta(rec_id)
    seg = schedule(m["schedule"], int(m["run"])).copy()
    seg["onset"] += lag
    seg["offset"] += lag
    if n_samples is None:
        n_samples = io.load_recording(rec_id).n
    t = np.arange(n_samples) / fs
    state = np.full(n_samples, UNKNOWN, np.int8)
    instr = np.full(n_samples, -1, np.int8)
    for _, s in seg.iterrows():
        sel = (t >= s["onset"]) & (t < s["offset"])
        instr[sel] = s["label"]
        if s["label"] == 1:
            state[sel] = MI
            state[sel & (t < s["onset"] + mi_skip)] = TRANS_IN
        else:
            base = BASELINE if s["kind"] == "baseline" else REST
            state[sel] = base
            if s["kind"] == "baseline":
                # before the first spoken cue the participant is already resting; only the
                # initial lag period (t < onset) is unknown. Exclude the first rest_skip s anyway
                state[sel & (t < s["onset"] + rest_skip)] = TRANS_OUT
            else:
                state[sel & (t < s["onset"] + rest_skip)] = TRANS_OUT
    return LabelTrack(rec_id, seg.reset_index(drop=True), state, instr, lag, mi_skip, rest_skip,
                      float(seg["offset"].max()))


def class_of_state(state: np.ndarray, use_baseline: bool = True) -> np.ndarray:
    """Map sustained states to class labels; -1 for samples not used for training."""
    y = np.full(state.shape, -1, np.int8)
    y[state == REST] = 0
    y[state == MI] = 1
    if use_baseline:
        y[state == BASELINE] = 0
    return y
