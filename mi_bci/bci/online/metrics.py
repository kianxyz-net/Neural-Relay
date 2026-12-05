"""Online event-level metrics (SPEC.md, "Online event metrics"). Labels are joined AFTER the run.

Conventions (output ticks are the decoder outputs, one every ``step_s``; a tick's state holds
until the next tick):
* GRIP segment: maximal run of consecutive GRIP ticks. onset = t of its first tick, offset = t
  of the first following non-GRIP tick (or last tick + step at the end of the run).
* MI episode: [MI cue, rest cue) of a label-1 schedule segment (planned cue + lag). Evaluable
  if the cue lies inside the decoder output coverage.
* Hit window: [MI cue, min(rest cue + grace_s, next MI cue)]. Hit = a GRIP segment ONSET in the
  hit window (a GRIP already active at the cue is not an entry -> counted as
  ``n_active_at_cue``, not as a hit). Detection latency = first such onset - MI cue.
* Grace periods: [rest cue, rest cue + grace_s) after every MI episode.
* False activation (FA): GRIP segment whose onset lies in rest/baseline instructed time and
  outside grace periods. Counted once, regardless of duration. Onsets outside the schedule
  (unknown time) are counted as ``n_unscored_onsets``.
* FA/min = n_FA / rest minutes, rest minutes = rest + baseline output time outside grace.
* Deactivation latency (hit episodes): offset of the GRIP segment active at the rest cue
  (or, if none, of the last GRIP segment with onset in the hit window) - rest cue.
* Continuous accuracy: every instructed tick (instr 0/1), prediction = (state == GRIP)
  (UNCERTAIN counts as "not grip"); "sustained" variant excludes TRANS_IN/TRANS_OUT ticks.
* FP windows: rest-sustained ticks (state REST/BASELINE) with p_raw >= p_thr (window level),
  and with state GRIP (decision level), reported separately from FA events.
* Contaminated ticks: quality-flagged ticks dilated by ``contam_pad_s``; metrics are also
  reported separately for clean vs contaminated ticks (FA attributed by its onset tick).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import labels as L

GRIP, UNCERTAIN = "GRIP", "UNCERTAIN"


def grip_segments(t: np.ndarray, is_grip: np.ndarray, step: float) -> list[tuple[float, float, int]]:
    """(onset, offset, onset_tick_index) of maximal GRIP runs."""
    g = np.asarray(is_grip, bool)
    d = np.diff(np.concatenate([[0], g.astype(np.int8), [0]]))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    out = []
    for s, e in zip(starts, ends):
        off = t[e] if e < len(t) else t[-1] + step
        out.append((float(t[s]), float(off), int(s)))
    return out


def _in_intervals(x: float, iv: list[tuple[float, float]]) -> bool:
    return any(a <= x < b for a, b in iv)


def count_events(t: np.ndarray, state: np.ndarray, segments: pd.DataFrame, step: float,
                 grace_s: float = 2.0, contaminated: np.ndarray | None = None) -> dict:
    """Event counting on a tick sequence. ``segments``: onset/offset/label/kind (lag applied)."""
    t = np.asarray(t, float)
    state = np.asarray(state)
    is_grip = state == GRIP
    segs = grip_segments(t, is_grip, step)
    cov0, cov1 = float(t[0]), float(t[-1] + step)
    seg = segments.sort_values("onset").reset_index(drop=True)
    mi = seg[seg["label"] == 1].reset_index(drop=True)
    rest_iv = [(float(a), float(b)) for a, b in seg.loc[seg["label"] == 0, ["onset", "offset"]]
               .itertuples(index=False)]
    grace_iv = [(float(b), float(b) + grace_s) for b in mi["offset"]]
    cont = np.zeros(len(t), bool) if contaminated is None else np.asarray(contaminated, bool)

    # rest minutes (tick-based) -------------------------------------------------------------
    in_rest = np.array([_in_intervals(x, rest_iv) for x in t])
    in_grace = np.array([_in_intervals(x, grace_iv) for x in t])
    rest_tick = in_rest & ~in_grace
    rest_min = rest_tick.sum() * step / 60
    rest_min_clean = (rest_tick & ~cont).sum() * step / 60
    rest_min_cont = (rest_tick & cont).sum() * step / 60

    # false activations ---------------------------------------------------------------------
    fa, unscored = [], 0
    for on, off, j in segs:
        if _in_intervals(on, rest_iv):
            if not _in_intervals(on, grace_iv):
                fa.append({"onset": on, "offset": off, "duration": off - on,
                           "contaminated": bool(cont[j])})
        elif not any(a <= on < b for a, b in mi[["onset", "offset"]].itertuples(index=False)):
            unscored += 1

    # MI episodes ---------------------------------------------------------------------------
    eps = []
    for i, r in mi.iterrows():
        cue, rc = float(r["onset"]), float(r["offset"])
        if cue < cov0 or cue >= cov1:
            continue
        nxt = float(mi["onset"].iloc[i + 1]) if i + 1 < len(mi) else np.inf
        h_end = min(rc + grace_s, nxt)
        ons = [s for s in segs if cue <= s[0] < h_end]   # half-open, consistent with grace [rc, rc+g)
        active = any(s[0] < cue < s[1] for s in segs)
        e = {"trial": int(r.get("trial", i)), "cue": cue, "rest_cue": rc,
             "hit": bool(ons), "active_at_cue": active,
             "latency": ons[0][0] - cue if ons else np.nan, "deact_latency": np.nan,
             "detect_time": ons[0][0] if ons else np.nan}
        if ons:
            at_rc = [s for s in segs if s[0] < rc <= s[1]]
            ref = at_rc[-1] if at_rc else ons[-1]
            e["deact_latency"] = ref[1] - rc
            e["deact_time"] = ref[1]
        eps.append(e)
    epdf = pd.DataFrame(eps)
    n_ep = len(epdf)
    hits = int(epdf["hit"].sum()) if n_ep else 0
    lat = epdf["latency"].dropna().to_numpy() if n_ep else np.array([])
    dlat = epdf["deact_latency"].dropna().to_numpy() if n_ep else np.array([])

    def _q(a, q):
        return float(np.percentile(a, q)) if len(a) else np.nan

    fa_dur = np.array([f["duration"] for f in fa])
    n_fa_clean = sum(not f["contaminated"] for f in fa)
    return {
        "n_episodes": n_ep, "n_hits": hits, "n_missed": n_ep - hits,
        "hit_rate": hits / n_ep if n_ep else np.nan,
        "n_active_at_cue": int(epdf["active_at_cue"].sum()) if n_ep else 0,
        "latency_median_s": _q(lat, 50), "latency_iqr_s": (_q(lat, 25), _q(lat, 75)),
        "deact_latency_median_s": _q(dlat, 50), "deact_latency_iqr_s": (_q(dlat, 25), _q(dlat, 75)),
        "n_fa": len(fa), "rest_minutes": float(rest_min),
        "fa_per_min": len(fa) / rest_min if rest_min > 0 else np.nan,
        "fa_duration_mean_s": float(fa_dur.mean()) if len(fa) else np.nan,
        "fa_duration_median_s": float(np.median(fa_dur)) if len(fa) else np.nan,
        "fa_duration_total_s": float(fa_dur.sum()) if len(fa) else 0.0,
        "n_fa_clean": int(n_fa_clean), "n_fa_contaminated": int(len(fa) - n_fa_clean),
        "fa_per_min_clean": n_fa_clean / rest_min_clean if rest_min_clean > 0 else np.nan,
        "fa_per_min_contaminated": (len(fa) - n_fa_clean) / rest_min_cont
        if rest_min_cont > 0 else np.nan,
        "n_grip_segments": len(segs), "n_unscored_onsets": unscored,
        "_fa": fa, "_episodes": epdf, "_segments": segs,
    }


def _acc(y: np.ndarray, yhat: np.ndarray) -> tuple[float, float]:
    if len(y) == 0:
        return np.nan, np.nan
    acc = float((y == yhat).mean())
    rec = [float((yhat[y == c] == c).mean()) for c in (0, 1) if (y == c).any()]
    return acc, float(np.mean(rec)) if rec else np.nan


def evaluate(out: pd.DataFrame, track: L.LabelTrack, step_s: float, grace_s: float = 2.0,
             p_thr: float = 0.5, contam_pad_s: float = 2.0) -> dict:
    """Join decoder outputs (DataFrame of Output dicts) with the label track and compute all
    online metrics. Returns a dict; keys starting with '_' hold event tables for plots."""
    out = out.sort_values("sample_end").reset_index(drop=True)
    t = out["t"].to_numpy(float)
    e = out["sample_end"].to_numpy(int)
    e = np.clip(e, 0, len(track.state) - 1)
    lab_state = track.state[e]
    instr = track.instr[e]
    state = out["state"].to_numpy()
    grip = (state == GRIP).astype(int)
    ok = out["quality_ok"].to_numpy(bool)
    pad = int(round(contam_pad_s / step_s))
    bad = ~ok
    cont = bad.copy()
    for k in range(1, pad + 1):
        cont[k:] |= bad[:-k]
        cont[:-k] |= bad[k:]
    sched = t < track.schedule_end
    res = count_events(t[sched], state[sched], track.segments, step_s, grace_s, cont[sched])

    ins = instr >= 0
    sus = ins & np.isin(lab_state, [L.REST, L.MI, L.BASELINE])
    res["acc_all"], res["bacc_all"] = _acc(instr[ins], grip[ins])
    res["acc_sustained"], res["bacc_sustained"] = _acc(instr[sus], grip[sus])
    for name, m in (("clean", ~cont), ("contaminated", cont)):
        res[f"acc_sustained_{name}"], res[f"bacc_sustained_{name}"] = \
            _acc(instr[sus & m], grip[sus & m])
        res[f"frac_ticks_{name}"] = float(m.mean())
    rest_sus = np.isin(lab_state, [L.REST, L.BASELINE])
    p = out["p_raw"].to_numpy(float)
    res["fp_rate_windows_rest"] = float((p[rest_sus] >= p_thr).mean()) if rest_sus.any() else np.nan
    res["fp_rate_state_rest"] = float(grip[rest_sus].mean()) if rest_sus.any() else np.nan
    mi_sus = lab_state == L.MI
    res["tp_rate_windows_mi"] = float((p[mi_sus] >= p_thr).mean()) if mi_sus.any() else np.nan
    res["tp_rate_state_mi"] = float(grip[mi_sus].mean()) if mi_sus.any() else np.nan

    minutes = len(t) * step_s / 60
    flips = int((state[1:] != state[:-1]).sum())
    res["state_flips_per_min"] = flips / minutes if minutes else np.nan
    res["grip_entries_per_min"] = res["n_grip_segments"] / minutes if minutes else np.nan
    dropouts = int(((grip[:-1] == 1) & (grip[1:] == 0) & mi_sus[1:]).sum())
    res["n_grip_dropouts_in_mi"] = dropouts
    res["unwanted_transitions"] = res["n_fa"] + dropouts
    res["unwanted_transitions_per_min"] = res["unwanted_transitions"] / minutes if minutes else np.nan
    res["pct_uncertain"] = float(100 * (state == UNCERTAIN).mean())
    res["pct_uncertain_instructed"] = float(100 * (state[ins] == UNCERTAIN).mean()) if ins.any() \
        else np.nan
    lat = out["latency_ms"].to_numpy(float)
    res["compute_ms_mean"] = float(lat.mean())
    res["compute_ms_p95"] = float(np.percentile(lat, 95))
    res["compute_ms_max"] = float(lat.max())
    res["n_outputs"] = int(len(out))
    res["eval_minutes"] = float(minutes)
    return res


def public(res: dict) -> dict:
    """Metrics without the private event tables (JSON-serialisable)."""
    def conv(v):
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        if isinstance(v, tuple):
            return [conv(x) for x in v]
        return v
    return {k: conv(v) for k, v in res.items() if not k.startswith("_")}
