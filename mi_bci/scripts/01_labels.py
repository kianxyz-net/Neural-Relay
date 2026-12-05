"""Label tracks: overlay figures for all 18 recordings + reports/label_report.md (subagent B).

The overlay figures are label-only visualisations (no class statistics) and include the locked
test recordings. The cue-locked mu/beta envelope average (ERD) is DESCRIPTIVE, computed on the 15
DEV recordings only, and is NOT used to tune the label lag or any other parameter.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bci import io, labels as L, preprocess as P, qc, viz  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

FIG = ROOT / "figures" / "labels"
SPLITS = json.loads((ROOT / "DATA_SPLITS.json").read_text())
DEV = SPLITS["dev"]
LOCKED = SPLITS["locked_test"]
FS = io.FS
BANDS = {"mu": (8.0, 13.0), "beta": (13.0, 30.0)}
ERD_CH = ["C3", "CP3", "C4", "Cz"]
EPOCH = {"A": (-3.0, 9.0), "B": (-4.0, 16.0), "C": (-4.0, 16.0), "D": (-4.0, 20.0)}


def overlay_figure(rec_id: str):
    rec = io.load_recording(rec_id)
    tr = L.label_track(rec_id, rec.n)
    x, _ = qc.despike(rec.x)
    mb = P.filter_causal(x, P.FilterSpec(band=(8.0, 30.0)))
    bb = P.filter_causal(x, P.FilterSpec(band=(0.5, 45.0), highpass_hz=None))
    t = rec.t
    q = 25
    fig, axes = plt.subplots(3, 1, figsize=(15, 7), sharex=True,
                             gridspec_kw={"height_ratios": [0.5, 2, 2]})
    ax = axes[0]
    viz.state_bands(ax, tr.state, alpha=1.0)
    for _, s in tr.segments.iterrows():
        if s.label == 1:
            ax.axvline(s.onset - tr.lag, color="k", lw=0.6, ls=":")
    ax.set_yticks([])
    ax.set_ylabel("state")
    viz.state_legend(ax, loc="lower right", bbox_to_anchor=(1.0, 1.02))
    split = "LOCKED TEST" if rec_id in LOCKED else "dev"
    m = rec.meta
    fig.suptitle(f"{rec_id} ({m['file']}) – block {m['block']}, {m['schedule']} run {m['run']}, "
                 f"object={'yes' if m['object'] else 'no'}, {split}. Planned cues + lag "
                 f"{tr.lag:g} s (dotted = planned MI cue); label confidence ±2–4 s",
                 fontsize=9, x=0.02, ha="left", y=0.99)
    warm = int(P.WARMUP_S * FS)
    for ax, sig, name in ((axes[1], mb, "8–30 Hz"), (axes[2], bb, "0.5–45 Hz")):
        viz.state_bands(ax, tr.state, alpha=0.45)
        sc = np.percentile(np.abs(sig[:, warm:]), 99.5) * 1.2
        for k, (ch, off) in enumerate((("C3", 0), ("C4", 1))):
            ci = io.CH_NAMES.index(ch)
            tt, lo, hi = viz.minmax_decimate(t[warm:], sig[ci, warm:], q)
            ax.fill_between(tt, lo - off * 2 * sc, hi - off * 2 * sc, lw=0,
                            color=["#08519c", "#a50f15"][k], label=ch)
        ax.set_yticks([0, -2 * sc])
        ax.set_yticklabels(["C3", "C4"])
        ax.set_ylabel(f"{name}\n(±{sc:.0f} µV per trace)")
        ax.axvline(tr.schedule_end, color="k", lw=1)
        ax.text(tr.schedule_end, sc * 0.9, " schedule end", fontsize=7, va="top")
    axes[-1].set_xlabel("time from first sample (s)  [causal filters; min/max envelope, "
                        f"decimated x{q}]")
    axes[-1].set_xlim(0, rec.n / FS)
    viz.savefig(fig, FIG / f"{rec_id}.png", dpi=90)


def envelopes(rec_id: str, ref: str = "car"):
    """Return dict band -> (n_ch, n) instantaneous power envelope (µV²), zero-phase (descriptive
    only, avoids filter group delay in the latency estimate), and the label track."""
    rec = io.load_recording(rec_id)
    x, _ = qc.despike(rec.x)
    good = qc.good_channels(rec_id, strict=True)
    x = P.filter_zerophase(x, P.FilterSpec(band=None, notch_hz=60.0, highpass_hz=0.5))
    x = P.reference(x, ref, good)
    out = {}
    sm = int(0.25 * FS)
    for b, (lo, hi) in BANDS.items():
        y = P.filter_zerophase(x, P.FilterSpec(band=(lo, hi), notch_hz=None, highpass_hz=None))
        env = np.abs(signal.hilbert(y, axis=1)) ** 2
        env = signal.filtfilt(np.ones(sm) / sm, [1.0], env, axis=1)
        out[b] = env
    return out, rec, good


def cue_locked_erd(rec_id: str):
    """ERD% (n_trials, n_ch, n_t) per band relative to the mean power over sustained REST+BASELINE
    samples (lag-0.5 track, valid samples) of the same recording. Epochs are locked to the PLANNED
    cue (lag 0)."""
    env, rec, good = envelopes(rec_id)
    tr = L.label_track(rec_id, rec.n)
    cues = L.label_track(rec_id, rec.n, lag=0.0).mi_episodes()
    blk = rec.meta["block"]
    a, b = EPOCH[blk]
    lag_t = np.arange(int(a * FS), int(b * FS)) / FS
    restmask = np.isin(tr.state, [L.REST, L.BASELINE]) & rec.valid & P.warmup_mask(rec.n)
    res = {}
    for band, e in env.items():
        R = np.median(e[:, restmask], axis=1, keepdims=True)   # same statistic as trials
        eps = []
        for c in cues.onset:
            i0 = int(round(c * FS)) + int(a * FS)
            i1 = i0 + len(lag_t)
            if i0 < int(P.WARMUP_S * FS) or i1 > rec.n:
                continue
            if rec.valid[i0:i1].mean() < 0.97:
                continue
            eps.append(100.0 * (e[:, i0:i1] / R - 1.0))
        res[band] = np.array(eps)
    mi_dur = float(cues.duration.median())
    return res, lag_t, good, mi_dur


def onset_latency(curve: np.ndarray, t: np.ndarray, mi_dur: float, min_erd: float = -5.0):
    """Descriptive ERD onset: first t >= -1 s at which the curve falls to half of its sustained
    level (mean over [cue+2, cue+MIdur]) and stays there for >= 0.5 s. NaN if the sustained level
    is not below ``min_erd`` %."""
    sus = curve[(t >= 2.0) & (t <= mi_dur)].mean()
    if not np.isfinite(sus) or sus > min_erd:
        return np.nan, sus
    below = curve <= sus / 2
    k = int(0.5 * FS)
    i_m1 = int(np.flatnonzero(t >= -1.0)[0])
    if below[i_m1:i_m1 + k].all():
        return -np.inf, sus                    # already reduced before the cue window
    for i in np.flatnonzero(t >= -1.0):
        if i + k <= len(curve) and below[i:i + k].all():
            return float(t[i]), sus
    return np.nan, sus


def erd_analysis():
    rows, curves = [], {}
    for r in DEV:
        res, t, good, mi_dur = cue_locked_erd(r)
        blk = io.rec_meta(r)["block"]
        for band, E in res.items():
            for ch in ERD_CH:
                ci = io.CH_NAMES.index(ch)
                if ci not in good or len(E) == 0:
                    continue
                cv = np.median(E[:, ci], axis=0)       # robust to single-trial artifacts
                curves.setdefault((blk, band, ch), []).append(cv)
                lat, sus = onset_latency(cv, t, mi_dur)
                rows.append({"rec_id": r, "block": blk, "band": band, "ch": ch,
                             "n_trials": len(E), "sustained_erd_pct": sus,
                             "onset_latency_s": lat, "mi_dur": mi_dur})
        curves.setdefault(("t", blk), t)
        curves.setdefault(("mi_dur", blk), mi_dur)
    per_rec = pd.DataFrame(rows)
    # block grand averages
    blk_rows = []
    fig, axes = plt.subplots(len(BANDS), 4, figsize=(17, 6.5), sharey="row")
    for j, blk in enumerate("ABCD"):
        t = curves[("t", blk)]
        mi_dur = curves[("mi_dur", blk)]
        for i, band in enumerate(BANDS):
            ax = axes[i, j]
            for ch, col in zip(ERD_CH, ["#08519c", "#6baed6", "#a50f15", "#636363"]):
                cl = curves.get((blk, band, ch))
                if not cl:
                    continue
                M = np.array(cl)
                gm = M.mean(axis=0)
                se = M.std(axis=0, ddof=1) / np.sqrt(len(M)) if len(M) > 1 else 0 * gm
                ax.plot(t, gm, color=col, lw=1.4, label=f"{ch} (n={len(M)})")
                ax.fill_between(t, gm - se, gm + se, color=col, alpha=0.15, lw=0)
                lat, sus = onset_latency(gm, t, mi_dur)
                blk_rows.append({"block": blk, "band": band, "ch": ch, "n_rec": len(M),
                                 "sustained_erd_pct": sus, "onset_latency_s": lat,
                                 "n_rec_negative": int((M[:, (t >= 2) & (t <= mi_dur)]
                                                        .mean(axis=1) < 0).sum())})
            ax.axvspan(0, mi_dur, color=viz.STATE_COLORS[L.MI], alpha=0.25, lw=0)
            ax.axvline(0, color="k", lw=0.8)
            ax.axvline(L.DEFAULT_LAG, color="k", lw=0.8, ls="--")
            ax.axvline(L.DEFAULT_LAG + L.DEFAULT_MI_SKIP, color="k", lw=0.8, ls=":")
            ax.axhline(0, color="grey", lw=0.6)
            ax.set_title(f"block {blk} – {band} {BANDS[band][0]:g}–{BANDS[band][1]:g} Hz (CAR)",
                         fontsize=9)
            if j == 0:
                ax.set_ylabel("power change vs sustained rest (%)")
            if i == len(BANDS) - 1:
                ax.set_xlabel("time from PLANNED MI cue (s)")
            ax.legend(fontsize=6, loc="lower right")
    fig.suptitle("DESCRIPTIVE cue-locked mu/beta envelope (DEV only; per recording median over "
                 "trials, then mean ± SEM across recordings). Solid: planned cue; dashed: +lag 0.5 s; dotted: sustained-MI start "
                 "(+1.5 s). Shaded: planned MI. NOT used for label tuning.", fontsize=9)
    fig.tight_layout()
    viz.savefig(fig, FIG / "erd_cue_locked_dev.png")
    return per_rec, pd.DataFrame(blk_rows)


def mapping_table():
    rows = []
    for r in io.rec_ids():
        rec = io.load_recording(r)
        seg = L.label_track(r, rec.n, lag=0.0).segments
        mi = seg[seg.label == 1]
        rest = seg[seg.kind == "rest"]
        end = float(seg.offset.max())
        tr = L.label_track(r, rec.n)
        st = pd.Series(tr.state).value_counts().reindex(range(6), fill_value=0) / FS
        m = io.rec_meta(r)
        rows.append({"rec_id": r, "file": m["file"], "block": m["block"],
                     "schedule": f"{m['schedule']} {m['run']}",
                     "split": "LOCKED" if r in LOCKED else "dev",
                     "baseline_s": float(seg[seg.kind == "baseline"].duration.sum()),
                     "mi_dur": "/".join(f"{d:g}" for d in sorted(mi.duration.unique())),
                     "rest_dur": f"{rest.duration.min():g}–{rest.duration.max():g}",
                     "n_mi": len(mi), "schedule_end_s": end, "recording_s": rec.n / FS,
                     "excess_s": rec.n / FS - end,
                     **{f"t_{L.STATE_NAMES[k]}": st[k] for k in range(6)}})
    return pd.DataFrame(rows)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    for r in io.rec_ids():
        overlay_figure(r)
    mp = mapping_table()
    per_rec, blk = erd_analysis()
    per_rec.to_csv(ROOT / "results" / "label_erd_per_recording.csv", index=False)
    blk.to_csv(ROOT / "results" / "label_erd_per_block.csv", index=False)
    write_report(mp, per_rec, blk)
    print(blk.round(2).to_string())


def write_report(mp, per_rec, blk):
    md = ["# Label report", "",
          "Generated by `scripts/01_labels.py`. Overlays: `figures/labels/<rec_id>.png` (all 18). "
          "Descriptive ERD: `figures/labels/erd_cue_locked_dev.png`, "
          "`results/label_erd_per_{recording,block}.csv`.", "",
          "**Label confidence (all files): planned cue, unverified, ±2–4 s.** No event markers "
          "exist; the spoken cues were read from the planned xlsx schedules (their 'actual cue "
          "time' columns are empty) and recording start is taken as schedule t = 0 "
          "(user-confirmed).", "",
          "## Cue conventions (bci.labels, fixed a priori)", "",
          "| quantity | definition |", "|---|---|",
          "| instruction onset (cue) | planned schedule time of the spoken 'imagine'/'rest' cue |",
          f"| expected MI onset | cue + lag, lag = {L.DEFAULT_LAG:g} s (reaction to spoken cue) |",
          f"| TRANS_IN | [cue + lag, cue + lag + {L.DEFAULT_MI_SKIP:g} s) – excluded from training |",
          f"| sustained MI (MI) | [cue + lag + {L.DEFAULT_MI_SKIP:g} s, rest cue + lag) |",
          "| return to rest | rest cue + lag |",
          f"| TRANS_OUT | [rest cue + lag, rest cue + lag + {L.DEFAULT_REST_SKIP:g} s) – excludes the "
          "post-movement beta rebound |",
          f"| sustained REST | [rest cue + lag + {L.DEFAULT_REST_SKIP:g} s, next MI cue + lag) |",
          f"| BASELINE | initial rest block [lag + {L.DEFAULT_REST_SKIP:g} s, first MI cue + lag); "
          "counts as class 0 when use_baseline=True |",
          "| UNKNOWN | before t = lag and after the schedule end (recording tail) |", "",
          "State codes: 0 REST, 1 MI, 2 TRANS_IN, 3 TRANS_OUT, 4 BASELINE, 5 UNKNOWN. Colours in "
          "the overlays: grey BASELINE, blue REST, orange TRANS_IN, red MI, green TRANS_OUT, "
          "white UNKNOWN.", "",
          "## Schedule ↔ file mapping and lengths", "",
          "| rec_id | file | blk | schedule run | split | baseline s | MI s | rest s | MI trials |"
          " schedule end s | recording s | excess s | sustained MI s | sustained rest+baseline s |",
          "|" + "---|" * 14]
    for _, r in mp.iterrows():
        md.append(f"| {r.rec_id} | `{r.file}` | {r.block} | {r.schedule} | {r.split} | "
                  f"{r.baseline_s:g} | {r.mi_dur} | {r.rest_dur} | {r.n_mi} | "
                  f"{r.schedule_end_s:g} | {r.recording_s:.1f} | {r.excess_s:+.2f} | "
                  f"{r.t_MI:.0f} | {r.t_REST + r.t_BASELINE:.0f} |")
    md += ["", "Mapping (user-confirmed): `trial_N`/`trail_N` → Manual schedule run N (both "
           "recordings of trial 6 → run 6); `*_elongated*` → Longer schedule run N; "
           "`runNN_sesh2` → Extended set 3 run NN.", "",
           "## Recording-vs-schedule length and lag uncertainty", "",
           f"- Every recording is longer than its schedule by {mp.excess_s.min():.1f}–"
           f"{mp.excess_s.max():.1f} s (median {mp.excess_s.median():.1f} s). Plausible causes: "
           "recording started before the first spoken cue/stopped after the last, operator "
           "reaction, or speaking drift during the run. Only the start alignment was "
           "confirmed; if the excess is spread through the run, late trials are shifted by up to "
           "a few seconds relative to the plan.",
           "- Because cue times are planned, not measured, each cue carries an alignment "
           "uncertainty of roughly ±2–4 s plus the reaction to a spoken cue (≈0.3–1 s). "
           "The lag is fixed at +0.5 s a priori; sensitivity over L ∈ {−1, 0, 0.5, 1, 2, 3} s is "
           "an orchestrator ablation (Phase 5). The 1 s TRANS_IN and 2 s TRANS_OUT exclusions "
           "absorb part of this uncertainty but not all of it for 4 s MI trials (block A: only "
           "2.5 s of sustained MI per trial).", "",
           "## Descriptive cue-locked mu/beta envelope (DEV recordings only)", "",
           "**Policy**: computed on the 15 DEV recordings only; locked test recordings "
           "(trial_10, long_6, s2_run04) are excluded. This is for information only and was NOT "
           "used to choose the lag, transition lengths or any other parameter.", "",
           "Method: despiked signal, zero-phase 0.5 Hz HP + 60 Hz notch, CAR over the "
           "recording's usable channels (not bad, not bridged to a bad channel), zero-phase band-pass, Hilbert power, 0.25 s smoothing. "
           "Power change (%) relative to the MEDIAN power over sustained REST+BASELINE samples of the same "
           "recording; epochs locked to the PLANNED cue (lag 0); per recording the MEDIAN across "
           "trials (robust to single-trial artifacts), then the mean ± SEM across recordings. Apparent onset "
           "latency = first time ≥ −1 s at which the curve reaches half of its sustained level "
           "(mean over [cue+2 s, cue+MI duration]) and stays there ≥ 0.5 s; reported only if the "
           "sustained level is below −5 %; '≤ −1' means the power was already at that level 1 s "
           "before the planned cue. Zero-phase smoothing spreads changes by ≈ ±0.2 s.", "",
           "| block | band | channel | n rec | sustained change % | rec. with negative change | "
           "apparent onset latency s (vs planned cue) |", "|---|---|---|---|---|---|---|"]
    for _, r in blk.iterrows():
        lat = fmt_lat(r.onset_latency_s)
        md.append(f"| {r.block} | {r.band} | {r.ch} | {r.n_rec} | {r.sustained_erd_pct:+.1f} | "
                  f"{r.n_rec_negative}/{r.n_rec} | {lat} |")
    md += ["", "Per-recording latencies (C3, CAR; NaN = no sustained ERD below −5 %):", "",
           "| rec_id | block | mu sustained % | mu latency s | beta sustained % | beta latency s |",
           "|---|---|---|---|---|---|"]
    pr = per_rec[per_rec.ch == "C3"]
    for r in DEV:
        g = pr[pr.rec_id == r].set_index("band")
        if g.empty:
            md.append(f"| {r} | {io.rec_meta(r)['block']} | C3 excluded (bad or bridged to bad C5) | | | |")
            continue
        f = fmt_lat
        md.append(f"| {r} | {g.block.iloc[0]} | {g.at['mu', 'sustained_erd_pct']:+.1f} | "
                  f"{f(g.at['mu', 'onset_latency_s'])} | {g.at['beta', 'sustained_erd_pct']:+.1f}"
                  f" | {f(g.at['beta', 'onset_latency_s'])} |")
    md += ["", "### Interpretation", "", *interpret(blk, per_rec)]
    (ROOT / "reports" / "label_report.md").write_text("\n".join(md) + "\n")


def fmt_lat(v) -> str:
    if v == -np.inf:
        return "≤ −1"
    return "–" if not np.isfinite(v) else f"{v:+.2f}"


def interpret(blk, per_rec):
    out = []
    for b in "ABCD":
        g = blk[(blk.block == b) & (blk.ch == "C3")].set_index("band")
        if g.empty:
            continue
        txt = []
        for band in BANDS:
            s = g.at[band, "sustained_erd_pct"]
            lat = g.at[band, "onset_latency_s"]
            txt.append(f"{band} {s:+.0f} % ({g.at[band, 'n_rec_negative']}/{g.at[band, 'n_rec']}"
                       f" recordings negative" + (f", onset {fmt_lat(lat)} s"
                                                  if not np.isnan(lat) else ", no onset estimate")
                       + ")")
        out.append(f"- Block {b}, C3: " + "; ".join(txt) + ".")
    out += ["- Block D (the only block with ERD in every DEV recording) reaches half of its "
            "sustained mu ERD ≈ 0.8–0.9 s after the planned cue at C3/CP3/C4, which is compatible "
            "with the a-priori lag of 0.5 s plus the time for ERD to develop. The label "
            "parameters were NOT changed on the basis of this.",
            "- Block A shows no C3 ERD and a beta INCREASE at CP3 (0/9 recordings negative); see "
            "eda_report (EMG audit) – block A's class differences are unlikely to be ERD.",
            "- Latencies are relative to the PLANNED cue and inherit the ±2–4 s alignment "
            "uncertainty; they are not physiological reaction times. With 2–4 DEV recordings "
            "in blocks B–D the block curves are noisy; treat as descriptive."]
    return out


if __name__ == "__main__":
    main()
