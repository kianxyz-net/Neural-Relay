"""Event-level figure + timestamped event table for the LOCKED test (visualisation only).

  .venv/bin/python scripts/91_final_test_events.py

The per-tick decoder outputs of the locked test were not saved by scripts/90_final_test.py, so
they are regenerated here by replaying the FROZEN primary model (sha256 checked against
results/final_test/summary.json) with its FROZEN decision layer, through the same Decoder,
scored on the same span (t > 15 s). Nothing is fitted or tuned. The script asserts that the
regenerated counts equal the locked results/final_test/online.csv before writing anything.

Outputs (results/final_test/): events_<rec>.csv, ticks_<rec>.csv.gz,
figures/events_<model>.png
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bci import io, labels as L  # noqa: E402
from bci.online import decision as Dm, metrics as M  # noqa: E402
from bci.online.decoder import Decoder  # noqa: E402
from bci.online.replay import prep_from_side  # noqa: E402
from bci.online.sources import CsvReplaySource  # noqa: E402
from bci.online.tuning import CALIB_END_S  # noqa: E402

ROOT = io.ROOT
FT = ROOT / "results" / "final_test"
NAME = "csp_erd_8-20"
RECS = ["long_6", "s2_run04"]
TITLES = {"long_6": "long_6 (Session 1, no object)", "s2_run04": "s2_run04 (Session 2)"}

C_MI = "#dbe7f7"       # instructed imagery band
C_P = "#2a5bd7"        # probability line
C_GRIP = "#e8710a"     # decoder GRIP state
C_UNC = "#b0b0b0"      # UNCERTAIN (bad quality)
C_HIT = "#1b8a3a"
C_MISS = "#6b6b6b"
C_FA = "#c2185b"
INK, MUTED = "#222222", "#666666"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def replay(model, side, rec):
    prep = prep_from_side(side)
    dec = Decoder(model, prep, side["win_s"], side["step_s"], decision={"type": "threshold"},
                  quality=side.get("quality"))
    src, outs = CsvReplaySource(rec, chunk=64), []
    while (r := src.read()) is not None:
        outs += dec.push(*r)
    outs += dec.finalize()
    df = pd.DataFrame([o.to_dict() for o in outs])
    df = df[df["t"] > CALIB_END_S].reset_index(drop=True)
    layer = Dm.build(side["decision"])
    st, ps = [], []
    for p, ok, t in zip(df["p_raw"], df["quality_ok"], df["t"]):
        s, state = layer.update(float(p), bool(ok), float(t))
        ps.append(s); st.append(state)
    return df.assign(state=st, p_smooth=ps)


def runs(t, mask, step):
    out, i, n = [], 0, len(t)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((t[i], t[j] + step))
            i = j + 1
        else:
            i += 1
    return out


def tick_confusion(out, track):
    """Sustained instructed ticks only (MI from cue+1.5 s, rest from rest cue+2.5 s, as in
    training labels): instructed MI/rest x decoder GRIP / not GRIP."""
    e = np.clip(out["sample_end"].to_numpy(int), 0, len(track.state) - 1)
    lab = track.state[e]
    grip = out["state"].to_numpy() == "GRIP"
    mi, rest = lab == L.MI, lab == L.REST
    return {"MI_grip": int((mi & grip).sum()), "MI_not": int((mi & ~grip).sum()),
            "rest_grip": int((rest & grip).sum()), "rest_not": int((rest & ~grip).sum())}


def main():
    summ = json.loads((FT / "summary.json").read_text())
    mpath = ROOT / "models" / f"{NAME}.joblib"
    assert sha(mpath) == summ["meta"][f"model_{NAME}_sha256"], "model changed since locked test"
    model = joblib.load(mpath)
    side = json.loads(mpath.with_suffix(".json").read_text())
    locked = pd.read_csv(FT / "online.csv")
    locked = locked[locked["set"] == NAME].set_index("rec_id")
    step = side["step_s"]
    on_thr, off_thr = side["decision"]["params"]["on"], side["decision"]["params"]["off"]

    results = {}
    for rec in RECS:
        out = replay(model, side, rec)
        track = L.label_track(rec, io.load_recording(rec).n)
        res = M.evaluate(out, track, step)
        lk = locked.loc[rec]
        for k in ("n_hits", "n_episodes", "n_fa"):
            assert int(res[k]) == int(lk[k]), (rec, k, res[k], lk[k])
        assert abs(res["latency_median_s"] - lk["latency_median_s"]) < 1e-9
        results[rec] = (out, track, res)
        # timestamped event table
        rows = []
        for _, e in res["_episodes"].iterrows():
            rows.append({"event": "imagery cue", "trial": len(rows) + 1,
                         "cue_s": round(e["cue"], 2), "rest_cue_s": round(e["rest_cue"], 2),
                         "outcome": "HIT" if e["hit"] else "MISS",
                         "grip_on_s": round(e["detect_time"], 2) if e["hit"] else None,
                         "latency_s": round(e["latency"], 2) if e["hit"] else None,
                         "grip_off_s": round(e.get("deact_time", np.nan), 2) if e["hit"] else None})
        for f in res["_fa"]:
            rows.append({"event": "false activation", "trial": None, "cue_s": None,
                         "rest_cue_s": None, "outcome": "FALSE", "grip_on_s": round(f["onset"], 2),
                         "latency_s": None, "grip_off_s": round(f["offset"], 2)})
        ev = pd.DataFrame(rows)
        ev.to_csv(FT / f"events_{rec}.csv", index=False)
        out[["t", "p_raw", "p_smooth", "state", "quality_ok"]].to_csv(
            FT / f"ticks_{rec}.csv.gz", index=False)
        print(f"\n=== {rec}  ({res['n_hits']}/{res['n_episodes']} hits, {res['n_fa']} FA, "
              f"{res['rest_minutes']:.2f} rest min) ===")
        print(ev.to_string(index=False))
        print("tick confusion (sustained ticks):", tick_confusion(out, track))

    plot(results, on_thr, off_thr, step)


def plot(results, on_thr, off_thr, step, title=None, path=None):
    fig, axes = plt.subplots(len(results), 1, figsize=(17, 4.6 * len(results)))
    for ax, (rec, (out, track, res)) in zip(np.atleast_1d(axes), results.items()):
        t = out["t"].to_numpy()
        seg = track.segments
        t_end = min(track.schedule_end + 5, t[-1])
        # instructed imagery periods (cue -> rest cue, lag-shifted schedule)
        for _, s in seg[seg["label"] == 1].iterrows():
            ax.axvspan(s["onset"], s["offset"], ymin=0.14, ymax=1, color=C_MI, lw=0, zorder=0)
        # probability + thresholds
        ax.plot(t, out["p_smooth"], color=C_P, lw=1.4, zorder=3)
        ax.axhline(on_thr, color=INK, lw=0.8, ls="--", zorder=2)
        ax.axhline(off_thr, color=INK, lw=0.8, ls=":", zorder=2)
        ax.text(t_end + 1, on_thr, f"on {on_thr}", va="center", fontsize=8, color=MUTED)
        ax.text(t_end + 1, off_thr, f"off {off_thr}", va="center", fontsize=8, color=MUTED)
        # decoder state strip
        st = out["state"].to_numpy()
        for a, b in runs(t, st == "GRIP", step):
            ax.axvspan(a, b, ymin=0.0, ymax=0.09, color=C_GRIP, lw=0, zorder=1)
        for a, b in runs(t, st == "UNCERTAIN", step):
            ax.axvspan(a, b, ymin=0.0, ymax=0.09, color=C_UNC, lw=0, zorder=1)
        # events
        for _, e in res["_episodes"].iterrows():
            if e["hit"]:
                ax.plot(e["detect_time"], 1.04, marker="v", ms=9, color=C_HIT, zorder=5,
                        clip_on=False)
                ax.text(e["detect_time"], 1.10, f"+{e['latency']:.1f}s", ha="center",
                        fontsize=7.5, color=INK, clip_on=False)
            else:
                ax.plot(e["cue"] + 0.5 * (e["rest_cue"] - e["cue"]), 1.04, marker="x", ms=9,
                        mew=2, color=C_MISS, zorder=5, clip_on=False)
                ax.text(e["cue"] + 0.5 * (e["rest_cue"] - e["cue"]), 1.10, "miss",
                        ha="center", fontsize=7.5, color=INK, clip_on=False)
        for f in res["_fa"]:
            ax.plot(f["onset"], 1.04, marker="X", ms=10, color=C_FA, zorder=5, clip_on=False)
            ax.text(f["onset"], 1.10, f"FA {f['onset']:.0f}s", ha="center", fontsize=7.5,
                    color=INK, clip_on=False)
        ax.set_xlim(t[0], t_end)
        ax.set_ylim(-0.12, 1.0)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_ylabel("P(grip), smoothed", color=INK)
        ax.set_xlabel("time from recording start (s)")
        ax.set_xticks(np.arange(np.ceil(t[0] / 20) * 20, t_end, 20))
        ax.grid(axis="x", color="#e6e6e6", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_title(f"{TITLES.get(rec, rec)}:  {res['n_hits']}/{res['n_episodes']} imagery "
                     f"periods detected,  {res['n_fa']} false activation(s) in "
                     f"{res['rest_minutes']:.1f} min of rest,  median latency "
                     f"{res['latency_median_s']:.1f} s", loc="left", fontsize=11, pad=26,
                     color=INK)
    handles = [Patch(color=C_MI, label="instructed IMAGINE GRIP (cue → rest cue)"),
               Line2D([], [], color=C_P, lw=1.6, label="decoder probability (smoothed)"),
               Patch(color=C_GRIP, label="decoder state = GRIP (bottom strip)"),
               Patch(color=C_UNC, label="UNCERTAIN (bad signal quality)"),
               Line2D([], [], marker="v", ls="", color=C_HIT, ms=9, label="hit (latency from cue)"),
               Line2D([], [], marker="x", ls="", color=C_MISS, mew=2, ms=9, label="missed period"),
               Line2D([], [], marker="X", ls="", color=C_FA, ms=10, label="false activation")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(title or ("LOCKED TEST, frozen primary decoder (power-drop CSP, 8–20 Hz) replayed "
                           "as a live stream; never used for training or tuning"), fontsize=12, x=0.01,
                 ha="left", color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    p = Path(path) if path else FT / "figures" / f"events_{NAME}.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    print("\nfigure:", p)


if __name__ == "__main__":
    main()
