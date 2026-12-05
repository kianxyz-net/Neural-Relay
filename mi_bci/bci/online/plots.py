"""Whole-recording timeline figure for a replay (multi-row, ~60 s per row)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .. import labels as L  # noqa: E402

C_MI, C_TRANS, C_UNC, C_GRIP, C_CAND = "#4caf50", "#c8e6c9", "#ffb74d", "#d32f2f", "#f8bbd0"


def _runs(t, mask, step):
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return [(t[s], (t[e] if e < len(t) else t[-1] + step))
            for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0])]


def timeline(out: pd.DataFrame, track: L.LabelTrack, res: dict, path, title: str = "",
             on_thr: float | None = None, off_thr: float | None = None, row_s: float = 60.0,
             step_s: float = 0.25):
    t = out["t"].to_numpy(float)
    t_max = max(float(t[-1]) + step_s, track.schedule_end)
    n_rows = int(np.ceil(t_max / row_s))
    fig, axes = plt.subplots(n_rows, 1, figsize=(16, 2.6 * n_rows + 0.8), squeeze=False)
    seg = track.segments
    state = out["state"].to_numpy()
    p_raw = out["p_raw"].to_numpy(float)
    p_s = pd.to_numeric(out["p_smooth"], errors="coerce").to_numpy(float)
    eps = res.get("_episodes", pd.DataFrame())
    fa = res.get("_fa", [])
    for r in range(n_rows):
        ax = axes[r, 0]
        a, b = r * row_s, (r + 1) * row_s
        # ground truth strip (y in [-0.32,-0.12]) and MI shading
        for _, s in seg.iterrows():
            if s["offset"] < a or s["onset"] > b:
                continue
            if s["label"] == 1:
                ax.axvspan(s["onset"], s["offset"], color=C_MI, alpha=0.12, lw=0)
                ax.fill_between([s["onset"], s["onset"] + track.mi_skip], -0.32, -0.12,
                                color=C_TRANS, lw=0)
                ax.fill_between([s["onset"] + track.mi_skip, s["offset"]], -0.32, -0.12,
                                color=C_MI, lw=0)
        # predicted state strip (y in [-0.6,-0.4])
        m = (t >= a - step_s) & (t <= b)
        for st, col in (("GRIP", C_GRIP), ("CANDIDATE", C_CAND), ("UNCERTAIN", C_UNC)):
            for t_on, t_off in _runs(t, m & (state == st), step_s):
                ax.fill_between([t_on, t_off], -0.6, -0.4, color=col, lw=0)
                if st == "UNCERTAIN":
                    ax.axvspan(t_on, t_off, color=C_UNC, alpha=0.18, lw=0)
        ax.plot(t[m], p_raw[m], color="0.55", lw=0.7, label="p_raw")
        ax.plot(t[m], p_s[m], color="#1565c0", lw=1.4, label="p_smooth")
        if on_thr is not None:
            ax.axhline(on_thr, color="#1565c0", ls="--", lw=0.8)
        if off_thr is not None and off_thr != on_thr:
            ax.axhline(off_thr, color="#1565c0", ls=":", lw=0.8)
        # detections and latencies
        if len(eps):
            for _, e in eps.iterrows():
                if e["hit"] and a <= e["detect_time"] < b:
                    ax.annotate(f"+{e['latency']:.1f}s", (e["detect_time"], 1.02),
                                fontsize=7, color="#2e7d32", ha="left", va="bottom")
                    ax.plot([e["cue"], e["detect_time"]], [1.0, 1.0], color="#2e7d32", lw=1.5)
                    ax.plot(e["detect_time"], 1.0, "v", color="#2e7d32", ms=5)
                elif not e["hit"] and a <= e["cue"] < b:
                    ax.text(e["cue"], 1.02, "miss", fontsize=7, color="0.3", va="bottom")
        for f in fa:
            if a <= f["onset"] < b:
                ax.plot(f["onset"], 1.0, "x", color=C_GRIP, ms=7, mew=2)
                ax.text(f["onset"], 0.92, "FA", fontsize=7, color=C_GRIP, va="top")
        ax.set_xlim(a, b)
        ax.set_ylim(-0.65, 1.15)
        ax.set_yticks([-0.5, -0.22, 0, 0.5, 1])
        ax.set_yticklabels(["pred", "truth", "0", "0.5", "1"], fontsize=7)
        ax.tick_params(axis="x", labelsize=7)
        if r == 0:
            ax.legend(loc="upper right", fontsize=7, ncol=2, framealpha=0.8)
    axes[-1, 0].set_xlabel("time from recording start (s)")
    from matplotlib.patches import Patch
    handles = [Patch(color=C_MI, label="instructed MI (sustained)"),
               Patch(color=C_TRANS, label="MI transition"), Patch(color=C_GRIP, label="GRIP"),
               Patch(color=C_CAND, label="CANDIDATE"), Patch(color=C_UNC, label="UNCERTAIN")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8, frameon=False)
    hr, lat = res.get("hit_rate", np.nan), res.get("latency_median_s", np.nan)
    fig.suptitle(f"{title}  hit {hr:.2f}  FA/min {res.get('fa_per_min', np.nan):.2f}  "
                 f"median latency {lat:.2f}s  (dashed = on, dotted = off threshold; "
                 f"x = false activation)", fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
