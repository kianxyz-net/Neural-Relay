"""Dataset inventory -> results/inventory.csv + reports/inventory.md (subagent B).

Label-free; includes the locked test recordings (only file / timing / channel-QC facts).
Raw files are read only through bci.io (never modified).
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bci import io, labels as L, qc  # noqa: E402

TZ = ZoneInfo("America/Los_Angeles")
DOWNLOADS = Path.home() / "Downloads"
SPLITS = json.loads((ROOT / "DATA_SPLITS.json").read_text())
LOCKED = set(SPLITS["locked_test"])
LABEL_CONF = "planned cue, unverified, ±2–4 s"

# Issues known before this script (plan-mode inspection, PLAN.md §1); QC verdicts are separate.
KNOWN = {
    "trial_1": "C3 tracks C5 (r≈0.9, bridge?)",
    "trial_2": "FC3 bad; C3 tracks C5",
    "trial_3": "FC3 floating ≈ +187 mV; C3 tracks C5",
    "trial_4": "C3 tracks C5",
}
C5_NOTE = "C5 often bad (9/18 files at inventory)"


def fmt_local(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, TZ).strftime("%Y-%m-%d %H:%M:%S %Z")


def schedule_stats(rec_id: str) -> dict:
    seg = L.label_track(rec_id, n_samples=10, lag=0.0).segments
    mi = seg[seg.label == 1]
    rest = seg[(seg.label == 0) & (seg.kind == "rest")]
    base = seg[seg.kind == "baseline"]
    return {
        "baseline_s": float(base.duration.sum()),
        "rest_total_s": float(rest.duration.sum()),
        "rest_range_s": f"{rest.duration.min():g}–{rest.duration.max():g}",
        "mi_total_s": float(mi.duration.sum()),
        "mi_dur_s": "/".join(f"{d:g}" for d in sorted(mi.duration.unique())),
        "n_mi_trials": int(len(mi)),
        "schedule_end_s": float(seg.offset.max()),
    }


def main():
    man = json.loads(io.MANIFEST.read_text())
    metrics = pd.concat([qc.channel_metrics(io.load_recording(r)) for r in io.rec_ids()],
                        ignore_index=True)
    verd = qc.channel_verdicts(metrics)
    rows = []
    for r in io.rec_ids():
        rec = io.load_recording(r)
        m = io.rec_meta(r)
        inf = rec.info
        v = verd[verd.rec_id == r]
        bad = v[v.verdict == "bad"].ch_name.tolist()
        sus = v[v.verdict == "suspicious"].ch_name.tolist()
        det = "; ".join([f"BAD {c}" for c in bad] + [f"susp {c}" for c in sus]) or "none"
        sch = schedule_stats(r)
        dl = DOWNLOADS / m["file"]
        dup = "byte-identical" if dl.exists() and io.sha256(dl) == man[r]["sha256"] else \
            ("DIFFERENT" if dl.exists() else "absent")
        rows.append({
            "filename": m["file"], "rec_id": r, "block": m["block"], "session": m["session"],
            "schedule": m["schedule"], "run": m["run"], "object": m["object"],
            "split": "LOCKED_TEST" if r in LOCKED else "dev",
            "start_local": fmt_local(rec.t0_unix),
            "end_local": fmt_local(rec.t0_unix + inf["wall_duration_s"]),
            "wall_duration_s": round(inf["wall_duration_s"], 2), "rows": inf["rows"],
            "grid_samples": inf["grid_samples"],
            "effective_rate_hz": round(inf["effective_rate_hz"], 2), "nominal_fs": io.FS,
            "glitch_rows": inf["glitch_rows"], "missing_frac": round(inf["missing_frac"], 4),
            "gaps_gt3": inf["gap_runs_gt_maxinterp"], "longest_gap": inf["longest_gap_samples"],
            "max_drift_ms": round(inf["drift_maxabs_ms"], 2),
            **sch,
            "excess_s": round(rec.n / io.FS - sch["schedule_end_s"], 2),
            "available_channels": ",".join(io.CH_NAMES),
            "good_channels": ",".join(v[v.verdict == "good"].ch_name),
            "known_issues": KNOWN.get(r, ""),
            "detected_issues": det,
            "label_confidence": LABEL_CONF,
            "downloads_copy": dup,
            "sha256": man[r]["sha256"][:12],
            "acq_filter_flag": m.get("acq_filter_flag"),
        })
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "inventory.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)

    # excluded file
    exc = io.dataset_config().get("excluded", [])
    exc_rows = []
    for e in exc:
        p = Path(e["file"])
        if p.exists():
            ts, vals = io.read_raw_csv(p)          # read-only, for the inventory only
            exc_rows.append(f"| `{p.name}` | {len(ts)} | {ts[-1] - ts[0]:.1f} | "
                            f"{fmt_local(ts[0])} | {io.sha256(p)[:12]} | {e['reason']} |")
        else:
            exc_rows.append(f"| `{p.name}` | – | – | – | missing | {e['reason']} |")

    # trial 6a / 6b relationship
    a, b = df.set_index("rec_id").loc[["trial_6a", "trial_6b"]].to_dict("index").values()
    ra, rb = io.load_recording("trial_6a"), io.load_recording("trial_6b")
    gap_s = rb.t0_unix - (ra.t0_unix + ra.info["wall_duration_s"])
    start_diff = rb.t0_unix - ra.t0_unix
    nmin = min(ra.n, rb.n)
    cc = np.corrcoef(np.diff(ra.x[0, :nmin]), np.diff(rb.x[0, :nmin]))[0, 1]

    # extra files in Downloads that are not dataset files
    dl_csv = sorted(p.name for p in DOWNLOADS.glob("*.csv")) if DOWNLOADS.exists() else []
    known_files = set(df.filename) | {Path(e["file"]).name for e in exc}
    other = [f for f in dl_csv if f not in known_files]

    md = ["# Dataset inventory", "",
          "Generated by `scripts/00_inventory.py` (machine-readable: `results/inventory.csv`). "
          "All raw files are read-only and are accessed only via `bci.io`. Start times are "
          "Pi wall-clock (`time.time()`) of the first sample, shown in America/Los_Angeles.",
          "", f"- Recordings: {len(df)} (dev {int((df.split == 'dev').sum())}, locked test "
          f"{int((df.split != 'dev').sum())}: {', '.join(sorted(LOCKED))}). The locked test files "
          "appear here only with label-free facts.",
          "- Channels: all files store 8 channels (header lists ch1..ch16, only 8 values per row): "
          + ", ".join(f"{i}={c}" for i, c in enumerate(io.CH_NAMES))
          + ". Reference: right mastoid; bias: left mastoid; mains 60 Hz.",
          f"- Label confidence for every file: **{LABEL_CONF}** (no markers were recorded; "
          "labels are the planned xlsx schedule with recording start = schedule t=0).",
          "- Detected issues are the rule-based channel verdicts from `bci.qc` "
          "(see `reports/qc_report.md`, `config/channel_quality.yaml`).", ""]
    md += ["## Files, blocks and timing", "",
           "| rec_id | file | blk | sess | schedule/run | object | split | start (local) | wall dur s"
           " | rows | grid | eff. Hz | glitch rows | missing % | gaps>3 | longest gap | max drift ms |",
           "|" + "---|" * 17]
    for _, r in df.iterrows():
        md.append(f"| {r.rec_id} | `{r.filename}` | {r.block} | {r.session} | {r.schedule} {r.run}"
                  f" | {'yes' if r.object else 'no'} | {r.split} | {r.start_local[:19]} | "
                  f"{r.wall_duration_s:.1f} | {r.rows} | {r.grid_samples} | "
                  f"{r.effective_rate_hz:.1f} | {r.glitch_rows} | {100 * r.missing_frac:.2f} | "
                  f"{r.gaps_gt3} | {r.longest_gap} | {r.max_drift_ms:.1f} |")
    md += ["", "Nominal fs = 250 Hz for all files. `gaps>3` = runs of >3 missing grid samples "
           "(masked invalid); shorter runs are linearly interpolated. Max drift = max |grid time − "
           "wall clock| after reconstruction.", ""]
    md += ["## Schedule-derived durations", "",
           "| rec_id | baseline s | rest total s (range) | MI total s | MI dur s | MI trials | "
           "schedule end s | recording − schedule s |", "|" + "---|" * 8]
    for _, r in df.iterrows():
        md.append(f"| {r.rec_id} | {r.baseline_s:g} | {r.rest_total_s:g} ({r.rest_range_s}) | "
                  f"{r.mi_total_s:g} | {r.mi_dur_s} | {r.n_mi_trials} | {r.schedule_end_s:g} | "
                  f"{r.excess_s:+.1f} |")
    md += ["", f"Totals: {int(df.n_mi_trials.sum())} MI trials "
           f"({int(df[df.split == 'dev'].n_mi_trials.sum())} dev); per block: "
           + ", ".join(f"{b}={int(g.n_mi_trials.sum())}" for b, g in df.groupby("block")) + ".", ""]
    md += ["## Channels and issues", "",
           "| rec_id | good channels (QC) | known issues (before QC) | detected issues (QC rules) |",
           "|---|---|---|---|"]
    for _, r in df.iterrows():
        md.append(f"| {r.rec_id} | {r.good_channels} | {r.known_issues or '–'} | "
                  f"{r.detected_issues} |")
    md += ["", f"General known issue: {C5_NOTE}; strong common mode (inter-channel r 0.7–0.95).",
           ""]
    md += ["## Relationships, duplicates and exclusions", "",
           "### trial_6a vs trial_6b (manual schedule run 6, recorded twice)", "",
           f"- trial_6a (`{a['filename']}`): {a['start_local']} → {a['end_local']} "
           f"({a['wall_duration_s']:.1f} s)",
           f"- trial_6b (`{b['filename']}`): {b['start_local']} → {b['end_local']} "
           f"({b['wall_duration_s']:.1f} s)",
           f"- Start-to-start {start_diff / 60:.1f} min; gap between end of 6a and start of 6b "
           f"{gap_s:.0f} s → **non-overlapping, distinct recordings** of the same schedule. "
           f"Sample-difference correlation of FC4 over the common length r = {cc:.3f} "
           "(≈0 → not copies). sha256 differ "
           f"({a['sha256']} vs {b['sha256']}). Both are kept as separate CV groups.", "",
           "### ~/Downloads copies", "",
           "| rec_id | Downloads copy |", "|---|---|"]
    for _, r in df.iterrows():
        md.append(f"| {r.rec_id} | {r.downloads_copy} |")
    md += ["", "Byte-identical = same sha256 as `config/raw_manifest.json`; the Desktop copy is "
           "the one used.", ""]
    if other:
        md += [f"Other CSVs in ~/Downloads not part of the dataset: {', '.join(other)}.", ""]
    md += ["### Excluded file", "", "| file | rows | duration s | start | sha256 | reason |",
           "|---|---|---|---|---|---|", *exc_rows, ""]
    md += ["## Notes", "",
           "- Effective rate ≈244 Hz in blocks A/B (≈2.3 % dropped conversions) vs ≈249.5 Hz in "
           "C/D (≈0.2 %). This coincides with block (and with the `acq_filter_flag`), so it is a "
           "potential confound for any block comparison (see eda_report confound checks).",
           "- Every recording runs 1–4 s past its schedule end, i.e. the alignment of planned "
           "cues to the data is uncertain by a few seconds (see label_report).",
           "- Short single-channel spikes (unmasked SPI glitches, mostly C3, up to 280 mV) remain"
           " after `bci.io` glitch masking in trial_2/3/5/6a and long_3; see qc_report."]
    (ROOT / "reports" / "inventory.md").write_text("\n".join(md) + "\n")
    print(df[["rec_id", "block", "split", "wall_duration_s", "missing_frac", "n_mi_trials",
              "excess_s", "detected_issues", "downloads_copy"]].to_string())


if __name__ == "__main__":
    main()
