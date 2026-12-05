"""Channel / window QC -> config/channel_quality.yaml, reports/qc_report.md, figures/qc/ (subagent B).

Channel verdicts are label-free and use all 18 recordings (incl. locked test). Anything split by
class (per-trial MI vs rest artifact fractions, ArtifactRejector rejection by class) uses the 15
DEV recordings only; for locked recordings only label-free totals are reported.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bci import epochs as E, io, labels as L, preprocess as P, qc, viz  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

FIG = ROOT / "figures" / "qc"
SPLITS = json.loads((ROOT / "DATA_SPLITS.json").read_text())
DEV, LOCKED = SPLITS["dev"], SPLITS["locked_test"]
FS = io.FS
VCOL = {"good": "#a1d99b", "suspicious": "#fdd49e", "bad": "#fc9272"}
ABS_P2P = 150.0          # absolute fallback (µV, 1-40 Hz band-passed, 1 s windows) for per-trial QC
TRIAL_WIN, TRIAL_STEP = 1.0, 0.25


def blocks() -> dict:
    return {r: io.rec_meta(r)["block"] for r in io.rec_ids()}


# ---------------------------------------------------------------------------------------------
def per_recording_figure(rec_id: str, v: pd.DataFrame):
    rec = io.load_recording(rec_id)
    xd, _ = qc.despike(rec.x)
    s0 = int(P.WARMUP_S * FS)
    bp = P.filter_causal(rec.x, P.FilterSpec(band=(1.0, 40.0), highpass_hz=None))[:, s0:]
    fig = plt.figure(figsize=(17, 9))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.1])
    vv = v.set_index("ch_name")
    cols = plt.get_cmap("tab10")(np.arange(8))
    # PSD
    ax = fig.add_subplot(gs[0, 0])
    f, pxx = signal.welch(xd[:, s0:] - xd[:, s0:].mean(1, keepdims=True), fs=FS, nperseg=1024,
                          average="median")
    for c in range(8):
        ls = "--" if vv.loc[io.CH_NAMES[c], "verdict"] == "bad" else "-"
        ax.semilogy(f, pxx[c], color=cols[c], lw=0.8, ls=ls, label=io.CH_NAMES[c])
    ax.set_xlim(0, 125)
    ax.set_xlabel("Hz")
    ax.set_ylabel("PSD (µV²/Hz)")
    ax.set_title("PSD (despiked, raw, median-Welch); dashed = BAD", fontsize=9)
    ax.legend(fontsize=6, ncol=2)
    # correlation matrix
    ax = fig.add_subplot(gs[0, 1])
    vmask = rec.valid[s0:]
    C = np.corrcoef(P.filter_zerophase(xd, P.FilterSpec(band=(1, 40), highpass_hz=None))[:, s0:]
                    [:, vmask])
    im = viz.heatmap(ax, C, io.CH_NAMES, io.CH_NAMES, vmin=-1, vmax=1, fmt="{:.2f}",
                     title="correlation 1–40 Hz (native ref.)")
    fig.colorbar(im, ax=ax, fraction=0.04)
    # amplitude distribution
    ax = fig.add_subplot(gs[0, 2])
    bins = np.linspace(-300, 300, 121)
    for c in range(8):
        h, _ = np.histogram(bp[c, vmask], bins=bins, density=True)
        ax.semilogy(0.5 * (bins[1:] + bins[:-1]), h + 1e-7, color=cols[c], lw=0.8)
    ax.set_xlabel("amplitude 1–40 Hz (µV)")
    ax.set_ylabel("density")
    ax.set_ylim(1e-6, None)
    ax.set_title("amplitude distribution (causal 1–40 Hz)", fontsize=9)
    # variance distribution
    ax = fig.add_subplot(gs[0, 3])
    w = int(FS)
    lv = np.log10(qc._win_view(bp, w).var(axis=2) + 1e-6)
    bpl = ax.boxplot(lv.T, tick_labels=io.CH_NAMES, showfliers=True, flierprops={"ms": 2},
                     patch_artist=True)
    for patch, c in zip(bpl["boxes"], io.CH_NAMES):
        patch.set_facecolor(VCOL[vv.loc[c, "verdict"]])
    ax.set_ylabel("log10 variance of 1 s windows (µV²)")
    ax.tick_params(axis="x", labelsize=7)
    ax.set_title("window variance (colour = verdict)", fontsize=9)
    # raw trace overview
    ax = fig.add_subplot(gs[1, :3])
    tr = L.label_track(rec_id, rec.n)
    viz.state_bands(ax, tr.state, alpha=0.35)
    t = rec.t[s0:]
    sp = 150.0
    for c in range(8):
        tt, lo, hi = viz.minmax_decimate(t, np.clip(bp[c], -sp / 2 * 1.5, sp / 2 * 1.5), 25)
        ax.fill_between(tt, lo - c * sp, hi - c * sp, color=cols[c], lw=0)
    ax.set_yticks(-np.arange(8) * sp)
    ax.set_yticklabels([f"{c} [{vv.loc[c, 'verdict'][0].upper()}]" for c in io.CH_NAMES])
    ax.set_xlim(0, rec.n / FS)
    ax.set_xlabel("time (s); background = label state (see labels figures)")
    ax.set_title(f"1–40 Hz overview, {sp:.0f} µV spacing, clipped at ±{sp * 0.75:.0f} µV, "
                 "min/max decimated", fontsize=9)
    # verdict text
    ax = fig.add_subplot(gs[1, 3])
    ax.axis("off")
    lines = [f"{c}: {vv.loc[c, 'verdict'].upper()}" + (f" – {vv.loc[c, 'reasons']}"
                                                       if vv.loc[c, 'reasons'] else "")
             for c in io.CH_NAMES]
    import textwrap
    txt = "\n".join(textwrap.fill(s, 55, subsequent_indent="   ") for s in lines)
    inf = rec.info
    txt += (f"\n\nglitch rows {inf['glitch_rows']}, missing {100 * inf['missing_frac']:.2f} %, "
            f"gaps>3 {inf['gap_runs_gt_maxinterp']}, max drift {inf['drift_maxabs_ms']:.1f} ms")
    ax.text(0, 1, txt, va="top", fontsize=6.5, family="monospace")
    m = rec.meta
    fig.suptitle(f"QC {rec_id} ({m['file']}), block {m['block']}, "
                 f"{'LOCKED TEST' if rec_id in LOCKED else 'dev'}", fontsize=11)
    fig.tight_layout()
    viz.savefig(fig, FIG / f"{rec_id}.png", dpi=85)


def summary_figure(v: pd.DataFrame):
    ids = io.rec_ids()
    fig, axes = plt.subplots(1, 4, figsize=(19, 6))
    vm = v.pivot(index="rec_id", columns="ch_name", values="verdict").loc[ids, io.CH_NAMES]
    code = vm.replace({"good": 0, "suspicious": 1, "bad": 2}).to_numpy(float)
    from matplotlib.colors import ListedColormap
    ax = axes[0]
    ax.imshow(code, cmap=ListedColormap([VCOL["good"], VCOL["suspicious"], VCOL["bad"]]),
              vmin=0, vmax=2, aspect="auto")
    ax.set_xticks(range(8))
    ax.set_xticklabels(io.CH_NAMES, fontsize=7)
    ax.set_yticks(range(len(ids)))
    ax.set_yticklabels([f"{r} ({io.rec_meta(r)['block']}{'*' if r in LOCKED else ''})"
                        for r in ids], fontsize=7)
    for i in range(len(ids)):
        for j in range(8):
            ax.text(j, i, vm.iat[i, j][0].upper(), ha="center", va="center", fontsize=7)
    ax.set_title("verdict (G/S/B); * = locked test", fontsize=9)
    for ax, col, lim, title in ((axes[1], "z_log_mad", 6, "robust z, log amplitude (MAD)"),
                                (axes[2], "z_hf_logpow", 10, "robust z, 30–45 Hz log power"),
                                (axes[3], "med_corr", 1, "median corr with others (1–40 Hz)")):
        M = v.pivot(index="rec_id", columns="ch_name", values=col).loc[ids, io.CH_NAMES]
        im = viz.heatmap(ax, M.to_numpy(), [""] * len(ids), io.CH_NAMES, vmin=-lim, vmax=lim,
                         fmt="{:.1f}", title=title)
        fig.colorbar(im, ax=ax, fraction=0.04)
    fig.suptitle("Label-free channel QC, all 18 recordings", fontsize=11)
    fig.tight_layout()
    viz.savefig(fig, FIG / "summary_verdicts.png")


# ---------------------------------------------------------------------------------------------
def per_trial_quality(rec_id: str, good: list[int]) -> tuple[pd.DataFrame, float]:
    """Fraction of 1 s windows (step 0.25 s) with p2p > ABS_P2P µV (causal 1–40 Hz) on any
    non-bad channel, or invalid samples > 3 %, per schedule segment (sustained part)."""
    rec = io.load_recording(rec_id)
    bp = P.filter_causal(rec.x, P.FilterSpec(band=(1.0, 40.0), highpass_hz=None))
    w, st = int(TRIAL_WIN * FS), int(TRIAL_STEP * FS)
    ends = np.arange(max(w - 1, int(P.WARMUP_S * FS) + w - 1), rec.n, st)
    idx = ends[:, None] - np.arange(w)[::-1][None]
    rj = qc.ArtifactRejector(abs_p2p_uv=ABS_P2P, max_invalid_frac=0.03)
    Xw = bp[:, idx].transpose(1, 0, 2)
    rej = rj.predict(Xw, valid=rec.valid[idx], channels=good)
    tr = L.label_track(rec_id, rec.n)
    st_end = tr.state[ends]
    st_start = tr.state[ends - w + 1]
    rows = []
    for k, s in tr.segments.iterrows():
        # sustained part of the segment: MI after mi_skip, rest/baseline after rest_skip
        skip = tr.mi_skip if s.label == 1 else tr.rest_skip
        a, b = s.onset + skip, s.offset
        sel = ((ends - w + 1) / FS >= a) & (ends / FS < b)
        if sel.sum() == 0:
            continue
        rows.append({"rec_id": rec_id, "seg": k, "trial": s.trial, "kind": s.kind,
                     "label": s.label, "n_win": int(sel.sum()),
                     "artifact_frac": float(rej[sel].mean())})
    return pd.DataFrame(rows), float(rej.mean())


def rejector_demo(cq_by_rec: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """LORO over DEV: fit ArtifactRejector on REST windows of the other DEV recordings, predict the
    held-out one (monitoring its non-bad channels). 2 s sustained windows, default causal 8-30 Hz
    preprocessing (the deployment band)."""
    prep = E.PrepConfig()
    Xs, metas = {}, {}
    for r in DEV:
        X, m = E.make_windows(r, prep, 2.0, 0.25)
        Xs[r], metas[r] = X, m
    rej_all, meta_all, reas_all = [], [], []
    for r in DEV:
        Xtr = np.concatenate([Xs[o][metas[o].label.to_numpy() == 0] for o in DEV if o != r])
        rj = qc.ArtifactRejector(k=5.0, abs_p2p_uv=ABS_P2P).fit(Xtr)
        rs = rj.predict_reasons(Xs[r], channels=cq_by_rec[r])
        reas_all.append(rs.assign(block=io.rec_meta(r)["block"]))
        rej_all.append(rs.drop(columns="block", errors="ignore").any(axis=1).to_numpy())
        meta_all.append(metas[r])
    meta = pd.concat(meta_all, ignore_index=True)
    rej = np.concatenate(rej_all)
    tab = qc.rejection_table(meta, rej)
    # timing on one window
    rj = qc.ArtifactRejector().fit(Xs[DEV[-1]][metas[DEV[-1]].label.to_numpy() == 0])
    x1 = Xs[DEV[-1]][:1]
    for _ in range(20):
        rj.predict(x1)
    t0 = time.perf_counter()
    n = 500
    for _ in range(n):
        rj.predict(x1)
    per_win_ms = (time.perf_counter() - t0) / n * 1e3
    t0 = time.perf_counter()
    for _ in range(n):
        qc.window_features(x1)
    feat_ms = (time.perf_counter() - t0) / n * 1e3
    reasons = pd.concat(reas_all, ignore_index=True)
    reason_rates = (100 * reasons.groupby("block").mean()).round(1)
    return tab, meta.assign(reject=rej), {"predict_ms": per_win_ms, "features_ms": feat_ms,
                                          "shape": list(x1.shape[1:]),
                                          "reason_rates": reason_rates}


def dc_drift(rec_id: str) -> np.ndarray:
    rec = io.load_recording(rec_id)
    xd, _ = qc.despike(rec.x)
    w = int(10 * FS)
    med = np.median(qc._win_view(xd, w), axis=2)
    return (med.max(axis=1) - med.min(axis=1)) / 1e3    # mV


# ---------------------------------------------------------------------------------------------
def main():
    FIG.mkdir(parents=True, exist_ok=True)
    ids = io.rec_ids()
    met = pd.concat([qc.channel_metrics(io.load_recording(r)) for r in ids], ignore_index=True)
    rel = qc.add_relative_metrics(met, ref={})               # recompute scales from data
    scales = {c: qc._robust_scale(rel["rel_" + c].to_numpy()) for c in ("log_mad", "hf_logpow")}
    v = qc.channel_verdicts(met)                             # uses frozen REF_STATS
    v.to_csv(ROOT / "results" / "qc_channel_metrics.csv", index=False)
    rec_ex = qc.recommend_exclusions(v, blocks())

    # ---- YAML
    cq = {}
    for r in ids:
        g = v[v.rec_id == r].set_index("ch_name")
        cq[r] = {c: {"verdict": str(g.at[c, "verdict"]),
                     "reasons": [s for s in str(g.at[c, "reasons"]).split("; ") if s]}
                 for c in io.CH_NAMES}
    cq["thresholds"] = {k: float(x) for k, x in qc.THRESHOLDS.items()}
    cq["ref_stats"] = {k: {"scale": float(d["scale"])} for k, d in qc.REF_STATS.items()}
    cq["recommended_global_excluded"] = rec_ex["global"]
    cq["recommended_by_block"] = rec_ex["by_block"]
    cq["recommended_by_recording"] = {r: sorted(set(rec_ex["by_recording"][r]) |
                                                set(rec_ex["by_block"][io.rec_meta(r)["block"]]),
                                                key=io.CH_NAMES.index) for r in ids}
    strict = {}
    for r in ids:
        g = v[v.rec_id == r].set_index("ch_name")
        bad_here = set(g.index[g.verdict == "bad"])
        strict[r] = sorted(set(cq["recommended_by_recording"][r]) | {
            c for c in io.CH_NAMES if any(f"isolated pair with {o}" in g.at[c, "reasons"]
                                          for o in bad_here)}, key=io.CH_NAMES.index)
    cq["recommended_by_recording_strict"] = strict
    cq["window_artifact"] = {"abs_p2p_uv": ABS_P2P, "rejector_k_mad": 5.0,
                             "max_invalid_frac": 0.03,
                             "note": "ArtifactRejector thresholds are learned per fold from "
                                     "training REST windows; abs_p2p_uv is the fixed fallback"}
    cq["meta"] = {"generated_by": "scripts/02_qc.py", "date": str(dt.date.today()),
                  "label_free": True, "recordings": len(ids),
                  "note": "verdicts are rule-based (bci.qc.channel_verdicts); thresholds fixed a "
                          "priori from the label-free distribution, never from classification "
                          "performance. Exclusion recommendations use all 18 recordings "
                          "(label-free)."}
    with open(qc.CHANNEL_QUALITY_YAML, "w") as f:
        f.write("# Rule-derived channel quality (subagent B). Regenerate: "
                "python scripts/02_qc.py\n")
        yaml.safe_dump(cq, f, sort_keys=False, allow_unicode=True, width=120)
    cq_loaded = qc.load_channel_quality()
    good = {r: qc.good_channels(r, cq=cq_loaded) for r in ids}

    # ---- figures
    for r in ids:
        per_recording_figure(r, v[v.rec_id == r])
    summary_figure(v)

    # ---- per-trial quality
    seg_rows, tot = [], {}
    for r in ids:
        d, tot[r] = per_trial_quality(r, good[r])
        seg_rows.append(d)
    seg = pd.concat(seg_rows, ignore_index=True)
    seg_dev = seg[seg.rec_id.isin(DEV)]
    seg_dev.to_csv(ROOT / "results" / "qc_per_trial_dev.csv", index=False)

    # ---- rejector demo (DEV only)
    rtab, rmeta, timing = rejector_demo(good)
    rtab.to_csv(ROOT / "results" / "qc_rejection_table_dev.csv", index=False)

    drift = {r: dc_drift(r) for r in ids}
    write_report(v, met, scales, rec_ex, seg_dev, tot, rtab, timing, drift, cq)
    print(v.pivot(index="rec_id", columns="ch_name", values="verdict").loc[ids, io.CH_NAMES])
    print(rec_ex["global"], rec_ex["by_block"])
    print("timing", {k: x for k, x in timing.items() if k != "reason_rates"})
    print(timing["reason_rates"])


def write_report(v, met, scales, rec_ex, seg_dev, tot, rtab, timing, drift, cq):
    ids = io.rec_ids()
    t = qc.THRESHOLDS
    md = ["# QC report", "",
          "Generated by `scripts/02_qc.py` using `bci/qc.py`. Outputs: "
          "`config/channel_quality.yaml`, `results/qc_channel_metrics.csv`, "
          "`results/qc_per_trial_dev.csv`, `results/qc_rejection_table_dev.csv`, figures in "
          "`figures/qc/` (`<rec_id>.png`: PSD, correlation matrix, amplitude and window-variance "
          "distributions, 1–40 Hz trace overview, verdicts; `summary_verdicts.png`).", "",
          "**Data policy.** Channel metrics and verdicts are label-free and use all 18 recordings "
          "(including the locked test recordings trial_10, long_6, s2_run04). Every class-split "
          "number (MI vs rest artifact fractions, rejection by class) uses the 15 DEV recordings "
          "only; for locked recordings only the label-free total artifact fraction is shown.", "",
          "## 1. Channel metrics and rules", "",
          "Per channel and recording (`qc.channel_metrics`, first 5 s skipped): short spikes "
          f"(|x − 9-pt median| > {t['spike_uv']:.0f} µV) are counted and replaced first; then "
          "robust amplitude = normal-consistent MAD after a 0.5 Hz high-pass; 60 Hz line ratio = "
          "PSD(59.5–60.5) / PSD(55–58 ∪ 62–65) in dB; flat fraction = 1 s windows with SD < "
          f"{t['flat_std_uv']:g} µV; rail fraction = |x| > {t['rail_uv']:.0f} µV (DC included); "
          f"p2p fraction = 1 s windows with p2p > {t['p2p_uv']:.0f} µV after 1–40 Hz; median and "
          "max correlation with the other channels (1–40 Hz); electrical-distance ratio "
          "var(xi − xj)/mean var; 30–45 Hz log10 power (median-Welch).", "",
          "Because the 60 Hz pickup and the general power level are common-mode and differ "
          "between blocks, amplitude, 30–45 Hz power and line ratio are judged **relative to the "
          "recording's channel median**. Robust z = (value − recording median) / scale, where the "
          "scale is the normal-consistent MAD of these relative values over all 144 "
          "file-channels: frozen in `qc.REF_STATS` as log_mad "
          f"{qc.REF_STATS['log_mad']['scale']:.4f}, hf_logpow {qc.REF_STATS['hf_logpow']['scale']:.4f}"
          f" (recomputed now: {scales['log_mad']:.4f}, {scales['hf_logpow']:.4f}).", "",
          "| rule | threshold | verdict |", "|---|---|---|",
          f"| fraction near rail | > {t['bad_rail_frac']:g} | bad |",
          f"| flat 1 s windows | > {t['bad_flat_frac']:g} | bad |",
          f"| 1 s windows p2p > {t['p2p_uv']:.0f} µV | > {t['bad_p2p_frac']:g} bad, > "
          f"{t['susp_p2p_frac']:g} suspicious | |",
          f"| robust z of log amplitude | > {t['bad_mad_z']:g} bad, > {t['susp_mad_z']:g} "
          "suspicious | |",
          f"| robust z of 30–45 Hz log power | > {t['bad_hf_z']:g} bad, > {t['susp_hf_z']:g} "
          "suspicious | |",
          f"| median corr with others | < {t['bad_medcorr']:g} bad, < {t['susp_medcorr']:g} "
          "suspicious | |",
          f"| 60 Hz ratio vs channel median | |Δ| > {t['susp_line_ratio_db_rel']:g} dB | suspicious |",
          "| short spikes | ≥ 1 | suspicious |",
          f"| isolated pair (bridge/shared contact) | max corr > {t['pair_min_corr']:g} and max − "
          f"median corr > {t['pair_excess']:g}, or ED ratio < {t['bridge_ed_ratio']:g} | "
          "suspicious (both channels) |", "",
          "Threshold choice: the good-channel bulk of each metric is tight (robust z within ±2, "
          "median corr 0.7–0.92, p2p fraction ≤ 0.08); the bad thresholds sit well outside it "
          "(z 3.5, corr 0.2, 30 %) and the suspicious ones at the edge of the bulk. They were "
          "fixed from this label-free distribution, never from classification results.", "",
          "## 2. Verdicts (file × channel)", "",
          "G = good, S = suspicious, **B** = bad. * = locked test.", "",
          "| rec_id | blk | " + " | ".join(io.CH_NAMES) + " |", "|" + "---|" * 10]
    for r in ids:
        g = v[v.rec_id == r].set_index("ch_name")
        cells = []
        for c in io.CH_NAMES:
            vv = g.at[c, "verdict"]
            cells.append("**B**" if vv == "bad" else vv[0].upper())
        md.append(f"| {r}{'*' if r in LOCKED else ''} | {io.rec_meta(r)['block']} | "
                  + " | ".join(cells) + " |")
    md += ["", "Reasons for every non-good channel:", "", "| rec_id | ch | verdict | reasons |",
           "|---|---|---|---|"]
    for _, r in v[v.verdict != "good"].iterrows():
        md.append(f"| {r.rec_id} | {r.ch_name} | {r.verdict} | {r.reasons} |")
    nb = v[v.verdict == "bad"].groupby("ch_name").size().reindex(io.CH_NAMES, fill_value=0)
    ns = v[v.verdict == "suspicious"].groupby("ch_name").size().reindex(io.CH_NAMES,
                                                                        fill_value=0)
    md += ["", "Counts over 18 recordings: " + ", ".join(f"{c} {nb[c]} bad/{ns[c]} susp"
                                                          for c in io.CH_NAMES), "",
           "### Recommended exclusions", "",
           f"- Global (bad in ≥ {100 * t['global_bad_frac']:.0f} % of recordings): "
           f"**{', '.join(rec_ex['global']) or 'none'}**.",
           "- Per block (bad in ≥ 50 % of the block's recordings, ∪ global): "
           + "; ".join(f"{b}: {', '.join(c) or 'none'}" for b, c in rec_ex["by_block"].items())
           + ".",
           "- Additionally per recording (bad there): "
           + "; ".join(f"{r}: {', '.join(c)}" for r, c in rec_ex["by_recording"].items()
                       if set(c) - set(rec_ex["global"])) + ".",
           "- `recommended_by_recording` in the YAML = block set ∪ that recording's bad channels.",
           "- `recommended_by_recording_strict` additionally drops channels that form an isolated"
           " pair with a BAD channel (C3 in trial_1–4 – it carries C5's signal); used by the EDA "
           "(`qc.good_channels(..., strict=True)`). Strict sets: " + "; ".join(
               f"{r}: {', '.join(c)}" for r, c in cq["recommended_by_recording_strict"].items()
               if c != cq["recommended_by_recording"][r]) + ".",
           "", "### Observations", "",
           "- **C5** is bad in most files (huge amplitude and 30–45 Hz power, near-zero or "
           "negative correlation with the other channels) and is only acceptable in trial_6a, "
           "long_6 and session 2 runs 03/04 (still flagged suspicious in s2_run03/04 and "
           "trial_5).",
           "- **C3 / C5 coupling** in trial_1–5: C3 correlates with C5 (r 0.78–0.92) far more "
           "than with any other channel, i.e. C3 carries the bad C5 signal (gel bridge or shared "
           "bad contact). In trial_1 C3 is bad outright; in trial_2–5 C3 is suspicious. From "
           "trial_6b onward C3 behaves normally (r ≈ 0.85–0.9 with the other channels). "
           "**This matters because C3 is the key MI channel and block A's first five "
           "recordings are compromised there.**",
           "- **FC3** is floating at ≈ +187 mV (100 % near rail) in trial_3 → bad; in trial_2 "
           "and trial_1 it is weakly correlated (suspicious).",
           "- **Short single-channel spikes** (1–3 samples, up to ≈ 280 mV) survive `bci.io`'s "
           "glitch masking (which requires ≥ 2 channels) almost only on C3 (the last channel in "
           "the SPI frame): trial_2, trial_3, trial_5, trial_6a, long_3. A single spike dominates "
           "the PSD (white spectrum at 10^5 µV²/Hz) and destroys correlation metrics unless "
           "removed. See recommendation to the orchestrator.",
           "- **FCz** has slightly elevated 30–45 Hz power in A/B (z 2–2.6, suspicious only).",
           "- The 60 Hz line ratio is 20–27 dB on all channels and nearly identical across "
           "channels within a file (common-mode pickup through the reference/bias); only channels "
           "dominated by other noise deviate.", ""]
    # glitch / gap / line / drift
    md += ["## 3. Glitches, gaps, line noise, drift", "",
           "| rec_id | blk | glitch rows | spikes (C3) | missing % | gaps>3 | longest gap | "
           "max clock drift ms | 60 Hz ratio dB (median ch) | 60 Hz rms µV (median ch) | "
           "DC drift range mV (median ch / max ch) |", "|" + "---|" * 11]
    for r in ids:
        rec = io.load_recording(r)
        inf = rec.info
        g = met[met.rec_id == r].set_index("ch_name")
        d = drift[r]
        md.append(f"| {r} | {io.rec_meta(r)['block']} | {inf['glitch_rows']} | "
                  f"{int(g.n_spikes.sum())} ({int(g.at['C3', 'n_spikes'])}) | "
                  f"{100 * inf['missing_frac']:.2f} | {inf['gap_runs_gt_maxinterp']} | "
                  f"{inf['longest_gap_samples']} | {inf['drift_maxabs_ms']:.1f} | "
                  f"{g.line_ratio_db.median():.1f} | {g.line_uv_rms.median():.1f} | "
                  f"{np.median(d):.2f} / {d.max():.1f} ({io.CH_NAMES[int(np.argmax(d))]}) |")
    md += ["", "- Clock drift (grid vs Pi wall clock) is < 10 ms everywhere after `bci.io` "
           "reconstruction; it is irrelevant compared with the ±2–4 s label uncertainty.",
           "- Missing-sample rate is block-confounded (A/B ≈ 2.2–2.5 %, with 32–64 masked gaps "
           "> 3 samples per file; C/D ≈ 0.2 % and ≤ 1 masked gap). See eda_report for the "
           "class-association check.",
           "- DC drift = range of 10 s medians over the recording (electrode offset drift). "
           "It is removed by any high-pass ≥ 0.5 Hz but matters for MRCP (< 3 Hz) analyses.", ""]
    # per-trial quality
    md += ["## 4. Per-trial quality (absolute fallback threshold)", "",
           f"1 s windows (step {TRIAL_STEP:g} s) of the causal 1–40 Hz signal are flagged when "
           f"p2p > {ABS_P2P:.0f} µV on any non-bad channel of that recording, or > 3 % invalid "
           "samples. Per schedule segment the fraction of flagged windows inside its sustained "
           "part is computed. **Class split: DEV only.**", "",
           "| rec_id | blk | MI segs | MI artifact % (mean) | MI segs > 50 % | rest+baseline segs"
           " | rest artifact % (mean) | rest segs > 50 % |", "|" + "---|" * 8]
    for r in DEV:
        d = seg_dev[seg_dev.rec_id == r]
        mi, rs = d[d.label == 1], d[d.label == 0]
        md.append(f"| {r} | {io.rec_meta(r)['block']} | {len(mi)} | "
                  f"{100 * mi.artifact_frac.mean():.1f} | {(mi.artifact_frac > 0.5).sum()} | "
                  f"{len(rs)} | {100 * rs.artifact_frac.mean():.1f} | "
                  f"{(rs.artifact_frac > 0.5).sum()} |")
    md += ["", "Locked test recordings (label-free total, all windows after warm-up): "
           + ", ".join(f"{r} {100 * tot[r]:.1f} %" for r in LOCKED) + ".", ""]
    by_blk = seg_dev.assign(block=seg_dev.rec_id.map(blocks())).groupby(
        ["block", "rec_id", "label"]).artifact_frac.mean().unstack("label")
    bb = by_blk.groupby("block").mean()
    md += ["Per block (mean of recording means, DEV): " + "; ".join(
        f"{b}: MI {100 * bb.at[b, 1]:.1f} % vs rest {100 * bb.at[b, 0]:.1f} %" for b in bb.index)
        + ".", ""]
    # rejector
    md += ["## 5. ArtifactRejector (window level, DEV only)", "",
           "`qc.window_features` computes per window and channel: max |x|, p2p, 30–45 Hz power "
           "(Hann rFFT), excess kurtosis, invalid fraction. `qc.ArtifactRejector.fit` learns "
           "per-channel thresholds median + 5·MAD (log scale for amplitude/power) from training "
           f"REST windows only; `predict` also applies the absolute fallback p2p > {ABS_P2P:.0f} µV"
           " and invalid > 3 %. Demo: leave-one-recording-out over DEV, 2 s sustained windows "
           "(step 0.25 s) of the default causal 8–30 Hz chain, fitted on rest windows of the 14 "
           "other DEV recordings, monitoring the held-out recording's non-bad channels.", "",
           f"- Cost: predict {timing['predict_ms']:.3f} ms per {timing['shape'][0]}×"
           f"{timing['shape'][1]} window (features alone {timing['features_ms']:.3f} ms) → well "
           "below the 1 ms budget.", "",
           "| level | key | rest n | rest rejected % | MI n | MI rejected % |",
           "|---|---|---|---|---|---|"]
    for lvl in ("all", "block", "recording"):
        sub = rtab[(rtab.level == lvl) & (rtab.label != "any")]
        for key, g in sub.groupby("key", sort=False):
            g = g.set_index("label")
            md.append(f"| {lvl} | {key} | {g.at[0, 'n']} | {g.at[0, 'pct_reject']:.1f} | "
                      f"{g.at[1, 'n']} | {g.at[1, 'pct_reject']:.1f} |")
    rr = timing["reason_rates"]
    md += ["", "Which rule fired (% of the block's windows, LORO; a window can fire several):", "",
           "| block | " + " | ".join(rr.columns) + " |", "|" + "---|" * (len(rr.columns) + 1)]
    for b, row in rr.iterrows():
        md.append(f"| {b} | " + " | ".join(f"{x:.1f}" for x in row) + " |")
    md += ["", "- Rejection is roughly class-balanced in every block (A 37 vs 40 %, B 14 vs 16 %, "
           "C 5 vs 7 %, D 4.1 vs 2.5 % rest vs MI), so rejection is not strongly "
           "label-correlated. Individual recordings differ more (e.g. trial_3/trial_4 reject "
           "~50 % of MI but ~19 % of rest windows; trial_2 the reverse), which with 30–40 MI "
           "windows per recording is within what a few artifact-laden trials produce.",
           "- Block A is rejected far more than the others when thresholds come from the pooled "
           "rest of other recordings, because block A has higher overall amplitude (and the "
           "bridged/bad channels of trial_1–4). A per-block or per-session calibration (or the "
           "first-60 s BASELINE of the recording itself, online-feasible) is advisable.", ""]
    # block summary
    md += ["## 6. Per-session / block summary", "",
           "| block | session | recordings | minutes | missing % | glitch rows/min | gaps>3 /min | "
           "bad ch (mean/rec) | susp ch (mean/rec) | 60 Hz ratio dB |", "|" + "---|" * 10]
    for b in "ABCD":
        rs = [r for r in ids if io.rec_meta(r)["block"] == b]
        infs = [io.load_recording(r).info for r in rs]
        mins = sum(i["duration_s"] for i in infs) / 60
        vb = v[v.rec_id.isin(rs)]
        md.append(f"| {b} | {io.rec_meta(rs[0])['session']} | {len(rs)} | {mins:.1f} | "
                  f"{100 * np.mean([i['missing_frac'] for i in infs]):.2f} | "
                  f"{sum(i['glitch_rows'] for i in infs) / mins:.2f} | "
                  f"{sum(i['gap_runs_gt_maxinterp'] for i in infs) / mins:.2f} | "
                  f"{(vb.verdict == 'bad').sum() / len(rs):.1f} | "
                  f"{(vb.verdict == 'suspicious').sum() / len(rs):.1f} | "
                  f"{met[met.rec_id.isin(rs)].line_ratio_db.median():.1f} |")
    md += ["", "Session 1 = A+B+C, session 2 = D. Session 2 (re-gelled) has the cleanest "
           "acquisition (0.2 % missing, no masked gaps) but C5 is still bad in s2_run01/02.", "",
           "## 7. Recommendations", "",
           "- Exclude C5 everywhere (global). Exclude FC3 in trial_3 and C3 in trial_1 "
           "(per-recording, see YAML). Treat C3 in trial_2–5 as compromised (bridged to the bad "
           "C5); an ablation with/without these recordings for C3-based features is advisable.",
           "- Remove short single-channel spikes before any filtering (or mask them as invalid); "
           "a single 280 mV spike passes through the causal band-pass as a multi-second "
           "transient.",
           "- Re-referencing (CAR, Laplacian) must use only non-bad channels of that recording; "
           "including C5 would inject its noise into every channel.",
           "- Window rejection: use `ArtifactRejector` fitted on training-fold rest windows plus "
           f"the {ABS_P2P:.0f} µV fallback; report rejection by class (section 5)."]
    (ROOT / "reports" / "qc_report.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
