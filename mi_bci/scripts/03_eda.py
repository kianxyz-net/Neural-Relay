"""Exploratory data analysis -> figures/eda/ + reports/eda_report.md (subagent B).

DATA POLICY: every analysis here is class-conditional (rest vs MI) or cue-locked, so it uses the
15 DEV recordings ONLY. The locked test recordings (trial_10, long_6, s2_run04) are never loaded.

Effects are summarised per recording first (windows overlap and are not independent), then
across recordings (mean, and sign consistency = number of recordings agreeing with the sign of
the block mean).
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal, stats
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bci import epochs as E, io, labels as L, preprocess as P, qc, viz  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

FIG = ROOT / "figures" / "eda"
RES = ROOT / "results"
SPLITS = json.loads((ROOT / "DATA_SPLITS.json").read_text())
DEV = SPLITS["dev"]
assert not set(DEV) & set(SPLITS["locked_test"])
FS = io.FS
CH = io.CH_NAMES
BLOCKS = "ABCD"
BANDS = {"delta": (1, 4), "theta": (4, 8), "mu": (8, 13), "lowbeta": (13, 20),
         "highbeta": (20, 30), "g30_45": (30, 45), "hg70_118": (70, 118)}
TF_CH = ["C3", "CP3", "Cz", "C4", "FC3", "FC4"]
EPOCH = {"A": (-3.0, 9.0), "B": (-4.0, 16.0), "C": (-4.0, 16.0), "D": (-4.0, 20.0)}
WIN_S, STEP_S = 2.0, 0.5
REFS = ("native", "car")
warnings.filterwarnings("ignore", category=RuntimeWarning)


@dataclass
class RecData:
    rec_id: str
    block: str
    rec: io.Recording
    good: list
    xb: np.ndarray            # despiked, causal 0.5 Hz HP + notch 60/120 (broadband)
    track: L.LabelTrack       # lag 0.5
    cues: pd.DataFrame        # planned MI episodes (lag 0)
    meta: pd.DataFrame        # sustained windows (make_windows meta)
    spikes: np.ndarray        # (8, n) spike mask

    def ref(self, kind: str) -> np.ndarray:
        if kind == "native":
            return self.xb
        if kind == "car":
            return P.reference(self.xb, "car", self.good)
        if kind == "lap":
            return P.reference(self.xb, "lap_c3", self.good)
        raise ValueError(kind)


def load(rec_id: str, cq: dict) -> RecData:
    rec = io.load_recording(rec_id)
    xd, sp = qc.despike(rec.x)
    xb = P.filter_causal(xd, P.FilterSpec(band=None, notch_hz=60.0, highpass_hz=0.5))
    tr = L.label_track(rec_id, rec.n)
    cues = L.label_track(rec_id, rec.n, lag=0.0).mi_episodes()
    _, meta = E.make_windows(rec_id, E.PrepConfig(band=None), WIN_S, STEP_S)
    good = qc.good_channels(rec_id, cq=cq, strict=True)
    return RecData(rec_id, rec.meta["block"], rec, good, xb, tr, cues,
                   meta.reset_index(drop=True), sp)


def cut(x: np.ndarray, ends: np.ndarray, win: int) -> np.ndarray:
    idx = ends[:, None] - np.arange(win)[::-1][None]
    return x[:, idx].transpose(1, 0, 2)


def hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    """g of (a - b), a = MI, b = rest."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    j = 1 - 3 / (4 * (na + nb) - 9)
    return float(j * (a.mean() - b.mean()) / (sp + 1e-12))


# ---------------------------------------------------------------------------------------------
# 1. window PSD / band power
# ---------------------------------------------------------------------------------------------
def window_psd(d: RecData, ref: str):
    win = int(WIN_S * FS)
    X = cut(d.ref(ref), d.meta.sample_end.to_numpy(), win)
    f, p = signal.welch(X, fs=FS, nperseg=250, noverlap=125, axis=-1)
    return f, p                       # (n_win, 8, n_f)


def bandpower(f, p):
    out = {}
    for b, (lo, hi) in BANDS.items():
        sel = (f >= lo) & (f < hi)
        if b == "hg70_118":
            sel &= ~((f > 117) | ((f > 58) & (f < 62)))
        out[b] = np.log10(p[..., sel].mean(axis=-1))
    return out                        # band -> (n_win, 8)


def effect_tables(data: dict[str, RecData]):
    """Per recording x ref x channel x band: Hedges g and AUROC of log band power MI vs rest."""
    rows, psd = [], {}
    for r, d in data.items():
        y = d.meta.label.to_numpy()
        for ref in REFS:
            f, p = window_psd(d, ref)
            psd[(r, ref)] = (f, np.median(p[y == 0], axis=0), np.median(p[y == 1], axis=0))
            bp = bandpower(f, p)
            for b, v in bp.items():
                for c in range(8):
                    a, z = v[y == 1, c], v[y == 0, c]
                    rows.append({"rec_id": r, "block": d.block, "ref": ref, "ch": CH[c],
                                 "band": b, "good": c in d.good, "g": hedges_g(a, z),
                                 "auroc": roc_auc_score(y, v[:, c]) if len(set(y)) == 2
                                 else np.nan,
                                 "n_mi": int((y == 1).sum()), "n_rest": int((y == 0).sum())})
            if ref == "native":
                d.meta[[f"bp_{b}_{CH[c]}" for b in bp for c in range(8)]] = \
                    np.concatenate([bp[b] for b in bp], axis=1)
    return pd.DataFrame(rows), psd


def block_summary(eff: pd.DataFrame, groups: dict) -> pd.DataFrame:
    rows = []
    for gname, recs in groups.items():
        sub = eff[eff.rec_id.isin(recs) & eff.good]
        for (ref, ch, band), g in sub.groupby(["ref", "ch", "band"]):
            m = g.g.mean()
            rows.append({"group": gname, "ref": ref, "ch": ch, "band": band, "n_rec": len(g),
                         "g_mean": m, "auroc_mean": g.auroc.mean(),
                         "n_same_sign": int((np.sign(g.g) == np.sign(m)).sum()),
                         "n_neg": int((g.g < 0).sum()),
                         "p_sign": stats.binomtest(int((g.g < 0).sum()), len(g)).pvalue
                         if len(g) > 0 else np.nan})
    return pd.DataFrame(rows)


def fig_psd(data, psd):
    for ref in REFS:
        fig, axes = plt.subplots(4, 8, figsize=(24, 12), sharex=True)
        for i, b in enumerate(BLOCKS):
            recs = [r for r in data if data[r].block == b]
            for c in range(8):
                ax = axes[i, c]
                ok = [r for r in recs if c in data[r].good]
                if not ok:
                    ax.text(0.5, 0.5, "bad in all", transform=ax.transAxes, ha="center")
                    continue
                f = psd[(ok[0], ref)][0]
                R = np.array([np.log10(psd[(r, ref)][1][c]) for r in ok])
                M = np.array([np.log10(psd[(r, ref)][2][c]) for r in ok])
                for arr, col, lab in ((R, viz.CLASS_COLORS[0], "rest"),
                                      (M, viz.CLASS_COLORS[1], "MI")):
                    mu = arr.mean(0)
                    se = arr.std(0, ddof=1) / np.sqrt(len(arr)) if len(arr) > 1 else 0 * mu
                    ax.plot(f, mu, color=col, lw=1, label=lab)
                    ax.fill_between(f, mu - se, mu + se, color=col, alpha=0.2, lw=0)
                ax2 = ax.twinx()
                ax2.plot(f, 10 * (M - R).mean(0), color="k", lw=0.7, alpha=0.7)
                ax2.axhline(0, color="k", lw=0.4, ls=":")
                ax2.set_ylim(-4, 4)
                ax2.tick_params(labelsize=6)
                if c == 7:
                    ax2.set_ylabel("MI−rest (dB, black)", fontsize=7)
                ax.set_xlim(1, 120)
                ax.set_title(f"{b} – {CH[c]} (n={len(ok)})", fontsize=8)
                ax.tick_params(labelsize=6)
                if c == 0:
                    ax.set_ylabel("log10 PSD (µV²/Hz)", fontsize=7)
                if i == 3:
                    ax.set_xlabel("Hz", fontsize=7)
                if i == 0 and c == 0:
                    ax.legend(fontsize=6)
        fig.suptitle(f"Welch PSD of sustained windows, rest vs MI, ref = {ref} (DEV only; per "
                     "recording median over windows, then mean ± SEM over recordings; bad "
                     "channels excluded). Black: mean MI−rest in dB (right axis).", fontsize=10)
        fig.tight_layout()
        viz.savefig(fig, FIG / f"psd_rest_vs_mi_{ref}.png", dpi=80)


def fig_effects(summ: pd.DataFrame, groups: list[str], fname: str, title: str):
    bands = list(BANDS)
    fig, axes = plt.subplots(len(REFS), len(groups), figsize=(4.2 * len(groups), 10.5))
    fig.subplots_adjust(hspace=0.35)
    for i, ref in enumerate(REFS):
        for j, gname in enumerate(groups):
            ax = axes[i, j]
            s = summ[(summ.group == gname) & (summ.ref == ref)]
            M = np.full((8, len(bands)), np.nan)
            ann = [[""] * len(bands) for _ in range(8)]
            for _, r in s.iterrows():
                ci, bi = CH.index(r.ch), bands.index(r.band)
                M[ci, bi] = r.g_mean
                ann[ci][bi] = f"{r.g_mean:+.2f}\n{r.n_same_sign}/{r.n_rec}"
            im = viz.heatmap(ax, M, CH, bands, vmin=-1, vmax=1, annot=ann,
                             title=f"{gname} – ref {ref}", fontsize=7)
    fig.colorbar(im, ax=axes, fraction=0.02, label="mean Hedges g (MI − rest), log band power")
    fig.suptitle(title, fontsize=10)
    viz.savefig(fig, FIG / fname)


def fig_bp_distributions(data):
    """Within-recording z-scored log band power, class histograms (C3/C4, mu/highbeta/g30_45)."""
    combos = [("mu", "C3"), ("mu", "C4"), ("lowbeta", "C3"), ("highbeta", "C3"),
              ("g30_45", "C3"), ("hg70_118", "C3")]
    fig, axes = plt.subplots(4, len(combos), figsize=(3.2 * len(combos), 10), sharex=True)
    bins = np.linspace(-4, 4, 41)
    for i, b in enumerate(BLOCKS):
        for j, (band, ch) in enumerate(combos):
            ax = axes[i, j]
            zs = {0: [], 1: []}
            for r, d in data.items():
                if d.block != b or CH.index(ch) not in d.good:
                    continue
                v = d.meta[f"bp_{band}_{ch}"].to_numpy()
                z = (v - np.median(v)) / (stats.median_abs_deviation(v, scale="normal") + 1e-9)
                for k in (0, 1):
                    zs[k].append(z[d.meta.label.to_numpy() == k])
            for k in (0, 1):
                if zs[k]:
                    ax.hist(np.concatenate(zs[k]), bins=bins, density=True, histtype="step",
                            color=viz.CLASS_COLORS[k], label=["rest", "MI"][k], lw=1.2)
            ax.set_title(f"{b}: {band} {ch}", fontsize=8)
            ax.tick_params(labelsize=6)
            if i == 3:
                ax.set_xlabel("robust z (within recording)", fontsize=7)
        axes[0, 0].legend(fontsize=7)
    fig.suptitle("Distributions of log band power per class (native ref., sustained 2 s windows, "
                 "DEV, z-scored within recording). Windows overlap – shapes are descriptive.",
                 fontsize=10)
    fig.tight_layout()
    viz.savefig(fig, FIG / "bandpower_distributions.png", dpi=85)


# ---------------------------------------------------------------------------------------------
# 2. time-frequency ERD/ERS
# ---------------------------------------------------------------------------------------------
NPER, STEP = 128, 12


def tf_maps(d: RecData, ref: str, chans: list[str]):
    """Return f, t_rel, ERD% (n_ch, n_f, n_t) median over trials, relative to the median over
    sustained REST/BASELINE frames of the recording. Planned-cue locked."""
    x = d.ref(ref)
    ci = [CH.index(c) for c in chans]
    f, tt, S = signal.spectrogram(x[ci], fs=FS, nperseg=NPER, noverlap=NPER - STEP,
                                  window="hann", mode="psd")
    fsel = (f >= 2) & (f <= 45)
    f, S = f[fsel], S[:, fsel]
    fr = np.clip(np.round(tt * FS).astype(int), 0, d.rec.n - 1)
    ok = d.rec.valid[fr] & (tt > P.WARMUP_S)
    rest = ok & np.isin(d.track.state[fr], [L.REST, L.BASELINE])
    R = np.median(S[:, :, rest], axis=2, keepdims=True)
    a, b = EPOCH[d.block]
    nt = int((b - a) * FS / STEP)
    trials = []
    for c in d.cues.onset:
        i0 = np.searchsorted(tt, c + a)
        if i0 + nt > len(tt) or tt[i0] < P.WARMUP_S or not ok[i0:i0 + nt].mean() > 0.95:
            continue
        trials.append(S[:, :, i0:i0 + nt])
    if not trials:
        return f, None, None, 0
    T = np.median(np.array(trials), axis=0)
    t_rel = a + np.arange(nt) * STEP / FS        # frame centres rel. to cue (±1 frame)
    return f, t_rel, 100 * (T / R - 1), len(trials)


def tf_analysis(data):
    res = {}
    for r, d in data.items():
        for ref in REFS:
            out = tf_maps(d, ref, TF_CH)
            if out[1] is not None:
                res[(r, ref)] = out
        out = tf_maps(d, "lap", ["C3"])
        if out[1] is not None:
            res[(r, "lap")] = out
    return res


def _block_tf(data, tf, b, ref, ch_list, ch):
    maps = []
    for r, d in data.items():
        if d.block != b or (r, ref) not in tf or CH.index(ch) not in d.good:
            continue
        if ref == "lap" and not any(CH.index(n) in d.good for n in ("FC3", "CP3", "Cz")):
            continue
        f, t, M, _ = tf[(r, ref)]
        maps.append(M[ch_list.index(ch)])
    if not maps:
        return None
    return f, t, np.mean(maps, axis=0), len(maps)


def fig_tf(data, tf):
    rows_out = []
    for b in BLOCKS:
        fig, axes = plt.subplots(3, 6, figsize=(22, 10))
        mi_dur = float(np.median([d.cues.duration.median() for d in data.values()
                                  if d.block == b]))
        for i, ref in enumerate(REFS):
            for j, ch in enumerate(TF_CH):
                ax = axes[i, j]
                out = _block_tf(data, tf, b, ref, TF_CH, ch)
                if out is None:
                    ax.axis("off")
                    continue
                f, t, M, n = out
                im = ax.pcolormesh(t, f, np.clip(M, -60, 60), cmap="RdBu_r", vmin=-60, vmax=60,
                                   shading="nearest")
                for xv, ls in ((0, "-"), (L.DEFAULT_LAG, "--"), (mi_dur, "-")):
                    ax.axvline(xv, color="k", lw=0.8, ls=ls)
                ax.set_title(f"{ch} – {ref} (n={n} rec)", fontsize=9)
                if j == 0:
                    ax.set_ylabel("Hz")
        # row 3: Laplacian C3 + band time courses
        out = _block_tf(data, tf, b, "lap", ["C3"], "C3")
        ax = axes[2, 0]
        if out is not None:
            f, t, M, n = out
            ax.pcolormesh(t, f, np.clip(M, -60, 60), cmap="RdBu_r", vmin=-60, vmax=60,
                          shading="nearest")
            for xv, ls in ((0, "-"), (L.DEFAULT_LAG, "--"), (mi_dur, "-")):
                ax.axvline(xv, color="k", lw=0.8, ls=ls)
            ax.set_title(f"C3 Laplacian (n={n} rec)", fontsize=9)
            ax.set_ylabel("Hz")
        for j, (ch, band) in enumerate([("C3", "mu"), ("C3", "highbeta"), ("C4", "mu"),
                                        ("C4", "highbeta"), ("Cz", "mu")]):
            ax = axes[2, j + 1]
            lo, hi = BANDS[band]
            for ref, col in (("native", "#636363"), ("car", "#3182bd"), ("lap", "#e6550d")):
                if ref == "lap" and ch != "C3":
                    continue
                out = _block_tf(data, tf, b, ref, ["C3"] if ref == "lap" else TF_CH, ch)
                if out is None:
                    continue
                f, t, M, n = out
                curve = M[(f >= lo) & (f < hi)].mean(axis=0)
                ax.plot(t, curve, color=col, label=f"{ref} (n={n})")
                sus = curve[(t >= 2) & (t <= mi_dur)].mean()
                pre = curve[(t >= -2.5) & (t <= -0.5)].mean()
                rows_out.append({"block": b, "ch": ch, "band": band, "ref": ref, "n_rec": n,
                                 "sustained_pct": sus, "precue_pct": pre})
            ax.axvspan(0, mi_dur, color=viz.STATE_COLORS[L.MI], alpha=0.3, lw=0)
            ax.axhline(0, color="k", lw=0.5)
            ax.axvline(L.DEFAULT_LAG, color="k", lw=0.8, ls="--")
            ax.set_title(f"{ch} {band} {lo}–{hi} Hz", fontsize=9)
            ax.set_ylabel("% vs sustained rest", fontsize=8)
            ax.legend(fontsize=6)
        for ax in axes[-1]:
            ax.set_xlabel("time from planned MI cue (s)")
        fig.colorbar(im, ax=axes[:2], fraction=0.015, label="ERD/ERS % (median over trials)")
        fig.suptitle(f"Block {b}: cue-locked time–frequency power change vs sustained rest "
                     f"(DEV only; per recording median over trials, mean over recordings). "
                     f"Lines: planned cue, dashed = +lag 0.5 s, planned MI end at {mi_dur:g} s. "
                     "Spectrogram window 0.51 s (centred).", fontsize=10)
        viz.savefig(fig, FIG / f"tf_erd_block{b}.png", dpi=80)
    return pd.DataFrame(rows_out)


# ---------------------------------------------------------------------------------------------
# 3. correlation matrices per block
# ---------------------------------------------------------------------------------------------
def fig_corr(data):
    win = int(WIN_S * FS)
    fig, axes = plt.subplots(4, 3, figsize=(13, 16))
    out = {}
    for i, b in enumerate(BLOCKS):
        Z = {0: [], 1: []}
        for r, d in data.items():
            if d.block != b:
                continue
            x = P.filter_causal(d.xb, P.FilterSpec(band=(8.0, 30.0), notch_hz=None,
                                                   highpass_hz=None))
            for k in (0, 1):
                ends = d.meta.sample_end.to_numpy()[d.meta.label.to_numpy() == k]
                X = cut(x, ends, win)
                C = np.mean([np.corrcoef(w) for w in X[::4]], axis=0)
                Z[k].append(np.arctanh(np.clip(C, -0.999, 0.999)))
        Cr, Cm = np.tanh(np.mean(Z[0], 0)), np.tanh(np.mean(Z[1], 0))
        out[b] = (Cr, Cm)
        for j, (M, ttl, lim) in enumerate(((Cr, "rest", 1), (Cm, "MI", 1),
                                           (Cm - Cr, "MI − rest", 0.15))):
            im = viz.heatmap(axes[i, j], M, CH, CH, vmin=-lim, vmax=lim,
                             title=f"block {b}: {ttl} (n={len(Z[0])} rec)")
            if j != 1:
                fig.colorbar(im, ax=axes[i, j], fraction=0.04)
    fig.suptitle("Channel correlation, 8–30 Hz causal, native reference, sustained windows "
                 "(DEV; Fisher-z mean over recordings; all channels incl. bad ones)", fontsize=10)
    fig.tight_layout()
    viz.savefig(fig, FIG / "correlation_by_block.png", dpi=80)
    return out


# ---------------------------------------------------------------------------------------------
# 4. MRCP
# ---------------------------------------------------------------------------------------------
MRCP_CH = ["FC3", "C3", "Cz", "C4", "CP3"]


def mrcp(data):
    spec = P.FilterSpec(band=(0.3, 3.0), order=2, notch_hz=None, highpass_hz=None)
    a, b_ = -2.0, 6.0
    n = int((b_ - a) * FS)
    t = a + np.arange(n) / FS
    res = {}
    for r, d in data.items():
        xd, _ = qc.despike(d.rec.x)
        x = P.filter_causal(xd, spec)
        x = P.reference(x, "car", d.good)
        eps = []
        for c in d.cues.onset:
            i0 = int(round((c + a) * FS))
            if i0 < int(10 * FS) or i0 + n > d.rec.n:
                continue
            e = x[:, i0:i0 + n]
            e = e - e[:, (t >= -1.0) & (t < 0)].mean(axis=1, keepdims=True)
            if np.abs(e[d.good]).max() > 150 or d.rec.valid[i0:i0 + n].mean() < 0.97:
                continue
            eps.append(e)
        if eps:
            res[r] = np.array(eps)
    fig, axes = plt.subplots(4, len(MRCP_CH), figsize=(18, 11), sharex=True, sharey=True)
    rows = []
    for i, b in enumerate(BLOCKS):
        for j, ch in enumerate(MRCP_CH):
            ax = axes[i, j]
            ci = CH.index(ch)
            curves = []
            for r, eps in res.items():
                if data[r].block != b or ci not in data[r].good:
                    continue
                cv = eps[:, ci].mean(axis=0)
                curves.append(cv)
                ax.plot(t, cv, color="grey", lw=0.6, alpha=0.7)
            if curves:
                M = np.array(curves)
                ax.plot(t, M.mean(0), color="k", lw=1.6)
                post = M[:, (t >= 0.5) & (t <= 2.0)].mean(axis=1)
                rows.append({"block": b, "ch": ch, "n_rec": len(M),
                             "mean_0.5_2s_uv": post.mean(), "n_neg": int((post < 0).sum()),
                             "n_trials": int(sum(len(res[r]) for r in res
                                                 if data[r].block == b))})
            ax.axvline(0, color="k", lw=0.7)
            ax.axvline(L.DEFAULT_LAG, color="k", lw=0.7, ls="--")
            ax.axhline(0, color="k", lw=0.4)
            ax.set_title(f"{b} – {ch} (n={len(curves)} rec)", fontsize=9)
            if j == 0:
                ax.set_ylabel("µV (CAR)")
            if i == 3:
                ax.set_xlabel("time from planned MI cue (s)")
    axes[0, 0].set_ylim(-15, 15)
    fig.suptitle("MRCP: causal 0.3–3 Hz (Butterworth order 2), CAR over good channels, baseline "
                 "[−1, 0] s, epochs with |x| > 150 µV rejected. Grey: per recording; black: mean "
                 "(DEV only). Causal filtering delays/attenuates the slow potential.", fontsize=10)
    fig.tight_layout()
    viz.savefig(fig, FIG / "mrcp.png", dpi=80)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# 5. EMG / object audit: cue transients + high-band topographies
# ---------------------------------------------------------------------------------------------
def cue_transients(data):
    """Per trial: p2p (max over good channels) and 70-118 Hz RMS in [0, 1.5] s after the planned
    MI cue and after the planned rest cue, vs a pre-cue window [-2, -0.5] s (rest)."""
    bb = P.FilterSpec(band=(0.5, 45.0), highpass_hz=None, notch_hz=60.0)
    hg = P.FilterSpec(band=(70.0, 118.0), highpass_hz=None, notch_hz=60.0)
    rows, env = [], {}
    win_env = (-3.0, 6.0)
    ne = int((win_env[1] - win_env[0]) * FS)
    te = win_env[0] + np.arange(ne) / FS
    for r, d in data.items():
        xd, _ = qc.despike(d.rec.x)
        x1 = P.filter_causal(xd, bb)
        x2 = P.filter_causal(xd, hg)
        g = d.good
        rest_mask = (d.track.state == L.REST) | (d.track.state == L.BASELINE)
        rms_rest_bb = np.sqrt(np.median(x1[g][:, rest_mask] ** 2, axis=1))
        rms_rest_hg = np.sqrt(np.median(x2[g][:, rest_mask] ** 2, axis=1))
        seg = L.label_track(r, d.rec.n, lag=0.0).segments
        e_bb, e_hg = [], []
        for _, s in seg.iterrows():
            if s.kind == "baseline":
                continue
            c = s.onset
            i_pre0, i_pre1 = int((c - 2.0) * FS), int((c - 0.5) * FS)
            i_po0, i_po1 = int(c * FS), int((c + 1.5) * FS)
            if i_pre0 < int(P.WARMUP_S * FS) or i_po1 > d.rec.n:
                continue

            def p2p(x, a, b):
                return float((x[g, a:b].max(axis=1) - x[g, a:b].min(axis=1)).max())

            def hrms(a, b):
                return float(np.median(np.sqrt((x2[g, a:b] ** 2).mean(axis=1)) / rms_rest_hg))
            rows.append({"rec_id": r, "block": d.block, "cue": "MI" if s.label == 1 else "rest",
                         "p2p_pre": p2p(x1, i_pre0, i_pre1), "p2p_post": p2p(x1, i_po0, i_po1),
                         "hg_pre": hrms(i_pre0, i_pre1), "hg_post": hrms(i_po0, i_po1)})
            if s.label == 1:
                i0 = int((c + win_env[0]) * FS)
                if i0 + ne <= d.rec.n:
                    e_bb.append(np.median(np.abs(x1[g, i0:i0 + ne]) / rms_rest_bb[:, None],
                                          axis=0))
                    e_hg.append(np.median(np.abs(x2[g, i0:i0 + ne]) / rms_rest_hg[:, None],
                                          axis=0))
        if e_bb:
            sm = int(0.1 * FS)
            k = np.ones(sm) / sm
            env[r] = (np.convolve(np.median(e_bb, 0), k, "same"),
                      np.convolve(np.median(e_hg, 0), k, "same"))
    df = pd.DataFrame(rows)
    df["ratio_p2p"] = df.p2p_post / df.p2p_pre
    df["ratio_hg"] = df.hg_post / df.hg_pre
    # figure: cue-locked amplitude envelopes per block
    fig, axes = plt.subplots(2, 4, figsize=(20, 7), sharex=True)
    for j, b in enumerate(BLOCKS):
        for i, (lab, k) in enumerate((("0.5–45 Hz |x| / rest RMS", 0),
                                      ("70–118 Hz |x| / rest RMS", 1))):
            ax = axes[i, j]
            cs = [env[r][k] for r in env if data[r].block == b]
            for cv in cs:
                ax.plot(te, cv, color="grey", lw=0.6)
            if cs:
                ax.plot(te, np.mean(cs, 0), color="k", lw=1.5)
            ax.axvline(0, color="r", lw=0.8)
            ax.axvline(L.DEFAULT_LAG, color="r", lw=0.8, ls="--")
            ax.axvspan(0, 1.5, color="#fdd0a2", alpha=0.4, lw=0)
            ax.set_title(f"block {b}: {lab} (n={len(cs)} rec)", fontsize=9)
            if i == 1:
                ax.set_xlabel("time from planned MI cue (s)")
    fig.suptitle("Cue-locked amplitude (median over trials and good channels, relative to "
                 "the recording's rest RMS; 0.1 s smoothing). Orange: 0–1.5 s transient window. "
                 "DEV only.", fontsize=10)
    fig.tight_layout()
    viz.savefig(fig, FIG / "emg_cue_transients.png", dpi=85)
    return df


def fig_topos(summ: pd.DataFrame):
    groups = ["A", "B", "C", "D", "A+B (object)", "C+D (no object)"]
    bands = ["mu", "highbeta", "g30_45", "hg70_118"]
    fig, axes = plt.subplots(len(bands), len(groups), figsize=(3.0 * len(groups), 3.1 * len(bands)))
    for i, band in enumerate(bands):
        for j, gname in enumerate(groups):
            s = summ[(summ.group == gname) & (summ.ref == "native") & (summ.band == band)]
            vals = {r.ch: r.g_mean for _, r in s.iterrows()}
            sm = viz.topo8(axes[i, j], vals, vmin=-0.8, vmax=0.8,
                           title=f"{gname}\n{band}" if i == 0 else band)
    fig.colorbar(sm, ax=axes, fraction=0.02, label="mean Hedges g (MI − rest), native ref.")
    fig.suptitle("Topography of MI−rest effects (8-electrode schematic, nose up, left = left). "
                 "Grey = channel bad in all recordings of the group. DEV only.", fontsize=10)
    viz.savefig(fig, FIG / "emg_topographies.png", dpi=85)


# ---------------------------------------------------------------------------------------------
# 6. confounds
# ---------------------------------------------------------------------------------------------
def confounds(data):
    rows = []
    lp = P.FilterSpec(band=(0.05, 1.0), order=2, notch_hz=None, highpass_hz=None)
    win = int(WIN_S * FS)
    for r, d in data.items():
        st = d.track.state
        mi = st == L.MI
        rs = (st == L.REST) | (st == L.BASELINE)
        w = P.warmup_mask(d.rec.n)
        mi, rs = mi & w, rs & w
        interp = d.rec.interp
        inval = ~d.rec.valid
        # gap run onsets
        on = np.diff(np.concatenate([[0], inval.astype(int)])) == 1
        spk = d.spikes.any(axis=0)
        sp_on = np.diff(np.concatenate([[0], spk.astype(int)])) == 1
        # slow drift: 0.05-1 Hz window mean & std, per good channel
        xd, _ = qc.despike(d.rec.x)
        xl = P.filter_causal(xd, lp)
        y = d.meta.label.to_numpy()
        ends = d.meta.sample_end.to_numpy()
        Xl = cut(xl, ends, win)
        gm = [hedges_g(Xl[y == 1, c].mean(-1), Xl[y == 0, c].mean(-1)) for c in d.good]
        gs = [hedges_g(np.log(Xl[y == 1, c].std(-1)), np.log(Xl[y == 0, c].std(-1)))
              for c in d.good]
        # time-position
        t_mi = d.meta.t_end[y == 1].mean()
        t_rest = d.meta.t_end[y == 0].mean()
        is_base = d.meta.state_end.to_numpy() == L.BASELINE
        # mu power at C3 (or Cz) with vs without baseline windows
        chn = "C3" if CH.index("C3") in d.good else "Cz"
        v = d.meta[f"bp_mu_{chn}"].to_numpy()
        g_with = hedges_g(v[y == 1], v[y == 0])
        g_wo = hedges_g(v[y == 1], v[(y == 0) & ~is_base])
        rho = stats.spearmanr(d.meta.t_end[y == 0], v[y == 0]).statistic
        # BASELINE vs inter-trial REST windows (both class 0): nonstationarity check
        itr = (y == 0) & ~is_base
        bvr = {}
        for band in ("mu", "highbeta", "g30_45"):
            gg = [hedges_g(d.meta[f"bp_{band}_{CH[c]}"].to_numpy()[is_base],
                           d.meta[f"bp_{band}_{CH[c]}"].to_numpy()[itr]) for c in d.good]
            bvr[f"base_vs_rest_g_{band}"] = float(np.nanmedian(gg))
        rows.append({"rec_id": r, "block": d.block,
                     "interp_pct_mi": 100 * interp[mi].mean(),
                     "interp_pct_rest": 100 * interp[rs].mean(),
                     "gaps_per_min_mi": on[mi].sum() / (mi.sum() / FS / 60),
                     "gaps_per_min_rest": on[rs].sum() / (rs.sum() / FS / 60),
                     "spikes_per_min_mi": sp_on[mi].sum() / (mi.sum() / FS / 60),
                     "spikes_per_min_rest": sp_on[rs].sum() / (rs.sum() / FS / 60),
                     "slow_mean_g_median": float(np.nanmedian(gm)),
                     "slow_mean_g_maxabs": float(np.nanmax(np.abs(gm))),
                     "slow_logstd_g_median": float(np.nanmedian(gs)),
                     "t_mean_mi": t_mi, "t_mean_rest": t_rest,
                     "baseline_frac_of_rest": float(is_base[y == 0].mean()),
                     "mu_ch": chn, "mu_g_with_baseline": g_with, "mu_g_without_baseline": g_wo,
                     "rest_mu_vs_time_spearman": rho, **bvr})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# 7. ICA (exploratory, one D recording)
# ---------------------------------------------------------------------------------------------
def ica_explore(d: RecData):
    import mne
    mne.set_log_level("ERROR")
    g = d.good
    names = [CH[c] for c in g]
    xd, _ = qc.despike(d.rec.x)
    x = P.filter_zerophase(xd, P.FilterSpec(band=(1.0, 40.0), highpass_hz=None))[g]
    s0 = int(P.WARMUP_S * FS)
    info = mne.create_info(names, FS, "eeg")
    raw = mne.io.RawArray(x[:, s0:] * 1e-6, info)
    raw.set_montage("standard_1020")
    ica = mne.preprocessing.ICA(n_components=len(g), method="fastica", random_state=42,
                                max_iter=1000)
    ica.fit(raw)
    S = ica.get_sources(raw).get_data()
    A = ica.get_components()                       # (n_ch, n_comp) patterns
    f, p = signal.welch(S, fs=FS, nperseg=500)
    rows = []
    y_state = d.track.state[s0:]
    mi, rs = y_state == L.MI, np.isin(y_state, [L.REST, L.BASELINE])
    var = (A ** 2).sum(0) * S.var(axis=1)
    for k in range(S.shape[0]):
        pk = p[k]
        mu = pk[(f >= 8) & (f < 13)].sum()
        hf = pk[(f >= 30) & (f < 40)].sum()
        lo = pk[(f >= 1) & (f < 4)].sum()
        env = np.abs(signal.hilbert(P.filter_zerophase(S[k:k + 1], P.FilterSpec(
            band=(8, 13), highpass_hz=None, notch_hz=None))[0])) ** 2
        rows.append({"comp": k, "var_pct": 100 * var[k] / var.sum(),
                     "kurtosis": float(stats.kurtosis(S[k])),
                     "mu_frac": mu / pk.sum(), "hf30_40_frac": hf / pk.sum(),
                     "delta_frac": lo / pk.sum(),
                     "mu_MI_vs_rest_pct": 100 * (np.median(env[mi]) / np.median(env[rs]) - 1),
                     "pattern": ", ".join(f"{n}:{v:+.2f}" for n, v in
                                          zip(names, A[:, k] / np.abs(A[:, k]).max()))})
    df = pd.DataFrame(rows).sort_values("var_pct", ascending=False)
    fig, axes = plt.subplots(2, len(g), figsize=(2.8 * len(g), 5.8))
    for j, k in enumerate(df.comp):
        vals = {n: v for n, v in zip(names, A[:, k] / np.abs(A[:, k]).max())}
        viz.topo8(axes[0, j], vals, vmin=-1, vmax=1, fmt="{:+.1f}",
                  title=f"IC{k} {df.set_index('comp').at[k, 'var_pct']:.0f}%")
        axes[1, j].semilogy(f, p[k], lw=0.8)
        axes[1, j].set_xlim(1, 45)
        axes[1, j].set_xlabel("Hz", fontsize=7)
        axes[1, j].tick_params(labelsize=6)
    fig.suptitle(f"Exploratory FastICA on {d.rec_id} ({len(g)} good channels, 1–40 Hz). "
                 "Top: normalised patterns; bottom: source PSD. Diagnostic only – not used in the "
                 "pipeline.", fontsize=10)
    fig.tight_layout()
    viz.savefig(fig, FIG / f"ica_{d.rec_id}.png", dpi=85)
    return df


# ---------------------------------------------------------------------------------------------
def main():
    t0 = time.time()
    FIG.mkdir(parents=True, exist_ok=True)
    cq = qc.load_channel_quality()
    if cq is None:
        raise SystemExit("run scripts/02_qc.py first (config/channel_quality.yaml missing)")
    data = {r: load(r, cq) for r in DEV}
    print(f"loaded {len(data)} DEV recordings in {time.time() - t0:.1f}s")
    eff, psd = effect_tables(data)
    eff.to_csv(RES / "eda_effects_per_recording.csv", index=False)
    groups = {b: [r for r in DEV if data[r].block == b] for b in BLOCKS}
    groups["A+B (object)"] = groups["A"] + groups["B"]
    groups["C+D (no object)"] = groups["C"] + groups["D"]
    summ = block_summary(eff, groups)
    summ.to_csv(RES / "eda_effects_summary.csv", index=False)
    fig_psd(data, psd)
    fig_effects(summ, list(BLOCKS), "bandpower_effects_by_block.png",
                "Signed effect size of log band power (MI − rest) per channel × band; cell: mean "
                "Hedges g over recordings / number of recordings with the same sign (DEV only)")
    fig_effects(summ, ["A+B (object)", "C+D (no object)"], "bandpower_effects_object.png",
                "Object (A+B) vs no object (C+D): mean Hedges g (MI − rest) and sign consistency")
    fig_bp_distributions(data)
    fig_topos(summ)
    print(f"effects done {time.time() - t0:.1f}s")
    tf = tf_analysis(data)
    tfs = fig_tf(data, tf)
    tfs.to_csv(RES / "eda_tf_summary.csv", index=False)
    print(f"tf done {time.time() - t0:.1f}s")
    corr = fig_corr(data)
    mr = mrcp(data)
    tr = cue_transients(data)
    tr.to_csv(RES / "eda_cue_transients.csv", index=False)
    cf = confounds(data)
    cf.to_csv(RES / "eda_confounds.csv", index=False)
    ica = ica_explore(data["s2_run01"])
    print(f"all analyses done {time.time() - t0:.1f}s")
    write_report(data, eff, summ, tfs, corr, mr, tr, cf, ica)
    print(f"total {time.time() - t0:.1f}s")


# ---------------------------------------------------------------------------------------------
def _cell(summ, group, ref, ch, band):
    r = summ[(summ.group == group) & (summ.ref == ref) & (summ.ch == ch) & (summ.band == band)]
    if r.empty:
        return "–"
    r = r.iloc[0]
    return f"{r.g_mean:+.2f} ({r.n_same_sign}/{r.n_rec})"


def _g(summ, group, ref, ch, band):
    r = summ[(summ.group == group) & (summ.ref == ref) & (summ.ch == ch) & (summ.band == band)]
    return float(r.g_mean.iloc[0]) if len(r) else np.nan


def write_report(data, eff, summ, tfs, corr, mr, tr, cf, ica):
    erd = pd.read_csv(RES / "label_erd_per_block.csv") if (RES / "label_erd_per_block.csv").exists() \
        else None
    groups = ["A", "B", "C", "D", "A+B (object)", "C+D (no object)"]
    nrec = {b: sum(d.block == b for d in data.values()) for b in BLOCKS}
    excl = {r: [CH[c] for c in range(8) if c not in d.good] for r, d in data.items()}
    md = ["# EDA report", "",
          "Generated by `scripts/03_eda.py`. Figures in `figures/eda/`; numbers in "
          "`results/eda_*.csv`.", "",
          "**DATA POLICY: every analysis in this report is class-conditional or cue-locked and uses "
          "the 15 DEV recordings only. The locked test recordings (trial_10, long_6, s2_run04) were "
          "not loaded.** DEV recordings per block: "
          + ", ".join(f"{b} = {nrec[b]}" for b in BLOCKS)
          + ". Block C has a single DEV recording (long_4) and block B two, so their numbers are "
          "anecdotal.", "",
          "## Methods (common to all sections)", "",
          "- Signal: `bci.io` grid, short single-channel spikes removed (`qc.despike`), causal "
          "0.5 Hz high-pass + 60/120 Hz notch (`bci.preprocess`). Channels per recording: not "
          "BAD and not bridged to a BAD channel (`qc.good_channels(strict=True)`); excluded: "
          + "; ".join(f"{r}: {', '.join(c)}" for r, c in excl.items()) + ".",
          "- Sustained windows: `bci.epochs.make_windows` (2 s, step 0.5 s, lag 0.5 s, "
          "MI = [cue+1.5 s, rest cue+0.5 s), rest = [rest cue+2.5 s, next cue+0.5 s) incl. "
          "BASELINE, ≤ 3 % invalid). Welch PSD per window (1 s segments).",
          "- Effect size: per recording, Hedges g of log band power MI − rest over windows "
          "(also AUROC in `results/eda_effects_per_recording.csv`); then the mean over recordings "
          "and the number of recordings whose g has the same sign as the mean (k/n). Windows "
          "overlap and are not independent, so per-window tests are not reported.",
          "- References: native (right mastoid), CAR over the usable channels, C3 Laplacian "
          "(C3 − mean of usable FC3, CP3, C5, Cz).", "",
          "## 1. Spectra rest vs MI", "",
          "`psd_rest_vs_mi_native.png`, `psd_rest_vs_mi_car.png`: per block × channel, rest (blue) "
          "and MI (red) log PSD (median over windows per recording, mean ± SEM over recordings) "
          "and the MI − rest difference in dB (black). The dominant spectral feature in every "
          "block is a broadband rise of MI over rest above ≈ 20 Hz; a mu-band dip during MI is "
          "visible in block D (and B), not in A.", "",
          "## 2. Band-power effects (signed effect size, sign consistency)", "",
          "`bandpower_effects_by_block.png`, `bandpower_effects_object.png`, "
          "`bandpower_distributions.png`. Cells: mean Hedges g (MI − rest) (k/n recordings with "
          "the same sign). Negative = lower power during MI (ERD).", ""]
    bands = ["delta", "theta", "mu", "lowbeta", "highbeta", "g30_45", "hg70_118"]
    for ref in ("car", "native"):
        md += [f"### Reference: {ref}", "", "| group | ch | " + " | ".join(bands) + " |",
               "|" + "---|" * (len(bands) + 2)]
        for gname in groups:
            for ch in ["C3", "CP3", "Cz", "C4", "FC3", "FC4"]:
                md.append(f"| {gname} | {ch} | " + " | ".join(_cell(summ, gname, ref, ch, b)
                                                           for b in bands) + " |")
        md.append("")
    # TF
    md += ["## 3. Time–frequency ERD/ERS (cue-locked)", "",
           "`tf_erd_block{A,B,C,D}.png`: spectrogram (0.51 s Hann, 48 ms step), power relative to "
           "the median over the recording's sustained REST+BASELINE frames, median over trials per "
           "recording, mean over recordings; rows native / CAR / (C3 Laplacian + band time "
           "courses). Table: mean change during [cue+2 s, planned MI end] (sustained) and "
           "[−2.5, −0.5] s (pre-cue), %.", "",
           "| block | ch | band | ref | n rec | sustained % | pre-cue % |", "|---|---|---|---|---|---|---|"]
    for _, r in tfs.iterrows():
        md.append(f"| {r.block} | {r.ch} | {r.band} | {r.ref} | {r.n_rec} | "
                  f"{r.sustained_pct:+.0f} | {r.precue_pct:+.0f} |")
    if erd is not None:
        e = erd[(erd.ch == "C3") | (erd.ch == "C4") | (erd.ch == "CP3")]
        md += ["", "Apparent ERD onset latency relative to the PLANNED cue (from "
               "`scripts/01_labels.py`, DEV only, CAR, descriptive, not used for tuning): "
               + "; ".join(f"{r.block} {r.band} {r.ch} {r.onset_latency_s:+.1f} s"
                           for _, r in e.iterrows() if np.isfinite(r.onset_latency_s)) + ".", ""]
    # correlation
    md += ["## 4. Channel correlation / covariance structure", "",
           "`correlation_by_block.png` (8–30 Hz, native reference, Fisher-z mean over recordings). "
           "Mean off-diagonal MI − rest change in r: "
           + ", ".join(f"{b} {np.mean((corr[b][1] - corr[b][0])[np.triu_indices(8, 1)]):+.3f} "
                       f"(max |Δr| {np.abs(corr[b][1] - corr[b][0]).max():.2f})" for b in BLOCKS)
           + ". The covariance structure is dominated by the common mode (r 0.7–0.95 between "
           "usable channels); class-related changes in correlation are small, so Riemannian "
           "features will mostly have to exploit variance (power) changes, i.e. the same ERD "
           "information as band power.", ""]
    # MRCP
    md += ["## 5. MRCP (0.3–3 Hz, causal)", "", "`mrcp.png`. Mean amplitude in [0.5, 2] s after "
           "the planned cue (µV, CAR, baseline [−1, 0] s) and the number of recordings with a "
           "negative value:", "", "| block | ch | n rec | trials | mean µV | n negative |",
           "|---|---|---|---|---|---|"]
    for _, r in mr.iterrows():
        md.append(f"| {r.block} | {r.ch} | {r.n_rec} | {r.n_trials} | {r['mean_0.5_2s_uv']:+.2f}"
                  f" | {r.n_neg}/{r.n_rec} |")
    md += ["", "No consistent movement-related cortical potential (expected: a negativity of a "
           "few µV at C3/Cz around MI onset) is visible in any block, including C and D: the "
           "per-recording curves scatter around zero with mixed sign. Possible reasons: cue-time "
           "jitter of ±2–4 s smears any slow potential (an MRCP is ~1–2 s wide); the "
           "spatially uniform post-cue transient (section 6) dominates the low band; the common "
           "mode / reference noise. MRCP features are not promising with this labelling.", ""]
    # EMG audit
    trs = tr.groupby(["block", "cue", "rec_id"])[["ratio_p2p", "ratio_hg"]].median()
    trb = trs.groupby(["block", "cue"]).agg(["mean", "min", "max"])
    md += ["## 6. EMG / object audit", "",
           "### 6a. High-frequency power during sustained MI", "",
           "| group | ref | 30–45 Hz g at C3 / C4 / FC4 / Cz | 70–118 Hz g at C3 / C4 / FC4 / Cz |"
           " mu g at C3 / C4 |", "|---|---|---|---|---|"]
    for gname in groups:
        for ref in ("native", "car"):
            md.append(f"| {gname} | {ref} | "
                      + " / ".join(_cell(summ, gname, ref, c, "g30_45")
                                   for c in ("C3", "C4", "FC4", "Cz")) + " | "
                      + " / ".join(_cell(summ, gname, ref, c, "hg70_118")
                                   for c in ("C3", "C4", "FC4", "Cz")) + " | "
                      + " / ".join(_cell(summ, gname, ref, c, "mu") for c in ("C3", "C4"))
                      + " |")
    md += ["", "`emg_topographies.png`: topographies of g for mu, 20–30, 30–45, 70–118 Hz.", "",
           "### 6b. Cue-onset transients", "",
           "`emg_cue_transients.png`: cue-locked amplitude (0.5–45 Hz and 70–118 Hz) relative to "
           "rest RMS. Table: per recording the median over cues of post/pre ratios, where post = "
           "[cue, cue+1.5 s] and pre = [cue−2, cue−0.5 s]; p2p = max over usable channels of the "
           "0.5–45 Hz p2p; hg = 70–118 Hz RMS. Mean (min–max) over recordings:", "",
           "| block | cue | p2p post/pre | 70–118 Hz RMS post/pre |", "|---|---|---|---|"]
    for (b, cue), row in trb.iterrows():
        md.append(f"| {b} | {cue} | {row[('ratio_p2p', 'mean')]:.2f} "
                  f"({row[('ratio_p2p', 'min')]:.2f}–{row[('ratio_p2p', 'max')]:.2f}) | "
                  f"{row[('ratio_hg', 'mean')]:.2f} ({row[('ratio_hg', 'min')]:.2f}–"
                  f"{row[('ratio_hg', 'max')]:.2f}) |")
    md += ["", *EMG_TEXT, ""]
    # confounds
    md += ["## 7. Confound checks", "",
           "| rec_id | blk | interp % MI / rest | gap runs per min MI / rest | spikes per min MI / "
           "rest | slow (0.05–1 Hz) mean g, median ch (max abs) | slow log-SD g | mean t MI / "
           "rest s | baseline share of rest windows | mu g with / without baseline (ch) | "
           "baseline vs inter-trial rest g: mu / 20–30 / 30–45 |", "|" + "---|" * 11]
    for _, r in cf.iterrows():
        md.append(f"| {r.rec_id} | {r.block} | {r.interp_pct_mi:.2f} / {r.interp_pct_rest:.2f} | "
                  f"{r.gaps_per_min_mi:.1f} / {r.gaps_per_min_rest:.1f} | "
                  f"{r.spikes_per_min_mi:.2f} / {r.spikes_per_min_rest:.2f} | "
                  f"{r.slow_mean_g_median:+.2f} ({r.slow_mean_g_maxabs:.2f}) | "
                  f"{r.slow_logstd_g_median:+.2f} | {r.t_mean_mi:.0f} / {r.t_mean_rest:.0f} | "
                  f"{r.baseline_frac_of_rest:.2f} | {r.mu_g_with_baseline:+.2f} / "
                  f"{r.mu_g_without_baseline:+.2f} ({r.mu_ch}) | {r.base_vs_rest_g_mu:+.2f} / "
                  f"{r.base_vs_rest_g_highbeta:+.2f} / {r.base_vs_rest_g_g30_45:+.2f} |")
    ab = cf[cf.block.isin(["A", "B"])]
    pw = {k: stats.wilcoxon(ab[f"{k}_mi"], ab[f"{k}_rest"]).pvalue
          for k in ("interp_pct", "gaps_per_min")}
    md += ["", f"- **Dropped samples / gaps vs class**: in A+B (where drops occur, ≈2.2 %) the "
           f"interpolated fraction is {ab.interp_pct_mi.mean():.2f} % in MI vs "
           f"{ab.interp_pct_rest.mean():.2f} % in rest (Wilcoxon over {len(ab)} recordings "
           f"p = {pw['interp_pct']:.2f}); masked-gap onsets {ab.gaps_per_min_mi.mean():.1f} vs "
           f"{ab.gaps_per_min_rest.mean():.1f} per min (p = {pw['gaps_per_min']:.2f}). No class "
           "association. The drop rate is, however, perfectly confounded with block "
           "(A/B ≈ 2.3 % vs C/D ≈ 0.2 %), so any A/B vs C/D difference may partly be "
           "acquisition-related.",
           "- **Glitches vs class**: the multi-channel glitch rows masked by `bci.io` are not "
           "exposed per sample (only counts), so their class association could not be tested "
           "directly (see recommendation to orchestrator). The residual single-channel spikes "
           f"occur only in rest/baseline periods ({ab.spikes_per_min_rest.sum():.1f} vs "
           f"{ab.spikes_per_min_mi.sum():.1f} per min summed over A/B recordings; 0 in C/D) – "
           "too few to matter after despiking, but an un-despiked C3 spike in a rest window would "
           "be a large, class-associated outlier.",
           "- **Slow drift (< 1 Hz)**: the mean of the 0.05–1 Hz signal differs between MI and "
           "rest windows with large but recording-specific effect sizes in block A (median-channel"
           " g from −1.9 to +0.4, sign inconsistent), and consistently positive but moderate in D "
           "(+0.19 to +0.45). Slow-band SD is lower during MI in all D recordings (g −0.23 to "
           "−0.51), mirroring the delta-power decrease in section 2. Any feature with content "
           "< 1–4 Hz (MRCP, broadband covariance without high-pass) can pick up drift/movement "
           "differences; the 8–30 Hz deployment band is not affected directly.",
           "- **Time-position confound**: the 60 s BASELINE is at the start, so rest windows are "
           "on average earlier than MI windows (e.g. s2_run01: 171 s vs 208 s; trial_1: 65 s vs "
           "109 s). Slow nonstationarity can therefore masquerade as a class effect. Rest mu power "
           "rises with time in all 9 A recordings (Spearman ρ +0.01 to +0.31). Baseline windows differ "
           "from inter-trial rest in a recording-specific way (mu g −0.7…+0.2; 30–45 Hz up to "
           "+2.3 in long_4). The C3/Cz mu effect with vs without baseline windows changes little "
           "in C/D, but by up to 0.2 in g in some A recordings. **Recommend the "
           "`use_baseline=False` ablation** (Phase 5) and reporting both.",
           "- **Rejection rates by class** (qc_report §5): roughly balanced (A 37 vs 40 %, "
           "B 14 vs 16 %, C 5 vs 7 %, D 4.1 vs 2.5 % rest vs MI).", ""]
    # ICA
    md += ["## 8. ICA (exploratory; s2_run01 only; not used in the pipeline)", "",
           "`ica_s2_run01.png`. FastICA, 7 usable channels (C5 excluded), 1–40 Hz zero-phase. "
           "mu MI/rest = median 8–13 Hz envelope of the source during MI vs rest/baseline "
           "samples.", "", "| IC | var % | kurtosis | 8–13 Hz share | 30–40 Hz share | "
           "mu MI vs rest % | normalised pattern |", "|---|---|---|---|---|---|---|"]
    for _, r in ica.iterrows():
        md.append(f"| {r.comp} | {r.var_pct:.1f} | {r['kurtosis']:.1f} | {r.mu_frac:.2f} | "
                  f"{r.hf30_40_frac:.2f} | {r.mu_MI_vs_rest_pct:+.0f} | {r.pattern} |")
    md += ["", *ICA_TEXT, ""]
    md += ["## 9. Conclusions per block", "", *CONCLUSIONS, "",
           "## 10. Recommendations", "", *RECOMMENDATIONS, ""]
    (ROOT / "reports" / "eda_report.md").write_text("\n".join(md) + "\n")


EMG_TEXT = [
    "- **Sign and topography**: 30–45 Hz and 70–118 Hz power is HIGHER during sustained MI than "
    "during rest in every block, on essentially all channels, and in most recordings (e.g. C+D "
    "4/4 recordings positive at C3, C4, FC4; A+B 5/7–11/11). The increase is broad (all "
    "electrodes), largest at the lateral/frontal edge (FC4, C4, FC3) and survives CAR, i.e. it "
    "is not purely common-mode. A cortical ERD is a power DECREASE; a broadband increase that "
    "grows into the 70–118 Hz range is the signature of muscle activity (Goncharova 2003). The "
    "most plausible explanation is tonic muscle tension (face/jaw/neck/shoulder) while imagining "
    "the grip.",
    "- **Object vs no object**: the high-frequency increase is NOT specific to the object "
    "blocks: it is at least as large in C+D (no object) as in A+B (30–45 Hz g at C4 +0.42 vs "
    "+0.44; 70–118 Hz +0.33 vs +0.29, native). Holding an object therefore does not explain "
    "it. What differs between A+B and C+D is the mu/low-beta band: in C+D there is a "
    "consistent DECREASE (ERD) on top of the high-frequency increase, in A it is absent at C3 "
    "(native) and weak under CAR.",
    "- **Cue transients**: every cue (MI and rest) is followed by a spatially uniform, mainly "
    "0.5–4 Hz transient peaking ≈ 0.7–1.0 s after the planned cue, ≈ 1.3–1.6× the pre-cue p2p "
    "(≈ 2× in amplitude envelope), present in all blocks including C/D. Because it follows rest "
    "cues as much as MI cues and has no 70–118 Hz component at MI onset, it is an "
    "orienting/auditory or small-movement/ocular response to the spoken cue (or reference-ear "
    "movement), not MI-specific EMG. It mostly falls inside TRANS_IN ([cue+0.5, cue+1.5) s) but "
    "extends to ≈ 2 s in B/D, i.e. into the first sustained-MI windows. Its sharpness in the "
    "average implies that the planned cue times are accurate to well under ±1 s on average "
    "(an encouraging sign for the labels, though individual cues may still be off).",
    "- **70–118 Hz after cues**: 70–118 Hz RMS rises after the REST cue (post/pre ≈ 1.3 in A, "
    "≈ 1.5 in D) and, in D, ramps up ≈ 1.5–2 s after the MI cue and stays elevated during MI "
    "(see figure) – consistent with tonic tension during MI and movement/relaxation at the "
    "return to rest.",
    "- **Implication**: high beta (20–30 Hz) and anything above 30 Hz carry an EMG-like, "
    "class-correlated component in all blocks. A classifier using 8–30 Hz can partially exploit "
    "it via the 20–30 Hz end. An EMG-band-only control model (30–45 / 70–118 Hz) is essential "
    "(Phase 5); if it decodes MI vs rest above chance, EMG contamination is demonstrated.",
]

ICA_TEXT = [
    "- One component (IC0, ≈ 72 % of variance) is the common mode (same-sign pattern on all "
    "channels). One spiky component (kurtosis ≈ 64) with a fronto-central maximum looks "
    "artifactual (blink/movement). Two mu-rich components (≈ 45 % of their power in 8–13 Hz) "
    "show strong suppression during MI (≈ −55…−60 %): one with a left centro-parietal "
    "(CP3/C3) pattern, one with a C4/CP3 pattern.",
    "- Assessment: ICA can isolate plausible sensorimotor mu sources here, but with 7 usable "
    "channels, no EOG/EMG references, strong common mode, per-recording channel changes and "
    "only ~5 min per run, the decomposition is unlikely to be stable across recordings/sessions,"
    " and it would have to be refit inside every CV fold to avoid leakage. Supervised spatial "
    "filters (CSP, Riemannian) learned in-fold address the same need. **ICA is not "
    "recommended for the pipeline**; it remains a diagnostic.",
]

CONCLUSIONS = [
    "- **Block D (session 2, no object; 3 DEV recordings)** – the clearest data. mu (8–13 Hz) "
    "and low-beta (13–20 Hz) ERD during MI is present in all three recordings at C3, CP3, Cz "
    "and C4 (CAR g: C3 −0.77, CP3 −0.99, C4 −1.19 for mu; 3/3 negative everywhere), with "
    "≈ −30 to −50 % power change and an apparent onset ≈ 0.8–0.9 s after the planned cue. "
    "It is **not left-lateralised**: C4 shows an equal or larger ERD than C3 (bilateral ERD is "
    "common for imagined grasp, but a contralateral C3 dominance was expected for right-hand "
    "MI). High beta (20–30 Hz) shows no ERD; 30–45/70–118 Hz increase (EMG-like, see §6).",
    "- **Block C (long_4 only)** – mu/low-beta decrease under CAR at C3 and C4 (g ≈ −0.3 to "
    "−0.5; TF −11 to −17 % at C3), no decrease in the native reference (common-mode increase "
    "masks it). Single recording: anecdotal, direction consistent with D.",
    "- **Block B (long_2, long_3, object)** – low-beta/mu ERD at C3 under CAR (g −0.8/−0.67, "
    "2/2 recordings), Laplacian C3 mu ≈ −34 %. Consistent with D but n = 2.",
    "- **Block A (short 4 s, object; 9 DEV recordings, C3 usable in only 5)** – **no reliable "
    "mu/beta ERD at C3**. Native reference: mu g ≈ 0, highbeta/30–45/70–118 Hz increases "
    "(+0.3 to +0.5, consistent in 7–9/9 at C4). CAR: weak mu/low-beta decrease at C4, Cz and "
    "C3 (g −0.24 to −0.39; Cz low beta 9/9 negative) but CP3 shows a consistent INCREASE in all "
    "bands. Sustained MI is only 2.5 s per trial, rest windows are short, artifact load is high "
    "(≈ 24 % of 1 s windows exceed 150 µV), and C3 is compromised in trial_1–4 (bridged to the "
    "bad C5). Any decoding in block A is likely to rely on EMG-like broadband power rather than "
    "ERD.",
    "- **Across blocks**: ERD strength increases from A → B/C → D, i.e. with longer MI periods, "
    "the absence of the object and better contact/acquisition (session 2). These factors are "
    "confounded with each other and with the dropped-sample rate, so the cause cannot be "
    "identified from these data.",
    "- **Most promising features**: mu 8–13 Hz and low beta 13–20 Hz at CP3, C3, C4 and Cz "
    "with CAR (or the C3 Laplacian where its neighbours are usable), in blocks B–D. Avoid "
    "relying on 20–30 Hz and anything > 30 Hz unless the EMG-control analysis clears them.",
]

RECOMMENDATIONS = [
    "- Channels: exclude C5 globally; exclude C3 in trial_1 (bad) and treat C3 in trial_2–4 "
    "as unusable (carries C5's signal; `recommended_by_recording_strict` in "
    "`config/channel_quality.yaml`); exclude FC3 in trial_3. Use FC4 with caution (largest "
    "EMG-like increase).",
    "- Remove short single-channel spikes (≥ 5 mV deviation from a 9-point median) before "
    "filtering, or mask them as invalid; otherwise one C3 spike rings through the causal filters"
    " for seconds.",
    "- Reference: CAR over usable channels consistently reveals ERD that the mastoid "
    "reference hides (common-mode high-frequency/EMG increase); prefer CAR (or Laplacian) "
    "for band-power/CSP features; keep native as a comparison as planned.",
    "- Band: prefer 8–20 Hz (or 8–13 + 13–20 filter bank) over 8–30 Hz as the primary "
    "hypothesis; include the 30–45 / 70–118 Hz EMG-only control model.",
    "- Labels: the sharp cue-evoked transient at ≈ 0.7–1.0 s after the planned cue and the ERD "
    "onset ≈ 0.8–0.9 s (block D) are both compatible with the a-priori lag 0.5 s + 1 s TRANS_IN"
    " skip; the transient extends to ≈ 2 s in B/D, so `mi_skip` 1.5–2 s is a sensible "
    "ablation. These observations were not used to change the labels.",
    "- Run the `use_baseline=False` ablation (baseline at the start creates a time-position "
    "confound).",
    "- Block A should be analysed and reported separately (artifact load, compromised C3, "
    "short trials); pooled models will be dominated by A's 9 recordings.",
    "- No MRCP-based model for the main comparison (no consistent MRCP visible); ICA not "
    "recommended in the pipeline.",
]


if __name__ == "__main__":
    main()
