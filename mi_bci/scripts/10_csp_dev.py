"""Subagent D: CSP family + alternative classifiers, DEV recordings only (Phase 4).

Every score comes from bci.evaluate (LORO / transfer / nested LORO / block permutation). The locked
test recordings are never touched (ev.assert_no_locked is called by every engine).

Run:  .venv/bin/python scripts/10_csp_dev.py          (writes results/D_*, figures/csp/, reports/csp_dev.md)
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from bci import evaluate as ev, epochs as E, io
from bci.models import build
from bci.models.csp import plot_patterns, CH_NAMES
from bci.models.bandpower import calibration_scale

T0 = time.time()
ROOT = ev.ROOT
FIG = ROOT / "figures" / "csp"
FIG.mkdir(parents=True, exist_ok=True)
STEP = 0.25
DEV = ev.dev_ids()
ev.assert_no_locked(DEV)
LOO_VIEWS = ["within_A", "within_D", "within_BC", "pooled"]
TR_VIEWS = ["S1_to_S2", "S2_to_S1", "object_to_noobject"]
ALL_VIEWS = LOO_VIEWS + TR_VIEWS
NON_A_VIEWS = ["within_D", "within_BC", "within_CD"]
A_REC = set(ev.view("within_A")["recordings"])
ALL8 = tuple(CH_NAMES)
REF = ("csp_slda", {"n_components": 4})
BASE_PREP = E.PrepConfig()
BASE_WIN = 2.0
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(f"[{time.time() - T0:6.0f}s] {s}", flush=True)


# ----------------------------------------------------------------------------- core runner
def view_ids(v):
    d = ev.view(v)
    return (d["recordings"], None) if d["type"] == "loro" else (d["train"], d["test"])


def score(oof):
    s = ev.summarize(oof)
    r = s["recording_level"]
    return {"auroc_mean": r["auroc_mean"], "auroc_sd": r["auroc_sd"],
            "bacc_mean": r["balanced_accuracy_mean"], "bacc_sd": r["balanced_accuracy_sd"],
            "trial_auroc": s["trial_level"]["auroc"], "window_auroc": s["pooled"]["auroc"],
            "n_win": int(len(oof)), "n_trials": int(s["trial_level"]["n"]),
            "by_block": {b: round(m["auroc"], 4) for b, m in s["by_block"].items()}}, s


def run_view(est, X, meta, v):
    a, b = view_ids(v)
    ids = list(a) + (list(b) if b else [])
    sel = meta["rec_id"].isin(ids).to_numpy()
    Xs, ms = X[sel], meta[sel].reset_index(drop=True)
    if len(ms) == 0 or ms["label"].nunique() < 2:
        return None
    if b is None:
        present = [r for r in a if r in set(ms["rec_id"])]
        oof = ev.loro_oof(est, Xs, ms, present)
    else:
        oof = ev.transfer_oof(est, Xs, ms, a, b)
    return oof


def run(exp, tag, name, kw, prep=BASE_PREP, win=BASE_WIN, lab=E.LabelConfig(), views=ALL_VIEWS,
        step=STEP, Xm=None, keep=False):
    X, meta = Xm if Xm is not None else ev.dataset(DEV, prep, win, step, lab)
    rows, oofs = [], {}
    for v in views:
        t = time.time()
        oof = run_view(build(name, **kw), X, meta, v)
        if oof is None:
            continue
        sc, _ = score(oof)
        rows.append({"exp": exp, "tag": tag, "model": name, "params": json.dumps(kw), "view": v,
                     "band": str(prep.bands or prep.band), "win": win, "ref": prep.reference,
                     "channels": ",".join(prep.channels), "causal": prep.causal,
                     "lag": lab.lag, "mi_skip": lab.mi_skip, "rest_skip": lab.rest_skip,
                     **sc, "fit_s": round(time.time() - t, 2)})
        if keep:
            oofs[v] = oof
    LOG.extend(rows)
    for r in rows:
        log(f"{exp:5s} {tag:28s} {r['view']:18s} AUROC {r['auroc_mean']:.3f}±{r['auroc_sd']:.3f} "
            f"bacc {r['bacc_mean']:.3f} trial {r['trial_auroc']:.3f}")
    return (rows, oofs) if keep else rows


def save_group(exp_id, rows, config, best_key="auroc_mean"):
    df = pd.DataFrame(rows)
    if df.empty:
        return
    top = df.sort_values(best_key, ascending=False).iloc[0].to_dict()
    ev.save_result(exp_id, config, {"best_row": top}, extra={"table": df},
                   runtime_s=time.time() - T0)


# ----------------------------------------------------------------------------- a. CSP variants
log("a. CSP / sLDA / rCSP")
A_ROWS = []
A_ROWS += run("a", "logvar_slda (baseline)", "logvar_slda", {})
for nc in (2, 4, 6):
    A_ROWS += run("a", f"csp_lda nc={nc}", "csp_lda", {"n_components": nc})
    A_ROWS += run("a", f"csp_slda nc={nc}", "csp_slda", {"n_components": nc})
for cov in ("lwf", "oas"):
    A_ROWS += run("a", f"rcsp {cov} nc=4", "rcsp_slda", {"n_components": 4, "cov": cov})
for tk in (0.01, 0.1, 0.5):
    A_ROWS += run("a", f"rcsp tikhonov={tk} nc=4", "rcsp_slda",
                  {"n_components": 4, "cov": "scm", "tikhonov": tk})
for rg in (0.1, 0.5):
    A_ROWS += run("a", f"rcsp shrink={rg} nc=4", "rcsp_slda",
                  {"n_components": 4, "cov": "scm", "reg": rg})
save_group("D_a_csp_variants", A_ROWS, {"prep": BASE_PREP, "win": BASE_WIN, "step": STEP})

# ----------------------------------------------------------------------------- b. bands / FBCSP
log("b. bands / FBCSP")
B_ROWS = []
BANDS = {"8-13": (8, 13), "13-20": (13, 20), "20-30": (20, 30), "8-30": (8, 30), "1-40": (1, 40)}
for k, bd in BANDS.items():
    B_ROWS += run("b", f"csp_slda band {k}", *REF, prep=replace(BASE_PREP, band=bd))
FB9 = tuple((f, f + 4) for f in range(4, 40, 4))
FB3 = ((8, 13), (13, 20), (20, 30))
for nm, fb, step in (("FBCSP 9x4Hz", FB9, 0.5), ("FBCSP 3 physio", FB3, STEP)):
    prep = replace(BASE_PREP, bands=fb)
    for kk in (4, 8):
        B_ROWS += run("b", f"{nm} k={kk}", "fbcsp_slda",
                      {"n_bands": len(fb), "n_components": 4, "k": kk}, prep=prep, step=step)
save_group("D_b_bands_fbcsp", B_ROWS, {"bands": BANDS, "fb9": FB9, "fb3": FB3,
                                       "note": "FBCSP-9 uses step 0.5 s (memory)"})

# ----------------------------------------------------------------------------- c. windows
log("c. windows")
C_ROWS = []
for w in (0.5, 1.0, 1.5, 2.0, 3.0):
    C_ROWS += run("c", f"csp_slda win {w}", *REF, win=w)
C_ROWS += run("c", "csp_slda win 4.0", *REF, win=4.0, views=NON_A_VIEWS)
save_group("D_c_windows", C_ROWS, {"model": REF})

# ----------------------------------------------------------------------------- d. channels / ref
log("d. channels / reference")
D_ROWS = []
CHSETS = {"all8": ALL8,
          "-FC3": tuple(c for c in ALL8 if c != "FC3"),
          "-C5": tuple(c for c in ALL8 if c != "C5"),
          "-C5-FC3": tuple(c for c in ALL8 if c not in ("C5", "FC3")),
          "left{FC3,CP3,C3,C5,Cz}": ("FC3", "CP3", "Cz", "C5", "C3"),
          "left-C5{FC3,CP3,C3,Cz}": ("FC3", "CP3", "Cz", "C3")}
qc_path = ROOT / "config" / "channel_quality.yaml"
QC_NOTE = "config/channel_quality.yaml not present at run time; fixed subsets used."
if qc_path.exists():
    try:
        import yaml
        q = yaml.safe_load(qc_path.read_text())
        bad = None
        for key in ("global_bad", "bad_channels", "exclude", "bad"):
            if isinstance(q, dict) and isinstance(q.get(key), list):
                bad = q[key]; break
        if bad:
            CHSETS["QC-good"] = tuple(c for c in ALL8 if c not in bad)
            QC_NOTE = f"config/channel_quality.yaml global bad = {bad}"
        else:
            QC_NOTE = "config/channel_quality.yaml present but no global bad-channel list parsed."
    except Exception as e:                                   # pragma: no cover
        QC_NOTE = f"channel_quality.yaml unreadable: {e}"
for nm, chs in CHSETS.items():
    nc = min(4, len(chs) - 1 - (len(chs) - 1) % 2) or 2
    D_ROWS += run("d", f"ch {nm} ref none", "csp_slda", {"n_components": nc},
                  prep=replace(BASE_PREP, channels=chs))
for nm in ("all8", "-C5", "-C5-FC3"):
    for refk in ("car", "lap_c3"):
        D_ROWS += run("d", f"ch {nm} ref {refk}", *REF,
                      prep=replace(BASE_PREP, channels=CHSETS[nm], reference=refk))
save_group("D_d_channels_reference", D_ROWS, {"chsets": CHSETS, "qc": QC_NOTE})

# ----------------------------------------------------------------------------- e. bandpower/PSD/MRCP
log("e. bandpower / PSD / MRCP")
E_ROWS = []
FB5 = ((4, 8), (8, 13), (13, 20), (20, 30), (30, 40))
p3 = replace(BASE_PREP, bands=FB3)
p5 = replace(BASE_PREP, bands=FB5)
for mdl in ("bp_slda", "bp_lr"):
    E_ROWS += run("e", f"{mdl} abs FB mu/beta", mdl, {"n_bands": 3}, prep=p3)
    E_ROWS += run("e", f"{mdl} abs FB theta-40", mdl, {"n_bands": 5}, prep=p5)
    E_ROWS += run("e", f"{mdl} rel FB theta-40", mdl, {"n_bands": 5, "relative": True}, prep=p5)
pbb = replace(BASE_PREP, band=(1, 45))
WB = ((4, 8), (8, 13), (13, 20), (20, 30))
E_ROWS += run("e", "bp_slda Welch abs", "bp_slda", {"method": "welch", "bands": WB}, prep=pbb)
E_ROWS += run("e", "bp_slda Welch rel(4-40)", "bp_slda",
              {"method": "welch", "bands": WB, "relative": True}, prep=pbb)
E_ROWS += run("e", "psd_svm 1Hz", "psd_svm", {"nperseg": 250, "clf": "svm"}, prep=pbb)
E_ROWS += run("e", "psd_lr 2Hz", "psd_svm", {"nperseg": 125, "clf": "lr"}, prep=pbb)

# baseline-normalised log power (label-free per-recording calibration scaling; see bandpower.py)
CAL = (5.0, 35.0)
X3, m3 = ev.dataset(DEV, p3, BASE_WIN, STEP)
keep = ((m3["t_end"] - BASE_WIN) >= CAL[1]).to_numpy()
sig = {r: E.preprocessed(io.load_recording(r), p3)[0] for r in DEV}
Xk, mk = X3[keep], m3[keep].reset_index(drop=True)
Xn = calibration_scale(Xk, mk, sig, CAL)
E_ROWS += run("e", "bp_slda abs (post-cal subset)", "bp_slda", {"n_bands": 3}, prep=p3, Xm=(Xk, mk))
E_ROWS += run("e", "bp_slda baseline-norm", "bp_slda", {"n_bands": 3}, prep=p3, Xm=(Xn, mk))
E_ROWS += run("e", "csp_slda 8-30 abs (post-cal)", *REF, Xm=(lambda X, m: (X[((m["t_end"] - BASE_WIN) >= CAL[1]).to_numpy()], m[((m["t_end"] - BASE_WIN) >= CAL[1]).to_numpy()].reset_index(drop=True)))(*ev.dataset(DEV, BASE_PREP, BASE_WIN, STEP)))
del X3, sig, Xk, Xn

# MRCP
pm = E.PrepConfig(band=(0.3, 3.0), highpass_hz=None)
MV = ["within_D", "within_CD", "within_BC", "within_A", "pooled", "S1_to_S2"]
for w, bl in ((2.0, "first"), (2.0, "none"), (3.0, "first")):
    vv = MV if w <= 3 else NON_A_VIEWS
    E_ROWS += run("e", f"mrcp_slda win{w} base={bl}", "mrcp_slda", {"baseline": bl},
                  prep=pm, win=w, views=vv)
save_group("D_e_bandpower_psd_mrcp", E_ROWS, {"fb3": FB3, "fb5": FB5, "cal_span": CAL,
                                              "mrcp_prep": pm})

# ----------------------------------------------------------------------------- f. EMG control
log("f. EMG control")
F_ROWS = []
FV = ["within_A", "within_BC", "within_D", "within_CD", "pooled", "object_to_noobject"]
F_ROWS += run("f", "csp_slda 8-30 (ref)", *REF, views=FV)
F_ROWS += run("f", "csp_slda 30-45", *REF, prep=replace(BASE_PREP, band=(30, 45)), views=FV)
F_ROWS += run("f", "bp_slda 30-45", "bp_slda", {"n_bands": 1},
              prep=replace(BASE_PREP, band=(30, 45)), views=FV)
HB = ((45, 55), (65, 100))
ph = replace(BASE_PREP, bands=HB)
F_ROWS += run("f", "bp_slda 45-100 (no 55-65)", "bp_slda", {"n_bands": 2}, prep=ph, views=FV)
F_ROWS += run("f", "fbcsp 45-100 (no 55-65)", "fbcsp_slda", {"n_bands": 2, "n_components": 4,
                                                              "k": 4}, prep=ph, views=FV)
F_ROWS += run("f", "bp_slda mu/beta (ref)", "bp_slda", {"n_bands": 3}, prep=p3, views=FV)
save_group("D_f_emg_control", F_ROWS, {"high_bands": HB})

# ----------------------------------------------------------------------------- D-best prep choice
ALLR = pd.DataFrame(LOG)


def choose_prep(v):
    """Greedy, factor-wise dev-informed choice (band, window, channels/ref) for view v using
    the csp_slda nc=4 sweeps; a non-default value is accepted only if it beats the default by
    >= 0.01 recording-level AUROC. Mildly optimistic by construction (reported as such)."""
    d = ALLR[(ALLR["view"] == v) & (ALLR["model"] == "csp_slda")]
    base = d[(d["exp"] == "a") & (d["tag"] == "csp_slda nc=4")]["auroc_mean"].iloc[0]
    prep, win, why = BASE_PREP, BASE_WIN, []
    db = d[(d["exp"] == "b")]
    if len(db):
        r = db.loc[db["auroc_mean"].idxmax()]
        if r["auroc_mean"] >= base + 0.01:
            prep = replace(prep, band=BANDS[r["tag"].split()[-1]]); why.append(r["tag"])
    dc = d[(d["exp"] == "c") & (d["win"] <= (3.0 if v not in NON_A_VIEWS else 4.0))]
    if len(dc):
        r = dc.loc[dc["auroc_mean"].idxmax()]
        if r["auroc_mean"] >= base + 0.01:
            win = float(r["win"]); why.append(r["tag"])
    dd = d[d["exp"] == "d"]
    if len(dd):
        r = dd.loc[dd["auroc_mean"].idxmax()]
        if r["auroc_mean"] >= base + 0.01:
            prep = replace(prep, channels=tuple(r["channels"].split(",")), reference=r["ref"])
            why.append(r["tag"])
    return prep, win, base, why


DBEST_PREP = {v: choose_prep(v) for v in ALL_VIEWS}
for v, (p, w, b, why) in DBEST_PREP.items():
    log(f"D-best prep {v}: band={p.band} win={w} ch={len(p.channels)} ref={p.reference} via {why}")

# ----------------------------------------------------------------------------- g/h. labels
log("g. transitions, h. lag")
G_ROWS, H_ROWS = [], []
for v in ("within_D", "within_A"):
    p, w, _, _ = DBEST_PREP[v]
    w = min(w, 2.0) if v == "within_A" else w          # keep >= 2 s state fit at mi_skip=2 in A
    for ms in (0.0, 0.5, 1.0, 2.0):
        for rs in (1.0, 2.0, 3.0):
            G_ROWS += run("g", f"mi_skip={ms} rest_skip={rs}", *REF, prep=p, win=w,
                          lab=E.LabelConfig(mi_skip=ms, rest_skip=rs), views=[v])
    for lag in (-1.0, 0.0, 0.5, 1.0, 2.0, 3.0):
        H_ROWS += run("h", f"lag={lag}", *REF, prep=p, win=w, lab=E.LabelConfig(lag=lag),
                      views=[v])
save_group("D_g_transitions", G_ROWS, {"model": REF})
save_group("D_h_label_lag", H_ROWS, {"model": REF, "note": "report only; lag never selected"})

# ----------------------------------------------------------------------------- i. nested D-best
log("i. nested LORO D-best")
GRID = {"n_components": [2, 4, 6], "tikhonov": [0.0, 0.1, 0.5]}


def nested_view(v, prep, win):
    X, meta = ev.dataset(DEV, prep, win, STEP)
    a, b = view_ids(v)
    if b is None:
        ids = [r for r in a if r in set(meta["rec_id"])]
        sel = meta["rec_id"].isin(ids).to_numpy()
        Xs, ms = X[sel], meta[sel].reset_index(drop=True)
        oof, chosen = ev.nested_loro_oof("rcsp_slda", {**GRID, "cov": ["scm"]}, Xs, ms, ids)
    else:
        sel = meta["rec_id"].isin(list(a) + list(b)).to_numpy()
        Xs, ms = X[sel], meta[sel].reset_index(drop=True)
        if len(a) >= 2:
            params, _ = ev.inner_select("rcsp_slda", {**GRID, "cov": ["scm"]}, Xs, ms, list(a))
        else:
            params = {"n_components": 4, "tikhonov": 0.0, "cov": "scm"}
        oof = ev.transfer_oof(build("rcsp_slda", **params), Xs, ms, a, b)
        chosen = pd.DataFrame([{"test": "transfer", **params}])
    return v, oof, chosen


res = Parallel(n_jobs=min(7, os.cpu_count() or 1))(
    delayed(nested_view)(v, DBEST_PREP[v][0], DBEST_PREP[v][1]) for v in ALL_VIEWS)
I_ROWS, CHOSEN = [], {}
for v, oof, chosen in res:
    sc, full = score(oof)
    p, w, base, why = DBEST_PREP[v]
    modal = chosen.drop(columns="test").astype(str).value_counts().index[0]
    CHOSEN[v] = dict(zip([c for c in chosen.columns if c != "test"], modal))
    row = {"exp": "i", "tag": "nested rcsp_slda", "model": "rcsp_slda", "view": v,
           "band": str(p.band), "win": w, "ref": p.reference, "channels": ",".join(p.channels),
           "prep_choice": "; ".join(why) or "default", "chosen": chosen.to_dict("records"),
           "params": json.dumps(CHOSEN[v]), **sc}
    I_ROWS.append(row)
    ev.save_result(f"D_i_nested_{v}", {"model": "rcsp_slda", "grid": GRID, "prep": p, "win": w,
                                        "step": STEP, "prep_choice": why},
                   full, oof=oof, extra={"chosen": chosen}, runtime_s=time.time() - T0)
    log(f"nested {v:18s} AUROC {sc['auroc_mean']:.3f}±{sc['auroc_sd']:.3f} bacc "
        f"{sc['bacc_mean']:.3f} trial {sc['trial_auroc']:.3f} chosen {CHOSEN[v]}")
LOG.extend(I_ROWS)


def _params(v):
    c = CHOSEN[v]
    return {"n_components": int(c["n_components"]), "tikhonov": float(c["tikhonov"]),
            "cov": c.get("cov", "scm")}


# zero-phase vs causal (report only)
Z_ROWS = []
for v in ("within_D", "within_A", "pooled"):
    p, w, _, _ = DBEST_PREP[v]
    for causal in (True, False):
        Z_ROWS += run("z", f"{'causal' if causal else 'zero-phase'}", "rcsp_slda", _params(v),
                      prep=replace(p, causal=causal), win=w, views=[v])
save_group("D_z_causal_vs_zerophase", Z_ROWS, {"note": "zero-phase is non-deployable"})

# ----------------------------------------------------------------------------- j. permutations
log("j. block permutation tests")
N_PERM = 200
PSTEP = 0.5


def _one_perm(seed, est, X, meta, ids):
    yp = ev.block_permuted_labels(meta, np.random.default_rng(seed))
    return ev.summarize(ev.loro_oof(est, X, meta, ids, y=yp))["recording_level"]["auroc_mean"]


PERM = {}
for v in ("within_D", "pooled"):
    p, w, _, _ = DBEST_PREP[v]
    X, meta = ev.dataset(DEV, p, w, PSTEP)
    ids = [r for r in ev.view(v)["recordings"] if r in set(meta["rec_id"])]
    sel = meta["rec_id"].isin(ids).to_numpy()
    Xs, ms = X[sel], meta[sel].reset_index(drop=True)
    est = build("rcsp_slda", **_params(v))
    obs = ev.summarize(ev.loro_oof(est, Xs, ms, ids))["recording_level"]["auroc_mean"]
    null = np.array(Parallel(n_jobs=8)(delayed(_one_perm)(ev.SEED + i, est, Xs, ms, ids)
                                       for i in range(N_PERM)))
    pval = (1 + np.sum(null >= obs)) / (1 + N_PERM)
    PERM[v] = {"observed": float(obs), "null_mean": float(null.mean()),
               "null_95": float(np.quantile(null, 0.95)), "p": float(pval), "n_perm": N_PERM,
               "step": PSTEP, "params": _params(v)}
    ev.save_result(f"D_j_perm_{v}", {"model": "rcsp_slda", "params": _params(v), "prep": p,
                                     "win": w, "step": PSTEP},
                   {"permutation": PERM[v]}, extra={"null": null}, runtime_s=time.time() - T0)
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    ax.hist(null, bins=25, color="#9c9c9c")
    ax.axvline(obs, color="#257de0", lw=2)
    ax.set_xlabel("recording-level AUROC (block-permuted labels)")
    ax.set_ylabel("count")
    ax.set_title(f"{v}: observed {obs:.3f}, p = {pval:.4f}", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / f"perm_{v}.png", dpi=130); plt.close(fig)
    log(f"perm {v}: {PERM[v]}")

# ----------------------------------------------------------------------------- k. patterns
log("k. CSP patterns")
PAT = {}
for blk, v in (("D", "within_D"), ("A", "within_A")):
    p, w, _, _ = DBEST_PREP[v]
    ids = ev.view(v)["recordings"]
    X, meta = ev.dataset(DEV, p, w, STEP)
    sel = meta["rec_id"].isin(ids).to_numpy()
    prm = {**_params(v), "n_components": 6}
    m = build("rcsp_slda", **prm).fit(X[sel], meta["label"].to_numpy()[sel])
    csp = m.steps[0][1]
    pats = csp.patterns_
    names = list(p.channels)
    titles = [("MI>rest" if lam > 0.5 else "rest>MI") for lam in csp.eigenvalues_]
    plot_patterns(pats, names, titles=titles, eigenvalues=csp.eigenvalues_,
                  path=FIG / f"patterns_block{blk}.png",
                  suptitle=f"CSP activation patterns (Haufe 2014), block {blk} dev, "
                           f"band {p.band}, win {w}s, tikhonov {prm['tikhonov']}")
    plot_patterns(csp.filters_, names, titles=[f"filter {i}" for i in range(len(pats))],
                  path=FIG / f"filters_block{blk}.png",
                  suptitle=f"CSP spatial filters W (not interpretable as sources), block {blk}")
    share = []
    for a, lam in zip(pats, csp.eigenvalues_):
        e = a ** 2 / np.sum(a ** 2)
        share.append({"lambda": round(float(lam), 3),
                      "peak": names[int(np.argmax(np.abs(a)))],
                      **{n: round(float(x), 3) for n, x in zip(names, e)}})
    PAT[blk] = share
    # same for all 8 channels (to see whether C5/FC3 dominate when they are allowed in)
    if tuple(p.channels) != ALL8:
        p8 = replace(p, channels=ALL8, reference="none")
        X8, m8 = ev.dataset(DEV, p8, w, STEP)
        s8 = m8["rec_id"].isin(ids).to_numpy()
        c8 = build("rcsp_slda", **prm).fit(X8[s8], m8["label"].to_numpy()[s8]).steps[0][1]
        plot_patterns(c8.patterns_, ALL8, titles=[("MI>rest" if l > 0.5 else "rest>MI")
                                                  for l in c8.eigenvalues_],
                      eigenvalues=c8.eigenvalues_, path=FIG / f"patterns_block{blk}_all8.png",
                      suptitle=f"CSP patterns, all 8 channels, block {blk}")
        PAT[blk + "_all8"] = [{"lambda": round(float(l), 3),
                               "peak": ALL8[int(np.argmax(np.abs(a)))],
                               **{n: round(float(x), 3) for n, x in
                                  zip(ALL8, a ** 2 / np.sum(a ** 2))}}
                              for a, l in zip(c8.patterns_, c8.eigenvalues_)]
ev.save_result("D_k_patterns", {"note": "patterns of D-best on all dev D / all dev A"},
               {"patterns_energy_share": PAT}, runtime_s=time.time() - T0)

# ----------------------------------------------------------------------------- figures
ALLR = pd.DataFrame(LOG)
ALLR.drop(columns=[c for c in ("chosen",) if c in ALLR]).to_csv(
    ROOT / "results" / "D_all_rows.csv", index=False)
C1, C2 = "#257de0", "#f47230"


def line_fig(df, x, path, xlabel, title):
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for v, col in (("within_D", C1), ("within_A", C2)):
        d = df[df["view"] == v].sort_values(x)
        if len(d):
            ax.errorbar(d[x], d["auroc_mean"], yerr=d["auroc_sd"], color=col, lw=2, marker="o",
                        ms=5, capsize=3, label=v)
    ax.axhline(0.5, color="0.6", lw=1, ls=":")
    ax.set_xlabel(xlabel); ax.set_ylabel("rec-level AUROC (mean ± SD)")
    ax.set_title(title, fontsize=9); ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


line_fig(pd.DataFrame(H_ROWS), "lag", FIG / "label_lag.png", "label lag (s)",
         "Label-lag sensitivity (csp_slda nc=4; report only)")
line_fig(pd.DataFrame(C_ROWS), "win", FIG / "window_length.png", "window length (s)",
         "Window length (csp_slda nc=4, 8-30 Hz)")
gd = pd.DataFrame(G_ROWS)
fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
for ax, v in zip(axes, ("within_D", "within_A")):
    for rs, col in zip((1.0, 2.0, 3.0), (C1, C2, "#00b894")):
        d = gd[(gd["view"] == v) & (gd["rest_skip"] == rs)].sort_values("mi_skip")
        ax.plot(d["mi_skip"], d["auroc_mean"], marker="o", color=col, lw=2, label=f"rest_skip={rs}")
    ax.set_title(v, fontsize=9); ax.set_xlabel("mi_skip (s)")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("rec-level AUROC"); axes[1].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "transitions.png", dpi=130); plt.close(fig)

# ----------------------------------------------------------------------------- report
RUNTIME = time.time() - T0
(ROOT / "results" / "D_summary.json").write_text(json.dumps(
    {"dbest_prep": {v: {"band": p.band, "win": w, "channels": p.channels, "ref": p.reference,
                        "why": why, "base_auroc": b} for v, (p, w, b, why) in DBEST_PREP.items()},
     "chosen": CHOSEN, "perm": PERM, "patterns": PAT, "qc": QC_NOTE, "runtime_s": RUNTIME},
    indent=2, default=str))
log(f"done in {RUNTIME:.0f}s")
