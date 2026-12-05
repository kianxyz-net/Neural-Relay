"""Subagent C: Riemannian-geometry DEV experiments (targeted, not exhaustive).

DEV recordings only (evaluate.dev_ids()/view()); the locked test set is never touched (the
harness raises if it were). All scores come from evaluate's engines (loro_oof, transfer_oof,
nested_loro_oof, permutation_test) and are saved with evaluate.save_result (exp_id prefix "C_").

Stages (selection per view; a later stage builds on the earlier choice; a non-default option is
adopted only if it beats the current choice by > MARGIN recording-level AUROC, to limit
selection noise):
  cond  covariance condition numbers (estimator x reference x channel subset)
  a     covariance estimator scm/lwf/oas (ts_lr, 8-30 Hz, 2 s)
  b     classifier ts_lr / ts_slda / ts_svm / mdm
  c     band 8-13 / 13-20 / 20-30 / 8-30 and filter bank (fb_ts_lr)
  d     window 0.5-3 s (+4 s for within_D / within_CD)
  e     channel subset, then reference none / car / lap_c3
  f     cross-session transfer with/without re-centering (RA) / Euclidean alignment (EA)
  g     nested LORO (inner LORO selects C and the estimator) = honest estimate
  h     block permutation tests
  i     physiology: class-conditional mean covariances in block D (and A for contrast)
  j     causal vs zero-phase (report-only)

Run: .venv/bin/python scripts/10_riemann_dev.py   [--quick]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from bci import epochs as E, evaluate as ev, preprocess as Pp
from bci.models import build, riemann as R

ROOT = ev.ROOT
FIG = ROOT / "figures" / "riemann"
REPORT = ROOT / "reports" / "riemann_dev.md"
CH = list(E.PrepConfig().channels)
VIEWS = ["within_A", "within_D", "pooled"]
TRANSFER = ["S1_to_S2", "S2_to_S1", "object_to_noobject"]
FB = ((8.0, 13.0), (13.0, 20.0), (20.0, 30.0))
STEP = 0.25            # screening step (matches the orchestrator baseline)
STEP_NESTED = 0.5      # nested / permutation step (compute); equivalence checked in stage g
CALIB_S = 10.0         # calibration rest [5, 15] s: the longest period inside BASELINE in all recs
MARGIN = 0.01
N_JOBS = 8
C_GRID = [0.01, 0.1, 1.0, 10.0]


# ----------------------------------------------------------------------------- job runner
def _ids(view):
    v = ev.view(view)
    return v["recordings"] if v["type"] == "loro" else v["train"] + v["test"]


def _row(label, view, s, n_win, extra=None):
    rl, tl, po = s["recording_level"], s["trial_level"], s["pooled"]
    return {"label": label, "view": view,
            "auroc": rl["auroc_mean"], "auroc_sd": rl["auroc_sd"],
            "bacc": rl["balanced_accuracy_mean"], "bacc_sd": rl["balanced_accuracy_sd"],
            "trial_auroc": tl["auroc"], "trial_n": tl["n"], "pooled_auroc": po["auroc"],
            "pooled_bacc": po["balanced_accuracy"], "n_rec": len(s["per_recording"]),
            "n_win": n_win, **(extra or {})}


def _prep(cfg):
    kw = dict(band=cfg.get("band", (8.0, 30.0)), reference=cfg.get("ref", "none"),
              channels=tuple(cfg.get("channels", CH)), causal=cfg.get("causal", True))
    if cfg.get("fb"):
        kw["bands"] = FB
    return E.PrepConfig(**kw)


def _data(cfg, view, step):
    """Windows for ``view`` (+ optional calibration alignment side channel)."""
    prep = _prep(cfg)
    ids = _ids(view)
    X, meta = ev.dataset(ids, prep, cfg.get("win", 2.0), step)
    name, params = cfg["model"], dict(cfg.get("params", {}))
    if cfg.get("fb"):
        params["n_bands"] = len(FB)
    if cfg.get("exclude_calib"):
        # identical scoring set for every arm of the alignment comparison: no window that
        # overlaps the calibration period is used for training or scoring
        keep = (meta["t_end"] - cfg.get("win", 2.0)) >= Pp.WARMUP_S + CALIB_S - 1e-9
        X, meta = X[keep.to_numpy()], meta[keep].reset_index(drop=True)
    if cfg.get("align"):
        refs, index, _ = R.calibration_refs(ids, prep, cfg.get("win", 2.0), CALIB_S,
                                            cfg["align"], params.get("estimator", "lwf"),
                                            n_bands=prep.n_bands)
        X = R.attach_rec_index(X, meta, index)
        name = "ts_lr_recenter"
        params["refs"] = refs
    return X, meta, name, params


def run_job(job):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        return _run_job(job)


def _run_job(job):
    t0 = time.time()
    cfg, view, kind = job["cfg"], job["view"], job.get("kind", "eval")
    step = job.get("step", STEP)
    X, meta, name, params = _data(cfg, view, step)
    v = ev.view(view)
    info = {"stage": job["stage"]}
    if kind == "eval":
        est = build(name, **params)
        if v["type"] == "loro":
            oof = ev.loro_oof(est, X, meta, v["recordings"])
        else:
            oof = ev.transfer_oof(est, X, meta, v["train"], v["test"])
    elif kind == "nested":
        grid = {k: list(g) for k, g in job["grid"].items()}
        for k, val in params.items():
            if k not in grid:
                grid[k] = [val]
        oof, chosen = ev.nested_loro_oof(name, grid, X, meta, v["recordings"])
        ch = chosen.drop(columns=[c for c in ("refs",) if c in chosen])
        info["chosen"] = ch.to_dict(orient="records")
    elif kind == "perm":
        est = build(name, **params)
        res = ev.permutation_test(est, X, meta, v["recordings"], n_perm=job["n_perm"],
                                  seed=job["seed"], observed=job["observed"])
        # chunks are merged via the exceedance count k = p (1 + n) - 1
        res["k"] = int(round(res["p"] * (1 + res["n_perm"]) - 1))
        return {"res": res, "runtime": time.time() - t0}
    else:
        raise ValueError(kind)
    s = ev.summarize(oof)
    rt = time.time() - t0
    conf = {k: (val if k != "params" else {a: b for a, b in val.items() if a != "refs"})
            for k, val in cfg.items()}
    conf.update(view=view, step=step, model=name, calib_s=CALIB_S if cfg.get("align") else None)
    ev.save_result(job["exp_id"], conf, s, oof if job.get("save_oof") else None,
                   extra=info, runtime_s=rt)
    row = _row(job["label"], view, s, len(meta), {"stage": job["stage"], "runtime_s": rt})
    if "chosen" in info:
        row["chosen"] = info["chosen"]
    row["per_rec"] = s["per_recording"][["rec_id", "auroc", "balanced_accuracy"]] \
        .to_dict(orient="records")
    return row


def run_all(jobs):
    t = time.time()
    out = Parallel(n_jobs=N_JOBS, backend="loky")(delayed(run_job)(j) for j in jobs)
    print(f"  {len(jobs)} jobs in {time.time() - t:.0f}s", flush=True)
    for r in out:
        if "label" in r:
            print(f"  {r['stage']:>2} {r['view']:<20} {r['label']:<34} "
                  f"AUROC {r['auroc']:.3f}±{r['auroc_sd']:.3f}  BA {r['bacc']:.3f}  "
                  f"trial {r['trial_auroc']:.3f}", flush=True)
    return out


def _slug(s):
    return "".join(c if c.isalnum() else "_" for c in str(s)).strip("_")


def mkjob(stage, view, label, cfg, **kw):
    return {"stage": stage, "view": view, "label": label, "cfg": cfg,
            "exp_id": f"C_{stage}_{view}_{_slug(label)}", **kw}


def pick(rows, view, current_label):
    """Best label for view; keep current unless beaten by > MARGIN."""
    rs = [r for r in rows if r["view"] == view]
    best = max(rs, key=lambda r: r["auroc"])
    cur = next((r for r in rs if r["label"] == current_label), None)
    if cur is not None and best["auroc"] - cur["auroc"] <= MARGIN:
        return cur["label"]
    return best["label"]


# ----------------------------------------------------------------------------- condition nos.
def condition_table():
    ids = ev.dev_ids()
    rows = []
    for ref in ["none", "car", "lap_c3"]:
        for chs in [CH, [c for c in CH if c != "C5"]]:
            prep = E.PrepConfig(reference=ref, channels=tuple(chs))
            X, _ = ev.dataset(ids, prep, 2.0, 1.0)
            for est, reg in [("scm", 0.0), ("scm", R.DEFAULT_REG), ("lwf", 0.0),
                             ("lwf", R.DEFAULT_REG), ("oas", R.DEFAULT_REG)]:
                c = R.condition_numbers(R.cov_batch(X, est, reg))
                rows.append({"reference": ref, "channels": "all8" if len(chs) == 8 else "-C5",
                             "estimator": est, "reg": reg, "cond_median": float(np.median(c)),
                             "cond_p99": float(np.quantile(c, 0.99)),
                             "cond_max": float(c.max())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- physiology
def physiology(cfg_by_view):
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    out = {}
    colors = ["#257de0", "#f47230", "#00b894"]
    for view in ["within_D", "within_A"]:
        ids = ev.view(view)["recordings"]
        prep = E.PrepConfig(bands=FB)            # all 8 channels, no re-reference: see bad chans
        X, meta = ev.dataset(ids, prep, 2.0, STEP)
        y = meta["label"].to_numpy()
        C = R.cov_bands(X, len(FB), "lwf", cache=False)
        res = {}
        for b, band in enumerate(FB):
            m1 = R.fast_mean_riemann(C[y == 1, b]); m0 = R.fast_mean_riemann(C[y == 0, b])
            d = 10 * np.log10(np.diag(m1) / np.diag(m0))       # dB, MI - rest
            per = []
            for r in ids:
                k = (meta["rec_id"] == r).to_numpy()
                per.append(10 * np.log10(np.diag(R.fast_mean_riemann(C[k & (y == 1), b])) /
                                         np.diag(R.fast_mean_riemann(C[k & (y == 0), b]))))
            res[f"{band[0]:g}-{band[1]:g}"] = {"pooled_db": d.tolist(),
                                              "per_rec_db": np.array(per).tolist()}
        out[view] = res
        fig, ax = plt.subplots(figsize=(8.5, 3.6))
        w = 0.26
        xs = np.arange(len(CH))
        for b, (bn, rr) in enumerate(res.items()):
            ax.bar(xs + (b - 1) * w, rr["pooled_db"], w * 0.92, color=colors[b], label=f"{bn} Hz")
            per = np.array(rr["per_rec_db"])
            ax.scatter(np.repeat(xs + (b - 1) * w, len(per)), per.T.ravel(), s=9,
                       color="#191919", alpha=0.45, zorder=3, linewidths=0)
        ax.axhline(0, color="#666666", lw=0.8)
        ax.set_xticks(xs, CH)
        ax.set_ylabel("log-variance MI − rest (dB)")
        ax.set_title(f"{view}: class-conditional Riemannian-mean covariance, per-channel power "
                     f"(dots = recordings; negative = ERD)", fontsize=9)
        ax.legend(frameon=False, fontsize=8, ncol=3)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
        fig.tight_layout()
        fig.savefig(FIG / f"logvar_diff_{view}.png", dpi=130)
        plt.close(fig)
    # C-best preprocessing for D (its band / channels / reference), class-conditional means
    cfg = cfg_by_view["within_D"]
    ids = ev.view("within_D")["recordings"]
    prep = _prep(cfg)
    X, meta = ev.dataset(ids, prep, cfg.get("win", 2.0), STEP)
    y = meta["label"].to_numpy()
    C = R.cov_bands(X, prep.n_bands, "lwf", cache=False)
    out["within_D_cbest"] = {"channels": list(prep.channels), "reference": prep.reference,
                             "bands": [list(b) for b in prep.band_list()],
                             "db": [(10 * np.log10(np.diag(R.fast_mean_riemann(C[y == 1, b])) /
                                                   np.diag(R.fast_mean_riemann(C[y == 0, b]))))
                                    .tolist() for b in range(prep.n_bands)]}
    return out


def window_figure(rows):
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    colors = {"within_A": "#257de0", "within_D": "#f47230", "pooled": "#00b894",
              "within_CD": "#6a4ce2"}
    for v, c in colors.items():
        rs = sorted([r for r in rows if r["view"] == v], key=lambda r: r["win"])
        if not rs:
            continue
        x = [r["win"] for r in rs]; m = np.array([r["auroc"] for r in rs])
        sd = np.array([r["auroc_sd"] for r in rs])
        ax.plot(x, m, "-o", color=c, lw=2, ms=5, label=v)
        ax.fill_between(x, m - sd, m + sd, color=c, alpha=0.12, lw=0)
    ax.axhline(0.5, color="#666666", lw=0.8, ls=":")
    ax.set_xlabel("window length (s)"); ax.set_ylabel("recording-level AUROC (mean ± SD)")
    ax.legend(frameon=False, fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "window_length.png", dpi=130); plt.close(fig)


# ----------------------------------------------------------------------------- report tables
def df_md(df):
    def f(x):
        return f"{x:.3g}" if isinstance(x, float) else str(x)
    h = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return h + "".join("| " + " | ".join(f(x) for x in r) + " |\n"
                       for r in df.itertuples(index=False))


def md_table(rows, cols=("label", "view")):
    h = "| " + " | ".join(cols) + " | AUROC rec (mean ± SD) | BA rec (mean ± SD) | trial AUROC " \
        "(n trials) | window AUROC (pooled) | n rec | n win |\n"
    h += "|" + "---|" * (len(cols) + 6) + "\n"
    for r in rows:
        h += "| " + " | ".join(str(r[c]) for c in cols) + \
            f" | {r['auroc']:.3f} ± {r['auroc_sd']:.3f} | {r['bacc']:.3f} ± {r['bacc_sd']:.3f}" \
            f" | {r['trial_auroc']:.3f} ({r['trial_n']}) | {r['pooled_auroc']:.3f} | " \
            f"{r['n_rec']} | {r['n_win']} |\n"
    return h


def write_report(sections: dict, append: bool = False):
    auto = "\n".join(f"### {k}\n\n{v}\n" for k, v in sections.items())
    begin, end = "<!-- AUTO:BEGIN -->", "<!-- AUTO:END -->"
    if append:
        begin, end = "<!-- AUTO2:BEGIN -->", "<!-- AUTO2:END -->"
    txt = REPORT.read_text() if REPORT.exists() else f"# Riemannian DEV report\n\n{begin}\n{end}\n"
    if begin not in txt:
        txt += f"\n{begin}\n{end}\n"
    a, rest = txt.split(begin, 1)
    _, b = rest.split(end, 1)
    REPORT.write_text(a + begin + "\n" + auto + "\n" + end + b)


# ----------------------------------------------------------------------------- main
def supplement():
    """Post-hoc channel-subset check against config/channel_quality.yaml (subagent B), which
    appeared during the main run. B recommends excluding C5 globally (== the '-C5' subset of
    stage e) and, strictly, C5+C3 in trials 1-4. Evaluated on the C-best configs (fixed modal
    params), exploratory, not used for selection."""
    summ = json.loads((ev.RESULTS / "C_summary" / "meta.json").read_text())["config"]["state"]
    subsets = {"all8": CH, "-C5 (yaml global)": [c for c in CH if c != "C5"],
               "-C5-C3 (yaml strict, A)": [c for c in CH if c not in ("C5", "C3")]}
    jobs = []
    for v in VIEWS:
        st = summ[v]
        st["band"] = tuple(st["band"])
        fixed = {k: (int(x) if k == "n_bands" else x) for k, x in st.get("fixed", {}).items()}
        cfg = {**st, "params": {**st.get("params", {}), **fixed}}
        for k, chs in subsets.items():
            jobs.append(mkjob("e2", v, f"ch {k}", {**cfg, "channels": chs}))
    rows = run_all(jobs)
    write_report({"e2. Supplement: channel subsets from config/channel_quality.yaml on C-best "
                  "(fixed modal params; exploratory)": md_table(rows)}, append=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--supplement", action="store_true")
    args = ap.parse_args()
    if args.supplement:
        return supplement()
    T0 = time.time()
    assert not set(ev.dev_ids()) & set(ev.locked_ids())
    sec, allrows = {}, {}

    # -------- cond
    print("[cond]", flush=True)
    cond = condition_table()
    sec["Condition numbers (dev windows, 2 s, 8–30 Hz)"] = df_md(cond)
    allrows["cond"] = cond.to_dict(orient="records")

    base = {"model": "ts_lr", "params": {"estimator": "lwf"}, "band": (8.0, 30.0), "win": 2.0}
    state = {v: json.loads(json.dumps(base)) for v in VIEWS}
    for v in VIEWS:
        state[v]["band"] = tuple(state[v]["band"])

    # -------- a: estimator
    print("[a] estimator", flush=True)
    jobs = [mkjob("a", v, f"ts_lr {e}", {**state[v], "params": {"estimator": e}})
            for v in VIEWS for e in R.ESTIMATORS]
    jobs += [mkjob("a", v, "logvar_slda (baseline)", {**state[v], "model": "logvar_slda",
                                                      "params": {}}) for v in VIEWS]
    rows = run_all(jobs); allrows["a"] = rows
    for v in VIEWS:
        lab = pick([r for r in rows if r["label"].startswith("ts_lr")], v, "ts_lr lwf")
        state[v]["params"] = {"estimator": lab.split()[1]}
    sec["a. Covariance estimator (ts_lr, 8–30 Hz, 2 s)"] = md_table(rows)

    # -------- b: classifier
    print("[b] classifier", flush=True)
    jobs = [mkjob("b", v, m, {**state[v], "model": m}) for v in VIEWS
            for m in ["ts_lr", "ts_slda", "ts_svm", "mdm"]]
    rows = run_all(jobs); allrows["b"] = rows
    for v in VIEWS:
        state[v]["model"] = pick(rows, v, "ts_lr")
    sec["b. Classifier (best estimator per view)"] = md_table(rows)

    # -------- c: band
    print("[c] band", flush=True)
    bands = [(8.0, 13.0), (13.0, 20.0), (20.0, 30.0), (8.0, 30.0)]
    jobs = [mkjob("c", v, f"{b[0]:g}-{b[1]:g} Hz", {**state[v], "band": b}) for v in VIEWS
            for b in bands]
    jobs += [mkjob("c", v, "FB 8-13/13-20/20-30 fb_ts_lr",
                   {**state[v], "model": "fb_ts_lr", "fb": True}) for v in VIEWS]
    rows = run_all(jobs); allrows["c"] = rows
    for v in VIEWS:
        lab = pick(rows, v, "8-30 Hz")
        if lab.startswith("FB"):
            state[v].update(model="fb_ts_lr", fb=True)
        else:
            lo, hi = lab.split()[0].split("-"); state[v]["band"] = (float(lo), float(hi))
    sec["c. Band"] = md_table(rows)

    # -------- d: window length
    print("[d] window", flush=True)
    # Block-A sustained MI lasts 3 s minus one sample after lag + mi_skip, so a 3 s window never
    # fits: A (and pooled, which must contain A MI windows) are capped at 2.5 s.
    wins = {"within_A": [0.5, 1.0, 1.5, 2.0, 2.5], "pooled": [0.5, 1.0, 1.5, 2.0, 2.5],
            "within_D": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]}
    jobs = [mkjob("d", v, f"{w:g} s", {**state[v], "win": w}) for v in VIEWS for w in wins[v]]
    jobs += [mkjob("d", "within_CD", f"{w:g} s", {**state["within_D"], "win": w})
             for w in [2.0, 3.0, 4.0]]
    rows = run_all(jobs); allrows["d"] = rows
    for r in rows:
        r["win"] = float(r["label"].split()[0])
    window_figure(rows)
    for v in VIEWS:
        state[v]["win"] = float(pick(rows, v, "2 s").split()[0])
    sec["d. Window length (A and pooled capped at 2.5 s: no 3 s window fits inside a block-A MI period; 3–4 s only for D / C+D)"] = md_table(rows)

    # -------- e: channels, then reference
    print("[e] channels / reference", flush=True)
    cq = ROOT / "config" / "channel_quality.yaml"
    subsets = {"all8": CH, "-C5": [c for c in CH if c != "C5"],
               "-C5-FC3": [c for c in CH if c not in ("C5", "FC3")]}
    if cq.exists():
        import yaml
        q = yaml.safe_load(cq.read_text()) or {}
        drop = q.get("recommended_global_excluded") or []
        sub = [c for c in CH if c not in drop]
        if drop and sub not in subsets.values():
            subsets["channel_quality.yaml"] = sub
    jobs = [mkjob("e", v, f"ch {k}", {**state[v], "channels": chs}) for v in VIEWS
            for k, chs in subsets.items()]
    rows = run_all(jobs)
    chosen_sub = {}
    for v in VIEWS:
        k = pick(rows, v, "ch all8").split()[1]
        chosen_sub[v] = k; state[v]["channels"] = subsets[k]
    jobs = [mkjob("e", v, f"ref {ref} ({chosen_sub[v]})", {**state[v], "ref": ref})
            for v in VIEWS for ref in ["none", "car", "lap_c3"]]
    rows2 = run_all(jobs); allrows["e"] = rows + rows2
    for v in VIEWS:
        state[v]["ref"] = pick(rows2, v, f"ref none ({chosen_sub[v]})").split()[1]
    sec["e. Channel subset (ref none) and reference (best subset)"] = md_table(rows + rows2)

    # -------- f: transfer + alignment
    print("[f] cross-session / alignment", flush=True)
    tcfg = {**state["pooled"], "model": "fb_ts_lr" if state["pooled"].get("fb") else "ts_lr",
            "params": {"estimator": state["pooled"]["params"]["estimator"]},
            "exclude_calib": True}
    if tcfg["win"] > 3.0:
        tcfg["win"] = 2.0
    jobs = []
    for v in TRANSFER + ["pooled", "within_A"]:
        for al, lab in [(None, "no alignment"), ("riemann", "RA re-centering"),
                        ("euclid", "EA (Euclidean)")]:
            jobs.append(mkjob("f", v, lab, {**tcfg, "align": al}))
    rows = run_all(jobs); allrows["f"] = rows
    sec["f. Cross-session transfer and alignment (pooled config, ts_lr; calibration = "
        f"[5, {5 + CALIB_S:g}] s BASELINE rest; windows overlapping it are excluded in every "
        "arm)"] = md_table(rows)
    gain = {v: max(r["auroc"] for r in rows if r["view"] == v and r["label"] != "no alignment")
            - next(r["auroc"] for r in rows if r["view"] == v and r["label"] == "no alignment")
            for v in ["pooled", "within_A"]}

    # -------- g: nested LORO
    print("[g] nested LORO", flush=True)
    jobs = []
    for v in VIEWS:
        cfg = json.loads(json.dumps(state[v], default=list))
        cfg["band"] = tuple(cfg["band"])
        state[v] = cfg
        grid = {"estimator": list(R.ESTIMATORS)}
        if cfg["model"] in ("ts_lr", "ts_svm", "fb_ts_lr"):
            grid["C"] = C_GRID
        cfg_n = {**cfg, "params": {}}
        jobs.append(mkjob("g", v, f"C-best nested ({cfg['model']})", cfg_n, kind="nested",
                          grid=grid, step=STEP_NESTED, save_oof=True))
        jobs.append(mkjob("g", v, "C-best non-nested, step 0.5", cfg, step=STEP_NESTED))
        if gain.get(v, 0) > MARGIN:
            best_al = max([r for r in rows if r["view"] == v and r["label"] != "no alignment"],
                          key=lambda r: r["auroc"])["label"]
            al = "riemann" if best_al.startswith("RA") else "euclid"
            ca = {**cfg, "model": "ts_lr" if not cfg.get("fb") else "fb_ts_lr", "align": al,
                  "params": {}}
            jobs.append(mkjob("g", v, f"C-best+{al} nested (ts_lr_recenter)", ca,
                              kind="nested", grid={"estimator": list(R.ESTIMATORS),
                                                   "C": C_GRID}, step=STEP_NESTED,
                              save_oof=True))
    rows_g = run_all(jobs); allrows["g"] = rows_g
    sec["g. Nested LORO (outer = score; inner LORO selects estimator and C)"] = \
        md_table(rows_g) + "\n\nInner selections per outer fold:\n\n" + "\n".join(
            f"- {r['view']} / {r['label']}: " + "; ".join(
                f"{c['test']}: " + ", ".join(f"{k}={v}" for k, v in c.items() if k != "test")
                for c in r["chosen"]) for r in rows_g if "chosen" in r)
    for r in rows_g:
        if "chosen" in r and "+" not in r["label"]:
            ch = pd.DataFrame(r["chosen"]).drop(columns="test")
            state[r["view"]]["fixed"] = {k: ch[k].mode().iloc[0] for k in ch}

    # -------- h: permutation
    print("[h] permutation", flush=True)
    n_chunks = 8
    perm = {}
    pv = ["within_D", "pooled", "within_A"]
    cfgs = {v: {**state[v], "params": {**state[v].get("params", {}), **state[v]["fixed"]}}
            for v in pv}
    obs = {r["view"]: r for r in run_all([mkjob("h", v, "observed (fixed modal params)",
                                                cfgs[v], step=STEP_NESTED) for v in pv])}
    per = int(np.ceil(args.n_perm / n_chunks))
    jobs = [{"stage": "h", "view": v, "cfg": cfgs[v], "kind": "perm", "n_perm": per,
             "seed": ev.SEED + 1000 * i, "step": STEP_NESTED, "observed": obs[v]["auroc"]}
            for v in pv for i in range(n_chunks)]
    out = run_all(jobs)
    for v in pv:
        rs = [o["res"] for o, j in zip(out, jobs) if j["view"] == v]
        n = sum(r["n_perm"] for r in rs); k = sum(r["k"] for r in rs)
        perm[v] = {"observed": obs[v]["auroc"],
                   "null_mean": float(np.mean([r["null_mean"] for r in rs])),
                   "null_95_chunkavg": float(np.mean([r["null_95"] for r in rs])),
                   "p": (1 + k) / (1 + n), "n_perm": n, "n_exceed": k}
        ev.save_result(f"C_h_perm_{v}", {**cfgs[v], "view": v, "step": STEP_NESTED},
                       {"recording_level": {"auroc_mean": obs[v]["auroc"]}},
                       extra={"permutation": perm[v], "chunks": rs})
    sec["h. Block permutation test (segment-level labels permuted within recording; "
        "pipeline refit; fixed modal C-best params)"] = df_md(pd.DataFrame(perm).T.reset_index().rename(columns={"index": "view"}))

    # -------- i: physiology
    print("[i] physiology", flush=True)
    phys = physiology(state)
    t = []
    for v in ["within_D", "within_A"]:
        for bn, rr in phys[v].items():
            t.append({"view": v, "band": bn, **{c: round(d, 2) for c, d in
                                                zip(CH, rr["pooled_db"])}})
    sec["i. Per-channel log-variance MI − rest (dB) from class-conditional Riemannian means "
        "(all 8 channels, no re-reference, lwf)"] = df_md(pd.DataFrame(t))
    allrows["i"] = phys

    # -------- j: causal vs zero-phase
    print("[j] causal vs zero-phase", flush=True)
    jobs = []
    for v in VIEWS:
        cfg = {**state[v], "params": {**state[v].get("params", {}), **state[v]["fixed"]}}
        for causal in [True, False]:
            jobs.append(mkjob("j", v, "causal" if causal else "zero-phase (non-deployable)",
                              {**cfg, "causal": causal}))
    rows = run_all(jobs); allrows["j"] = rows
    sec["j. Causal vs zero-phase (C-best, fixed modal params, report-only)"] = md_table(rows)

    sec["C-best configurations"] = "\n".join(
        f"- **{v}**: " + json.dumps({k: val for k, val in state[v].items()}, default=str)
        for v in VIEWS)
    rt = time.time() - T0
    sec["Runtime"] = f"{rt / 60:.1f} min total."
    write_report(sec)
    ev.save_result("C_summary", {"state": state, "calib_s": CALIB_S, "margin": MARGIN},
                   {}, extra={"rows": {k: v for k, v in allrows.items()}, "perm": perm},
                   runtime_s=rt)
    print(f"done in {rt / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
