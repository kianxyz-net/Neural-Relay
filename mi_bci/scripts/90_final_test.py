"""Single, pre-registered evaluation on the LOCKED test recordings (Phase 9).

    python scripts/90_final_test.py --confirm FINAL            # the one real run (creates a lock)
    python scripts/90_final_test.py --dry-run long_4 s2_run03  # identical pipeline on DEV recordings
                                                               # (models retrained without them)

Everything (candidates, models, decision layers, endpoints, scoring span, CIs, chance reference) is
fixed in config/final_decoder.yaml. A code/config snapshot with sha256 is archived with the results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy import stats

from bci import io, labels as L, evaluate as ev, epochs as E
from bci.online import decision as Dm, metrics as M
from bci.online.decoder import Decoder
from bci.online.sources import CsvReplaySource
from bci.online.tuning import load_candidates, CALIB_END_S, STATE_CODE

ROOT = io.ROOT
CFG = yaml.safe_load(open(ROOT / "config" / "final_decoder.yaml"))
RNG = np.random.default_rng(ev.SEED)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def snapshot(out: Path) -> str:
    tp = out / "code_snapshot.tar.gz"
    with tarfile.open(tp, "w:gz") as tf:
        for sub in ["bci", "scripts", "config", "tests", "SPEC.md", "PLAN.md", "DATA_SPLITS.json",
                    "requirements.txt", "pyproject.toml"]:
            tf.add(ROOT / sub, arcname=sub,
                   filter=lambda ti: None if "__pycache__" in ti.name else ti)
    return sha(tp)


# ----------------------------------------------------------------------------- offline
def offline_eval(cand, model, train_ids, test_ids, lab_cfg, tag, figdir):
    lab = E.LabelConfig(**lab_cfg)
    thr = ev.train_threshold(cand.build(), *ev.dataset(train_ids, cand.prep, cand.win_s,
                                                       cand.step_s, cand.lab), train_ids)
    rows, all_oof = [], []
    for r in test_ids:
        X, m = E.build([r], cand.prep, cand.win_s, cand.step_s, lab, "sustained")
        p = model.predict_proba(X)[:, 1]
        y = m["label"].to_numpy()
        wm = ev.window_metrics(y, p, thr)
        tl = pd.DataFrame({"seg": m["seg_idx"], "y": y, "p": p}).groupby("seg").agg(
            y=("y", "first"), p=("p", "mean"))
        boots = []
        for _ in range(2000):
            b = tl.sample(len(tl), replace=True, random_state=int(RNG.integers(1 << 31)))
            if b["y"].nunique() == 2:
                boots.append(ev.window_metrics(b["y"], b["p"])["auroc"])
        tw = ev.window_metrics(tl["y"], tl["p"], thr)
        rows.append({"rec_id": r, "set": tag, "labels": "no_baseline" if not lab.use_baseline
                     else "with_baseline", "threshold": thr, "window_auroc": wm["auroc"],
                     "trial_auroc": tw["auroc"], "trial_auroc_ci95": [float(np.quantile(boots, .025)),
                                                                     float(np.quantile(boots, .975))],
                     "n_trials": len(tl), **{k: wm[k] for k in
                     ["balanced_accuracy", "recall", "specificity", "fpr", "precision", "f1",
                      "tn", "fp", "fn", "tp", "n"]}})
        all_oof.append(pd.DataFrame({"rec_id": r, "y": y, "p": p}))
    oof = pd.concat(all_oof)
    _plot_offline(oof, thr, f"{tag} ({rows[0]['labels']})", figdir / f"offline_{tag}_{rows[0]['labels']}.png")
    return rows


def _plot_offline(oof, thr, title, path):
    from sklearn.metrics import roc_curve, precision_recall_curve
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    m = ev.window_metrics(oof["y"], oof["p"], thr)
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    ax[0].imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax[0].text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm[i].sum():.2f})", ha="center", va="center")
    ax[0].set_xticks([0, 1], ["pred rest", "pred MI"]); ax[0].set_yticks([0, 1], ["true rest", "true MI"])
    ax[0].set_title(f"confusion @ train-derived thr {thr:.2f}")
    for r, d in oof.groupby("rec_id"):
        f, t, _ = roc_curve(d["y"], d["p"]); ax[1].plot(f, t, label=r)
        pr, rc, _ = precision_recall_curve(d["y"], d["p"]); ax[2].plot(rc, pr, label=r)
    ax[1].plot([0, 1], [0, 1], ":", c="gray"); ax[1].set_xlabel("FPR"); ax[1].set_ylabel("TPR")
    ax[1].legend(); ax[1].set_title("ROC per test recording")
    ax[2].set_xlabel("recall"); ax[2].set_ylabel("precision"); ax[2].set_title("PR per test recording")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


# ----------------------------------------------------------------------------- online
def online_stream(model, cand, rec):
    dec = Decoder(model, cand.prep, cand.win_s, cand.step_s, decision={"type": "threshold"})
    src = CsvReplaySource(rec, chunk=64)
    outs = []
    while (r := src.read()) is not None:
        outs += dec.push(*r)
    outs += dec.finalize()
    return pd.DataFrame([o.to_dict() for o in outs])


def apply_decision(df, dcfg):
    layer = Dm.build(dcfg)
    st, ps = [], []
    for p, ok, t in zip(df["p_raw"], df["quality_ok"], df["t"]):
        s, state = layer.update(float(p), bool(ok), float(t))
        st.append(state); ps.append(s)
    out = df.copy()
    out["state"] = st
    out["p_smooth"] = ps
    return out


N_NULL = 1000


def shift_null(out, track, step, n=N_NULL, min_shift_s=20.0, seed=0):
    """Circular time-shift of the decoder's own state sequence against the true schedule.
    Returns per-shift (n_hits, n_episodes, n_fa, rest_minutes) so recordings can be pooled."""
    rng = np.random.default_rng(seed)
    st = out["state"].to_numpy()
    k0 = int(round(min_shift_s / step))
    res = np.zeros((n, 4))
    for i in range(n):
        k = int(rng.integers(k0, max(k0 + 1, len(st) - k0)))
        o = out.copy()
        o["state"] = np.roll(st, k)
        r = M.evaluate(o, track, step)
        res[i] = (r["n_hits"], r["n_episodes"], r["n_fa"], r["rest_minutes"])
    return res


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def poisson_ci(k, exposure_min):
    lo = stats.chi2.ppf(0.025, 2 * k) / 2 if k > 0 else 0.0
    hi = stats.chi2.ppf(0.975, 2 * k + 2) / 2
    return (lo / exposure_min, hi / exposure_min)


def online_eval(cand, model, dcfg, recs, tag, figdir):
    from bci.online import plots
    rows, pooled = [], {"hits": 0, "eps": 0, "fa": 0, "rest_min": 0.0, "lat": []}
    null_sum = np.zeros((N_NULL, 4))
    for i_rec, r in enumerate(recs):
        df = online_stream(model, cand, r)
        df = df[df["t"] > CALIB_END_S].reset_index(drop=True)
        out = apply_decision(df, dcfg)
        track = L.label_track(r, io.load_recording(r).n)
        res = M.evaluate(out, track, cand.step_s)
        nl = shift_null(out, track, cand.step_s, seed=1000 + i_rec)
        null_sum += nl
        hn, fn = nl[:, 0] / np.maximum(nl[:, 1], 1), nl[:, 2] / np.maximum(nl[:, 3], 1e-9)
        rows.append({"rec_id": r, "set": tag, **{k: v for k, v in res.items() if not k.startswith("_")
                                                and np.isscalar(v)},
                     "null_hit_mean": float(hn.mean()), "null_hit_95": float(np.quantile(hn, .95)),
                     "p_hit_vs_null": float((1 + (hn >= res["hit_rate"]).sum()) / (1 + len(hn))),
                     "null_fa_mean": float(fn.mean()), "null_fa_5": float(np.quantile(fn, .05))})
        pooled["hits"] += res["n_hits"]; pooled["eps"] += res["n_episodes"]
        pooled["fa"] += res["n_fa"]; pooled["rest_min"] += res["rest_minutes"]
        pooled["lat"] += list(res["_episodes"]["latency"].dropna()) if "_episodes" in res else []
        try:
            prm = dcfg.get("params", {})
            plots.timeline(out, track, res, figdir / f"timeline_{tag}_{r}.png",
                           title=f"{'DRY RUN' if 'dryrun' in str(figdir) else 'LOCKED TEST'} {r} [{tag}]",
                           on_thr=prm.get("on", prm.get("thr")), off_thr=prm.get("off"),
                           step_s=cand.step_s)
        except Exception as e:      # plotting must never block reporting
            print("plot failed:", e)
    pc = {"hit_rate": pooled["hits"] / max(1, pooled["eps"]),
          "hit_ci95": wilson(pooled["hits"], pooled["eps"]),
          "n_hits": pooled["hits"], "n_episodes": pooled["eps"],
          "fa_per_min": pooled["fa"] / max(1e-9, pooled["rest_min"]),
          "fa_ci95": poisson_ci(pooled["fa"], pooled["rest_min"]), "n_fa": pooled["fa"],
          "rest_minutes": pooled["rest_min"],
          "latency_median_s": float(np.median(pooled["lat"])) if pooled["lat"] else np.nan}
    nh = null_sum[:, 0] / np.maximum(null_sum[:, 1], 1)
    nf = null_sum[:, 2] / np.maximum(null_sum[:, 3], 1e-9)
    pc.update({"null_hit_mean": float(nh.mean()), "null_hit_95": float(np.quantile(nh, .95)),
               "p_hit": float((1 + (nh >= pc["hit_rate"]).sum()) / (1 + len(nh))),
               "null_fa_mean": float(nf.mean()), "null_fa_5": float(np.quantile(nf, .05)),
               "p_fa": float((1 + (nf <= pc["fa_per_min"]).sum()) / (1 + len(nf))),
               "p_joint": float((1 + ((nh >= pc["hit_rate"]) & (nf <= pc["fa_per_min"])).sum())
                                / (1 + len(nh)))})
    return rows, pc


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm", default="")
    ap.add_argument("--dry-run", nargs="*", default=None)
    a = ap.parse_args()
    dry = a.dry_run is not None
    if dry:
        test_main = list(a.dry_run) or ["long_4", "s2_run03"]
        test_A = ["trial_9"]
        ev.assert_no_locked(test_main + test_A)
        out = ROOT / "results" / "final_test_dryrun"
    else:
        if not CFG.get("review_resolved"):
            raise SystemExit("final_decoder.yaml: review_resolved is not true")
        test_main = ev.load_locked_test(a.confirm)
        test_main = CFG["locked_test"]["deployment_like"]
        test_A = CFG["locked_test"]["block_A"]
        out = ROOT / "results" / "final_test"
        lock = out / "LOCK"
        if lock.exists():
            raise SystemExit(f"Locked test already run ({lock.read_text().strip()}). Refusing to re-run.")
        out.mkdir(parents=True, exist_ok=True)
        lock.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    out.mkdir(parents=True, exist_ok=True)
    figdir = out / "figures"; figdir.mkdir(exist_ok=True)
    t0 = time.time()
    io.verify_raw()
    meta = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "dry_run": dry, "test_main": test_main,
            "test_A": test_A, "final_decoder_sha256": sha(ROOT / "config" / "final_decoder.yaml"),
            "splits": ev.split_version(), "code_hash": ev.code_hash(), "env": ev.env_versions(),
            "code_snapshot_sha256": snapshot(out)}
    cands = load_candidates()
    specs = [("primary", CFG["primary"])] + [("secondary", s) for s in CFG["secondary"]]
    off_rows, on_rows, pooled = [], [], {}
    for role, s in specs:
        name = s["candidate"]
        cand = cands[name]
        train = CFG["primary"]["train_recordings"]
        mpath = ROOT / s["model_file"]
        side = json.loads(mpath.with_suffix(".json").read_text())
        meta[f"model_{name}_sha256"] = sha(mpath)
        if dry:   # retrain without the dry-run recordings, decision layer from the sidecar
            train = [r for r in ev.dev_ids() if io.rec_meta(r)["block"] in "CD" and r not in test_main]
            from bci.online.tuning import train as fit_cand
            model = fit_cand(cand, train)
        else:
            assert sorted(side["trained_on"]) == sorted(train), "model/train mismatch"
            model = joblib.load(mpath)
        dcfg = side["decision"]
        tag = f"{role}:{name}"
        for labcfg in ({"use_baseline": False}, {"use_baseline": True}):
            off_rows += offline_eval(cand, model, train, test_main, labcfg, name, figdir)
        r, pc = online_eval(cand, model, dcfg, test_main, name, figdir)
        on_rows += r
        pooled[name] = {"role": role, **pc}
        # block A check: same candidate trained on ALL DEV recordings (offline only)
        trainA = [q for q in ev.dev_ids() if q not in test_A]
        from bci.online.tuning import train as fit_cand
        mA = fit_cand(cand, trainA)
        off_rows += offline_eval(cand, mA, trainA, test_A, {"use_baseline": False}, f"{name}_blockA", figdir)
    pd.DataFrame(off_rows).to_csv(out / "offline.csv", index=False)
    pd.DataFrame(on_rows).to_csv(out / "online.csv", index=False)
    meta["runtime_s"] = time.time() - t0
    json.dump({"meta": meta, "pooled_online": pooled}, open(out / "summary.json", "w"), indent=2,
              default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(json.dumps(pooled, indent=1, default=str))
    print(pd.DataFrame(off_rows)[["rec_id", "set", "labels", "window_auroc", "trial_auroc",
                                  "balanced_accuracy", "fpr"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
