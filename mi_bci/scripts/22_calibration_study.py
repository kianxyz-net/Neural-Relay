"""Does a 20 s start-of-session rest calibration help the online decoder? (DEV recordings only)

  .venv/bin/python scripts/22_calibration_study.py [--views within_D within_CD] [--jobs 6]

For each base candidate (csp_erd_8-20 = deployed model, ts_8-20) and each calibration mode
(none, bias, align, align_bias; bci/online/calibration.py) this runs the same nested replay as
Phase 7 (scripts/21_decision_tuning.py): outer stream = model trained on the other recordings,
replayed through the real Decoder; decision parameters chosen on inner streams only (target
1.0 and 0.5 FA/min). ALL variants are scored on the same span, t > 20 s, so 'none' differs from
Phase 7 (t > 15 s) slightly. Locked test recordings are refused by every loader.

Outputs: results/online_calib/{per_fold,summary}.csv, reports/calibration_study.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from bci import evaluate as EV, labels as L  # noqa: E402
from bci.online import tuning as T, metrics as M  # noqa: E402

ROOT = T.ROOT
OUT = ROOT / "results" / "online_calib"
REPORT = ROOT / "reports" / "calibration_study.md"
SCORE_FROM = 20.0
BASES = {"csp_erd_8-20": "csp_erd_8-20", "ts_8-20": "ts_8-20"}
MODES = {"none": "", "bias": "_bias", "align": "_align", "align_bias": "_alignbias"}
KEYS = ["hit_rate", "n_missed", "n_episodes", "n_fa", "fa_per_min", "latency_median_s",
        "deact_latency_median_s", "bacc_sustained", "state_flips_per_min", "pct_uncertain"]


def window_auroc(df, rec):
    df = df[df["t"] > SCORE_FROM]
    tr = L.label_track(rec, int(df["sample_end"].max()) + 1)
    s = tr.state[df["sample_end"].to_numpy(int)]
    y = np.where(s == L.MI, 1, np.where(s == L.REST, 0, -1))
    m = (y >= 0) & np.isfinite(df["p_raw"].to_numpy())
    return float(roc_auc_score(y[m], df["p_raw"].to_numpy()[m]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", nargs="+", default=["within_D", "within_CD"])
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args(argv)
    t0 = time.time()
    cands = T.load_candidates()
    grid = T.decision_grid(0.25)
    gmap = {T.cfg_id(g): g for g in grid}
    rows = []
    for view in a.views:
        recs = list(EV.view(view)["recordings"])
        EV.assert_no_locked(recs)
        for base, bname in BASES.items():
            for mode, suf in MODES.items():
                cand = cands[bname + suf]
                assert cand.calib.mode == mode, (cand.name, cand.calib.mode)
                n = T.build_streams(cand, view, recs, n_jobs=a.jobs, root=OUT)
                chosen = Parallel(n_jobs=a.jobs)(delayed(T.tune_fold)(
                    r, view, cand, recs, grid, root=OUT, adapts=("none",), score_from=SCORE_FROM)
                    for r in recs)
                for r, ch in zip(recs, chosen):
                    df = T.load_stream(T.stream_path(cand, view, r, None, OUT))
                    s = T.adapt_stream(df, "none", cand.win_s, SCORE_FROM)
                    tr = L.label_track(r, int(df["sample_end"].max()) + 1)
                    auc = window_auroc(df, r)
                    for (_, target), (cid, info) in ch.items():
                        st, ps = T.run_decision(s, gmap[cid])
                        res = M.evaluate(s.assign(state=T.CODE_STATE[st], p_smooth=ps), tr,
                                         cand.step_s)
                        rows.append({"view": view, "base": base, "calib": mode,
                                     "target": target, "rec": r, "cfg_id": cid,
                                     "window_auroc": auc, **info,
                                     **{k: res.get(k, np.nan) for k in KEYS}})
                print(f"[{view}] {cand.name}: +{n} streams ({time.time() - t0:.0f}s)", flush=True)
    folds = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    folds.to_csv(OUT / "per_fold.csv", index=False)
    g = folds.groupby(["view", "base", "calib", "target"], sort=False)
    summ = g.agg(window_auroc=("window_auroc", "mean"), hit_rate=("hit_rate", "mean"),
                 hit_sd=("hit_rate", "std"), fa_per_min=("fa_per_min", "mean"),
                 fa_sd=("fa_per_min", "std"), latency_s=("latency_median_s", "mean"),
                 n_hits=("n_episodes", lambda x: 0), n_episodes=("n_episodes", "sum"),
                 n_missed=("n_missed", "sum"), n_fa=("n_fa", "sum"),
                 bacc=("bacc_sustained", "mean"), feasible=("feasible", "mean")).reset_index()
    summ["n_hits"] = summ["n_episodes"] - summ["n_missed"]
    summ.to_csv(OUT / "summary.csv", index=False)
    (OUT / "meta.json").write_text(json.dumps({
        "views": a.views, "score_from_s": SCORE_FROM, "bases": BASES, "modes": list(MODES),
        "splits": EV.split_version(), "code_hash": EV.code_hash(),
        "runtime_s": time.time() - t0}, indent=2))
    write_report(summ, folds)
    print(summ[summ.target == 1.0].round(2).to_string())


def write_report(summ, folds):
    L_ = ["# Start-of-session calibration study (DEV recordings only)", "",
          "Generated by `scripts/22_calibration_study.py`. Nested leave-one-recording-out replay "
          "through the real Decoder, as in Phase 7; decision parameters chosen on inner streams "
          f"only. Every variant is scored on t > {SCORE_FROM:.0f} s (the first 20 s are the "
          "calibration rest), so the `none` rows differ slightly from `reports/online_eval.md` "
          "(scored on t > 15 s). Locked test recordings were not used.", "",
          "Calibration modes: **none**; **bias** = subtract the median logit of the clean "
          "calibration windows (5-20 s); **align** = per-recording re-centering W = M^-1/2 "
          "(Riemannian mean covariance of the calibration windows), model trained on windows "
          "aligned with each training recording's own first 20 s; **align_bias** = both.", ""]
    for target in (1.0, 0.5):
        L_ += [f"## Target {target} FA/min", ""]
        for view in summ["view"].unique():
            L_ += [f"### {view}", "",
                   "| model | calibration | window AUROC | hits / episodes | hit rate (SD) | "
                   "FAs | FA/min (SD) | latency s | bal. acc | inner feasible |",
                   "|---|---|---|---|---|---|---|---|---|---|"]
            s = summ[(summ.view == view) & (summ.target == target)]
            for _, r in s.iterrows():
                L_.append(f"| {r.base} | {r.calib} | {r.window_auroc:.2f} | "
                          f"{int(r.n_hits)}/{int(r.n_episodes)} | {r.hit_rate:.2f} ({r.hit_sd:.2f}) | "
                          f"{int(r.n_fa)} | {r.fa_per_min:.2f} ({r.fa_sd:.2f}) | {r.latency_s:.1f} | "
                          f"{r.bacc:.2f} | {r.feasible:.2f} |")
            L_.append("")
    L_ += ["## Per recording (target 1.0 FA/min)", "",
           "| view | model | calibration | rec | AUROC | hit rate | FAs | FA/min | latency s | decision |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in folds[folds.target == 1.0].iterrows():
        L_.append(f"| {r.view} | {r.base} | {r.calib} | {r.rec} | {r.window_auroc:.2f} | "
                  f"{r.hit_rate:.2f} | {int(r.n_fa)} | {r.fa_per_min:.2f} | "
                  f"{r.latency_median_s:.1f} | `{r.cfg_id}` |")
    L_ += ["", "## Conclusion", "", "_(written by the orchestrator after inspecting the tables)_", ""]
    REPORT.write_text("\n".join(L_))


if __name__ == "__main__":
    main()
