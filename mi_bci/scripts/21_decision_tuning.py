"""Phase 7: nested replay evaluation + decision-layer tuning (see bci/online/tuning.py).

  .venv/bin/python scripts/21_decision_tuning.py [--views within_D within_CD pooled]
                                                 [--candidates ts_8-30 csp_8-20] [--jobs 6]
Outputs: results/online/{per_fold.csv, summary.csv, grid_outer.csv, auroc.csv, meta.json},
         figures/online/*.png, reports/online_eval.md
Locked test recordings are never touched (asserted).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from bci import evaluate as EV, labels as L  # noqa: E402
from bci.online import tuning as T, metrics as M, plots  # noqa: E402

ROOT = T.ROOT
FIG = ROOT / "figures" / "online"
REPORT = ROOT / "reports" / "online_eval.md"
KEYS = ["hit_rate", "n_missed", "n_episodes", "n_fa", "fa_per_min", "fa_duration_median_s",
        "latency_median_s", "deact_latency_median_s", "bacc_all", "bacc_sustained",
        "state_flips_per_min", "pct_uncertain", "fa_per_min_clean", "fa_per_min_contaminated",
        "bacc_sustained_clean", "bacc_sustained_contaminated", "frac_ticks_contaminated",
        "compute_ms_mean", "compute_ms_p95", "compute_ms_max"]


def outer_eval(cand, view, rec, adapt, cfg):
    df = T.load_stream(T.stream_path(cand, view, rec))
    a = T.adapt_stream(df, adapt, cand.win_s)
    st, ps = T.run_decision(a, cfg)
    out = a.assign(state=T.CODE_STATE[st], p_smooth=ps)
    tr = L.label_track(rec, int(df["sample_end"].max()) + 1)
    res = M.evaluate(out, tr, cand.step_s)
    return out, tr, res


def window_auroc(cand, view, rec):
    df = T.load_stream(T.stream_path(cand, view, rec))
    df = df[df["t"] > T.CALIB_END_S]
    tr = L.label_track(rec, int(df["sample_end"].max()) + 1)
    s = tr.state[df["sample_end"].to_numpy(int)]
    y = np.where(s == L.MI, 1, np.where(np.isin(s, [L.REST, L.BASELINE]), 0, -1))
    m = y >= 0
    return float(roc_auc_score(y[m], df["p_raw"].to_numpy()[m]))


def md_table(df: pd.DataFrame) -> str:
    df = df.reset_index()
    rows = ["| " + " | ".join(map(str, df.columns)) + " |",
            "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        rows.append("| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v)
                                      for v in r) + " |")
    return "\n".join(rows)


def fmt(m, s, d=2):
    return "–" if not np.isfinite(m) else f"{m:.{d}f} ± {s:.{d}f}" if np.isfinite(s) else f"{m:.{d}f}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", nargs="+", default=["within_D", "within_CD", "pooled"])
    ap.add_argument("--candidates", nargs="+", default=None)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args(argv)
    t_start = time.time()
    cands = T.load_candidates()
    names = a.candidates or list(cands)
    FIG.mkdir(parents=True, exist_ok=True)
    fold_rows, grid_rows, auc_rows, chosen_rows = [], [], [], []
    for name in names:
        cand = cands[name]
        grid = T.decision_grid(cand.step_s)
        gmap = {T.cfg_id(g): g for g in grid}
        for view in a.views:
            recs = list(EV.view(view)["recordings"])
            EV.assert_no_locked(recs)
            t0 = time.time()
            n_new = T.build_streams(cand, view, recs, n_jobs=a.jobs)
            t1 = time.time()
            # --- tuning: inner streams only, one job per outer fold
            chosen = Parallel(n_jobs=a.jobs)(delayed(T.tune_fold)(r, view, cand, recs, grid)
                                             for r in recs)
            t2 = time.time()
            print(f"[{name}/{view}] streams +{n_new} in {t1 - t0:.0f}s, tuning {t2 - t1:.0f}s",
                  flush=True)
            for r, ch in zip(recs, chosen):
                auc_rows.append({"candidate": name, "view": view, "rec": r,
                                 "window_auroc": window_auroc(cand, view, r)})
                for (adapt, target), (cid, info) in ch.items():
                    _, _, res = outer_eval(cand, view, r, adapt, gmap[cid])
                    pub = M.public(res)
                    fold_rows.append({"candidate": name, "view": view, "rec": r, "adapt": adapt,
                                      "target": target, "cfg_id": cid,
                                      **{k: pub[k] for k in KEYS}, **info})
            # --- descriptive: whole grid on outer streams (NOT used for selection)
            outer = {r: T.load_stream(T.stream_path(cand, view, r)) for r in recs}
            for adapt in T.ADAPTS:
                sc = T.score_streams(outer, grid, adapt, cand.win_s, cand.step_s)
                sc["candidate"], sc["view"], sc["adapt"] = name, view, adapt
                grid_rows.append(sc)
    out_dir = T.OUT_ROOT
    folds = pd.DataFrame(fold_rows)
    folds.to_csv(out_dir / "per_fold.csv", index=False)
    gridsc = pd.concat(grid_rows, ignore_index=True)
    gridsc.to_csv(out_dir / "grid_outer.csv", index=False)
    aucs = pd.DataFrame(auc_rows)
    aucs.to_csv(out_dir / "auroc.csv", index=False)
    grp = folds.groupby(["view", "candidate", "adapt", "target"], sort=False)
    summ = grp[KEYS].agg(["mean", "std"])
    summ.columns = [f"{k}_{s}" for k, s in summ.columns]
    summ["n_fa_total"] = grp["n_fa"].sum()
    summ["n_missed_total"] = grp["n_missed"].sum()
    summ["n_episodes_total"] = grp["n_episodes"].sum()
    summ["n_infeasible_folds"] = grp["feasible"].apply(lambda s: int((~s.astype(bool)).sum()))
    summ = summ.reset_index()
    summ.to_csv(out_dir / "summary.csv", index=False)

    # --- trade-off plots (descriptive)
    tradeoff_figs = []
    for view in a.views:
        sub = gridsc[gridsc["view"] == view]
        agg = sub.groupby(["candidate", "adapt", "cfg_id"]).agg(
            hit=("hit_rate", "mean"), fa=("fa_per_min", "mean"),
            lat=("latency_median_s", "median")).reset_index()
        agg["layer"] = agg["cfg_id"].str.split(":").str[0]
        combos = [(c, ad) for c in names for ad in T.ADAPTS]
        fig, axes = plt.subplots(2, len(combos), figsize=(4.2 * len(combos), 7.5), squeeze=False)
        colors = dict(zip(["threshold", "ema", "vote", "fsm", "hmm", "cusum"],
                          ["#9e9e9e", "#1e88e5", "#43a047", "#e53935", "#8e24aa", "#fb8c00"]))
        for j, (c, ad) in enumerate(combos):
            d = agg[(agg["candidate"] == c) & (agg["adapt"] == ad)]
            for lay, dd in d.groupby("layer"):
                axes[0, j].scatter(dd["fa"], dd["hit"], s=14, alpha=0.75, color=colors[lay],
                                   label=lay)
                axes[1, j].scatter(dd["fa"], dd["lat"], s=14, alpha=0.75, color=colors[lay])
            for i in range(2):
                for tg in T.TARGETS:
                    axes[i, j].axvline(tg, color="0.6", ls="--", lw=0.8)
                axes[i, j].set_xlabel("FA/min (mean over recordings)")
            axes[0, j].set_title(f"{c} | adapt={ad}", fontsize=9)
            axes[0, j].set_ylabel("hit rate (mean)")
            axes[1, j].set_ylabel("detection latency (median, s)")
            axes[0, j].set_ylim(-0.02, 1.02)
        axes[0, 0].legend(fontsize=7)
        fig.suptitle(f"{view}: decision-grid trade-offs on OUTER streams — descriptive, "
                     "not used for selection", fontsize=11)
        fig.tight_layout()
        p = FIG / f"tradeoff_{view}.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        tradeoff_figs.append(p)

    # --- timelines for within_CD and within_D, "best" display configuration
    timeline_figs = []
    best_display = {}
    for view in [v for v in ("within_CD", "within_D") if v in a.views]:
        s = summ[(summ["view"] == view) & (summ["target"] == 1.0)]
        s = s.sort_values(["hit_rate_mean", "fa_per_min_mean"], ascending=[False, True])
        okd = s[s["fa_per_min_mean"] <= 1.0]
        b = (okd if len(okd) else s).iloc[0]
        best_display[view] = (b["candidate"], b["adapt"])
        cand = cands[b["candidate"]]
        gmap = {T.cfg_id(g): g for g in T.decision_grid(cand.step_s)}
        for r in EV.view(view)["recordings"]:
            row = folds[(folds["view"] == view) & (folds["candidate"] == b["candidate"]) &
                        (folds["adapt"] == b["adapt"]) & (folds["target"] == 1.0) &
                        (folds["rec"] == r)].iloc[0]
            cfg = gmap[row["cfg_id"]]
            out, tr, res = outer_eval(cand, view, r, b["adapt"], cfg)
            lay = T.Dm.build({"type": cfg["type"], "params": {
                k: v for k, v in cfg["params"].items() if k not in ("tau_s", "dwell_s", "win_s")}})
            p = FIG / f"timeline_{view}_{r}.png"
            plots.timeline(out, tr, res, p, title=f"{view} outer {r} | {b['candidate']} "
                           f"adapt={b['adapt']} | {cfg['type']}", on_thr=lay.on_threshold,
                           off_thr=lay.off_threshold, step_s=cand.step_s)
            timeline_figs.append(p)

    runtime = time.time() - t_start
    meta = {"views": a.views, "candidates": {n: T.asdict(cands[n]) for n in names},
            "split_version": EV.split_version(), "runtime_s": runtime,
            "grid_size": len(T.decision_grid(0.25)), "targets": T.TARGETS,
            "calibration_s": [T.CALIB_START_S, T.CALIB_END_S], "best_display": best_display}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    write_report(summ, folds, aucs, tradeoff_figs, timeline_figs, best_display, runtime)
    print(f"done in {runtime / 60:.1f} min -> {REPORT}")


def discussion(folds, m) -> str:
    blk = EV.load_splits()["blocks"]
    f = folds.assign(block=folds["rec"].map(blk))
    pu = f[f["view"] == "pooled"].groupby(f["block"].isin(["A", "B"]))["pct_uncertain"].mean()
    on08 = f["cfg_id"].str.contains("on=0.8|on=0.9|h=6.0").mean()
    refr0 = f.loc[f["cfg_id"].str.startswith("fsm"), "cfg_id"].str.contains("refractory_s=0.0").mean()
    lat = f.groupby(f["block"] == "A")["latency_median_s"].median()
    hi = m[m["window_auroc"] >= 0.8]
    return "\n".join([
        "### Discussion",
        "",
        f"* Offline window AUROC barely predicts online event performance across recordings "
        f"(Spearman with hit rate between {m.groupby('view').apply(lambda d: d['window_auroc'].corr(d['hit_rate'], method='spearman')).min():.2f} and "
        f"{m.groupby('view').apply(lambda d: d['window_auroc'].corr(d['hit_rate'], method='spearman')).max():.2f}). "
        f"Among recordings with AUROC ≥ 0.80 (n = {len(hi)}), the mean hit rate is "
        f"{hi['hit_rate'].mean():.2f} and {int((hi['hit_rate'] < 0.6).sum())} have hit < 0.6.",
        "* Main mechanism: AUROC is threshold-free, but the online decision uses absolute "
        "thresholds chosen on other recordings. When a recording's p distribution is shifted "
        "relative to the inner recordings (see the high-AUROC/low-hit rows above), the FA constraint "
        "drives selection toward conservative settings "
        f"({100 * on08:.0f}% of chosen configs use on ≥ 0.8 or CUSUM h = 6), giving zero FAs but many misses. "
        "Median-logit calibration on [5, 15] s did not fix this consistently: a 10 s baseline is a "
        "noisy estimate of the rest-state bias, and it helps some folds (within_D csp) and hurts others (within_CD csp).",
        f"* Data quality: in the pooled view, A/B recordings spend {pu.get(True, np.nan):.0f}% of "
        f"ticks UNCERTAIN versus {pu.get(False, np.nan):.0f}% for C/D, almost entirely because "
        "windows containing a dropped-sample gap > 3 samples are flagged invalid "
        "(`max_invalid_frac = 0`). This blocks detections and is a design choice to revisit "
        "(the offline pipeline tolerates 3% invalid samples).",
        f"* Timing: median detection latency (hits only) is {lat.get(True, np.nan):.1f} s in block A "
        f"vs {lat.get(False, np.nan):.1f} s in B/C/D. Latency is censored by the hit window "
        "(4 s MI + 2 s grace in block A, 10-15 s + 2 s elsewhere), so block A only scores fast "
        "detections. A 2 s window plus smoothing and dwell puts typical latencies at 4-6 s, so "
        "block A hit rates are structurally limited regardless of AUROC.",
        f"* Refractory 0 s was chosen in {100 * refr0:.0f}% of FSM selections, and min-on was fixed at 1 s.",
        "* Recordings with low AUROC and high FA/min (long_3, trial_2, trial_8) are the expected "
        "failure mode; the surprising ones are high-AUROC/low-hit ones, explained by bias shift.",
    ])


def write_report(summ, folds, aucs, tradeoff_figs, timeline_figs, best_display, runtime):
    rel = lambda p: "../" + str(Path(p).relative_to(ROOT))
    L_ = ["# Online replay evaluation and decision tuning (Phase 7)", "",
          f"Generated by `scripts/21_decision_tuning.py` (runtime {runtime / 60:.1f} min). "
          "Candidates are provisional (Phase 5 still running). Locked test recordings were not used.",
          "",
          "**Design.** Nested LORO. Outer stream r: model trained on R\\{r}, recording r replayed "
          "through the real `Decoder`. Inner streams (r, q): model trained on R\\{r,q}, q replayed. "
          "Decision parameters for fold r are chosen on fold r's inner streams only (maximise mean "
          "per-recording hit rate s.t. mean FA/min ≤ target; tie-break median latency). If no grid "
          "point meets the target on the inner streams, the lowest-FA/min config is used "
          "(counted in `infeasible`). Scoring covers the whole recording after 15 s, transitions "
          "included (SPEC event metrics, grace 2 s). Adaptation `median`: logit(p) minus its "
          "median over windows inside [5, 15] s (label-free); `none`: no shift, same 15 s warm-up.",
          "", "Values are mean ± SD across recordings (outer folds). FA/min counts each false "
          "GRIP segment once. Latencies are cue-relative (planned cue + 0.5 s lag).", ""]
    for view in summ["view"].unique():
        L_ += [f"## {view}", "",
               "| candidate | adapt | target | hit rate | missed/episodes | FA/min | FAs | "
               "latency med (s) | deact (s) | bAcc (all) | flips/min | % UNCERTAIN | "
               "FA/min clean / contam. | compute ms mean / p95 | infeasible |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in summ[summ["view"] == view].iterrows():
            L_.append(
                f"| {r['candidate']} | {r['adapt']} | {r['target']} | "
                f"{fmt(r['hit_rate_mean'], r['hit_rate_std'])} | "
                f"{int(r['n_missed_total'])}/{int(r['n_episodes_total'])} | "
                f"{fmt(r['fa_per_min_mean'], r['fa_per_min_std'])} | {int(r['n_fa_total'])} | "
                f"{fmt(r['latency_median_s_mean'], r['latency_median_s_std'], 1)} | "
                f"{fmt(r['deact_latency_median_s_mean'], r['deact_latency_median_s_std'], 1)} | "
                f"{fmt(r['bacc_all_mean'], r['bacc_all_std'])} | "
                f"{fmt(r['state_flips_per_min_mean'], r['state_flips_per_min_std'], 1)} | "
                f"{r['pct_uncertain_mean']:.1f} | "
                f"{r['fa_per_min_clean_mean']:.2f} / {r['fa_per_min_contaminated_mean']:.2f} | "
                f"{r['compute_ms_mean_mean']:.2f} / {r['compute_ms_p95_mean']:.2f} | "
                f"{int(r['n_infeasible_folds'])} |")
        L_.append("")
    L_ += ["## Chosen decision parameters per outer fold", "",
           "| view | candidate | adapt | target | rec | chosen (inner) | inner hit / FA/min | "
           "outer hit / FA/min |", "|---|---|---|---|---|---|---|---|"]
    for _, r in folds.iterrows():
        L_.append(f"| {r['view']} | {r['candidate']} | {r['adapt']} | {r['target']} | {r['rec']} | "
                  f"`{r['cfg_id']}`{'' if r['feasible'] else ' (infeasible)'} | "
                  f"{r['inner_hit']:.2f} / {r['inner_fa']:.2f} | "
                  f"{r['hit_rate']:.2f} / {r['fa_per_min']:.2f} |")
    L_ += ["", "Layer usage among chosen configs:", ""]
    use = folds.assign(layer=folds["cfg_id"].str.split(":").str[0]).groupby(
        ["view", "layer"]).size().unstack(fill_value=0)
    L_ += [md_table(use), ""]
    L_ += ["## Trade-off plots (descriptive, not used for selection)", "",
           "Every grid configuration applied to the OUTER streams; each point is the mean over "
           "recordings. These plots must not be used to pick parameters.", ""]
    L_ += [f"![]({rel(p)})" for p in tradeoff_figs] + [""]
    L_ += ["## Offline vs online", "",
           "Window AUROC = AUROC of p_raw on the outer stream restricted to sustained windows "
           "(REST/BASELINE vs MI, after 15 s). Online metrics: target 1.0 FA/min, adapt=median.", ""]
    m = folds[(folds["target"] == 1.0) & (folds["adapt"] == "median")].merge(
        aucs, on=["candidate", "view", "rec"])
    L_ += ["| view | candidate | rec | window AUROC | hit rate | FA/min | flips/min |",
           "|---|---|---|---|---|---|---|"]
    for _, r in m.sort_values(["view", "candidate", "window_auroc"], ascending=[True, True, False]
                              ).iterrows():
        L_.append(f"| {r['view']} | {r['candidate']} | {r['rec']} | {r['window_auroc']:.3f} | "
                  f"{r['hit_rate']:.2f} | {r['fa_per_min']:.2f} | {r['state_flips_per_min']:.1f} |")
    good_off = m[(m["window_auroc"] >= 0.75) & ((m["hit_rate"] < 0.6) | (m["fa_per_min"] > 1.5))]
    corr = m.groupby("view").apply(lambda d: pd.Series({
        "r(AUROC, hit)": d["window_auroc"].corr(d["hit_rate"], method="spearman"),
        "r(AUROC, FA/min)": d["window_auroc"].corr(d["fa_per_min"], method="spearman")}))
    L_ += ["", "Spearman correlation across recordings:", "", md_table(corr), "",
           f"Cases with window AUROC ≥ 0.75 but online hit < 0.6 or FA/min > 1.5: "
           f"{len(good_off)} of {len(m)}.", ""]
    if len(good_off):
        L_ += ["| view | candidate | rec | AUROC | hit | FA/min | chosen |", "|---|---|---|---|---|---|---|"]
        for _, r in good_off.iterrows():
            L_.append(f"| {r['view']} | {r['candidate']} | {r['rec']} | {r['window_auroc']:.3f} | "
                      f"{r['hit_rate']:.2f} | {r['fa_per_min']:.2f} | `{r['cfg_id']}` |")
    L_ += ["", discussion(folds, m), ""]
    L_ += ["## Timelines", "",
           "Outer-fold timelines (each recording with its own fold's chosen parameters, target 1.0). "
           "The candidate/adaptation shown per view was picked by its outer summary for DISPLAY only: "
           + ", ".join(f"{v}: {c} / {ad}" for v, (c, ad) in best_display.items()) + ".", ""]
    L_ += [f"![]({rel(p)})" for p in timeline_figs] + [""]
    REPORT.write_text("\n".join(L_))


if __name__ == "__main__":
    main()
