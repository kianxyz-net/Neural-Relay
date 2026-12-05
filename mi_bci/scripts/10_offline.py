"""Config-driven offline evaluation (Phase 5). DEV recordings only.

Usage: python scripts/10_offline.py --config config/experiments/primary.yaml [--only ID ...]

Each experiment entry:
  id: str
  model: registry name
  params: {fixed hyper-parameters}          (optional)
  grid: {param: [values]}                   (optional -> nested LORO selection)
  prep: {PrepConfig fields}                 (optional)
  label: {LabelConfig fields}               (optional)
  win_s, step_s
  views: [view names from DATA_SPLITS.json]
Outputs results/<id>__<view>/ and reports/<report>.md (+ figures/offline/<id>__<view>.png).
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from bci import evaluate as ev, epochs as E
from bci.models import build

warnings.filterwarnings("ignore", category=RuntimeWarning)
FIG = ev.ROOT / "figures" / "offline"


def run_one(exp: dict, view_name: str):
    prep = E.PrepConfig(**{k: (tuple(map(tuple, v)) if k == "bands" else
                               tuple(v) if isinstance(v, list) else v)
                           for k, v in exp.get("prep", {}).items()})
    lab = E.LabelConfig(**exp.get("label", {}))
    X, meta = ev.dataset(ev.dev_ids(), prep, exp["win_s"], exp["step_s"], lab,
                         exp.get("max_invalid_frac", 0.03))
    v = ev.view(view_name)
    params = exp.get("params", {})
    grid = exp.get("grid")
    chosen = None
    if v["type"] == "loro":
        if grid:
            g = {**{k: [val] for k, val in params.items()}, **grid}
            oof, chosen = ev.nested_loro_oof(exp["model"], g, X, meta, v["recordings"])
            # NOTE: nested path reports fixed-threshold metrics only
        else:
            oof = ev.loro_oof(build(exp["model"], **params), X, meta, v["recordings"],
                              tune_threshold=exp.get("tune_threshold", True))
    else:
        if grid:
            g = {**{k: [val] for k, val in params.items()}, **grid}
            best, _ = ev.inner_select(exp["model"], g, X, meta, v["train"])
            params = best
            chosen = best
        oof = ev.transfer_oof(build(exp["model"], **params), X, meta, v["train"], v["test"],
                              tune_threshold=exp.get("tune_threshold", True))
    return oof, chosen, prep, lab


def plot_eval(oof, title, path):
    from sklearn.metrics import roc_curve, precision_recall_curve
    m = ev.window_metrics(oof["y"], oof["p"])
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    for a, mat, t in [(ax[0], cm, "counts"), (ax[1], cm / cm.sum(1, keepdims=True), "row-normalised")]:
        a.imshow(mat, cmap="Blues", vmin=0)
        for i in range(2):
            for j in range(2):
                a.text(j, i, f"{mat[i, j]:.2f}" if t != "counts" else f"{int(mat[i, j])}",
                       ha="center", va="center")
        a.set_xticks([0, 1], ["pred rest", "pred MI"]); a.set_yticks([0, 1], ["true rest", "true MI"])
        a.set_title(f"Confusion ({t})")
    for r, d in oof.groupby("rec_id"):
        if d["y"].nunique() == 2:
            f, t_, _ = roc_curve(d["y"], d["p"]); ax[2].plot(f, t_, lw=0.8, alpha=0.5)
    f, t_, _ = roc_curve(oof["y"], oof["p"]); ax[2].plot(f, t_, "k", lw=2, label="pooled")
    ax[2].plot([0, 1], [0, 1], ":", c="gray"); ax[2].set_xlabel("FPR"); ax[2].set_ylabel("TPR")
    ax[2].set_title(f"ROC (pooled AUROC {m['auroc']:.2f}; thin=per recording)")
    rc_, pr_, _ = None, None, None
    p_, r_, _ = precision_recall_curve(oof["y"], oof["p"])
    ax[3].plot(r_, p_, "k"); ax[3].axhline(oof["y"].mean(), ls=":", c="gray")
    ax[3].set_xlabel("recall"); ax[3].set_ylabel("precision"); ax[3].set_title(f"PR (AUPRC {m['auprc']:.2f})")
    fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def fmt(x, sd=None):
    if x != x:
        return "–"
    return f"{x:.3f}" if sd is None or sd != sd else f"{x:.3f} ± {sd:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--report", default=None)
    ap.add_argument("--shard", default=None, help="i/n: run only experiments with index %% n == i")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    FIG.mkdir(parents=True, exist_ok=True)
    rows = []
    shard = tuple(map(int, a.shard.split("/"))) if a.shard else None
    for i_exp, exp in enumerate(cfg["experiments"]):
        if a.only and exp["id"] not in a.only:
            continue
        if shard and i_exp % shard[1] != shard[0]:
            continue
        for vn in exp["views"]:
            t0 = time.time()
            try:
                oof, chosen, prep, lab = run_one(exp, vn)
            except ValueError as e:          # e.g. no windows of one class in this view
                print(f"SKIP {exp['id']} {vn}: {e}", flush=True)
                continue
            if len(oof) == 0 or oof["y"].nunique() < 2:
                print(f"SKIP {exp['id']} {vn}: no evaluable windows (structural)", flush=True)
                continue
            s = ev.summarize(oof)
            eid = f"{exp['id']}__{vn}"
            ev.save_result(eid, {**exp, "view": vn}, s, oof,
                           extra={"chosen_params": chosen}, runtime_s=time.time() - t0)
            plot_eval(oof, f"{eid}  (DEV, grouped CV)", FIG / f"{eid}.png")
            rl, pl, tl = s["recording_level"], s["pooled"], s["trial_level"]
            rlt = s.get("recording_level_tuned", {})
            plt_ = s.get("pooled_tuned", {})
            rows.append({"id": exp["id"], "view": vn, "model": exp["model"],
                         "bal_acc": fmt(rl["balanced_accuracy_mean"], rl["balanced_accuracy_sd"]),
                         "auroc": fmt(rl["auroc_mean"], rl["auroc_sd"]),
                         "spec": fmt(rl["specificity_mean"]), "sens": fmt(rl["recall_mean"]),
                         "fpr": fmt(pl["fpr"]), "f1": fmt(pl["f1"]),
                         "pooled_auroc": fmt(pl["auroc"]), "trial_auroc": fmt(tl["auroc"]),
                         "bal_acc_thr": fmt(rlt.get("balanced_accuracy_mean", float("nan")),
                                            rlt.get("balanced_accuracy_sd")),
                         "fpr_thr": fmt(plt_.get("fpr", float("nan"))),
                         "n_win": pl["n"], "time_s": f"{time.time() - t0:.1f}"})
            print(rows[-1], flush=True)
    rep = a.report or cfg.get("report", "offline_comparison")
    hdr = ["id", "view", "model", "auroc", "trial_auroc", "pooled_auroc", "bal_acc", "spec",
           "sens", "fpr", "f1", "bal_acc_thr", "fpr_thr", "n_win", "time_s"]
    lines = [f"# {cfg.get('title', 'Offline comparison')}", "",
             cfg.get("description", ""), "",
             "bal_acc / auroc / spec / sens: recording-level mean ± SD over held-out recordings. "
             "fpr / f1 / pooled_auroc: pooled over windows. trial_auroc: per schedule segment "
             "(mean p over its windows). Threshold 0.5, except bal_acc_thr / fpr_thr which use a threshold "
             "chosen by inner LORO on the TRAINING recordings only (Youden). DEV recordings only; "
             "locked test untouched.",
             "", "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    lines += ["| " + " | ".join(str(r[h]) for h in hdr) + " |" for r in rows]
    (ev.ROOT / "reports" / f"{rep}.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
