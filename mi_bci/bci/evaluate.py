"""Shared evaluation harness (orchestrator-owned). See SPEC.md (Splits, Metrics).

Every classifier is evaluated ONLY through this module so that splits, leakage guards, metrics and
logging are identical across methods.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)

from . import io, epochs as E
from .models import build

ROOT = io.ROOT
SPLITS_PATH = ROOT / "DATA_SPLITS.json"
RESULTS = ROOT / "results"
SEED = 42


# ----------------------------------------------------------------------------- splits
def load_splits() -> dict:
    s = json.loads(SPLITS_PATH.read_text())
    body = {k: v for k, v in s.items() if k != "sha256"}
    h = hashlib.sha256(json.dumps(body, indent=2, sort_keys=True).encode()).hexdigest()
    if h != s["sha256"]:
        raise RuntimeError("DATA_SPLITS.json was modified without re-hashing")
    return s


def split_version() -> dict:
    s = load_splits()
    return {"version": s["version"], "sha256": s["sha256"]}


def dev_ids() -> list[str]:
    return list(load_splits()["dev"])


def view(name: str) -> dict:
    return load_splits()["views"][name]


def locked_ids() -> list[str]:
    return list(load_splits()["locked_test"])


def load_locked_test(confirm: str = "") -> list[str]:
    """Only scripts/90_final_test.py may call this, with confirm='FINAL'."""
    if confirm != "FINAL":
        raise PermissionError("Locked test set is reserved for scripts/90_final_test.py")
    return locked_ids()


def assert_no_locked(rec_ids) -> None:
    bad = set(rec_ids) & set(locked_ids())
    if bad:
        raise PermissionError(f"Locked test recordings used in development: {sorted(bad)}")


def assert_disjoint(train_ids, test_ids) -> None:
    inter = set(train_ids) & set(test_ids)
    if inter:
        raise AssertionError(f"train/test overlap: {inter}")


# ----------------------------------------------------------------------------- metrics
def window_metrics(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    thr = np.asarray(thr, float)
    yhat = (p >= thr).astype(int)
    cm = confusion_matrix(y, yhat, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    div = lambda a, b: float(a) / b if b else float("nan")
    rec = div(tp, tp + fn)
    spec = div(tn, tn + fp)
    prec = div(tp, tp + fp)
    out = {
        "n": int(len(y)), "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "accuracy": div(tp + tn, len(y)),
        "balanced_accuracy": np.nanmean([rec, spec]) if len(y) else float("nan"),
        "precision": prec, "recall": rec, "specificity": spec,
        "f1": div(2 * prec * rec, prec + rec) if prec == prec and rec == rec else float("nan"),
        "fpr": div(fp, fp + tn), "fnr": div(fn, fn + tp), "threshold": float(np.mean(thr)),
    }
    if 0 < y.sum() < len(y):
        out["auroc"] = float(roc_auc_score(y, p))
        out["auprc"] = float(average_precision_score(y, p))
    else:
        out["auroc"] = out["auprc"] = float("nan")
    return out


def curves(y, p) -> dict:
    fpr, tpr, _ = roc_curve(y, p)
    pr, rc, _ = precision_recall_curve(y, p)
    return {"roc": (fpr, tpr), "pr": (rc, pr)}


def summarize(oof: pd.DataFrame, thr: float = 0.5) -> dict:
    """Pooled + per-recording metrics; primary summary = mean ± SD across recordings.
    If ``oof`` has a ``thr`` column (thresholds chosen on TRAINING out-of-fold predictions only),
    ``*_tuned`` metrics are added alongside the fixed-0.5 ones."""
    out = _summarize(oof, thr)
    if "thr" in oof.columns:
        tuned = _summarize(oof, oof["thr"].to_numpy())
        out["pooled_tuned"] = tuned["pooled"]
        out["recording_level_tuned"] = tuned["recording_level"]
        out["per_recording_tuned"] = tuned["per_recording"]
    return out


def _summarize(oof: pd.DataFrame, thr) -> dict:
    thr_arr = np.broadcast_to(np.asarray(thr, float), (len(oof),))
    oof = oof.assign(_thr=thr_arr)
    pooled = window_metrics(oof["y"], oof["p"], oof["_thr"].to_numpy())
    per = []
    for r, d in oof.groupby("rec_id", sort=False):
        m = window_metrics(d["y"], d["p"], d["_thr"].to_numpy())
        m.update(rec_id=r, block=d["block"].iloc[0])
        per.append(m)
    per = pd.DataFrame(per)
    keys = ["balanced_accuracy", "auroc", "accuracy", "recall", "specificity", "fpr", "f1"]
    rec_level = {f"{k}_mean": float(np.nanmean(per[k])) for k in keys}
    rec_level.update({f"{k}_sd": float(np.nanstd(per[k], ddof=1)) if len(per) > 1 else
                      float("nan") for k in keys})
    # trial-level (majority over a trial segment's windows): independent-ish units
    tl = oof.groupby(["rec_id", "seg_idx"]).agg(y=("y", "first"), p=("p", "mean"),
                                                 _thr=("_thr", "first")).reset_index()
    trial = window_metrics(tl["y"], tl["p"], tl["_thr"].to_numpy())
    by_block = {b: window_metrics(d["y"], d["p"], d["_thr"].to_numpy())
                for b, d in oof.groupby("block")}
    return {"pooled": pooled, "recording_level": rec_level, "trial_level": trial,
            "by_block": by_block, "per_recording": per}


# ----------------------------------------------------------------------------- CV engines
def best_threshold(y, p) -> float:
    """Threshold maximising balanced accuracy (= Youden J) on the given predictions."""
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    t = thr[int(np.argmax(j))]
    return float(min(max(t, 1e-6), 1 - 1e-6))


def train_threshold(est, X, meta, train_ids, y=None) -> float:
    """Inner LORO over the TRAINING recordings only -> threshold. Never sees test data."""
    y = meta["label"].to_numpy() if y is None else y
    inner = loro_oof(est, X, meta, list(train_ids), y=y, tune_threshold=False)
    return best_threshold(inner["y"], inner["p"])


def _fit_predict(est, X, y, tr, te):
    m = clone(est)
    m.fit(X[tr], y[tr])
    return m.predict_proba(X[te])[:, 1], m


def loro_oof(est, X, meta, rec_ids, y=None, tune_threshold: bool = False) -> pd.DataFrame:
    """Leave-one-recording-out out-of-fold predictions restricted to ``rec_ids``.
    tune_threshold: add column ``thr`` chosen by inner LORO on the outer-training recordings."""
    assert_no_locked(rec_ids)
    y = meta["label"].to_numpy() if y is None else y
    sel = meta["rec_id"].isin(rec_ids).to_numpy()
    out = []
    for r in rec_ids:
        te = np.where(sel & (meta["rec_id"] == r).to_numpy())[0]
        tr = np.where(sel & (meta["rec_id"] != r).to_numpy())[0]
        assert_disjoint(meta["rec_id"].iloc[tr], meta["rec_id"].iloc[te])
        if len(te) == 0 or len(np.unique(y[tr])) < 2:
            continue
        p, _ = _fit_predict(est, X, y, tr, te)
        f = _oof_frame(meta.iloc[te], y[te], p, fold=r)
        if tune_threshold:
            f["thr"] = train_threshold(est, X, meta, [q for q in rec_ids if q != r], y)
        out.append(f)
    if not out:
        return pd.DataFrame(columns=["rec_id", "block", "seg_idx", "t_end", "y", "p", "fold"])
    return pd.concat(out, ignore_index=True)


def transfer_oof(est, X, meta, train_ids, test_ids, y=None,
                 tune_threshold: bool = False) -> pd.DataFrame:
    assert_no_locked(list(train_ids) + list(test_ids))
    assert_disjoint(train_ids, test_ids)
    y = meta["label"].to_numpy() if y is None else y
    tr = np.where(meta["rec_id"].isin(train_ids).to_numpy())[0]
    te = np.where(meta["rec_id"].isin(test_ids).to_numpy())[0]
    p, _ = _fit_predict(est, X, y, tr, te)
    f = _oof_frame(meta.iloc[te], y[te], p, fold="transfer")
    if tune_threshold and len(train_ids) > 1:
        f["thr"] = train_threshold(est, X, meta, train_ids, y)
    return f


def _oof_frame(m, y, p, fold):
    return pd.DataFrame({"rec_id": m["rec_id"].to_numpy(), "block": m["block"].to_numpy(),
                         "seg_idx": m["seg_idx"].to_numpy(), "t_end": m["t_end"].to_numpy(),
                         "y": y, "p": p, "fold": fold})


def inner_select(name: str, grid: dict, X, meta, train_ids, score: str = "auroc"):
    """Choose hyper-parameters by inner LORO on training recordings only."""
    keys = sorted(grid)
    best, best_s, table = None, -np.inf, []
    for vals in itertools.product(*[grid[k] for k in keys]):
        params = dict(zip(keys, vals))
        oof = loro_oof(build(name, **params), X, meta, train_ids)
        s = summarize(oof)["recording_level"][f"{score}_mean"]
        table.append({**params, score: s})
        if s > best_s:
            best, best_s = params, s
    return best, pd.DataFrame(table)


def nested_loro_oof(name: str, grid: dict, X, meta, rec_ids, score: str = "auroc"):
    """Outer LORO for scoring, inner LORO (on the outer-training recordings) for selection."""
    assert_no_locked(rec_ids)
    y = meta["label"].to_numpy()
    out, chosen = [], []
    for r in rec_ids:
        train_ids = [q for q in rec_ids if q != r]
        if not grid or all(len(v) == 1 for v in grid.values()):
            params = {k: v[0] for k, v in grid.items()}
        else:
            params, _ = inner_select(name, grid, X, meta, train_ids, score)
        tr = np.where(meta["rec_id"].isin(train_ids).to_numpy())[0]
        te = np.where((meta["rec_id"] == r).to_numpy())[0]
        if len(te) == 0:
            continue
        p, _ = _fit_predict(build(name, **params), X, y, tr, te)
        out.append(_oof_frame(meta.iloc[te], y[te], p, fold=r))
        chosen.append({"test": r, **params})
    return pd.concat(out, ignore_index=True), pd.DataFrame(chosen)


# ----------------------------------------------------------------------------- permutation
def block_permuted_labels(meta: pd.DataFrame, rng) -> np.ndarray:
    """Permute class labels at the schedule-segment level within each recording.

    All windows of one segment keep a common label, and each recording keeps its number of MI
    and rest segments, preserving temporal autocorrelation (cf. Li et al. 2021)."""
    y = meta["label"].to_numpy().copy()
    for r, d in meta.groupby("rec_id"):
        segs = d.groupby("seg_idx")["label"].first()
        perm = pd.Series(rng.permutation(segs.to_numpy()), index=segs.index)
        y[d.index.to_numpy()] = perm.loc[d["seg_idx"]].to_numpy()
    return y


def _perm_one(est, X, meta, rec_ids, metric, seed):
    yp = block_permuted_labels(meta, np.random.default_rng(seed))
    return summarize(loro_oof(est, X, meta, rec_ids, y=yp))["recording_level"][metric]


def permutation_test(est, X, meta, rec_ids, n_perm: int = 200, metric: str = "auroc_mean",
                     seed: int = SEED, observed: float | None = None, n_jobs: int = 1):
    """Block-preserving permutation test of the full LORO pipeline. Returns the null too."""
    if observed is None:
        observed = summarize(loro_oof(est, X, meta, rec_ids))["recording_level"][metric]
    seeds = np.random.default_rng(seed).integers(0, 2**31 - 1, n_perm)
    if n_jobs == 1:
        null = [_perm_one(est, X, meta, rec_ids, metric, int(sd)) for sd in seeds]
    else:
        from joblib import Parallel, delayed
        null = Parallel(n_jobs=n_jobs)(delayed(_perm_one)(est, X, meta, rec_ids, metric, int(sd))
                                       for sd in seeds)
    null = np.array(null)
    pval = (1 + np.sum(null >= observed)) / (1 + len(null))
    return {"observed": float(observed), "null_mean": float(null.mean()),
            "null_95": float(np.quantile(null, 0.95)), "p": float(pval), "n_perm": n_perm,
            "null": null.tolist()}


# ----------------------------------------------------------------------------- logging
def code_hash() -> str:
    h = hashlib.sha1()
    for p in sorted((ROOT / "bci").rglob("*.py")):
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def env_versions() -> dict:
    import numpy, scipy, sklearn, pyriemann, mne
    return {"python": platform.python_version(), "numpy": numpy.__version__,
            "scipy": scipy.__version__, "sklearn": sklearn.__version__,
            "pyriemann": pyriemann.__version__, "mne": mne.__version__}


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, pd.DataFrame):
        return o.to_dict(orient="records")
    if isinstance(o, tuple):
        return list(o)
    return str(o)


def save_result(exp_id: str, config: dict, summary: dict, oof: pd.DataFrame | None = None,
                extra: dict | None = None, runtime_s: float | None = None) -> Path:
    d = RESULTS / exp_id
    d.mkdir(parents=True, exist_ok=True)
    meta = {"exp_id": exp_id, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "config": config,
            "splits": split_version(), "code_hash": code_hash(), "env": env_versions(),
            "seed": SEED, "runtime_s": runtime_s}
    (d / "meta.json").write_text(json.dumps(meta, indent=2, default=_jsonable))
    s = {k: v for k, v in summary.items() if k != "per_recording"}
    (d / "metrics.json").write_text(json.dumps({**s, **(extra or {})}, indent=2,
                                               default=_jsonable))
    if "per_recording" in summary:
        summary["per_recording"].to_csv(d / "per_recording.csv", index=False)
    if oof is not None:
        oof.to_csv(d / "oof.csv.gz", index=False)
    return d


# ----------------------------------------------------------------------------- data helper
_DATA_CACHE: dict = {}


def dataset(rec_ids, prep: E.PrepConfig, win_s: float, step_s: float,
            lab: E.LabelConfig = E.LabelConfig(), max_invalid_frac: float = 0.03):
    """Sustained-state windows for ``rec_ids`` (memoised in-process; preprocessing is
    label-free and not learned, so caching it cannot leak)."""
    key = (tuple(rec_ids), prep, win_s, step_s, lab, max_invalid_frac)
    if key in _DATA_CACHE:
        _DATA_CACHE[key] = _DATA_CACHE.pop(key)          # mark most recently used
        return _DATA_CACHE[key]
    X, meta = E.build(list(rec_ids), prep, win_s, step_s, lab, "sustained", max_invalid_frac)
    _DATA_CACHE[key] = (X, meta)
    while len(_DATA_CACHE) > 6:
        _DATA_CACHE.pop(next(iter(_DATA_CACHE)))
    return X, meta
