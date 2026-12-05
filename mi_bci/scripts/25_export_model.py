"""Export a deployable decoder: models/<name>.joblib + models/<name>.json sidecar.

  .venv/bin/python scripts/25_export_model.py                  # primary + secondary from
                                                               # config/final_decoder.yaml
  .venv/bin/python scripts/25_export_model.py --candidate csp_8-20 --train long_4 s2_run01 ...

The model is trained on sustained windows of the training recordings (candidate LabelConfig).
Decision parameters are chosen by inner LORO over the SAME training recordings: for each q,
a model trained on train \\ {q} is replayed on q through the real Decoder; the decision grid is
scored on these streams and selected at target 1.0 FA/min with no bias adaptation (the Phase 7
rule). Locked test recordings are refused.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from bci import evaluate as EV, io  # noqa: E402
from bci.online import tuning as T, quality as Q  # noqa: E402

ROOT = io.ROOT
FINAL = ROOT / "config" / "final_decoder.yaml"
LAYER_META_KEYS = ("tau_s", "dwell_s", "win_s")


def layer_cfg(cfg: dict) -> dict:
    return {"type": cfg["type"],
            "params": {k: v for k, v in cfg["params"].items() if k not in LAYER_META_KEYS}}


def export(cand_name: str, train: list[str], name: str | None = None, target: float = 1.0,
           n_jobs: int = 6, out_dir: Path = ROOT / "models") -> Path:
    cand = T.load_candidates()[cand_name]
    train = sorted(train)
    EV.assert_no_locked(train)
    if len(train) < 3:
        raise SystemExit("need >= 3 training recordings for inner LORO decision selection")
    # ---- decision parameters: LORO over the training recordings only
    view = "export_" + "-".join(train)
    T.build_streams(cand, view, train, n_jobs=n_jobs, inner=False)
    streams = {q: T.load_stream(T.stream_path(cand, view, q)) for q in train}
    grid = T.decision_grid(cand.step_s)
    scores = T.score_streams(streams, grid, "none", cand.win_s, cand.step_s, cand.score_from_s)
    cid, info = T.select(scores, target)
    chosen = {T.cfg_id(g): g for g in grid}[cid]
    # ---- final model on all training recordings
    model = T.train(cand, train)
    name = name or cand_name
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.joblib"
    import joblib
    joblib.dump(model, path)
    splits = EV.split_version()
    side = {
        "name": name, "created": dt.datetime.now().isoformat(timespec="seconds"),
        "candidate": {"name": cand.name, "model": cand.model, "params": dict(cand.params),
                      "prep": asdict(cand.prep), "label": asdict(cand.lab),
                      "win_s": cand.win_s, "step_s": cand.step_s, "key": cand.key(),
                      "calib": cand.calib.to_dict()},
        "prep": asdict(cand.prep), "win_s": cand.win_s, "step_s": cand.step_s,
        "trained_on": train, "n_train_windows": int(sum(len(T._windows(cand, r)[1]) for r in train)),
        "splits": splits, "code_hash": EV.code_hash(),
        "decision": layer_cfg(chosen),
        "decision_selection": {"cfg_id": cid, "grid_size": len(grid), "target_fa_per_min": target,
                               "adapt": "none", "procedure": "LORO over training recordings",
                               **info,
                               "per_recording": scores[scores["cfg_id"] == cid]
                               .drop(columns="cfg_id").to_dict(orient="records")},
        "quality": dict(Q.DEFAULTS),
        "calib": cand.calib.to_dict(),
        "warning": "software output only; never drive stimulation hardware",
    }
    path.with_suffix(".json").write_text(json.dumps(side, indent=2, default=str))
    # ---- round-trip check
    m2 = joblib.load(path)
    X, _ = T._windows(cand, train[0])
    assert np.array_equal(m2.predict_proba(X[:50]), model.predict_proba(X[:50]))
    return path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate")
    ap.add_argument("--train", nargs="+")
    ap.add_argument("--name")
    ap.add_argument("--target", type=float, default=1.0)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args(argv)
    if a.candidate:
        train = a.train
        if not train:
            fin = yaml.safe_load(FINAL.read_text())
            hits = [v for v in fin.values() if isinstance(v, dict) and v.get("candidate") == a.candidate]
            if not hits:
                raise SystemExit("no --train given and candidate not in final_decoder.yaml")
            train = hits[0]["train_recordings"]
        jobs = [(a.candidate, train, a.name)]
    else:
        fin = yaml.safe_load(FINAL.read_text())
        jobs = [(fin[k]["candidate"], fin[k]["train_recordings"], None)
                for k in ("primary", "secondary") if k in fin]
    for cand, train, name in jobs:
        p = export(cand, train, name, a.target, a.jobs)
        side = json.loads(p.with_suffix(".json").read_text())
        ds = side["decision_selection"]
        print(f"{p.name}: trained on {side['trained_on']} ({side['n_train_windows']} windows); "
              f"decision {ds['cfg_id']} (LORO hit {ds['inner_hit']:.2f}, FA/min {ds['inner_fa']:.2f}, "
              f"feasible={ds['feasible']})")


if __name__ == "__main__":
    main()
