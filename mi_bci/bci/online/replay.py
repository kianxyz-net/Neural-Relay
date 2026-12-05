"""Replay a whole recording: source -> decoder -> logger -> metrics -> plots.

Locked test recordings (DATA_SPLITS.json ``locked_test``) are refused unless
``final_test=True``.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .. import io, labels as L
from ..epochs import PrepConfig, build as build_windows
from . import decision as D, metrics as M, plots
from .decoder import Decoder
from .logger import OutputLogger
from .sources import CsvReplaySource

ROOT = io.ROOT
SPLITS = ROOT / "DATA_SPLITS.json"
DEFAULT_CFG = ROOT / "config" / "online" / "default.yaml"


def splits() -> dict:
    return json.loads(SPLITS.read_text())


def locked() -> list[str]:
    return list(splits()["locked_test"])


def guard(rec_id: str, final_test: bool = False):
    if rec_id in locked() and not final_test:
        raise PermissionError(f"{rec_id} is a locked test recording; pass final_test=True "
                              "(--final-test) only in the final evaluation")


def load_config(path=DEFAULT_CFG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def decision_cfg(cfg: dict, name: str | None) -> dict:
    if name in (None, "default", "fsm"):
        return cfg["decision"]
    if name in cfg.get("alternatives", {}):
        return cfg["alternatives"][name]
    p = Path(name)
    if p.exists():
        with open(p) as f:
            return yaml.safe_load(f)
    raise KeyError(name)


# ---------------------------------------------------------------------- quick model (smoke)
def quick_model(exclude: list[str], prep: PrepConfig = PrepConfig(), win_s: float = 2.0,
                train_step_s: float = 0.5):
    """Covariances(oas) + TangentSpace + LogisticRegression on sustained windows from DEV
    recordings, excluding ``exclude`` and the locked test. Untuned smoke-test model."""
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    train = [r for r in splits()["dev"] if r not in set(exclude) | set(locked())]
    X, meta = build_windows(train, prep, win_s, train_step_s, mode="sustained")
    mdl = make_pipeline(Covariances("oas"), TangentSpace(), LogisticRegression(max_iter=2000))
    mdl.fit(X, meta["label"].to_numpy())
    side = {"prep": asdict(prep), "win_s": win_s, "train_step_s": train_step_s,
            "trained_on": train, "n_train": int(len(X)), "model": "cov_oas+ts+lr (quick)"}
    return mdl, side


def save_model(mdl, side: dict, path: Path):
    import joblib
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(mdl, path)
    path.with_suffix(".json").write_text(json.dumps(side, indent=2))


def load_model(path: Path):
    import joblib
    path = Path(path)
    side = json.loads(path.with_suffix(".json").read_text())
    return joblib.load(path), side


def prep_from_side(side: dict) -> PrepConfig:
    d = dict(side["prep"])
    for k in ("band", "channels", "bands"):
        if d.get(k) is not None:
            d[k] = tuple(tuple(b) for b in d[k]) if k == "bands" else tuple(d[k])
    return PrepConfig(**d)


# ---------------------------------------------------------------------- replay
def run(rec_id: str, model, prep: PrepConfig, win_s: float, cfg: dict, dec_cfg: dict,
        out_dir: Path, chunk="realistic", seed: int = 42, realtime: bool = False,
        final_test: bool = False, make_plot: bool = True) -> dict:
    guard(rec_id, final_test)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    step_s = float(cfg["step_s"])
    layer = D.build(dec_cfg)
    dec = Decoder(model, prep, win_s, step_s, quality=cfg.get("quality"), decision=layer,
                  warmup_s=cfg.get("warmup_s", 5.0), buffer_s=cfg.get("buffer_s", 6.0))
    src = CsvReplaySource(rec_id, chunk=chunk, realtime=realtime, seed=seed)
    t0 = time.perf_counter()
    n_rows = 0
    with OutputLogger(out_dir) as log:
        while (r := src.read()) is not None:
            n_rows += r[1].size
            log.log(dec.push(*r))
        log.log(dec.finalize())
        df = log.close()
    wall = time.perf_counter() - t0
    # ---- labels joined only now, after the run ----
    n_grid = dec.n_grid
    track = L.label_track(rec_id, n_grid)
    df["p_smooth"] = pd.to_numeric(df["p_smooth"], errors="coerce")
    res = M.evaluate(df, track, step_s, grace_s=cfg.get("grace_s", 2.0),
                     contam_pad_s=cfg.get("contam_pad_s", 2.0))
    pub = M.public(res)
    pub.update({"rec_id": rec_id, "replay_wall_s": wall, "recording_s": n_grid / io.FS,
                "replay_speed_x": (n_grid / io.FS) / wall, "raw_rows": n_rows,
                "grid_samples": n_grid, "gridder": dec.gridder.stats,
                "gridder_lookahead_rows": dec.lookahead_rows, "decision": dec_cfg,
                "step_s": step_s, "win_s": win_s, "chunk": chunk, "seed": seed,
                "splits_version": splits()["version"], "splits_sha256": io.sha256(SPLITS)})
    (out_dir / "metrics.json").write_text(json.dumps(pub, indent=2, default=str))
    res["_episodes"].to_csv(out_dir / "episodes.csv", index=False) if len(res["_episodes"]) \
        else None
    pd.DataFrame(res["_fa"]).to_csv(out_dir / "false_activations.csv", index=False)
    if make_plot:
        (out_dir / "figures").mkdir(exist_ok=True)
        plots.timeline(df, track, res, out_dir / "figures" / f"timeline_{rec_id}.png",
                       title=f"{rec_id} [{dec_cfg.get('type')}]", on_thr=layer.on_threshold,
                       off_thr=layer.off_threshold, step_s=step_s)
    return pub
