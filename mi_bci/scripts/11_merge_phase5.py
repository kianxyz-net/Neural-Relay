"""Rebuild results/phase5_all.csv from results/P*__<view>/ (review item M6)."""
import glob, json
import numpy as np, pandas as pd
from bci import io

rows = []
for d in sorted(glob.glob(str(io.ROOT / "results" / "P*__*"))):
    m = json.load(open(d + "/metrics.json")); meta = json.load(open(d + "/meta.json"))
    eid, view = d.split("/")[-1].split("__")
    rl, rlt, pt = m["recording_level"], m.get("recording_level_tuned", {}), m.get("pooled_tuned", {})
    rows.append(dict(id=eid, view=view, auroc=rl["auroc_mean"], auroc_sd=rl["auroc_sd"],
                     trial_auroc=m["trial_level"]["auroc"], bacc05=rl["balanced_accuracy_mean"],
                     bacc_thr=rlt.get("balanced_accuracy_mean", np.nan),
                     spec_thr=rlt.get("specificity_mean", np.nan), sens_thr=rlt.get("recall_mean", np.nan),
                     fpr_thr_pooled=pt.get("fpr", np.nan), code_hash=meta.get("code_hash")))
pd.DataFrame(rows).to_csv(io.ROOT / "results" / "phase5_all.csv", index=False)
print(len(rows), "rows")
