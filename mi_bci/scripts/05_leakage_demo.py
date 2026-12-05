"""Documents score inflation from random window-level splits vs grouped (LORO) splits.
For documentation ONLY - random splits are never used for model selection."""
import time
import numpy as np
from sklearn.model_selection import StratifiedKFold
from bci import evaluate as ev, epochs as E
from bci.models import build

t0 = time.time()
rows = []
for view in ["within_A", "within_D", "pooled"]:
    ids = ev.view(view)["recordings"]
    X, m = ev.dataset(ev.dev_ids(), E.PrepConfig(), 2.0, 0.25)
    sel = m["rec_id"].isin(ids).to_numpy()
    Xs, ms = X[sel], m[sel].reset_index(drop=True)
    y = ms["label"].to_numpy()
    # grouped
    g = ev.summarize(ev.loro_oof(build("logvar_slda"), Xs, ms, ids))
    # random window-level 5-fold (LEAKY)
    p = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xs, y):
        mdl = build("logvar_slda").fit(Xs[tr], y[tr]); p[te] = mdl.predict_proba(Xs[te])[:, 1]
    r = ev.window_metrics(y, p)
    rows.append((view, g["pooled"]["auroc"], g["pooled"]["balanced_accuracy"], r["auroc"], r["balanced_accuracy"]))
lines = ["# Leakage-inflation demonstration (documentation only)", "",
         "Model: log-variance (8–30 Hz, causal) + shrinkage LDA, 2 s windows, 0.25 s step (87.5 % overlap). DEV recordings only.", "",
         "| View | Grouped LORO AUROC | Grouped LORO bal.acc | Random 5-fold AUROC (leaky) | Random 5-fold bal.acc (leaky) |",
         "|---|---|---|---|---|"]
for v, a, b, c, d in rows:
    lines.append(f"| {v} | {a:.3f} | {b:.3f} | {c:.3f} | {d:.3f} |")
lines += ["", "Random window-level splits put near-duplicate overlapping windows of the same trial into train and test, and let the model exploit recording-specific offsets. All project results use grouped (recording-level) splits.", f"", f"Runtime {time.time()-t0:.1f} s"]
open("reports/leakage_demo.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
