"""Block-permutation tests for the PRE-REGISTERED primary configuration (review item M4).
DEV only. Permutes MI/rest at the schedule-segment level within each recording and refits the full
LORO pipeline (fixed preprocessing; preprocessing *selection* is not re-run, so p-values are
conditional on the chosen configuration)."""
import json, time
from bci import evaluate as ev, epochs as E
from bci.models import build

CH7 = ("FC4", "FC3", "CP3", "FCz", "C4", "Cz", "C3")
CFG = {"csp_erd_8-20": ("csp_erd_slda", {"n_components": 2}),
       "csp_8-20": ("csp_slda", {"n_components": 4})}
out = {}
t0 = time.time()
prep = E.PrepConfig(band=(8, 20), channels=CH7)
lab = E.LabelConfig(use_baseline=False)
X, m = ev.dataset(ev.dev_ids(), prep, 2.0, 0.5, lab)       # 0.5 s step for speed
for name, (model, params) in CFG.items():
    for view in ["within_D", "within_CD", "within_A"]:
        r = ev.permutation_test(build(model, **params), X, m, ev.view(view)["recordings"],
                                n_perm=1000, n_jobs=8)
        r.pop("null")
        out[f"{name}__{view}"] = r
        print(name, view, r, flush=True)
json.dump({"results": out, "n_perm": 1000, "step_s": 0.5, "runtime_s": time.time() - t0,
           "splits": ev.split_version(), "code_hash": ev.code_hash()},
          open(ev.ROOT / "results" / "permutation_primary.json", "w"), indent=2)
