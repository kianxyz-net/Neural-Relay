# Resolution of the independent review (reports/review.md)

Recorded by the orchestrator on 2026-11-29, BEFORE the single locked-test run.

| Item | Severity | Resolution |
|---|---|---|
| B1 – no frozen final-test artefacts | BLOCKER | `models/csp_erd_8-20.{joblib,json}` exported and frozen. `scripts/90_final_test.py` written with a run-once LOCK file, raw-checksum verification, a code/config snapshot (tar.gz + sha256) and model sha256s. A dry run on DEV recordings (`--dry-run long_4 s2_run03`) passed end to end (`results/final_test_dryrun/`). |
| B2 – no analysis plan; inconsistent scoring span | BLOCKER | `config/final_decoder.yaml` v2 pre-registers: endpoints, scoring span t > 15 s (identical to DEV tuning), offline threshold rule, Wilson / Poisson CIs, bootstrap trial-AUROC CI, and the chance reference. |
| Hit/FA boundary double count (`metrics.py`) | BUG | Hit window made half-open `[cue, rest_cue+2 s)`, consistent with the grace interval; same fix in the tuning fast scorer; regression test `test_onset_exactly_at_grace_end_is_fa_not_hit` added. Phase 7 re-run after the fix. |
| M1 – no chance level for online hit rates | MAJOR | Circular time-shift null (1000 shifts, ≥20 s) of the decoder's own state sequence, pooled over test recordings; p_hit, p_fa and p_joint are reported. |
| M2 – 8–20 Hz does not remove the FC4/C4 MI>rest component | MAJOR | Added the ERD-only CSP model (`csp_erd_slda`, power-decrease filters only). DEV evidence (`results/R_*`): within_D 0.84 (vs 0.84), within_CD 0.79 (vs 0.83), S1→S2 0.83 (vs 0.67), object→no-object 0.80 (vs 0.70). **Primary switched to csp_erd_8-20** (pre-registration v2); full CSP and 8–30 Hz kept as sensitivity analyses. |
| M3 – wrong rationale / unrealistic FA expectation | MAJOR | Rationale rewritten in final_decoder.yaml v2 with the DEV expectation stated: hit 0.60–0.80 at ~1.0–1.1 FA/min, latency 5–6 s. |
| M4 – permutation p misattributed | MAJOR | `scripts/12_permutation_primary.py`: 1000 block permutations on the actual 8–20 Hz configurations (`results/permutation_primary.json`). csp_erd_8-20: within_D 0.84, within_CD 0.79 — both p = 0.001. Block A is also p = 0.001, so significance does not exclude confounds; this is stated in the final report. |
| M5 – baseline ablation misread | MAJOR | Report text corrected: about half of the within_A gain comes from removing baseline windows from the test set. In block A, baseline rest is scored as MI-like; C+D are unaffected. Training without baseline is kept because the online detector should not learn the early-recording drift. |
| M6 – not reproducible to a code version | MAJOR | No git repository. Commits were not made without your consent. Instead, code hashes are recorded in every result, and the final test archives a full code/config snapshot with sha256. Added `scripts/11_merge_phase5.py` (rebuilds phase5_all.csv). The runner's default report was renamed to `offline_comparison_auto.md`, so it can no longer overwrite the hand-written `offline_comparison.md`. Recommendation: put the project under git. |
| Minor items | MINOR | Addressed in the final report text where applicable. |

Full test suite at locking time: 98 passed.
