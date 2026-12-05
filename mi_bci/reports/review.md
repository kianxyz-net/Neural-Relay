# Independent scientific review (Phase 9, Subagent F)

Date 2026-11-29. Read-only review of PLAN/SPEC/PROGRESS, DATA_SPLITS.json, config/, reports/, bci/, scripts/ and tests/. Nothing in results/ or models/ was written. The locked recordings (trial_10, long_6, s2_run04) were not loaded. The only checks run against them confirmed that they are excluded.

I ran three DEV-only re-analyses, which printed to stdout and wrote no files:
- (a) a chance-level null for the online hit rate, from the cached Phase 7 outer streams;
- (b) CSP patterns and an ERD-only/ERS-only ablation for the final 8–20 Hz C+D model;
- (c) a decomposition of the baseline ablation using the saved Phase 5 OOF files.

`pytest -q`: **92 passed in 12.4 s**.

## Executive summary

The leakage engineering is careful and largely correct.
- Every learned step is inside an sklearn estimator and refit per fold.
- Thresholds and decision parameters come from inner LORO only.
- Windows never cross recordings.
- The in-process caches are pure.
- The streaming gridder and decoder are tested to be bit-equivalent to the offline path and causal.
- I found no data-leakage bug.

The main weaknesses are in the **locked-test readiness**, **statistical interpretation** and **reproducibility**:

1. **The locked-test protocol cannot be executed as pre-registered.**
   - `scripts/90_final_test.py` does not exist.
   - No final model or decision configuration has been frozen: `models/` is empty, and `final_decoder.yaml` names no decision parameters.
   - The scoring span used in tuning (t > 15 s) differs from the span used by `replay.run`.
2. **Online hit rates have no chance reference.** A rate-matched circular-shift null gives hit rates of **0.34–0.45**, against the reported 0.60–0.77. Detection is above chance, but much less impressively than "0.65 hit rate" suggests.
3. **The 8–20 Hz band does not remove the FC4/C4 "MI > rest power" component.** In the final C+D CSP model, the MI>rest filter (FC4 39 %, C4 18 %) carries the largest LDA weight. ERD-only filters give within_CD AUROC 0.79 against 0.83 for all four filters. So "8–20 Hz excludes muscle" is overstated.
4. **Several report claims are misattributed or overstated.**
   - The cited permutation p-values come from other configurations.
   - The baseline ablation changes the test set, not only the training set.
   - The rationale for CSP as the final decoder rests on S1→S2 transfer, which is irrelevant to the C+D deployment and fragile across bands.
5. **There is no version control.** Phase 5 results carry four different code hashes, none equal to the current code.

None of these invalidates the DEV evidence for block D / C+D:
- AUROC is about 0.83.
- The ERD at CP3/C3/C4/Cz is plausible.
- Online detection is above chance.

They must be fixed or pre-registered before the single locked-test run.

---

## Prioritized issues

### BLOCKER

**B1. The locked-test harness and the frozen decoder do not exist.**
- **Evidence:**
  - `scripts/90_final_test.py` is absent. It is referenced at `bci/evaluate.py:59`, in SPEC.md (Splits) and at `config/final_decoder.yaml:20`.
  - `models/` is empty.
  - `final_decoder.yaml:11` only says the decision is "nested-selected on DEV". No layer type or parameters are frozen.
  - `scripts/25_export_model.py` (new, Phase 8) implements the right procedure (LORO over the training recordings, target 1.0, adapt none) but has not been run.
  - The `block_A: [trial_10]` entry ("model trained on all DEV recordings") does not specify a candidate, labels or decision layer.
- **Fix:**
  1. Run `25_export_model.py` for the primary and secondary candidates.
  2. Copy the chosen decision cfg_id and parameters, the model sha256, `code_hash` and the DATA_SPLITS sha into `final_decoder.yaml`, or into a `final_lock.json` that `final_decoder.yaml` references.
  3. Write `90_final_test.py`. It should:
     - load only the frozen artifacts;
     - assert their hashes;
     - call `load_locked_test(confirm="FINAL")`;
     - refuse to run twice, for example by writing `results/final_test/DONE`.
  4. Dry-run it on a DEV recording with the guard bypassed.
  5. Either fully specify the trial_10 model or drop trial_10 from the test.

**B2. There is no written locked-test analysis plan, and online scoring is inconsistent.**
- **Evidence:**
  - Tuning scores only t > 15 s: `bci/online/tuning.py:213` (`adapt_stream` drops t ≤ `CALIB_END_S`).
  - `bci/online/replay.py:124-127` (`run` → `M.evaluate`) scores from the first output, at about 7 s.
  - Running the frozen decoder through `20_replay.py` would therefore evaluate on a different span from the one its parameters were selected on. It would also count FAs in [7, 15] s.
  - No primary endpoint, success criterion, offline metric definition (`use_baseline`, threshold source) or CI method is pre-registered.
- **Fix:** Add a `locked_test.analysis` block to `final_decoder.yaml` before the run. It should contain:
  - **Primary endpoints:** event hit rate and FA/min, pooled over long_6 and s2_run04, scored for t > 15 s exactly as `FastScorer`/`count_events` do. Window AUROC on sustained windows is secondary.
  - **Offline labels:** `use_baseline=False`, or report both settings.
  - **Thresholds:** the window-level threshold from the training-LORO Youden threshold.
  - **Chance reference:** a circular-shift null for the hit rate (see M1).
  - **CIs:** Wilson or exact CIs over 20 episodes. For example, 13/20 gives 95 % CI 0.43–0.82, so overlap with the ~0.38 null is plausible. State this power limitation in advance.

### MAJOR

**M1. Online hit rates are reported without a chance level.**
- **Evidence:** `reports/online_eval.md` gives hit rate as an absolute number. A GRIP onset anywhere in [cue, rest cue + 2 s] (10–14 s in C/D) counts as a hit (`metrics.py:92-93`), so a decoder that fires at random at the observed rate scores well above 0.
- **My re-analysis:**
  - Method: cached outer streams, each fold's own chosen config, adapt none, target 1.0. The GRIP state sequence was circularly shifted by ≥60 s (200 shifts), which preserves the GRIP-onset rate and destroys alignment with the cues.

| candidate / view | observed hit | circular-shift null hit |
|---|---|---|
| csp_8-20 within_CD | 0.65 | 0.38 |
| csp_8-20 within_D | 0.63 | 0.34 |
| csp_8-30 within_CD | 0.75 | 0.40 |
| ts_8-20 within_CD | 0.65 | 0.43 |

  - In absolute terms, csp_8-20 within_CD scores 26/40 hits against a null mean of about 15/40.
  - Only 1 of 26 csp_8-20 within_CD hits had its onset in the grace period, so the grace period is not inflating the hit rate.
- **Fix:**
  - Add the null (hit rate and hit − null) to `online_eval.md`.
  - Pre-register it as the chance reference for the locked test (B2).
  - Optionally add a balanced event metric, for example hit rate minus the null at matched FA/min.

**M2. The final 8–20 Hz CSP still uses an FC4/C4 MI>rest component, the same topography as the EMG-like increase.**
- **Evidence:** I refit `csp_slda` (4 filters, 8–20 Hz, 7 channels, `use_baseline=False`) on long_4 and s2_run01–03, all DEV.

| CSP filter | eigenvalue | LDA coef | pattern energy |
|---|---|---|---|
| MI>rest 1 | 0.575 | **+1.92** | FC4 0.39, C4 0.18 |
| MI>rest 2 | 0.551 | +0.57 | diffuse |
| rest>MI 1 | 0.371 | −0.92 | CP3 0.63, C3 0.22 |
| rest>MI 2 | 0.334 | −1.47 | C4 0.61, CP3 0.18 |

  - Within_CD LORO AUROC:
    - all 4 filters: 0.830 (trial-level 0.909);
    - ERD-only (rest>MI): 0.787 ± 0.128;
    - ERS-only (MI>rest): 0.544 ± 0.136.
  - The same FC4 component dominates at 8–30 Hz (FC4 0.42) and at 20–30 Hz (FC4 0.70).
  - Compare `reports/eda_report.md` §6: the 20–118 Hz increases during MI are largest at FC4/C4.
  - So the band restriction alone does not ensure the decoder is "ERD-only". It could be ipsilateral surround ERS or low-frequency EMG leakage: the order-4 band-pass still passes a lot at 20–25 Hz. The rationale at `config/final_decoder.yaml:6-8` ("excludes ≥20 Hz where … muscle") overstates the protection.
- **Fix:** Before the test, either:
  - (a) keep csp_8-20, disclose this, and pre-register an ERD-only CSP variant as a sensitivity analysis on the locked test; or
  - (b) switch the primary to the ERD-only variant. That needs a DEV re-tune of its decision layer.

  In either case, publish the pattern figure of the frozen model.

**M3. The rationale for the final decoder uses evidence that does not match the deployment, and the DEV online evidence does not meet the target.**
- **Evidence:**
  - The rationale cites S1→S2 AUROC of 0.76 for CSP against 0.64 for TS.
  - The final model is trained on C+D, so the session 2 data are in the training set. The relevant views are within_CD and within_D. There, offline CSP and TS are equal (0.83 vs 0.83; 0.85 vs 0.83 in `offline_comparison.md` §1).
  - The CSP transfer advantage is band- and channel-fragile. S1→S2, CSP vs TS:
    - 8–13 Hz: 0.57 vs 0.56;
    - 13–20 Hz: 0.69 vs 0.73;
    - FBCSP: 0.60;
    - CSP with all 8 channels: 0.52.
  - It also rests on 3 test recordings and was selected post hoc across bands. The "mildly optimistic" disclosure is adequate for within-session numbers, where configurations differ by ≤0.03, but not for transfer claims, where the spread is 0.52–0.84.
  - Online within_CD, csp_8-20 / none / 1.0 has mean **FA/min 1.10 ± 1.03, above the 1.0 target**:
    - long_4: 1.94;
    - s2_run02: 2.01;
    - hit 0.65.
  - csp_8-30 is better on both hit rate and FA/min (0.75 / 0.75). ts_8-20 has 0.65 / 1.52.
- **Fix:**
  - Rewrite the rationale: choose 8–20 Hz for EMG conservatism, with the M2 caveat, and for equivalence within C+D.
  - State the realistic expected FA/min (about 1–2/min, with large between-recording variance).
  - Drop the transfer argument.
  - Changing the candidate is not required.

**M4. Permutation results are misattributed and incomplete.**
- **Evidence:**
  - `offline_comparison.md` Interpretation 1 cites p = 0.005 for within_D and pooled as support for the Phase 5 results.
  - Those tests were run on different configurations:
    - csp_dev §j: rcsp D-best, 8–30 Hz, 0.5 s step;
    - riemann_dev §h: ts_lr 8–30 Hz, 4 s, without C5/FC3, and fb_ts_lr.
  - No permutation test exists for:
    - any 8–20 Hz Phase 5 config;
    - within_CD;
    - the final decoder;
    - any online metric.
- **What the tests do and do not show:**
  - Valid: the tests use block (segment-level) permutation within recording with a full LORO refit (`evaluate.py:250-284`).
  - Not covered: preprocessing, band, channel and window selection.
  - Anti-conservative for the time-position confound: under `use_baseline=True`, the true labels correlate with time (a 60 s baseline at the start) more strongly than random segment permutations do.
  - Confound-blind: within_A is also p = 0.005, so "significant" here does not mean "MI".
- **Fix:**
  - Correct the text.
  - Run a block permutation for P1_csp_8-20 within_CD with `use_baseline=False`.
  - Use the M1 circular-shift null for the online metrics.
  - Report p as "≤ 1/201".

**M5. The baseline ablation is misinterpreted.**
- **Evidence:**
  - `scripts/10_offline.py:41` builds all windows, train and test, with the same `LabelConfig`. So `use_baseline=False` also removes baseline windows from scoring.
  - The report says the gain comes from "excluding the baseline rest from training" (`offline_comparison.md` §Interpretation 5).
  - Decomposition from the saved OOF files:
    - ts_lr within_A: 0.750 overall, 0.777 when the same predictions are scored without baseline windows, 0.809 with the nobaseline model. About half the gain is test-set composition.
    - Mean p(MI) in block A: baseline rest 0.49, inter-trial rest 0.39, MI 0.58. Early-recording rest looks MI-like.
    - C+D shows no effect (0.828 vs 0.830).
- **Fix:** Correct the text. State the implication: in block A the classifier output tracks a slow time or state trend, which further supports "block A is not MI evidence". In C+D baseline rest behaves like inter-trial rest.

**M6. Results are not reproducible to a code version.**
- **Evidence:**
  - The directory is not a git repository.
  - The `results/P*/meta.json` files carry four code hashes: feb84625c003 ×96, 4fc9be103427 ×92, dd4fc51ebfa7 ×74, ca148f25a1df ×12. The current `code_hash()` is fac5bd398227.
  - `code_hash` covers only `bci/`, not `scripts/` or configs (`evaluate.py:288-292`).
  - `results/phase5_all.csv` is not produced by any script.
  - Re-running `10_offline.py --config primary.yaml` overwrites the hand-written `reports/offline_comparison.md` with an auto-generated table (`10_offline.py:143-155`).
  - `results/online/meta.json` has no code hash or package versions.
  - Shard logs contain tracebacks (`results/logs/p5_shard0-2.log`, "No objects to concatenate"). These are the since-hardened empty-view crashes.
  - Mitigation: my independent re-run of csp 8–20 within_CD (no baseline) on current code gives 0.830, matching the reported 0.83.
- **Fix:**
  - Run `git init` and commit everything except data and caches before the locked test.
  - Extend `code_hash` to `scripts/` and `config/`.
  - Script the phase5_all merge.
  - Write the auto table to a separate file.
  - Add code hash and env to the online meta.
  - Optionally re-run the shortlisted P1/P6 configs on the frozen commit.

### MINOR

1. **Hit/FA boundary double count.** The hit window is closed at `h_end` (`metrics.py:93` `<= h_end`; `tuning.py:325` `<= self.h_end`), but the grace interval is half-open (`metrics.py:49,64,79`). A GRIP onset exactly at rest cue + 2 s therefore counts as both a hit and an FA. **Fix:** make the hit window `[cue, h_end)` in both implementations before freezing.
2. **`replay.splits()` does not verify the DATA_SPLITS hash** (`replay.py:29-34`). It also records the file sha256 under `splits_sha256`, which is a different quantity from the embedded `sha256`. **Fix:** use `evaluate.load_splits()`.
3. **The SPEC time-base rule is stale.** SPEC (Signal) describes the pure sequential rule, while `io.grid_indices` (`io.py:143-164`) adds wall-clock anchoring (tol 1.5 samples). **Fix:** update SPEC.
4. **Label-free QC used the locked recordings.** The C5 decision ("bad in 13/18") and the `cache/rec_{trial_10,long_6,s2_run04}_*.npz` caches come from loading the locked recordings in 00_inventory and 02_qc. This is label-free, so it is acceptable, but it should be disclosed in the final report.
5. **Planned statistics are not implemented.**
   - PLAN §5 requires bootstrap CIs across recordings and binomial chance thresholds; only mean ± SD is reported.
   - Trial-level AUROC is pooled across recordings (`evaluate.py:140-142`); it is not recording-level.
   - **Fix:** add these, at least for the final table.
6. **Inner decision tuning in within_D uses models trained on a single recording**, while the outer models are trained on two. This is a nested-design mismatch that likely makes the selected decision parameters conservative. It is fine for the final export (3 vs 4 recordings).
7. **The lag sweep is flat or slightly favours earlier labels** in D: lag −1.0 gives 0.921, +0.5 gives 0.910, +3 gives 0.845 (`csp_dev.md` §h). The labels cannot localise timing better than about 1–2 s. Say so; do not tune the lag.
8. **trial_6a/6b** are handled correctly as separate LORO groups with the same schedule. Optionally add a sensitivity analysis that leaves both out together.
9. **`online_eval.md` is stale.** Its header says "Candidates are provisional (Phase 5 still running)". The discussion says `max_invalid_frac = 0` and 16 % UNCERTAIN, while the tables show 11.1–12.5 % UNCERTAIN with 0.03. **Fix:** regenerate or edit.
10. **Train/deploy mismatch in artifact handling.**
    - The online quality gate (p2p > 250 µV, `max_bad_channels` 0) creates UNCERTAIN ticks, but training windows have no artifact rejection.
    - The planned "± artifact rejection" ablation (PLAN Phase 5) was not run.
    - This is negligible for C/D (0 % UNCERTAIN) but matters for A/B.
11. **Step-size rounding.** A step of 0.25 s is 62 samples, i.e. 0.248 s. The decision grid converts seconds to ticks with the nominal 0.25 (`tuning.py:227`). The effect is negligible; document it.
12. **The Python version is not pinned.** `pyproject` has `>=3.11` and the venv is 3.11. The packages are pinned correctly.
13. **The `ts_lr` C = 0.01 was selected by subagent C's nested runs on the same views** and then fixed for Phase 5. This is a meta-selection on DEV that is disclosed, and its effect is small.

---

## Checked and found OK

- **Every `.fit` call is inside folds.** This covers:
  - `evaluate._fit_predict` (`evaluate.py:165-168`) clones the estimator per fold.
  - Scalers, CSP filters, the TS reference (`MultiBandTangentSpace.fit`, `riemann.py:224-229`), MIBIF (`csp.py:222-234`), LDA shrinkage and Platt calibration are all inside pipelines.
  - The ArtifactRejector is fit on training-fold rest only (`02_qc.py:194`).
  - The Youden threshold comes from inner LORO on the training recordings (`evaluate.py:158-162, 186-187, 203-204`).
  - Decision tuning uses inner streams only (`tuning.tune_fold`, `tuning.py:370-388`), tested in `test_tuning.py:58,73`.
  - Re-centering references come from each recording's own label-free first 10 s; the schedule is used only to assert (`riemann.py:338-382`).
  - `calibration_scale` excludes windows overlapping the calibration span (`10_csp_dev.py:216-218`).
- **Caches.**
  - `_COV_CACHE` (`riemann.py:97-130`) memoises a pure per-window function. Its key holds shape, 12 strided samples and the estimator/reg/n_bands. Windows from different preprocessing configurations have different content, so they cannot collide. The re-centering path strips the index row before keying, which gives the same covariance as intended.
  - `_DATA_CACHE` (`evaluate.py:333-348`) is keyed on the full (recs, PrepConfig, win, step, LabelConfig, max_invalid) tuple.
  - No estimator mutates X in place.
- **Windowing.** Windows are cut per recording (`epochs.build`) and never cross recordings. Purity and validity use cumulative sums, the warm-up is enforced and there is no embargo issue (tested).
- **Locked-test exclusion.**
  - `assert_no_locked` is called in `loro_oof`, `transfer_oof`, `nested_loro_oof`, `tuning.train/make_stream/build_streams` and `25_export_model`.
  - `replay.guard` is in place, and the EDA excludes the locked recordings.
  - The split hash is verified in `evaluate.load_splits`.
  - All views contain only DEV recordings.
- **Labels.**
  - The xlsx parsing checks contiguity (`labels.py:59-62`).
  - The lag is added to both onset and offset.
  - TRANS_IN is [cue, cue + 1 s) and TRANS_OUT is [rest cue, rest cue + 2 s), which excludes the beta rebound.
  - UNKNOWN covers time after the schedule ends.
  - The first rest_skip of the baseline is excluded.
- **Cue transient.**
  - The 0.5–4 Hz transient peaks 0.7–1 s after the cue. Sustained MI starts at cue + 1.5 s, and the order-4 8 Hz high edge strongly attenuates < 4 Hz.
  - The miskip2 ablation leaves C/D unchanged (0.82–0.85).
  - Only 1/26 online hits occur in the grace period.
- **EMG controls.** The 30–45 Hz control reaches 0.62–0.71, and > 45 Hz is near chance in C/D, both below 8–20 Hz. Block A is treated as artefact-suspect, and its conclusions (`offline_comparison.md` §4, `csp_dev.md` §k) are appropriately cautious.
- **Drop rate.** It is class-balanced (2.25 vs 2.24 %, p = 0.97). Its confound with block is disclosed (`eda_report.md` §6).
- **Implementation correctness.**
  - CSP: the generalised eigenproblem is solved via range-restricted whitening, and the largest eigenvalue corresponds to MI. Filters are rows. Patterns follow Haufe, A = ΣWᵀ(WΣWᵀ)⁻¹ (`csp.py:100-150`, tested).
  - Covariances: the trace-scaled identity floor is correct (`riemann.py:86-89`). The tangent vector convention matches pyriemann (tested).
  - CausalFilter: `zi` is carried between calls, and its steady-state init is identical offline and online (`preprocess.py:62-91`, `decoder.py:79-86`). Chunk equivalence and causality are tested.
  - Gridder: it equals `io` on 5 real recordings under several chunkings (`test_online.py:59`).
  - Decoder: it matches offline continuous windows to < 1e-9, and the future-perturbation test passes.
  - Confusion matrix: `[[TN, FP], [FN, TP]]` with `labels=[0, 1]` and positive class MI (`evaluate.py:83-84`). The metric formulas are correct.
- **Event metrics.** They match SPEC, apart from minor item 1: one FA per maximal GRIP segment, rest minutes exclude grace, active-at-cue is not a hit, and the hit window is capped at the next cue. `FastScorer` equals `count_events` (tested).
- **Class imbalance and unequal recording lengths.** These are handled by recording-level AUROC and balanced accuracy as the primary summaries. The SD uses ddof = 1.
- **Tests and pins.** `pytest`: 92/92 pass. Seed 42 is recorded, and `requirements.txt` is fully pinned.

---

## MUST be resolved before the locked test

1. **B1.** Export and freeze the primary model and its decision configuration with hashes, write `90_final_test.py` with a run-once guard, dry-run it on DEV, and specify the trial_10 model or drop it.
2. **B2.** Pre-register the analysis plan in `final_decoder.yaml`:
   - primary and secondary endpoints;
   - scoring span t > 15 s, identical to tuning;
   - adapt none;
   - offline `use_baseline` setting and threshold source;
   - circular-shift chance null (M1);
   - exact or Wilson CIs and the n = 20 episode power caveat.
3. **M6.** Freeze the code with a git commit. Record the commit, `code_hash`, the `final_decoder.yaml` sha256 and the model sha256 in PROGRESS.md.
4. **Minor item 1.** Fix the hit/FA boundary double count before freezing, because it affects the locked-test metrics.
5. **M2.** Decide on the FC4/C4 MI>rest component: either pre-register an ERD-only sensitivity analysis or switch the primary. This cannot be added after the test.
6. **M3.** Correct the rationale in `final_decoder.yaml`, and state the expected FA/min (DEV outer mean 1.10/min, above target).

M1, M4, M5 and the remaining minor items must be corrected in the reports before the final report, but they do not change the locked-test run itself.
