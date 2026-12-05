# PROGRESS

Last updated: 2026-11-28 (orchestrator)

## Completed
- **Plan-mode investigation**: dataset inventory, acquisition analysis, literature review. Summary in PLAN.md §1.
- **Phase 1 foundation**
  - venv created (`.venv`, pinned `requirements.txt`): pyriemann 0.12, mne 1.13.2, sklearn 1.9.1,
    scipy 1.17.1, numpy 2.4.6.
  - `config/dataset.yaml` holds the recording IDs, blocks, schedule mapping and object flags.
    `config/raw_manifest.json` holds sha256 checksums of all 18 CSVs and 3 xlsx files.
  - `bci/io.py` handles CSV loading, glitch detection, and wall-clock-anchored ADC-grid
    reconstruction.
    - The first version used a sequential-dt rule. Read-latency jitter pairs made it produce
      phantom gaps, and the grid drifted up to 3.6 s ahead of the wall clock.
    - It was replaced with a step-from-dt rule constrained to within 1.5 samples of the wall clock.
      Measured drift is now ≤ 9.7 ms in every file.
    - Missing fraction is 2.2–2.5 % in blocks A/B and 0.17–0.27 % in C/D. Glitch rows: 0–32 per
      file.
  - `bci/labels.py` parses all three xlsx formats. Per-file label tracks match their schedules:
    10 MI trials per run, MI durations of 4 / 8 / 12 / 10 s, and recordings that run 1.0–4.1 s past
    the schedule end.
  - `DATA_SPLITS.json` v1 is frozen (sha256 ab480085…).
    - Locked test recordings: trial_10, long_6, s2_run04.
    - The other 15 are dev recordings.
  - `bci/preprocess.py` implements the causal SOS chain.
    - Verified that chunked and whole-signal filtering agree exactly (diff 0.0).
    - Verified causality: perturbing future samples changes nothing before t (diff 0.0).
    - Group delay is 82 ms at 10 Hz and 32 ms at 20 Hz for 8–30 Hz with order 4, a 0.5 Hz
      high-pass and a 60 Hz notch.
  - `bci/epochs.py` builds sustained and continuous windows.
    - Windows tolerate ≤ 3 % interpolated-gap samples. Requiring 0 % would lose about 30 % of
      block-A trials.
    - With 2 s windows and a 0.25 s step: 5966 dev windows, and 82 / 20 / 10 / 30 MI trials
      retained in blocks A / B / C / D.
- **Phase 1 status:** foundation complete.

- **Phase 3 methodology freeze (orchestrator)**
  - `bci/evaluate.py`: split loading with a hash check, locked-test guard, LORO / nested LORO /
    transfer engines, window, recording and trial metrics, block-level permutation test, result
    logging (config, seed, split hash, code hash, versions).
  - Model registry is `bci/models/__init__.py`; baselines are in `bci/models/baseline.py`.
  - Filter-bank support: `PrepConfig.bands`, band-major.
  - `tests/test_foundation.py`: 10 tests, all passing. They cover raw checksums, glitch handling,
    grid, labels, causal filter chunking and causality, split integrity, the fit spy, window purity,
    the permutation structure, and shuffled-label chance.
  - `scripts/10_offline.py` is the config-driven runner; it writes results, figures and markdown
    tables.
  - `scripts/05_leakage_demo.py` writes `reports/leakage_demo.md`. Random window splits inflate
    AUROC: within_A 0.63→0.73 and pooled 0.67→0.74 for log-var + sLDA.
- `reports/literature.md` has been written.

- **Phase 2 DONE (subagent B)**
  - Files: qc.py, viz.py, scripts 00–03, channel_quality.yaml.
  - Reports: inventory, label, qc and eda reports.
  - 15 QC tests pass.
- **Phase 4 CSP family DONE (subagent D)**
  - Files: csp.py, bandpower.py, mrcp.py, 20 tests, reports/csp_dev.md.
- **Phase 6 DONE (subagent E)**
  - Files: online/* (gridder, decoder, decision layers, metrics, replay, plots), scripts/20_replay.py,
    25 tests.
  - The gridder is bit-exact with io; the decoder matches offline windows to < 1e-9.
  - 0.4 ms per inference.
- **io fix (orchestrator):** single-channel C3 spikes are now masked.
  - Previously they reached up to 280 mV and rang through the filters.
  - Detection: 5-row local median deviation > 5 mV on one channel only; interpolation is
    per-channel.
  - Added `Recording.glitch`. The gridder mirrors this.
- **evaluate.py upgrades:**
  - Thresholds chosen on training OOF (inner LORO, Youden).
  - Parallel permutation test that returns the null distribution.
  - LRU dataset cache.
- Online `max_invalid_frac` = 0.03, matching the offline rule.
- Full suite: 84 tests pass.

## Current
- Phase 4 Riemannian (subagent C) still running.
- Next: the Phase 5 common-protocol comparison (`config/experiments/primary.yaml`, 38 experiments,
  296 runs).

## Pending
- Phases 4–9 per PLAN.md.

## Key findings so far
- **EDA (B, DEV only)**
  - **Block D:** consistent mu/low-beta ERD in 3/3 recordings at C3, CP3, Cz, C4, FC3 (CAR: g ≈ −0.8
    to −1.2). It is bilateral, not left-lateralised. ERD onset is about 0.8–0.9 s after the planned
    cue.
  - **Block A:** no reliable ERD. CP3 power *increases* during MI.
  - **Muscle-like power:** 20–118 Hz power INCREASES during MI in every block, largest at FC4/C4,
    with or without the object. This suggests muscle tension during MI, and the object is not the
    cause.
  - **Cue transient:** a uniform 0.5–4 Hz transient follows every cue (MI and rest), 0.7–1 s after
    it. Its sharpness implies the planned cue times are accurate to well under 1 s on average.
  - **Baseline confound:** the baseline rest comes early in the recording, and mu power drifts
    upward over time in A. This is a potential time confound; see the P6 no-baseline ablation.
  - **Channel quality:** C5 is bad in 13/18 recordings and is excluded globally. C3 is bridged to C5
    in trial_1–4. FC3 floats in trial_3.
- **CSP family (D, nested, dev-selected preprocessing so mildly optimistic), recording-level AUROC:**
  - within_D 0.89 ± 0.08 (permutation p = 0.005, the minimum for 200 permutations).
  - within_A 0.73.
  - pooled 0.75 (p = 0.005).
  - S1→S2 0.84 (trial-level 0.95), but balanced accuracy is 0.52 because of a threshold shift.
  - S2→S1 0.76.
  - object→no-object 0.79.
  - Causal ≈ zero-phase.
  - EMG-band control (30–45 Hz) is about 0.65–0.68, clearly below mu/beta but above chance.
- **CSP patterns:**
  - D: the top MI>rest component is concentrated at FC4/C4, which may reflect EMG. The ERD
    components are broad central and plausible.
  - A: patterns dominated by C5 and C3, which are not credible.
  - Decision: primary band 8–20 Hz and C5 excluded.
- Baseline log-var (8–30 Hz) + sLDA, 2 s windows, recording-level AUROC:
  - within D: 0.84 ± 0.04 (trial-level 0.97).
  - within A: 0.67.
  - pooled: 0.66.
  - S1→S2 transfer: 0.54, near chance, so there is a strong session / block shift.
- All files are unfiltered on disk. The "1–40 Hz filter" flag correlates only with a higher drop
  rate (about 244 Hz effective).
- The data falls into 4 blocks (A short+object, B long+object, C long without object, D session 2).
  The user confirmed that A and B had an object in the hand and C and D did not.

## Decisions log
- 2026-11-28: Locked test = last recording of blocks A, C and D (user-approved). Block B has only
  2 recordings, so none of its recordings is locked.
- 2026-11-28: Label lag L0 = +0.5 s, mi_skip = 1.0 s, rest_skip = 2.0 s, fixed a priori.
- 2026-11-28: Windows may contain ≤ 3 % interpolated-gap samples. This is an ablation item.
- 2026-11-28: Phase 5 primary protocol: C5 excluded globally; primary band 8–20 Hz; 8–30 Hz is
  secondary; 30–45 Hz is the EMG control. Rationale: the EDA shows ERD at 8–20 Hz and MI-related
  increases ≥ 20 Hz (muscle-like). Window 2 s; thresholds from training OOF.

## Failed approaches
- Sequential-dt grid reconstruction drifted up to 3.6 s; see Completed.

## Known bugs / blockers
- The live PiEEG test requires the Pi to be reachable and the user to be present (Phase 8).

## STATUS AT USAGE-LIMIT STOP (2026-11-28)
- **Phase 5 run.** Results are merged in `results/phase5_all.csv`, recording-level AUROC, DEV only.
  - Primary (8–20 Hz, without C5, 2 s windows):
    - ts_lr: A 0.75, CD 0.83, D 0.83, pooled 0.79, S1→S2 0.64.
    - csp_slda: A 0.69, CD 0.83, D 0.85, pooled 0.77, S1→S2 0.76.
  - 8–30 Hz is slightly better (csp: D 0.86, S1→S2 0.84).
  - 4 s windows: D 0.89–0.90.
  - EMG control (30–45 Hz): 0.62–0.71. Lower than mu/beta, but not at chance; in A it is close to the mu/beta score.
  - CAR is no better than no re-referencing. MDM and log-var/bandpower are weaker.
- **Failed and to re-run.** The P6 confound ablations (nobaseline, miskip2, zerophase) are missing from the
  results. Some shard logs contain errors; check `results/logs/p5_shard*.log`.
- **Phase 7** (subagent E): nested replay tuning is done (`reports/online_eval.md`). At a 1 FA/min target:
  - hit rate 0.83 in D, 0.68–0.72 in CD, 0.47 pooled;
  - offline AUROC does not predict online performance.
- **TODO**
  - Set `max_invalid_frac` to 0.03 in `bci/online/quality.py` DEFAULTS (default.yaml already has 0.03),
    then re-run 21_decision_tuning.
- **Next**
  1. Fix and re-run P6, and write `reports/offline_comparison.md` from `phase5_all.csv`.
  2. Choose the final candidate (likely csp or ts, 8–20 or 8–30 Hz, trained on C+D) and re-run Phase 7.
  3. Phase 8: live source and monitor; benchmark.
  4. Phase 9: independent reviewer, one locked-test run, final report.

## Session 2026-11-29
- **Phase 5 complete.** `reports/offline_comparison.md` is written.
  - The P6 crash was not reproducible. The runner is now hardened so that structurally empty views
    are skipped instead of crashing.
  - zsh word-splitting broke `--only`, so the experiments were run via bash.
- **Phase 7 re-run** with the shortlist (csp_8-20, ts_8-20, csp_8-30). Training excludes baseline rest,
  and the online `max_invalid_frac` is 0.03.
  - At 1 FA/min (nested, mean across recordings):
    - within_CD: csp_8-30 hit 0.75, FA/min 0.75, latency 5.2 s; csp_8-20 hit 0.65, FA/min 1.10,
      latency 5.9 s.
    - within_D: csp_8-30 hit 0.77; csp_8-20 0.63.
    - pooled: about 0.5.
  - Median bias adaptation does not help.
- **Final decoder pre-registered** in `config/final_decoder.yaml` before any access to the locked test.
- **Next:** Phase 8 (live integration, subagent E) and Phase 9 independent review (subagent F) run in
  parallel; then the single locked-test run; then the final report.

## PROJECT STATUS (2026-11-29): Phases 1–9 complete in software; live hardware validation pending
- **Independent review** (`reports/review.md`): every BLOCKER and MAJOR item is resolved
  (`reports/review_resolution.md`).
  - Hit/FA boundary bug fixed.
  - ERD-only CSP added; the pre-registration was amended to v2 before any access to the locked test.
  - Permutation tests were run on the actual configurations (p = 0.001).
  - Time-shift chance reference added.
- **Locked test, run once** (`results/final_test/`, LOCK created 2026-11-29 00:44). Primary
  csp_erd_8-20 on long_6 + s2_run04:
  - Online: 14/20 hits (0.70, 95 % CI 0.48–0.86); 0.23 FA/min (1 FA, CI 0.01–1.3); median latency
    3.9 s; joint p = 0.001 against the time-shift null.
  - Offline AUROC: s2_run04 0.94, long_6 0.76. trial_10 (block A) 0.50.
- **Final report:** `reports/final_report.md`.
- **Remaining** (needs the user and hardware):
  - the live PiEEG checklist (`reports/live_integration.md`);
  - a supervised end-to-end session;
  - optional per-session recalibration study;
  - putting the project under git.


## 2026-11-29: start-of-session calibration (user request)

**What was added**
- `bci/online/calibration.py`, with modes none / bias / align / align_bias. The modes are wired into the following:
  - the Decoder, which outputs a CALIBRATING state over the first 20 s;
  - tuning (`Candidate.calib`, `score_from`);
  - export (sidecar `calib`);
  - the live runner/monitor (calibration countdown, failure warning, Recalibrate button);
  - `31_live --calib-end`.
- Offline training alignment uses the real Decoder; a test confirms its W equals the live W. 103 tests pass.
- The default model in 31_live is now csp_erd_8-20 (it was csp_8-20, which did not match the pre-registered primary).

**Result** (`scripts/22_calibration_study.py`, `reports/calibration_study.md`; DEV only)
- Calibration did not help. It hurt CSP-ERD and was neutral for TS.
- The cause: the opening 20 s of rest is not representative of later rest, and the output drifts within each run.
- The default therefore stays uncalibrated.

## 2026-11-29: stimulation hook (user request)

The user supplied `../stim.py` (HHI via ESP32 + USB relay) and asked for it to be wired into the live process.

**What was added**
- `bci/online/stim_bridge.py`, with safety interlocks (see reports/live_integration.md).
- Runner and monitor integration, with ARM/DISARM controls and Esc/Space to disarm.
- `31_live.py --stim off|dry|real`.
- pyserial installed in the venv.

**Testing**
- 114 tests pass.
- A dry smoke test through the monitor fired only at GRIP onsets, and the refractory skip was logged.
- The real device was not opened or fired.

