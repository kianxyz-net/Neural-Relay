# EEG Motor Imagery Decoder — Master Implementation Plan

## Context
- **Participant and hardware:** one participant, 8-channel PiEEG (ADS1299). Two classes: rest (0) and imagined grip (1, the positive class).
- **Objective:**
  - A physiologically meaningful, leakage-free comparison of Riemannian tangent-space/MDM against CSP+LDA, plus simple baselines.
  - Then a causal, asynchronous detector, validated by replaying recordings and finally connected to live PiEEG with a simple monitor.
  - Output is software-only: no stimulation hardware.
- **Not the objective:** peak offline accuracy.
- **When this plan is approved, copy it to `PLAN.md` in the project root.**

## 1. Verified facts from plan-mode investigation

### Acquisition
- The CSVs were written by `pieeg-server --record` on the Pi. Its source is not on this Mac.
  - `~/pieeg-mi-recorder` was **not** used. Its `mirecorder/eeg_client.py` (WebSocket client for the server on :1616) and `pi/pi_clock_server.py` can be reused for live mode.
- **File format:**
  - Header is `timestamp,ch1..ch16`, but only 8 values are stored per row.
  - Channel order: ch1..8 = FC4, FC3, CP3, FCz, C4, Cz, C5, C3.
- **Electrical setup:**
  - Reference is the right mastoid (SRB1). Bias is the left mastoid.
  - Gain is 1; values are µV with an exact step of 0.53644 µV per code (PiEEG-changes.md).
  - Mains is 60 Hz.
- **Timestamps:** Pi `time.time()`, one per sample, 250 SPS nominal.

### Filtering
- **No file is filtered on disk, including Session 1.**
  - Every value lies on the ADC code grid.
  - There is no 1 Hz roll-off and no 40 Hz roll-off.
  - So the reported 1–40 Hz filter affected only the live stream.
- Consequence: a single preprocessing chain is valid for all files.

### Timing
- Files recorded with "filter on" run at about **244 Hz effective**, with about 2.3% of samples dropped and gaps up to 86 ms.
- The no-filter files and Session 2 runs run at about 249.5 Hz with about 0.2% dropped.
- Consequences:
  - Resample by timestamp onto a uniform 250 Hz grid, with a validity mask.
  - The drop rate is a confound to check, because it coincides with blocks.

### Glitch rows
- 2–32 corrupted single rows per file: values of ±4.5e6, ±2.25e6 or ±1.12e6, or channels shifted by one position.
- They must be masked.

### Labels
- There are no markers. Spoken cues came from the planned xlsx schedules, whose "actual cue time" columns are empty.
- The user confirmed that recording start equals schedule t=0.
- Each recording runs 1–4 s longer than its schedule. That means about ±2–4 s of alignment uncertainty, plus reaction time.
- **Mapping, confirmed by the user:**
  - `trial_N` / `trail_N` → Manual schedule run N. Both recordings of trial 6 map to run 6.
  - `*_elongated*` → Longer schedule run N.
  - `runNN_sesh2` → Extended set 3 run NN.

### Recording blocks
Order is by file timestamp. Only C and D had no object; every other "trial" file had an object in the hand.

| Block | Files | Schedule | MI / rest | ~MI trials | Object |
|---|---|---|---|---|---|
| A short | trial_1, trial_2, trial_3, trail_4, trial_5, trail_6, trial_6_2, trial_8_cube_flat, trial_9_cube_flat, trial_10 | Manual 1–6, 6, 8–10 | 4 s / 4–8 s | 100 | yes |
| B long | trial_2_elongated_flat, trial_3_elongated | Longer 2, 3 | 8 s / 10–16 s | 20 | yes |
| C long, no object | trial_4_elongated_nofilter_noobject_palmdown, trial_6_elongated_nofilter_noobject_palmdown | Longer 4, 6 | 8 s / 10–16 s | 20 | no |
| D Session 2 (re-gelled about 2 h later) | run01_sesh2_noobject, run02_sesh2, run03_sesh2, run04_sesh2 | Extended 01–04 | 12/10 s / 12–24 s | 40 | no |

### Recording relationships
- `trail_6` and `trial_6_2` are distinct, non-overlapping recordings 4 minutes apart. Both are kept.
- No file duplicates another.
- The `~/Downloads` copies are byte-identical.
- `~/Downloads/pieeg_20261128_131152.csv` is a 19 s setup test and is excluded.

### Channel quality (inventory; final verdicts come from QC rules)
- C5 (ch7) is bad in 9 of 18 files.
- FC3 (ch2) is bad in trial_2. In trial_3 it is floating at about +187 mV.
- C3 (ch8) tracks C5 in trials 1–4 (r ≈ 0.9). This suggests a bridge or shared bad contact.
- There is a strong common mode: inter-channel correlation is 0.7–0.95.
- run04 and trial_6_elongated are the cleanest files.

### Scale
- About 180 MI trials in total, and about 40 in Session 2.
- Windows overlap heavily, so they are not independent examples.

### Literature anchors (full notes go to `reports/literature.md`)
- ERD/ERS: Pfurtscheller & Lopes da Silva 1999.
- Ofner 2017: low-frequency MRCP features, sLDA, about 73% MI-vs-rest, non-causal pipeline.
- Regularized CSP: Lotte & Guan 2011. FBCSP: Ang 2008/2012.
- Patterns versus filters: Blankertz 2008; Haufe 2014.
- MDM and tangent space: Barachant 2012/2013. Re-centering: Zanini 2018. RPA: Rodrigues 2019. Euclidean alignment: He & Wu 2020.
- Shrinkage LDA: Blankertz 2011.
- Self-paced decoding with dwell and refractory: Scherer 2008. Low-frequency brain switch: Mason & Birch 2000. Beta-rebound switch: Pfurtscheller & Solis-Escalante 2009.
- EMG contamination: Goncharova 2003; Muthukumaraswamy 2013.
- Small-n cross-validation error: Varoquaux 2018. Block-design confound: Li 2021. Chance levels: Combrisson & Jerbi 2015.
- Surface Laplacian and CAR: McFarland 1997.
- EEGNet: Lawhern 2018.

## 2. Key decisions
1. **Time base.** Resample every file by timestamp to a uniform 250 Hz grid.
   - Linearly interpolate gaps of 3 samples or fewer.
   - Mask longer gaps and glitch rows as invalid. Windows that touch invalid samples are dropped and counted in the rejection accounting.
2. **Label track.** Each sample gets one of: REST, MI, TRANS_IN, TRANS_OUT, BASELINE, UNKNOWN.
   - A fixed a-priori lag of L0 = +0.5 s accounts for spoken-cue reaction time.
   - Sustained MI is [cue + 1.0 s, MI end].
   - Sustained rest is [rest cue + 2.0 s, next cue], which excludes the beta rebound.
   - **Lag sensitivity** is reported for L ∈ {−1, 0, 0.5, 1, 2, 3} s. The lag is never tuned on test data.
   - Label confidence is "planned-cue, unverified" for every file.
3. **Blocks, not two sessions.** Analysis uses blocks A, B, C and D.
   - "Session 1" means A+B+C (object present in A+B).
   - "Session 2" means D.
   - The A+B versus C+D contrast is the main test of object or muscle contamination.
4. **Deployment preprocessing is causal.** The chain is DC removal → 60 Hz notch → 4th-order Butterworth SOS band-pass, using `sosfilt` with carried-over state and a 5 s warm-up.
   - Zero-phase `sosfiltfilt` is used only as a comparison.
   - Models selected for online use are trained on causally filtered data.
5. **Reference.** Compare three options: native mastoid reference, CAR over good channels, and a C3 Laplacian (C3 − mean of FC3, CP3, C5, Cz, using good channels only).
   - The comparison is part of the experiments, not assumed.
6. **ICA.** Not applied by default: 8 dense central channels and no EOG/EMG reference. It is explored only as a diagnostic.
7. **Final test (user-approved).** `trial_10`, `trial_6_elongated_nofilter_noobject_palmdown` and `run04_sesh2` are locked.
   - All development uses the other 15 recordings.
   - The locked test is run once, in Phase 9.
   - A newly recorded session, collected with markers through pieeg-mi-recorder, is recommended as the true out-of-sample test.
8. **Libraries.** Use established implementations rather than writing my own: pyriemann (Covariances, TangentSpace, MDM, transfer and re-centering), mne (CSP, plotting helpers) and sklearn (LDA with shrinkage, LR, SVM, Pipeline, GroupKFold).
   - Each is wrapped so that every learned step is refit inside each CV fold.

## 3. Project layout
Raw data stays untouched at `~/Desktop/decoder_eeg/*.csv|xlsx`. New code goes in `~/Desktop/decoder_eeg/mi_bci/`:

```
PLAN.md  PROGRESS.md  EXPERIMENTS.md  SPEC.md  DATA_SPLITS.json   # persistent mgmt files
requirements.txt (pinned) .venv/  pyproject.toml
config/dataset.yaml            # inventory: file→block, schedule run, object flag, sha256, fs, n, issues, label confidence
config/channel_quality.yaml    # rule-derived per-file channel verdicts
config/preprocess/*.yaml  config/experiments/*.yaml  config/online/*.yaml
bci/io.py          # load CSV, glitch mask, timestamp resample, validity mask, checksum guard
bci/labels.py      # xlsx → label track; lag param
bci/qc.py          # channel + window quality metrics/rules (offline & online-reusable)
bci/preprocess.py  # causal/zero-phase filters, notch, references
bci/epochs.py      # sustained epochs, sliding windows, group ids, embargo
bci/features.py    # bandpower, relative/baseline-normalised BP, log-var, MRCP
bci/models/riemann.py  csp.py  bandpower.py  mrcp.py  (sklearn Pipelines; registry)
bci/evaluate.py    # grouped/nested CV, metrics, block permutation, comparison tables
bci/viz.py         # shared plotting (8-electrode schematic topo, timelines)
bci/online/sources.py  # FileSource, ReplaySource(realtime/fast, jitter), LiveSource(WebSocket)
bci/online/buffer.py filters.py quality.py decoder.py decision.py metrics.py logger.py
bci/online/monitor/    # minimal FastAPI+WebSocket browser dashboard
scripts/00_inventory.py 01_labels.py 02_qc.py 03_eda.py 10_offline.py 11_ablation.py
        12_cross_block.py 20_replay.py 21_decision_tuning.py 30_benchmark.py 31_live.py 90_final_test.py
results/<exp_id>/  figures/  reports/  models/   cache/ (fold-independent only: resampled signals, label tracks)
tests/
```
- `DATA_SPLITS.json` is versioned (`version`, `sha256`, `created`). Every result records the split version.
- `EXPERIMENTS.md` is generated from `results/*/meta.json` plus written conclusions.
- Each meta file records: id, motivation, data version, splits, preprocessing, channels, features, model, seed, metrics, runtime and git-free code hash.
- Only fold-independent artifacts are cached. Nothing learned is cached across folds.

## 4. Shared specification (SPEC.md, written before any model work)
- **Signal arrays:** float64 µV, shape `(8, n)`, fs = 250. Channel order is always ch1..ch8. Excluded channels are handled by a boolean mask plus subset index, never by reordering.
- **Labels:** 0 = rest, 1 = MI. Confusion matrix convention:
  - TN: rest classified as rest.
  - FP: rest classified as MI.
  - FN: MI classified as rest.
  - TP: MI classified as MI.
- **Window record:** `X (n_win, n_ch, n_samp)`, plus a metadata DataFrame with columns rec_id, block, session, trial_idx, t_start, t_end, label, label_purity, valid, artifact flags.
- **Model contract:** an sklearn estimator with `fit(X, y)` and `predict_proba(X)[:, 1]`, built from the registry by a config dict.
- **Online contract:**
  - `Source.read() -> (samples (8, k) µV, timestamps (k,))`.
  - `Decoder.push(...) -> list[Output(t, p_raw, p_smooth, state ∈ {REST, CANDIDATE, GRIP, UNCERTAIN}, quality, latency_ms)]`.
  - The decoder never sees labels.
- **Window-level metrics:** the full list from the spec (raw and normalized CM, acc, bal-acc, precision, recall, specificity, F1, FPR, FNR, AUROC, ROC and PR curves), reported per recording, per block, pooled, and as mean ± SD across recordings.
- **Event-level definitions (online):**
  - An **MI episode** runs from MI cue to rest cue.
  - A **hit** is entering GRIP during [cue, rest cue + 2 s grace].
  - **Detection latency** is GRIP onset minus cue. It is cue-relative, not intention-relative.
  - A **false activation** is a contiguous GRIP segment starting during REST outside the grace period. It counts once, regardless of how long it lasts. Its duration is reported separately.
  - **Deactivation latency** is leaving GRIP minus rest cue.
  - Also reported:
    - FP windows versus FA events, kept separate.
    - FA per minute of rest.
    - Number of unwanted transitions.
    - Prediction stability (state flips per minute).
    - Percentage of time UNCERTAIN.
    - Performance inside versus outside contaminated periods.
    - End-to-end compute latency and CPU/RAM use.

## 5. Splits and validation
- **The group is a recording.** Windows never cross groups.
- **Development (15 recordings):** nested leave-one-recording-out (LORO).
  - The outer fold gives the score.
  - The inner LORO tunes hyperparameters, band, window, threshold, calibration and smoothing.
- **Planned evaluation views**, each limited to development recordings:
  - (i) Within A.
  - (ii) Within B+C. This group is small and is reported as exploratory.
  - (iii) Within D. With 3 development runs this gives 3 folds; flagged as low-n.
  - (iv) Pooled.
  - (v) Train A+B+C, test D.
  - (vi) Train D, test A+B+C.
  - (vii) Views (v) and (vi) with per-recording Riemannian re-centering or Euclidean alignment. The reference matrix uses only the first 20 s (or 60 s) BASELINE rest of each target recording, which is online-feasible because it comes from a calibration period.
- **Statistics:**
  - Recording-level means with bootstrap CIs across recordings.
  - Block-preserving permutation test: labels are permuted at the trial-segment level within each recording and the whole pipeline is refit, ≥ 500–1000 permutations. This runs only for the shortlisted models, to bound compute.
  - Binomial chance thresholds at the trial count.
- **Leakage-inflation demo:** a random window-level split is run and reported only to document how much it inflates scores.

## 6. Phases, parallelism and completion criteria
Phases 1–2 were largely carried out during planning. Implementation turns them into reproducible scripts.

**Phase 1: Foundation, inventory, labels.** Orchestrator only, sequential.
- Tasks:
  - Create the venv and pin requirements.
  - Write the persistent management files and SPEC.md.
  - Write `io.py`, `labels.py`, `dataset.yaml`, the checksum manifest, `scripts/00–01` and their tests.
  - Produce the label-track overlay plots for all 18 files.
- Done when:
  - Inventory report fields are complete.
  - Every file loads with its glitch and gap counts matching the plan-mode numbers.
  - The fraction of MI time in each label track matches its schedule.
  - pytest passes.
  - Raw checksums are unchanged.

**Phase 2: QC, EDA, literature notes.** Subagent B (QC/EDA), with the orchestrator writing `reports/literature.md`.
- Tasks:
  - Objective channel and window rules, producing `channel_quality.yaml`.
  - Per-trial and per-block QC report.
  - The EDA figure set from spec §7: raw, PSD, spectrogram, correlation and covariance, amplitude and band-power distributions, cue-locked ERD/ERS at C3, CP3, Cz and C4 (each reference), and MRCP for C/D.
  - **EMG/object audit:** class differences in 30–45 Hz and 70–118 Hz power, topography, sign of the effect, cue-onset transients, A+B versus C+D comparison, and rejection rate per class.
- Done when:
  - The rules are reproducible from config.
  - Reports exist.
  - Descriptive ERD presence or absence is stated per block.

**Phase 3: Methodology freeze.** Orchestrator.
- Tasks:
  - Write `preprocess.py`, `epochs.py`, `evaluate.py`, the model registry skeleton and `DATA_SPLITS.json` v1.
  - Tests: group disjointness, embargo, refit-per-fold (fit spy), causality (impulse test), and agreement between causal-offline and streaming outputs.
- Done when:
  - Tests pass.
  - A dummy model gives chance-level shuffled-label CV.
  - The splits are hashed and committed to the docs.

**Phase 4: Parallel classifiers.** Subagents C and D concurrently; the orchestrator integrates.
- **C, Riemannian** (`models/riemann.py`):
  - Covariance estimators: scm, lwf, oas.
  - MDM.
  - Tangent space + LR, sLDA or linear SVM.
  - Filter-bank covariances.
  - Re-centering, Euclidean alignment.
  - Eigenvalue floor and condition-number logging.
- **D, CSP family** (`models/csp.py`, `bandpower.py`, `mrcp.py`):
  - CSP (1–3 pairs) + LDA or sLDA.
  - Regularized CSP.
  - FBCSP (4 Hz bands from 4–40 Hz, with feature selection inside the fold).
  - Bandpower, relative bandpower and baseline-normalized bandpower with sLDA or LR.
  - MRCP sLDA (C/D only).
  - CSP pattern plots.
- Done when each model passes registry tests and runs LORO on Block D in under 1 minute.

**Phase 5: Offline evaluation and targeted ablations.** Orchestrator runs; C and D assist.
- Primary comparison over views (i)–(vii).
- Targeted ablations:
  - Bands 8–13, 13–20, 20–30, 8–30 and 1–40 Hz.
  - Windows 0.5–4 s, capped by state length (3 s maximum in A).
  - Transition exclusions.
  - ± ch2, ± ch7.
  - All good channels versus left sensorimotor channels.
  - ± artifact rejection.
  - ± baseline normalization.
  - Reference type.
  - Label-lag sensitivity.
  - EMG-band-only control model.
- No exhaustive grid search: small grids, guided by the EDA.
- Outputs: `reports/offline_comparison.md` with every listed metric and plot, plus the shortlist of models.
- Done when:
  - Permutation tests are done for the shortlist.
  - Confound analysis is written up (EMG band, drop rate, cue transients, block effects).

**Phase 6: Causal streaming architecture.** Subagent E.
- Its design can start in parallel with Phase 4.
- Components:
  - Sources: file, replay at 1× or fast speed with realistic chunking and jitter, and live.
  - Integrity checks.
  - Ring buffer of 6 s or more.
  - Stateful SOS filters with warm-up.
  - Online QC with a channel mask or abstain.
  - Windowing every 100, 200, 250 or 500 ms.
  - Inference.
  - Optional Platt calibration fitted on inner-fold out-of-fold scores.
- Done when the replay output equals the offline causal-pipeline output on the same recording (max abs difference < 1e-9), and no future sample is accessed (enforced by a test).

**Phase 7: Replay evaluation and decision tuning.** Subagent E with the orchestrator.
- Decision rules compared:
  - Raw threshold.
  - Moving average and EMA.
  - Majority vote and median.
  - Hysteresis + dwell + refractory, as an FSM with an UNCERTAIN state.
  - 2-state HMM forward filter.
  - CUSUM evidence accumulation.
- Adaptive baseline: fixed calibration baseline versus updating only during confident clean REST.
- Tuning uses the inner LORO on development recordings, objective: maximize hit rate subject to FA/min ≤ target, with the target chosen from the trade-off curve.
- Whole recordings are evaluated, including transitions.
- Timeline plots per recording: instruction state, raw and smoothed probability, on/off thresholds, state, rejection and UNCERTAIN spans, detections and latencies.
- Analysis of offline-high/online-poor cases.
- Done when trade-off curves (FA/min versus latency versus hit rate) and the event-level metric table exist.

**Phase 8: Live PiEEG integration and monitor.** Subagent E, plus orchestrator review.
- Live source:
  - Reuse `pieeg-mi-recorder/mirecorder/eeg_client.py` and the clock model.
  - Verify the server's raw/filter flag (refuse filtered streams, as in `TIMING_AND_SYNC.md`).
  - Log timestamped predictions.
- Minimal browser monitor (FastAPI + WebSocket), showing:
  - EEG traces.
  - Per-channel quality.
  - p_raw and p_smooth.
  - State and confidence.
  - Artifact warnings.
  - Connection status.
  - Sample and inference latency.
  - A record button.
- Benchmark inference cost on the Mac, and on the Pi if it is reachable.
  - Expected: tangent space + LR on 8×500 samples takes under 1 ms, so the Pi is feasible. The decision is driven by the measurement.
- **Software output only:** no stimulation and no hardware writes.
- Done when:
  - The monitor works against a replay-backed fake server.
  - Live connection is tested under human supervision. **This is a hardware step that requires the user.**

**Phase 9: Independent review, locked test, report.** Subagent F (read-only, fresh context), then the orchestrator.
- Review scope: leakage (audit every `fit`), splits, statistics, the confound and EMG audit, rejection accounting, causality and reproducibility.
- Resolve the findings, then run `90_final_test.py` exactly once on the three locked recordings, for both offline and replay views.
- `reports/final_report.md` covers every question in spec §21:
  - The expected FA/min and latency, with CIs.
  - Limitations.
  - Recommendations for future data collection: pieeg-mi-recorder markers, EMG, randomized durations, more runs, cue logging, and fixing the drop rate.
  - A final decoder is recommended only if the results support it.

**Concurrency and ownership**
- At most 4 agents run at once. Subagents use effort medium; the orchestrator uses high.
- The orchestrator owns SPEC, `io`, `labels`, `preprocess`, `epochs`, `evaluate`, config and the split files. Agents request changes to these files and never edit them.
- Each agent owns its own modules:
  - B: `qc.py`, `viz.py`, scripts 02–03.
  - C: `riemann.py`.
  - D: `csp.py`, `bandpower.py`, `mrcp.py`.
  - E: `online/*` and scripts 20–31.
  - F: read-only.
- Every agent appends its findings to PROGRESS.md through the orchestrator.

## 7. Fallbacks if decoding is weak
Investigate in this order:
1. Label lag and alignment (lag sweep, ERD-onset latency).
2. Scaling and sample-rate sanity.
3. Channel mapping: are lateralization and sign plausible?
4. Reference choice.
5. Narrower subject-specific bands (inner-fold selection).
6. Longer windows in blocks C/D.
7. Beta-rebound "brain switch" detection (Pfurtscheller & Solis-Escalante 2009).
8. MRCP features.
9. Simpler models.

If D shows no reliable ERD, conclude honestly and give recommendations for data collection. Never fabricate success.

## 8. Compute estimate
- About 1.1 M samples × 8 channels in total, roughly 70 MB as float64.
- One LORO run of tangent space or CSP takes seconds.
- Ablations take about 1 hour of CPU in total.
- Permutation tests on 3–4 shortlisted models take about 1–2 hours.
- Replay runs faster than real time.
- EEGNet is attempted only if the linear models show learnable signal. It runs on CPU and takes minutes.

## 9. Open items / blockers
- The `pieeg-server` source is on the Pi, not this Mac. Live mode depends on the Pi being reachable, and the hardware test needs the user present.
- Cue timing is planned, not measured. This is a permanent limitation of this dataset, so all results carry the lag-uncertainty caveat.

## 10. Verification (end-to-end)
- `pytest`: io, glitch and resample; label tracks; split disjointness and embargo; refit-per-fold; causality impulse; offline-versus-replay equivalence; event-metric unit cases (one sustained false activation counts as 1 event).
- Sanity checks:
  - Shuffled-label CV is close to chance.
  - Random-split inflation is documented.
  - EMG-band-only control.
  - Lag curve.
- Reproduce:
  - `scripts/10_offline.py --config config/experiments/primary.yaml` regenerates the comparison table from a fixed seed.
  - `scripts/20_replay.py --recording run03_sesh2` produces the timeline figure and event metrics.
  - `scripts/31_live.py --source replay` runs the monitor end to end without hardware.
- Raw-data checksum guard passes at the end.
