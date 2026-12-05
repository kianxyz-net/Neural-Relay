# Shared Technical Specification (orchestrator-owned; v1, 2026-11-28)

All modules and agents MUST follow this. Proposed changes go through the orchestrator.

## Data
- Raw CSVs live in `/Users/amin/Desktop/decoder_eeg/`, are read-only, and are verified against
  `config/raw_manifest.json` (sha256) by `bci.io.verify_raw()`.
- Recording IDs and metadata are defined in `config/dataset.yaml`. Code uses only the IDs (for example
  `trial_6a`, `s2_run03`) and never raw filenames.
- **Blocks**
  - A: short trials with an object
  - B: long trials with an object
  - C: long trials, no object
  - D: session 2, re-gelled, no object
- Session 1 = A+B+C. Session 2 = D.

## Signal
- `bci.io.load_recording(rec_id) -> Recording`
- **Recording fields**
  - `x`: float64 array, shape `(8, n)`, in µV, on a uniform 250 Hz grid.
  - `t`: float64 array, shape `(n,)`, in seconds from the first sample. Equal to `k / 250`.
  - `t0_unix`: Unix time of the first sample.
  - `valid`: bool array, shape `(n,)`. False for samples inside interpolated gaps longer than
    `max_interp` samples, and for glitch rows that could not be repaired.
  - `interp`: bool array, shape `(n,)`. True for samples synthesised by interpolation (gap fill or
    glitch repair).
  - `info`: dict of counts (glitches, gaps, drift).
- **Channel order** is fixed: index 0..7 = FC4, FC3, CP3, FCz, C4, Cz, C5, C3. Channel subsets are
  given as index lists or names. Arrays are never reordered.
- **Time base**: each raw row is one ADC sample. Grid index uses the sequential rule
  `k_i = k_{i-1} + max(1, round(dt_i / 4 ms))`. Missing grid points are filled by linear
  interpolation. Timestamp jitter is not interpolated into the signal.
- **Units** are µV, gain 1, with no filtering applied on disk.

## Labels
- `bci.labels.label_track(rec_id, lag=0.5) -> LabelTrack`
- **LabelTrack fields**
  - `segments`: DataFrame with columns `onset, offset, label (0/1), kind ('baseline'|'rest'|'mi'), trial`.
    Times are seconds from the recording start, with `lag` already added.
  - `state`: int8 per sample on the recording grid.
    - Codes: 0 = REST, 1 = MI, 2 = TRANS_IN, 3 = TRANS_OUT, 4 = BASELINE, 5 = UNKNOWN.
    - UNKNOWN covers time after the schedule ends.
  - `instr`: int8 per sample, the raw instructed label with no transitions. 0, 1, or -1 for unknown.
- **Defaults**
  - `lag` = +0.5 s, fixed a priori.
  - `mi_skip` = 1.0 s: MI samples in [cue, cue + 1.0) are TRANS_IN.
  - `rest_skip` = 2.0 s: rest samples in [rest_cue, rest_cue + 2.0) are TRANS_OUT.
- BASELINE is the initial rest block. It counts as class 0 for training only when
  `use_baseline=True`, which is the default. The first `rest_skip` seconds of it are always
  excluded.
- Label confidence is "planned cue, unverified (±~2–4 s)" for all recordings.

## Windows / epochs
- `bci.epochs.make_windows(rec, track, win_s, step_s, ...) -> (X, meta)`
- **X**: shape `(n_win, n_ch_selected, n_samp)`, float64 µV, already preprocessed.
- **meta** (DataFrame) columns
  - `rec_id`, `block`, `session`, `trial`
  - `t_end`: seconds from recording start, equal to the time of the last sample in the window
  - `label`: 0/1. Set only when the window is pure, i.e. every sample has the same sustained state.
  - `purity`: fraction of samples in the window that belong to the majority class
  - `state_end`: the state code at `t_end`
  - `valid`: true when all samples in the window are valid
- **Sustained-state windows** (offline classification) are pure windows that are entirely
  REST(+BASELINE) or entirely MI.
- **Continuous windows** (online evaluation) cover every `t_end` on a regular step, whatever the label.

## Splits
- `DATA_SPLITS.json` (versioned) defines the splits.
- The group unit is the **recording**. No window may span two groups.
- **Locked final test**: `trial_10`, `long_6`, `s2_run04`. Load these only via
  `bci.evaluate.load_locked_test()`, and only from `scripts/90_final_test.py`.
- **Dev**: the remaining 15 recordings. Evaluation uses nested leave-one-recording-out (LORO).
- **Views**
  - `within_A`
  - `within_BC`
  - `within_D`
  - `pooled`
  - `S1_to_S2`
  - `S2_to_S1`
- Every result file records the `DATA_SPLITS.json` version and sha256.

## Preprocessing (bci.preprocess)
- **Deployment chain** (causal): DC removal → 60 Hz notch (Q = 30, causal IIR) → Butterworth
  band-pass of order 4 using SOS (`sosfilt` with carried state) → optional reference
  (`none` | `car` | `lap_c3`).
- **Warm-up**: the first 5 s of each recording are marked invalid after causal filtering.
- **Zero-phase** (`sosfiltfilt`) exists ONLY for comparison experiments. It is flagged as
  non-deployable.
- **Re-referencing** is always restricted to the selected good channels.
- **Filter bank**: `PrepConfig.bands=((4,8),(8,12),...)` stacks causally filtered bands along the channel axis, band-major: X shape `(n, n_bands*n_ch, samp)`. Models receive `n_bands` as a parameter.

## Models
- All models are sklearn estimators exposing `fit(X, y)`, `predict_proba(X)[:, 1]` and
  `decision_function(X)`.
- `X` is `(n, ch, samp)`.
- Models are built via `bci.models.build(name, **params)`, and the registry is in
  `bci/models/__init__.py`.
- Every learned operation (scaling, CSP, Riemannian mean, feature selection, calibration) is
  inside the estimator, so it is refit in every fold.
- Fitting on test data is forbidden. `bci.evaluate` asserts that train and test groups are
  disjoint.

## Metrics
- Positive class = MI (1).
- **Confusion matrix**: `[[TN, FP], [FN, TP]]` with rows = true (rest, MI) and columns = predicted.
- **Window metrics**: accuracy, balanced accuracy, precision, recall/sensitivity, specificity, F1,
  FPR, FNR, AUROC, ROC and PR curves.
  - Reported pooled across windows AND per recording, with mean ± SD across recordings as the
    primary summary.
- **Online event metrics** (bci.online.metrics)
  - **MI episode**: from MI cue to rest cue (planned + lag).
  - **Hit**: the decoder enters GRIP within [MI cue, rest cue + 2 s grace]. Detection latency is
    GRIP onset minus MI cue. It is cue-relative, not relative to intention onset.
  - **False activation (FA)**: a maximal contiguous GRIP segment whose onset lies in rest, outside
    the grace periods. Counted once, regardless of its duration.
  - **FA/min**: number of FAs divided by rest minutes (rest + baseline, excluding grace periods).
  - FP windows (window level) are reported separately from FA events.
  - **Deactivation latency**: GRIP offset minus rest cue, for hit episodes.
  - Also reported: state flips per minute, % time UNCERTAIN, metrics within contaminated vs clean
    periods, compute latency per inference, CPU and RAM use.

## Online contract
- `Source.read() -> (samples (8, k) µV float64, timestamps (k,) unix s)` or `None` at end of
  stream.
- `Decoder.push(samples, timestamps) -> list[Output]`
- **Output fields**: `t`, `p_raw`, `p_smooth`, `state`, `quality`, `latency_ms`.
  - `state` is one of `REST`, `CANDIDATE`, `GRIP`, `UNCERTAIN`.
- The decoder has no access to labels or future samples. Labels are joined after the run by the
  evaluator.
- Output is software-only. Nothing may drive stimulation hardware.

## Files and reproducibility
- Experiments are configured via `config/experiments/*.yaml`. Output goes to
  `results/<exp_id>/{meta.json, metrics.json, per_recording.csv, figures/}`.
- `meta.json` contains: config, seed, split version and hash, code hash, package versions, runtime.
- **Cache**: `cache/` holds only fold-independent artifacts (resampled signals, label tracks), keyed
  by a hash of the raw file and the parameters.
- The default random seed is 42.
