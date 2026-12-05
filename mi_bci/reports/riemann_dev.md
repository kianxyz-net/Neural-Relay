# Riemannian DEV report (Subagent C, 2026-11-28)

These results use DEV recordings only (15 recordings, DATA_SPLITS v1). The locked test recordings
(trial_10, long_6, s2_run04) were never loaded. All scores come from `bci.evaluate`, through
`loro_oof`, `transfer_oof`, `nested_loro_oof` and `permutation_test`. Results are in `results/C_*`
and the run summary is in `results/C_summary`. Code: `bci/models/riemann.py`,
`scripts/10_riemann_dev.py` (main run, 39 min) and `--supplement` (channel_quality.yaml check).
Tests: `tests/test_riemann.py`. Figures: `figures/riemann/`.

## Summary

| view | C-best (chosen on dev in stages a–e) | **nested LORO AUROC** (rec mean ± SD) | nested BA | trial AUROC | block-perm p (200) |
|---|---|---|---|---|---|
| within_A | ts_slda, 8–30 Hz, 2 s, all 8 ch, ref none (inner LORO picks the estimator) | **0.766 ± 0.125** | 0.621 ± 0.101 | 0.758 | 0.005 (null mean 0.50, 95 % 0.57) |
| within_D | ts_lr, 8–30 Hz, **4 s**, drop C5+FC3, ref none (inner: C=0.01, mostly scm) | **0.888 ± 0.095** | 0.817 ± 0.088 | 0.921 | 0.005 (null 0.50 / 0.59) |
| pooled | fb_ts_lr (8–13/13–20/20–30), 2 s, all 8 ch, ref none (inner: C=0.01, scm) | **0.827 ± 0.109** | 0.740 ± 0.103 | 0.867 | 0.005 (null 0.50 / 0.54) |

Comparison with the orchestrator's log-var + sLDA baseline (8–30 Hz, 2 s), recording-level AUROC:

| view | baseline | Riemann |
|---|---|---|
| within_A | 0.673 | 0.766 |
| within_D | 0.843 | 0.888 |
| pooled | 0.658 | 0.827 |

The large pooled gain mostly comes from the tangent space being insensitive to per-recording scale
(strong common mode). Plain ts_lr with lwf at 2 s already reaches 0.798 pooled.

p = 0.005 is the minimum attainable with 200 permutations: no permuted run reached the observed
score. The null distribution refits the fixed C-best pipeline but does **not** redo the dev-set
selection in stages a–e. It therefore tests "is there signal", not "is the selection
unbiased".

## Key findings

1. **Covariance estimator**
   - scm, lwf and oas are equivalent at 500 samples × 8 channels (|Δ| ≤ 0.01).
   - With the 1e-3 eigenvalue floor, the inner LORO mostly chose scm (pooled, D) and oas (A).
2. **Classifier**
   - Tangent-space linear models are all equivalent (LR ≈ sLDA ≈ SVM, within 0.01).
   - **MDM fails across recordings**: 0.54 in A and 0.58 pooled, against 0.82 within D.
     - MDM uses distances to class means directly and has no learned weighting, so
       recording-to-recording shifts in the dominant (common-mode / artefact) directions swamp
       the class difference. Tangent space + a linear model learns to ignore those directions.
   - MDM's trial-level AUROC in D (0.90) shows the effect is there when recordings are
     homogeneous.
3. **Band**
   - Broadband 8–30 Hz is better than any single sub-band.
   - 8–13 Hz carries most of the information, then 13–20 Hz. 20–30 Hz alone is weak (0.62–0.71).
   - The 3-band filter bank helps pooled slightly (0.812 vs 0.798) and does not help A or D.
4. **Window length**
   - AUROC increases monotonically with window length in D: 0.76 at 0.5 s → 0.83 at 2 s → 0.87
     at 3 s → 0.88 at 4 s. C+D is similar, reaching 0.89 at 4 s.
   - In A it peaks at 1.5–2 s.
   - The 3 s cap in A is not achievable: with lag 0.5 s and mi_skip 1 s, block-A sustained MI
     lasts 3 s minus one sample, so no pure 3 s window exists. A and pooled were therefore
     capped at 2.5 s.
   - Longer windows mean more decision latency online. See the figure `figures/riemann/window_length.png`.
5. **Channels / reference**
   - In D, dropping C5 (+FC3) helped in the 4 s configuration: 0.881 → 0.904 non-nested, with BA
     0.73 → 0.85. With fixed modal params the gain is ~0 in AUROC, but BA still improves.
   - In A and pooled, dropping C5 does *not* help. In stage e, A goes 0.768 → 0.763 (−C5) →
     0.744 (−C5−FC3). In the yaml supplement, A goes 0.766 → 0.746 (−C5) → 0.725 (−C5−C3).
   - Combined with the physiology below, **block-A decoding leans on the bridged C5/C3 pair**,
     which B flags as bad, with 30–45 Hz power z = 11.6. This is a red flag for A: part of the A
     score may be non-neural (contact/EMG). Pooled is also partly affected.
   - Reference: CAR is consistently worse (−0.01 to −0.04). lap_c3 is neutral.
   - Use `ref=none` and let the tangent space handle common mode.
6. **Numerics** (condition-number table below)
   - CAR makes the SCM rank-deficient (cond up to 1e305).
   - Raw SCM also has occasional near-singular windows (max 1.5e7, likely glitch or flat
     segments).
   - **Handled by shrinkage, not channel dropping**: every covariance receives a trace-scaled
     identity blend with reg = 1e-3, which bounds cond ≤ p/reg ≈ 8000. lwf/oas are additionally
     ≤ 1.4e3.
   - No fit failed in any configuration.
7. **Cross-session transfer is the weak point, and alignment does not fix it**
   - Train S1 → test S2: AUROC 0.58. Train S2 → test S1: 0.75. Object → no-object: 0.64.
   - Riemannian re-centering (RA) and Euclidean alignment (EA), each computed from a label-free
     10 s calibration rest, **did not help**:
     - S1→S2 got worse: 0.54 with RA and EA.
     - S2→S1 got worse: 0.72 / 0.71.
     - object→no-object was unchanged: 0.65.
   - Within pooled LORO, RA also changed nothing (0.834 vs 0.833).
   - Interpretation:
     - A 10 s calibration at the start of a run is a noisy reference (17 overlapping windows).
     - BASELINE rest at run start may differ from inter-trial rest.
     - S1 contains the object/EMG-contaminated A/B blocks, so the S1 decision direction does not
       carry over to S2 even after re-centering. The asymmetry, with S2→S1 better than S1→S2,
       fits S2 having the cleaner ERD-dominated signal.
   - Pooled LORO works (0.83) because each test recording's *session* is present in training.
   - Excluding the calibration-overlap windows raised within_A from 0.768 to 0.799 and pooled from
     0.812 to 0.833. Baseline rest windows are harder or distinct "rest", which is a label-definition
     effect worth an orchestrator ablation (`use_baseline=False`).
8. **Causal vs zero-phase** makes no material difference (≤ 0.01). The deployable causal chain loses
   nothing.

## Physiological plausibility

Figures: `figures/riemann/logvar_diff_within_D.png` and `logvar_diff_within_A.png`. The method takes
class-conditional Riemannian means (lwf) of all dev windows per band, using all 8 channels with no
re-reference, and compares their diagonals. Dots are individual recordings.

- **Block D (session 2, no object)**: a clear, consistent **alpha/mu ERD (8–13 Hz)**.
  - Strongest at **CP3 (−2.5 dB)**, then **C4 (−2.1 dB)**, C3 (−1.3 dB) and Cz (−1.2 dB).
  - The effect is weaker in 13–20 Hz (−0.6 to −0.9 dB at CP3/C4/C3) and absent in 20–30 Hz.
  - All three recordings agree in sign at CP3 and C4.
  - The ERD is contralateral at CP3 for a right-hand grip, but **bilateral rather than lateralised**:
    C4 is almost as strong. This is typical of MI ERD in µ.
  - C5/FC3 do not dominate in D: C5 is small and inconsistent and goes positive in beta. Dropping
    them only removes noise. D's decoding is physiologically plausible.
- **Block A (short trials, object in hand)**: **no coherent ERD**.
  - The only negative 8–13 Hz effects are at **C5 (−1.0 dB) and C3 (−0.8 dB)**, the bridged pair.
  - Most channels show a *power increase* during MI in 13–30 Hz, up to +4 dB in some recordings.
  - Per-recording signs are inconsistent; trial_1 is the only one with an ERD-like pattern.
  - A beta/high-band increase on all channels during "imagined" grip with an object in hand is
    more consistent with muscle activity or grip-related artefact (or label misalignment) than
    with MI ERD.
  - **A-block scores (≈0.77) should not be presented as evidence of MI decoding** without B's
    EMG audit.

## Caveats

- **Windows are not independent.** Steps are 0.25 s for screening and 0.5 s for nested and
  permutation runs, and windows overlap heavily. Windows from the same trial and recording are
  strongly correlated. The recording is therefore the unit: SDs are across recordings, and the
  permutation test permutes labels at the segment level.
- **Small n.** within_D has 3 folds and its SD is unreliable. within_A has 9 folds.
  - Trial-level AUROC is pooled across recordings, so it is sensitive to per-recording offsets in
    probability. That is why it sometimes diverges from the recording-level mean: for example,
    logvar_slda within D has trial AUROC 0.97 at window AUROC 0.84.
- **Dev-set selection optimism.**
  - Stages a–e choose model, band, window, channels and reference on the same dev recordings that
    the nested LORO then scores. Only C and the estimator are selected inside the nested loop, so
    the nested numbers are **mildly optimistic**.
  - A margin rule (switch only if > +0.01 AUROC) limits this, and a/b/c showed small spreads. The
    D window choice (4 s) and channel drop are the most selection-prone.
  - The inner LORO chose **C = 0.01, the grid edge, in every fold** for D and pooled. Strong
    regularisation is preferred, and the grid should be extended to 1e-3 / 1e-4.
- **Label uncertainty.** Cues are planned and unverified (±2–4 s). The labels use a fixed lag
  of 0.5 s and mi_skip of 1 s. A misalignment would lower all scores and could favour longer
  windows.
- **Alignment design details.**
  - The calibration period is [5, 15] s. 20 s is impossible in block A, whose baseline ends at
    15.5 s (raw cue 15.0 s).
  - The calibration period is asserted to lie inside instructed BASELINE. Its windows are excluded
    from training and scoring in *all* arms of stage f.
  - The reference uses the lwf estimator even when the inner grid picks scm/oas, which is a
    negligible mismatch.
  - `tests/test_riemann.py::test_calibration_reference_ignores_mi_data` verifies two things:
    corrupting every sample after the calibration period, including all MI, leaves the reference
    bit-identical, and corrupting samples inside it changes the reference.
- **Runtime.** 39 min, against the 25 min target. The nested pooled filter-bank run took 26 min
  (15 × 12 × 14 fits), with another CPU-heavy agent running concurrently.

## Recommendations

- **Phase 5 comparison (offline):**
  - `ts_lr` with `estimator=scm` (reg 1e-3), `C` from {1e-4, 1e-3, 1e-2, 0.1} selected in the
    inner loop, 8–30 Hz causal, `ref=none`, 2 s.
  - Plus `fb_ts_lr` (3 bands) for pooled.
  - Report 4 s for D/C+D as a window ablation.
  - Drop C5 per channel_quality.yaml. It is neutral to slightly positive where the signal is
    physiological, and it removes the suspect channel.
  - MDM only as a reference point.
- **Online (causal only):**
  - `ts_lr`, scm + reg 1e-3, C ≈ 0.01, 8–30 Hz causal Butterworth, ref none, C5 excluded.
  - A 2 s window at a 0.25 s step: AUROC ≈ 0.83 in D. Use 3 s only if latency allows (+0.03).
  - Train on session-2-like data (no object).
  - Do not rely on RA/EA re-centering for cross-session transfer. It did not help here; plan for
    a short supervised recalibration per session instead.

<!-- AUTO:BEGIN -->
### Condition numbers (dev windows, 2 s, 8–30 Hz)

| reference | channels | estimator | reg | cond_median | cond_p99 | cond_max |
|---|---|---|---|---|---|---|
| none | all8 | scm | 0 | 328 | 1.2e+04 | 1.49e+07 |
| none | all8 | scm | 0.001 | 311 | 4.71e+03 | 7.99e+03 |
| none | all8 | lwf | 0 | 188 | 427 | 586 |
| none | all8 | lwf | 0.001 | 182 | 402 | 537 |
| none | all8 | oas | 0.001 | 226 | 1.22e+03 | 1.43e+03 |
| none | -C5 | scm | 0 | 267 | 2.38e+03 | 1.38e+07 |
| none | -C5 | scm | 0.001 | 256 | 1.69e+03 | 6.99e+03 |
| none | -C5 | lwf | 0 | 183 | 390 | 550 |
| none | -C5 | lwf | 0.001 | 178 | 367 | 503 |
| none | -C5 | oas | 0.001 | 201 | 676 | 1.23e+03 |
| car | all8 | scm | 0 | 3.03e+17 | 4.61e+303 | 8.18e+305 |
| car | all8 | scm | 0.001 | 4.92e+03 | 7.96e+03 | 7.99e+03 |
| car | all8 | lwf | 0 | 253 | 736 | 1.02e+03 |
| car | all8 | lwf | 0.001 | 239 | 653 | 855 |
| car | all8 | oas | 0.001 | 474 | 1.42e+03 | 1.43e+03 |
| car | -C5 | scm | 0 | 7.13e+300 | 7.8e+302 | 6.75e+303 |
| car | -C5 | scm | 0.001 | 3.85e+03 | 6.86e+03 | 6.99e+03 |
| car | -C5 | lwf | 0 | 265 | 707 | 1.11e+03 |
| car | -C5 | lwf | 0.001 | 247 | 620 | 907 |
| car | -C5 | oas | 0.001 | 305 | 1.18e+03 | 1.23e+03 |
| lap_c3 | all8 | scm | 0 | 256 | 9.8e+03 | 1.49e+07 |
| lap_c3 | all8 | scm | 0.001 | 245 | 4.33e+03 | 7.99e+03 |
| lap_c3 | all8 | lwf | 0 | 156 | 362 | 468 |
| lap_c3 | all8 | lwf | 0.001 | 152 | 346 | 435 |
| lap_c3 | all8 | oas | 0.001 | 189 | 1.19e+03 | 1.43e+03 |
| lap_c3 | -C5 | scm | 0 | 200 | 2.41e+03 | 1.38e+07 |
| lap_c3 | -C5 | scm | 0.001 | 194 | 1.72e+03 | 6.99e+03 |
| lap_c3 | -C5 | lwf | 0 | 151 | 307 | 419 |
| lap_c3 | -C5 | lwf | 0.001 | 147 | 291 | 390 |
| lap_c3 | -C5 | oas | 0.001 | 161 | 696 | 1.23e+03 |


### a. Covariance estimator (ts_lr, 8–30 Hz, 2 s)

| label | view | AUROC rec (mean ± SD) | BA rec (mean ± SD) | trial AUROC (n trials) | window AUROC (pooled) | n rec | n win |
|---|---|---|---|---|---|---|---|
| ts_lr scm | within_A | 0.747 ± 0.146 | 0.633 ± 0.103 | 0.773 (168) | 0.690 | 9 | 1437 |
| ts_lr lwf | within_A | 0.756 ± 0.133 | 0.651 ± 0.112 | 0.787 (168) | 0.714 | 9 | 1437 |
| ts_lr oas | within_A | 0.753 ± 0.144 | 0.645 ± 0.115 | 0.779 (168) | 0.700 | 9 | 1437 |
| ts_lr scm | within_D | 0.832 ± 0.059 | 0.692 ± 0.098 | 0.812 (63) | 0.784 | 3 | 2791 |
| ts_lr lwf | within_D | 0.834 ± 0.063 | 0.682 ± 0.133 | 0.791 (63) | 0.782 | 3 | 2791 |
| ts_lr oas | within_D | 0.836 ± 0.059 | 0.688 ± 0.122 | 0.802 (63) | 0.781 | 3 | 2791 |
| ts_lr scm | pooled | 0.801 ± 0.132 | 0.726 ± 0.118 | 0.844 (294) | 0.804 | 15 | 5966 |
| ts_lr lwf | pooled | 0.798 ± 0.124 | 0.717 ± 0.124 | 0.837 (294) | 0.801 | 15 | 5966 |
| ts_lr oas | pooled | 0.800 ± 0.128 | 0.717 ± 0.116 | 0.839 (294) | 0.803 | 15 | 5966 |
| logvar_slda (baseline) | within_A | 0.673 ± 0.151 | 0.538 ± 0.062 | 0.687 (168) | 0.630 | 9 | 1437 |
| logvar_slda (baseline) | within_D | 0.843 ± 0.041 | 0.729 ± 0.056 | 0.972 (63) | 0.841 | 3 | 2791 |
| logvar_slda (baseline) | pooled | 0.658 ± 0.148 | 0.535 ± 0.072 | 0.687 (294) | 0.673 | 15 | 5966 |


### b. Classifier (best estimator per view)

| label | view | AUROC rec (mean ± SD) | BA rec (mean ± SD) | trial AUROC (n trials) | window AUROC (pooled) | n rec | n win |
|---|---|---|---|---|---|---|---|
| ts_lr | within_A | 0.756 ± 0.133 | 0.651 ± 0.112 | 0.787 (168) | 0.714 | 9 | 1437 |
| ts_slda | within_A | 0.768 ± 0.118 | 0.603 ± 0.094 | 0.757 (168) | 0.717 | 9 | 1437 |
| ts_svm | within_A | 0.755 ± 0.135 | 0.652 ± 0.106 | 0.789 (168) | 0.713 | 9 | 1437 |
| mdm | within_A | 0.544 ± 0.109 | 0.524 ± 0.079 | 0.538 (168) | 0.473 | 9 | 1437 |
| ts_lr | within_D | 0.834 ± 0.063 | 0.682 ± 0.133 | 0.791 (63) | 0.782 | 3 | 2791 |
| ts_slda | within_D | 0.833 ± 0.064 | 0.689 ± 0.144 | 0.776 (63) | 0.776 | 3 | 2791 |
| ts_svm | within_D | 0.834 ± 0.064 | 0.685 ± 0.120 | 0.821 (63) | 0.787 | 3 | 2791 |
| mdm | within_D | 0.817 ± 0.099 | 0.715 ± 0.097 | 0.903 (63) | 0.796 | 3 | 2791 |
| ts_lr | pooled | 0.798 ± 0.124 | 0.717 ± 0.124 | 0.837 (294) | 0.801 | 15 | 5966 |
| ts_slda | pooled | 0.795 ± 0.124 | 0.650 ± 0.095 | 0.824 (294) | 0.792 | 15 | 5966 |
| ts_svm | pooled | 0.797 ± 0.123 | 0.713 ± 0.119 | 0.844 (294) | 0.801 | 15 | 5966 |
| mdm | pooled | 0.584 ± 0.145 | 0.535 ± 0.085 | 0.577 (294) | 0.659 | 15 | 5966 |


### c. Band

| label | view | AUROC rec (mean ± SD) | BA rec (mean ± SD) | trial AUROC (n trials) | window AUROC (pooled) | n rec | n win |
|---|---|---|---|---|---|---|---|
| 8-13 Hz | within_A | 0.730 ± 0.105 | 0.587 ± 0.092 | 0.700 (168) | 0.665 | 9 | 1437 |
| 13-20 Hz | within_A | 0.728 ± 0.122 | 0.603 ± 0.059 | 0.739 (168) | 0.700 | 9 | 1437 |
| 20-30 Hz | within_A | 0.707 ± 0.124 | 0.595 ± 0.099 | 0.684 (168) | 0.672 | 9 | 1437 |
| 8-30 Hz | within_A | 0.768 ± 0.118 | 0.603 ± 0.094 | 0.757 (168) | 0.717 | 9 | 1437 |
| 8-13 Hz | within_D | 0.808 ± 0.039 | 0.719 ± 0.058 | 0.909 (63) | 0.800 | 3 | 2791 |
| 13-20 Hz | within_D | 0.792 ± 0.101 | 0.682 ± 0.075 | 0.867 (63) | 0.761 | 3 | 2791 |
| 20-30 Hz | within_D | 0.623 ± 0.082 | 0.571 ± 0.042 | 0.643 (63) | 0.607 | 3 | 2791 |
| 8-30 Hz | within_D | 0.834 ± 0.063 | 0.682 ± 0.133 | 0.791 (63) | 0.782 | 3 | 2791 |
| 8-13 Hz | pooled | 0.775 ± 0.121 | 0.683 ± 0.111 | 0.812 (294) | 0.786 | 15 | 5966 |
| 13-20 Hz | pooled | 0.757 ± 0.101 | 0.684 ± 0.091 | 0.819 (294) | 0.775 | 15 | 5966 |
| 20-30 Hz | pooled | 0.641 ± 0.072 | 0.594 ± 0.059 | 0.664 (294) | 0.630 | 15 | 5966 |
| 8-30 Hz | pooled | 0.798 ± 0.124 | 0.717 ± 0.124 | 0.837 (294) | 0.801 | 15 | 5966 |
| FB 8-13/13-20/20-30 fb_ts_lr | within_A | 0.750 ± 0.095 | 0.664 ± 0.069 | 0.737 (168) | 0.719 | 9 | 1437 |
| FB 8-13/13-20/20-30 fb_ts_lr | within_D | 0.824 ± 0.068 | 0.736 ± 0.057 | 0.926 (63) | 0.808 | 3 | 2791 |
| FB 8-13/13-20/20-30 fb_ts_lr | pooled | 0.812 ± 0.109 | 0.726 ± 0.097 | 0.855 (294) | 0.807 | 15 | 5966 |


### d. Window length (A and pooled capped at 2.5 s: no 3 s window fits inside a block-A MI period; 3–4 s only for D / C+D)

| label | view | AUROC rec (mean ± SD) | BA rec (mean ± SD) | trial AUROC (n trials) | window AUROC (pooled) | n rec | n win |
|---|---|---|---|---|---|---|---|
| 0.5 s | within_A | 0.742 ± 0.093 | 0.619 ± 0.063 | 0.804 (189) | 0.719 | 9 | 2558 |
| 1 s | within_A | 0.759 ± 0.110 | 0.626 ± 0.086 | 0.791 (189) | 0.731 | 9 | 2135 |
| 1.5 s | within_A | 0.763 ± 0.138 | 0.628 ± 0.099 | 0.768 (185) | 0.717 | 9 | 1737 |
| 2 s | within_A | 0.768 ± 0.118 | 0.603 ± 0.094 | 0.757 (168) | 0.717 | 9 | 1437 |
| 2.5 s | within_A | 0.738 ± 0.094 | 0.591 ± 0.082 | 0.722 (168) | 0.698 | 9 | 1180 |
| 0.5 s | within_D | 0.759 ± 0.058 | 0.683 ± 0.062 | 0.932 (63) | 0.750 | 3 | 3169 |
| 1 s | within_D | 0.787 ± 0.057 | 0.679 ± 0.090 | 0.838 (63) | 0.764 | 3 | 3043 |
| 1.5 s | within_D | 0.812 ± 0.060 | 0.677 ± 0.109 | 0.804 (63) | 0.772 | 3 | 2917 |
| 2 s | within_D | 0.834 ± 0.063 | 0.682 ± 0.133 | 0.791 (63) | 0.782 | 3 | 2791 |
| 2.5 s | within_D | 0.850 ± 0.066 | 0.690 ± 0.143 | 0.790 (63) | 0.795 | 3 | 2665 |
| 3 s | within_D | 0.865 ± 0.071 | 0.715 ± 0.169 | 0.796 (63) | 0.809 | 3 | 2536 |
| 4 s | within_D | 0.881 ± 0.096 | 0.727 ± 0.185 | 0.780 (63) | 0.811 | 3 | 2281 |
| 0.5 s | pooled | 0.747 ± 0.080 | 0.675 ± 0.065 | 0.859 (315) | 0.739 | 15 | 7866 |
| 1 s | pooled | 0.784 ± 0.087 | 0.701 ± 0.077 | 0.864 (315) | 0.776 | 15 | 7157 |
| 1.5 s | pooled | 0.808 ± 0.098 | 0.725 ± 0.093 | 0.854 (311) | 0.798 | 15 | 6496 |
| 2 s | pooled | 0.812 ± 0.109 | 0.726 ± 0.097 | 0.855 (294) | 0.807 | 15 | 5966 |
| 2.5 s | pooled | 0.818 ± 0.117 | 0.721 ± 0.100 | 0.837 (294) | 0.826 | 15 | 5510 |
| 2 s | within_CD | 0.829 ± 0.052 | 0.663 ± 0.134 | 0.751 (84) | 0.740 | 4 | 3438 |
| 3 s | within_CD | 0.869 ± 0.057 | 0.687 ± 0.150 | 0.782 (84) | 0.775 | 4 | 3098 |
| 4 s | within_CD | 0.889 ± 0.072 | 0.707 ± 0.180 | 0.791 (84) | 0.787 | 4 | 2758 |


### e. Channel subset (ref none) and reference (best subset)

| label | view | AUROC rec (mean ± SD) | BA rec (mean ± SD) | trial AUROC (n trials) | window AUROC (pooled) | n rec | n win |
|---|---|---|---|---|---|---|---|
| ch all8 | within_A | 0.768 ± 0.118 | 0.603 ± 0.094 | 0.757 (168) | 0.717 | 9 | 1437 |
| ch -C5 | within_A | 0.763 ± 0.134 | 0.608 ± 0.064 | 0.757 (168) | 0.711 | 9 | 1437 |
| ch -C5-FC3 | within_A | 0.744 ± 0.150 | 0.603 ± 0.080 | 0.776 (168) | 0.717 | 9 | 1437 |
| ch all8 | within_D | 0.881 ± 0.096 | 0.727 ± 0.185 | 0.780 (63) | 0.811 | 3 | 2281 |
| ch -C5 | within_D | 0.900 ± 0.080 | 0.822 ± 0.093 | 0.961 (63) | 0.899 | 3 | 2281 |
| ch -C5-FC3 | within_D | 0.904 ± 0.079 | 0.845 ± 0.064 | 0.965 (63) | 0.907 | 3 | 2281 |
| ch all8 | pooled | 0.812 ± 0.109 | 0.726 ± 0.097 | 0.855 (294) | 0.807 | 15 | 5966 |
| ch -C5 | pooled | 0.811 ± 0.117 | 0.727 ± 0.104 | 0.860 (294) | 0.817 | 15 | 5966 |
| ch -C5-FC3 | pooled | 0.819 ± 0.126 | 0.738 ± 0.111 | 0.876 (294) | 0.832 | 15 | 5966 |
| ref none (all8) | within_A | 0.768 ± 0.118 | 0.603 ± 0.094 | 0.757 (168) | 0.717 | 9 | 1437 |
| ref car (all8) | within_A | 0.725 ± 0.156 | 0.599 ± 0.074 | 0.744 (168) | 0.673 | 9 | 1437 |
| ref lap_c3 (all8) | within_A | 0.774 ± 0.115 | 0.598 ± 0.092 | 0.751 (168) | 0.718 | 9 | 1437 |
| ref none (-C5-FC3) | within_D | 0.904 ± 0.079 | 0.845 ± 0.064 | 0.965 (63) | 0.907 | 3 | 2281 |
| ref car (-C5-FC3) | within_D | 0.893 ± 0.075 | 0.818 ± 0.077 | 0.933 (63) | 0.894 | 3 | 2281 |
| ref lap_c3 (-C5-FC3) | within_D | 0.899 ± 0.084 | 0.834 ± 0.064 | 0.961 (63) | 0.901 | 3 | 2281 |
| ref none (all8) | pooled | 0.812 ± 0.109 | 0.726 ± 0.097 | 0.855 (294) | 0.807 | 15 | 5966 |
| ref car (all8) | pooled | 0.789 ± 0.104 | 0.718 ± 0.091 | 0.844 (294) | 0.800 | 15 | 5966 |
| ref lap_c3 (all8) | pooled | 0.812 ± 0.109 | 0.728 ± 0.101 | 0.854 (294) | 0.806 | 15 | 5966 |


### f. Cross-session transfer and alignment (pooled config, ts_lr; calibration = [5, 15] s BASELINE rest; windows overlapping it are excluded in every arm)

| label | view | AUROC rec (mean ± SD) | BA rec (mean ± SD) | trial AUROC (n trials) | window AUROC (pooled) | n rec | n win |
|---|---|---|---|---|---|---|---|
| no alignment | S1_to_S2 | 0.581 ± 0.032 | 0.523 ± 0.003 | 0.655 (63) | 0.576 | 3 | 5473 |
| RA re-centering | S1_to_S2 | 0.537 ± 0.061 | 0.524 ± 0.032 | 0.609 (63) | 0.550 | 3 | 5473 |
| EA (Euclidean) | S1_to_S2 | 0.544 ± 0.063 | 0.526 ± 0.011 | 0.603 (63) | 0.548 | 3 | 5473 |
| no alignment | S2_to_S1 | 0.752 ± 0.113 | 0.631 ± 0.096 | 0.705 (223) | 0.754 | 12 | 5473 |
| RA re-centering | S2_to_S1 | 0.722 ± 0.101 | 0.649 ± 0.086 | 0.770 (223) | 0.732 | 12 | 5473 |
| EA (Euclidean) | S2_to_S1 | 0.710 ± 0.095 | 0.601 ± 0.090 | 0.721 (223) | 0.699 | 12 | 5473 |
| no alignment | object_to_noobject | 0.644 ± 0.113 | 0.595 ± 0.082 | 0.711 (84) | 0.625 | 4 | 5473 |
| RA re-centering | object_to_noobject | 0.649 ± 0.109 | 0.608 ± 0.081 | 0.719 (84) | 0.635 | 4 | 5473 |
| EA (Euclidean) | object_to_noobject | 0.647 ± 0.124 | 0.600 ± 0.099 | 0.738 (84) | 0.635 | 4 | 5473 |
| no alignment | pooled | 0.833 ± 0.107 | 0.743 ± 0.108 | 0.857 (286) | 0.812 | 15 | 5473 |
| RA re-centering | pooled | 0.834 ± 0.125 | 0.720 ± 0.110 | 0.866 (286) | 0.807 | 15 | 5473 |
| EA (Euclidean) | pooled | 0.822 ± 0.125 | 0.693 ± 0.130 | 0.808 (286) | 0.764 | 15 | 5473 |
| no alignment | within_A | 0.799 ± 0.112 | 0.686 ± 0.109 | 0.771 (160) | 0.734 | 9 | 1176 |
| RA re-centering | within_A | 0.787 ± 0.094 | 0.693 ± 0.106 | 0.750 (160) | 0.736 | 9 | 1176 |
| EA (Euclidean) | within_A | 0.772 ± 0.097 | 0.674 ± 0.116 | 0.710 (160) | 0.734 | 9 | 1176 |


### g. Nested LORO (outer = score; inner LORO selects estimator and C)

| label | view | AUROC rec (mean ± SD) | BA rec (mean ± SD) | trial AUROC (n trials) | window AUROC (pooled) | n rec | n win |
|---|---|---|---|---|---|---|---|
| C-best nested (ts_slda) | within_A | 0.766 ± 0.125 | 0.621 ± 0.101 | 0.758 (181) | 0.717 | 9 | 883 |
| C-best non-nested, step 0.5 | within_A | 0.767 ± 0.115 | 0.617 ± 0.101 | 0.767 (181) | 0.720 | 9 | 883 |
| C-best nested (ts_lr) | within_D | 0.888 ± 0.095 | 0.817 ± 0.088 | 0.921 (63) | 0.884 | 3 | 1196 |
| C-best non-nested, step 0.5 | within_D | 0.903 ± 0.070 | 0.849 ± 0.056 | 0.963 (63) | 0.905 | 3 | 1196 |
| C-best nested (fb_ts_lr) | pooled | 0.827 ± 0.109 | 0.740 ± 0.103 | 0.867 (307) | 0.815 | 15 | 3256 |
| C-best non-nested, step 0.5 | pooled | 0.815 ± 0.100 | 0.732 ± 0.097 | 0.853 (307) | 0.804 | 15 | 3256 |


Inner selections per outer fold:

- within_A / C-best nested (ts_slda): trial_1: estimator=scm; trial_2: estimator=scm; trial_3: estimator=lwf; trial_4: estimator=oas; trial_5: estimator=oas; trial_6a: estimator=oas; trial_6b: estimator=scm; trial_8: estimator=oas; trial_9: estimator=oas
- within_D / C-best nested (ts_lr): s2_run01: C=0.01, estimator=scm; s2_run02: C=0.01, estimator=lwf; s2_run03: C=0.01, estimator=scm
- pooled / C-best nested (fb_ts_lr): trial_1: C=0.01, estimator=scm, n_bands=3; trial_2: C=0.01, estimator=scm, n_bands=3; trial_3: C=0.01, estimator=scm, n_bands=3; trial_4: C=0.01, estimator=scm, n_bands=3; trial_5: C=0.01, estimator=scm, n_bands=3; trial_6a: C=0.01, estimator=scm, n_bands=3; trial_6b: C=0.01, estimator=scm, n_bands=3; trial_8: C=0.01, estimator=scm, n_bands=3; trial_9: C=0.01, estimator=scm, n_bands=3; long_2: C=0.01, estimator=scm, n_bands=3; long_3: C=0.01, estimator=scm, n_bands=3; long_4: C=0.01, estimator=scm, n_bands=3; s2_run01: C=0.01, estimator=scm, n_bands=3; s2_run02: C=0.01, estimator=scm, n_bands=3; s2_run03: C=0.01, estimator=scm, n_bands=3

### h. Block permutation test (segment-level labels permuted within recording; pipeline refit; fixed modal C-best params)

| view | observed | null_mean | null_95_chunkavg | p | n_perm | n_exceed |
|---|---|---|---|---|---|---|
| within_D | 0.889 | 0.5 | 0.59 | 0.00498 | 200 | 0 |
| pooled | 0.827 | 0.502 | 0.543 | 0.00498 | 200 | 0 |
| within_A | 0.768 | 0.498 | 0.572 | 0.00498 | 200 | 0 |


### i. Per-channel log-variance MI − rest (dB) from class-conditional Riemannian means (all 8 channels, no re-reference, lwf)

| view | band | FC4 | FC3 | CP3 | FCz | C4 | Cz | C5 | C3 |
|---|---|---|---|---|---|---|---|---|---|
| within_D | 8-13 | -0.84 | -0.53 | -2.48 | -0.68 | -2.13 | -1.18 | -0.65 | -1.3 |
| within_D | 13-20 | -0.27 | -0.23 | -0.84 | -0.39 | -0.88 | -0.63 | 0.38 | -0.57 |
| within_D | 20-30 | 0.32 | 0.39 | -0.2 | 0.08 | 0.01 | -0.13 | 0.73 | 0.02 |
| within_A | 8-13 | 0.5 | 0.04 | 0.44 | 0.1 | -0.4 | -0.35 | -0.96 | -0.81 |
| within_A | 13-20 | 0.46 | 0.01 | 0.42 | 0.05 | 0.02 | -0.23 | -0.59 | -0.63 |
| within_A | 20-30 | 0.93 | 0.44 | 0.5 | 0.43 | 0.74 | 0.24 | -0.16 | -0.11 |


### j. Causal vs zero-phase (C-best, fixed modal params, report-only)

| label | view | AUROC rec (mean ± SD) | BA rec (mean ± SD) | trial AUROC (n trials) | window AUROC (pooled) | n rec | n win |
|---|---|---|---|---|---|---|---|
| causal | within_A | 0.766 ± 0.146 | 0.609 ± 0.100 | 0.743 (168) | 0.700 | 9 | 1437 |
| zero-phase (non-deployable) | within_A | 0.762 ± 0.142 | 0.615 ± 0.097 | 0.742 (168) | 0.693 | 9 | 1437 |
| causal | within_D | 0.889 ± 0.099 | 0.820 ± 0.085 | 0.934 (63) | 0.888 | 3 | 2281 |
| zero-phase (non-deployable) | within_D | 0.888 ± 0.097 | 0.818 ± 0.082 | 0.931 (63) | 0.886 | 3 | 2281 |
| causal | pooled | 0.821 ± 0.114 | 0.740 ± 0.099 | 0.866 (294) | 0.816 | 15 | 5966 |
| zero-phase (non-deployable) | pooled | 0.812 ± 0.118 | 0.736 ± 0.107 | 0.860 (294) | 0.803 | 15 | 5966 |


### C-best configurations

- **within_A**: {"model": "ts_slda", "params": {"estimator": "lwf"}, "band": [8.0, 30.0], "win": 2.0, "channels": ["FC4", "FC3", "CP3", "FCz", "C4", "Cz", "C5", "C3"], "ref": "none", "fixed": {"estimator": "oas"}}
- **within_D**: {"model": "ts_lr", "params": {"estimator": "lwf"}, "band": [8.0, 30.0], "win": 4.0, "channels": ["FC4", "CP3", "FCz", "C4", "Cz", "C3"], "ref": "none", "fixed": {"C": 0.01, "estimator": "scm"}}
- **pooled**: {"model": "fb_ts_lr", "params": {"estimator": "lwf"}, "band": [8.0, 30.0], "win": 2.0, "fb": true, "channels": ["FC4", "FC3", "CP3", "FCz", "C4", "Cz", "C5", "C3"], "ref": "none", "fixed": {"C": 0.01, "estimator": "scm", "n_bands": "3"}}

### Runtime

39.3 min total.

<!-- AUTO:END -->

<!-- AUTO2:BEGIN -->
### e2. Supplement: channel subsets from config/channel_quality.yaml on C-best (fixed modal params; exploratory)

| label | view | AUROC rec (mean ± SD) | BA rec (mean ± SD) | trial AUROC (n trials) | window AUROC (pooled) | n rec | n win |
|---|---|---|---|---|---|---|---|
| ch all8 | within_A | 0.766 ± 0.146 | 0.609 ± 0.100 | 0.743 (168) | 0.700 | 9 | 1437 |
| ch -C5 (yaml global) | within_A | 0.746 ± 0.149 | 0.592 ± 0.082 | 0.737 (168) | 0.695 | 9 | 1437 |
| ch -C5-C3 (yaml strict, A) | within_A | 0.725 ± 0.146 | 0.581 ± 0.081 | 0.722 (168) | 0.652 | 9 | 1437 |
| ch all8 | within_D | 0.884 ± 0.101 | 0.778 ± 0.089 | 0.898 (63) | 0.863 | 3 | 2281 |
| ch -C5 (yaml global) | within_D | 0.885 ± 0.105 | 0.813 ± 0.086 | 0.928 (63) | 0.879 | 3 | 2281 |
| ch -C5-C3 (yaml strict, A) | within_D | 0.882 ± 0.114 | 0.819 ± 0.108 | 0.929 (63) | 0.882 | 3 | 2281 |
| ch all8 | pooled | 0.821 ± 0.114 | 0.740 ± 0.099 | 0.866 (294) | 0.816 | 15 | 5966 |
| ch -C5 (yaml global) | pooled | 0.819 ± 0.117 | 0.743 ± 0.110 | 0.876 (294) | 0.824 | 15 | 5966 |
| ch -C5-C3 (yaml strict, A) | pooled | 0.813 ± 0.119 | 0.720 ± 0.112 | 0.860 (294) | 0.824 | 15 | 5966 |


<!-- AUTO2:END -->
