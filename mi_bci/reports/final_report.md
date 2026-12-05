# Final report: EEG motor-imagery (rest vs imagined grip) decoding with an 8-channel PiEEG

**Status:** offline comparison, simulated real-time evaluation, live integration (software) and the single pre-registered locked-test evaluation are complete. Live hardware validation is still pending; it needs the participant and the Pi.
**Date:** 2026-11-29. One participant, 18 recordings, 2 sessions.
**Code and results:** `~/Desktop/decoder_eeg/mi_bci`. Raw data is unmodified; sha256 verified.

---

## 1. Summary

1. **Imagined grip can be detected from this participant's EEG in the cleaner, no-object recordings, and the signal is physiologically plausible.**
   - Mu (8–13 Hz) and low-beta power drop over central/centro-parietal sites (CP3, C3, Cz, C4) during imagery. The sign is the same in every Session-2 recording.
   - The drop is bilateral rather than strictly contralateral.
2. **Locked test, primary decoder** (pre-registered ERD-only CSP + shrinkage LDA, 8–20 Hz, 2 s windows, causal, trained on the 4 no-object development recordings):

   | Evaluation | Result |
   |---|---|
   | Offline, Session 2 test run (`s2_run04`) | window AUROC 0.94, trial AUROC 1.00 |
   | Offline, block C test run (`long_6`) | window AUROC 0.76, trial AUROC 0.88 |
   | Online replay, imagery periods detected | 14/20 = 70 % (95 % CI 48–86 %) |
   | Online replay, false activations | 1 in 4.4 min of rest = 0.23 /min (95 % CI 0.01–1.3) |
   | Online replay, detection latency | median 3.9 s after the spoken cue |

   - Against the time-shifted chance reference (hits 35 %, 2.0 FA/min), the joint result has p = 0.001.
3. **Treat the numbers as a promising proof of concept, not a validated BCI.**
   - The locked test has only 20 imagery periods in 2 recordings, so the confidence intervals are wide.
   - The labels are planned spoken cues (±2–4 s).
   - The decoder's output scale shifts between recordings. At the training-derived threshold, `long_6` had a 52 % window false-positive rate offline, although online smoothing and hysteresis kept FAs low.
   - Latency is long: 3–6 s.
4. **Not reliable:**
   - **Block A** (short 4 s trials, hand on an object). It shows no consistent desynchronisation. Its above-chance decoding is better explained by broadband, muscle-like activity, and the ERD-only decoder is at chance on its held-out run (AUROC 0.50).
   - **Transfer without recalibration.** Decoding across sessions and conditions works for ranking (AUROC) but not for thresholds.
5. **Muscle activity cannot be ruled out.** Power above about 20 Hz rises during imagery in every block, with or without the object, and most at FC4/C4. There were no EMG electrodes. The primary decoder deliberately uses only power-decrease (ERD) spatial filters below 20 Hz to reduce that risk. The risk is reduced, not eliminated.

## 2. What was investigated

| Area | Where |
|---|---|
| Dataset inventory, timing, glitches, label alignment | `reports/inventory.md`, `reports/label_report.md` |
| Signal quality, bad channels, artifacts | `reports/qc_report.md`, `config/channel_quality.yaml` |
| Exploratory analysis: spectra, ERD/ERS, EMG audit, confounds | `reports/eda_report.md` |
| Literature | `reports/literature.md` |
| Riemannian methods (TS-LR/sLDA/SVM, MDM, filter bank, re-centering, Euclidean alignment) | `reports/riemann_dev.md` |
| CSP family (CSP, rCSP, FBCSP), band power, PSD-SVM, MRCP | `reports/csp_dev.md` |
| Common-protocol comparison and ablations (274 runs) | `reports/offline_comparison.md`, `results/phase5_all.csv` |
| Leakage demonstration | `reports/leakage_demo.md` |
| Streaming decoder, decision layers, nested online tuning | `reports/online_eval.md` |
| Live PiEEG integration, monitor, benchmarks | `reports/live_integration.md`, `reports/benchmark.md` |
| Independent review and its resolution | `reports/review.md`, `reports/review_resolution.md` |
| Pre-registration and locked test | `config/final_decoder.yaml`, `results/final_test/` |
| Experiment log | `EXPERIMENTS.md` (415 runs), `PROGRESS.md` |

## 3. Data facts that shaped the design

- **Saved data is unfiltered.** Every CSV holds raw µV: every value sits on the ADC code grid (0.536 µV), and the spectra show no 1–40 Hz roll-off. The "acquisition filter" in Session 1 affected only the live display. One preprocessing chain therefore fits all files.
- **Dropped samples.** Files recorded with the filter on lost about 2.3 % of samples (about 244 Hz effective), versus about 0.2 % otherwise.
  - Samples are placed on a 250 Hz grid anchored to the Pi wall clock (≤10 ms drift).
  - A first approach drifted up to 3.6 s and was replaced.
- **Corrupted samples.** Whole-row SPI glitches and single-channel spikes on C3 (up to 280 mV) are masked and interpolated. The online path reproduces this bit-exactly.
- **Recording blocks.** The recordings fall into 4 blocks, not 2:

  | Block | Imagery length | Object in hand | Notes |
  |---|---|---|---|
  | A | short, 4 s | yes | |
  | B | long | yes | |
  | C | long | no | |
  | D | long | no | Session 2, electrodes re-gelled |

- **Channels.** C5 is bad in 13 of 18 recordings and is excluded everywhere. C3 is bridged to C5 in trials 1–4, and FC3 floated in trial 3.
- **Labels.** Labels come from the planned cue schedule (recording start = schedule start, user-confirmed); there were no markers.
  - A fixed lag of +0.5 s was set a priori, never tuned. A sensitivity analysis showed a plateau from −1 to +1 s in Session 2.
  - The ERD onset is about 0.8–0.9 s after the planned cue, and the cue-evoked transient is sharp. Both suggest the planned times are accurate to well under ±1 s on average.

## 4. Validation methodology

- **Grouping.** The group unit is the recording. Overlapping windows never cross a train/test boundary.
- **Splits.**
  - 15 development recordings, evaluated with leave-one-recording-out (LORO) and transfer views.
  - 3 locked test recordings (the last of blocks A, C and D), evaluated **once**, after an independent review and a pre-registration amendment.
  - Split file: `DATA_SPLITS.json`, hash-checked.
- **No leakage.** Every learned step is refit inside each fold, including CSP, Riemannian means, scaling, feature selection, decision thresholds and online decision parameters. The reviewer audited every `.fit` call and found no leak.
- **Leakage demonstration.** Random window-level splits inflate AUROC (block A: 0.63 → 0.73), so they are used only for demonstration.
- **Statistics.**
  - Recording-level mean ± SD as the primary summary.
  - Block-level permutation tests: labels shuffled per schedule segment within each recording, with the full LORO refit.
  - Wilson/Poisson confidence intervals and a time-shift null for online metrics.
- **Online evaluation.**
  - Whole recordings are scored, transitions included.
  - A false activation is a contiguous GRIP segment starting in rest outside a 2 s grace period, counted once regardless of duration.
  - Latency is measured from the cue, which is not the same as from the participant's intention.
- **Leftover optimism.** Band, window and channel choices were informed by development data, so development numbers are mildly optimistic. The locked test is the unbiased estimate.

## 5. Offline results (development recordings; recording-level AUROC)

Common protocol: 8–20 Hz, without C5, 2 s windows, causal filtering.

| Model | within C+D | within D | within A | pooled | S1→S2 | object→no-object |
|---|---|---|---|---|---|---|
| log-variance + sLDA (baseline) | 0.74 | 0.83 | 0.68 | 0.68 | 0.59 | 0.62 |
| Riemannian MDM | 0.79 | 0.84 | 0.69 | 0.67 | 0.79 | 0.77 |
| **Riemannian tangent space + LR** | 0.83 | 0.83 | 0.75 | 0.79 | 0.64 | 0.67 |
| **CSP (4 filters) + sLDA** | 0.83 | 0.85 | 0.69 | 0.77 | 0.76 | 0.79 |
| **ERD-only CSP (2 filters) + sLDA**, no baseline rest | 0.79 | 0.84 | 0.68 | 0.73 | **0.83** | **0.80** |
| EMG control: CSP 30–45 Hz | 0.67 | 0.68 | 0.66 | 0.62 | 0.64 | 0.65 |

- **Within a session,** tangent space and CSP are equivalent (differences ≤ 0.02, far below the across-recording SD of about 0.06–0.13). 4 s windows raise within-D AUROC to 0.89–0.90, at the cost of latency.
- **Across sessions,** CSP generalises much better. Restricting CSP to ERD filters makes it generalise better still, which means the imagery > rest component, located at FC4/C4 like the muscle-like activity, is what fails to transfer.
- **Significance.** Block permutation tests (1000 permutations) give p = 0.001 for ERD-only CSP within D (0.84) and within C+D (0.79). Block A is also "significant" (0.68), so significance by itself does not exclude confounds.
- **Ablations** (`reports/offline_comparison.md`):
  - Causal ≈ zero-phase filtering, so deployment loses nothing.
  - The native ear reference ≈ a C3 Laplacian. CAR is no better and hurts transfer.
  - Including C5 destroys transfer (0.52).
  - Excluding the initial rest baseline matters in block A, where early-recording drift is a confound.
  - Later transition cut-offs do not change C/D.

## 6. Simulated real-time detection

**Pipeline.** Raw CSV rows are streamed in realistic chunks through:
1. a gridder (bit-identical to offline);
2. stateful causal filters;
3. a quality check;
4. a 2 s window every 0.248 s;
5. the model;
6. a decision layer: an FSM with EMA smoothing, on/off hysteresis 0.7/0.4, dwell, and minimum on-time.

Offline and online probabilities agree to < 1e-9, and future samples provably never influence earlier outputs. Inference takes 0.14 ms, using about 3 % of one CPU core.

**Development (nested; decision parameters tuned only on inner folds), target 1 FA/min:**

| Data | Hit rate | FA/min | Latency |
|---|---|---|---|
| within D | 0.6–0.8 | about 0.7–1.2 | 4–6 s |
| within C+D | 0.6–0.75 | about 0.75–1.1 | 4–6 s |
| pooled, including blocks A/B | about 0.5 | | |

- Per-recording median bias adaptation did not help.
- Offline AUROC did not predict online performance across recordings. The main reason is the shift in output scale between recordings, which a fixed threshold cannot absorb.

**Locked test** (pre-registered, run once; `results/final_test/`):

| Decoder | Role | Hits | FA/min | Latency (median) | Joint chance p |
|---|---|---|---|---|---|
| ERD-only CSP 8–20 Hz | **primary** | 14/20 (0.70) | **0.23** (1 FA) | 3.9 s | 0.001 |
| CSP 8–20 Hz (4 filters) | sensitivity | 14/20 (0.70) | 0.69 | 4.7 s | 0.011 |
| CSP 8–30 Hz | sensitivity | 12/20 (0.60) | 1.37 | 4.5 s | 0.035 |

- In `s2_run04` the probability rises in all 10 imagery periods (`results/final_test/figures/timeline_csp_erd_8-20_s2_run04.png`).
- The 3 misses were periods where the smoothed probability peaked at about 0.55–0.65, just under the 0.7 activation threshold.
- Recalibrating the threshold per session would likely recover most of these misses. This was not tested on the locked data.

## 7. Which results are scientifically reliable?

**Reliable:**
- Mu/low-beta ERD during imagined grip in the no-object recordings.
- Above-chance offline decoding within Session 2 and within C+D, confirmed on held-out recordings.
- The online detector beats a time-shift chance reference on held-out data.
- Correctness of the causal pipeline and leakage-free evaluation (98 automated tests and an independent audit).

**Plausible but uncertain:**
- The exact online hit rate (CI 48–86 %) and FA rate (CI 0.01–1.3 /min). Each comes from 2 recordings.
- Cross-session generalisation of the ERD-only decoder. It is good on development data and on `long_6`, but threshold calibration remains an issue.

**Possibly affected by artifacts:**
- Anything using ≥ 20 Hz.
- 4-filter CSP: one imagery > rest filter at FC4.
- All block A results.

**Not established:**
- Contralateral specificity (the ERD is bilateral).
- Intention-onset latency, because only cue times are known.
- Performance during genuinely self-paced use.

## 8. Recommendation

- **Use as the starting decoder for supervised closed-loop pilots:** ERD-only CSP + shrinkage LDA, 8–20 Hz, without C5, 2 s windows / 0.25 s step, with the FSM decision layer stored in `models/csp_erd_8-20.json`.
- **Add a short calibration before each session:** about 3–5 min of cued rest and imagery to refit, or at least re-threshold, the model. The data show that rankings transfer between recordings but output scales do not.
- **Expectation:** detection within 4–6 s of starting imagery, with roughly 0.3–1 false activations per minute.
- **Run decoding on the laptop.** It needs < 0.2 ms per inference. The Pi already drops samples under load.
- **It is not yet suitable for driving stimulation hardware.**

## 9. Limitations of the current recordings

1. One participant and one usable no-object session. Only about 40 Session-2 imagery trials, 30 of them in development.
2. No event markers. Labels are planned spoken cues (±2–4 s), and the "Actual cue time" columns are empty.
3. No EMG or EOG reference, so muscle contamination cannot be excluded. Imagery-related broadband increases are present in every block.
4. 8 closely spaced channels with a single ear reference: no proper spatial filtering or source separation. C5 is bad almost everywhere, and C3 was bridged in early recordings.
5. Sample drops (2.3 % in Session 1) and SPI glitches in the acquisition chain.
6. Block designs with fixed rest/imagery ordering and an initial long baseline give time-correlated confounds (drift, fatigue).
7. Short 4 s trials (block A) are too short for sustained-ERD decoding with 2 s windows.

## 10. Recommendations for future data collection

1. **Record cue markers.** Use the existing `pieeg-mi-recorder` (screen-displayed cues, synchronised clock, event files) instead of spoken cues.
2. **Add 1–2 EMG channels** (forearm flexors; optionally frontalis/temporalis) to measure and regress out muscle activity, and instruct and monitor relaxation.
3. **Fix C5 and C3 contact**; check impedances before each run. Consider adding C1/C2/CP4/FC2 so a real Laplacian or CAR becomes possible.
4. **Collect more data:** more sessions on different days (≥ 3) and more trials (≥ 40 imagery trials per session), with randomised imagery durations (6–12 s) and randomised rest.
5. **Avoid a long initial baseline** as the only rest reference, or interleave rest blocks throughout.
6. **Record the PiEEG server without load-induced sample drops** (decode on the laptop).
7. **Start each session with a 3–5 min calibration block**, then a self-paced block in which the participant reports intention onsets (e.g. a button press after imagery) so latency can be measured properly.
8. **Hardware validation.** Run the live checklist in `reports/live_integration.md` under supervision before any closed-loop use.

## 11. Reproducibility

- **Environment:** `.venv`, pinned in `requirements.txt` (numpy 2.4.6, scipy 1.17.1, sklearn 1.9.1, pyriemann 0.12, mne 1.13.2).
- **Configuration:** everything is config-driven. Experiments are in `config/experiments/*.yaml`, online settings in `config/online/*.yaml`, and the pre-registration in `config/final_decoder.yaml`.
- **Run metadata:** every result records the config, seed (42), split hash, code hash and package versions.
- **Locked test archive:** includes a code/config snapshot (sha256 `f0a35bfb…`) and the model hashes.
- **Re-running:**
  - `python scripts/10_offline.py --config config/experiments/primary.yaml` reproduces Phase 5.
  - `python scripts/21_decision_tuning.py` reproduces Phase 7.
  - `scripts/90_final_test.py` refuses to re-run because the lock file exists.
- **Version control:** the project is not under git. Initialising a repository is recommended.
