# Phase 5: offline comparison under a common protocol (DEV recordings only)

Generated from `results/phase5_all.csv` (per-run outputs in `results/P*__<view>/`, figures in `figures/offline/`). Config: `config/experiments/primary.yaml`. Splits: `DATA_SPLITS.json` v1. The locked test recordings (trial_10, long_6, s2_run04) were not used.

## Protocol (identical for every model unless an ablation changes one factor)
- **Channels:** all except C5. C5 is bad in 13/18 recordings (`config/channel_quality.yaml`).
- **Filtering:** causal 0.5 Hz high-pass + 60/120 Hz notch + 4th-order Butterworth 8–20 Hz.
- **Band choice:** 8–20 Hz was fixed a priori from the EDA. Block D shows consistent mu/low-beta ERD there, while MI-related power *increases* at ≥20 Hz look like muscle tension.
- **Windows:** 2 s, step 0.248 s.
- **Labels:** planned cue + 0.5 s lag, MI from cue+1 s, rest from rest cue+2 s, baseline rest included, ≤3 % gap samples per window.
- **CV:** grouped by recording, leave-one-recording-out (LORO) or train→test transfer.
- **Metrics:**
  - AUROC is the mean ± SD over held-out recordings.
  - `bacc_thr` is balanced accuracy at a threshold chosen by inner LORO on the *training* recordings only.
  - Trial-level AUROC, pooled metrics, confusion matrices and ROC/PR curves are in the per-run folders and figures.
- **Model settings:**
  - `ts_lr`: SCM covariance with a 1e-3 eigenvalue floor → Riemannian tangent space → standardise → logistic regression, C = 0.01. C was selected by inner LORO in subagent C's nested runs (dev-informed).
  - `csp_slda`: 4 CSP filters → log-variance → shrinkage LDA.

**Caveats.**
- The windows are highly overlapping, so the independent units are recordings (n = 3–15 per view) and trials (≈10 per recording). The SDs across recordings are large.
- The band, window and channel choices come from dev-data exploration, so all numbers are mildly optimistic. Only the locked test (Phase 9) is unbiased.
- Labels are planned cues (±2–4 s).

## 1. Methods (8–20 Hz, 2 s): recording-level AUROC
**AUROC (mean ± SD over held-out recordings)**

| config | within_A | within_BC | within_CD | within_D | pooled | S1_to_S2 | S2_to_S1 | object_to_noobject |
|---|---|---|---|---|---|---|---|---|
| P1_logvar_8-20 | 0.68±0.14 | 0.73±0.06 | 0.74±0.14 | 0.83±0.05 | 0.68±0.15 | 0.59±0.05 | 0.46±0.12 | 0.62±0.08 |
| P1_bp_8-20 | 0.68±0.14 | 0.73±0.06 | 0.74±0.14 | 0.83±0.05 | 0.68±0.15 | 0.59±0.05 | 0.46±0.12 | 0.62±0.08 |
| P1_mdm_8-20 | 0.69±0.10 | 0.78±0.15 | 0.79±0.13 | 0.84±0.08 | 0.67±0.15 | 0.79±0.06 | 0.60±0.16 | 0.77±0.05 |
| P1_ts_lr_8-20 | 0.75±0.14 | 0.78±0.12 | 0.83±0.06 | 0.83±0.06 | 0.79±0.13 | 0.64±0.03 | 0.69±0.16 | 0.67±0.12 |
| P1_csp_8-20 | 0.69±0.15 | 0.79±0.09 | 0.83±0.05 | 0.85±0.07 | 0.77±0.12 | 0.76±0.05 | 0.65±0.17 | 0.79±0.06 |
| P4_fbts_8-13_13-20 | 0.76±0.14 | 0.77±0.13 | 0.83±0.05 | 0.82±0.06 | 0.79±0.12 | 0.58±0.04 | 0.69±0.14 | 0.65±0.14 |
| P4_fbcsp_8-13_13-20 | 0.68±0.14 | 0.81±0.11 | 0.83±0.07 | 0.85±0.06 | 0.77±0.11 | 0.60±0.03 | 0.67±0.13 | 0.61±0.16 |
| P4_bp_8-13_13-20 | 0.71±0.16 | 0.74±0.07 | 0.73±0.14 | 0.83±0.05 | 0.71±0.14 | 0.55±0.07 | 0.46±0.12 | 0.61±0.15 |

**Balanced accuracy, train-derived threshold**

| config | within_A | within_BC | within_CD | within_D | pooled | S1_to_S2 | S2_to_S1 | object_to_noobject |
|---|---|---|---|---|---|---|---|---|
| P1_logvar_8-20 | 0.63 | 0.65 | 0.67 | 0.75 | 0.65 | 0.53 | 0.48 | 0.57 |
| P1_bp_8-20 | 0.63 | 0.65 | 0.67 | 0.75 | 0.65 | 0.53 | 0.48 | 0.57 |
| P1_mdm_8-20 | 0.62 | 0.73 | 0.74 | 0.77 | 0.61 | 0.65 | 0.56 | 0.65 |
| P1_ts_lr_8-20 | 0.66 | 0.71 | 0.70 | 0.75 | 0.71 | 0.58 | 0.59 | 0.61 |
| P1_csp_8-20 | 0.65 | 0.72 | 0.74 | 0.79 | 0.70 | 0.70 | 0.58 | 0.71 |
| P4_fbts_8-13_13-20 | 0.67 | 0.71 | 0.69 | 0.74 | 0.71 | 0.53 | 0.60 | 0.60 |
| P4_fbcsp_8-13_13-20 | 0.63 | 0.71 | 0.75 | 0.79 | 0.70 | 0.54 | 0.62 | 0.57 |
| P4_bp_8-13_13-20 | 0.66 | 0.67 | 0.67 | 0.75 | 0.66 | 0.54 | 0.46 | 0.57 |

## 2. Spatial reference
**AUROC**

| config | within_A | within_BC | within_CD | within_D | pooled | S1_to_S2 | S2_to_S1 | object_to_noobject |
|---|---|---|---|---|---|---|---|---|
| P1_ts_lr_8-20 | 0.75±0.14 | 0.78±0.12 | 0.83±0.06 | 0.83±0.06 | 0.79±0.13 | 0.64±0.03 | 0.69±0.16 | 0.67±0.12 |
| P2_ts_lr_8-20_car | 0.74±0.14 | 0.77±0.12 | 0.84±0.05 | 0.84±0.06 | 0.76±0.14 | 0.53±0.08 | 0.65±0.17 | 0.58±0.19 |
| P2_ts_lr_8-20_lap_c3 | 0.75±0.14 | 0.78±0.11 | 0.83±0.06 | 0.83±0.07 | 0.79±0.13 | 0.62±0.04 | 0.70±0.15 | 0.64±0.14 |
| P1_csp_8-20 | 0.69±0.15 | 0.79±0.09 | 0.83±0.05 | 0.85±0.07 | 0.77±0.12 | 0.76±0.05 | 0.65±0.17 | 0.79±0.06 |
| P2_csp_8-20_car | 0.67±0.18 | 0.75±0.10 | 0.84±0.04 | 0.85±0.06 | 0.73±0.13 | 0.78±0.05 | 0.65±0.15 | 0.74±0.08 |
| P2_csp_8-20_lap_c3 | 0.69±0.15 | 0.79±0.08 | 0.83±0.05 | 0.85±0.07 | 0.78±0.12 | 0.76±0.04 | 0.65±0.17 | 0.78±0.06 |

## 3. Frequency band, including the EMG control (30–45 Hz)
**AUROC**

| config | within_A | within_BC | within_CD | within_D | pooled | S1_to_S2 | S2_to_S1 | object_to_noobject |
|---|---|---|---|---|---|---|---|---|
| P3_ts_lr_8-13 | 0.74±0.13 | 0.76±0.13 | 0.81±0.04 | 0.80±0.05 | 0.77±0.13 | 0.56±0.08 | 0.67±0.15 | 0.60±0.18 |
| P3_ts_lr_13-20 | 0.75±0.13 | 0.76±0.11 | 0.76±0.11 | 0.80±0.10 | 0.75±0.10 | 0.73±0.09 | 0.65±0.13 | 0.73±0.07 |
| P1_ts_lr_8-20 | 0.75±0.14 | 0.78±0.12 | 0.83±0.06 | 0.83±0.06 | 0.79±0.13 | 0.64±0.03 | 0.69±0.16 | 0.67±0.12 |
| P3_ts_lr_8-30 | 0.75±0.15 | 0.78±0.13 | 0.85±0.06 | 0.84±0.07 | 0.79±0.14 | 0.72±0.01 | 0.70±0.16 | 0.71±0.09 |
| P3_ts_lr_30-45 | 0.71±0.17 | 0.59±0.06 | 0.64±0.08 | 0.66±0.09 | 0.62±0.10 | 0.62±0.06 | 0.55±0.08 | 0.65±0.07 |
| P3_csp_8-13 | 0.70±0.15 | 0.77±0.09 | 0.81±0.04 | 0.83±0.05 | 0.77±0.12 | 0.57±0.05 | 0.63±0.16 | 0.60±0.18 |
| P3_csp_13-20 | 0.66±0.12 | 0.75±0.11 | 0.76±0.11 | 0.81±0.09 | 0.70±0.09 | 0.69±0.11 | 0.62±0.11 | 0.73±0.09 |
| P1_csp_8-20 | 0.69±0.15 | 0.79±0.09 | 0.83±0.05 | 0.85±0.07 | 0.77±0.12 | 0.76±0.05 | 0.65±0.17 | 0.79±0.06 |
| P3_csp_8-30 | 0.71±0.14 | 0.78±0.08 | 0.84±0.06 | 0.86±0.06 | 0.77±0.12 | 0.84±0.06 | 0.65±0.15 | 0.84±0.05 |
| P3_csp_30-45 | 0.66±0.14 | 0.65±0.06 | 0.67±0.07 | 0.68±0.03 | 0.62±0.09 | 0.64±0.07 | 0.53±0.09 | 0.65±0.03 |

## 4. Window length
**AUROC (4 s impossible in block A: its sustained MI is only ~2.5 s)**

| config | within_A | within_BC | within_CD | within_D | pooled | S1_to_S2 | S2_to_S1 | object_to_noobject |
|---|---|---|---|---|---|---|---|---|
| P5_ts_lr_8-20_w1.0 | 0.76±0.11 | 0.78±0.11 | 0.78±0.05 | 0.79±0.06 | 0.75±0.10 | 0.58±0.02 | 0.65±0.12 | 0.63±0.12 |
| P5_ts_lr_8-20_w1.5 | 0.77±0.13 | 0.79±0.12 | 0.81±0.05 | 0.81±0.06 | 0.78±0.12 | 0.62±0.03 | 0.68±0.14 | 0.66±0.12 |
| P1_ts_lr_8-20 | 0.75±0.14 | 0.78±0.12 | 0.83±0.06 | 0.83±0.06 | 0.79±0.13 | 0.64±0.03 | 0.69±0.16 | 0.67±0.12 |
| P5_ts_lr_8-20_w4.0 | – | 0.77±0.13 | 0.89±0.08 | 0.89±0.09 | – | 0.74±0.04 | – | – |
| P5_csp_8-20_w1.0 | 0.75±0.13 | 0.78±0.09 | 0.78±0.05 | 0.80±0.06 | 0.74±0.10 | 0.58±0.01 | 0.61±0.12 | 0.61±0.14 |
| P5_csp_8-20_w1.5 | 0.76±0.14 | 0.80±0.10 | 0.80±0.05 | 0.83±0.06 | 0.76±0.11 | 0.71±0.03 | 0.64±0.15 | 0.75±0.07 |
| P1_csp_8-20 | 0.69±0.15 | 0.79±0.09 | 0.83±0.05 | 0.85±0.07 | 0.77±0.12 | 0.76±0.05 | 0.65±0.17 | 0.79±0.06 |
| P5_csp_8-20_w4.0 | – | 0.80±0.11 | 0.88±0.07 | 0.90±0.07 | – | 0.61±0.10 | – | – |

## 5. Confound, channel and filtering ablations
**AUROC (miskip2 = MI from cue+2 s and rest from rest-cue+3 s; block A has no such windows)**

| config | within_A | within_BC | within_CD | within_D | pooled | S1_to_S2 | S2_to_S1 | object_to_noobject |
|---|---|---|---|---|---|---|---|---|
| P1_ts_lr_8-20 | 0.75±0.14 | 0.78±0.12 | 0.83±0.06 | 0.83±0.06 | 0.79±0.13 | 0.64±0.03 | 0.69±0.16 | 0.67±0.12 |
| P6_ts_lr_nobaseline | 0.81±0.12 | 0.81±0.12 | 0.83±0.07 | 0.82±0.08 | 0.81±0.12 | 0.63±0.06 | 0.73±0.15 | 0.68±0.13 |
| P6_ts_lr_miskip2 | – | 0.77±0.12 | 0.83±0.06 | 0.82±0.07 | – | 0.72±0.02 | 0.79±0.17 | – |
| P6_ts_lr_all8ch | 0.77±0.14 | 0.76±0.11 | 0.82±0.06 | 0.83±0.07 | 0.79±0.13 | 0.64±0.02 | 0.68±0.16 | 0.68±0.13 |
| P6_ts_lr_noC5noFC3 | 0.76±0.15 | 0.81±0.13 | 0.83±0.06 | 0.84±0.07 | 0.78±0.13 | 0.64±0.02 | 0.69±0.16 | 0.67±0.12 |
| P6_ts_lr_zerophase | 0.74±0.14 | 0.79±0.12 | 0.83±0.06 | 0.83±0.06 | 0.78±0.13 | 0.62±0.03 | 0.69±0.15 | 0.65±0.13 |
| P1_csp_8-20 | 0.69±0.15 | 0.79±0.09 | 0.83±0.05 | 0.85±0.07 | 0.77±0.12 | 0.76±0.05 | 0.65±0.17 | 0.79±0.06 |
| P6_csp_nobaseline | 0.72±0.12 | 0.80±0.09 | 0.83±0.06 | 0.84±0.09 | 0.79±0.13 | 0.67±0.02 | 0.65±0.17 | 0.70±0.10 |
| P6_csp_miskip2 | – | 0.79±0.09 | 0.82±0.06 | 0.85±0.07 | – | 0.58±0.05 | 0.74±0.19 | – |
| P6_csp_all8ch | 0.68±0.13 | 0.78±0.09 | 0.81±0.08 | 0.84±0.09 | 0.75±0.11 | 0.52±0.03 | 0.61±0.15 | 0.52±0.23 |
| P6_csp_noC5noFC3 | 0.71±0.15 | 0.79±0.07 | 0.83±0.05 | 0.85±0.07 | 0.78±0.12 | 0.76±0.04 | 0.64±0.17 | 0.79±0.06 |
| P6_csp_zerophase | 0.69±0.15 | 0.79±0.08 | 0.82±0.05 | 0.85±0.07 | 0.77±0.13 | 0.74±0.04 | 0.63±0.17 | 0.75±0.08 |

**Balanced accuracy, train-derived threshold**

| config | within_A | within_BC | within_CD | within_D | pooled | S1_to_S2 | S2_to_S1 | object_to_noobject |
|---|---|---|---|---|---|---|---|---|
| P1_ts_lr_8-20 | 0.66 | 0.71 | 0.70 | 0.75 | 0.71 | 0.58 | 0.59 | 0.61 |
| P6_ts_lr_nobaseline | 0.69 | 0.74 | 0.70 | 0.73 | 0.72 | 0.59 | 0.62 | 0.63 |
| P6_ts_lr_miskip2 | – | 0.70 | 0.70 | 0.69 | – | 0.61 | 0.48 | – |
| P6_ts_lr_all8ch | 0.69 | 0.70 | 0.65 | 0.65 | 0.71 | 0.55 | 0.54 | 0.60 |
| P6_ts_lr_noC5noFC3 | 0.68 | 0.73 | 0.73 | 0.74 | 0.72 | 0.58 | 0.61 | 0.61 |
| P6_ts_lr_zerophase | 0.67 | 0.72 | 0.69 | 0.73 | 0.70 | 0.56 | 0.58 | 0.60 |
| P1_csp_8-20 | 0.65 | 0.72 | 0.74 | 0.79 | 0.70 | 0.70 | 0.58 | 0.71 |
| P6_csp_nobaseline | 0.67 | 0.75 | 0.76 | 0.78 | 0.70 | 0.62 | 0.61 | 0.65 |
| P6_csp_miskip2 | – | 0.71 | 0.73 | 0.78 | – | 0.51 | 0.44 | – |
| P6_csp_all8ch | 0.62 | 0.70 | 0.73 | 0.76 | 0.69 | 0.53 | 0.59 | 0.55 |
| P6_csp_noC5noFC3 | 0.66 | 0.72 | 0.74 | 0.78 | 0.71 | 0.69 | 0.59 | 0.70 |
| P6_csp_zerophase | 0.64 | 0.72 | 0.73 | 0.78 | 0.70 | 0.67 | 0.57 | 0.68 |

## Interpretation

1. **Session 2 (block D) and the no-object blocks (C+D) decode reliably and plausibly.**
   - At 2 s, every reasonable spatial method scores AUROC 0.83–0.85 within D and 0.83–0.85 within C+D. 4 s windows raise this to 0.88–0.90.
   - Block permutation tests (subagents C and D, 200 permutations) gave p = 0.005, the minimum possible, for within_D and pooled.
   - The discriminative activity matches physiology: 8–13 Hz ERD at CP3/C3/C4/Cz with the same sign in all D recordings (`reports/eda_report.md`, `reports/riemann_dev.md`). It is bilateral rather than strictly contralateral.
2. **CSP vs Riemannian tangent space.**
   - Within a session they are equivalent (differences ≤0.02, far below the across-recording SD).
   - CSP transfers across sessions much better: S1→S2 0.76 (8–20 Hz) / 0.84 (8–30 Hz) vs 0.64 / 0.72 for TS, and object→no-object 0.79 vs 0.67.
   - TS-LR is better within block A and pooled (0.75–0.79 vs 0.69–0.77). Block A is the least physiologically credible block (point 4).
   - MDM, log-variance and plain bandpower are clearly weaker in transfer.
3. **EMG control.**
   - 30–45 Hz models reach 0.62–0.71, consistently below 8–20 Hz in C/D (≈0.65 vs 0.83–0.85) but well above chance.
   - The EDA shows broadband ≥20 Hz power *increases* during MI in every block, with or without the object, largest at FC4/C4. Some MI-correlated muscle tension is therefore present throughout. Without EMG electrodes it cannot be excluded that it contributes to the 8–30 Hz results; 8–20 Hz is the more conservative choice.
   - 8–30 Hz is slightly better than 8–20 Hz (D 0.86 vs 0.85; S1→S2 0.84 vs 0.76 for CSP). Part of that gain may be muscle.
4. **Block A (short trials, object in hand) should not be presented as MI decoding.**
   - Its 0.69–0.81 AUROC comes without consistent ERD.
   - Its 30–45 Hz control model nearly matches the mu/beta model (TS 0.71 vs 0.75).
   - Its CSP patterns load on the bad channels C5/C3.
5. **Confounds.**
   - **Excluding the baseline rest** (from training *and* scoring) raises within_A to 0.81 (TS) and leaves C/D unchanged. Per the independent review (M5), about half of that gain comes simply from removing the baseline windows from the *test* set. In block A, baseline rest is scored as MI-like (mean p 0.49 vs 0.39 for inter-trial rest). So the early baseline differs systematically from inter-trial rest (slow drift), and the online detector is trained without it.
   - **Later transition exclusion** (mi_skip 2 s) does not change C/D.
   - **Zero-phase filtering** gives the same results as causal filtering, so causal deployment costs nothing.
   - **C5:**
     - Keeping it destroys CSP transfer (S1→S2 0.52 vs 0.76).
     - Also dropping FC3 changes nothing.
   - **Reference:** none ≈ lap_c3. CAR is no better, and it hurts TS transfer (0.53).
6. **Leakage demonstration.**
   - Random window-level splits inflate scores (`reports/leakage_demo.md`), so all numbers here use grouped splits.
   - There is also a probability-calibration shift across sessions: balanced accuracy at a train-derived threshold is much lower than AUROC suggests in the transfer views. Online use therefore needs per-session calibration (Phase 7).

## Shortlist for online evaluation (Phase 7)
- **Primary:** `csp_slda` (4 filters), 8–20 Hz, without C5, native reference, 2 s windows. It is physiologically conservative, transfers best and is cheap (~0.4 ms per inference).
- **Secondary:**
  - `ts_lr` (SCM, C = 0.01), same preprocessing.
  - `csp_slda` 8–30 Hz, as a sensitivity check (possible EMG).
- **Training data for deployment-like evaluation:**
  - No-object recordings (C+D), with baseline rest excluded.
  - The pooled view is reported for comparison.
