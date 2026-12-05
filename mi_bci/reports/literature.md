# Literature notes supporting design decisions

Compiled during planning (2026-11-28) by the literature subagent and orchestrator.
**[V]**: DOI or venue was confirmed online during this project.
**[M]**: cited from memory and not re-verified. Verify before quoting.

## Ofner et al. 2017, PLOS ONE 12(8):e0182578 [V]: the starting point

**Paradigm and recording.** 15 subjects performed 6 sustained right-arm movements plus rest, executed and imagined. Recording used 61 channels at 512 Hz, referenced to the right mastoid.

**Decoding pipeline:**
- Filtering: 0.3–3 Hz, 4th-order **zero-phase** Butterworth, followed by CAR.
- Features: time-domain low-frequency (MRCP) amplitudes, either single time points or 0.2–1 s windows at 100 ms lags.
- Classifier: shrinkage LDA.
- Validation: 10×10-fold CV.

**Imagery results.** Movement vs rest reached about 68% from single time points and about 73% in the abstract. No mu/beta bandpower analysis was reported.

**Their stated limitations:**
- The pipeline is non-causal.
- The analysis is cue-locked, around a "virtual" onset.
- Subjects were able-bodied.

**What transfers to this project.** Low-frequency MRCP is a candidate extra feature family. Shrinkage LDA is cheap and suits 8 channels.

**What does not transfer:**
- Cue-locked timing. An asynchronous detector has no anchor.
- Drift sensitivity of the 0.3–3 Hz band.
- Shuffled k-fold CV, which is optimistic for blocked designs.
- CAR with 8 clustered channels.

## Physiology
- **Mu (8–13 Hz) and beta (13–30 Hz) ERD** occurs over contralateral sensorimotor cortex during hand MI, followed by a post-movement beta rebound (ERS). Source: Pfurtscheller & Lopes da Silva 1999, Clin Neurophysiol 110:1842 [M].
  - Onset about 0.5–1 s after the cue: this matches the literature, but I did not re-verify the exact numbers.
- **Beta rebound as an asynchronous "brain switch".** TPR was 59% against 28% for ERD at FPR < 10%, with foot MI and a single Laplacian channel. Source: Pfurtscheller & Solis-Escalante 2009, Clin Neurophysiol 120:24 [V]. Extending this to hand MI is an extrapolation.

## Spatial filtering and classification
- **CSP pitfalls.** Patterns are not filters, so interpret the patterns. CSP is sensitive to outliers. Source: Blankertz et al. 2008, IEEE SPM 25:41 [M].
- **Interpretability.** Only patterns are interpretable (A = ΣW(WᵀΣW)⁻¹). Source: Haufe et al. 2014, NeuroImage 87:96 [M].
- **Regularised CSP:** Lotte & Guan 2011, IEEE TBME 58:355 [V].
- **FBCSP:** Ang et al. 2008 IJCNN [M] and 2012 Front Neurosci 6:39 [V].
- **Riemannian methods:**
  - MDM: Barachant et al. 2012, IEEE TBME 59:920 [V].
  - Tangent space: Barachant et al. 2013, Neurocomputing 112:172 [M].
- **Cross-session transfer:**
  - Re-centering: Zanini et al. 2018, IEEE TBME 65:1107 [V].
  - RPA: Rodrigues et al. 2019, IEEE TBME 66:2390 [V].
  - Euclidean alignment: He & Wu 2020, IEEE TBME 67:399 [V].
- **Shrinkage:**
  - Ledoit & Wolf 2004, J Multivar Anal 88:365 [M].
  - OAS: Chen et al. 2010, IEEE TSP 58:5016 [M].
  - Shrinkage LDA for ERP/BCI: Blankertz et al. 2011, NeuroImage 56:814 [V].
- **Spatial reference with few channels.** CAR and the large Laplacian outperform the ear reference for mu. Source: McFarland et al. 1997, EEG Clin Neurophysiol 103:386 [V].
  - With this montage, only a C3 Laplacian is approximately feasible: FC3, CP3, C5 and Cz surround C3.
- **EEGNet:** Lawhern et al. 2018, J Neural Eng 15:056013 [V]. It is compact, but its evaluations used hundreds of trials per subject. Here it is a secondary comparison only.

## Asynchronous BCI
- **Low-frequency asynchronous brain switch.** Report TPR at a fixed low FPR. Source: Mason & Birch 2000, IEEE TBME 47:1297 [V].
- **Self-paced Graz-BCI.** Uses a threshold, dwell time and refractory period. Source: Scherer et al. 2008, IEEE TBME 55:675 [V].
- **Metric practice.** Report TPR, false positives per minute during rest, and detection latency, as trade-off curves over threshold and dwell. This is established practice, but targets vary across studies.

## Artifacts and EMG
- **Goncharova et al. 2003**, Clin Neurophysiol 114:1580 [V]: EMG reaches the whole scalp and can contaminate down to alpha/beta. It is highly individual.
- **Muthukumaraswamy 2013**, Front Hum Neurosci 7:138 [V]: EMG spans roughly 20–300 Hz, and no single feature separates it from brain activity.
- **Practical checks used here:**
  - High-band (30–45 Hz and >45 Hz) class differences.
  - Topography.
  - Sign of the effect: ERD is a decrease, while EMG adds power.
  - A control model trained on the high band only.
  - Comparing blocks with an object in hand (A/B) against blocks without (C/D).
- **Limitation.** Without EMG electrodes, muscle contamination cannot be ruled out conclusively.

## Validation with small EEG datasets
- **Varoquaux 2018**, NeuroImage 180:68 [V]: CV error bars at n≈100 are about ±10%, and fold SEs underestimate the true error.
- **Li et al. 2021**, IEEE TPAMI 43:316 [V]: block designs let classifiers exploit slow temporal correlations. This motivates grouped splits and block-level permutations.
- **Combrisson & Jerbi 2015**, J Neurosci Methods 250:126 [V]: theoretical chance level is misleading at small n. Use permutation or binomial thresholds.
- **Lemm et al. 2011**, NeuroImage 56:387 [M]: nested, leakage-free CV.

## Starting hyperparameters (literature-based, then adapted to this data)
| Item | Starting range | Source |
|---|---|---|
| Bands | 8–30 Hz; mu 8–13 Hz; beta 13–30 Hz | Pfurtscheller 1999 |
| FBCSP bands | 4 Hz bands, 4–40 Hz | Ang 2008/2012 |
| EMG control band | 30–45 Hz | Goncharova 2003; Muthukumaraswamy 2013 |
| MRCP | 0.3–3 Hz, about 0.6–1 s | Ofner 2017 |
| CSP components | 1–3 pairs out of 8 | Blankertz 2008 |
| Covariance estimator | OAS / Ledoit-Wolf | Chen 2010; Ledoit-Wolf 2004 |
| Online window / step | 1–2 s / 0.1–0.25 s | common practice |
| Smoothing | EMA/MA over 0.5–2 s; hysteresis; dwell 0.5–1 s; refractory 2–4 s | Scherer 2008 (values speculative) |
