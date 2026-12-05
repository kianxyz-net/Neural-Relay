# FINAL NUMBERS: class presentation fact sheet

Every number below is copied from a project file, and its source path is given next to it (paths are
relative to `mi_bci/`). Long decimals are rounded to 3 places; nothing is estimated. Where a value
does not exist in the files, the cell says **not in files**. Nothing was re-run to make this sheet.

Files marked *(local only)* exist on the project computer but are not in the GitHub repository.

Naming used throughout (from `config/dataset.yaml`, `DATA_SPLITS.json`):
- **Session 1** = blocks A, B, C (2026-11-28 afternoon). **Session 2** = block D (2026-11-28 evening).
- **Dev** = 15 development recordings. **Locked test** = `trial_10`, `long_6`, `s2_run04`, evaluated once.

---

## 1. Final decoder

Pre-registered primary decoder: **`csp_erd_8-20`** (`config/final_decoder.yaml`, v2).

| Item | Value | Source |
|---|---|---|
| Model file | `models/csp_erd_8-20.joblib` (+ sidecar `models/csp_erd_8-20.json`) | `config/final_decoder.yaml` |
| Model sha256 | `34039a27e919a2d934b434d64207a60ea03bcf0bd360eb30885930b18f1d9a59` | `results/final_test/summary.json` |
| Channels used (7) | FC4, FC3, CP3, FCz, C4, Cz, C3 | `models/csp_erd_8-20.json` (`prep.channels`) |
| C5 included? | **No.** C5 is excluded ("C5 is bad in 13 of 18 recordings and is excluded everywhere") | `models/csp_erd_8-20.json`; `reports/final_report.md` §3 |
| Reference | none (native right-mastoid reference) | `models/csp_erd_8-20.json`; `config/dataset.yaml` |
| Band | 8–20 Hz, 4th-order Butterworth, causal | `models/csp_erd_8-20.json` (`band`, `order`, `causal`) |
| Other filters | 0.5 Hz high-pass, 60 Hz notch | `models/csp_erd_8-20.json` (`highpass_hz`, `notch_hz`) |
| Window / step | 2.0 s / 0.25 s | `models/csp_erd_8-20.json` (`win_s`, `step_s`) |
| Step as stated in reports | 0.248 s | `reports/offline_comparison.md` (Protocol); `reports/final_report.md` §6 |
| Spatial filter | CSP keeping 2 ERD filters (MI power decrease), `n_components: 2` | `config/final_decoder.yaml`; `models/csp_erd_8-20.json` |
| Classifier | shrinkage LDA (`csp_erd_slda`) | `models/csp_erd_8-20.json` |
| Training recordings | long_4, s2_run01, s2_run02, s2_run03 (all dev no-object recordings, blocks C+D) | `models/csp_erd_8-20.json` (`trained_on`) |
| Training windows | 3061 | `models/csp_erd_8-20.json` (`n_train_windows`) |
| Labels | lag 0.5 s, MI from cue + 1.0 s, rest from rest cue + 2.0 s, baseline rest not used | `models/csp_erd_8-20.json` (`label`) |

**Decision layer (online), FSM with EMA smoothing and hysteresis.** Source: `models/csp_erd_8-20.json` (`decision.params`).

| Parameter | Value |
|---|---|
| EMA alpha | 0.3934693402873666 (selection id says `tau_s=0.5`) |
| ON threshold | 0.7 |
| OFF threshold | 0.4 |
| dwell_n (ticks above ON before GRIP) | 2 (selection id: `dwell_s=0.5`) |
| off_dwell_n | 2 |
| min_on_s | 1.0 |
| refractory_s | 0.0 |

How these were chosen: LORO over the 4 training recordings, target 1.0 FA/min, grid size 101, adaptation none.
Inner result: hit 0.675, FA/min 0.773, latency 6.192 s (`models/csp_erd_8-20.json`, `decision_selection`).

**Offline (window-level) threshold:** 0.378 for `csp_erd_8-20` (`results/final_test/offline.csv`, `threshold` column;
chosen by inner LORO, Youden, per `config/final_decoder.yaml`).

**Signal-quality gate:** flat std 0.05 µV, p2p 250 µV, max interpolated fraction 0.15, max invalid fraction 0.03,
max bad channels 0 (`models/csp_erd_8-20.json`, `quality`).

**Why ERD-only CSP instead of 4-filter CSP:** the top-weighted filter of the 4-filter CSP was an MI>rest filter at FC4/C4
matching the EMG-like topography; ERD-only transfers far better (S1→S2 0.83 vs 0.67; object→no-object 0.80 vs 0.70)
(`config/final_decoder.yaml`, v2 amendment).

---

## 2. Stimulation run (decoder → `stim.pulse()`)

**It was run on replay, not live.** All runs that fired pulses with this decoder used `CsvReplaySource`
(`results/live/<session>/meta.json`, `source` field, *(local only)*). The replayed recording is the
locked-test recording `s2_run04`: the session `meta.json` files do not store the recording name, but every pulse
time equals a GRIP onset in `results/final_test/events_s2_run04.csv` (e.g. 24.316 s vs 24.32 s, 55.068 vs 55.07,
249.004 vs 249.0), and `demo.sh` *(local only)* replays `s2_run04` with this model.


**Decoder and threshold that drove it:** `models/csp_erd_8-20.joblib`, FSM ON 0.7 / OFF 0.4 (section 1)
(`results/live/20261129_183500_replay/meta.json`, sidecar copy). The `p_smooth` value at each pulse was 0.707–0.737
(`results/live/20261129_183500_replay/stim_log.jsonl`).

**How it connects to `stim.pulse()`** (`scripts/31_live.py`, `bci/online/stim_bridge.py`, `../stim.py`, all *(local only)*):
1. `scripts/31_live.py --stim dry|real` builds a `StimBridge` around either `DryStim` (log only) or the real `Stim` from `../stim.py`.
2. The decoder's outputs go to `StimBridge.on_outputs()`. On each transition into GRIP, if armed, data is fresh and quality is OK,
   it calls `self.stim.pulse(self.pulse_ms)` (`bci/online/stim_bridge.py`, line 138).
3. `Stim.pulse()` turns the USB relay on (`AT+CH1=1`) and starts the ESP32 fake-EMG burst into the HHI (`../stim.py`).

| Safety / timing setting | Value | Source |
|---|---|---|
| Pulse length | 300 ms | `stim_log.jsonl` `init` events |
| Decoder-side refractory | 3.0 s | `stim_log.jsonl` `init` events |
| Runaway guard | max 10 pulses per 60 s | `stim_log.jsonl` `init` events |
| Max sample age to fire | 0.5 s | `stim_log.jsonl` `init` events |
| stim.py minimum gap | 2.0 s (`MIN_GAP_S`) | `../stim.py` |
| stim.py burst cap | 1000 ms (`MAX_MS`) | `../stim.py` |
| Sample age at each pulse | 0.002–0.003 s | `results/live/20261129_183500_replay/stim_log.jsonl` |

Note: `reports/live_integration.md` says `real` is allowed only with `--source live`; the code in `scripts/31_live.py`
(`make_stim`) allows `live` or `replay`, which is how the replay runs below used real mode.

**Per-session results** (all replays of `s2_run04`, 10 imagery cues; source: each session's `stim_log.jsonl`, *(local only)*)

| Session | Mode | Armed | Pulses | How it ended | Covered whole recording? |
|---|---|---|---|---|---|
| `20261129_181855_replay` | dry | no | 0 | closed | not in files |
| `20261129_182222_replay` | dry | yes | 6 | shutdown, before end of stream | no (last pulse at 175.596 s) |
| `20261129_182538_replay` | dry | yes | 6 | shutdown, before end of stream | no (last pulse at 175.596 s) |
| `20261129_182934_replay` | **real** | yes | 2 | shutdown, before end of stream | no (last pulse at 55.068 s) |
| `20261129_183500_replay` | **real** | yes | **7** | `stream ended` | **yes** |

**Full real-stimulation run (`20261129_183500_replay`), matched against the locked-test events for `s2_run04`:**

| Attempts (imagery cues) | Correct fires | False fires | Missed cues | Latency per hit (s) | Median latency |
|---|---|---|---|---|---|
| 10 | 7 | 0 | 3 (cues 6, 8, 9) | 3.82, 8.57, 3.14, 5.18, 3.77, 6.1, 6.5 | 5.184 s |

Sources: attempts, hits, misses and latencies from `results/final_test/events_s2_run04.csv` (`outcome`, `latency_s`);
false fires and median latency from `results/final_test/online.csv` (`s2_run04`, `csp_erd_8-20`: `n_fa` 0,
`latency_median_s` 5.184). The 7 pulse times in `stim_log.jsonl` are the 7 HIT `grip_on_s` values in the events file.
Latency is measured from the planned cue + 0.5 s lag, not from the participant's intention (`reports/online_eval.md` header;
`reports/final_report.md` §4).

Whether the HHI produced a visible hand movement on each pulse: **not in files.**

---

## 3. Ranking of decoders

**Order used:** decoders evaluated on the locked test first, ordered by joint chance p; then dev-only decoders, ordered by
dev within_CD AUROC. All AUROC values are recording-level mean ± SD over held-out recordings (dev confidence intervals:
**not in files**; only SDs are reported).

### 3a. Summary table

| Rank | Decoder | Dev AUROC within_CD (4 rec) | Dev AUROC within_D (3 rec) | Dev AUROC S1→S2 (12 train / 3 test rec) | Dev online within_CD (4 rec, 40 MI episodes): hit / FA/min / latency | Locked test: hits (95 % CI) | Locked FA/min (95 % CI) | Locked median latency | Locked joint p |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **ERD-only CSP (2 filters) + sLDA, 8–20 Hz** (primary) | 0.787 ± 0.128 | 0.838 ± 0.092 | 0.832 ± 0.088 | 0.60 ± 0.12 / 1.00 ± 0.81 / 6.3 ± 1.9 s | 14/20 = 0.70 (0.481–0.855) | 0.229 (0.006–1.275), 1 FA | 3.852 s | 0.001 |
| 2 | CSP (4 filters) + sLDA, 8–20 Hz | 0.830 ± 0.064 † | 0.844 ± 0.089 † | 0.669 ± 0.021 † | 0.65 ± 0.17 / 1.10 ± 1.03 / 5.9 ± 1.1 s | 14/20 = 0.70 (0.481–0.855) | 0.686 (0.142–2.006), 3 FA | 4.748 s | 0.011 |
| 3 | CSP (4 filters) + sLDA, 8–30 Hz | 0.839 ± 0.057 | 0.859 ± 0.063 | 0.836 ± 0.063 | 0.75 ± 0.06 / 0.75 ± 0.70 / 5.2 ± 0.5 s | 12/20 = 0.60 (0.387–0.781) | 1.373 (0.504–2.988), 6 FA | 4.512 s | 0.035 |
| 4 | Riemannian tangent space + LR, 8–20 Hz | 0.831 ± 0.058 | 0.832 ± 0.064 | 0.642 ± 0.032 | 0.65 ± 0.29 / 1.52 ± 1.18 / 3.9 ± 1.5 s | not in files | not in files | not in files | not in files |
| 5 | Filter-bank TS (8–13, 13–20 Hz) | 0.83 ± 0.05 | 0.82 ± 0.06 | 0.58 ± 0.04 | not in files | not in files | not in files | not in files | not in files |
| 6 | Filter-bank CSP (8–13, 13–20 Hz) | 0.83 ± 0.07 | 0.85 ± 0.06 | 0.60 ± 0.03 | not in files | not in files | not in files | not in files | not in files |
| 7 | Riemannian MDM, 8–20 Hz | 0.789 ± 0.128 | 0.841 ± 0.082 | 0.785 ± 0.060 | not in files | not in files | not in files | not in files | not in files |
| 8 | log-variance + sLDA (baseline), 8–20 Hz | 0.737 ± 0.142 | 0.831 ± 0.047 | 0.590 ± 0.050 | not in files | not in files | not in files | not in files | not in files |
| 9 | Band power (8–13, 13–20 Hz) | 0.73 ± 0.14 | 0.83 ± 0.05 | 0.55 ± 0.07 | not in files | not in files | not in files | not in files | not in files |
| 10 | EMG control: CSP 30–45 Hz | 0.674 ± 0.070 | 0.684 ± 0.026 | 0.640 ± 0.070 | not in files | not in files | not in files | not in files | not in files |
| 11 | EMG control: TS-LR 30–45 Hz | 0.644 ± 0.077 | 0.658 ± 0.094 | 0.624 ± 0.060 | not in files | not in files | not in files | not in files | not in files |

Sources:
- Dev AUROC for rows 1 and 2: `EXPERIMENTS.md` rows `R_csp_erd_8-20_nobase__*` and `R_csp_8-20_nobase__*` (both trained without baseline rest, the same setting as the final decoder).
- † For 4-filter CSP *with* baseline rest (the common protocol): within_CD 0.828 ± 0.051, within_D 0.849 ± 0.066, S1→S2 0.762 ± 0.045 (`EXPERIMENTS.md`, `P1_csp_8-20__*`).
- Dev AUROC for rows 3, 4, 7, 8, 10 and 11: `EXPERIMENTS.md` rows `P3_csp_8-30__*`, `P1_ts_lr_8-20__*`, `P1_mdm_8-20__*`, `P1_logvar_8-20__*`, `P3_csp_30-45__*` and `P3_ts_lr_30-45__*`.
- Dev AUROC for rows 5, 6 and 9: `reports/offline_comparison.md` §1 (2-decimal values).
- Dev online: `reports/online_eval.md`, `## within_CD`, target 1.0 FA/min, adapt none (candidates `csp_erd_8-20`, `csp_8-20`, `csp_8-30`, `ts_8-20`). That report's header says "Candidates are provisional (Phase 5 still running)".
- Locked test: `results/final_test/summary.json` (`pooled_online`).

### 3b. Dev views: number of recordings and trials

| View | Recordings | MI episodes scored online | Source |
|---|---|---|---|
| within_A (LORO) | 9 | not in files | `DATA_SPLITS.json` |
| within_BC (LORO) | 3 | not in files | `DATA_SPLITS.json` |
| within_CD (LORO) | 4 | 40 | `DATA_SPLITS.json`; `reports/online_eval.md` (missed/episodes column) |
| within_D (LORO) | 3 | 30 | `DATA_SPLITS.json`; `reports/online_eval.md` |
| pooled (LORO) | 15 | 150 | `DATA_SPLITS.json`; `reports/online_eval.md` |
| S1→S2 (transfer) | 12 train → 3 test | not in files | `DATA_SPLITS.json` |
| object→no-object (transfer) | 11 train → 4 test | not in files | `DATA_SPLITS.json` |

MI trials retained in the dev set (2 s windows): 82 (A) / 20 (B) / 10 (C) / 30 (D); 5966 dev windows (`PROGRESS.md`, Phase 1).
Trial counts used for trial-level AUROC in the Riemannian report: within_A 168, within_D 63, pooled 294 (`reports/riemann_dev.md` §e).

### 3c. Dev online, all views (target 1.0 FA/min, adapt none)

Source: `reports/online_eval.md`. Values are mean ± SD across recordings.

| Candidate | View | Hit rate | Missed / episodes | FA/min | FAs | Latency median (s) |
|---|---|---|---|---|---|---|
| csp_erd_8-20 | within_D | 0.80 ± 0.26 | 6/30 | 1.11 ± 0.23 | 9 | 5.3 ± 1.5 |
| csp_erd_8-20 | within_CD | 0.60 ± 0.12 | 16/40 | 1.00 ± 0.81 | 9 | 6.3 ± 1.9 |
| csp_erd_8-20 | pooled | 0.31 ± 0.30 | 103/150 | 0.99 ± 1.67 | 19 | 4.5 ± 2.0 |
| csp_8-20 | within_D | 0.63 ± 0.15 | 11/30 | 0.65 ± 0.32 | 5 | 5.7 ± 1.3 |
| csp_8-20 | within_CD | 0.65 ± 0.17 | 14/40 | 1.10 ± 1.03 | 10 | 5.9 ± 1.1 |
| csp_8-20 | pooled | 0.50 ± 0.29 | 75/150 | 0.86 ± 0.98 | 19 | 4.3 ± 1.4 |
| ts_8-20 | within_D | 0.60 ± 0.30 | 12/30 | 1.09 ± 1.22 | 8 | 4.0 ± 1.9 |
| ts_8-20 | within_CD | 0.65 ± 0.29 | 14/40 | 1.52 ± 1.18 | 14 | 3.9 ± 1.5 |
| ts_8-20 | pooled | 0.55 ± 0.25 | 68/150 | 0.95 ± 0.93 | 20 | 4.3 ± 1.2 |
| csp_8-30 | within_D | 0.77 ± 0.06 | 7/30 | 1.17 ± 0.69 | 10 | 3.8 ± 0.8 |
| csp_8-30 | within_CD | 0.75 ± 0.06 | 10/40 | 0.75 ± 0.70 | 7 | 5.2 ± 0.5 |
| csp_8-30 | pooled | 0.50 ± 0.31 | 75/150 | 0.84 ± 0.95 | 19 | 3.9 ± 1.3 |

### 3d. Block-permutation tests (1000 permutations, dev)

Source: `results/permutation_primary.json`.

| Decoder / view | Observed AUROC | Null mean | Null 95th pct | p |
|---|---|---|---|---|
| csp_erd_8-20 within_D | 0.839 | 0.497 | 0.577 | 0.001 |
| csp_erd_8-20 within_CD | 0.790 | 0.497 | 0.567 | 0.001 |
| csp_erd_8-20 within_A | 0.682 | 0.500 | 0.572 | 0.001 |
| csp_8-20 within_D | 0.844 | 0.501 | 0.589 | 0.001 |
| csp_8-20 within_CD | 0.828 | 0.501 | 0.580 | 0.001 |
| csp_8-20 within_A | 0.733 | 0.501 | 0.581 | 0.001 |

Block A is also p = 0.001, so significance alone does not exclude confounds (`reports/review_resolution.md`, M4).

---

## 4. Locked test (run once, 2026-11-29 00:44:22; not re-run)

Lock file: `results/final_test/LOCK` (timestamp 2026-11-29 00:44:22). Split hash `ab480085…`; code snapshot sha256 `f0a35bfb…`
(`results/final_test/summary.json`). Deployment-like recordings: `long_6` (block C), `s2_run04` (block D). Block A check: `trial_10`
(offline only; model trained on all 15 dev recordings; "NOT as evidence of MI decoding") (`config/final_decoder.yaml`).

### 4a. Pooled online result (long_6 + s2_run04, 20 MI episodes, 4.371 min of rest)

Source: `results/final_test/summary.json` (`pooled_online`).

| Decoder | Role | Hits | Hit rate (Wilson 95 % CI) | FAs | FA/min (Poisson 95 % CI) | Median latency | Null hit mean / 95th | p_hit | Null FA/min mean / 5th | p_fa | p_joint |
|---|---|---|---|---|---|---|---|---|---|---|---|
| csp_erd_8-20 | primary | 14/20 | 0.70 (0.481–0.855) | 1 | 0.229 (0.006–1.275) | 3.852 s | 0.352 / 0.55 | 0.001 | 2.014 / 1.144 | 0.002 | 0.001 |
| csp_8-20 | secondary | 14/20 | 0.70 (0.481–0.855) | 3 | 0.686 (0.142–2.006) | 4.748 s | 0.373 / 0.6 | 0.011 | 2.200 / 1.144 | 0.017 | 0.011 |
| csp_8-30 | secondary | 12/20 | 0.60 (0.387–0.781) | 6 | 1.373 (0.504–2.988) | 4.512 s | 0.391 / 0.55 | 0.050 | 2.627 / 1.373 | 0.061 | 0.035 |

### 4b. Online, per recording

Source: `results/final_test/online.csv`.

| Recording | Decoder | Hits / episodes | Hit rate | FAs | Rest min | FA/min | Median latency (s) | Deactivation latency (s) | Balanced acc (all) | State flips/min | p_hit vs null | Compute ms mean / p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| long_6 | csp_erd_8-20 | 7/10 | 0.7 | 1 | 2.108 | 0.474 | 3.248 | 2.832 | 0.543 | 8.158 | 0.001 | 0.145 / 0.158 |
| s2_run04 | csp_erd_8-20 | 7/10 | 0.7 | 0 | 2.263 | 0.0 | 5.184 | 1.880 | 0.629 | 4.874 | 0.003 | 0.145 / 0.148 |
| long_6 | csp_8-20 | 6/10 | 0.6 | 3 | 2.108 | 1.423 | 6.112 | 2.768 | 0.518 | 7.368 | 0.181 | 0.151 / 0.159 |
| s2_run04 | csp_8-20 | 8/10 | 0.8 | 0 | 2.263 | 0.0 | 4.068 | 1.828 | 0.680 | 6.499 | 0.028 | 0.148 / 0.158 |
| long_6 | csp_8-30 | 5/10 | 0.5 | 4 | 2.108 | 1.897 | 5.656 | 0.136 | 0.516 | 4.737 | 0.314 | 0.149 / 0.160 |
| s2_run04 | csp_8-30 | 7/10 | 0.7 | 2 | 2.263 | 0.884 | 2.704 | −0.528 | 0.645 | 5.571 | 0.074 | 0.148 / 0.159 |

Primary decoder, event by event (`results/final_test/events_long_6.csv`, `results/final_test/events_s2_run04.csv`):

| Recording | Cue # | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | False activations |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| long_6 | outcome (latency s) | HIT (9.27) | HIT (3.89) | HIT (1.47) | HIT (2.53) | MISS | MISS | HIT (3.25) | HIT (6.06) | MISS | HIT (3.24) | 1 (185.02–190.72 s) |
| s2_run04 | outcome (latency s) | HIT (3.82) | HIT (8.57) | HIT (3.14) | HIT (5.18) | HIT (3.77) | MISS | HIT (6.1) | MISS | MISS | HIT (6.5) | 0 |

The 3 misses had a smoothed probability peaking at about 0.55–0.65, just under the 0.7 ON threshold (`reports/final_report.md` §6).

### 4c. Offline (window level), per recording

Source: `results/final_test/offline.csv`. Threshold = training-derived (inner LORO, Youden). Trial AUROC CI = bootstrap 95 % over trials.

| Recording | Decoder | Labels | Threshold | Window AUROC | Trial AUROC (95 % CI) | n trials | Balanced acc | Recall | Specificity | FPR | Precision | F1 | TN / FP / FN / TP | n windows |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| long_6 | csp_erd_8-20 | no_baseline | 0.378 | 0.761 | 0.88 (0.687–1.0) | 20 | 0.672 | 0.866 | 0.478 | 0.522 | 0.453 | 0.595 | 193 / 211 / 27 / 175 | 606 |
| s2_run04 | csp_erd_8-20 | no_baseline | 0.378 | 0.940 | 1.0 (1.0–1.0) | 20 | 0.879 | 0.858 | 0.9 | 0.1 | 0.846 | 0.852 | 396 / 44 / 40 / 242 | 722 |
| long_6 | csp_erd_8-20 | with_baseline | 0.378 | 0.759 | 0.882 (0.712–1.0) | 21 | 0.665 | 0.866 | 0.463 | 0.537 | 0.416 | 0.562 | 212 / 246 / 27 / 175 | 660 |
| s2_run04 | csp_erd_8-20 | with_baseline | 0.378 | 0.910 | 0.982 (0.926–1.0) | 21 | 0.848 | 0.858 | 0.838 | 0.162 | 0.752 | 0.801 | 414 / 80 / 40 / 242 | 776 |
| trial_10 | csp_erd_8-20 (block A model) | no_baseline | 0.400 | 0.504 | 0.55 (0.265–0.844) | 16 | 0.550 | 0.439 | 0.661 | 0.339 | 0.462 | 0.45 | 41 / 21 / 23 / 18 | 103 |
| long_6 | csp_8-20 | no_baseline | 0.287 | 0.753 | 0.87 (0.672–1.0) | 20 | 0.634 | 0.906 | 0.361 | 0.639 | 0.415 | 0.569 | 146 / 258 / 19 / 183 | 606 |
| s2_run04 | csp_8-20 | no_baseline | 0.287 | 0.969 | 1.0 (1.0–1.0) | 20 | 0.916 | 0.968 | 0.864 | 0.136 | 0.820 | 0.888 | 380 / 60 / 9 / 273 | 722 |
| long_6 | csp_8-20 | with_baseline | 0.287 | 0.749 | 0.873 (0.682–0.991) | 21 | 0.623 | 0.906 | 0.341 | 0.659 | 0.377 | 0.533 | 156 / 302 / 19 / 183 | 660 |
| s2_run04 | csp_8-20 | with_baseline | 0.287 | 0.952 | 1.0 (1.0–1.0) | 21 | 0.891 | 0.968 | 0.814 | 0.186 | 0.748 | 0.844 | 402 / 92 / 9 / 273 | 776 |
| trial_10 | csp_8-20 (block A model) | no_baseline | 0.331 | 0.644 | 0.717 (0.417–0.967) | 16 | 0.603 | 0.610 | 0.597 | 0.403 | 0.5 | 0.549 | 37 / 25 / 16 / 25 | 103 |
| long_6 | csp_8-30 | no_baseline | 0.316 | 0.740 | 0.83 (0.606–0.978) | 20 | 0.671 | 0.881 | 0.460 | 0.540 | 0.449 | 0.595 | 186 / 218 / 24 / 178 | 606 |
| s2_run04 | csp_8-30 | no_baseline | 0.316 | 0.961 | 1.0 (1.0–1.0) | 20 | 0.910 | 0.940 | 0.880 | 0.120 | 0.833 | 0.883 | 387 / 53 / 17 / 265 | 722 |
| long_6 | csp_8-30 | with_baseline | 0.316 | 0.742 | 0.845 (0.643–0.981) | 21 | 0.664 | 0.881 | 0.448 | 0.552 | 0.413 | 0.562 | 205 / 253 / 24 / 178 | 660 |
| s2_run04 | csp_8-30 | with_baseline | 0.316 | 0.942 | 1.0 (1.0–1.0) | 21 | 0.883 | 0.940 | 0.826 | 0.174 | 0.755 | 0.837 | 408 / 86 / 17 / 265 | 776 |
| trial_10 | csp_8-30 (block A model) | no_baseline | 0.337 | 0.691 | 0.75 (0.473–1.0) | 16 | 0.684 | 0.659 | 0.710 | 0.290 | 0.6 | 0.628 | 44 / 18 / 14 / 27 | 103 |

Tangent space + LR, MDM and the other dev-only decoders were never run on the locked test: **not in files**.

What the pre-registration expected: "hit 0.5-0.8 at ~1 FA/min with wide CIs (20 episodes)" (`config/final_decoder.yaml`, `dev_expectation`).

---

## 5. C5

### 5a. C5 status per recording

Source: `config/channel_quality.yaml` (per-recording `C5: verdict`). Summary: "C5 is bad in 13/18 recordings" (`reports/offline_comparison.md`);
`recommended_global_excluded: [C5]` (`config/channel_quality.yaml`).

| Recording | Block | C5 | C3 | FC3 |
|---|---|---|---|---|
| trial_1 | A | bad | bad | suspicious |
| trial_2 | A | bad | suspicious | suspicious |
| trial_3 | A | bad | suspicious | bad |
| trial_4 | A | bad | suspicious | good |
| trial_5 | A | suspicious | suspicious | good |
| trial_6a | A | good | suspicious | good |
| trial_6b | A | bad | good | good |
| trial_8 | A | bad | good | good |
| trial_9 | A | bad | good | good |
| trial_10 (locked) | A | bad | good | good |
| long_2 | B | bad | good | good |
| long_3 | B | bad | suspicious | good |
| long_4 | C | bad | good | good |
| long_6 (locked) | C | good | good | good |
| s2_run01 | D | bad | good | good |
| s2_run02 | D | bad | good | good |
| s2_run03 | D | suspicious | good | good |
| s2_run04 (locked) | D | suspicious | good | good |

Counted from that file: 13 bad, 3 suspicious, 2 good. In trial_1, the reason given for C5 includes "p2p>200uV in 41% windows",
"30-45Hz power z=11.6" and "isolated pair with C3 (r=0.92 …): bridge/shared contact" (`config/channel_quality.yaml`).
"C3 is bridged to C5 in trials 1–4, and FC3 floated in trial 3" (`reports/final_report.md` §3).

### 5b. With vs without C5 (dev, 8–20 Hz, 2 s; recording-level AUROC mean ± SD)

Source: `reports/offline_comparison.md` §1 and §5. "Without C5" = common protocol (`P1_*`); "all 8" = `P6_*_all8ch`.

| Model | Channels | within_A | within_BC | within_CD | within_D | pooled | S1→S2 | S2→S1 | object→no-object |
|---|---|---|---|---|---|---|---|---|---|
| CSP + sLDA | without C5 | 0.69±0.15 | 0.79±0.09 | 0.83±0.05 | 0.85±0.07 | 0.77±0.12 | 0.76±0.05 | 0.65±0.17 | 0.79±0.06 |
| CSP + sLDA | all 8 (with C5) | 0.68±0.13 | 0.78±0.09 | 0.81±0.08 | 0.84±0.09 | 0.75±0.11 | **0.52±0.03** | 0.61±0.15 | **0.52±0.23** |
| TS + LR | without C5 | 0.75±0.14 | 0.78±0.12 | 0.83±0.06 | 0.83±0.06 | 0.79±0.13 | 0.64±0.03 | 0.69±0.16 | 0.67±0.12 |
| TS + LR | all 8 (with C5) | 0.77±0.14 | 0.76±0.11 | 0.82±0.06 | 0.83±0.07 | 0.79±0.13 | 0.64±0.02 | 0.68±0.16 | 0.68±0.13 |

Balanced accuracy at the train-derived threshold, CSP + sLDA: S1→S2 0.70 without C5 vs 0.53 with all 8; object→no-object 0.71 vs 0.55
(`reports/offline_comparison.md` §5).

Other with/without-C5 results from the earlier dev stages:
- CSP + sLDA, 8–30 Hz, stage d (AUROC mean±SD / balanced acc at 0.5 / trial AUROC) (`reports/csp_dev.md` §d):
  - within_D: all 8 0.842±0.083 / 0.75 / 0.93; −C5 0.859±0.063 / 0.78 / 0.95.
  - S1→S2: all 8 0.802±0.065 / 0.55 / 0.93; −C5 0.834±0.064 / 0.58 / 0.95.
  - within_A: all 8 0.712±0.113 / 0.50 / 0.71; −C5 0.706±0.148 / 0.51 / 0.70.
- TS-LR, stage e (`reports/riemann_dev.md` §e):
  - within_D: all 8 0.881 ± 0.096 (balanced acc 0.727); −C5 0.900 ± 0.080 (0.822).
  - within_A: all 8 0.768 ± 0.118; −C5 0.763 ± 0.134.
  - pooled: all 8 0.812 ± 0.109; −C5 0.811 ± 0.117.

With vs without C5 on the locked test: **not in files** (only the without-C5 decoder was run).

---

## 6. Most useful channels

Dropping each of the 8 channels one at a time (leave-one-channel-out): **not in files.** Only these subsets were tested.

### 6a. Channel subsets, CSP + sLDA (8–30 Hz, 2 s), stage d

Source: `reports/csp_dev.md` §d. Each cell: AUROC mean±SD / balanced accuracy at 0.5 / trial AUROC.

| Channels | within_A | within_D | within_BC | pooled | S1→S2 | object→no-object |
|---|---|---|---|---|---|---|
| all 8 | 0.712±0.113 / 0.50 / 0.71 | 0.842±0.083 / 0.75 / 0.93 | 0.786±0.092 / 0.69 / 0.91 | 0.714±0.124 / 0.58 / 0.75 | 0.802±0.065 / 0.55 / 0.93 | 0.808±0.074 / 0.52 / 0.95 |
| −FC3 | 0.731±0.162 / 0.52 / 0.73 | 0.840±0.092 / 0.76 / 0.92 | 0.770±0.079 / 0.67 / 0.89 | 0.717±0.117 / 0.59 / 0.76 | 0.818±0.066 / 0.54 / 0.94 | 0.821±0.057 / 0.53 / 0.96 |
| −C5 | 0.706±0.148 / 0.51 / 0.70 | 0.859±0.063 / 0.78 / 0.95 | 0.808±0.108 / 0.70 / 0.92 | 0.760±0.126 / 0.64 / 0.81 | 0.834±0.064 / 0.58 / 0.95 | 0.841±0.054 / 0.56 / 0.96 |
| −C5 −FC3 | 0.728±0.161 / 0.53 / 0.72 | 0.852±0.076 / 0.76 / 0.95 | 0.805±0.091 / 0.70 / 0.92 | 0.765±0.134 / 0.63 / 0.82 | 0.837±0.061 / 0.58 / 0.95 | 0.843±0.052 / 0.56 / 0.96 |
| left only {FC3, CP3, C3, C5, Cz} | 0.615±0.126 / 0.51 / 0.57 | 0.823±0.067 / 0.73 / 0.91 | 0.705±0.090 / 0.60 / 0.76 | 0.572±0.161 / 0.51 / 0.58 | 0.263±0.065 / 0.32 / 0.15 | 0.380±0.269 / 0.39 / 0.34 |
| left without C5 {FC3, CP3, C3, Cz} | 0.597±0.123 / 0.50 / 0.54 | 0.808±0.064 / 0.70 / 0.92 | 0.776±0.025 / 0.59 / 0.78 | 0.629±0.131 / 0.50 / 0.63 | 0.263±0.058 / 0.35 / 0.13 | 0.359±0.269 / 0.42 / 0.30 |

### 6b. Channel subsets, 8–20 Hz common protocol

Source: `reports/offline_comparison.md` §5. AUROC mean ± SD.

| Model | Channels | within_A | within_CD | within_D | pooled | S1→S2 | object→no-object |
|---|---|---|---|---|---|---|---|
| CSP + sLDA | −C5 | 0.69±0.15 | 0.83±0.05 | 0.85±0.07 | 0.77±0.12 | 0.76±0.05 | 0.79±0.06 |
| CSP + sLDA | −C5 −FC3 | 0.71±0.15 | 0.83±0.05 | 0.85±0.07 | 0.78±0.12 | 0.76±0.04 | 0.79±0.06 |
| TS + LR | −C5 | 0.75±0.14 | 0.83±0.06 | 0.83±0.06 | 0.79±0.13 | 0.64±0.03 | 0.67±0.12 |
| TS + LR | −C5 −FC3 | 0.76±0.15 | 0.83±0.06 | 0.84±0.07 | 0.78±0.13 | 0.64±0.02 | 0.67±0.12 |

### 6c. Channel subsets, Riemannian (TS-LR) dev stages

Source: `reports/riemann_dev.md` §e and §e2. AUROC mean ± SD.

| Channels | within_A | within_D | pooled | Source |
|---|---|---|---|---|
| all 8 | 0.768 ± 0.118 | 0.881 ± 0.096 | 0.812 ± 0.109 | §e |
| −C5 | 0.763 ± 0.134 | 0.900 ± 0.080 | 0.811 ± 0.117 | §e |
| −C5 −FC3 | 0.744 ± 0.150 | 0.904 ± 0.079 | 0.819 ± 0.126 | §e |
| all 8 | 0.766 ± 0.146 | 0.884 ± 0.101 | 0.821 ± 0.114 | §e2 |
| −C5 | 0.746 ± 0.149 | 0.885 ± 0.105 | 0.819 ± 0.117 | §e2 |
| −C5 −C3 | 0.725 ± 0.146 | 0.882 ± 0.114 | 0.813 ± 0.119 | §e2 |

### 6d. Which channels carry the imagery signal

Per-channel log-variance change, MI − rest (dB), all 8 channels, no re-reference (`reports/riemann_dev.md` §i):

| View | Band | FC4 | FC3 | CP3 | FCz | C4 | Cz | C5 | C3 |
|---|---|---|---|---|---|---|---|---|---|
| within_D | 8–13 Hz | −0.84 | −0.53 | **−2.48** | −0.68 | **−2.13** | −1.18 | −0.65 | −1.3 |
| within_D | 13–20 Hz | −0.27 | −0.23 | −0.84 | −0.39 | −0.88 | −0.63 | 0.38 | −0.57 |
| within_D | 20–30 Hz | 0.32 | 0.39 | −0.2 | 0.08 | 0.01 | −0.13 | 0.73 | 0.02 |
| within_A | 8–13 Hz | 0.5 | 0.04 | 0.44 | 0.1 | −0.4 | −0.35 | −0.96 | −0.81 |
| within_A | 13–20 Hz | 0.46 | 0.01 | 0.42 | 0.05 | 0.02 | −0.23 | −0.59 | −0.63 |
| within_A | 20–30 Hz | 0.93 | 0.44 | 0.5 | 0.43 | 0.74 | 0.24 | −0.16 | −0.11 |

CSP patterns (`reports/csp_dev.md` §k):
- Block D top MI>rest component (λ 0.589): FC4 holds 0.787 of the energy and C4 0.16. It may reflect muscle tension.
- The rest>MI (ERD) components: CP3 holds 73 % in one; with all 8 channels, CP3 holds 51 % and C3 22 %.
- Block A patterns peak on C5 in 4 of 6 patterns ("not physiologically credible").

Block D ERD at C3, CP3, Cz and C4: "≈ −30 to −50 % power change", onset "≈ 0.8–0.9 s after the planned cue", "not left-lateralised:
C4 shows an equal or larger ERD than C3" (`reports/eda_report.md`).

---

## 7. Other facts for slides

### 7a. Data

| Item | Value | Source |
|---|---|---|
| Participants | 1 | `reports/final_report.md` |
| Recordings | 18 (dev 15, locked test 3) | `reports/inventory.md` |
| Sessions | 2 (both 2026-11-28) | `reports/final_report.md`; `reports/inventory.md` |
| Device | PiEEG, 8 channels, 250 Hz nominal | `config/dataset.yaml` |
| Montage | FC4, FC3, CP3, FCz, C4, Cz, C5, C3 | `config/dataset.yaml` |
| Reference / bias | right mastoid (SRB1) / left mastoid | `config/dataset.yaml` |
| µV per ADC code | 0.536441802978515625 | `config/dataset.yaml` |
| MI trials per run | 10 | `PROGRESS.md` |
| MI durations by schedule | 4 / 8 / 12 / 10 s | `PROGRESS.md` |
| Dev MI trials retained (A / B / C / D) | 82 / 20 / 10 / 30 | `PROGRESS.md` |
| Dev windows (2 s, 0.25 s step) | 5966 | `PROGRESS.md` |
| Missing samples, blocks A/B | 2.2–2.5 % | `PROGRESS.md` |
| Missing samples, blocks C/D | 0.17–0.27 % | `PROGRESS.md` |
| Grid drift after reconstruction | ≤ 9.7 ms | `PROGRESS.md` |
| Experiment runs logged | 415 | `reports/final_report.md` §2 |
| Common-protocol runs | 274 | `reports/final_report.md` §2 |
| Automated tests | 98 | `reports/final_report.md` §7 |
| Inference time | 0.14 ms, about 3 % of one CPU core | `reports/final_report.md` §6 |

### 7b. Blocks and sessions

Source: `config/dataset.yaml`, `reports/final_report.md` §3, `reports/inventory.md`.

| Block | Session | Recordings | Imagery length | Object in hand | Schedule file | Notes |
|---|---|---|---|---|---|---|
| A | 1 | trial_1–5, trial_6a, trial_6b, trial_8, trial_9, trial_10 (locked) | short, 4 s | yes | `EEG_manual_cue_schedule.xlsx` | acquisition filter flag reportedly on; data on disk is raw |
| B | 1 | long_2, long_3 | long | yes | `EEG_longer_trial_schedule.xlsx` | acquisition filter flag reportedly on |
| C | 1 | long_4, long_6 (locked) | long | no | `EEG_longer_trial_schedule.xlsx` | palm down, no filter |
| D | 2 | s2_run01–03, s2_run04 (locked) | long | no | `EEG_extended_trial_set_3_revised.xlsx` | electrodes re-gelled |

Session-2 recording lengths: s2_run01 368.3 s, s2_run02 284.6 s, s2_run03 275.9 s, s2_run04 271.3 s (`reports/inventory.md`).

### 7c. Known confounds and limitations

| Confound | What the files say | Source |
|---|---|---|
| **No event markers** | "No event markers exist"; labels are the planned xlsx schedule, recording start = schedule t = 0; "actual cue time" columns are empty | `reports/label_report.md` |
| **Label uncertainty** | "planned cue, unverified, ±2–4 s"; fixed lag +0.5 s, never tuned | `reports/label_report.md`; `reports/final_report.md` §3 |
| Recordings longer than schedule | by 1.0–4.1 s (median 2.4 s) | `reports/label_report.md` |
| **Verbal (spoken) cues** | Every cue (MI and rest) is followed by a spatially uniform 0.5–4 Hz transient peaking ≈ 0.7–1.0 s after the cue, ≈ 1.3–1.6× pre-cue p2p, in all blocks; judged an orienting/auditory or small-movement/ocular response, not MI-specific EMG | `reports/eda_report.md` |
| **Muscle (EMG)** | Power above about 20 Hz rises during imagery in every block, most at FC4/C4; no EMG electrodes | `reports/final_report.md` §1 |
| EMG control decoders | 30–45 Hz models reach 0.62–0.71 AUROC, below 8–20 Hz in C/D but above chance | `reports/offline_comparison.md` (Interpretation 3) |
| Block A | no consistent ERD; ERD-only decoder at chance on held-out trial_10 (window AUROC 0.504) | `reports/final_report.md` §1; `results/final_test/offline.csv` |
| Baseline rest | early baseline differs from inter-trial rest (drift); in block A it is scored MI-like (mean p 0.49 vs 0.39) | `reports/offline_comparison.md` (Interpretation 5) |
| Output-scale shift between recordings | at the training threshold, long_6 had a 52 % window false-positive rate offline (FPR 0.522) | `reports/final_report.md` §1; `results/final_test/offline.csv` |
| Leakage demo | random window splits inflate block-A AUROC 0.63 → 0.73 | `reports/final_report.md` §4 |
| Bad channels | C5 bad in 13/18; C3 bridged to C5 in trials 1–4; FC3 floated in trial 3 | `reports/final_report.md` §3 |
| Sample drops / glitches | ~2.3 % samples lost with the filter on; SPI glitches and C3 spikes up to 280 mV, masked and interpolated | `reports/final_report.md` §3 |
| Lateralisation | ERD is bilateral rather than contralateral | `reports/final_report.md` §1 |
| Latency definition | measured from the planned cue, not the participant's intention | `reports/final_report.md` §4 |

### 7d. One-line takeaways (quoted)

- "Treat the numbers as a promising proof of concept, not a validated BCI." (`reports/final_report.md` §1)
- "Within a session, tangent space and CSP are equivalent … Across sessions, CSP generalises much better." (`reports/final_report.md` §5)
- "Offline AUROC did not predict online performance across recordings." (`reports/final_report.md` §6)
- "It is not yet suitable for driving stimulation hardware." (`reports/final_report.md` §8)
