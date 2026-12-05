# Neural Relay

EE 194: Engineering Brain and Body Interface Systems, UC Berkeley (Fall 2026)
Kian Entezari and Amin Mobedi

Neural Relay detects imagined right-hand grip from 8-channel scalp EEG and uses it to trigger electrical stimulation of a second person's hand. A PiEEG board on a Raspberry Pi streams EEG to a laptop. The decoder (ERD-only CSP with shrinkage LDA, 8–20 Hz, 2 s windows every 0.25 s) feeds a smoothing and hysteresis decision layer. Each detected grip closes a USB relay that passes a synthetic EMG burst from an ESP32 into a Backyard Brains Human-Human Interface.

**Locked-test result** (two held-out recordings, scored once): 14 of 20 imagery periods detected, 1 false activation in 4.4 min of rest, median latency 3.9 s, p = 0.001 against a time-shifted chance baseline. `mi_bci/FINAL_NUMBERS.md` lists every reported number with its source file.

## Repository layout

| Path | Contents |
|---|---|
| `data/` | 18 raw EEG recordings (`.csv`) and the 3 cue schedules (`.xlsx`) |
| `mi_bci/` | Decoding pipeline: `bci/` (library), `scripts/` (numbered analysis steps), `config/`, `models/`, `results/`, `reports/`, `tests/` |
| `mi_bci/FINAL_NUMBERS.md` | Fact sheet for every number in the report and slides |
| `mi_bci/EXPERIMENTS.md` | Log of all development runs |
| `physionet_pilot/` | First decoders, built on the public PhysioNet EEG Motor Movement/Imagery dataset before we collected our own data; not used for the final results |

## Data

- **Hardware:** PiEEG (ADS1299, 24-bit) on a Raspberry Pi 4, gold-cup electrodes with conductive paste.
- **Channels** (`ch1`–`ch8`): FC4, FC3, CP3, FCz, C4, Cz, C5, C3. Columns `ch9`–`ch16` are empty. C5 is excluded from all analyses (poor contact).
- **Reference / bias:** right mastoid (SRB1) / left mastoid.
- **Format:** one row per sample: `timestamp` (Unix seconds), then the channel values in µV. The nominal rate is 250 Hz; the pipeline re-grids each file onto a uniform 250 Hz grid from the timestamps.
- **Protocol:** one healthy participant, two sessions on 28 Nov 2026, alternating between imagining a firm right-hand grip and resting on spoken cues, without moving. `mi_bci/config/dataset.yaml` lists each recording's schedule, block and session.
- **Splits** (`mi_bci/DATA_SPLITS.json`): 15 development recordings and 3 locked test recordings (`trial_10`, `long_6`, `s2_run04`).

## Setup

Requires Python 3.11 or newer.

```bash
cd mi_bci
pip install -r requirements.txt
pip install -e .
```

## Reproduce the locked test

The locked test was run once and is protected by a lock file. To re-verify it:

```bash
cd mi_bci
rm results/final_test/LOCK
python scripts/90_final_test.py --confirm FINAL
```

This takes about 3 minutes. It loads the pre-specified models from `models/`, replays the locked test recordings through the online decoder and decision layer, and rewrites `results/final_test/summary.json`. The numbers should match the committed version.

Run the test suite with `python -m pytest -q` from `mi_bci/`. Three online-streaming tests need the local live-server code (not included) and fail without it.

## Not included

The live acquisition monitor, the stimulation control script and the ESP32 firmware were run locally and are not in this repository.

## AI use

Claude (Anthropic) was used as a collaborator to help write and run analysis code, generate figures, and draft and edit the presentation and report.
