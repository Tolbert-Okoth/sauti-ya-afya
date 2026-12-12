# SautiYaAfya AI Engine

FastAPI service that classifies a lung-sound recording as **Asthma/wheeze**, **Normal** or **Pneumonia** pattern.

> ⚠️ **Screening aid only.** The model detects **sounds** (crackles, wheeze-type sounds, normal breathing) in a single
> recording. It was trained and tested on children (SPRSound, Shanghai, 1 month–18 years) recorded with a stethoscope,
> not yet on phone recordings from Kenya. A diagnosis needs the whole child: several chest spots, breathing rate,
> fever and danger signs (WHO/IMCI). Do not use it for clinical decisions until validated in the target setting.

**What the classes mean** (names kept for API compatibility; `biomarkers.sound_finding` says it plainly):

| API class | Sound detected |
|---|---|
| `Pneumonia` | crackles (fine or coarse) |
| `Asthma` | wheeze-type: wheeze, rhonchi, stridor |
| `Normal` | normal breath sounds |

## How a recording is analysed

1. `audio_pipeline.load_audio` decodes the upload with ffmpeg (local files only) to 16 kHz mono, first 30 s.
2. `denoise.py` cleans the whole recording (details below) and marks stretches covered by voices, crying or
   phone friction.
3. The signal is cut into 5 s windows. Silent, clipped or mostly-noise windows are skipped. If none is usable, the
   job fails with `retake: true` and a message telling the health worker what to fix and to record again (never a
   "Low risk" result).
4. Each window is band-passed (100–2000 Hz) and turned into an 8-bit mel spectrogram, scaled relative to its own peak so
   phone volume doesn't matter.
5. MobileNetV2 scores each window and the window probabilities are averaged (`raw_model_probabilities`).
6. **Calibration** (`calibration.py`, numbers in `sauti_mobilenet_v7.calibration.json`, fitted on validation
   recordings by `calibrate.py`): `q = softmax(w · log p + b)`, one scale and offset per class. The model was
   trained with balanced classes, so its crackle score ran about twice too high; calibrated scores mean what they say
   (crackle calibration error 0.175 → 0.049 on test) and still sum to 1. `prob_pneumonia` / `prob_asthma` /
   `prob_normal` are the calibrated values. The engine refuses to start if the calibration file is missing or was
   fitted for a different model file (SHA-256 check).
7. Decision (`analyzer.decide`), from calibrated scores, with per-finding thresholds instead of the top class:

   | Condition | Result |
   |---|---|
   | crackles ≥ 0.27 | Pneumonia (crackles), **High** if ≥ admin threshold, else "Suspected", **Medium** |
   | else wheeze-type ≥ 0.22 | Asthma (wheeze), same High / Medium rule |
   | neither, normal ≥ max(admin threshold, 0.90) | Normal, **Low** |
   | neither, otherwise | "Inconclusive", **Medium** |

   The admin threshold is clamped to 0.50–0.99. The 0.27 / 0.22 thresholds catch as many validation recordings
   as the old top-class rule; the 0.90 gate keeps "Low risk" for recordings with crackles or wheeze as rare as
   before. `sound_finding` can now be "crackles and wheeze"; `finding_thresholds` lists the thresholds used.
   Test (1,219 recordings): normal recordings flagged as crackles 22.1% → 18.0%, crackle sensitivity 0.63 → 0.64,
   wheeze-type sensitivity 0.65 → 0.61 (`benchmarks/calibration_v7.json`).

8. Extras that never change the probabilities:
   - `acoustic_flags`: heuristic wheeze-like / crackle-like segment counts (unvalidated thresholds).
   - `symptoms_reported` / `danger_signs`: parsed from the symptom text (English + Kiswahili, negation-aware).
     Any WHO/IMCI danger sign sets the risk to **High**.
   - `noise_report`: what the denoiser found (hum frequencies, share of heart-sound, voice and friction frames).

## Per-child analysis (`POST /analyze_child`)

The app records **2–4 chest spots** per child and sends them together, with the breathing rate and signs:

| Form field | Meaning |
|---|---|
| `files` | 1–4 recordings (one per chest spot) |
| `age_months` | age in months (IMCI cut-offs depend on it) |
| `breaths_per_minute` | counted over a full minute (optional, but needed for the fast-breathing check) |
| `symptoms` | free text plus ticked IMCI signs (danger signs, chest indrawing, stridor, blue lips) |

Each spot is scored separately (`biomarkers.spots`, with calibrated probabilities as in `/analyze` plus the raw
ones). The child decision uses the spots' RAW crackle and wheeze scores, combined with the rules stored in
`child_rules` of the calibration file (`CRACKLE_COMBINE`, `WHEEZE_COMBINE` in `analyzer.py`; see the table below for
how each was chosen). Calibration barely changes how children rank, and a rule re-chosen on calibrated validation
children did worse on test children (crackles 0.54 / 0.85 vs 0.68 / 0.78), so the validated raw-score rules stay.
The child-level `prob_pneumonia` / `prob_asthma` are these combined raw scores. Then `classify_child`
applies WHO IMCI logic (`imci.py`): general danger sign → refer urgently; under 2 months with fast breathing,
chest indrawing or crackles → refer urgently; fast breathing / chest indrawing → IMCI pneumonia signs (or, with
wheeze, a bronchodilator trial and reassessment); crackles alone → clinician review / count breathing; wheeze alone
→ IMCI wheeze pathway; otherwise Low. The response adds `explanation` (plain text for the health worker).

On the held-out test children (`benchmarks/baseline_v7.json`, made by `evaluate_model.py`): each child gets 200
simulated visits of up to 4 random chest spots and the numbers are pooled over them; 95% intervals resample children.

| Finding | Combine rule | Sensitivity | Specificity | Children with finding |
|---|---|---|---|---|
| Crackles | mean of the 2 highest spots, ≥ 0.46 | 0.68 (0.55–0.79) | 0.78 (0.73–0.84) | ~46 of 212 |
| Wheeze-type | mean of the 2 highest spots, ≥ 0.32 | 0.71 (0.56–0.85) | 0.92 (0.88–0.95) | ~28 of 212 |

These are the rules `analyzer.py` uses. `evaluate_children.py` chooses both the combine method and the threshold on
validation children and prints the rule (copy it into `child_rules` of the calibration file). The previous rules (crackles ≥ 0.49 on the same combine; wheeze the mean
of all spots ≥ 0.28, which had been picked by looking at test children) gave 0.64 / 0.83 and 0.66 / 0.94.

Caveats: 212 test children = 128 with a SPRSound patient number plus 84 groups of anonymised recordings (release +
age + sex); without the anonymised ones crackles are 0.79 / 0.72 and wheeze 0.61 / 0.93 (128 children). Only 15
test children are under 1 year. An earlier draft quoted wheeze 0.31 / 0.97 for a threshold of 0.50: that came from
one random draw of spots, which made the validation threshold swing between about 0.2 and 0.6. The single-recording
`POST /analyze` endpoint uses calibrated scores and per-finding thresholds (see above).

## Noise handling

Removing "all noise" blindly also removes crackles and wheezes, so each noise type is treated separately
(`denoise.py`, tested in `tests/test_denoise.py` to keep crackles and wheezes intact):

| Noise | Treatment |
|---|---|
| Mains hum (50/60 Hz and harmonics) | narrow notch filters, only when the hum persists through the clip |
| Steady background (hiss, fan, engine, rain) | gain against a noise floor estimated from the quietest moments, capped at −12 dB |
| Heart sounds | low band (<200 Hz) attenuated during short heart-beat bursts |
| Voices, crying, animals (airborne) | detected by energy above 2.5 kHz relative to the lung band, muted |
| Friction / phone movement | loud, broadband, sustained (>60 ms) bursts are muted; short crackles are not matched |

Denoising alone did **not** make the model robust: what did was training on recordings with noise mixed in
(`--noise-aug-dir`), so the model learns what leftover noise looks like. See `benchmarks/README.md`.

Training (`train_robust.py`) imports the same `audio_pipeline.py`, so training and serving inputs are identical. The
checkpoint stores `PIPELINE_VERSION`; the engine refuses to start with a mismatched or missing model.

## Running

```bash
pip install -r requirements.txt          # plus ffmpeg on the system (render-build.sh installs it)
gunicorn -c gunicorn_config.py main:app  # or: python main.py
```

| Env var | Default | Purpose |
|---|---|---|
| `ALLOWED_ORIGINS` | `*` | Comma-separated frontend origins for CORS. **Set this in production.** |
| `ENGINE_API_KEY` | unset | If set, `/analyze` and `/status` require header `X-API-Key`. A key shipped in browser JS is not secret: for real protection call the engine from the Node server. |
| `MAX_UPLOAD_MB` | `10` | Upload size limit. |
| `JOB_TTL_SECONDS` | `3600` | Finished jobs are forgotten after this. |
| `MAX_JOBS` | `500` | Jobs held in memory at once. |
| `MODEL_FILE` | `sauti_mobilenet_v7.pth` | Checkpoint to load. |

Keep **one** worker: the job store is in memory.

## Retraining

```bash
pip install -r requirements-train.txt
python setup_phase4.py                  # only if ../raw_data_phase4 is missing
# noise clips for augmentation: one sub-folder per group (we used ESC-50 folds 1-3: voices, animals, impulsive, steady)
python train_robust.py --epochs 12 --noise-aug-dir /path/to/noise_train --noise-copies 2
python evaluate_noise.py --noise-dir /path/to/noise_eval   # benchmark with DIFFERENT noise clips
python -m pytest -q tests
```

- Train / validation / test are split **by patient** (`patient_key`), so the three stethoscope-filter copies of a KAUH
  recording, or several recordings of one ICBHI patient, never straddle splits.
- Files known to be mislabelled are listed with reasons in `data_exclusions.txt`.
- The epoch with the best validation macro-recall is kept. Because validation makes that choice (and chooses the
  per-child rules), the headline numbers are always the TEST numbers; validation figures are labelled as optimistic.
- Every training run saves `<model>.split.json` (which recording went to which split). Evaluate a model only on
  its own split: `python evaluate_model.py --sprsound-dir ... --model X.pth` (v7's split is frozen in
  `splits/sprsound_v7_seed42.json`). The report has child-bootstrap intervals, results per age band, calibration
  tables and child-level results, with anonymised SPRSound files grouped and excluded.
- SPRSound files without a patient number (`_age_sex_...wav`, BioCAS 2023-2025) are grouped into one
  pseudo-patient per release + age + sex (`--anonymised group`, default) or left out (`--anonymised exclude`).
  Earlier code made all 387 of them one patient, so they all landed in one split. This changes the seed-42 split,
  so a retrained model's numbers are not directly comparable with v7's.
- After retraining, re-fit the calibration for the new model file (the engine checks the SHA-256):
  `python calibrate.py --sprsound-dir ... --model X.pth --split-manifest X.split.json --report benchmarks/calibration_X.json`.
  It writes `X.calibration.json`, keeping the child rules in `PREVIOUS_RAW_CHILD_RULES` (update them from
  `evaluate_children.py` for a new model).
- `python cross_validate.py --sprsound-dir ... --folds 5` trains the recipe 5 times on patient-grouped folds and
  reports the mean and spread of the test results (slow on CPU: roughly 2 hours per fold with the v7 settings).

## Current model (`sauti_mobilenet_v7.pth`)

Pipeline v4, trained only on children: SPRSound recordings labelled per 5 s window from paediatricians' sound
annotations (`python train_robust.py --labels sound --sprsound-dir ... --noise-aug-dir ...`), with noise augmentation.
Held-out test: **1,219 recordings from 212 children** never seen in training (`benchmarks/baseline_v7.json`).

| Sound | Sensitivity (95% interval) | Precision |
|---|---|---|
| Wheeze-type (`Asthma`) | 0.65 (0.54–0.75) | 0.53 |
| Normal | 0.75 (0.72–0.78) | 0.90 |
| Crackles (`Pneumonia`) | 0.63 (0.56–0.69) | 0.39 |

Macro-recall **0.675** on test (0.63–0.72; 0.71 on validation, which chose the epoch). The previous, adult-trained
engine scored 0.37 on these children. AUC: crackles 0.78 (0.74–0.83), wheeze-type 0.91 (0.88–0.95). Without the
anonymised recordings: macro-recall 0.65 (0.58–0.70). By age (macro-recall): under 1 year 0.64 (15 children),
1–5 years 0.67, 5–18 years 0.61. Sensitivity intervals are Wilson intervals and treat recordings as independent,
so they are somewhat too narrow.

The table is the old top-class rule on raw scores. Main weakness: false crackle alarms. With raw scores about 22% of
normal recordings were flagged as crackles and recordings scored 0.6–0.8 had crackles only 42% of the time. With
calibration and per-finding thresholds (`benchmarks/calibration_v7.json`): 18.0% of normal recordings flagged
(14.4–22.0), crackle sensitivity 0.64, precision 0.42, and calibrated scores close to observed rates. Noise robustness on children and per-child accuracy are reported above and in `benchmarks/`.
Not yet measured: phone recordings, Kenyan children, and infants in any real number.
