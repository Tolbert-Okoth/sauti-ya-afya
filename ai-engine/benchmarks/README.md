# Noise-robustness benchmarks

Produced by `evaluate_noise.py` on the 110 held-out TEST recordings (28 patients). Noise clips: ESC-50 folds 4-5
(voices = crying baby, laughing + Free Spoken Digit Dataset speech; animals = rooster, dog; impulsive = door knock,
footsteps, clock tick; steady = engine, rain, wind) plus synthetic white hiss and 50 Hz mains hum. SNR is noise
relative to the whole recording: 10 dB = noise clearly audible, 0 dB = as loud as the breathing.
None of these clips are used in training (training augmentation uses ESC-50 folds 1-3 and no speech).

| File | Model | Pipeline |
|---|---|---|
| `noise_v3model_no_denoise.json` | `sauti_mobilenet_v3.pth` (audit fix) | v2, no denoising |
| `noise_v4model_denoise.json` | `sauti_mobilenet_v4.pth` (not kept) | v3, `denoise.py` |
| `noise_v5model_denoise_noisetrain.json` | `sauti_mobilenet_v5.pth` (**current**) | v3 + noise-augmented training |

## Macro-recall (mean of per-class sensitivity)

| Condition | v3 model, no denoise | v4 model, denoise | v5 model, denoise + noise training |
|---|---|---|---|
| clean | 0.83 | 0.78 | 0.90 |
| animals 10 / 0 dB | 0.54 / 0.46 | 0.48 / 0.40 | 0.78 / 0.75 |
| impulsive 10 / 0 dB | 0.57 / 0.52 | 0.56 / 0.47 | 0.73 / 0.68 |
| steady 10 / 0 dB | 0.33 / 0.32 | 0.42 / 0.35 | 0.63 / 0.48 |
| voices 10 / 0 dB | 0.37 / 0.34 | 0.36 / 0.37 | 0.58 / 0.51 |
| white hiss 10 / 0 dB | 0.35 / 0.34 | 0.35 / 0.33 | 0.79 / 0.62 |
| mains hum 10 / 0 dB | 0.74 / 0.74 | 0.81 / 0.78 | 0.86 / 0.86 |
| **mean of noisy conditions** | **0.469** | **0.473** | **0.689** |
| mean noisy Pneumonia sensitivity | 0.38 | 0.28 | 0.76 |

**Finding:** denoising alone does not make the model robust. It helps with hum and steady background noise but
hurts pneumonia detection under animal and voice noise, and slightly lowers clean performance. Both models fail
completely on microphone hiss (everything is called Normal). A model that never saw noise in training cannot
interpret leftover noise or muted gaps.

**Noise-augmented training fixes most of it (v5):** best in every condition including clean audio; pneumonia
sensitivity under noise doubles (0.38 -> 0.76) and hiss no longer turns every patient "Normal". Remaining weak
spots: loud steady noise and voices, where healthy recordings are often called abnormal (Normal sensitivity
0.25-0.42).

## Children (SPRSound, Shanghai, ages 1 month - 18 years)

`children_v5model.json`: the current engine (`sauti_mobilenet_v5.pth`, trained without children) on 574 held-out
SPRSound recordings from 87 children: macro-recall **0.37** (Pneumonia 0.22, Asthma 0.02, Normal 0.88), 11% rejected.
The adult-trained model does not transfer to children.

Retraining with SPRSound using the child's DIAGNOSIS as the label for every recording (experiment "v6", not kept)
also stayed at chance on children (validation macro-recall 0.37). Reason, from SPRSound's own per-recording
annotations by paediatricians:

| Child's diagnosis | Recordings that sound Normal | with crackles (DAS) | with wheeze (CAS) |
|---|---|---|---|
| Pneumonia | 70% | 18% | 11% |
| Asthma | 80% | 3% | 15% |
| Healthy controls | 87% | 1% | 6% |

Most recordings of a sick child sound normal at that chest position, so a per-recording diagnosis label is mostly
noise. The model has to learn what is audible (normal / wheeze / crackles) and the diagnosis must be made per
CHILD, combining several chest positions with symptoms and breathing rate.

### Sound-pattern model (v7, current)

`children_v7model.json`: model trained on SPRSound with per-window SOUND labels (crackles / wheeze-type / normal),
same 129 held-out children (1,219 recordings, none rejected): macro-recall **0.675**, accuracy 0.72;
sensitivity wheeze-type 0.65, normal 0.75, crackles 0.63; precision 0.53 / 0.90 / 0.39.

### Children under noise (v7)

`noise_children_v7model.json`: 400 random recordings of the 129 held-out children, mixed with the same unseen noise
clips as above. Macro-recall clean 0.70; mean over the 12 noisy conditions **0.56** (best: white hiss / mains hum
~0.6-0.64; worst: voices 0.47-0.50, loud impulsive 0.50). Performance degrades but never collapses to one class.
No recording was rejected, even with loud voices: the voice detector relies on energy above 2.5 kHz, and the
paediatric stethoscope audio only reaches 4 kHz, so it rarely fires. Real phone audio (to 8 kHz) should trigger it
more; this needs checking on phone recordings.

## Honest v7 baseline (Dec 2026): `baseline_v7.json`

Made by `python evaluate_model.py --sprsound-dir ... --split-manifest splits/sprsound_v7_seed42.json`. This is the
baseline every later change is compared with. Differences from the numbers above:

- **Test only for headlines.** The old top-level figure (742 recordings, accuracy 0.718) was the validation set,
  which had also chosen the training epoch, and was computed with an older silence gate.
- **Anonymised SPRSound files are no longer one patient.** 387 test recordings without a patient number had all
  been given patient id 00000000. They are now grouped by release + age + sex (84 children), so the test set has
  212 children, not 129. Results without them are reported too.
- **Child rules are chosen on validation only**, combine method included, and pooled over 200 simulated visits
  (up to 4 random spots) per child instead of one random draw. The wheeze rule in `analyzer.py` had been picked on
  test children; `analyzer.py` now uses the validation-chosen rules below, and the old ones appear in
  `baseline_v7.json` as `shipped_analyzer_rule_on_test_for_comparison`.
- **Intervals everywhere**: child-bootstrap 95% intervals for AUC, accuracy, macro recall and the child-level
  figures; Wilson intervals for per-class proportions; results per age band; calibration tables.

| Test (1,219 recordings, 212 children) | Value (95% interval) |
|---|---|
| Macro recall | 0.675 (0.629–0.720) |
| AUC crackles / wheeze-type | 0.784 (0.735–0.827) / 0.914 (0.876–0.945) |
| Child crackles, top2_mean ≥ 0.46 (chosen on validation) | sens 0.68 (0.55–0.79), spec 0.78 (0.73–0.84) |
| Child wheeze-type, top2_mean ≥ 0.32 (chosen on validation) | sens 0.71 (0.56–0.85), spec 0.92 (0.88–0.95) |
| Crackle calibration error (ECE) | 0.175 (scores 0.6–0.8 had crackles 42% of the time) |

`baseline_v7_children.csv`: one row per test child (age, share of visits with each finding, mean score, share of
visits called positive). `child_level_v7model.json` above is the older single-draw report and is kept for history.

## Calibration and per-finding thresholds (Dec 2026): `calibration_v7.json`

Made by `python calibrate.py --sprsound-dir ... --split-manifest splits/sprsound_v7_seed42.json` (upgrade 4 of the
audit). Fitted on the 800 VALIDATION recordings (129 children) only; reported on the 1,219 TEST recordings
(212 children, anonymised files grouped; the file also has every number with them excluded). 95% intervals
resample children. `calibration_v7_children.csv`: one row per test child with the shipped child rules.

- **Calibration:** vector scaling (`q = softmax(w · log p + b)`) beat temperature scaling in 5-fold child-grouped
  cross-validation on validation (log loss 0.575 vs 0.657; uncalibrated 0.657). Test log loss 0.665 → 0.517;
  calibration error crackles 0.175 → 0.049, wheeze-type 0.059 → 0.018. Crackle scores 0.6–0.8 now have crackles
  54% of the time (was 42% for raw scores in the same range); the top bin is still somewhat high (0.89 vs 0.78).
- **Single-recording thresholds:** crackles ≥ 0.27, wheeze-type ≥ 0.22 (calibrated), each the highest threshold
  that keeps validation sensitivity at the old top-class rule's level (0.70 / 0.69).

| Test, per recording | Top class (raw) | Thresholds (calibrated) |
|---|---|---|
| Normal recordings flagged as crackles | 204 / 923 = 22.1% (18.3–26.2) | 166 / 923 = **18.0%** (14.4–22.0) |
| All non-crackle recordings flagged as crackles | 21.5% | 19.3% |
| Crackle sensitivity | 137 / 219 = 0.63 (0.54–0.70) | 140 / 219 = 0.64 (0.55–0.72) |
| Crackle precision | 0.39 | 0.42 |
| Wheeze-type sensitivity | 50 / 77 = 0.65 (0.53–0.75) | 47 / 77 = 0.61 (0.48–0.73) |
| Normal recordings flagged as wheeze | 2.8% | 2.4% |

By age, normal recordings flagged as crackles: 1–5 years 20.8% → 16.3%, 5–18 years 22.1% → 17.9%, under 1 year
13 → 14 of 32 (too few to tell). Wheeze-type sensitivity under 1 year fell from 16 to 11 of 20 recordings.
Crackles are now also flagged on 27 of 77 wheeze recordings (11 before).

- **Low risk:** "Normal / Low" now needs calibrated normal ≥ 0.90 (and ≥ the admin threshold). 0.90 is the lowest
  gate at which validation recordings with crackles or wheeze were called Low no more often than under the old rule.
  Test: Low on 30% of normal recordings (29% before), 5.5% of crackle recordings (5.0%), 4 of 77 wheeze recordings (2).
  `/analyze` outcomes for normal recordings at admin threshold 0.75: Normal 280, Inconclusive 466, Suspected /
  Pneumonia 166 (before: 269 / 424 / 204).
- **Child rules unchanged** (raw scores, top2_mean ≥ 0.46 crackles, ≥ 0.32 wheeze; test 0.68 / 0.78 and 0.71 / 0.92).
  Re-chosen on calibrated validation children with the same 80% target they would be crackles top2_mean ≥ 0.34
  (test 0.54 / 0.85) and wheeze max ≥ 0.20 (0.73 / 0.91). Calibration barely changes ranking, the crackle
  alternative lost sensitivity on test, so it was not adopted. Note this choice was made after seeing test results.
