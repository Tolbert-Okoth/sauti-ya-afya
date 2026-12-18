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
| `Asthma` | wheeze-type: wheeze, rhonchi (and stridor with v7) |
| `Normal` | normal breath sounds |

With the current engine (v8 + v7 wheeze, see below) stridor has its own score: `prob_stridor` and `stridor_flag` (new keys; the existing keys are unchanged).

## How a recording is analysed

Steps 4 to 7 describe v7. The current engine differs in the front end, the outputs and the thresholds; see
[Current engine](#current-engine-v8-for-crackles-and-stridor-v7-for-wheeze).

1. `audio_pipeline.load_audio` decodes the upload with ffmpeg (local files only) to 16 kHz mono, first 30 s.
2. `denoise.py` cleans the whole recording (details below) and marks stretches covered by voices, crying or
   phone friction.
3. The signal is cut into 5 s windows. Silent, clipped or mostly-noise windows are skipped (clipped = more than 0.1%
   of samples at full scale; see [Too-loud recordings](#too-loud-recordings)). If none is usable, the
   job fails with `retake: true` and a message telling the health worker what to fix and to record again (never a
   "Low risk" result).
   Then the **not-a-chest-recording check** runs (see [below](#not-a-chest-recording-check)): a cough, talking or
   crying recorded in the air fails the job with `retake: true`, `reason: "not_chest"` and a message asking for the
   phone to be pressed on the chest, instead of returning scores.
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
| `symptoms` | free text plus ticked IMCI signs (danger signs, chest indrawing, stridor, blue lips, grunting, and the young-infant signs) |
| `spo2` | pulse oximeter reading, 50–100 (optional); below 90 refers urgently |
| `cough_days` | days of cough typed by the health worker (optional; used for prompts only) |
| `cough_file` | 20–60 s cough recording (optional; prompts only, see [Cough prompts](#cough-prompts-optional-cough_file-on-post-analyze_child)) |

Each spot is scored separately (`biomarkers.spots`, with calibrated probabilities as in `/analyze` plus the raw
ones). The child decision uses the spots' RAW crackle and wheeze scores, combined with the rules stored in
`child_rules` of the calibration file (`CRACKLE_COMBINE`, `WHEEZE_COMBINE` in `analyzer.py`; see the table below for
how each was chosen). Calibration barely changes how children rank, and a rule re-chosen on calibrated validation
children did worse on test children (crackles 0.54 / 0.85 vs 0.68 / 0.78), so the validated raw-score rules stay.
The child-level `prob_pneumonia` / `prob_asthma` are these combined raw scores. Then `classify_child`
applies WHO IMCI logic (`imci.py`): general danger sign → refer urgently; grunting or SpO2 below 90% → severe
pneumonia, refer urgently (Kenya Basic Paediatric Protocols 2022); under 2 months with not feeding well, moving only
when stimulated or an abnormal temperature → possible serious infection, refer urgently; under 2 months with fast
breathing, chest indrawing or crackles → refer urgently; fast breathing / chest indrawing → IMCI pneumonia signs (or, with
wheeze, a bronchodilator trial and reassessment); crackles alone → clinician review / count breathing; wheeze alone
→ IMCI wheeze pathway; otherwise Low. The response adds `explanation` (plain text for the health worker).

A spot's own label (`spots[].sound_finding`) shows a finding only when the child was called for it and that
spot's score reaches the child threshold, so the chest map never contradicts the child result.

The table below is **v7's** per-child result, kept for history. The current engine (v8 crackles with the two-spot
rule, v7 wheeze) gives crackles 0.645 / 0.867 and wheeze 0.71 / 0.92; see
[Current engine](#current-engine-v8-for-crackles-and-stridor-v7-for-wheeze).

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

### Weak vs clear crackle calls (`biomarkers.call_strength`)

The child rules were set for 80% sensitivity, so a child score just above the threshold is often a false alarm.
`call_strength` marks each yes call `"weak"` or `"clear"` (`null` when the finding was not called or has no validated
band). Display only: it never changes the call, the assessment, the risk colour, referral or the prompts, and it is
not a prompt (the cap of 3 is unaffected).

| Finding | Weak | Clear | Test children: weak calls right | clear calls right | weak calls in visits |
|---|---|---|---|---|---|
| Crackles | 0.45 to < 0.61 | ≥ 0.61 | 30% | 72% | 11.7% |
| Wheeze | not shown | | (52%) | (86%) | |

`clear_from` (in `child_rules` of the calibration file) is the score from which yes calls were right at least 4 in 5
times on VALIDATION children. On the 212 test children the crackle gap holds (difference 0.42, child bootstrap
0.23–0.61): weak crackle calls hold two thirds of the crackle false alarms. Wheeze showed the same direction but only 11
test children had a clear wheeze call and the interval touched zero, so wheeze gets no strength until more data.
Just below the thresholds "no" calls were right 92% (crackles) and 97% (wheeze) of the time on validation, so there is no
"weak no" band. Report: `benchmarks/low_confidence.json`.

## Breathing rate from the recordings (`biomarkers.audio_breathing`)

`/analyze_child` also estimates the breathing rate from the chest recordings ([`breathing.py`](breathing.py)). It is
a **cross-check beside the health worker's one-minute count, never a replacement**: the IMCI classification still
uses only `breaths_per_minute` from the form. A failure in this step never affects the lung result.

How: each usable spot (the ones the lung model scored) is band-passed 250-1500 Hz, turned into a log-energy envelope
at 25 Hz and autocorrelated; the spots are pooled and the breathing period is the strongest repeat between 0.75 s
and 6 s (80 down to 10 a minute), preferring half that period when its peak is nearly as strong. numpy only; the
band-pass reproduces the research code's Butterworth filter in the frequency domain (tests check both).

| Field | Meaning |
|---|---|
| `breaths_per_minute` | rounded rate, or `null` with a `reason`: `too_short` (fewer than 2 usable spots or 20 s), `no_rhythm`, `unavailable` |
| `confidence` | `medium` (4 spots and rhythm strength ≥ 0.3) or `low` |
| `rhythm_strength`, `spots_used`, `seconds_used` | what the estimate rests on |
| `fast_breathing` | audio rate at or above the IMCI cut-off for the age (`null` from 5 years or with no age) |
| `agrees_with_count` | whether the audio rate and the hand count fall on the same side of the cut-off |
| `recount_advised`, `advice` | `true` when they fall on different sides, or there is no count and the audio rate is fast |
| `used_for_classification` | always `false` |

Tested on SPRSound (`benchmarks/breathing_rate.json`; reference = spacing of physician-marked breaths over 10-15 s
per site, not a clinical 60 s count). Settings were chosen on training children; the confidence rule on validation;
test children were used once. With the app's rules on the first 4 sites of 184 held-out test visits:

| | Visits answered | Within 5 a minute | Half or double the true rate |
|---|---|---|---|
| all answered | 82% | 64% | 15% |
| `medium` confidence | 13% | 88% | 8% |
| `low` confidence | 69% | 60% | 16% |

IMCI fast breathing (2-59 months, 100 test visits, 13 fast by the reference): 8 of the 9 answered fast children
caught, 93% specificity; 4 fast children got no rate because their SPRSound recordings were too short (the app
records 15 s per spot, so 4 spots give about 60 s). The research run on all recorded sites caught 12 of 13 (92%
specificity); one 10-15 s site caught only 6 of 13, which is why one spot gives no rate.

Limits: about 1 visit in 5 reads at half or double the true rate (two sounds per breath, or one missed); untested on
phone recordings, on Kenyan children and against a real 60 s count; no infants under 2 months in test; rates above
80 a minute cannot be measured; only 13 fast-breathing test children, so the intervals are wide.

## Not-a-chest-recording check

`chest_check.py` decides, before the lung model runs, whether a recording sounds like it was made on the chest.
Air recordings fooled the lung model: 70 of 99 children's coughs recorded in the air were flagged as **stridor**.

- **How:** the recording is resampled to 8 kHz (so a phone's extra treble can't count against it) and described by
  7 numbers: treble-to-bass and mid-to-bass energy ratios, spectral centroid and flatness, how bursty the loudness
  is, and how much of the loud part is voiced. The chest wall filters out treble and coughs are bursts, so these
  separate well. Nothing below 100 Hz is used, because phones and stethoscopes differ most there. A logistic
  regression (`chest_check.json`, fitted by `train_chest_check.py` on features from `build_chest_check_data.py`)
  turns them into a probability; the threshold rejects at most 0.5% of validation chest recordings.
- **Data:** chest = SPRSound (lung-model splits, so test children stay test children) plus 908 recordings from
  other stethoscopes (ICBHI, King Abdullah University Hospital, teaching clips). Not chest = Coswara (CC BY 4.0;
  218 people: coughs, breathing, counting, vowels, recorded in the air on phones and laptops) and the West China
  children's cough set (173 children; Liao et al., PLoS ONE 2022). Split by child or participant.
- **Results on test** (`benchmarks/chest_check.json`): rejects 5 of 1,219 SPRSound test recordings (0.4%) and
  1 of 142 from other stethoscopes. Catches 100% of coughs, 98–100% of breathing, 95–97% of counting, 95% of "a",
  75% of "e" and 70% of "o" vowels; AUC 0.996. Refitted without one chest device at a time, it rejects 0–3% of that
  unseen device's recordings (14% of the 14 teaching clips).
- **Effect on the lung results:** with the 5 rejected test recordings removed, crackle false alarms on normals stay
  14.7%, macro recall goes 0.684 → 0.683: one of the five is a correctly detected wheeze whose spectrum is unlike
  any other chest recording.
- **Limits:** no phone-on-chest recordings exist to test on, so how often it rejects real phone recordings is
  unknown. Long sustained vowels and a child talking quietly are the misses most likely to get through.
  `CHEST_CHECK=off` switches it off. `/analyze_child` skips spots that fail the check (`reason: "not_chest"` in
  `spots`) and fails only if every spot fails.
- **Phone microphone setting** (`chest_check.json` → `inputs.phone`, report `benchmarks/chest_check_phone.json`):
  the app sends `recording_inputs` (one of `chestpiece` / `phone` per file) to `/analyze_child`, and each spot
  reports its `input`. Phone-mic spots get a looser check: each recording's steady noise floor (30th percentile
  per frequency) is removed before the 7 numbers are measured, and the threshold is 0.968 instead of 0.914.
  Chestpiece and untagged spots use the shared setting unchanged, and the input never changes a lung score.
  Chosen on validation only. On test with simulated phone hiss at SNR 20 dB, good chest recordings rejected fall
  from 14.4% to 4.5% (1–4 kHz hiss) and 4.6% to 1.6% (white hiss); at SNR 10 dB from 88% to 59% and 58% to 31%.
  Coughs still caught 100%, Coswara air recordings 83% (shared setting 87%). The hiss is simulated: re-check on
  real phone-mic recordings from Kenyan children.

## Too-loud recordings

A recording made so loud that its peaks are cut off at full scale loses crackles: with SPRSound recordings made 20 dB
louder, crackle sensitivity was 0.42 where 0.1-1% of samples were clipped (0.61 for the same recordings as made) and
0.26 above 1% (0.78), while the old limit (5% of samples clipped) never tripped. A window with more than 0.1% of its samples at full scale is now dropped, and a recording
with no window left gets "distorted (too loud) - move the phone slightly away" and `retake: true`
(`benchmarks/clip_gate.json`):
- **At normal volume** (SPRSound as recorded) it drops 47 of the test windows in 44 recordings. Crackle false alarms
  on normals stay 135/919 (14.7%), crackle sensitivity 143/219 → 141/217 (2 recordings now ask to record again),
  wheeze unchanged, macro recall 0.683 → 0.686. The calibration file is unchanged: refitting it on the new validation
  scores would lower the crackle threshold to 0.29 and raise test false alarms to 15.5%.
- **20 dB too loud:** a quarter of test recordings now ask to record again instead of being scored, and crackle
  sensitivity among the rest goes 0.455 → 0.562; stridor flags 1.6% → 0.1%.
- Recording volume itself does not change the scores between 6 dB quieter and 12 dB louder (spectrograms are scaled
  to their own peak). Quiet recordings are a separate weakness: the silence limit is absolute (-60 dBFS), so 20 dB
  too quiet makes a third of recordings unusable; relaxing it scored them worse, so it waits for phone recordings.

## Cough prompts (optional `cough_file` on `POST /analyze_child`)

> ⚠️ The cough model **adds questions for the health worker; it never changes the IMCI classification, the risk
> colour or the referral, and never says "normal"**. It has not been tested on children in Kenya or in any clinic
> with phone recordings. See the research write-up for why it does what it does.

The app can send one extra recording, `cough_file`: 20–30 s of the child coughing, phone held in the air (not on the
chest). `cough.py` runs three stages on it:

1. **Onset gate** (no model): 20 ms frames; a candidate is a rise of ≥ 10 dB over the last 50 ms, ≥ 12 dB above the
   recording's quiet floor and louder than −55 dBFS, at most one per 0.2 s.
2. **Cough detector** (`sauti_cough_v1.pth`, `CoughNet`, 60k parameters, 247 KB, ~0.2 s per 30 s recording on one CPU
   thread): a 1 s window from 0.15 s before each candidate, 64-band log-mel at 16 kHz, standardised per window (the log
   floor is relative to the window's power, so phone gain doesn't matter). Threshold 0.547, set for 95% specificity
   on validation non-cough windows.
3. **Summary**: `coughs_detected`, `enough_coughs` (≥ 3) and `coughing_fits` (a run of ≥ 8 coughs with gaps ≤ 0.5 s).
   Croup bark is **not built**: `barking_cough` is always `null`. The prompts these feed are in
   [Health-worker prompts](#health-worker-prompts-promptspy) (`record_cough_again`, `cough_how_long`,
   `cough_14_days`; the coughing-fits prompt is switched off).

New response fields (existing fields are unchanged):

| Field | Meaning |
|---|---|
| `biomarkers.cough` | `null` if no `cough_file`; else `usable`, `coughs_detected`, `candidates_checked`, `seconds_analyzed`, `cough_times_s`, `longest_cough_run`, `enough_coughs`, `coughing_fits`, `barking_cough` (`null`), `detector_threshold`, `validated_on_children` (`false`); `usable: false` + `message` if it couldn't be decoded, was under 1 s or silent |
| `prompts`, `prompts_not_shown`, `prompt_followups`, `prompts_version`, `prompts_note` | see [Health-worker prompts](#health-worker-prompts-promptspy) |

"Coughing fits" in the symptom text no longer counts as the convulsions danger sign ("fits" alone still does).

**Data** (only sets that needed no sign-up or terms; `prepare_cough_data.py`, `train_cough.py`):

- Training and validation: Coswara (IISc Bangalore, CC BY 4.0), 981 people recorded on their own phones in India,
  split by person 70/15/15; weak window labels: loud bursts in cough recordings = cough, quiet bursts in them,
  breathing, counting and vowels = not cough. Donate-a-cry corpus infant cries (not cough). Every Coswara participant
  under 18 (59) is held out of training.
- Test only: ESC-50 (CC BY-NC, 50 environmental sound types) and the West China children's cough clips (Liao et al.,
  PLoS ONE 2022; 91 bronchitis, 82 pneumonia, one clip per child, 0–11 years; licence not confirmed, so used only for
  testing and never for choosing anything).

**Held-out results** (`benchmarks/cough_v1.json`, `evaluate_cough.py`; 95% intervals Wilson, AUC bootstrapped over people):

| Test | Result |
|---|---|
| Windows, test people (169 adults and cry devices) | AUC 0.985 (0.979–0.990); 94% of cough windows caught (0.93–0.95); 95% of non-cough windows passed (breathing 94%, counting 99%, vowels 97%, infant cries 96%) |
| Windows, 59 Coswara children under 18 (only 5 under 5) | AUC 0.977 (0.966–0.986); 90% of cough windows caught (0.87–0.92); 94% of non-cough windows passed |
| Whole recordings, children: cough recordings with ≥ 3 coughs found | 101 of 113 (0.89, 0.82–0.94); adults 0.94 |
| Whole recordings, children: false ≥ 3 coughs | breathing 8/117 (7%), speech 3/113 (3%), vowels 0/165; adults' breathing 7%, speech 2%; infant cries 1/57 |
| Coughing-fits rule on people with no known whooping cough | children's cough recordings 2/113 (2%), adults' 15/287 (5%), never on breathing, speech or vowels |
| West China children (173 clinic clips, 0–11 years, bronchitis or pneumonia), at least 1 cough found | 143 of 173 (0.83, 0.76–0.88) with a 0.5 s quiet lead-in as in a real recording; 134 (0.77) on the clips as cut. Bronchitis 0.88, pneumonia 0.77 |
| ESC-50 (40 coughing clips, 1,960 others) | coughs found in 38 of 40 clips; a false cough in 19% of other 5 s clips, most often clock ticks (78%), sneezing (73%), can opening, laughing and typing |

**Not validated**: no African or Kenyan recordings, no clinic phone recordings with the planned 20–30 s protocol, few
under-5s; no croup or whooping-cough labels, so the bark (not built) and the fits rule are untested on the illnesses
they are for. The fits rule was set on adults asked to cough, so it may fire differently on spontaneous coughing.
Cough window labels are a loudness proxy, not hand-marked coughs.

**Datasets worth requesting** (need registration, a data agreement or terms, which are the owner's to accept; details
in the cough research write-up): the Perth croup cohort (Sharan 2019), Kruizinga 2022 children's coughs, the Indonesian
pediatric set (UQ thesis), Breathe Easy, the Singapore asthma coughs (Hee 2019), CODA TB DREAM (adults only, Synapse
terms), COUGHVID and the EPFL cough sets (Zenodo, unreachable from here). BREATH (planned 7,000 under-5s in five
countries incl. Uganda and Nigeria) is the best future match but not released.

Retrain: `python prepare_cough_data.py --coswara DIR... --coswara_kids DIR --cries DIR --esc50 DIR --out WIN_DIR`,
then `python train_cough.py --data WIN_DIR --kids kid_ids.txt --out sauti_cough_v1.pth` (10 epochs, ~15 min on 4 CPU
cores), then `evaluate_cough.py`. The engine refuses a checkpoint whose `pipeline_version` differs from
`COUGH_PIPELINE_VERSION`. Set `COUGH_MODEL_FILE` to use another file.

## Health-worker prompts (`prompts.py`)

> ⚠️ Prompts **add a question or an action for the health worker. They never change the IMCI classification, the
> risk colour, a referral or any score**, and never name a disease. Research and sources: the prompt research doc
> (8 prompts from IMCI and Kenya's Basic Paediatric Protocols 2022, alert budget set before testing).

`prompts.build()` runs at the end of `analyze_child`, after the classification, and returns at most `max_shown`
(3) prompts in this priority order:

| # | id | Fires when | Validated |
|---|---|---|---|
| 1 | `stridor_listen` | stridor score ≥ 0.14 at any spot | **no** (1 test child with stridor) |
| 2 | `record_again_chest` | a chest spot could not be used (too quiet, too loud, noisy, not a chest); carries `spots` | yes |
| 3 | `breathing_recount` | audio breathing rate and hand count fall on different sides of the IMCI cut-off (variant `count_needed` when no hand count and the audio rate is fast) | yes |
| 4 | `cough_14_days` | cough days ≥ the cut-off (setting: 14 or 30) | rule only |
| 5 | `crackles_listen_again` | crackles found | yes |
| 6 | `wheeze_ask_before` | wheeze found | yes |
| 7 | `cough_how_long` | cough reported or recorded and days unknown; `answer: "days"`, follow-up `cough_14_days` in `prompt_followups` | rule only |
| 8 | `record_cough_again` | cough recording unusable or < 3 coughs | **no** |
| – | `coughing_fits` | switched off (no whooping-cough labels) | **no** |

Each prompt has `id, priority, group, text, text_sw` (Kiswahili, `text_sw_status: "draft"` until a native clinical
reviewer signs it off), `why`, `source`, `validated`, `changes_classification: false` and `version`.

Response fields: `prompts` (shown), `prompts_not_shown` (fired but over the cap; kept for evaluation),
`prompt_followups`, `prompts_version`, `prompts_note`, and `biomarkers.cough_days` / `cough_days_source`
(`entered` from the new optional `cough_days` form field, 0–365, or `symptoms_text` when read from the symptom text,
e.g. "cough for 3 weeks", "kikohozi wiki 2").

Settings (`prompts_config.json`, overridable by environment): `PROMPTS_OFF=id,id` switches prompts off,
`PROMPTS_COUGH_DAYS=14|30` sets the cough cut-off (anything else falls back to 14).

Logging: the engine logs the ids shown and not shown per visit. The app saves `biomarkers.prompts` and a
`prompt_log` of `shown` / `acted` / `dismissed` events with the record, and sends later events to
`POST /api/patients/:id/prompt-events` (known ids only, ≤ 30 events per call, ≤ 200 kept per record).

**Checked on SPRSound test** (212 held-out children, 200 simulated visits of up to 4 spots each; branch and main
engines scored all 1,219 test recordings identically): `record_again_chest` fires on 1.9% of visits with the shipped
clipping check (budget ≤ 5%), median 0 lung prompts per visit, never more than 3. `breathing_recount` and the cough
prompts need a hand count or a cough recording that SPRSound lacks; their rates are in the research doc.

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
| `ENGINE_API_KEY` | unset | Comma-separated access codes. If set, `/analyze`, `/analyze_child` and `/status` require header `X-API-Key` matching one of them. Set it to the same clinic codes as the server's `ACCESS_KEYS`: the app sends the code the health worker typed on the phone, so no code is shipped in the app's files. `/` stays open so the app can wake the engine. |
| `MAX_UPLOAD_MB` | `10` | Upload size limit. |
| `JOB_TTL_SECONDS` | `3600` | Finished jobs are forgotten after this. |
| `MAX_JOBS` | `500` | Jobs held in memory at once. |
| `CHEST_CHECK` | `on` | `off` skips the not-a-chest-recording check (for example if it turns out to reject real phone-on-chest recordings). |
| `SAUTI_MODEL_URL` | unset | Base address of the private model store. A missing weight file is downloaded from `<SAUTI_MODEL_URL>/<file name>` at startup and checked against `models.json`. For a private Hugging Face model repo: `https://huggingface.co/<user>/<repo>/resolve/main`. |
| `SAUTI_MODEL_TOKEN` | unset | Read-only access token for the model store, sent as `Authorization: Bearer ...` (never sent on to another host after a redirect). |
| `SAUTI_MODEL_DIR` | `ai-engine/` | Folder that holds (or receives) the weight files. |
| `MODEL_FILE` | `sauti_mobilenet_v8.pth` | Checkpoint to load. Its calibration file can name a second model for wheeze (`wheeze_from`); the shipped one names `sauti_mobilenet_v7.pth`. `MODEL_FILE=sauti_mobilenet_v7.pth` runs v7 alone as before. |

Keep **one** worker: the job store is in memory.

**Model weights are not in the repository.** The engine needs `sauti_mobilenet_v8.pth`, `sauti_mobilenet_v7.pth` (wheeze) and `sauti_cough_v1.pth`. For development, put them in `ai-engine/` (git ignores them). In production, keep them in a private store and set `SAUTI_MODEL_URL` and `SAUTI_MODEL_TOKEN`; `model_store.py` downloads them at startup and refuses to start if one is missing or its SHA-256 differs from `models.json`. Calibration files (`*.calibration.json`) stay in the repository. The engine tests also need the weights in `ai-engine/`.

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

## Current engine: v8 for crackles and stridor, v7 for wheeze

`sauti_mobilenet_v8.pth` (pipeline v5): 5 s windows band-passed to 100–2000 Hz, then three float channels on a
10 ms grid, 128 mel bands 50–2000 Hz: a 25 ms-frame spectrogram (crackles last a few ms), a 64 ms-frame spectrogram,
and an onset channel (frame-to-frame rises of the 25 ms one). No 8-bit step and no 224x224 stretch. Three sigmoid
outputs (crackles, wheeze, stridor), trained on window labels from SPRSound's event annotations, so a window with
both crackles and wheeze teaches both. Same patient split as v7. Started from v7's weights (ImageNet weights could
not be downloaded where it was trained), 10 epochs, synthetic hiss/hum noise, epoch 7 chosen on validation AUC.

v8's own wheeze output did worse on test children (per child 0.54 vs 0.71), so `sauti_mobilenet_v8.calibration.json`
names v7 as the wheeze source (`wheeze_from`, SHA-256 checked): both models score every window (about twice the
compute), and the wheeze score is v7's `Asthma` probability. Calibration is Platt scaling per output, fitted on
validation recordings (`calibrate_multilabel.py --wheeze-from-v7`). Single-recording decision: crackles ≥ 0.30,
wheeze ≥ 0.26, "Low risk" needs normal = (1 − crackles)(1 − wheeze) ≥ max(admin threshold, 0.83). Stridor ≥ 0.14
gives "Possible stridor - confirm and refer urgently" with risk **High**; per child, any spot at or above it does
the same. Child rules (raw scores): crackles max spot ≥ 0.45, wheeze mean of 2 highest ≥ 0.32 (v7's rule). Two-spot crackle
rule (Dec 16, `benchmarks/two_spot_rule.json`): with 2+ usable spots, crackles need one spot ≥ 0.61 or two spots ≥ 0.31;
a single usable spot keeps ≥ 0.45. Test children: false alarms 15.9% → 13.3%, sensitivity 0.656 → 0.645 (not beyond
chance alone); 5-fold CV over all 340 val+test children: 18.3% → 14.1% (CI −7.4 to −1.2 pts).

Test, 1,219 recordings from 212 children (`benchmarks/retrain_v8_hybrid.json`; v7 values in brackets): normal
recordings flagged as crackles 14.7% (18.0%), crackle sensitivity 0.65 (0.64), precision 0.47 (0.42), crackle AUC
0.83 (0.78); wheeze per recording 0.66 / 2.9% of normals flagged (0.61 / 2.4%); macro recall with thresholds tuned on
validation 0.684 (0.675 for v7's top class). Per child: crackles 0.64 / 0.84 (0.68 / 0.78), wheeze 0.71 / 0.92
(unchanged). 18 of 219 crackle recordings are called Low risk (12 with v7).

Stridor is **not validated**: 21 training recordings (8 children), 8 validation (1 child), 2 test (1 child). Both test
recordings were flagged; 13 of the other 1,217 recordings (1.1%) and 2.9% of children without stridor were also
flagged. The threshold was set so at most 1% of validation recordings without stridor are flagged.

Tried and not shipped: v8 alone (`benchmarks/retrain_v8_alone.json`) and v9 (`benchmarks/retrain_v9.json`: 25 ms +
128 ms frames, `--frontend v6`, 30% wheeze windows per epoch), whose per-child wheeze sensitivity was 0.37. The test
set was looked at for v8 alone, v9 and the shipped setup, in an order fixed beforehand.

Retrain: `python train_multilabel.py --sprsound-dir ... --model-out X.pth`, then
`python calibrate_multilabel.py --sprsound-dir ... --model X.pth --scores X.scores.json --v7-probs benchmarks/probs_v7_val_test.json
[--wheeze-from-v7] --report benchmarks/retrain_X.json` (writes `X.calibration.json`).

## Model v7 (`sauti_mobilenet_v7.pth`, wheeze in the current engine)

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
