# SautiYaAfya: Lung-Sound Screening for Children

**A screening aid that helps community health workers in Kenya spot pneumonia and wheeze in children from lung sounds (designed for phone recordings, not yet tested on them), then follow WHO IMCI referral rules.**

A health worker records 2 to 4 spots on a child's chest. The AI engine cleans the audio, scores each spot for crackles (a pneumonia sign) and wheeze, and combines that with breathing rate and danger signs to give a referral level. Doctors review flagged cases on a dashboard with the audio and spectrogram.

<img width="1793" height="827" alt="Screenshot 2026-01-31 233325" src="https://github.com/user-attachments/assets/002c4d8c-c1a7-4ce8-88f1-2aabea187a40" />
<img width="1809" height="878" alt="Screenshot 2026-02-01 002110" src="https://github.com/user-attachments/assets/1c1c3964-b4aa-4f2e-bee5-fa975e8079d6" />
<img width="1823" height="869" alt="Screenshot 2026-02-01 002221" src="https://github.com/user-attachments/assets/4a33cdbd-39a7-4a3d-a152-2b336d6604c1" />
<img width="1821" height="924" alt="Screenshot 2026-02-01 002234" src="https://github.com/user-attachments/assets/2fd8a3e0-e9da-478c-b82d-dd10e9d31de3" />

> **Screening aid, not a diagnosis.** The model was trained and tested on stethoscope recordings (mainly the SPRSound dataset, Shanghai, children 1 month to 18 years). It has not been tested on phone recordings, on Kenyan children, or on adults, and only 9 test children were under 1 year old.

## Results (held-out test children)

Retraining on children's sound labels (crackles, wheeze-type, normal) nearly doubled performance on held-out children compared with the earlier adult-trained model: macro recall went from **0.37** (v5, 87 children) to **0.67** (v7, current).

Test set: **1,219 recordings from 212 children** the model never saw in training (128 children with a patient number, plus 387 anonymised recordings grouped into 84 children by release, age and sex). None were rejected. 95% intervals resample whole children. Produced by [`ai-engine/evaluate_model.py`](ai-engine/evaluate_model.py); full report in [`ai-engine/benchmarks/baseline_v7.json`](ai-engine/benchmarks/baseline_v7.json).

| Measure (per recording, test) | Value (95% interval) |
|---|---|
| Macro recall (3 classes) | **0.67** (0.63 to 0.72) |
| Accuracy | 0.72 (0.68 to 0.76) |
| Crackle sensitivity / precision | 0.63 / 0.39 |
| Wheeze-type sensitivity / precision | 0.65 / 0.53 |
| Normal sensitivity / precision | 0.75 / 0.90 |
| AUC: crackles | 0.78 (0.74 to 0.83) |
| AUC: wheeze-type | 0.91 (0.88 to 0.95) |

Without the anonymised recordings (832 recordings, 128 children): macro recall 0.65 (0.58 to 0.70), AUC crackles 0.79, wheeze-type 0.88.

Per child (a visit of up to 4 chest spots, simulated 200 times per child; how spots are combined and the threshold were both chosen on validation children):

| Finding | Rule | Sensitivity | Specificity |
|---|---|---|---|
| Crackles | mean of 2 highest spots ≥ 0.46 | 0.68 (0.55 to 0.79) | 0.78 (0.73 to 0.84) |
| Wheeze-type | mean of 2 highest spots ≥ 0.32 | 0.71 (0.56 to 0.85) | 0.92 (0.88 to 0.95) |

About 46 test children have crackles and 28 have wheeze-type sounds in a typical visit. `analyzer.py` uses these rules. The previous rules (the wheeze one had been picked on test children) gave 0.64 / 0.83 (crackles) and 0.66 / 0.94 (wheeze) on the same children.

**By age (per child, rules above)**

| Age | Test children | Crackles sens / spec | Wheeze sens / spec |
|---|---|---|---|
| Under 1 year | 15 | 0.63 / 0.84 | 0.84 / 0.57 |
| 1 to under 5 | 95 | 0.71 / 0.81 | 0.78 / 0.92 |
| 5 to under 18 | 102 | 0.67 / 0.75 | 0.38 / 0.95 |

The under-1 and wheeze-in-older-children cells rest on about 6 positive children each, so their intervals run from roughly 0.3 to 1.0.

**Single recordings: calibrated scores and per-finding thresholds** (`POST /analyze`)

The model was trained with balanced classes, so its crackle score ran about twice too high. Scores are now calibrated (vector scaling, fitted on validation recordings only), so a crackle score of 0.3 means roughly 3 in 10 such recordings had crackles. Crackles are reported when their calibrated score is at least **0.27**, wheeze at least **0.22**, instead of "whichever class is on top". Both thresholds were chosen on validation to catch as many recordings as the old top-class rule did there. Produced by [`ai-engine/calibrate.py`](ai-engine/calibrate.py); full report in [`ai-engine/benchmarks/calibration_v7.json`](ai-engine/benchmarks/calibration_v7.json).

| Test, per recording (1,219) | Before: top class | After: calibrated + thresholds |
|---|---|---|
| Normal recordings flagged as crackles | 22.1% (18.3 to 26.2) | **18.0%** (14.4 to 22.0) |
| Crackle sensitivity | 0.63 (0.54 to 0.70) | 0.64 (0.55 to 0.72) |
| Crackle precision | 0.39 | 0.42 |
| Wheeze-type sensitivity | 0.65 (0.53 to 0.75) | 0.61 (0.48 to 0.73) |
| Normal recordings flagged as wheeze | 2.8% | 2.4% |
| Calibration error (ECE): crackles / wheeze | 0.175 / 0.059 | **0.049 / 0.018** |
| Log loss | 0.665 | 0.517 |

"Low risk" for a single recording now needs a calibrated normal score of at least 0.90 (and at least the admin threshold), chosen on validation so recordings with crackles or wheeze are called Low risk no more often than before (test: 5.5% vs 5.0% of crackle recordings, 4 vs 2 of 77 wheeze recordings). Downsides: with its lower threshold, crackles are now also flagged on 27 of 77 wheeze recordings (11 before; these show "crackles and wheeze"), and wheeze sensitivity in children under 1 fell from 16 to 11 of 20 recordings. Calibration does not change how well the model ranks children, so the per-child rules above stay on the raw scores; a rule re-chosen on calibrated validation children gave lower crackle sensitivity on test (0.54 vs 0.68) and was not adopted.

**What these numbers do not show yet**

- **Crackles still cause most false alarms.** After calibration about 18% of normal recordings are flagged as crackles (22% before). Calibration makes the scores honest; it cannot make the model hear crackles better. That needs the crackle-friendly spectrogram (shorter frames) planned next.
- **Infants are barely tested** (15 children under 1 year), and this is the age group where pneumonia is most dangerous.
- **The anonymised recordings are an assumption.** SPRSound gives 387 test recordings no patient number. They are grouped by release, age and sex here; some of these children could also appear under a patient number in the training data. Results without them are reported alongside.
- **No phone or field data.** All results are on stethoscope audio up to 4 kHz.

Earlier versions of this README reported 71.8% accuracy (742 recordings) and per-child wheeze 0.44 / 0.94. The 71.8% came from the validation set, which also chose the training epoch, and the wheeze rule had been picked on the test children. The figures above replace them.

## How it works

1. **Audio cleaning** ([`denoise.py`](ai-engine/denoise.py)): each noise type is handled separately (mains hum, background hiss, heart sounds, voices and crying) so that crackles and wheezes survive. Tests check this.
2. **Quality gate:** silent, clipped or noisy recordings are rejected with a "please record again" message, never a false "low risk".
3. **Model:** 5-second windows → band-pass 100–2000 Hz → mel spectrogram → MobileNetV2. Window probabilities are averaged, then calibrated ([`calibration.py`](ai-engine/calibration.py)); each finding has its own threshold.
4. **Clinical logic** ([`imci.py`](ai-engine/imci.py)): WHO IMCI rules combine the sound findings with age, breathing rate, chest indrawing and danger signs. Any danger sign means urgent referral.
5. **Explanation:** an LLM writes a short plain-language summary for the health worker. It never changes the probabilities.

More detail: [`ai-engine/README.md`](ai-engine/README.md).

## Features

- **Roles:** separate views for community health workers, doctors and admins
- **Offline mode:** screenings are saved on the phone and sync when the connection returns
- **Doctor dashboard:** triage queue sorted by risk, audio playback, spectrogram view, referral tracking
- **County map:** high-risk clusters across Kenya's 47 counties
- **English and Kiswahili**, including symptom parsing that handles negation ("no fever")

## Tech stack

| Part | Technology |
|---|---|
| AI engine | Python, PyTorch (MobileNetV2), torchaudio, FastAPI, Groq LLM |
| Frontend | React 19, React Router, Bootstrap, Recharts, React-Leaflet |
| Backend | Node.js, Express, PostgreSQL, Firebase Auth, Cloudinary |
| Deployment | Vercel (frontend), Render (API and AI engine) |

## Run it locally

```bash
git clone https://github.com/Tolbert-Okoth/sauti-ya-afya.git
cd sauti-ya-afya

# AI engine
cd ai-engine && pip install -r requirements.txt && uvicorn main:app --reload

# Backend (new terminal)
cd server && npm install && npm start

# Frontend (new terminal)
cd client/client && npm install && npm start
```

Each part needs its own `.env` (API URLs, Firebase keys, database URL, Groq key).

## Author

Built by **Tolbert Okoth**: [GitHub](https://github.com/Tolbert-Okoth) · [LinkedIn](https://www.linkedin.com/in/tolbert-asumba-542b3b344)
