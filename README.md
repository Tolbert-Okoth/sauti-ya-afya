# SautiYaAfya: Lung-Sound Screening for Children

**A screening aid that helps community health workers in Kenya spot pneumonia and wheeze in children from phone-recorded lung sounds, then follow WHO IMCI referral rules.**

A health worker records 2 to 4 spots on a child's chest. The AI engine cleans the audio, scores each spot for crackles (a pneumonia sign) and wheeze, and combines that with breathing rate and danger signs to give a referral level. Doctors review flagged cases on a dashboard with the audio and spectrogram.

<img width="1793" height="827" alt="Screenshot 2026-01-31 233325" src="https://github.com/user-attachments/assets/002c4d8c-c1a7-4ce8-88f1-2aabea187a40" />
<img width="1809" height="878" alt="Screenshot 2026-02-01 002110" src="https://github.com/user-attachments/assets/1c1c3964-b4aa-4f2e-bee5-fa975e8079d6" />
<img width="1823" height="869" alt="Screenshot 2026-02-01 002221" src="https://github.com/user-attachments/assets/4a33cdbd-39a7-4a3d-a152-2b336d6604c1" />
<img width="1821" height="924" alt="Screenshot 2026-02-01 002234" src="https://github.com/user-attachments/assets/2fd8a3e0-e9da-478c-b82d-dd10e9d31de3" />

> **Screening aid, not a diagnosis.** The model was trained and tested on stethoscope recordings (mainly the SPRSound dataset, Shanghai, children 1 month to 18 years). It has not yet been validated on phone recordings in Kenya.

## Results (held-out patients)

Tested on **742 recordings from 129 patients the model never saw in training**:

| Measure | Value |
|---|---|
| Overall accuracy (3 classes) | **71.8%** |
| Macro recall | 72.0% |
| Crackle detection per child (sensitivity / specificity) | **0.79 / 0.76** |
| Wheeze detection per child (sensitivity / specificity) | 0.44 / 0.94 |

Wheeze detection per child is weak because few children in the data had wheeze, so breathing rate and IMCI danger signs still drive the risk level. Full numbers and the confusion matrix are in [`ai-engine/model_metrics.json`](ai-engine/model_metrics.json) and [`ai-engine/benchmarks/`](ai-engine/benchmarks/).

## How it works

1. **Audio cleaning** ([`denoise.py`](ai-engine/denoise.py)): each noise type is handled separately (mains hum, background hiss, heart sounds, voices and crying) so that crackles and wheezes survive. Tests check this.
2. **Quality gate:** silent, clipped or noisy recordings are rejected with a "please record again" message, never a false "low risk".
3. **Model:** 5-second windows → band-pass 100–2000 Hz → mel spectrogram → MobileNetV2. Window probabilities are averaged.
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
