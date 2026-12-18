# SautiYaAfya: Lung-Sound Screening for Children

**A research prototype that helps health workers in Kenya listen to a child's chest with a phone, marks crackles, wheeze and possible stridor, and walks them through WHO IMCI and Kenya's 2022 paediatric protocol to a referral decision.**

A health worker enters the child's age and the caregiver's concerns, counts breaths for a minute, checks danger signs, then records up to four 15-second spots on the child's back. The engine checks each recording, scores the sounds, estimates the breathing rate from the audio as a cross-check, and returns an IMCI band (refer urgently, clinician review, or home care) with a chest map and up to three prompts for the health worker. The record goes to a clinic queue.

> **Research prototype, not a diagnosis and not for clinical use yet.** The sound models were trained and tested on stethoscope recordings of children in Shanghai (SPRSound, 1 month to 18 years). They have **not been tested on Kenyan children, on Kenyan phones, or with the planned chestpiece-and-phone setup**. Stridor is not validated (one test child had it). The Kiswahili text is a first draft that a Kiswahili-speaking health worker still needs to check. Kenyan validation, ethics approval and Pharmacy and Poisons Board review come before any clinical use.

## What happens in a visit

1. **Clinic access code.** Each phone is unlocked once with a code from the clinic (there are no user accounts).
2. **Child:** name, date of birth, county, caregiver's concerns (cough with number of days, fever, fast breathing and so on). Phone number is optional.
3. **Breaths:** a one-minute count with an on-screen timer. IMCI uses this hand count.
4. **Danger signs:** IMCI general danger signs, chest indrawing, stridor at rest, **grunting**, an optional **pulse oximeter reading (SpO2)**, and, for babies under 2 months, the young-infant signs. Grunting or SpO2 below 90% means severe pneumonia, refer urgently; a young-infant sign means possible serious infection, refer urgently.
5. **Listen:** up to four spots on the back (upper left, upper right, lower left, lower right), 15 seconds each. Each spot is checked before scoring and, if it cannot be used, the app says why (too quiet, too loud, noisy, or not recorded on the chest) and asks for that spot again.
6. **Cough (optional):** 20 to 60 seconds of the child coughing, with the phone held in the air 25 to 50 cm from the mouth. The cough model counts coughs to drive prompts; it never gives an illness result.
7. **Result:** IMCI band and what to do, a chest map with each spot's finding, the audio breathing rate beside the hand count (with a recount prompt when they disagree), and up to three health-worker prompts. Recordings are saved only if the caregiver agreed.

The clinic side has a **queue** grouped by IMCI band (with the chest map, scores and, where consented, each spot's recording) and a **trends** page with counts by band, by county and by what the phones heard.

### Recording setup

The intended main setup is a **stethoscope chestpiece with a small microphone plugged into the phone**; the **phone's own microphone pressed on the back** is the fallback. The app records raw audio (the browser's noise suppression, echo cancellation and automatic gain are off). Before recording, the health worker picks Chestpiece or Phone mic (and, where the phone lists more than one, which microphone); each recording keeps that choice so results can later be split by device, and phone-mic recordings get a looser not-a-chest check so phone hiss rejects fewer good recordings. Neither setup has been tested on children yet.

## Screen designs

> **These are design mockups, not screenshots of the running app.** They were drawn on 13 December 2026 with made-up children, places and numbers, and turned into images from the design files. The built app follows the same layout and colours, but it changed after these were drawn (see the list below the pictures).

<table>
<tr>
<td align="center"><img src="docs/mockups/01-today.png" width="180" alt="Design mockup: today's list of children seen on the phone"><br><sub>Today</sub></td>
<td align="center"><img src="docs/mockups/02-child.png" width="180" alt="Design mockup: entering the child's details"><br><sub>Child</sub></td>
<td align="center"><img src="docs/mockups/03-breaths.png" width="180" alt="Design mockup: one-minute breath count"><br><sub>Breaths</sub></td>
<td align="center"><img src="docs/mockups/04-danger-signs.png" width="180" alt="Design mockup: danger signs with a refer-urgently warning"><br><sub>Danger signs</sub></td>
</tr>
<tr>
<td align="center"><img src="docs/mockups/05-listen.png" width="180" alt="Design mockup: recording spot 3 on the child's back"><br><sub>Listen</sub></td>
<td align="center"><img src="docs/mockups/06-result-review.png" width="180" alt="Design mockup: result, clinician review"><br><sub>Result: review</sub></td>
<td align="center"><img src="docs/mockups/07-result-refer.png" width="180" alt="Design mockup: result, refer urgently for possible stridor"><br><sub>Result: refer urgently</sub></td>
<td align="center"><img src="docs/mockups/08-result-home.png" width="180" alt="Design mockup: result, home care"><br><sub>Result: home care</sub></td>
</tr>
</table>

<img src="docs/mockups/09-clinic-trends.png" width="720" alt="Design mockup: clinic trends page with example counts by band and county">

<sub>Clinic trends page (design mockup, example figures).</sub>

How the built app differs from these designs:

- It opens with a **clinic access code**; the designs still say "no sign-in".
- **Danger signs** also has grunting, a pulse oximeter (SpO2) box and the young-infant signs for babies under 2 months.
- **Listen** first asks whether a chestpiece or the phone mic is in use, and has a box for the caregiver's agreement to keep the recordings.
- When the caregiver reports a cough, an optional **cough** recording step follows the chest.
- The **result** also shows the breathing rate estimated from the audio beside the hand count, and up to three prompts for the health worker.
- The clinic queue screen exists in the app but is not shown here, because its design is out of date in several places.

## Results so far (held-out test children, stethoscope recordings)

All numbers are on SPRSound test children the models never saw in training: **1,212 usable recordings from 211 children** (the not-a-chest check removed 5 of 1,219 and 2 more had no usable window). 95% intervals resample whole children. Engine as on `main`: model v8 for crackles and stridor, model v7 for wheeze, calibrated scores, the two-spot crackle rule.

| Measure | Value (95% interval) |
|---|---|
| Macro recall, per recording (crackles, wheeze, normal) | **0.686** (0.63 to 0.74) |
| Normal recordings flagged as crackles | **14.7%** (11.3 to 18.4%) |
| Crackle sensitivity, per recording | 0.65 (0.55 to 0.75) |
| Wheeze sensitivity, per recording | 0.66 (0.54 to 0.77) |
| AUC: crackles / wheeze | 0.83 / 0.91 |

Per child (a simulated visit of up to 4 spots, 200 draws per child; rules chosen on validation children):

| Finding | Rule | Sensitivity | Specificity |
|---|---|---|---|
| Crackles | one spot ≥ 0.61, or two spots ≥ 0.31 (one usable spot: ≥ 0.45) | 0.645 | 0.867 |
| Wheeze | mean of the 2 highest spots ≥ 0.32 | 0.71 (0.56 to 0.85) | 0.92 (0.88 to 0.95) |
| Stridor | any spot ≥ 0.14 | not validated (1 test child) | 2.9% of children without stridor flagged |

The two-spot crackle rule lowered false crackle alarms per child from 15.9% to 13.3% on test (within chance on its own) and from 18.3% to 14.1% in 5-fold cross-validation over all 340 held-out children, with sensitivity unchanged ([`two_spot_rule.json`](ai-engine/benchmarks/two_spot_rule.json)).

**What these numbers do not show**

- **No Kenyan or phone data.** Everything above is stethoscope audio from one hospital in Shanghai, up to 4 kHz.
- **False crackle alarms are the main weakness.** About 1 normal recording in 7 is flagged, and cross-validation suggests the true rate may be nearer 18%. Weak crackle calls (score 0.45 to 0.61) are marked as weak on the result; they hold about two thirds of the false alarms.
- **Infants are barely tested:** 15 test children were under 1 year, the age when pneumonia is most dangerous.
- **Wheeze in children is the least certain number** (35 wheezing test children).
- **Anonymised recordings are grouped by assumption.** SPRSound gives 387 test recordings no patient number; they are grouped by release, age and sex, and some of these children may also appear in training.
- Changes smaller than about 0.05 in macro recall or 3.5 points in crackle false alarms cannot be told apart from chance on this test set.

Full reports are in [`ai-engine/benchmarks/`](ai-engine/benchmarks/); the history of earlier models and numbers is in the [engine README](ai-engine/README.md).

## How the engine works

1. **Cleaning** ([`denoise.py`](ai-engine/denoise.py)): mains hum, background hiss, heart sounds, voices and crying are each handled separately so crackles and wheeze survive.
2. **Checks before scoring:** silent windows, **clipped** windows (more than 0.1% of samples at full scale) and noisy windows are dropped, and the **not-a-chest check** ([`chest_check.py`](ai-engine/chest_check.py)) rejects coughs, talking and crying recorded in the air. A spot that fails gets a reason and a "record again" prompt, never a false "low risk". `CHEST_CHECK=off` turns the chest check off.
3. **Sound models:** 5-second windows, band-passed 100 to 2000 Hz. v8 (25 ms and 64 ms frames plus an onset channel) scores crackles and stridor; v7 (MobileNetV2 on mel spectrograms) scores wheeze. Scores are calibrated ([`calibration.py`](ai-engine/calibration.py)).
4. **Per child** ([`analyzer.py`](ai-engine/analyzer.py)): the spot scores are combined with the rules above. Each spot's label on the chest map follows the child result, so a spot never shows a finding the child was not called with.
5. **Clinical logic** ([`imci.py`](ai-engine/imci.py)): WHO IMCI with Kenya's Basic Paediatric Protocols 2022 combines the sound findings with age, the hand-counted breathing rate, chest indrawing, grunting, SpO2 and danger signs. Any danger sign means urgent referral. The plain-text explanation comes from these rules.
6. **Breathing rate from the audio** ([`breathing.py`](ai-engine/breathing.py)): shown beside the hand count, never used to classify. When the two fall on different sides of the IMCI cut-off the app asks for a recount. About 1 child in 5 reads at half or double the true rate.
7. **Cough model** ([`cough.py`](ai-engine/cough.py)): counts coughs in the optional cough recording to drive prompts. No illness result, no croup or whooping-cough detection.
8. **Health-worker prompts** ([`prompts.py`](ai-engine/prompts.py)): eight prompts from IMCI and the Kenyan protocol (listen again for stridor, record a spot again, recount breaths, ask how long the cough has lasted, cough over 14 days, and others), at most three per visit. They add a question or an action and never change the classification, the risk colour or the referral.

Details, thresholds and test results for each part: [`ai-engine/README.md`](ai-engine/README.md).

## Privacy and access

- **No logins.** Every route that reads, writes or deletes patient records needs a clinic access code (`ACCESS_KEYS` on the server, `ENGINE_API_KEY` on the engine). With no codes set, record routes stay closed. Repeated wrong codes are refused.
- **Recordings only with consent.** The health worker ticks that the caregiver agreed (off by default); otherwise only the result is saved.
- Consented recordings are stored as **private** Cloudinary files, played back only through the server, and **deleted after 180 days** (`RECORDING_RETENTION_DAYS`). `SAVE_RECORDINGS=off` stops new uploads.
- The services run on Render, Vercel and Cloudinary, outside Kenya. Kenyan hosting and registration under Kenya's Data Protection Act are needed before real use.

More detail: [`client/client/README.md`](client/client/README.md).

## Tech stack

| Part | Technology |
|---|---|
| Engine | Python, PyTorch, torchaudio, FastAPI (`ai-engine/`) |
| App | React 19, React Router, Vite (`client/client/`) |
| Server | Node.js, Express, PostgreSQL, Cloudinary (`server/`) |
| Hosting | Vercel (app), Render (server and engine) |

## Run it locally

```bash
git clone https://github.com/Tolbert-Okoth/sauti-ya-afya.git
cd sauti-ya-afya

# Engine (needs ffmpeg on the system)
cd ai-engine && pip install -r requirements.txt && python main.py

# Server (new terminal)
cd server && npm install && npm start

# App (new terminal)
cd client/client && npm install && npm start   # http://localhost:3000
```

Settings, by name only (put values in each part's own `.env`, never in the repo):

- **Server:** `DATABASE_URL` (or `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD`), `ACCESS_KEYS`, `ADMIN_KEY`, `CLOUDINARY_CLOUD_NAME`, `CLOUDINARY_API_KEY`, `CLOUDINARY_API_SECRET`, `SAVE_RECORDINGS`, `RECORDING_RETENTION_DAYS`
- **Engine:** `ENGINE_API_KEY` (same codes as `ACCESS_KEYS`), `ALLOWED_ORIGINS`, `CHEST_CHECK`, `PROMPTS_OFF`, `PROMPTS_COUGH_DAYS`, `SAUTI_MODEL_URL` and `SAUTI_MODEL_TOKEN` (private model store; the trained weights are not in this repository, see `ai-engine/README.md`)
- **App:** `REACT_APP_SERVER_URL`, `REACT_APP_AI_URL` (only to point at other servers)

Tests: `python -m pytest -q tests` in `ai-engine/`, `npm test` in `server/` and in `client/client/`.

## Licence

Copyright (C) 2026 Tolbert Okoth Asumba.

The source code in this repository is free software under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0-only). You may use, change and share it, but if you run a changed version for others, including over a network, you must publish your changed source under the same licence and keep this copyright notice.

The licence does **not** cover:

- **Trained model weights** (the `.pth` files and any later versions). They are not in this repository. All rights reserved. No use, copying or redistribution without written permission from the author.
- **Clinical data** (recordings and clinical details collected in pilots or studies). These belong to the partner institutions and are governed by their ethics approvals and data agreements, not by this licence.

Public datasets the models were trained on (such as SPRSound) keep their own licences.

## Author

Built by **Tolbert Okoth**: [GitHub](https://github.com/Tolbert-Okoth) · [LinkedIn](https://www.linkedin.com/in/tolbert-asumba-542b3b344)
