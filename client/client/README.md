# Sauti ya Afya client: Ramani ya Kifua

The web app health workers and clinicians use. A health worker counts breaths, checks the IMCI
danger signs and records up to four spots on a child's back with the phone. The listening engine
marks crackles, wheeze and possible stridor on a chest map, and the record goes to the clinic
queue. It is a screening aid for trained health workers, not a diagnosis.

## Screens

| Address | Who | What |
| --- | --- | --- |
| `/` | everyone | Choose "I'm with a child" or "I'm at the clinic", and the language |
| `/today` | health worker | Children seen on this phone today, and Send again for any not sent |
| `/visit` | health worker | Child, breaths, danger signs, chest, result |
| `/clinic` | clinician | Queue in IMCI bands (refer, review, home care) with the chest map, scores and recording |
| `/clinic/trends` | clinician | Counts by band, by county and by what the phones heard |

The old addresses `/chw`, `/doctor`, `/doctor/patients` and `/doctor/analytics` redirect to the new ones.

## Run it

```bash
npm install
cp .env.example .env   # then fill in the Firebase keys
npm start              # http://localhost:3000
npm test               # IMCI and display logic
npm run build          # production build in build/
```

On localhost the app talks to the server on port 5000 and the engine on port 8000. Elsewhere it
uses the Render services, or `REACT_APP_SERVER_URL` and `REACT_APP_AI_URL` when set. The existing
`REACT_APP_*` variables keep working with Vite.

## No sign-in, but the server stays protected

There are no login screens in this prototype. The app signs in to Firebase anonymously in the
background, so the server still checks a Firebase token on every route and patient records are
not open to the internet.

Before deploying, turn on anonymous sign-in: Firebase console, Authentication, Sign-in method,
Anonymous, Enable. Until then the app can still record and check a child, but it cannot send
records to the clinic or load the queue, and it says so on screen.

## Things to know

- **Every spot's recording is kept.** The app uploads each recorded spot as `files` with their places
  in `recording_spots`. The server stores each one and lists them in `biomarkers.recordings`, and
  the clinic can play each spot. `recording_url` still holds the first one for older readers. A
  record sent again later from the Today screen carries the result but not the audio, because the
  phone cannot keep audio between visits.
- **Spot numbers are places on the back.** The engine numbers spots in upload order. The app
  rewrites them to 1 upper left, 2 upper right, 3 lower left, 4 lower right before saving, and
  marks such records with `client: "v2"` in the biomarkers.
- **Resolve deletes.** Resolving a child in the queue deletes the record from the server, as the
  old app did.
- **Kiswahili is a first draft.** Every screen has Kiswahili text for the health worker's side, but
  it needs checking by a Kiswahili-speaking health worker. The clinic screens fall back to English
  for some lines.
- **Accuracy is shown as tested.** In testing on 212 children, crackles were found in about 64 in
  100 children who had them (specificity 0.84) and wheeze in about 71 in 100 (specificity 0.92).
  Stridor was checked on very few children, so the app says so wherever it appears.

## Server changes that came with this client

- `POST /api/patients` takes up to four `files` plus `recording_spots`, and still takes one `file`.
- `/api/hard-reset`, `/api/seed-roles` and `/api/seed-counties` are now POST only and shut unless
  the server has an `ADMIN_KEY` of 16 or more characters and the request sends it as `X-Admin-Key`.
  The reset also needs the header `X-Confirm-Reset: drop-all-tables`.
- `/api/users` (list and delete) is limited to signed-in users whose role is ADMIN, so the
  anonymous sign-in this client uses cannot reach it.

## Removed from the old client

Login, sign-up and Google sign-in; staff management and the settings pages; the Leaflet county
map (now a county table on Trends); made-up chart data shown when the server had no records; the
spectrogram view; and two components no screen used.
