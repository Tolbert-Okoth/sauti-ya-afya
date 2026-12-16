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
| `/visit` | health worker | Child, breaths, danger signs (with grunting, SpO2 and young-infant signs), chest, optional cough recording, result |
| `/clinic` | clinician | Queue in IMCI bands (refer, review, home care) with the chest map, scores and recording |
| `/clinic/trends` | clinician | Counts by band, by county and by what the phones heard |

The old addresses `/chw`, `/doctor`, `/doctor/patients` and `/doctor/analytics` redirect to the new ones.

## Run it

```bash
npm install
cp .env.example .env   # only needed to point at other servers
npm start              # http://localhost:3000
npm test               # IMCI and display logic
npm run build          # production build in build/
```

On localhost the app talks to the server on port 5000 and the engine on port 8000. Elsewhere it
uses the Render services, or `REACT_APP_SERVER_URL` and `REACT_APP_AI_URL` when set. The existing
`REACT_APP_*` variables keep working with Vite.

## Access

There are no logins. Every record request needs a clinic access code, typed once on each phone (see
[Clinic access code and saved recordings](#clinic-access-code-and-saved-recordings) below). Without
`ACCESS_KEYS` set on the server, the record routes stay shut.

## Things to know

- **Recordings are kept only with the caregiver's agreement.** When the health worker ticks that the
  caregiver agreed, the app uploads each recorded spot as `files` with their places in
  `recording_spots`. The server stores each one privately and lists them in `biomarkers.recordings`,
  and the clinic can play each spot. `recording_url` still holds the first one for older readers. A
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
- **Breathing rate from the recordings is a cross-check.** The result screen shows the engine's
  audio rate (`biomarkers.audio_breathing`) beside the health worker's count, marked rough unless
  the engine rated it medium confidence. When the two fall on different sides of the IMCI cut-off,
  or there is no count and the recordings suggest fast breathing, it asks for a full-minute recount
  (**Recount breaths**). The recount screen does not show the audio number, so it cannot sway the
  count. The new count goes to the engine with the same recordings, the result is replaced, and
  the earlier record is removed from the clinic list. The IMCI result always uses the hand count.
  The screen says the limits in plain words: about 1 child in 5 reads at half or double the real
  rate, and it is untested on phone recordings, Kenyan children and babies under 2 months.
- **Accuracy is shown as tested.** The result screen says it in round numbers (about 6 in 10
  children with crackles found, 7 in 10 with wheeze). In testing on 211 children, the two-spot crackle rule found
  crackles in about 65 in 100 children who had them (specificity 0.87) and wheeze in about 71 in 100
  (specificity 0.92). Stridor was checked on one test child, so the app says so wherever it appears.
  These are SPRSound (Shanghai) children, not Kenyan children or phone recordings.

## Server changes that came with this client

- `POST /api/patients` takes up to four `files` plus `recording_spots`, and still takes one `file`.
- `/api/hard-reset`, `/api/seed-roles` and `/api/seed-counties` are now POST only and shut unless
  the server has an `ADMIN_KEY` of 16 or more characters and the request sends it as `X-Admin-Key`.
  The reset also needs the header `X-Confirm-Reset: drop-all-tables`.
- `/api/users` (list and delete) needs the same `X-Admin-Key` as the reset and seed routes.
- Firebase is removed: no token check, and `/api/login`, `/api/register` and `/api/settings` are
  gone because nothing uses them now. New records get county 47 (Nairobi) as `county_id`; the
  county the health worker picked is kept in `location`, as before.

## Clinic access code and saved recordings

There are still no logins. Instead every route that reads, writes or deletes patient records needs a
clinic access code:

- The server keeps the codes in `ACCESS_KEYS` (comma-separated, 12+ characters each; one code per
  clinic lets you retire one without the others). With `ACCESS_KEYS` unset the record routes answer
  503, so a missing setting never leaves records open. 20 wrong codes in 15 minutes from one
  address are refused with 429.
- The app asks for the code once on each phone (first screen), checks it with
  `GET /api/check-access`, keeps it on the phone and sends it as `X-Access-Key` (server) and
  `X-API-Key` (engine). "Forget the access code on this phone" removes it. The code is never part
  of the app's files, so `REACT_APP_ENGINE_API_KEY` is no longer used.
- Locked: `GET/POST /api/patients`, `DELETE /api/patients/:id`, `POST /api/patients/:id/prompt-events`,
  `GET /api/patients/:id/recordings/:spot`, `GET /api/analytics`, `GET /api/check-access`.
  Open: `/`, `/health`, `/api/counties`, `/api/system-config`. Admin routes keep `ADMIN_KEY`.

Recordings (`server/lib/recordings.js`):

- Kept only when the health worker ticks that the caregiver agreed (unticked by default). Without
  it the phone does not send the audio and only the result is saved.
- Stored on Cloudinary as private (`authenticated`) raw files, byte for byte as the phone recorded
  them and the engine heard them (WebM/Opus on most Android phones). The record keeps the file id,
  type, size and SHA-256, never a link. The clinic plays a recording through
  `GET /api/patients/:id/recordings/:spot`; no link to the file reaches a phone.
- Deleted after `RECORDING_RETENTION_DAYS` (default 180) by a daily sweep, which notes the deletion in
  the record. Deleting a record deletes its recordings first; if that fails, the record stays.
- `SAVE_RECORDINGS=off` stops all new uploads.
- Recordings saved before this change stay at their old public Cloudinary links. The server no longer
  hands those links out and plays them through the same route, and deleting the record deletes them,
  but the daily sweep leaves them alone.

## Removed from the old client

Login, sign-up and Google sign-in; staff management and the settings pages; the Leaflet county
map (now a county table on Trends); made-up chart data shown when the server had no records; the
spectrogram view; and two components no screen used.
