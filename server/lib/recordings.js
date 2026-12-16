/* Chest recordings: kept private, only with the caregiver's agreement, and deleted after a set number of days.
 *
 * Where the audio lives: Cloudinary, as private ("authenticated") raw files, so the bytes stay exactly as the phone
 * recorded them and the engine heard them, and no public link exists. Only the server can fetch a file; the app
 * plays it through GET /api/patients/:id/recordings/:spot, which needs the clinic access code.
 *
 * What is kept: a recording is uploaded only when the health worker ticks that the caregiver agreed
 * (keep_recordings=yes). The record keeps the file's id, type, size and SHA-256, never a link.
 *
 * How long: RECORDING_RETENTION_DAYS (default 180). A daily sweep deletes older private recordings from Cloudinary
 * and notes the deletion in the record. Deleting a record deletes its recordings too.
 *
 * SAVE_RECORDINGS=off stops all new uploads. Recordings saved before this change (public Cloudinary links in
 * recording_url / biomarkers.recordings[].url) are left where they are, but the server no longer hands out their links.
 */
const crypto = require('crypto');

const FOLDER = 'sautiyaafya-recordings';
const STORE = 'cloudinary-private';
const DEFAULT_RETENTION_DAYS = 180;
const DAY_MS = 86400000;
const AUDIO_TYPES = {
  webm: 'audio/webm', ogg: 'audio/ogg', oga: 'audio/ogg', m4a: 'audio/mp4', mp4: 'audio/mp4',
  wav: 'audio/wav', mp3: 'audio/mpeg', aac: 'audio/aac', flac: 'audio/flac', '3gp': 'audio/3gpp',
};

// The caregiver's agreement, as the app sends it.
function consentGiven(raw) {
  return raw === true || raw === 'yes' || raw === 'true';
}

function cloudinaryConfigured(env = process.env) {
  return Boolean(env.CLOUDINARY_CLOUD_NAME && env.CLOUDINARY_API_KEY && env.CLOUDINARY_API_SECRET);
}

function savingEnabled(env = process.env) {
  return String(env.SAVE_RECORDINGS || 'on').toLowerCase() !== 'off' && cloudinaryConfigured(env);
}

function retentionDays(env = process.env) {
  const n = Number(env.RECORDING_RETENTION_DAYS);
  if (!Number.isFinite(n) || n < 1) return DEFAULT_RETENTION_DAYS;
  return Math.min(Math.floor(n), 3650);
}

// File type from the upload's name (spot1.webm) or its MIME type; unknown types are kept as .bin / octet-stream.
function audioFormat(file) {
  const fromName = /\.([a-z0-9]{2,5})$/i.exec(file?.originalname || '')?.[1]?.toLowerCase();
  if (fromName && AUDIO_TYPES[fromName]) return { ext: fromName, mime: AUDIO_TYPES[fromName] };
  const mime = String(file?.mimetype || '').split(';')[0].trim().toLowerCase();
  const ext = Object.keys(AUDIO_TYPES).find((k) => AUDIO_TYPES[k] === mime);
  return ext ? { ext, mime } : { ext: 'bin', mime: 'application/octet-stream' };
}

// What recorded each file, as the app sends it: a JSON list in upload order of 'chestpiece' or 'phone'.
// Anything else (missing, not JSON, wrong length, unknown value) becomes 'unknown' for that file.
const INPUTS = ['chestpiece', 'phone'];
function parseInputs(raw, count) {
  let list = [];
  try { list = JSON.parse(raw); } catch { list = []; }
  if (!Array.isArray(list) || list.length !== count) list = [];
  return Array.from({ length: count }, (_, i) => {
    const v = typeof list[i] === 'string' ? list[i].trim().toLowerCase() : '';
    return INPUTS.includes(v) ? v : 'unknown';
  });
}

// What the record keeps about one saved recording. No link: the file is fetched by its id.
// input: what recorded it ('chestpiece', 'phone'); left out when not known.
function recordingEntry(spot, file, publicId, now = new Date(), input = undefined) {
  const { ext, mime } = audioFormat(file);
  return {
    spot,
    ...(INPUTS.includes(input) ? { input } : {}),
    store: STORE,
    public_id: publicId,
    format: ext,
    mime,
    bytes: file.buffer.length,
    sha256: crypto.createHash('sha256').update(file.buffer).digest('hex'),
    saved_at: now.toISOString(),
  };
}

function newPublicId(ext) {
  return `${FOLDER}/${crypto.randomUUID()}.${ext}`;
}

// The asset behind a recording link saved before this change, so it can be fetched or deleted.
// https://res.cloudinary.com/<cloud>/<video|raw|image>/upload/[v123/]<public_id>[.<ext>]
function legacyAsset(url) {
  let u;
  try {
    u = new URL(url);
  } catch {
    return null;
  }
  if (u.protocol !== 'https:' || u.hostname !== 'res.cloudinary.com') return null;
  const m = /^\/[^/]+\/(video|raw|image)\/upload\/(?:v\d+\/)?(.+)$/.exec(u.pathname);
  if (!m) return null;
  const resourceType = m[1];
  const path = decodeURIComponent(m[2]);
  const publicId = resourceType === 'raw' ? path : path.replace(/\.[a-z0-9]{2,5}$/i, '');
  const ext = /\.([a-z0-9]{2,5})$/i.exec(path)?.[1]?.toLowerCase() || 'bin';
  return { url: u.toString(), public_id: publicId, resource_type: resourceType, mime: AUDIO_TYPES[ext] || 'application/octet-stream' };
}

function asObject(biomarkers) {
  if (!biomarkers) return {};
  if (typeof biomarkers === 'string') {
    try { return JSON.parse(biomarkers) || {}; } catch { return {}; }
  }
  return biomarkers;
}

// Which spots have a recording the clinic can play, without any link or file id.
function recordingList(row) {
  const bm = asObject(row.biomarkers);
  const list = Array.isArray(bm.recordings) ? bm.recordings : [];
  const out = [];
  for (const r of list) {
    if (!r || !Number.isInteger(r.spot)) continue;
    if (r.store === STORE && r.public_id) out.push({ spot: r.spot, saved: true, mime: r.mime || null });
    else if (r.url) out.push({ spot: r.spot, saved: true, legacy: true });
    else if (r.deleted_at) out.push({ spot: r.spot, saved: false, deleted_at: r.deleted_at });
  }
  if (!out.length && row.recording_url) out.push({ spot: 1, saved: true, legacy: true });
  return out;
}

// A patient row as the API returns it: no recording links or file ids, just which spots can be played.
function publicRow(row) {
  const bm = asObject(row.biomarkers);
  const { recording_url: _ignored, ...rest } = row;
  return { ...rest, biomarkers: { ...bm, recordings: recordingList(row) } };
}

// The stored recording for one spot: { kind: 'private', entry } or { kind: 'legacy', asset }, or null.
function findRecording(row, spot) {
  const bm = asObject(row.biomarkers);
  const list = Array.isArray(bm.recordings) ? bm.recordings : [];
  const r = list.find((x) => x && x.spot === spot);
  if (r && r.store === STORE && r.public_id) return { kind: 'private', entry: r };
  if (r && r.url) {
    const asset = legacyAsset(r.url);
    return asset ? { kind: 'legacy', asset } : null;
  }
  if (!list.length && spot === 1 && row.recording_url) {
    const asset = legacyAsset(row.recording_url);
    return asset ? { kind: 'legacy', asset } : null;
  }
  return null;
}

// Every Cloudinary asset a record holds, so deleting the record can delete them too.
function assetsOf(row) {
  const bm = asObject(row.biomarkers);
  const list = Array.isArray(bm.recordings) ? bm.recordings : [];
  const out = [];
  for (const r of list) {
    if (r && r.store === STORE && r.public_id) out.push({ public_id: r.public_id, resource_type: 'raw', type: 'authenticated' });
    else if (r && r.url) {
      const a = legacyAsset(r.url);
      if (a) out.push({ public_id: a.public_id, resource_type: a.resource_type, type: 'upload' });
    }
  }
  if (row.recording_url) {
    const a = legacyAsset(row.recording_url);
    if (a && !out.some((x) => x.public_id === a.public_id)) {
      out.push({ public_id: a.public_id, resource_type: a.resource_type, type: 'upload' });
    }
  }
  return out;
}

// The recordings list after the retention sweep: private files past their time become a note of the deletion.
function expireRecordings(biomarkers, now, days) {
  const bm = asObject(biomarkers);
  const list = Array.isArray(bm.recordings) ? bm.recordings : [];
  const cutoff = now.getTime() - days * DAY_MS;
  const expired = [];
  const kept = list.map((r) => {
    if (r && r.store === STORE && r.public_id && Date.parse(r.saved_at) < cutoff) {
      expired.push(r.public_id);
      return { spot: r.spot, deleted_at: now.toISOString(), deleted_because: `kept ${days} days` };
    }
    return r;
  });
  return { expired, recordings: kept };
}

// Cloudinary calls, given the configured `cloudinary.v2` object.
function cloudStore(cloudinary) {
  const upload = (buffer, publicId) => new Promise((resolve, reject) => {
    const s = cloudinary.uploader.upload_stream(
      { resource_type: 'raw', type: 'authenticated', public_id: publicId, overwrite: false },
      (error, result) => (error ? reject(error) : resolve(result)),
    );
    s.end(buffer);
  });
  // A signed link that works for one minute, used only by the server to fetch the file.
  const signedUrl = (publicId) => cloudinary.utils.private_download_url(publicId, '', {
    resource_type: 'raw', type: 'authenticated', expires_at: Math.floor(Date.now() / 1000) + 60,
  });
  const destroy = (asset) => cloudinary.uploader.destroy(asset.public_id, {
    resource_type: asset.resource_type, type: asset.type, invalidate: true,
  });
  return { upload, signedUrl, destroy };
}

module.exports = {
  FOLDER, STORE, DEFAULT_RETENTION_DAYS, consentGiven, cloudinaryConfigured, savingEnabled, retentionDays,
  INPUTS, parseInputs, audioFormat, recordingEntry, newPublicId, legacyAsset, recordingList, publicRow, findRecording, assetsOf,
  expireRecordings, cloudStore,
};
