// No logins: every request for records carries the clinic access code typed on this phone (lib/access.js).
import config from '../config';
import { clearAccessCode, getAccessCode } from './access';
import { inputsOf } from './inputs.js';

export class ServerAccessError extends Error {
  constructor(code, message) {
    super(message);
    this.code = code;
  }
}

async function send(path, { method = 'GET', body, headers, code } = {}) {
  const key = code ?? getAccessCode();
  let res;
  try {
    res = await fetch(`${config.API_BASE_URL}${path}`, { method, body, headers: { ...headers, 'X-Access-Key': key } });
  } catch {
    throw new ServerAccessError('offline', 'The server could not be reached. It may be starting up; try again in a minute.');
  }
  // A code the server no longer accepts is forgotten, so the first screen asks for it again.
  if (res.status === 401 && code === undefined) clearAccessCode();
  if (!res.ok) {
    const text = await res.text().catch(() => '');
    let message = text;
    try { message = JSON.parse(text).message || JSON.parse(text).error || text; } catch { /* plain text */ }
    throw new ServerAccessError(`http-${res.status}`, message || `The server answered ${res.status}.`);
  }
  return res;
}

const request = async (path, options) => (await send(path, options)).json();

// Checks a typed code before the phone keeps it. Returns the server's answer, or throws (http-401: wrong code).
export const checkAccess = (code) => request('/check-access', { code });

// One saved chest recording, fetched through the server (the phone never gets a link to the file).
export async function getRecording(id, spot) {
  const res = await send(`/patients/${id}/recordings/${spot}`);
  return res.blob();
}

export const getCounties = () => request('/counties');
export const getPatients = () => request('/patients');
export const deletePatient = (id) => request(`/patients/${id}`, { method: 'DELETE' });

// Health-worker prompt log entries (shown / acted / dismissed), appended to the child's saved record.
export const sendPromptEvents = (id, events) => request(`/patients/${id}/prompt-events`, {
  method: 'POST',
  body: JSON.stringify({ events }),
  headers: { 'Content-Type': 'application/json' },
});

// audios: [{ spot, blob, ext }] for each recorded spot, in order. The recordings are sent, and kept privately on
// the server, only when keep is true (the caregiver agreed); otherwise only the result is saved.
export function savePatient(record, audios = [], keep = false) {
  const form = new FormData();
  const list = keep ? audios.filter((a) => a && a.blob) : [];
  if (list.length) form.append('keep_recordings', 'yes');
  list.forEach((a) => form.append('files', a.blob, `spot${a.spot}.${a.ext}`));
  if (list.length) form.append('recording_spots', JSON.stringify(list.map((a) => a.spot)));
  // The microphone behind each kept file, so a saved recording can be split by device without its record.
  if (list.length) form.append('recording_inputs', JSON.stringify(inputsOf(list)));
  const fields = {
    name: record.name,
    age: record.ageLabel,
    dob: record.dob,
    location: record.county,
    phone: record.phone,
    symptoms: record.symptoms,
    diagnosis: record.diagnosis,
    risk_level: record.risk,
    biomarkers: JSON.stringify(record.biomarkers || {}),
    spectrogram: '',
  };
  for (const [k, v] of Object.entries(fields)) form.append(k, v ?? '');
  return request('/patients', { method: 'POST', body: form });
}
