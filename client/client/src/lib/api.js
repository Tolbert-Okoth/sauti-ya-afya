// No sign-in in this prototype: the server answers every request without a token.
import config from '../config';

export class ServerAccessError extends Error {
  constructor(code, message) {
    super(message);
    this.code = code;
  }
}

async function request(path, { method = 'GET', body, headers } = {}) {
  let res;
  try {
    res = await fetch(`${config.API_BASE_URL}${path}`, { method, body, headers });
  } catch {
    throw new ServerAccessError('offline', 'The server could not be reached. It may be starting up; try again in a minute.');
  }
  if (!res.ok) {
    const text = await res.text().catch(() => '');
    let message = text;
    try { message = JSON.parse(text).message || JSON.parse(text).error || text; } catch { /* plain text */ }
    throw new ServerAccessError(`http-${res.status}`, message || `The server answered ${res.status}.`);
  }
  return res.json();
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

// audios: [{ spot, blob, ext }] for each recorded spot, in order. The server keeps each spot's
// recording and lists them in biomarkers.recordings.
export function savePatient(record, audios = []) {
  const form = new FormData();
  const list = audios.filter((a) => a && a.blob);
  list.forEach((a) => form.append('files', a.blob, `spot${a.spot}.${a.ext}`));
  if (list.length) form.append('recording_spots', JSON.stringify(list.map((a) => a.spot)));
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
