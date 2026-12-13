import config from '../config';
import { getIdToken, ServerAccessError } from './firebase';

async function request(path, { method = 'GET', body } = {}) {
  const token = await getIdToken();
  let res;
  try {
    res = await fetch(`${config.API_BASE_URL}${path}`, {
      method,
      body,
      headers: { Authorization: `Bearer ${token}` },
    });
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

// The server keeps one audio file per child (the first recorded spot).
export function savePatient(record, audio) {
  const form = new FormData();
  if (audio) form.append('file', audio.blob, `recording.${audio.ext}`);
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
