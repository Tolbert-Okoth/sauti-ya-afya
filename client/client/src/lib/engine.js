import config from '../config';
import { getAccessCode } from './access';

// The engine takes the same clinic access code as the server (ENGINE_API_KEY on Render).
const headers = () => {
  const code = getAccessCode();
  return code ? { 'X-API-Key': code } : {};
};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// The engine sleeps on Render's free tier; a first request wakes it.
export function wakeEngine() {
  return fetch(`${config.AI_URL}/`, { headers: headers() }).then((r) => r.ok).catch(() => false);
}

// recordings: [{ blob, ext }] in upload order. Returns the engine's result object.
// coughDays: days of cough entered by the health worker (optional); the engine uses it for prompts only.
export async function analyseChild({ recordings, symptoms, ageMonths, breathsPerMinute, coughDays, onStage, signal }) {
  const form = new FormData();
  recordings.forEach((r, i) => form.append('files', r.blob, `spot${i + 1}.${r.ext}`));
  form.append('symptoms', symptoms || '');
  if (ageMonths !== null && ageMonths !== undefined) form.append('age_months', String(ageMonths));
  if (breathsPerMinute !== null && breathsPerMinute !== undefined && breathsPerMinute !== '') {
    form.append('breaths_per_minute', String(breathsPerMinute));
  }
  if (Number.isInteger(coughDays)) form.append('cough_days', String(coughDays));

  onStage?.('sending');
  let res;
  try {
    res = await fetch(`${config.AI_URL}/analyze_child`, { method: 'POST', body: form, headers: headers(), signal });
  } catch (err) {
    if (err.name === 'AbortError') throw err;
    throw new Error('The listening engine could not be reached. It may be starting up; try again in a minute.');
  }
  if (!res.ok) throw new Error(await errorText(res));
  const { job_id: jobId } = await res.json();

  onStage?.('listening');
  for (let i = 0; i < 120; i += 1) {
    await sleep(2500);
    if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
    let status;
    try {
      const r = await fetch(`${config.AI_URL}/status/${jobId}`, { headers: headers(), signal });
      if (!r.ok) throw new Error(await errorText(r));
      status = await r.json();
    } catch (err) {
      if (err.name === 'AbortError') throw err;
      continue; // a dropped poll is not a failed job
    }
    if (status.status === 'completed') return status.result;
    if (status.status === 'failed') throw new Error(status.error || 'The recordings could not be analysed.');
  }
  throw new Error('The engine took too long. Try again.');
}

async function errorText(res) {
  const text = await res.text().catch(() => '');
  try {
    const detail = JSON.parse(text).detail;
    return typeof detail === 'string' ? detail : `The engine answered ${res.status}.`;
  } catch {
    return text || `The engine answered ${res.status}.`;
  }
}
