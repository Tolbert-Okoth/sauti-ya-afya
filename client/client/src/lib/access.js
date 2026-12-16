// The clinic access code: typed once on each phone, kept on the phone, and sent with every request for records.
// It is never part of the app's own files, so opening the website does not reveal it.
const KEY = 'sauti.access.v1';
const MIN_LENGTH = 12;

const store = () => (typeof localStorage === 'undefined' ? null : localStorage);

export function cleanCode(raw) {
  return typeof raw === 'string' ? raw.trim() : '';
}

export function looksLikeCode(raw) {
  return cleanCode(raw).length >= MIN_LENGTH;
}

export function getAccessCode(storage = store()) {
  try {
    return cleanCode(storage?.getItem(KEY) || '');
  } catch {
    return '';
  }
}

export function setAccessCode(code, storage = store()) {
  storage?.setItem(KEY, cleanCode(code));
}

export function clearAccessCode(storage = store()) {
  storage?.removeItem(KEY);
  storage?.removeItem('sauti.access.info.v1');
}

export function hasAccessCode(storage = store()) {
  return looksLikeCode(getAccessCode(storage));
}

// What the server said about keeping recordings when the code was checked: { saving: bool, days: number|null }.
// Unknown (never checked on this phone) reads as not saving, so the consent box is not offered for nothing.
const INFO = 'sauti.access.info.v1';

export function accessInfoFrom(answer) {
  const days = Number(answer?.retention_days);
  return { saving: answer?.saving_recordings === true, days: Number.isFinite(days) && days > 0 ? days : null };
}

export function setAccessInfo(answer, storage = store()) {
  try { storage?.setItem(INFO, JSON.stringify(accessInfoFrom(answer))); } catch { /* not kept */ }
}

export function getAccessInfo(storage = store()) {
  try {
    const kept = JSON.parse(storage?.getItem(INFO) || 'null');
    return accessInfoFrom(kept && { saving_recordings: kept.saving, retention_days: kept.days });
  } catch {
    return { saving: false, days: null };
  }
}
