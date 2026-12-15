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
}

export function hasAccessCode(storage = store()) {
  return looksLikeCode(getAccessCode(storage));
}
