// Children seen on this phone, kept on the phone so the worker can see today's list.
const KEY = 'sauti.visits.v2';
const KEEP_DAYS = 7;

export function loadVisits() {
  try {
    const all = JSON.parse(localStorage.getItem(KEY) || '[]');
    const cutoff = Date.now() - KEEP_DAYS * 86400000;
    return all.filter((v) => new Date(v.at).getTime() >= cutoff);
  } catch {
    return [];
  }
}

export function saveVisit(visit) {
  const all = loadVisits().filter((v) => v.id !== visit.id);
  all.unshift(visit);
  localStorage.setItem(KEY, JSON.stringify(all.slice(0, 200)));
}

export function todaysVisits() {
  const today = new Date().toDateString();
  return loadVisits().filter((v) => new Date(v.at).toDateString() === today);
}
