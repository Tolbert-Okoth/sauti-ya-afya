// Display helpers that depend on the browser's locale.
export function timeOf(date, lang) {
  return new Date(date).toLocaleTimeString(lang === 'sw' ? 'sw-KE' : 'en-KE', { hour: '2-digit', minute: '2-digit' });
}

export function todayLong(lang) {
  return new Date().toLocaleDateString(lang === 'sw' ? 'sw-KE' : 'en-GB', { weekday: 'long', day: 'numeric', month: 'long' });
}

export function dateTimeShort(date, lang) {
  const d = new Date(date);
  const sameDay = d.toDateString() === new Date().toDateString();
  const time = timeOf(d, lang);
  if (sameDay) return time;
  return `${d.toLocaleDateString(lang === 'sw' ? 'sw-KE' : 'en-GB', { day: 'numeric', month: 'short' })}, ${time}`;
}
