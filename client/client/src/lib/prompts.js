// Health-worker prompts from the engine (ai-engine/prompts.py): at most 3 short questions or actions per visit,
// shown beside the IMCI result. They never change the classification, the band or a referral.

export const PROMPT_EVENTS = ['shown', 'acted', 'dismissed'];

// The engine numbers chest spots in upload order; the app shows them by chest position.
export function placePrompts(list, positions) {
  return (list || []).map((p) => (Array.isArray(p.spots)
    ? { ...p, spots: p.spots.map((n) => positions[n - 1] ?? n).sort((a, b) => a - b) }
    : p));
}

export function hasPrompts(result) {
  return Boolean(result && result.prompts_version);
}

export function promptShown(result, id) {
  return hasPrompts(result) && (result.prompts || []).some((p) => p.id === id);
}

// The text in the screen language. Kiswahili prompt text is a draft until a Kenyan clinician checks it.
export function promptText(p, lang) {
  if (lang === 'sw' && p.text_sw) return { text: p.text_sw, draft: p.text_sw_status === 'draft' };
  return { text: p.text, draft: false };
}

// After "how many days" is answered on the result screen: the follow-up prompt when the days reach the cut-off.
export function followUp(result, id, days) {
  const f = result?.prompt_followups?.[id];
  if (!f || days === null || days === undefined || Number.isNaN(days)) return null;
  return days >= f.when_days_at_least ? { ...f, cough_days: days } : null;
}

export function parseDays(text) {
  const s = String(text ?? '').trim();
  if (!/^\d{1,3}$/.test(s)) return null;
  const n = Number(s);
  return n <= 365 ? n : null;
}

// One log entry: which prompt, which version of the wording and rule, what the health worker did, when.
export function promptEvent(p, event, value, now = new Date()) {
  if (!PROMPT_EVENTS.includes(event)) throw new Error(`unknown prompt event ${event}`);
  const e = { id: p.id, version: p.version || '', event, at: now.toISOString() };
  if (Number.isInteger(value)) e.value = value;
  return e;
}

// The reason line in the screen language (why_sw is a draft, like text_sw).
export function promptWhy(p, lang) {
  return lang === 'sw' && p.why_sw ? p.why_sw : p.why;
}

// Extra detail under a prompt. The cough re-record prompt carries a fixed problem code ("unreadable" or
// "short_or_quiet"); outside English it is shown from that code, and other free-text detail is left out.
export function promptDetailKey(p, lang) {
  if (p.problem) return { key: `coughProblem_${p.problem === 'short_or_quiet' ? 'short_or_quiet' : 'unreadable'}` };
  if (!p.detail) return null;
  return lang === 'en' ? { text: p.detail } : null;
}
