/* Small helpers for server.js with no dependencies, so they can be tested with `node --test`. */
const crypto = require('crypto');

const MAX_SPOTS = 4;

// Positions on the back (1-4) for the uploaded chest recordings, in upload order.
// The client sends them as a JSON array in `recording_spots`; anything else falls back to 1..n.
function parseSpots(raw, count) {
  let spots = [];
  try {
    spots = typeof raw === 'string' ? JSON.parse(raw) : raw;
  } catch {
    spots = [];
  }
  const fallback = Array.from({ length: count }, (_, i) => i + 1);
  if (!Array.isArray(spots) || spots.length !== count) return fallback;
  const ok = spots.every((n) => Number.isInteger(n) && n >= 1 && n <= MAX_SPOTS) && new Set(spots).size === spots.length;
  return ok ? spots : fallback;
}

// True when `given` matches the ADMIN_KEY. With no key (or a short one) set, every admin route stays shut.
function adminKeyMatches(given, expected) {
  if (!expected || expected.length < 16 || typeof given !== 'string') return false;
  const a = Buffer.from(given);
  const b = Buffer.from(expected);
  return a.length === b.length && crypto.timingSafeEqual(a, b);
}

// Express middleware for the reset, seed and staff-list routes: they answer 404 unless ADMIN_KEY is set,
// and 403 unless the X-Admin-Key header matches it.
function requireAdminKey(req, res, next) {
  const expected = process.env.ADMIN_KEY;
  if (!expected || expected.length < 16) return res.status(404).send('Not found');
  if (!adminKeyMatches(req.get('X-Admin-Key'), expected)) return res.status(403).send('Forbidden');
  return next();
}

// Health-worker prompt log entries the app sends after a result (ai-engine/prompts.py ids).
const PROMPT_IDS = new Set(['stridor_listen', 'record_again_chest', 'breathing_recount', 'cough_14_days',
  'crackles_listen_again', 'wheeze_ask_before', 'cough_how_long', 'record_cough_again', 'coughing_fits']);
const PROMPT_EVENTS = new Set(['shown', 'acted', 'dismissed']);
const MAX_PROMPT_EVENTS = 30;       // per request
const MAX_PROMPT_LOG = 200;         // per record

// Returns a clean copy of the events (only id, version, event, at and a whole-number value), or null if
// anything is malformed. Free text is never stored.
function cleanPromptEvents(body) {
  const events = body && body.events;
  if (!Array.isArray(events) || events.length === 0 || events.length > MAX_PROMPT_EVENTS) return null;
  const out = [];
  for (const e of events) {
    if (!e || typeof e !== 'object') return null;
    if (!PROMPT_IDS.has(e.id) || !PROMPT_EVENTS.has(e.event)) return null;
    if (typeof e.version !== 'string' || !/^[a-z0-9.-]{0,20}$/.test(e.version)) return null;
    if (typeof e.at !== 'string' || e.at.length > 30 || Number.isNaN(Date.parse(e.at))) return null;
    const clean = { id: e.id, version: e.version, event: e.event, at: new Date(e.at).toISOString() };
    if (e.value !== undefined) {
      if (!Number.isInteger(e.value) || e.value < 0 || e.value > 365) return null;
      clean.value = e.value;
    }
    out.push(clean);
  }
  return out;
}

// The prompt log that arrives with a new record is cleaned the same way as later appends: each event is
// kept only if it passes cleanPromptEvents, and at most MAX_PROMPT_LOG are kept. Anything else is dropped.
function cleanSavedPromptLog(log) {
  if (!Array.isArray(log)) return [];
  const out = [];
  for (const e of log) {
    const clean = cleanPromptEvents({ events: [e] });
    if (clean) out.push(clean[0]);
    if (out.length >= MAX_PROMPT_LOG) break;
  }
  return out;
}

module.exports = {
  MAX_SPOTS, parseSpots, adminKeyMatches, requireAdminKey, cleanPromptEvents, cleanSavedPromptLog, MAX_PROMPT_LOG,
};
