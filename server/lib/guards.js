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

// Express middleware for the reset and seed routes: they answer 404 unless ADMIN_KEY is set,
// and 403 unless the X-Admin-Key header matches it.
function requireAdminKey(req, res, next) {
  const expected = process.env.ADMIN_KEY;
  if (!expected || expected.length < 16) return res.status(404).send('Not found');
  if (!adminKeyMatches(req.get('X-Admin-Key'), expected)) return res.status(403).send('Forbidden');
  return next();
}

// Anonymous Firebase users (the no-sign-in client) are never staff.
function isAnonymous(user) {
  return !user || user.firebase?.sign_in_provider === 'anonymous' || !user.email;
}

module.exports = { MAX_SPOTS, parseSpots, adminKeyMatches, requireAdminKey, isAnonymous };
