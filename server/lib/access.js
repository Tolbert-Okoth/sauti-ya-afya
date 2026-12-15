/* Clinic access codes and the patient-record lock. No dependencies beyond Node, so `node --test` can check them.
 *
 * Every route that reads, writes or deletes patient records needs an access code in the X-Access-Key header.
 * The codes live only on the server, in ACCESS_KEYS (comma-separated, each at least MIN_KEY_LENGTH characters).
 * The app never carries a code in its own files: the health worker types it once on each phone, and the phone
 * keeps it. With ACCESS_KEYS unset the record routes stay shut (503), so a forgotten setting fails closed.
 */
const crypto = require('crypto');

const MIN_KEY_LENGTH = 12;

// The configured codes, ignoring blanks and any code too short to be safe.
function parseAccessKeys(raw) {
  if (typeof raw !== 'string') return [];
  return raw.split(',').map((k) => k.trim()).filter((k) => k.length >= MIN_KEY_LENGTH);
}

// Hashing both sides first gives equal-length buffers, so the comparison takes the same time for any input.
function sameSecret(a, b) {
  const ha = crypto.createHash('sha256').update(String(a)).digest();
  const hb = crypto.createHash('sha256').update(String(b)).digest();
  return crypto.timingSafeEqual(ha, hb);
}

// True when `given` matches one of the codes. Every code is compared, so timing does not reveal which one matched.
function accessKeyMatches(given, keys) {
  if (typeof given !== 'string' || given.length < MIN_KEY_LENGTH || !keys.length) return false;
  let ok = false;
  for (const k of keys) ok = sameSecret(given, k) || ok;
  return ok;
}

// Express middleware for the patient routes. Reads ACCESS_KEYS on each request so a change on Render
// takes effect on the next restart without code changes.
function requireAccessKey(req, res, next) {
  const keys = parseAccessKeys(process.env.ACCESS_KEYS);
  if (!keys.length) {
    return res.status(503).json({ message: 'The server has no access code set yet (ACCESS_KEYS).' });
  }
  if (!accessKeyMatches(req.get('X-Access-Key'), keys)) {
    return res.status(401).json({ message: 'The access code was not accepted.' });
  }
  return next();
}

module.exports = { MIN_KEY_LENGTH, parseAccessKeys, accessKeyMatches, requireAccessKey };
