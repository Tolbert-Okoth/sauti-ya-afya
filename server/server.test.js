/* Route tests for the access code and the private recordings, with a fake database and a fake Cloudinary. */
const test = require('node:test');
const assert = require('node:assert');
const http = require('node:http');

// The server logs with emoji; quiet it so the test runner's own output stays clean.
console.log = () => {};
console.error = () => {};

process.env.ACCESS_KEYS = 'clinic-code-one,clinic-code-two';
process.env.CLOUDINARY_CLOUD_NAME = 'demo';
process.env.CLOUDINARY_API_KEY = 'k';
process.env.CLOUDINARY_API_SECRET = 's';
delete process.env.SAVE_RECORDINGS;
delete process.env.DATABASE_URL;

const { app, db, store } = require('./server');

const KEY = { 'X-Access-Key': 'clinic-code-one' };
const AUDIO = Buffer.from('fake-webm-bytes');
let rows = [];
let calls = [];

db.query = async (sql, params) => {
  calls.push({ sql, params });
  if (sql.startsWith('SELECT * FROM patients')) return { rows };
  if (sql.includes('SELECT id, biomarkers, recording_url FROM patients')) return { rows: rows.filter((r) => r.id === params[0]) };
  if (sql.includes('INSERT INTO patients')) {
    const row = { id: 9, name: params[0], biomarkers: params[8], recording_url: params[11] };
    rows.push(row);
    return { rows: [row] };
  }
  if (sql.startsWith('DELETE FROM patients')) { rows = rows.filter((r) => r.id !== params[0]); return { rows: [] }; }
  if (sql.includes('FROM counties')) return { rows: [{ code: 47, name: 'Nairobi City' }] };
  return { rows: [] };
};
const uploads = [];
const destroyed = [];
store.upload = async (buffer, publicId) => { uploads.push({ buffer, publicId }); return { public_id: publicId }; };
store.destroy = async (asset) => { destroyed.push(asset); return { result: 'ok' }; };

let base;
let fileBase;
const server = app.listen(0);
const fileServer = http.createServer((req, res) => { res.end(AUDIO); }).listen(0);
store.signedUrl = (publicId) => `${fileBase}/${encodeURIComponent(publicId)}`;
test.before(() => {
  base = `http://127.0.0.1:${server.address().port}`;
  fileBase = `http://127.0.0.1:${fileServer.address().port}`;
});
test.after(() => { server.close(); fileServer.close(); });
test.beforeEach(() => { rows = []; calls = []; uploads.length = 0; destroyed.length = 0; });

function saveForm(keep) {
  const form = new FormData();
  form.append('files', new Blob([AUDIO], { type: 'audio/webm' }), 'spot2.webm');
  form.append('files', new Blob([AUDIO], { type: 'audio/webm' }), 'spot4.webm');
  form.append('recording_spots', '[2,4]');
  form.append('name', 'Test Child');
  form.append('dob', '');
  form.append('biomarkers', JSON.stringify({ spots: [], recordings: [{ spot: 1, url: 'https://evil.example/x' }] }));
  if (keep !== undefined) form.append('keep_recordings', keep);
  return form;
}

test('open routes stay open', async () => {
  assert.strictEqual((await fetch(`${base}/health`)).status, 200);
  assert.strictEqual((await fetch(`${base}/api/counties`)).status, 200);
});

test('record routes refuse a missing or wrong code', async () => {
  for (const [method, path] of [['GET', '/api/patients'], ['DELETE', '/api/patients/1'], ['POST', '/api/patients'],
    ['POST', '/api/patients/1/prompt-events'], ['GET', '/api/patients/1/recordings/1'], ['GET', '/api/analytics'],
    ['GET', '/api/check-access']]) {
    const res = await fetch(`${base}${path}`, { method, headers: { 'X-Access-Key': 'wrong-code-wrong' } });
    assert.strictEqual(res.status, 401, `${method} ${path}`);
  }
  assert.strictEqual(calls.length, 0, 'the database is never touched without the code');
});

test('check-access accepts a right code and reports the saving settings', async () => {
  const res = await fetch(`${base}/api/check-access`, { headers: { 'X-Access-Key': 'clinic-code-two' } });
  assert.deepStrictEqual(await res.json(), { ok: true, saving_recordings: true, retention_days: 180 });
});

test('a save with the caregiver\'s agreement keeps each recording privately, with no link', async () => {
  const res = await fetch(`${base}/api/patients`, { method: 'POST', headers: KEY, body: saveForm('yes') });
  assert.strictEqual(res.status, 200);
  assert.strictEqual(uploads.length, 2);
  assert.ok(uploads.every((u) => u.buffer.equals(AUDIO)), 'bytes are stored as recorded');
  const stored = calls.find((c) => c.sql.includes('INSERT')).params;
  assert.strictEqual(stored[11], null, 'recording_url is no longer filled');
  assert.deepStrictEqual(stored[8].recordings.map((r) => [r.spot, r.store, r.format, r.bytes]),
    [[2, 'cloudinary-private', 'webm', AUDIO.length], [4, 'cloudinary-private', 'webm', AUDIO.length]]);
  const body = await res.json();
  assert.strictEqual(JSON.stringify(body).includes('sautiyaafya-recordings'), false);
  assert.strictEqual(JSON.stringify(body).includes('evil.example'), false, 'the app cannot plant a link');
});

test('a saved recording keeps what recorded it', async () => {
  const form = saveForm('yes');
  form.append('recording_inputs', '["chestpiece","phone"]');
  const res = await fetch(`${base}/api/patients`, { method: 'POST', headers: KEY, body: form });
  assert.strictEqual(res.status, 200);
  const stored = calls.find((c) => c.sql.includes('INSERT')).params;
  assert.deepStrictEqual(stored[8].recordings.map((r) => [r.spot, r.input]), [[2, 'chestpiece'], [4, 'phone']]);
});

test('a save without the agreement keeps no audio', async () => {
  for (const keep of [undefined, 'no']) {
    const res = await fetch(`${base}/api/patients`, { method: 'POST', headers: KEY, body: saveForm(keep) });
    assert.strictEqual(res.status, 200);
  }
  assert.strictEqual(uploads.length, 0);
  for (const c of calls.filter((x) => x.sql.includes('INSERT'))) assert.deepStrictEqual(c.params[8].recordings, []);
});

test('SAVE_RECORDINGS=off keeps no audio even with agreement', async () => {
  process.env.SAVE_RECORDINGS = 'off';
  try {
    await fetch(`${base}/api/patients`, { method: 'POST', headers: KEY, body: saveForm('yes') });
  } finally {
    delete process.env.SAVE_RECORDINGS;
  }
  assert.strictEqual(uploads.length, 0);
});

test('a failed database save deletes the recordings it uploaded', async () => {
  const real = db.query;
  db.query = async (sql, params) => { if (sql.includes('INSERT')) throw new Error('db down'); return real(sql, params); };
  try {
    const res = await fetch(`${base}/api/patients`, { method: 'POST', headers: KEY, body: saveForm('yes') });
    assert.strictEqual(res.status, 500);
  } finally {
    db.query = real;
  }
  await new Promise((r) => setTimeout(r, 20));
  assert.deepStrictEqual(destroyed.map((d) => d.public_id).sort(), uploads.map((u) => u.publicId).sort());
});

test('the clinic plays a recording through the server, and gets no link', async () => {
  await fetch(`${base}/api/patients`, { method: 'POST', headers: KEY, body: saveForm('yes') });
  const list = await (await fetch(`${base}/api/patients`, { headers: KEY })).json();
  assert.deepStrictEqual(list[0].biomarkers.recordings, [
    { spot: 2, saved: true, mime: 'audio/webm' }, { spot: 4, saved: true, mime: 'audio/webm' },
  ]);
  assert.strictEqual(JSON.stringify(list).includes('public_id'), false);
  const audio = await fetch(`${base}/api/patients/9/recordings/4`, { headers: KEY });
  assert.strictEqual(audio.status, 200);
  assert.strictEqual(audio.headers.get('content-type'), 'audio/webm');
  assert.strictEqual(audio.headers.get('cache-control'), 'no-store');
  assert.ok(Buffer.from(await audio.arrayBuffer()).equals(AUDIO));
  assert.strictEqual((await fetch(`${base}/api/patients/9/recordings/1`, { headers: KEY })).status, 404);
  assert.strictEqual((await fetch(`${base}/api/patients/9/recordings/7`, { headers: KEY })).status, 400);
});

test('deleting a record deletes its recordings first, old public ones included', async () => {
  rows = [{
    id: 5,
    recording_url: 'https://res.cloudinary.com/demo/video/upload/v1/sautiyaafya-audio/old.webm',
    biomarkers: { recordings: [{ spot: 1, store: 'cloudinary-private', public_id: 'sautiyaafya-recordings/n.webm' }] },
  }];
  const res = await fetch(`${base}/api/patients/5`, { method: 'DELETE', headers: KEY });
  assert.strictEqual(res.status, 200);
  assert.deepStrictEqual(destroyed.map((d) => [d.public_id, d.type]),
    [['sautiyaafya-recordings/n.webm', 'authenticated'], ['sautiyaafya-audio/old', 'upload']]);
  assert.strictEqual(rows.length, 0);
});

test('a recording that cannot be deleted keeps the record', async () => {
  rows = [{ id: 6, recording_url: null, biomarkers: { recordings: [{ spot: 1, store: 'cloudinary-private', public_id: 'x.webm' }] } }];
  const real = store.destroy;
  store.destroy = async () => { throw new Error('cloudinary down'); };
  try {
    const res = await fetch(`${base}/api/patients/6`, { method: 'DELETE', headers: KEY });
    assert.strictEqual(res.status, 500);
  } finally {
    store.destroy = real;
  }
  assert.strictEqual(rows.length, 1);
});

test('wrong codes are limited to 20 per 15 minutes from one address', async () => {
  let last;
  for (let i = 0; i < 25; i += 1) {
    last = await fetch(`${base}/api/patients`, { headers: { 'X-Access-Key': `wrong-code-${i}-xxxx` } });
  }
  assert.strictEqual(last.status, 429);
});
