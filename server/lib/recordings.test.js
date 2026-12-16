const test = require('node:test');
const assert = require('node:assert');
const rec = require('./recordings');

const env = { CLOUDINARY_CLOUD_NAME: 'c', CLOUDINARY_API_KEY: 'k', CLOUDINARY_API_SECRET: 's' };

test('consentGiven only takes a clear yes', () => {
  assert.strictEqual(rec.consentGiven('yes'), true);
  assert.strictEqual(rec.consentGiven(true), true);
  for (const v of [undefined, '', 'no', 'on', '1', 'false']) assert.strictEqual(rec.consentGiven(v), false);
});

test('saving needs Cloudinary and can be switched off', () => {
  assert.strictEqual(rec.savingEnabled({}), false);
  assert.strictEqual(rec.savingEnabled(env), true);
  assert.strictEqual(rec.savingEnabled({ ...env, SAVE_RECORDINGS: 'off' }), false);
  assert.strictEqual(rec.savingEnabled({ ...env, SAVE_RECORDINGS: 'OFF' }), false);
});

test('retentionDays defaults to 180 and stays within 1..3650', () => {
  assert.strictEqual(rec.retentionDays({}), 180);
  assert.strictEqual(rec.retentionDays({ RECORDING_RETENTION_DAYS: '90' }), 90);
  assert.strictEqual(rec.retentionDays({ RECORDING_RETENTION_DAYS: '0' }), 180);
  assert.strictEqual(rec.retentionDays({ RECORDING_RETENTION_DAYS: 'x' }), 180);
  assert.strictEqual(rec.retentionDays({ RECORDING_RETENTION_DAYS: '99999' }), 3650);
});

test('audioFormat reads the name first, then the MIME type', () => {
  assert.deepStrictEqual(rec.audioFormat({ originalname: 'spot2.webm' }), { ext: 'webm', mime: 'audio/webm' });
  assert.deepStrictEqual(rec.audioFormat({ originalname: 'spot1.m4a' }), { ext: 'm4a', mime: 'audio/mp4' });
  assert.deepStrictEqual(rec.audioFormat({ originalname: 'blob', mimetype: 'audio/ogg;codecs=opus' }), { ext: 'ogg', mime: 'audio/ogg' });
  assert.deepStrictEqual(rec.audioFormat({ originalname: 'x.exe', mimetype: 'text/html' }), { ext: 'bin', mime: 'application/octet-stream' });
});

test('recordingEntry keeps the exact bytes\' hash and size, and no link', () => {
  const buffer = Buffer.from('abc');
  const e = rec.recordingEntry(3, { originalname: 'spot3.webm', buffer }, 'sautiyaafya-recordings/x.webm', new Date('2026-12-15T00:00:00Z'));
  assert.deepStrictEqual(e, {
    spot: 3, store: 'cloudinary-private', public_id: 'sautiyaafya-recordings/x.webm', format: 'webm', mime: 'audio/webm',
    bytes: 3, sha256: 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad', saved_at: '2026-12-15T00:00:00.000Z',
  });
  assert.match(rec.newPublicId('webm'), /^sautiyaafya-recordings\/[0-9a-f-]{36}\.webm$/);
});

test('recordingEntry keeps what recorded the file when known', () => {
  const file = { originalname: 'spot1.webm', buffer: Buffer.from('abc') };
  const when = new Date('2026-12-16T00:00:00Z');
  assert.strictEqual(rec.recordingEntry(1, file, 'x', when, 'chestpiece').input, 'chestpiece');
  assert.strictEqual(rec.recordingEntry(1, file, 'x', when, 'phone').input, 'phone');
  assert.ok(!('input' in rec.recordingEntry(1, file, 'x', when, 'unknown')));
  assert.ok(!('input' in rec.recordingEntry(1, file, 'x', when)));
});

test('parseInputs reads one input per file and marks anything else unknown', () => {
  assert.deepStrictEqual(rec.parseInputs('["chestpiece","Phone"]', 2), ['chestpiece', 'phone']);
  assert.deepStrictEqual(rec.parseInputs('["usb","phone"]', 2), ['unknown', 'phone']);
  assert.deepStrictEqual(rec.parseInputs('["phone"]', 2), ['unknown', 'unknown']);
  assert.deepStrictEqual(rec.parseInputs('not json', 1), ['unknown']);
  assert.deepStrictEqual(rec.parseInputs(undefined, 1), ['unknown']);
  assert.deepStrictEqual(rec.parseInputs('{"0":"phone"}', 1), ['unknown']);
});

test('legacyAsset reads old Cloudinary links and refuses anything else', () => {
  assert.deepStrictEqual(rec.legacyAsset('https://res.cloudinary.com/demo/video/upload/v1700/sautiyaafya-audio/abc.webm'), {
    url: 'https://res.cloudinary.com/demo/video/upload/v1700/sautiyaafya-audio/abc.webm',
    public_id: 'sautiyaafya-audio/abc', resource_type: 'video', mime: 'audio/webm',
  });
  assert.strictEqual(rec.legacyAsset('https://res.cloudinary.com/demo/raw/upload/a/b.webm').public_id, 'a/b.webm');
  assert.strictEqual(rec.legacyAsset('http://res.cloudinary.com/demo/video/upload/a.webm'), null);
  assert.strictEqual(rec.legacyAsset('https://evil.example/demo/video/upload/a.webm'), null);
  assert.strictEqual(rec.legacyAsset('not a url'), null);
});

const row = {
  id: 7,
  name: 'Child',
  recording_url: null,
  biomarkers: {
    spots: [],
    recordings: [
      { spot: 1, store: 'cloudinary-private', public_id: 'sautiyaafya-recordings/a.webm', mime: 'audio/webm', saved_at: '2026-01-01T00:00:00Z' },
      { spot: 2, url: 'https://res.cloudinary.com/demo/video/upload/v1/sautiyaafya-audio/b.webm' },
      { spot: 3, saved: false, failed: true },
      { spot: 4, deleted_at: '2026-06-01T00:00:00Z' },
    ],
  },
};

test('publicRow hides every link and file id', () => {
  const out = rec.publicRow({ ...row, recording_url: 'https://res.cloudinary.com/demo/video/upload/x.webm' });
  assert.strictEqual('recording_url' in out, false);
  assert.deepStrictEqual(out.biomarkers.recordings, [
    { spot: 1, saved: true, mime: 'audio/webm' },
    { spot: 2, saved: true, legacy: true },
    { spot: 4, saved: false, deleted_at: '2026-06-01T00:00:00Z' },
  ]);
  assert.strictEqual(JSON.stringify(out).includes('cloudinary'), false);
  assert.strictEqual(JSON.stringify(out).includes('public_id'), false);
});

test('publicRow shows a lone old recording_url as spot 1, and parses string biomarkers', () => {
  const out = rec.publicRow({ id: 1, recording_url: 'https://res.cloudinary.com/d/video/upload/x.webm', biomarkers: '{"a":1}' });
  assert.deepStrictEqual(out.biomarkers, { a: 1, recordings: [{ spot: 1, saved: true, legacy: true }] });
});

test('findRecording and assetsOf find private and old files', () => {
  assert.strictEqual(rec.findRecording(row, 1).kind, 'private');
  assert.strictEqual(rec.findRecording(row, 2).kind, 'legacy');
  assert.strictEqual(rec.findRecording(row, 3), null);
  assert.strictEqual(rec.findRecording(row, 4), null);
  assert.strictEqual(rec.findRecording({ recording_url: 'https://res.cloudinary.com/d/video/upload/x.webm', biomarkers: {} }, 1).kind, 'legacy');
  assert.deepStrictEqual(rec.assetsOf(row), [
    { public_id: 'sautiyaafya-recordings/a.webm', resource_type: 'raw', type: 'authenticated' },
    { public_id: 'sautiyaafya-audio/b', resource_type: 'video', type: 'upload' },
  ]);
});

test('expireRecordings removes only private files past their days', () => {
  const now = new Date('2026-12-15T00:00:00Z');
  const { expired, recordings } = rec.expireRecordings(row.biomarkers, now, 180);
  assert.deepStrictEqual(expired, ['sautiyaafya-recordings/a.webm']);
  assert.deepStrictEqual(recordings[0], { spot: 1, deleted_at: now.toISOString(), deleted_because: 'kept 180 days' });
  assert.deepStrictEqual(recordings.slice(1), row.biomarkers.recordings.slice(1));
  assert.deepStrictEqual(rec.expireRecordings(row.biomarkers, now, 400).expired, []);
});
