const test = require('node:test');
const assert = require('node:assert');
const { parseSpots, adminKeyMatches, requireAdminKey, cleanPromptEvents, cleanSavedPromptLog, MAX_PROMPT_LOG } = require('./guards');

test('parseSpots keeps valid positions in upload order', () => {
  assert.deepStrictEqual(parseSpots('[1,3,4]', 3), [1, 3, 4]);
  assert.deepStrictEqual(parseSpots([2], 1), [2]);
});

test('parseSpots falls back to 1..n on bad input', () => {
  assert.deepStrictEqual(parseSpots('nonsense', 2), [1, 2]);
  assert.deepStrictEqual(parseSpots('[1,1]', 2), [1, 2]);
  assert.deepStrictEqual(parseSpots('[0,5]', 2), [1, 2]);
  assert.deepStrictEqual(parseSpots('[1,2]', 3), [1, 2, 3]);
  assert.deepStrictEqual(parseSpots(undefined, 0), []);
});

test('adminKeyMatches needs a long key that matches exactly', () => {
  const key = 'a-long-admin-key-123';
  assert.strictEqual(adminKeyMatches(key, key), true);
  assert.strictEqual(adminKeyMatches('wrong', key), false);
  assert.strictEqual(adminKeyMatches(undefined, key), false);
  assert.strictEqual(adminKeyMatches('short', 'short'), false);
  assert.strictEqual(adminKeyMatches('', ''), false);
});

function fakeRes() {
  return { code: 200, status(c) { this.code = c; return this; }, send() { return this; } };
}

test('requireAdminKey answers 404 with no key set and 403 with a wrong key', () => {
  const saved = process.env.ADMIN_KEY;
  let called = false;
  const next = () => { called = true; };
  delete process.env.ADMIN_KEY;
  let res = fakeRes();
  requireAdminKey({ get: () => 'anything-at-all-here' }, res, next);
  assert.strictEqual(res.code, 404);
  process.env.ADMIN_KEY = 'a-long-admin-key-123';
  res = fakeRes();
  requireAdminKey({ get: () => 'nope' }, res, next);
  assert.strictEqual(res.code, 403);
  assert.strictEqual(called, false);
  requireAdminKey({ get: () => 'a-long-admin-key-123' }, fakeRes(), next);
  assert.strictEqual(called, true);
  if (saved === undefined) delete process.env.ADMIN_KEY; else process.env.ADMIN_KEY = saved;
});

test('cleanPromptEvents keeps only known prompts, actions and fields', () => {
  const at = '2026-12-15T09:00:00.000Z';
  const ok = cleanPromptEvents({ events: [
    { id: 'cough_how_long', version: 'prompts-1', event: 'acted', at, value: 21, note: 'dropped' },
    { id: 'stridor_listen', version: 'prompts-1', event: 'shown', at },
  ] });
  assert.deepStrictEqual(ok, [
    { id: 'cough_how_long', version: 'prompts-1', event: 'acted', at, value: 21 },
    { id: 'stridor_listen', version: 'prompts-1', event: 'shown', at },
  ]);
  const bad = [
    undefined, {}, { events: [] }, { events: 'x' },
    { events: [{ id: 'unknown', version: 'prompts-1', event: 'shown', at }] },
    { events: [{ id: 'stridor_listen', version: 'prompts-1', event: 'clicked', at }] },
    { events: [{ id: 'stridor_listen', version: 'PROMPTS 1!', event: 'shown', at }] },
    { events: [{ id: 'stridor_listen', version: 'prompts-1', event: 'shown', at: 'yesterday' }] },
    { events: [{ id: 'cough_how_long', version: 'prompts-1', event: 'acted', at, value: 2.5 }] },
    { events: [{ id: 'cough_how_long', version: 'prompts-1', event: 'acted', at, value: 999 }] },
    { events: Array(31).fill({ id: 'stridor_listen', version: 'prompts-1', event: 'shown', at }) },
  ];
  for (const b of bad) assert.strictEqual(cleanPromptEvents(b), null);
});


test('cleanSavedPromptLog keeps only clean events from the first save', () => {
  const good = { id: 'cough_how_long', version: '1', event: 'acted', at: '2026-12-16T10:00:00Z', value: 21 };
  const bad = { id: 'cough_how_long', version: '1', event: 'acted', at: '2026-12-16T10:00:00Z', note: 'free text', value: 'three weeks' };
  const unknown = { id: 'made_up', version: '1', event: 'shown', at: '2026-12-16T10:00:00Z' };
  assert.deepStrictEqual(cleanSavedPromptLog([good, bad, unknown, 'x']),
    [{ id: 'cough_how_long', version: '1', event: 'acted', at: '2026-12-16T10:00:00.000Z', value: 21 }]);
  assert.deepStrictEqual(cleanSavedPromptLog('not a list'), []);
  assert.strictEqual(cleanSavedPromptLog(Array(MAX_PROMPT_LOG + 5).fill(good)).length, MAX_PROMPT_LOG);
});
