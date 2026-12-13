const test = require('node:test');
const assert = require('node:assert');
const { parseSpots, adminKeyMatches, requireAdminKey, isAnonymous } = require('./guards');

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

test('isAnonymous', () => {
  assert.strictEqual(isAnonymous({ firebase: { sign_in_provider: 'anonymous' } }), true);
  assert.strictEqual(isAnonymous({ email: 'a@b.c', firebase: { sign_in_provider: 'password' } }), false);
  assert.strictEqual(isAnonymous(null), true);
});
