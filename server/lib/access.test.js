const test = require('node:test');
const assert = require('node:assert');
const { parseAccessKeys, accessKeyMatches, requireAccessKey } = require('./access');

test('parseAccessKeys keeps only codes of 12+ characters', () => {
  assert.deepStrictEqual(parseAccessKeys(' clinic-code-one , short, clinic-code-two '), ['clinic-code-one', 'clinic-code-two']);
  assert.deepStrictEqual(parseAccessKeys(undefined), []);
  assert.deepStrictEqual(parseAccessKeys(''), []);
});

test('accessKeyMatches needs an exact match of one configured code', () => {
  const keys = ['clinic-code-one', 'clinic-code-two'];
  assert.strictEqual(accessKeyMatches('clinic-code-two', keys), true);
  assert.strictEqual(accessKeyMatches('clinic-code-tw', keys), false);
  assert.strictEqual(accessKeyMatches('clinic-code-two ', keys), false);
  assert.strictEqual(accessKeyMatches(undefined, keys), false);
  assert.strictEqual(accessKeyMatches('clinic-code-one', []), false);
});

function run(headers, env) {
  const saved = process.env.ACCESS_KEYS;
  if (env === undefined) delete process.env.ACCESS_KEYS; else process.env.ACCESS_KEYS = env;
  const out = { status: 200, body: null, next: false };
  const res = { status(c) { out.status = c; return this; }, json(b) { out.body = b; return this; } };
  requireAccessKey({ get: (h) => headers[h] }, res, () => { out.next = true; });
  if (saved === undefined) delete process.env.ACCESS_KEYS; else process.env.ACCESS_KEYS = saved;
  return out;
}

test('requireAccessKey fails closed when no code is set', () => {
  const r = run({ 'X-Access-Key': 'anything-long-enough' }, undefined);
  assert.strictEqual(r.status, 503);
  assert.strictEqual(r.next, false);
  assert.strictEqual(run({ 'X-Access-Key': 'abc' }, 'short').status, 503);
});

test('requireAccessKey answers 401 to a wrong or missing code and passes a right one', () => {
  assert.strictEqual(run({}, 'clinic-code-one').status, 401);
  assert.strictEqual(run({ 'X-Access-Key': 'clinic-code-two' }, 'clinic-code-one').status, 401);
  assert.strictEqual(run({ 'X-Access-Key': 'clinic-code-one' }, 'clinic-code-one').next, true);
});
