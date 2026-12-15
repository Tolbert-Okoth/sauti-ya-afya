import test from 'node:test';
import assert from 'node:assert';
import { cleanCode, looksLikeCode, getAccessCode, setAccessCode, clearAccessCode, hasAccessCode } from './access.js';

function memory() {
  const m = new Map();
  return { getItem: (k) => (m.has(k) ? m.get(k) : null), setItem: (k, v) => m.set(k, String(v)), removeItem: (k) => m.delete(k) };
}

test('codes are trimmed and need 12 characters', () => {
  assert.strictEqual(cleanCode('  clinic-code-one \n'), 'clinic-code-one');
  assert.strictEqual(looksLikeCode('short'), false);
  assert.strictEqual(looksLikeCode(' clinic-code-one '), true);
  assert.strictEqual(cleanCode(undefined), '');
});

test('the phone keeps, returns and forgets the code', () => {
  const s = memory();
  assert.strictEqual(hasAccessCode(s), false);
  setAccessCode(' clinic-code-one ', s);
  assert.strictEqual(getAccessCode(s), 'clinic-code-one');
  assert.strictEqual(hasAccessCode(s), true);
  clearAccessCode(s);
  assert.strictEqual(getAccessCode(s), '');
});

test('no storage means no code', () => {
  assert.strictEqual(getAccessCode(null), '');
  assert.strictEqual(hasAccessCode({ getItem: () => { throw new Error('blocked'); } }), false);
});
