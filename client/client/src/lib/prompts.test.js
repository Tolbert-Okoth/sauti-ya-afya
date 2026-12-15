import { test } from 'node:test';
import assert from 'node:assert/strict';
import { followUp, hasPrompts, parseDays, placePrompts, promptEvent, promptShown, promptText } from './prompts.js';

const p = { id: 'record_again_chest', version: 'prompts-1', text: 'Record again', text_sw: 'Rekodi tena', text_sw_status: 'draft', spots: [2, 1] };

test('prompt spots follow the chest positions, not the upload order', () => {
  assert.deepEqual(placePrompts([p], [1, 3])[0].spots, [1, 3]);
  assert.deepEqual(placePrompts([{ id: 'x' }], [1])[0], { id: 'x' });
  assert.deepEqual(placePrompts(undefined, [1]), []);
});

test('Kiswahili text is marked as a draft', () => {
  assert.deepEqual(promptText(p, 'sw'), { text: 'Rekodi tena', draft: true });
  assert.deepEqual(promptText(p, 'en'), { text: 'Record again', draft: false });
});

test('old engine results have no prompts', () => {
  assert.equal(hasPrompts({ prompts: [] }), false);
  assert.equal(promptShown({ prompts_version: 'prompts-1', prompts: [p] }, 'record_again_chest'), true);
  assert.equal(promptShown({ prompts_version: 'prompts-1', prompts: [p] }, 'stridor_listen'), false);
});

test('cough days follow-up appears at the cut-off', () => {
  const r = { prompt_followups: { cough_how_long: { id: 'cough_14_days', when_days_at_least: 14 } } };
  assert.equal(followUp(r, 'cough_how_long', 13), null);
  assert.equal(followUp(r, 'cough_how_long', 14).cough_days, 14);
  assert.equal(followUp(r, 'cough_how_long', null), null);
  assert.equal(followUp({}, 'cough_how_long', 30), null);
});

test('days are whole numbers up to a year', () => {
  assert.equal(parseDays('21'), 21);
  assert.equal(parseDays(' 7 '), 7);
  for (const bad of ['', '-2', '2.5', 'abc', '400']) assert.equal(parseDays(bad), null);
});

test('prompt events keep id, version, action and time only', () => {
  const now = new Date('2026-12-15T09:00:00Z');
  assert.deepEqual(promptEvent(p, 'dismissed', undefined, now),
    { id: 'record_again_chest', version: 'prompts-1', event: 'dismissed', at: '2026-12-15T09:00:00.000Z' });
  assert.equal(promptEvent(p, 'acted', 21, now).value, 21);
  assert.throws(() => promptEvent(p, 'clicked'));
});
