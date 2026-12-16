// Tests for the Dec 16 front-end/back-end fixes: problem codes, new signs, Kiswahili text, errors, access info.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  DANGER_SIGNS, assessmentKey, assessmentText, coughDaysOf, dangerKeyFromEngine, failedSpots, noteKeys, oxygenLow,
  parseSpo2, problemKey, referSigns, signsForAge, symptomText,
} from './imci.js';
import { validateChild } from './childForm.js';
import { EngineError, jobError } from './engineErrors.js';
import { accessInfoFrom, clearAccessCode, getAccessInfo, setAccessCode, setAccessInfo } from './access.js';
import { promptDetailKey, promptWhy } from './prompts.js';
import { en, sw } from './strings.js';

function memory() {
  const m = new Map();
  return { getItem: (k) => (m.has(k) ? m.get(k) : null), setItem: (k, v) => m.set(k, String(v)), removeItem: (k) => m.delete(k) };
}

test('every failed spot gets advice for its own problem', () => {
  const bm = { spots: [
    { spot: 3, usable: false, problem: 'loud' },
    { spot: 1, usable: true },
    { spot: 2, usable: false, problem: 'quiet' },
    { spot: 4, usable: false },
  ] };
  assert.deepEqual(failedSpots(bm), [
    { spot: 2, key: 'problem_quiet' }, { spot: 3, key: 'problem_loud' }, { spot: 4, key: 'problem_unreadable' },
  ]);
  assert.equal(problemKey('not_chest'), 'problem_not_chest');
  assert.equal(problemKey('made_up'), 'problem_unreadable');
});

test('every problem code and assessment has English and Kiswahili text', () => {
  for (const code of ['quiet', 'loud', 'noise', 'short', 'not_chest', 'unreadable']) {
    assert.ok(en[`problem_${code}`] && sw[`problem_${code}`], code);
  }
  for (const key of Object.keys(en).filter((k) => k.startsWith('assess_'))) {
    assert.ok(sw[key] && en[key.replace('assess_', 'expl_')] && sw[key.replace('assess_', 'expl_')], key);
  }
});

test('Kiswahili has every English key', () => {
  assert.deepEqual(Object.keys(en).filter((k) => !(k in sw)), []);
});

test('every engine assessment maps to a text key', () => {
  for (const a of [
    'Severe illness - refer urgently', 'Severe pneumonia signs - refer urgently',
    'Young infant: possible serious infection - refer urgently', 'Possible stridor - confirm and refer urgently',
    'Wheeze with fast breathing - bronchodilator trial, reassess', 'Wheeze with chest indrawing - bronchodilator trial, reassess',
    'IMCI pneumonia signs', 'IMCI pneumonia signs with crackles', 'Crackles heard - count breathing rate',
    'Crackles heard - clinician review', 'Crackles heard with fever - clinician review', 'Wheeze heard - IMCI wheeze pathway',
    'No crackles or wheeze heard',
  ]) assert.ok(assessmentKey(a), a);
  assert.equal(assessmentKey('IMCI pneumonia signs with crackles'), 'assess_pneumoniaCrackles');
  assert.equal(assessmentKey('something new'), null);
});

test('assessment text: English keeps the engine words, Kiswahili uses the draft', () => {
  const t = (k) => sw[k] ?? en[k] ?? k;
  const r = { preliminary_assessment: 'Severe pneumonia signs - refer urgently', explanation: 'Engine words.' };
  assert.deepEqual(assessmentText(r, 'en', t), { headline: 'Severe pneumonia signs. Refer urgently.', explanation: 'Engine words.' });
  assert.equal(assessmentText(r, 'sw', t).headline, sw.assess_severePneumonia);
  assert.equal(assessmentText({ diagnosis: 'New rule - refer urgently' }, 'sw', t).headline, 'New rule. Refer urgently.');
});

test('engine notes become text keys', () => {
  assert.deepEqual(noteKeys([
    'Only one usable chest spot: record at least 2 spots for a reliable result.',
    "Spot(s) [2] could not be analysed; see each spot's message.",
    'Other note.',
  ]), [{ key: 'noteOneSpot' }, { key: 'noteSpotsUnusable' }, { text: 'Other note.' }]);
});

test('young-infant signs show only under 2 months; grunting at every age', () => {
  const keys = (m) => signsForAge(m).map((d) => d.key);
  assert.ok(keys(1).includes('feeding') && keys(1).includes('grunting'));
  assert.ok(!keys(2).includes('feeding') && keys(24).includes('grunting'));
  assert.ok(!keys(null).includes('temperature'));
});

test('refer signs: general, grunting and (under 2 months) young-infant signs; indrawing alone does not refer', () => {
  assert.deepEqual(referSigns(['grunting'], 24).map((d) => d.key), ['grunting']);
  assert.deepEqual(referSigns(['feeding'], 1).map((d) => d.key), ['feeding']);
  assert.deepEqual(referSigns(['feeding'], 6), []);
  assert.deepEqual(referSigns(['indrawing'], 24), []);
});

test('the sign phrases match the engine parser and are sent only for the right age', () => {
  assert.equal(DANGER_SIGNS.find((d) => d.key === 'grunting').phrase, 'grunting');
  assert.equal(symptomText('', [], ['feeding', 'grunting'], 1), 'grunting, not feeding well');
  assert.equal(symptomText('', [], ['feeding', 'grunting'], 12), 'grunting');
  assert.equal(dangerKeyFromEngine('low_oxygen'), 'lowOxygen');
  assert.equal(dangerKeyFromEngine('not_feeding_well'), 'feeding');
});

test('SpO2 reading: 50-100 or nothing, low below 90', () => {
  assert.equal(parseSpo2('88'), 88);
  assert.equal(parseSpo2(''), null);
  assert.equal(parseSpo2('120'), null);
  assert.equal(parseSpo2('9'), null);
  assert.equal(oxygenLow(89), true);
  assert.equal(oxygenLow(90), false);
  assert.equal(oxygenLow(null), null);
});

test('child form: phone optional but checked, age up to 18 years, cough days up to 365', () => {
  const now = new Date('2026-12-16T12:00:00Z');
  const base = { name: 'Amani', dob: '2024-01-10', phone: '', county: 'Nairobi', chips: [], coughDays: '' };
  assert.deepEqual(validateChild(base, now), {});
  assert.equal(validateChild({ ...base, phone: '12345' }, now).phone, 'errPhone');
  assert.equal(validateChild({ ...base, dob: '2005-01-01' }, now).dob, 'errDobOld');
  assert.equal(validateChild({ ...base, chips: ['cough'], coughDays: '400' }, now).coughDays, 'errCoughDays');
  assert.deepEqual(validateChild({ ...base, chips: ['cough'], coughDays: '21' }, now), {});
});

test('a failed engine job carries its reason, problem and retake', () => {
  const e = jobError({ status: 'failed', error: 'Too loud', reason: 'unusable', retake: true, problem: 'loud' });
  assert.ok(e instanceof EngineError);
  assert.deepEqual([e.kind, e.problem, e.retake], ['unusable', 'loud', true]);
  assert.equal(jobError({ status: 'failed', reason: 'not_chest', retake: true }).problem, 'not_chest');
  assert.equal(jobError({ status: 'failed', error: 'boom' }).kind, 'other');
});

test('the server answer on saving recordings is kept on the phone and forgotten with the code', () => {
  const s = memory();
  assert.deepEqual(getAccessInfo(s), { saving: false, days: null });
  setAccessCode('clinic-code-one', s);
  setAccessInfo({ ok: true, saving_recordings: true, retention_days: 180 }, s);
  assert.deepEqual(getAccessInfo(s), { saving: true, days: 180 });
  clearAccessCode(s);
  assert.deepEqual(getAccessInfo(s), { saving: false, days: null });
  assert.deepEqual(accessInfoFrom({ saving_recordings: 'yes' }), { saving: false, days: null });
});

test('prompt reason in Kiswahili and cough detail from its problem code', () => {
  const p = { id: 'record_cough_again', why: 'Why.', why_sw: 'Kwa nini.', detail: 'English detail', problem: 'short_or_quiet' };
  assert.equal(promptWhy(p, 'sw'), 'Kwa nini.');
  assert.equal(promptWhy(p, 'en'), 'Why.');
  assert.deepEqual(promptDetailKey(p, 'sw'), { key: 'coughProblem_short_or_quiet' });
  assert.deepEqual(promptDetailKey({ detail: 'Free text' }, 'en'), { text: 'Free text' });
  assert.equal(promptDetailKey({ detail: 'Free text' }, 'sw'), null);
});

test('cough days come from the entry, else the last answered prompt', () => {
  assert.equal(coughDaysOf({ cough_days: 5 }), 5);
  assert.equal(coughDaysOf({ prompt_log: [{ id: 'cough_how_long', event: 'acted', value: 3 }, { event: 'acted', value: 16 }] }), 16);
  assert.equal(coughDaysOf({}), null);
});
