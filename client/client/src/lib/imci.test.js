import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  ageInMonths, shortAge, fastBreathingCutoff, isFastBreathing, isKenyanPhone, whatsappNumber,
  bandOf, headlineFromAssessment, spotState, spotStates, placeSpots, findings, spotsWith,
  symptomText, generalDangerSigns, queueSort, audioBreathingCheck,
} from './imci.js';

test('age in whole months', () => {
  const now = new Date('2026-12-13');
  assert.equal(ageInMonths('2025-08-14', now), 15);
  assert.equal(ageInMonths('2026-12-01', now), 0);
  assert.equal(ageInMonths('2027-01-01', now), null);
  assert.equal(ageInMonths('', now), null);
});

test('short age labels', () => {
  assert.equal(shortAge(9), '9 m');
  assert.equal(shortAge(16), '1 y 4 m');
  assert.equal(shortAge(36), '3 y');
  assert.equal(shortAge(null), '');
});

test('IMCI fast breathing cut-offs match the engine', () => {
  assert.equal(fastBreathingCutoff(1), 60);
  assert.equal(fastBreathingCutoff(6), 50);
  assert.equal(fastBreathingCutoff(16), 40);
  assert.equal(fastBreathingCutoff(70), 30);
  assert.equal(isFastBreathing(16, 40), true);
  assert.equal(isFastBreathing(16, 39), false);
  assert.equal(isFastBreathing(16, ''), null);
});

test('Kenyan phone numbers', () => {
  for (const ok of ['0712345678', '0712 345 678', '+254712345678', '254112345678', '0112345678']) {
    assert.ok(isKenyanPhone(ok), ok);
  }
  assert.ok(!isKenyanPhone('0812345678'));
  assert.ok(!isKenyanPhone('07123'));
  assert.equal(whatsappNumber('0712 345 678'), '254712345678');
});

test('bands follow IMCI colours, not just the risk word', () => {
  assert.equal(bandOf('High', 'Severe illness - refer urgently'), 'refer');
  assert.equal(bandOf('High', 'Possible stridor - confirm and refer urgently'), 'refer');
  assert.equal(bandOf('High', 'IMCI pneumonia signs with crackles'), 'review');
  assert.equal(bandOf('Medium', 'Crackles heard - clinician review'), 'review');
  assert.equal(bandOf('Low', 'No crackles or wheeze heard'), 'home');
  assert.equal(bandOf('High', 'Danger sign: refer urgently'), 'refer');
});

test('headline from the engine assessment', () => {
  assert.equal(headlineFromAssessment('Crackles heard with fever - clinician review'),
    'Crackles heard with fever. Clinician review.');
  assert.equal(headlineFromAssessment('Pneumonia Pattern'), 'Pneumonia.');
});

test('spot markers and positions', () => {
  assert.equal(spotState({ usable: false }), 'redo');
  assert.equal(spotState({ usable: true, sound_finding: 'crackles' }), 'cr');
  assert.equal(spotState({ usable: true, sound_finding: 'normal' }), 'clear');
  const bm = placeSpots({ spots: [
    { spot: 1, usable: true, sound_finding: 'normal' },
    { spot: 2, usable: true, sound_finding: 'crackles' },
  ] }, [1, 3]);
  assert.deepEqual(spotStates(bm), { 1: 'clear', 3: 'cr' });
  assert.equal(bm.spots[1].upload_order, 2);
  assert.deepEqual(spotsWith(bm, 'crackles'), [3]);
});

test('child findings', () => {
  const f = findings({ sound_finding: 'crackles and wheeze', stridor_flag: false, prob_stridor: 0.1 });
  assert.deepEqual(f, { crackles: true, wheeze: true, stridor: false, stridorChecked: true, analysed: true, weakCrackles: false });
  assert.equal(findings({ sound_finding: 'normal', prob_stridor: null }).stridorChecked, false);
});

test('symptom text uses phrases the engine parses', () => {
  assert.equal(symptomText('Kikohozi siku tatu', ['cough', 'fever'], ['convulsions']),
    'Kikohozi siku tatu, cough, fever, convulsions');
  assert.equal(generalDangerSigns(['indrawing']).length, 0);
  assert.equal(generalDangerSigns(['indrawing', 'blue']).length, 1);
});

test('queue order: refer, then review (High first), then home; oldest first', () => {
  const rows = [
    { id: 1, risk_level: 'Low', diagnosis: 'No crackles or wheeze heard', created_at: '2026-12-13T08:00:00Z' },
    { id: 2, risk_level: 'Medium', diagnosis: 'Crackles heard - clinician review', created_at: '2026-12-13T07:00:00Z' },
    { id: 3, risk_level: 'High', diagnosis: 'IMCI pneumonia signs', created_at: '2026-12-13T09:00:00Z' },
    { id: 4, risk_level: 'High', diagnosis: 'Severe illness - refer urgently', created_at: '2026-12-13T10:00:00Z' },
  ];
  assert.deepEqual(rows.sort(queueSort).map((r) => r.id), [4, 3, 2, 1]);
});

test('audio breathing rate is compared with the hand count at the IMCI cut-off (mirrors the engine)', () => {
  const a = (n, confidence = 'low') => ({ breaths_per_minute: n, confidence });
  assert.equal(audioBreathingCheck(a(48), 24, 32).kind, 'recountFast');
  assert.equal(audioBreathingCheck(a(30), 24, 44).kind, 'recountSlow');
  assert.equal(audioBreathingCheck(a(46), 24, 42).kind, 'agree');
  assert.equal(audioBreathingCheck(a(28), 24, 30).kind, 'agree');
  assert.equal(audioBreathingCheck(a(52), 24, null).kind, 'countNeeded');
  assert.equal(audioBreathingCheck(a(30), 24, null).kind, 'noCompare');
  assert.equal(audioBreathingCheck(a(55), 8, 45).kind, 'recountFast');      // cut-off 50 at 2-11 months
  assert.equal(audioBreathingCheck(a(70), 72, 20).kind, 'noCompare');       // 5 years and over
  assert.equal(audioBreathingCheck(a(40), null, 30).kind, 'noCompare');     // age unknown
  assert.equal(audioBreathingCheck({ breaths_per_minute: null, reason: 'too_short' }, 24, 30).kind, 'none');
  assert.equal(audioBreathingCheck(undefined, 24, 30).kind, 'none');
  assert.equal(audioBreathingCheck(a(40, 'medium'), 24, 30).rough, false);
  assert.equal(audioBreathingCheck(a(40), 24, 30).rough, true);
});

test('weak crackle call is shown only when crackles were called', () => {
  assert.equal(findings({ sound_finding: 'crackles', call_strength: { crackles: 'weak', wheeze: null } }).weakCrackles, true);
  assert.equal(findings({ sound_finding: 'crackles', call_strength: { crackles: 'clear', wheeze: null } }).weakCrackles, false);
  assert.equal(findings({ sound_finding: 'normal', call_strength: { crackles: 'weak' } }).weakCrackles, false);
  assert.equal(findings({ sound_finding: 'crackles' }).weakCrackles, false);   // older engine: no strength
});
