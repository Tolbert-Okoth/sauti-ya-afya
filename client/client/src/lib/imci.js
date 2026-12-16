// Pure helpers shared by the phone and clinic screens. No browser or React imports,
// so `npm test` (node --test) can check them directly.

export const SPOT_COUNT = 4;
export const RECORD_SECONDS = 15;
export const MIN_RECORD_SECONDS = 5;
export const BREATH_COUNT_SECONDS = 60;

// Signs the health worker looks for. `phrase` is what the engine's symptom parser recognises
// (ai-engine/analyzer.py DANGER_SIGN_PATTERNS). `general`: an IMCI general danger sign, urgent referral on its own.
// `severe`: a severe pneumonia sign in the Kenya Basic Paediatric Protocols 2022 (grunting), also urgent referral.
// `infant`: a WHO IMCI young-infant sign of very severe disease, asked and counted only under 2 months.
// Chest indrawing is a pneumonia sign, not a referral sign on its own.
export const DANGER_SIGNS = [
  { key: 'drink', phrase: 'unable to drink or breastfeed', engine: 'unable_to_drink_or_breastfeed', general: true },
  { key: 'vomit', phrase: 'vomits everything', engine: 'vomits_everything', general: true },
  { key: 'convulsions', phrase: 'convulsions', engine: 'convulsions', general: true },
  { key: 'lethargic', phrase: 'lethargic', engine: 'lethargic_or_unconscious', general: true },
  { key: 'indrawing', phrase: 'chest indrawing', engine: 'chest_indrawing', general: false },
  { key: 'stridor', phrase: 'stridor', engine: 'stridor', general: true },
  { key: 'blue', phrase: 'blue lips', engine: 'cyanosis', general: true },
  { key: 'grunting', phrase: 'grunting', engine: 'grunting', general: false, severe: true },
  { key: 'feeding', phrase: 'not feeding well', engine: 'not_feeding_well', general: false, infant: true },
  { key: 'moves', phrase: 'moves only when stimulated', engine: 'moves_only_when_stimulated', general: false, infant: true },
  { key: 'temperature', phrase: 'abnormal temperature', engine: 'abnormal_temperature', general: false, infant: true },
];

// Under this age the young-infant signs apply (WHO IMCI 2014; mirrors ai-engine/imci.py YOUNG_INFANT_MONTHS).
export const YOUNG_INFANT_MONTHS = 2;
// Oxygen saturation below this is a severe pneumonia sign (Kenya Basic Paediatric Protocols 2022).
export const SPO2_REFER_BELOW = 90;
// Oldest child the engine takes (age_months 0-216).
export const MAX_AGE_MONTHS = 216;
export const MAX_COUGH_DAYS = 365;

export function isYoungInfant(months) {
  return months !== null && months !== undefined && months < YOUNG_INFANT_MONTHS;
}

// The signs to show for this age: young-infant signs only under 2 months (unknown age: not shown).
export function signsForAge(months) {
  return DANGER_SIGNS.filter((d) => !d.infant || isYoungInfant(months));
}

// A pulse oximeter reading typed by the health worker: a whole number 50-100, or null.
export function parseSpo2(text) {
  const s = String(text ?? '').trim();
  if (!/^\d{2,3}$/.test(s)) return null;
  const n = Number(s);
  return n >= 50 && n <= 100 ? n : null;
}

export function oxygenLow(spo2) {
  return spo2 === null || spo2 === undefined ? null : spo2 < SPO2_REFER_BELOW;
}

// Ticked signs (for this age) that mean urgent referral before recording: general danger signs, grunting,
// young-infant signs under 2 months. A low oxygen reading counts too; it is shown as its own line.
export function referSigns(dangerKeys, months) {
  return signsForAge(months).filter((d) => (d.general || d.severe || d.infant) && dangerKeys.includes(d.key));
}

// Engine danger-sign name -> our key, for showing saved records. 'low_oxygen' comes from the SpO2 reading.
export function dangerKeyFromEngine(name) {
  if (name === 'low_oxygen') return 'lowOxygen';
  return DANGER_SIGNS.find((d) => d.engine === name)?.key || null;
}

// Where a finding was heard, as a label key and spot numbers: both upper spots read as one place.
export function placeKey(spots) {
  const set = [...new Set(spots)].sort().join(',');
  if (set === '1,2,3,4') return { key: 'placeAll' };
  if (set === '1,2') return { key: 'placeUpperBoth' };
  if (set === '3,4') return { key: 'placeLowerBoth' };
  if (set === '1,3') return { key: 'placeLeft' };
  if (set === '2,4') return { key: 'placeRight' };
  return { spots: [...new Set(spots)].sort() };
}

// What the caregiver says: quick chips whose phrases the engine also recognises.
export const CAREGIVER_CHIPS = [
  { key: 'cough', phrase: 'cough' },
  { key: 'fever', phrase: 'fever' },
  { key: 'hardBreathing', phrase: 'difficult breathing' },
  { key: 'wheezing', phrase: 'wheezing' },
];

export function ageInMonths(dob, now = new Date()) {
  if (!dob) return null;
  const birth = new Date(dob);
  if (Number.isNaN(birth.getTime()) || birth > now) return null;
  const months = (now.getFullYear() - birth.getFullYear()) * 12 + (now.getMonth() - birth.getMonth())
    - (now.getDate() < birth.getDate() ? 1 : 0);
  return Math.max(0, months);
}

// "1 y 4 m", "9 m", "3 y". Used in lists and headers.
export function shortAge(months) {
  if (months === null || months === undefined || Number.isNaN(Number(months))) return '';
  const m = Math.floor(Number(months));
  if (m < 12) return `${m} m`;
  const y = Math.floor(m / 12);
  const r = m % 12;
  return r ? `${y} y ${r} m` : `${y} y`;
}

// Breaths a minute at or above which breathing is fast (IMCI; mirrors ai-engine/imci.py).
export function fastBreathingCutoff(months) {
  if (months === null || months === undefined) return null;
  if (months < 2) return 60;
  if (months < 12) return 50;
  if (months < 60) return 40;
  return 30;
}

export function isFastBreathing(months, bpm) {
  const cutoff = fastBreathingCutoff(months);
  if (cutoff === null || bpm === null || bpm === undefined || bpm === '') return null;
  return Number(bpm) >= cutoff;
}

// The engine's breathing rate from the recordings (biomarkers.audio_breathing) next to the health worker's
// own count. It is a cross-check only: IMCI uses the hand count. Mirrors ai-engine/breathing.py assess().
// kind: 'none' (no rate), 'noCompare' (no IMCI cut-off, or no count and audio not fast), 'agree',
// 'recountFast' / 'recountSlow' (the two fall on different sides of the cut-off), 'countNeeded' (no count, audio fast).
export function audioBreathingCheck(audio, months, bpm) {
  const n = audio?.breaths_per_minute;
  if (n === null || n === undefined) return { rate: null, rough: true, kind: 'none' };
  const rate = Number(n);
  const rough = audio.confidence !== 'medium';
  const cutoff = fastBreathingCutoff(months);
  if (cutoff === null || months >= 60) return { rate, rough, kind: 'noCompare' };
  const audioFast = rate >= cutoff;
  if (bpm === null || bpm === undefined || bpm === '') {
    return { rate, rough, kind: audioFast ? 'countNeeded' : 'noCompare' };
  }
  if (audioFast === Number(bpm) >= cutoff) return { rate, rough, kind: 'agree' };
  return { rate, rough, kind: audioFast ? 'recountFast' : 'recountSlow' };
}

export const RECOUNT_KINDS = ['recountFast', 'recountSlow', 'countNeeded'];

// Kenyan mobile numbers: 07xx xxx xxx, 01xx xxx xxx, +2547..., 2547...
const KE_PHONE = /^(?:\+?254|0)?([17]\d{8})$/;

export function isKenyanPhone(value) {
  return KE_PHONE.test(String(value || '').replace(/[\s-]/g, ''));
}

// 2547xxxxxxxx for WhatsApp links, or null.
export function whatsappNumber(value) {
  const m = String(value || '').replace(/[\s-]/g, '').match(KE_PHONE);
  return m ? `254${m[1]}` : null;
}

// Three IMCI colour bands. The engine's risk_level_output has High/Medium/Low, but High also
// covers IMCI pneumonia (a yellow, treat-and-review classification), so urgent referral is read
// from the assessment text and High without "refer urgently" stays in the review band.
export function bandOf(riskLevel, assessment) {
  const a = String(assessment || '').toLowerCase();
  if (a.includes('refer urgently') || a.includes('danger sign')) return 'refer';
  if (riskLevel === 'Low') return 'home';
  return 'review';
}

export const BAND_ORDER = { refer: 0, review: 1, home: 2 };

// "Crackles heard with fever - clinician review" -> "Crackles heard with fever. Clinician review."
export function headlineFromAssessment(assessment) {
  const parts = String(assessment || '').replace(/\s+Pattern$/, '').split(/\s+-\s+/).map((p) => p.trim()).filter(Boolean);
  if (!parts.length) return '';
  return parts.map((p) => p.charAt(0).toUpperCase() + p.slice(1)).join('. ') + '.';
}

// Marker on the chest figure for one spot of an engine result.
export function spotState(spot) {
  if (!spot) return 'none';
  if (spot.usable === false) return 'redo';
  switch (spot.sound_finding) {
    case 'crackles and wheeze': return 'crwh';
    case 'crackles': return 'cr';
    case 'wheeze': return 'wh';
    default: return 'clear';
  }
}

// Spot number (1-4) -> marker state, from biomarkers.spots. Each spot's `spot` field holds its
// place on the back (the new client rewrites the engine's upload order to positions).
export function spotStates(biomarkers) {
  const states = {};
  for (const s of biomarkers?.spots || []) {
    if (s && s.spot >= 1 && s.spot <= SPOT_COUNT) states[s.spot] = spotState(s);
  }
  return states;
}

// The engine numbers spots in upload order (1..n). Rewrite them to their place on the back.
export function placeSpots(biomarkers, positions) {
  if (!biomarkers || !Array.isArray(biomarkers.spots)) return biomarkers;
  return {
    ...biomarkers,
    spots: biomarkers.spots.map((s, i) => ({ ...s, upload_order: s.spot, spot: positions[i] ?? s.spot })),
  };
}

// Child-level findings for the result lists.
export function findings(biomarkers) {
  const sf = biomarkers?.sound_finding || '';
  return {
    crackles: sf.includes('crackles'),
    wheeze: sf.includes('wheeze'),
    stridor: Boolean(biomarkers?.stridor_flag),
    stridorChecked: biomarkers?.prob_stridor !== null && biomarkers?.prob_stridor !== undefined,
    // "weak" when the engine called crackles just above its threshold (often a false alarm); display only.
    weakCrackles: sf.includes('crackles') && biomarkers?.call_strength?.crackles === 'weak',
    analysed: Boolean(sf),
  };
}

// Where on the back each finding was heard, as spot numbers.
export function spotsWith(biomarkers, finding) {
  return (biomarkers?.spots || [])
    .filter((s) => s.usable !== false && String(s.sound_finding || '').includes(finding))
    .map((s) => s.spot)
    .sort();
}

// Symptom text the engine reads: typed notes, caregiver chips and ticked danger signs (for this age).
export function symptomText(notes, chipKeys, dangerKeys, months = null) {
  const chips = CAREGIVER_CHIPS.filter((c) => chipKeys.includes(c.key)).map((c) => c.phrase);
  const signs = signsForAge(months).filter((d) => dangerKeys.includes(d.key)).map((d) => d.phrase);
  return [String(notes || '').trim(), ...chips, ...signs].filter(Boolean).join(', ');
}

export function generalDangerSigns(dangerKeys) {
  return DANGER_SIGNS.filter((d) => d.general && dangerKeys.includes(d.key));
}

// Sort for the clinic queue: most urgent band first, High before Medium inside a band, then oldest first.
export function queueSort(a, b) {
  const ba = BAND_ORDER[bandOf(a.risk_level, a.diagnosis)];
  const bb = BAND_ORDER[bandOf(b.risk_level, b.diagnosis)];
  if (ba !== bb) return ba - bb;
  const ra = a.risk_level === 'High' ? 0 : 1;
  const rb = b.risk_level === 'High' ? 0 : 1;
  if (ra !== rb) return ra - rb;
  return new Date(a.created_at) - new Date(b.created_at);
}

// Record from the server -> age in months. New records keep age_months in biomarkers; older ones
// only have a date of birth.
export function recordAgeMonths(record, now = new Date()) {
  const bm = record?.biomarkers || {};
  if (bm.age_months !== null && bm.age_months !== undefined) return Number(bm.age_months);
  return ageInMonths(record?.dob, now);
}

export function parseBiomarkers(value) {
  if (!value) return {};
  if (typeof value === 'object') return value;
  try { return JSON.parse(value); } catch { return {}; }
}

// Why a chest spot (or the whole visit) could not be used, as a fixed code from the engine
// (ai-engine/analyzer.py RecordingUnusable.problem) -> screen text key. Unknown codes read as unreadable.
export const SPOT_PROBLEMS = ['quiet', 'loud', 'noise', 'short', 'not_chest', 'unreadable'];

export function problemKey(problem) {
  return `problem_${SPOT_PROBLEMS.includes(problem) ? problem : 'unreadable'}`;
}

// Failed spots, by place on the back, each with its advice key.
export function failedSpots(biomarkers) {
  return (biomarkers?.spots || [])
    .filter((s) => s && s.usable === false)
    .map((s) => ({ spot: s.spot, key: problemKey(s.problem) }))
    .sort((a, b) => a.spot - b.spot);
}

// The engine's assessment (always English, the clinic band reads it) -> a screen text key.
const ASSESSMENTS = [
  [/^severe illness - refer urgently$/, 'assess_severe'],
  [/^danger sign - refer urgently$/, 'assess_severe'],
  [/^severe pneumonia signs - refer urgently$/, 'assess_severePneumonia'],
  [/^young infant: possible serious infection - refer urgently$/, 'assess_youngInfant'],
  [/^possible stridor - confirm and refer urgently$/, 'assess_stridor'],
  [/^wheeze with fast breathing - bronchodilator trial, reassess$/, 'assess_wheezeFast'],
  [/^wheeze with chest indrawing - bronchodilator trial, reassess$/, 'assess_wheezeIndrawing'],
  [/^imci pneumonia signs with crackles$/, 'assess_pneumoniaCrackles'],
  [/^imci pneumonia signs$/, 'assess_pneumonia'],
  [/^crackles heard - count breathing rate$/, 'assess_cracklesCount'],
  [/^crackles heard with fever - clinician review$/, 'assess_cracklesFever'],
  [/^crackles heard - clinician review$/, 'assess_cracklesReview'],
  [/^wheeze heard - imci wheeze pathway$/, 'assess_wheeze'],
  [/^no crackles or wheeze heard$/, 'assess_clear'],
];

export function assessmentKey(assessment) {
  const a = String(assessment || '').trim().toLowerCase();
  return ASSESSMENTS.find(([re]) => re.test(a))?.[1] || null;
}

// Headline and explanation in the screen language. English keeps the engine's own words; Kiswahili uses the
// matching draft text, and the engine's English words when an assessment is not in the list.
export function assessmentText(result, lang, t) {
  const assessment = result?.preliminary_assessment || result?.diagnosis || '';
  const key = assessmentKey(assessment);
  if (lang === 'en' || !key) {
    return { headline: headlineFromAssessment(assessment), explanation: result?.explanation || '' };
  }
  return { headline: t(key), explanation: t(key.replace('assess_', 'expl_')) };
}

// The engine's child-level notes -> screen text keys (they are English sentences); others are dropped
// outside English, since the details are shown elsewhere on the screen.
export function noteKeys(notes) {
  return (notes || []).map((n) => {
    if (/^Only one usable chest spot/.test(n)) return { key: 'noteOneSpot' };
    if (/^Spot\(s\) .* could not be analysed/.test(n)) return { key: 'noteSpotsUnusable' };
    if (/^IMCI danger sign reported/.test(n)) return { key: 'noteDanger' };
    return { text: n };
  });
}

// Days of cough for a saved record: entered before the recording (biomarkers.cough_days), else the last
// answer to the "how many days" prompt in the prompt log.
export function coughDaysOf(biomarkers) {
  const d = biomarkers?.cough_days;
  if (Number.isInteger(d)) return d;
  const answers = (biomarkers?.prompt_log || []).filter((e) => e && e.event === 'acted' && Number.isInteger(e.value));
  return answers.length ? answers[answers.length - 1].value : null;
}

// Cough recording in the air, 25-50 cm from the child's mouth (ai-engine/cough.py analyses 20-60 s).
export const COUGH_MAX_SECONDS = 60;
export const COUGH_MIN_SECONDS = 20;
