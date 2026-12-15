// Pure helpers shared by the phone and clinic screens. No browser or React imports,
// so `npm test` (node --test) can check them directly.

export const SPOT_COUNT = 4;
export const RECORD_SECONDS = 15;
export const MIN_RECORD_SECONDS = 5;
export const BREATH_COUNT_SECONDS = 60;

// IMCI signs the health worker looks for. `phrase` is what the engine's symptom parser
// recognises (ai-engine/analyzer.py DANGER_SIGN_PATTERNS); `general` marks the IMCI
// general danger signs that mean urgent referral on their own. Chest indrawing is a
// pneumonia sign, not a general danger sign.
export const DANGER_SIGNS = [
  { key: 'drink', phrase: 'unable to drink or breastfeed', engine: 'unable_to_drink_or_breastfeed', general: true },
  { key: 'vomit', phrase: 'vomits everything', engine: 'vomits_everything', general: true },
  { key: 'convulsions', phrase: 'convulsions', engine: 'convulsions', general: true },
  { key: 'lethargic', phrase: 'lethargic', engine: 'lethargic_or_unconscious', general: true },
  { key: 'indrawing', phrase: 'chest indrawing', engine: 'chest_indrawing', general: false },
  { key: 'stridor', phrase: 'stridor', engine: 'stridor', general: true },
  { key: 'blue', phrase: 'blue lips', engine: 'cyanosis', general: true },
];

// Engine danger-sign name -> our key, for showing saved records.
export function dangerKeyFromEngine(name) {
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

// Symptom text the engine reads: typed notes, caregiver chips and ticked danger signs.
export function symptomText(notes, chipKeys, dangerKeys) {
  const chips = CAREGIVER_CHIPS.filter((c) => chipKeys.includes(c.key)).map((c) => c.phrase);
  const signs = DANGER_SIGNS.filter((d) => dangerKeys.includes(d.key)).map((d) => d.phrase);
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
