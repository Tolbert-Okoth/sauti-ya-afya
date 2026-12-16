// Which microphone a chest recording comes from, and how the browser was asked to record it.
//
// The prototype records with a stethoscope chestpiece fitted with a small microphone, plugged into the phone
// (USB-C or headphone jack): that is the main input. The phone's own microphone pressed on the chest is the
// fallback. Each recording carries the input and the settings the browser actually applied, so results can be
// split by device later, and the engine gives the phone microphone its own not-a-chest setting.

export const INPUTS = ['chestpiece', 'phone'];
export const DEFAULT_INPUT = 'chestpiece';

const INPUT_KEY = 'sauti.input';
const DEVICE_KEY = 'sauti.inputDevice';

export function normalizeInput(value) {
  return INPUTS.includes(value) ? value : null;
}

function store() {
  try { return typeof localStorage === 'undefined' ? null : localStorage; } catch { return null; }
}

// The clinic's choice is kept on the phone: the same phone usually keeps the same setup.
export function loadInputChoice() {
  const s = store();
  return {
    input: normalizeInput(s?.getItem(INPUT_KEY)) || DEFAULT_INPUT,
    deviceId: s?.getItem(DEVICE_KEY) || '',
  };
}

export function saveInputChoice({ input, deviceId }) {
  const s = store();
  if (!s) return;
  try {
    if (normalizeInput(input)) s.setItem(INPUT_KEY, input);
    if (deviceId) s.setItem(DEVICE_KEY, deviceId);
    else s.removeItem(DEVICE_KEY);
  } catch { /* private mode: the choice lasts for this visit only */ }
}

// A coarse kind from the browser's device name. The name itself is never saved (it can carry a person's name,
// like "Amina's earbuds"); the kind is enough to split results by device.
export function deviceKind(label) {
  const l = String(label || '').toLowerCase();
  if (!l) return 'unknown';
  if (/bluetooth|airpods|buds|\bbt\b|hands-?free/.test(l)) return 'bluetooth';
  if (/usb|type-?c/.test(l)) return 'usb';
  if (/headset|headphone|wired|jack|external|line in|earphone/.test(l)) return 'wired';
  if (/built-?in|internal|bottom|top|back|front|phone|speakerphone|microphone array/.test(l)) return 'builtin';
  return 'unknown';
}

// Browsers list pseudo-devices ("default", "communications") beside the real ones.
function realInputs(devices) {
  return (devices || []).filter((d) => d.kind === 'audioinput' && d.deviceId
    && d.deviceId !== 'default' && d.deviceId !== 'communications');
}

// Microphones the browser offers, for the chestpiece picker. Names show only after the microphone is allowed.
export function microphones(devices) {
  return realInputs(devices).map((d, i) => ({
    deviceId: d.deviceId,
    label: d.label || `Microphone ${i + 1}`,
    kind: deviceKind(d.label),
  }));
}

// Best guess at the chestpiece microphone: the saved one if still present, else a plugged-in (USB / wired) one.
// Bluetooth is not guessed: its audio is compressed for calls and usually cut at 8 kHz or lower.
export function guessChestpiece(devices, savedId = '') {
  const mics = microphones(devices);
  if (savedId && mics.some((m) => m.deviceId === savedId)) return savedId;
  const plugged = mics.find((m) => m.kind === 'usb' || m.kind === 'wired');
  return plugged ? plugged.deviceId : '';
}

// The phone's own microphone when a plugged-in one is also visible (so a plugged-in chestpiece is not used to
// record a cough in the air); '' (the browser's default) otherwise.
export function guessPhoneMic(devices) {
  if (!pluggedInFound(devices)) return '';
  return microphones(devices).find((m) => m.kind === 'builtin')?.deviceId || '';
}

// Whether a plugged-in microphone is visible at all. Some phones (many Android browsers) list only one input
// and switch it to the plugged-in microphone by themselves, so "no" here is a hint, not proof.
export function pluggedInFound(devices) {
  return microphones(devices).some((m) => m.kind === 'usb' || m.kind === 'wired');
}

// Raw sound: the phone's voice processing (echo cancelling, noise suppression, automatic volume) removes or
// reshapes the quiet lung sounds the engine needs. One channel; the engine resamples whatever rate arrives.
export function audioConstraints(deviceId = '') {
  const audio = {
    echoCancellation: false,
    noiseSuppression: false,
    autoGainControl: false,
    channelCount: { ideal: 1 },
  };
  if (deviceId) audio.deviceId = { exact: deviceId };
  return { audio };
}

// What the record keeps about how one recording was made. settings: MediaStreamTrack.getSettings().
// processing_off is false when the browser kept any voice processing on despite being asked not to.
export function captureInfo({ input, settings = {}, label = '', mime = '', pickedDevice = false }) {
  const flag = (v) => (typeof v === 'boolean' ? v : null);
  const ec = flag(settings.echoCancellation);
  const ns = flag(settings.noiseSuppression);
  const agc = flag(settings.autoGainControl);
  return {
    input: normalizeInput(input) || 'unknown',
    device_kind: deviceKind(label),
    picked_device: Boolean(pickedDevice),
    sample_rate: Number.isFinite(settings.sampleRate) ? settings.sampleRate : null,
    channels: Number.isFinite(settings.channelCount) ? settings.channelCount : null,
    echo_cancellation: ec,
    noise_suppression: ns,
    auto_gain_control: agc,
    processing_off: ec !== true && ns !== true && agc !== true,
    mime: String(mime || '').split(';')[0] || null,
  };
}

// The input of each recording, in upload order, as the engine and server take it.
export function inputsOf(recordings) {
  return (recordings || []).map((r) => normalizeInput(r?.capture?.input) || 'unknown');
}
