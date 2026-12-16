import test from 'node:test';
import assert from 'node:assert/strict';
import {
  audioConstraints, captureInfo, deviceKind, guessChestpiece, guessPhoneMic, inputsOf, microphones, normalizeInput,
  pluggedInFound,
} from './inputs.js';

const dev = (deviceId, label, kind = 'audioinput') => ({ deviceId, label, kind });
const phoneAndUsb = [
  dev('default', 'Default'),
  dev('a1', 'Bottom microphone'),
  dev('u1', 'USB audio'),
  dev('o1', 'Speaker', 'audiooutput'),
];

test('raw audio is asked for, with the picked microphone when there is one', () => {
  assert.deepEqual(audioConstraints().audio.echoCancellation, false);
  assert.equal(audioConstraints().audio.noiseSuppression, false);
  assert.equal(audioConstraints().audio.autoGainControl, false);
  assert.equal(audioConstraints().audio.deviceId, undefined);
  assert.deepEqual(audioConstraints('u1').audio.deviceId, { exact: 'u1' });
});

test('device kinds come from the name, which is never kept', () => {
  assert.equal(deviceKind('USB Audio Device'), 'usb');
  assert.equal(deviceKind('Headset microphone'), 'wired');
  assert.equal(deviceKind('Galaxy Buds2 (Bluetooth)'), 'bluetooth');
  assert.equal(deviceKind('Bottom microphone'), 'builtin');
  assert.equal(deviceKind(''), 'unknown');
  const info = captureInfo({ input: 'chestpiece', label: "Amina's USB mic", settings: {} });
  assert.ok(!JSON.stringify(info).includes('Amina'));
  assert.equal(info.device_kind, 'usb');
});

test('the plugged-in microphone is guessed for the chestpiece, the built-in one for a cough', () => {
  assert.equal(microphones(phoneAndUsb).length, 2);       // pseudo "default" and outputs left out
  assert.equal(guessChestpiece(phoneAndUsb), 'u1');
  assert.equal(guessChestpiece(phoneAndUsb, 'a1'), 'a1');  // a saved choice wins while it is present
  assert.equal(guessChestpiece(phoneAndUsb, 'gone'), 'u1');
  assert.equal(guessChestpiece([dev('a1', 'Bottom microphone')]), '');
  assert.equal(pluggedInFound(phoneAndUsb), true);
  assert.equal(guessPhoneMic(phoneAndUsb), 'a1');
  assert.equal(guessPhoneMic([dev('a1', 'Bottom microphone')]), '');
});

test('capture info records the settings the browser applied', () => {
  const raw = captureInfo({
    input: 'phone', mime: 'audio/webm;codecs=opus', pickedDevice: false,
    settings: { sampleRate: 48000, channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
  });
  assert.deepEqual(raw, {
    input: 'phone', device_kind: 'unknown', picked_device: false, sample_rate: 48000, channels: 1,
    echo_cancellation: false, noise_suppression: false, auto_gain_control: false, processing_off: true, mime: 'audio/webm',
  });
  const kept = captureInfo({ input: 'chestpiece', settings: { noiseSuppression: true } });
  assert.equal(kept.processing_off, false);
  // A browser that reports nothing is not called "processing on".
  assert.equal(captureInfo({ input: 'x' }).processing_off, true);
  assert.equal(captureInfo({ input: 'x' }).input, 'unknown');
});

test('inputs go to the engine in upload order', () => {
  assert.deepEqual(inputsOf([{ capture: { input: 'chestpiece' } }, { capture: { input: 'phone' } }, {}]),
    ['chestpiece', 'phone', 'unknown']);
  assert.equal(normalizeInput('PHONE'), null);
});
