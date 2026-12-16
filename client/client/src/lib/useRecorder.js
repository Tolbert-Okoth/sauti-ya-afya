import { useCallback, useEffect, useRef, useState } from 'react';
import { MIN_RECORD_SECONDS, RECORD_SECONDS } from './imci';
import { audioConstraints, captureInfo } from './inputs';

function pickMime() {
  if (typeof MediaRecorder === 'undefined') return null;
  for (const type of ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg;codecs=opus']) {
    if (MediaRecorder.isTypeSupported?.(type)) return type;
  }
  return '';
}

function extFor(mime) {
  if (mime.includes('mp4')) return 'm4a';
  if (mime.includes('ogg')) return 'ogg';
  return 'webm';
}

// One chest spot at a time, 15 seconds each. levels: recent sound levels (0..1) for the ink ring.
// maxSeconds / minSeconds: the cough recording uses 60 / 20 (ai-engine/cough.py takes 20-60 s).
// input: 'chestpiece' or 'phone'; deviceId: the microphone to use ('' = the browser's default).
// Each finished recording carries `capture` (inputs.captureInfo): the input and the settings the browser applied.
// onStarted(capture, track): called once recording has begun, so the screen can warn about a wrong microphone.
export default function useRecorder({
  onDone, onTooShort, onError, onStarted, maxSeconds = RECORD_SECONDS, minSeconds = MIN_RECORD_SECONDS,
  input = 'phone', deviceId = '',
}) {
  const [activeSpot, setActiveSpot] = useState(null);
  const [secondsLeft, setSecondsLeft] = useState(0);
  const [levels, setLevels] = useState([]);
  const refs = useRef({});
  const handlers = useRef({ onDone, onTooShort, onError, onStarted });
  handlers.current = { onDone, onTooShort, onError, onStarted };
  const limits = useRef({ maxSeconds, minSeconds, input, deviceId });
  limits.current = { maxSeconds, minSeconds, input, deviceId };

  const cleanup = useCallback(() => {
    const r = refs.current;
    clearInterval(r.timer);
    cancelAnimationFrame(r.raf);
    r.stream?.getTracks().forEach((tr) => tr.stop());
    r.ctx?.close().catch(() => {});
    refs.current = {};
    setActiveSpot(null);
    setSecondsLeft(0);
    setLevels([]);
  }, []);

  const stop = useCallback(() => {
    const rec = refs.current.recorder;
    if (rec && rec.state === 'recording') rec.stop();
    else cleanup();
  }, [cleanup]);

  const start = useCallback(async (spot) => {
    if (refs.current.recorder) return;
    const mime = pickMime();
    if (mime === null || !navigator.mediaDevices?.getUserMedia) {
      handlers.current.onError?.('micMissing');
      return;
    }
    const { input: chosen, deviceId: wanted } = limits.current;
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia(audioConstraints(wanted));
    } catch (err) {
      // The chosen microphone was unplugged since it was picked: say so rather than "not allowed".
      const gone = wanted && (err?.name === 'OverconstrainedError' || err?.name === 'NotFoundError');
      handlers.current.onError?.(gone ? 'micGone' : 'micDenied');
      return;
    }
    const track = stream.getAudioTracks()[0];
    const settings = track?.getSettings?.() || {};
    const recorder = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
    const chunks = [];
    const startedAt = Date.now();
    const Ctx = window.AudioContext || window.webkitAudioContext;
    const ctx = Ctx ? new Ctx() : null;
    let analyser = null;
    if (ctx) {
      analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      ctx.createMediaStreamSource(stream).connect(analyser);
    }
    refs.current = { recorder, stream, ctx };

    recorder.ondataavailable = (e) => { if (e.data.size > 0) chunks.push(e.data); };
    recorder.onstop = () => {
      const seconds = (Date.now() - startedAt) / 1000;
      const type = recorder.mimeType || mime || 'audio/webm';
      cleanup();
      if (seconds < limits.current.minSeconds) {
        handlers.current.onTooShort?.(spot);
        return;
      }
      const capture = captureInfo({ input: chosen, settings, label: track?.label, mime: type, pickedDevice: Boolean(wanted) });
      handlers.current.onDone?.(spot, { blob: new Blob(chunks, { type }), ext: extFor(type), seconds, capture });
    };

    recorder.start();
    handlers.current.onStarted?.(captureInfo({ input: chosen, settings, label: track?.label, mime, pickedDevice: Boolean(wanted) }), track);
    setActiveSpot(spot);
    setSecondsLeft(limits.current.maxSeconds);
    refs.current.timer = setInterval(() => {
      setSecondsLeft((s) => {
        if (s <= 1) { stop(); return 0; }
        return s - 1;
      });
    }, 1000);

    if (analyser) {
      const data = new Uint8Array(analyser.fftSize);
      const history = [];
      let last = 0;
      const tick = (now) => {
        analyser.getByteTimeDomainData(data);
        let peak = 0;
        for (let i = 0; i < data.length; i += 1) peak = Math.max(peak, Math.abs(data[i] - 128) / 128);
        history.push(Math.min(1, peak * 3));
        if (history.length > 36) history.shift();
        if (now - last > 80) { setLevels([...history]); last = now; }
        refs.current.raf = requestAnimationFrame(tick);
      };
      refs.current.raf = requestAnimationFrame(tick);
    }
  }, [cleanup, stop]);

  useEffect(() => () => {
    const r = refs.current;
    if (r.recorder) r.recorder.onstop = null;
    if (r.recorder?.state === 'recording') r.recorder.stop();
    clearInterval(r.timer);
    cancelAnimationFrame(r.raf);
    r.stream?.getTracks().forEach((tr) => tr.stop());
    r.ctx?.close().catch(() => {});
  }, []);

  return { activeSpot, secondsLeft, levels, start, stop };
}
