import { useCallback, useEffect, useRef, useState } from 'react';
import { MIN_RECORD_SECONDS, RECORD_SECONDS } from './imci';

// Raw sound: the phone's voice processing removes the quiet lung sounds we need.
const RAW_AUDIO = { audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } };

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
export default function useRecorder({ onDone, onTooShort, onError }) {
  const [activeSpot, setActiveSpot] = useState(null);
  const [secondsLeft, setSecondsLeft] = useState(0);
  const [levels, setLevels] = useState([]);
  const refs = useRef({});
  const handlers = useRef({ onDone, onTooShort, onError });
  handlers.current = { onDone, onTooShort, onError };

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
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia(RAW_AUDIO);
    } catch {
      handlers.current.onError?.('micDenied');
      return;
    }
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
      if (seconds < MIN_RECORD_SECONDS) {
        handlers.current.onTooShort?.(spot);
        return;
      }
      handlers.current.onDone?.(spot, { blob: new Blob(chunks, { type }), ext: extFor(type), seconds });
    };

    recorder.start();
    setActiveSpot(spot);
    setSecondsLeft(RECORD_SECONDS);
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
