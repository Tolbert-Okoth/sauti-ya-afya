import { useCallback, useEffect, useState } from 'react';
import Chest, { SPOT_XY } from '../../components/Chest';
import { useLang } from '../../lib/i18n';
import useRecorder from '../../lib/useRecorder';
import { guessChestpiece, loadInputChoice, microphones, pluggedInFound, saveInputChoice } from '../../lib/inputs';
import { MIN_RECORD_SECONDS, RECORD_SECONDS } from '../../lib/imci';
import { ChildBar } from './parts';

const ORDER = [1, 2, 3, 4];

function Tick() {
  return (
    <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">
      <path d="M3 9 L7.5 13.5 L15 4.5" fill="none" stroke="#fff" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

// The microphone list, refreshed when one is plugged in or out. Names appear only once the microphone is allowed.
function useMicrophones() {
  const [devices, setDevices] = useState([]);
  const refresh = useCallback(() => {
    navigator.mediaDevices?.enumerateDevices?.().then(setDevices).catch(() => {});
  }, []);
  useEffect(() => {
    refresh();
    const md = navigator.mediaDevices;
    md?.addEventListener?.('devicechange', refresh);
    return () => md?.removeEventListener?.('devicechange', refresh);
  }, [refresh]);
  return [devices, refresh];
}

// Which microphone records the chest: the stethoscope chestpiece with its plugged-in microphone (main), or the
// phone's own microphone (fallback). Kept on the phone for the next child.
function InputPicker({ input, setInput, deviceId, setDeviceId, devices, disabled }) {
  const { t } = useLang();
  const mics = microphones(devices);
  const named = mics.some((m) => !m.label.startsWith('Microphone '));
  return (
    <div style={{ display: 'grid', gap: 6 }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
        <span className="small" id="input-label" style={{ color: 'var(--ink)', fontWeight: 600 }}>{t('inputLabel')}</span>
        <div className="lang-toggle" role="group" aria-labelledby="input-label">
          {['chestpiece', 'phone'].map((k) => (
            <button key={k} type="button" aria-pressed={input === k} disabled={disabled} onClick={() => setInput(k)}>
              {t(k === 'chestpiece' ? 'inputChestpiece' : 'inputPhone')}
            </button>
          ))}
        </div>
      </div>
      {input === 'chestpiece' && mics.length > 1 && (
        <label className="small" style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
          {t('inputWhichMic')}
          <select value={deviceId} disabled={disabled} onChange={(e) => setDeviceId(e.target.value)}
            style={{ height: 36, border: '2px solid var(--ink)', borderRadius: 10, background: 'var(--white)', maxWidth: 200 }}>
            <option value="">{t('inputPhoneDefault')}</option>
            {mics.map((m) => <option key={m.deviceId} value={m.deviceId}>{m.label}</option>)}
          </select>
        </label>
      )}
      {input === 'chestpiece' && named && !pluggedInFound(devices) && (
        <p className="small">{t('inputChestpieceNotSeen')}</p>
      )}
    </div>
  );
}

// keep / setKeep: whether the caregiver agreed that the recordings may be kept. Unticked, only the result is saved.
// saving: { saving, days } from the server's access check. The box is offered only when the server keeps recordings.
export default function ListenStep({
  title, right, firstName, recordings, setRecordings, keep, setKeep, saving, onAnalyse, onBack,
}) {
  const { t } = useLang();
  const [alert, setAlert] = useState(null);
  const [lastDone, setLastDone] = useState(null);
  const [devices, refreshDevices] = useMicrophones();
  const [choice, setChoice] = useState(loadInputChoice);
  const { input } = choice;
  // The chestpiece uses the picked (or plugged-in) microphone; the phone microphone uses the browser's default.
  const chestId = choice.deviceId || guessChestpiece(devices);
  const deviceId = input === 'chestpiece' && microphones(devices).some((m) => m.deviceId === chestId) ? chestId : '';
  const update = (next) => {
    const merged = { ...choice, ...next };
    setChoice(merged);
    saveInputChoice(merged);
  };

  const rec = useRecorder({
    input,
    deviceId,
    onStarted: (capture) => {
      refreshDevices();       // names show only once the microphone is allowed
      if (!capture.processing_off) setAlert(t('processingOn'));
      else if (input === 'chestpiece' && capture.device_kind === 'builtin') setAlert(t('chestpieceIsPhoneMic'));
    },
    onDone: (spot, recording) => {
      setRecordings((prev) => ({ ...prev, [spot]: recording }));
      setLastDone(spot);
      navigator.vibrate?.(120);
    },
    onTooShort: () => setAlert(t('tooShort', { s: MIN_RECORD_SECONDS })),
    onError: (key) => setAlert(t(key)),
  });

  const recorded = ORDER.filter((n) => recordings[n]);
  const nextSpot = ORDER.find((n) => !recordings[n]) ?? null;
  const active = rec.activeSpot;

  const startSpot = (n) => {
    setAlert(null);
    if (active === n) { rec.stop(); return; }
    if (active) return;
    rec.start(n);
  };

  const states = {};
  for (const n of ORDER) {
    if (n === active) states[n] = 'rec';
    else if (recordings[n]) states[n] = 'done';
    else if (n === nextSpot && !active) states[n] = 'next';
    else states[n] = 'todo';
  }
  const notes = [];
  if (active) notes.push({ x: SPOT_XY[active][0], y: SPOT_XY[active][1] + 40, text: t('recording'), size: 21 });
  if (!active && nextSpot && recorded.length) {
    notes.push({ x: SPOT_XY[nextSpot][0], y: SPOT_XY[nextSpot][1] + 40, text: t('next'), color: 'var(--ink)', size: 21 });
  }

  const headSpot = active || nextSpot;
  const seconds = active ? rec.secondsLeft : RECORD_SECONDS;
  const analyse = () => {
    if (recorded.length === 1 && !window.confirm(t('oneSpotConfirm'))) return;
    onAnalyse();
  };

  let message = t(input === 'phone' ? 'listenIdle' : 'listenIdleChestpiece');
  if (active) message = t('listenRecording', { n: active });
  else if (!nextSpot) message = t('listenDone');

  return (
    <>
      <ChildBar title={title} right={right} active={3} onBack={active ? null : onBack} />
      <main className="phone-main" style={{ gap: 6 }}>
        <div className="listen-head">
          <h1>
            {headSpot ? <>{t('spotN', { n: headSpot })}<br />{t(`spot${headSpot}`)}</> : `${recorded.length} / 4`}
          </h1>
          <span className="timer num" style={{ opacity: active ? 1 : 0.35 }} aria-live={active ? 'off' : undefined}>
            0:{String(seconds).padStart(2, '0')}
          </span>
        </div>
        <InputPicker
          input={input}
          setInput={(k) => update({ input: k })}
          deviceId={deviceId}
          setDeviceId={(id) => update({ deviceId: id })}
          devices={devices}
          disabled={Boolean(active)}
        />
        <div className="listen-figure">
          <Chest
            width={288}
            spots={states}
            notes={notes}
            levels={active ? rec.levels : null}
            onSpot={startSpot}
            spotLabel={(n) => (n === active ? t('stop') : recordings[n] ? t('redoN', { n }) : t('recordN', { n }))}
            labels={[t('childsLeft'), t('childsRight')]}
            aria={t('stepChest')}
          />
        </div>
        {alert && <p className="alert" role="alert">{alert}</p>}
        <p className="small" aria-live="polite">{message}</p>
        {!active && recorded.length > 0 && saving?.saving && (
          <label className="sign">
            <input type="checkbox" checked={keep} onChange={(e) => setKeep(e.target.checked)} />
            <span className="box">{keep && <Tick />}</span>
            <span className="label" style={{ fontSize: 15 }}>
              {saving.days ? t('keepRecordingsDays', { days: saving.days }) : t('keepRecordings')}
            </span>
          </label>
        )}
      </main>
      <footer className="phone-foot">
        {active && (
          <button type="button" className="btn btn-line" onClick={rec.stop}>{t('stop')}</button>
        )}
        {!active && nextSpot && (
          <>
            <button type="button" className="btn btn-pen" onClick={() => startSpot(nextSpot)}>
              {t('recordN_spot', { n: nextSpot })}
            </button>
            {recorded.length > 0 && (
              <button type="button" className="btn btn-line btn-sm" onClick={analyse}>{t('checkNow', { name: firstName })}</button>
            )}
          </>
        )}
        {!active && !nextSpot && (
          <div style={{ display: 'grid', gridTemplateColumns: 'auto 1fr', gap: 10 }}>
            <button type="button" className="btn btn-line" onClick={() => startSpot(lastDone || 4)}>
              {t('redoN', { n: lastDone || 4 })}
            </button>
            <button type="button" className="btn btn-pen" onClick={analyse}>{t('checkChest', { name: firstName })}</button>
          </div>
        )}
      </footer>
    </>
  );
}
