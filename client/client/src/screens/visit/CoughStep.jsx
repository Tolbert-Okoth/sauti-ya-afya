import { useEffect, useState } from 'react';
import { useLang } from '../../lib/i18n';
import useRecorder from '../../lib/useRecorder';
import { COUGH_MAX_SECONDS, COUGH_MIN_SECONDS } from '../../lib/imci';
import { guessPhoneMic, pluggedInFound } from '../../lib/inputs';
import { ChildBar } from './parts';

// Optional cough recording, shown when the caregiver reports cough. Held in the air 25-50 cm from the child's
// mouth, not on the chest. The engine uses it for health-worker prompts only; it never changes the result.
export default function CoughStep({ title, right, firstName, cough, setCough, onAnalyse, onBack }) {
  const { t } = useLang();
  const [alert, setAlert] = useState(null);
  // The cough is recorded in the air with the phone's own microphone, never through a plugged-in chestpiece.
  const [devices, setDevices] = useState([]);
  useEffect(() => {
    const md = navigator.mediaDevices;
    const refresh = () => md?.enumerateDevices?.().then(setDevices).catch(() => {});
    refresh();
    md?.addEventListener?.('devicechange', refresh);
    return () => md?.removeEventListener?.('devicechange', refresh);
  }, []);
  const phoneMic = guessPhoneMic(devices);
  const rec = useRecorder({
    input: 'phone',
    deviceId: phoneMic,
    maxSeconds: COUGH_MAX_SECONDS,
    minSeconds: COUGH_MIN_SECONDS,
    onDone: (_, recording) => { setCough(recording); navigator.vibrate?.(120); },
    onTooShort: () => setAlert(t('coughTooShort', { s: COUGH_MIN_SECONDS })),
    onError: (key) => setAlert(t(key)),
  });
  const active = rec.activeSpot !== null;
  const seconds = active ? rec.secondsLeft : COUGH_MAX_SECONDS;
  const toggle = () => {
    setAlert(null);
    if (active) rec.stop();
    else rec.start('cough');
  };

  return (
    <>
      <ChildBar title={title} right={right} active={3} onBack={active ? null : onBack} />
      <main className="phone-main" style={{ gap: 12 }}>
        <div className="listen-head">
          <h1>{t('coughTitle')}</h1>
          <span className="timer num" style={{ opacity: active ? 1 : 0.35 }}>
            {Math.floor(seconds / 60)}:{String(seconds % 60).padStart(2, '0')}
          </span>
        </div>
        <p style={{ fontSize: 17, lineHeight: 1.4 }}>{t('coughHow', { name: firstName })}</p>
        <p className="small">{t('coughWhy')}</p>
        {pluggedInFound(devices) && !phoneMic && <p className="small">{t('coughUnplug')}</p>}
        {alert && <p className="alert" role="alert">{alert}</p>}
        <p className="small" aria-live="polite">
          {active ? t('coughRecording') : cough ? t('coughDone', { s: Math.round(cough.seconds || 0) }) : ''}
        </p>
      </main>
      <footer className="phone-foot">
        <button type="button" className={`btn ${active ? 'btn-line' : cough ? 'btn-line' : 'btn-pen'}`} onClick={toggle}>
          {active ? t('stop') : cough ? t('coughAgain') : t('coughStart')}
        </button>
        {!active && (
          <button type="button" className={`btn ${cough ? 'btn-pen' : 'btn-line btn-sm'}`} onClick={onAnalyse}>
            {cough ? t('checkChest', { name: firstName }) : t('coughSkip', { name: firstName })}
          </button>
        )}
      </footer>
    </>
  );
}
