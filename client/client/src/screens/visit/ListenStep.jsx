import { useState } from 'react';
import Chest, { SPOT_XY } from '../../components/Chest';
import { useLang } from '../../lib/i18n';
import useRecorder from '../../lib/useRecorder';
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

// keep / setKeep: whether the caregiver agreed that the recordings may be kept. Unticked, only the result is saved.
// saving: { saving, days } from the server's access check. The box is offered only when the server keeps recordings.
export default function ListenStep({
  title, right, firstName, recordings, setRecordings, keep, setKeep, saving, onAnalyse, onBack,
}) {
  const { t } = useLang();
  const [alert, setAlert] = useState(null);
  const [lastDone, setLastDone] = useState(null);

  const rec = useRecorder({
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

  let message = t('listenIdle');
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
