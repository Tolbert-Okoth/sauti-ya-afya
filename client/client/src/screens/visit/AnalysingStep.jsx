import { useEffect, useState } from 'react';
import Chest from '../../components/Chest';
import { useLang } from '../../lib/i18n';
import { problemKey } from '../../lib/imci';

const STAGES = ['sending', 'listening'];

// error: { kind, message, problem } from lib/engineErrors.js. Unusable recordings send the health worker back to
// record again (sending the same sound again gives the same answer); a refused code goes back to the first screen.
export default function AnalysingStep({
  firstName, count, spots, stage, error, onCancel, onRetry, onBackToSpots, onRecordAgain, onAccessLost,
}) {
  const { t } = useLang();
  const [slow, setSlow] = useState(false);

  useEffect(() => {
    setSlow(false);
    if (error) return undefined;
    const id = setTimeout(() => setSlow(true), 12000);
    return () => clearTimeout(id);
  }, [stage, error]);

  if (error) {
    const kind = error.kind || 'other';
    let text = error.message;
    if (kind === 'unusable') text = `${t(problemKey(error.problem))} ${t('recordAllAgain')}`;
    else if (kind === 'access') text = t('engineAccess');
    else if (kind === 'restarted') text = t('engineRestarted');
    else if (kind === 'offline') text = t('engineOffline');
    const first = { background: 'var(--white)', color: 'var(--pen)' };
    return (
      <div className="analysing">
        <h1>{t('analysisFailed')}</h1>
        <p role="alert" style={{ fontSize: 17, lineHeight: 1.4 }}>{text}</p>
        <div className="figure">
          <Chest width={200} spots={spots} bg="var(--pen)" aria="" />
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          {kind === 'unusable' && (
            <button type="button" className="btn" style={first} onClick={onRecordAgain}>{t('recordAgainBtn')}</button>
          )}
          {kind === 'access' && (
            <button type="button" className="btn" style={first} onClick={onAccessLost}>{t('typeCodeAgain')}</button>
          )}
          {kind !== 'unusable' && kind !== 'access' && (
            <button type="button" className="btn" style={first} onClick={onRetry}>{t('tryAgain')}</button>
          )}
          {kind !== 'access' && (
            <button type="button" className="btn btn-white" onClick={onBackToSpots}>{t('backToSpots')}</button>
          )}
        </div>
      </div>
    );
  }

  const at = STAGES.indexOf(stage);
  return (
    <div className="analysing" aria-busy="true">
      <h1>{t('listeningTo', { name: firstName })}</h1>
      <ol className="stages" aria-live="polite">
        {STAGES.map((s, i) => (
          <li key={s} className={i < at ? 'done' : i === at ? 'on' : ''}>
            <span className="dot" aria-hidden="true" />
            {s === 'sending' ? t('stageSending', { n: count }) : t('stageListening')}
          </li>
        ))}
      </ol>
      {slow && <p style={{ fontSize: 15, lineHeight: 1.4, opacity: 0.9 }}>{t('stageSlow')}</p>}
      <div className="figure">
        <Chest width={220} spots={spots} bg="var(--pen)" aria="" />
      </div>
      <button type="button" className="btn btn-white" onClick={onCancel}>
        {t('cancel')}
      </button>
    </div>
  );
}
