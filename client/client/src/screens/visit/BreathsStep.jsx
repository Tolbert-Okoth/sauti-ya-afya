import { useEffect, useRef, useState } from 'react';
import { useLang } from '../../lib/i18n';
import { BREATH_COUNT_SECONDS, fastBreathingCutoff, isFastBreathing, shortAge } from '../../lib/imci';

const R = 138;
const C = 2 * Math.PI * R;

function clock(s) {
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

// The whole screen is the button: tap each time the belly rises, for one minute.
export default function BreathsStep({ name, ageMonths, initial, recount = false, onDone, onBack }) {
  const { t } = useLang();
  const cutoff = fastBreathingCutoff(ageMonths);
  const [mode, setMode] = useState(initial !== null && initial !== undefined ? 'done' : 'ready');
  const [count, setCount] = useState(initial ?? 0);
  const [left, setLeft] = useState(BREATH_COUNT_SECONDS);
  const [typed, setTyped] = useState(initial ? String(initial) : '');
  const [typedError, setTypedError] = useState(false);
  const [pulse, setPulse] = useState(0);
  const startRef = useRef(0);
  const timerRef = useRef(null);

  useEffect(() => () => clearInterval(timerRef.current), []);

  const startTimer = () => {
    startRef.current = Date.now();
    timerRef.current = setInterval(() => {
      const remaining = Math.max(0, BREATH_COUNT_SECONDS - Math.floor((Date.now() - startRef.current) / 1000));
      setLeft(remaining);
      if (remaining === 0) {
        clearInterval(timerRef.current);
        setMode('done');
        navigator.vibrate?.(200);
      }
    }, 250);
  };

  const tap = () => {
    if (mode === 'ready') {
      setMode('counting');
      setCount(1);
      setLeft(BREATH_COUNT_SECONDS);
      startTimer();
    } else if (mode === 'counting') {
      setCount((c) => c + 1);
    } else {
      return;
    }
    setPulse((p) => p + 1);
  };

  const restart = () => {
    clearInterval(timerRef.current);
    setMode('ready');
    setCount(0);
    setLeft(BREATH_COUNT_SECONDS);
  };

  const useTyped = (e) => {
    e.preventDefault();
    const n = Number(typed);
    if (!Number.isFinite(n) || n < 5 || n > 150) { setTypedError(true); return; }
    setCount(Math.round(n));
    setMode('done');
  };

  const fast = isFastBreathing(ageMonths, count);
  const progress = mode === 'counting' ? (BREATH_COUNT_SECONDS - left) / BREATH_COUNT_SECONDS : 0;
  const age = ageMonths !== null ? `, ${shortAge(ageMonths)}` : '';

  return (
    <div className="breaths">
      <header>
        <span style={{ display: 'flex', gap: 12, alignItems: 'baseline' }}>
          <button type="button" className="link-btn" style={{ color: 'var(--white)' }} onClick={onBack}>{t('back')}</button>
          <b>{name}{age}</b>
        </span>
        <span style={{ opacity: 0.85 }}>{t('stepOf', { n: 2 })}</span>
      </header>

      {mode === 'typing' && (
        <form className="typed" onSubmit={useTyped} style={{ flex: 1 }}>
          <label htmlFor="bpm" style={{ fontSize: 22, fontWeight: 800 }}>{t('breathsPerMinute')}</label>
          <input id="bpm" type="number" inputMode="numeric" min="5" max="150" value={typed} autoFocus
            onChange={(e) => { setTyped(e.target.value); setTypedError(false); }}
            aria-invalid={typedError} aria-describedby={typedError ? 'bpm-err' : undefined} />
          {typedError && <span id="bpm-err" style={{ fontWeight: 800 }}>{t('breathsInvalid')}</span>}
          {cutoff && <p className="hand" style={{ fontSize: 26 }}>{t('fastIs', { cutoff })}</p>}
          <div style={{ marginTop: 'auto', paddingBottom: 'calc(22px + env(safe-area-inset-bottom))', display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
            <button type="button" className="btn btn-white" onClick={restart}>{t('startAgain')}</button>
            <button type="submit" className="btn" style={{ background: 'var(--white)', color: 'var(--pen)' }}>{t('useThisCount')}</button>
          </div>
        </form>
      )}

      {mode === 'done' && (
        <>
          <div className="breaths-result" aria-live="polite">
            <span className="count num">{count}</span>
            <span style={{ fontSize: 20, fontWeight: 800 }}>{t('countDone', { n: count })}</span>
            {fast !== null && <span style={{ fontSize: 18 }}>{fast ? t('fast') : t('notFast')}</span>}
          </div>
          <footer>
            <button type="button" className="btn btn-white" onClick={restart}>{t('countAgain')}</button>
            <button type="button" className="btn" style={{ background: 'var(--white)', color: 'var(--pen)' }} onClick={() => onDone(count)}>
              {t('nextDanger')}
            </button>
          </footer>
        </>
      )}

      {(mode === 'ready' || mode === 'counting') && (
        <>
          <p className="prompt">{mode === 'ready' ? t(recount ? 'recountPrompt' : 'tapToStart') : t('tapEachBreath')}</p>
          <button
            type="button"
            className="tap-target"
            aria-label={t('countBreath')}
            onPointerDown={(e) => { if (e.pointerType) { e.preventDefault(); tap(); } }}
            onKeyDown={(e) => { if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); tap(); } }}
          >
            <svg width="320" height="320" viewBox="0 0 320 320" aria-hidden="true">
              <circle cx="160" cy="160" r={R} fill="none" stroke="#FFFFFF" strokeOpacity=".2" strokeWidth="14" />
              <circle cx="160" cy="160" r={R} fill="none" stroke="#FFFFFF" strokeWidth="14" strokeLinecap="round"
                strokeDasharray={`${(C * progress).toFixed(1)} ${C.toFixed(1)}`} transform="rotate(-90 160 160)" />
            </svg>
            <span style={{ display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
              <span className={`count num ${pulse ? 'ticked' : ''}`} key={pulse}>{count}</span>
              <span className="sub" aria-live="polite">{t('breathsLeft', { time: clock(left) })}</span>
            </span>
          </button>
          {cutoff && <p className="hand hint">{t('fastIs', { cutoff })}</p>}
          <footer>
            {mode === 'counting'
              ? <button type="button" className="btn btn-white" onClick={restart}>{t('startAgain')}</button>
              : <button type="button" className="btn btn-white" onClick={() => onDone(null)}>{t('skipCount')}</button>}
            <button type="button" className="btn btn-white" onClick={() => { clearInterval(timerRef.current); setMode('typing'); }}>{t('typeCount')}</button>
          </footer>
        </>
      )}
    </div>
  );
}
