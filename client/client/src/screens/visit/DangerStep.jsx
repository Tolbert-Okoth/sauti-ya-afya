import { useLang } from '../../lib/i18n';
import { DANGER_SIGNS, generalDangerSigns } from '../../lib/imci';
import { ChildBar } from './parts';

function Tick() {
  return (
    <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">
      <path d="M3 9 L7.5 13.5 L15 4.5" fill="none" stroke="#fff" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export default function DangerStep({ title, right, firstName, danger, setDanger, onNext, onReferNow, onBack }) {
  const { t } = useLang();
  const general = generalDangerSigns(danger);
  const toggle = (key) => setDanger(danger.includes(key) ? danger.filter((k) => k !== key) : [...danger, key]);

  return (
    <>
      <ChildBar title={title} right={right} active={2} onBack={onBack} />
      <main className="phone-main" style={{ gap: 6 }}>
        <h1 style={{ fontSize: 24, fontWeight: 800 }} id="danger-h">{t('lookForDanger')}</h1>
        <fieldset className="signs" aria-labelledby="danger-h" style={{ border: 0, padding: 0, margin: 0, borderTop: '2px solid var(--ink)' }}>
          {DANGER_SIGNS.map((d) => (
            <label key={d.key} className="sign">
              <input type="checkbox" checked={danger.includes(d.key)} onChange={() => toggle(d.key)} />
              <span className="box">{danger.includes(d.key) && <Tick />}</span>
              <span className="label">{t(`sign_${d.key}`)}</span>
            </label>
          ))}
        </fieldset>
        {danger.includes('indrawing') && !general.length && (
          <p className="note-line" style={{ marginTop: 12 }}>{t('indrawingNote')}</p>
        )}
      </main>

      {general.length ? (
        <section className="refer-flood flood" role="alert">
          <span className="kicker">{t('referUrgently')}</span>
          <h2>
            {general.length === 1
              ? t('dangerOne', { sign: t(`short_${general[0].key}`), name: firstName })
              : t('dangerMany', { n: general.length, name: firstName })}
          </h2>
          <p>{t('preReferral')}</p>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10, marginTop: 6 }}>
            <button type="button" className="btn btn-ink" onClick={onReferNow}>{t('saveAndRefer')}</button>
            <button type="button" className="btn btn-line" onClick={onNext}>{t('recordFirst')}</button>
          </div>
        </section>
      ) : (
        <footer className="phone-foot">
          <button type="button" className="btn btn-pen" onClick={onNext}>
            {danger.length ? t('nextChest') : t('noneNext')}
          </button>
        </footer>
      )}
    </>
  );
}
