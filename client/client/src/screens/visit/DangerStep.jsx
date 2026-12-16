import { useLang } from '../../lib/i18n';
import { SPO2_REFER_BELOW, isYoungInfant, oxygenLow, parseSpo2, referSigns, signsForAge } from '../../lib/imci';
import { ChildBar } from './parts';

function Tick() {
  return (
    <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">
      <path d="M3 9 L7.5 13.5 L15 4.5" fill="none" stroke="#fff" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

// spo2Text / setSpo2Text: the pulse oximeter reading, optional (many clinics have no oximeter).
export default function DangerStep({
  title, right, firstName, ageMonths, danger, setDanger, spo2Text, setSpo2Text, onNext, onReferNow, onBack,
}) {
  const { t } = useLang();
  const shown = signsForAge(ageMonths);
  const spo2 = parseSpo2(spo2Text);
  const low = oxygenLow(spo2) === true;
  const general = referSigns(danger, ageMonths);
  const referCount = general.length + (low ? 1 : 0);
  const badSpo2 = spo2Text.trim() !== '' && spo2 === null;
  const toggle = (key) => setDanger(danger.includes(key) ? danger.filter((k) => k !== key) : [...danger, key]);

  return (
    <>
      <ChildBar title={title} right={right} active={2} onBack={onBack} />
      <main className="phone-main" style={{ gap: 6 }}>
        <h1 style={{ fontSize: 24, fontWeight: 800 }} id="danger-h">{t('lookForDanger')}</h1>
        <fieldset className="signs" aria-labelledby="danger-h" style={{ border: 0, padding: 0, margin: 0, borderTop: '2px solid var(--ink)' }}>
          {shown.filter((d) => !d.infant).map((d) => (
            <label key={d.key} className="sign">
              <input type="checkbox" checked={danger.includes(d.key)} onChange={() => toggle(d.key)} />
              <span className="box">{danger.includes(d.key) && <Tick />}</span>
              <span className="label">{t(`sign_${d.key}`)}</span>
            </label>
          ))}
        </fieldset>
        {isYoungInfant(ageMonths) && (
          <fieldset className="signs" aria-labelledby="infant-h" style={{ border: 0, padding: 0, margin: '14px 0 0', borderTop: '2px solid var(--ink)' }}>
            <legend id="infant-h" style={{ fontSize: 15, fontWeight: 700, padding: '10px 0 2px' }}>{t('infantSigns')}</legend>
            {shown.filter((d) => d.infant).map((d) => (
              <label key={d.key} className="sign">
                <input type="checkbox" checked={danger.includes(d.key)} onChange={() => toggle(d.key)} />
                <span className="box">{danger.includes(d.key) && <Tick />}</span>
                <span className="label">{t(`sign_${d.key}`)}</span>
              </label>
            ))}
          </fieldset>
        )}
        <label className="field" style={{ marginTop: 14 }} data-invalid={badSpo2}>
          {t('spo2Field')}
          <input
            id="f-spo2"
            className="hand-input"
            inputMode="numeric"
            pattern="[0-9]*"
            maxLength={3}
            value={spo2Text}
            onChange={(e) => setSpo2Text(e.target.value.replace(/[^0-9]/g, ''))}
            autoComplete="off"
            aria-invalid={badSpo2}
            aria-describedby="spo2-help"
          />
          <span className="small" id="spo2-help">{badSpo2 ? t('spo2Bad') : t('spo2Help', { n: SPO2_REFER_BELOW })}</span>
        </label>
        {danger.includes('indrawing') && !referCount && (
          <p className="note-line" style={{ marginTop: 12 }}>{t('indrawingNote')}</p>
        )}
      </main>

      {referCount ? (
        <section className="refer-flood flood" role="alert">
          <span className="kicker">{t('referUrgently')}</span>
          <h2>
            {referCount === 1
              ? t('dangerOne', { sign: general.length ? t(`short_${general[0].key}`) : t('short_lowOxygen'), name: firstName })
              : t('dangerMany', { n: referCount, name: firstName })}
          </h2>
          <p>{low || danger.includes('grunting') ? t('preReferralOxygen') : t('preReferral')}</p>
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
