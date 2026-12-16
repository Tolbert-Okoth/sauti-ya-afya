import { useState } from 'react';
import { useLang } from '../../lib/i18n';
import { COUNTIES } from '../../lib/counties';
import { CAREGIVER_CHIPS, MAX_AGE_MONTHS, ageInMonths, fastBreathingCutoff } from '../../lib/imci';
import { validateChild } from '../../lib/childForm';
import { ChildBar } from './parts';

function ageWords(months, lang) {
  const y = Math.floor(months / 12);
  const m = months % 12;
  if (lang === 'sw') {
    const parts = [];
    if (y) parts.push(y === 1 ? 'mwaka 1' : `miaka ${y}`);
    if (m || !y) parts.push(m === 1 ? 'mwezi 1' : `miezi ${m}`);
    return parts.join(' na ');
  }
  const parts = [];
  if (y) parts.push(`${y} year${y === 1 ? '' : 's'}`);
  if (m || !y) parts.push(`${m} month${m === 1 ? '' : 's'}`);
  return parts.join(' ');
}

export { validateChild };

export default function ChildStep({ child, setChild, onNext, onBack }) {
  const { t, lang } = useLang();
  const [errors, setErrors] = useState({});
  const [tried, setTried] = useState(false);
  const months = ageInMonths(child.dob);
  const cutoff = fastBreathingCutoff(months);
  const today = new Date().toISOString().slice(0, 10);
  const oldest = new Date();
  oldest.setMonth(oldest.getMonth() - MAX_AGE_MONTHS - 1);
  const minDob = oldest.toISOString().slice(0, 10);

  const set = (k) => (e) => {
    const next = { ...child, [k]: e.target.value };
    setChild(next);
    if (tried) setErrors(validateChild(next));
  };
  const toggleChip = (key) => setChild({
    ...child,
    chips: child.chips.includes(key) ? child.chips.filter((c) => c !== key) : [...child.chips, key],
  });
  const submit = (e) => {
    e.preventDefault();
    const errs = validateChild(child);
    setErrors(errs);
    setTried(true);
    if (Object.keys(errs).length) {
      document.getElementById(`f-${Object.keys(errs)[0]}`)?.focus();
      return;
    }
    if (child.county) localStorage.setItem('sauti.county', child.county);
    onNext();
  };
  const err = (k) => (errors[k] ? <span className="field-error" id={`e-${k}`}>{t(errors[k])}</span> : null);
  const aria = (k) => ({ 'aria-invalid': Boolean(errors[k]), 'aria-describedby': errors[k] ? `e-${k}` : undefined });

  return (
    <form onSubmit={submit} noValidate style={{ display: 'contents' }}>
      <ChildBar title={child.name.trim() || t('newChild')} right={child.county} active={0} onBack={onBack} />
      <main className="phone-main">
        <label className="field" data-invalid={Boolean(errors.name)}>
          {t('childName')}
          <input id="f-name" value={child.name} onChange={set('name')} autoComplete="off" {...aria('name')} />
          {err('name')}
        </label>
        <div className="two-col">
          <label className="field" data-invalid={Boolean(errors.dob)}>
            {t('dob')}
            <input id="f-dob" type="date" min={minDob} max={today} value={child.dob} onChange={set('dob')} {...aria('dob')} />
            {err('dob')}
          </label>
          <label className="field" data-invalid={Boolean(errors.phone)}>
            {t('phoneOptional')}
            <input id="f-phone" type="tel" inputMode="tel" placeholder="0712 345 678" value={child.phone} onChange={set('phone')} autoComplete="off" {...aria('phone')} />
            {err('phone')}
          </label>
        </div>
        <label className="field" data-invalid={Boolean(errors.county)}>
          {t('county')}
          <select id="f-county" value={child.county} onChange={set('county')} {...aria('county')}>
            <option value="">{t('chooseCounty')}</option>
            {COUNTIES.map((c) => <option key={c} value={c}>{c}</option>)}
          </select>
          {err('county')}
        </label>
        {cutoff && (
          <div className="age-box" aria-live="polite">
            <span className="num">{cutoff}</span>
            <p>{t('ageBox', { age: ageWords(months, lang), cutoff })}</p>
          </div>
        )}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <span style={{ fontSize: 14, fontWeight: 600 }} id="cg-label">{t('caregiverSays')}</span>
          <div className="chips" role="group" aria-labelledby="cg-label">
            {CAREGIVER_CHIPS.map((c) => (
              <button key={c.key} type="button" className="chip" aria-pressed={child.chips.includes(c.key)} onClick={() => toggleChip(c.key)}>
                {t(`chip_${c.key}`)}
              </button>
            ))}
          </div>
          {child.chips.includes('cough') && (
            <label className="field" htmlFor="f-coughDays" data-invalid={Boolean(errors.coughDays)}>
              {t('coughDaysField')}
              <input
                id="f-coughDays"
                className="hand-input"
                inputMode="numeric"
                pattern="[0-9]*"
                maxLength={3}
                value={child.coughDays || ''}
                onChange={(e) => {
                  const next = { ...child, coughDays: e.target.value.replace(/[^0-9]/g, '') };
                  setChild(next);
                  if (tried) setErrors(validateChild(next));
                }}
                autoComplete="off"
                {...aria('coughDays')}
              />
              {errors.coughDays ? err('coughDays') : <span className="small">{t('coughDaysHelp')}</span>}
            </label>
          )}
        </div>
        <label className="field">
          {t('anythingElse')}
          <input className="hand-input" value={child.notes} onChange={set('notes')} maxLength={400} autoComplete="off" />
        </label>
      </main>
      <footer className="phone-foot">
        <button type="submit" className="btn btn-pen">{t('nextBreaths')}</button>
      </footer>
    </form>
  );
}
