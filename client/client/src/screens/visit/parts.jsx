import { useLang } from '../../lib/i18n';

export function Steps({ active }) {
  const { t } = useLang();
  const names = [t('stepChild'), t('stepBreaths'), t('stepDanger'), t('stepChest')];
  return (
    <ol className="steps" aria-label={t('stepOf', { n: active + 1 })}>
      {names.map((n, i) => (
        <li key={n} className={`${i <= active ? 'on' : ''} ${i === active ? 'here' : ''}`} aria-current={i === active ? 'step' : undefined}>
          {n}
        </li>
      ))}
    </ol>
  );
}

export function ChildBar({ title, right, active, onBack }) {
  const { t } = useLang();
  return (
    <header className="childbar">
      <div className="childbar-top">
        <span style={{ display: 'flex', alignItems: 'baseline', gap: 12, minWidth: 0 }}>
          {onBack && <button type="button" className="link-btn" onClick={onBack}>{t('back')}</button>}
          <b style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{title}</b>
        </span>
        {right && <span>{right}</span>}
      </div>
      <Steps active={active} />
    </header>
  );
}
