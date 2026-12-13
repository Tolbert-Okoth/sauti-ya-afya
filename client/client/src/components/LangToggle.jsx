import { useLang } from '../lib/i18n';

export default function LangToggle({ dark = false }) {
  const { lang, setLang, t } = useLang();
  return (
    <div className={`lang-toggle${dark ? ' dark' : ''}`} role="group" aria-label={t('language')}>
      <button type="button" aria-pressed={lang === 'en'} onClick={() => setLang('en')}>{t('english')}</button>
      <button type="button" aria-pressed={lang === 'sw'} onClick={() => setLang('sw')}>{t('kiswahili')}</button>
    </div>
  );
}
