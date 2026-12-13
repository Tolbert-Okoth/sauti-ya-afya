import { Link } from 'react-router-dom';
import Chest from '../components/Chest';
import LangToggle from '../components/LangToggle';
import { useLang } from '../lib/i18n';

export default function Door() {
  const { t } = useLang();
  return (
    <div className="phone">
      <div style={{ display: 'flex', justifyContent: 'flex-end', padding: '18px 20px 0' }}>
        <LangToggle />
      </div>
      <div className="door-figure" aria-hidden="true">
        <Chest width={228} spots={{ 1: 'done', 2: 'done', 3: 'rec', 4: 'next' }} aria="" />
        <span className="hand door-note">{t('listenHere')}</span>
        <svg className="door-arrow" width="60" height="44" viewBox="0 0 60 44">
          <path d="M4 38 C14 22 30 12 52 12" fill="none" stroke="var(--pen)" strokeWidth="2.2" strokeLinecap="round" />
          <path d="M43 5 L53 12 L44 20" fill="none" stroke="var(--pen)" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </div>
      <div style={{ padding: '4px 24px 0' }}>
        <h1 className="door-title">Sauti<br />ya Afya</h1>
        <p style={{ marginTop: 12, fontSize: 17, color: 'var(--muted)' }}>{t('tagline')}</p>
      </div>
      <div style={{ marginTop: 'auto', padding: '24px 20px 18px', display: 'flex', flexDirection: 'column', gap: 10 }}>
        <Link to="/today" className="door-choice primary">
          <b>{t('doorChild')}</b><span>{t('doorChildSub')}</span>
        </Link>
        <Link to="/clinic" className="door-choice secondary">
          <b>{t('doorClinic')}</b><span>{t('doorClinicSub')}</span>
        </Link>
        <p style={{ marginTop: 6, fontSize: 13, color: 'var(--muted)', textAlign: 'center' }}>{t('prototypeNote')}</p>
      </div>
    </div>
  );
}
