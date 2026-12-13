import { Link, NavLink } from 'react-router-dom';
import { useLang } from '../../lib/i18n';
import LangToggle from '../../components/LangToggle';

export default function ClinicNav({ meta }) {
  const { t } = useLang();
  return (
    <nav className="clinic-nav" aria-label={t('clinicTitle')}>
      <span className="brand">{t('appName')}</span>
      <NavLink to="/clinic" end className={({ isActive }) => (isActive ? 'active' : '')}>{t('navQueue')}</NavLink>
      <NavLink to="/clinic/trends" className={({ isActive }) => (isActive ? 'active' : '')}>{t('navTrends')}</NavLink>
      {meta && <span className="meta">{meta}</span>}
      <span style={{ marginLeft: meta ? 0 : 'auto', display: 'flex', gap: 18, alignItems: 'center' }}>
        <LangToggle dark />
        <Link to="/" className="switch">{t('switch')}</Link>
      </span>
    </nav>
  );
}
