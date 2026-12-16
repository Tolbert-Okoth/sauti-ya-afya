import { useState } from 'react';
import { Link } from 'react-router-dom';
import Chest from '../components/Chest';
import LangToggle from '../components/LangToggle';
import { useLang } from '../lib/i18n';
import { checkAccess } from '../lib/api';
import { clearAccessCode, cleanCode, hasAccessCode, looksLikeCode, setAccessCode, setAccessInfo } from '../lib/access';

// Asks once per phone for the clinic access code, checks it with the server, then keeps it on the phone.
// The visit screens set 'sauti.access.lost' when the engine or server refused the code, so the reason is shown here.
function takeLostFlag() {
  try {
    const lost = sessionStorage.getItem('sauti.access.lost') === '1';
    sessionStorage.removeItem('sauti.access.lost');
    return lost;
  } catch {
    return false;
  }
}

function CodeForm({ onDone }) {
  const { t } = useLang();
  const [code, setCode] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(() => (takeLostFlag() ? t('codeLost') : ''));

  const submit = async (e) => {
    e.preventDefault();
    if (!looksLikeCode(code)) { setError(t('codeTooShort')); return; }
    setBusy(true);
    setError('');
    try {
      const answer = await checkAccess(cleanCode(code));
      setAccessCode(code);
      setAccessInfo(answer);
      onDone();
    } catch (err) {
      if (err.code === 'http-401') setError(t('codeWrong'));
      else if (err.code === 'http-429') setError(t('codeTooMany'));
      else if (err.code === 'http-503') setError(t('codeNotSet'));
      else setError(t('serverError', { why: err.message }));
    } finally {
      setBusy(false);
    }
  };

  return (
    <form onSubmit={submit} style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
      <label className="field" data-invalid={Boolean(error)}>
        {t('codeLabel')}
        <input
          id="f-code"
          type="password"
          autoComplete="off"
          autoCapitalize="none"
          spellCheck={false}
          value={code}
          onChange={(e) => setCode(e.target.value)}
          aria-describedby="code-help"
        />
      </label>
      <span id="code-help" className="small">{t('codeHelp')}</span>
      {error && <p className="alert" role="alert">{error}</p>}
      <button type="submit" className="btn btn-pen" disabled={busy}>{t('codeOpen')}</button>
    </form>
  );
}

export default function Door() {
  const { t } = useLang();
  const [unlocked, setUnlocked] = useState(hasAccessCode);
  const forget = () => {
    if (!window.confirm(t('codeForgetConfirm'))) return;
    clearAccessCode();
    setUnlocked(false);
  };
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
        {unlocked ? (
          <>
            <Link to="/today" className="door-choice primary">
              <b>{t('doorChild')}</b><span>{t('doorChildSub')}</span>
            </Link>
            <Link to="/clinic" className="door-choice secondary">
              <b>{t('doorClinic')}</b><span>{t('doorClinicSub')}</span>
            </Link>
            <button type="button" className="btn btn-line btn-sm" onClick={forget}>{t('codeForget')}</button>
          </>
        ) : (
          <CodeForm onDone={() => setUnlocked(true)} />
        )}
        <p style={{ marginTop: 6, fontSize: 13, color: 'var(--muted)', textAlign: 'center' }}>{t('prototypeNote')}</p>
      </div>
    </div>
  );
}
