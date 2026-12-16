import { useState } from 'react';
import { Link } from 'react-router-dom';
import Chest from '../components/Chest';
import { useLang } from '../lib/i18n';
import { saveVisit, todaysVisits } from '../lib/history';
import { savePatient } from '../lib/api';
import { shortAge, assessmentText } from '../lib/imci';
import { timeOf, todayLong } from '../lib/format';

const BAND_COLOURS = {
  refer: ['var(--pink)', 'var(--pink-ink)'],
  review: ['var(--yel)', 'var(--yel-ink)'],
  home: ['var(--grn)', 'var(--grn-ink)'],
};

export default function Today() {
  const { t, lang } = useLang();
  const [visits, setVisits] = useState(todaysVisits);
  const [sending, setSending] = useState(false);
  const [sendError, setSendError] = useState('');
  const unsent = visits.filter((v) => !v.sent).length;

  // Records that did not reach the server are kept on the phone without their audio
  // (localStorage cannot hold it), so a send from here carries the result only.
  const sendAgain = async () => {
    setSending(true);
    setSendError('');
    for (const v of visits.filter((x) => !x.sent && x.pending)) {
      try {
        const saved = await savePatient(v.pending, []);
        saveVisit({ ...v, sent: true, serverId: saved?.id ?? null, pending: null });
      } catch (err) {
        setSendError(err.message);
        break;
      }
    }
    setVisits(todaysVisits());
    setSending(false);
  };
  return (
    <div className="phone">
      <header style={{ padding: '20px 20px 8px', display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', gap: 12 }}>
        <h1 style={{ fontSize: 26, fontWeight: 800 }}>{todayLong(lang)}</h1>
        <Link to="/" style={{ fontSize: 14 }}>{t('switch')}</Link>
      </header>
      <div style={{ padding: '8px 20px 0' }}>
        <Link to="/visit" className="new-child">
          <span style={{ margin: 0, opacity: 1 }}>
            <b>{t('newChildCta')}</b>
            <span>{t('newChildSub')}</span>
          </span>
          <Chest width={92} spots={{ 1: 'clear', 2: 'clear', 3: 'clear', 4: 'clear' }} bg="var(--pen)" aria="" />
        </Link>
      </div>
      <section style={{ padding: '22px 20px 0', display: 'flex', flexDirection: 'column', gap: 6, flex: 1 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline' }}>
          <h2 style={{ fontSize: 18, fontWeight: 800 }}>{t('seenToday')}</h2>
          <span className="muted" style={{ fontSize: 14 }}>
            {visits.length === 1 ? t('childCount1') : t('childrenCount', { n: visits.length })}
          </span>
        </div>
        {visits.length === 0 ? (
          <p className="muted" style={{ borderTop: '2px solid var(--ink)', paddingTop: 14 }}>{t('noChildrenYet')}</p>
        ) : (
          <ul className="visit-list">
            {visits.map((v) => {
              const [bg, ink] = BAND_COLOURS[v.band] || BAND_COLOURS.review;
              return (
                <li key={v.id} className="visit-row">
                  <span style={{ background: bg }} aria-hidden="true" />
                  <span className="who">
                    <b>{v.name}{v.ageMonths !== null && v.ageMonths !== undefined ? `, ${shortAge(v.ageMonths)}` : ''}</b>
                    <span>{v.assessment ? assessmentText({ preliminary_assessment: v.assessment }, lang, t).headline : v.summary}</span>
                  </span>
                  <span className="when">
                    {timeOf(v.at, lang)}
                    <b style={{ color: ink }}>{t(`band_${v.band}`)}</b>
                  </span>
                </li>
              );
            })}
          </ul>
        )}
      </section>
      {visits.length > 0 && (
        <div style={{ padding: '12px 20px 20px', display: 'flex', flexDirection: 'column', gap: 10 }}>
          <p className={unsent ? 'save-line bad' : 'small'}>
            {unsent ? t('someUnsent', { n: unsent }) : t('allSent', { n: visits.length })}
          </p>
          {sendError && <p className="small" role="alert">{sendError}</p>}
          {unsent > 0 && (
            <button type="button" className="btn btn-line btn-sm" onClick={sendAgain} disabled={sending} style={{ alignSelf: 'flex-start' }}>
              {sending ? t('saving') : t('sendAgainShort')}
            </button>
          )}
        </div>
      )}
    </div>
  );
}
