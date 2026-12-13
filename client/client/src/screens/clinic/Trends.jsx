import { useEffect, useMemo, useState } from 'react';
import { useLang } from '../../lib/i18n';
import { getPatients } from '../../lib/api';
import { bandOf, parseBiomarkers } from '../../lib/imci';
import ClinicNav from './ClinicNav';

const PERIODS = { 7: 'last7', 30: 'last30', 365: 'last365' };
const LANES = ['refer', 'review', 'home'];
const FILL = { refer: 'var(--pink)', review: 'var(--yel)', home: 'var(--grn)' };

export default function Trends() {
  const { t } = useLang();
  const [rows, setRows] = useState(null);
  const [error, setError] = useState('');
  const [days, setDays] = useState(30);

  useEffect(() => {
    getPatients()
      .then((data) => setRows((Array.isArray(data) ? data : []).map((r) => ({ ...r, biomarkers: parseBiomarkers(r.biomarkers) }))))
      .catch((err) => { setError(err.message); setRows([]); });
  }, []);

  const stats = useMemo(() => {
    const since = Date.now() - days * 86400000;
    const list = (rows || []).filter((r) => new Date(r.created_at).getTime() >= since);
    const bands = { refer: 0, review: 0, home: 0 };
    const counties = new Map();
    const heard = { crackles: 0, wheeze: 0, both: 0, stridor: 0 };
    for (const r of list) {
      const b = bandOf(r.risk_level, r.diagnosis);
      bands[b] += 1;
      const name = r.location || t('noCounty');
      const c = counties.get(name) || { refer: 0, review: 0, home: 0, total: 0 };
      c[b] += 1;
      c.total += 1;
      counties.set(name, c);
      const sf = r.biomarkers?.sound_finding || '';
      if (sf === 'crackles and wheeze') heard.both += 1;
      else if (sf === 'crackles') heard.crackles += 1;
      else if (sf === 'wheeze') heard.wheeze += 1;
      if (r.biomarkers?.stridor_flag) heard.stridor += 1;
    }
    const countyList = [...counties.entries()].sort((a, b) => b[1].total - a[1].total);
    return { total: list.length, bands, countyList, heard };
  }, [rows, days, t]);

  const period = t(PERIODS[days]);
  const maxCounty = Math.max(1, ...stats.countyList.map(([, c]) => c.total));
  const heardRows = [
    ['crackles', t('crackles')],
    ['wheeze', t('wheeze')],
    ['both', t('both')],
    ['stridor', t('possibleStridor')],
  ];

  return (
    <div className="clinic">
      <ClinicNav />
      {error && <p className="banner" role="alert">{t('serverError', { why: error })}</p>}
      <main className="trends">
        <div className="trends-head">
          <h1>
            {rows === null
              ? t('loading')
              : stats.total === 1 ? t('trendsTitle1', { period }) : t('trendsTitle', { n: stats.total, period })}
          </h1>
          <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 13 }}>
            {t('period')}
            <select value={days} onChange={(e) => setDays(Number(e.target.value))}>
              {Object.entries(PERIODS).map(([d, key]) => <option key={d} value={d}>{t(key)}</option>)}
            </select>
          </label>
        </div>

        {rows !== null && stats.total === 0 && <p className="empty" style={{ padding: 0 }}>{t('trendsEmpty')}</p>}

        {stats.total > 0 && (
          <>
            <div className="band-blocks">
              {LANES.map((b) => stats.bands[b] > 0 && (
                <div key={b} className={b} style={{ flex: stats.bands[b] }}>
                  <span className="num">{stats.bands[b]}</span>
                  <span>{t(`band_${b}`)}</span>
                </div>
              ))}
            </div>

            <div className="trends-grid">
              <section>
                <h2>{t('byCounty')}</h2>
                {stats.countyList.map(([name, c]) => (
                  <div key={name} className="county-row">
                    <span>{name}</span>
                    <span className="bar" style={{ width: `${(c.total / maxCounty) * 100}%` }} aria-hidden="true">
                      {LANES.map((b) => c[b] > 0 && <span key={b} style={{ flex: c[b], background: FILL[b] }} />)}
                    </span>
                    <b className="num" style={{ textAlign: 'right' }}>{c.total}</b>
                  </div>
                ))}
              </section>

              <section>
                <h2>{t('phonesHeard')}</h2>
                <div className="heard-grid">
                  {heardRows.map(([key, label]) => (
                    <div key={key} style={{ display: 'contents' }}>
                      <span>{label}</span>
                      <span className="bar" style={{ display: 'block', width: `${Math.max(stats.heard[key] ? 2 : 0, (stats.heard[key] / stats.total) * 100)}%` }} aria-hidden="true" />
                      <b className="num" style={{ textAlign: 'right' }}>{stats.heard[key]}</b>
                    </div>
                  ))}
                </div>
                <p className="small" style={{ marginTop: 12 }}>{t('crackleBias')}</p>
              </section>
            </div>
          </>
        )}
        <p className="small">{t('resolvedNote')}</p>
      </main>
    </div>
  );
}
