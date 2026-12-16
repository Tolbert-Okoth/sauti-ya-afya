import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import Chest from '../../components/Chest';
import { useLang } from '../../lib/i18n';
import { deletePatient, getPatients, getRecording } from '../../lib/api';
import { dateTimeShort, timeOf } from '../../lib/format';
import {
  assessmentText, bandOf, coughDaysOf, dangerKeyFromEngine, findings, parseBiomarkers, problemKey, queueSort,
  recordAgeMonths, shortAge, spotStates, whatsappNumber,
} from '../../lib/imci';
import ClinicNav from './ClinicNav';

const POLL_MS = 15000;
const LANES = ['refer', 'review', 'home'];

function withBiomarkers(rows) {
  return rows.map((r) => ({ ...r, biomarkers: parseBiomarkers(r.biomarkers) }));
}

// A saved recording is fetched through the server with the access code only when asked for, and played from memory.
function RecordingPlayer({ id, spot, label }) {
  const { t } = useLang();
  const [src, setSrc] = useState(null);
  const [state, setState] = useState('idle');
  useEffect(() => () => { if (src) URL.revokeObjectURL(src); }, [src]);
  const load = async () => {
    setState('loading');
    try {
      const blob = await getRecording(id, spot);
      setSrc(URL.createObjectURL(blob));
      setState('ready');
    } catch {
      setState('failed');
    }
  };
  if (src) return <audio controls autoPlay src={src} aria-label={label} />;
  return (
    <button type="button" className="btn btn-line btn-sm" onClick={load} disabled={state === 'loading'} aria-label={label}>
      {state === 'loading' ? t('recordingLoading') : state === 'failed' ? t('recordingFailed') : t('recordingPlay')}
    </button>
  );
}

function score(spot, key) {
  const raw = spot.raw_model_probabilities?.[key];
  const v = raw ?? spot[`prob_${key}`];
  return typeof v === 'number' ? v.toFixed(2) : '';
}

function heardWords(t, spot) {
  if (spot.usable === false) return t('notUsed', { why: t(problemKey(spot.problem)) });
  switch (spot.sound_finding) {
    case 'crackles and wheeze': return `${t('crackles')}, ${t('wheeze').toLowerCase()}`;
    case 'crackles': return t('crackles');
    case 'wheeze': return t('wheeze');
    default: return t('nothing');
  }
}

function CaseView({ record, onResolved }) {
  const { t, lang } = useLang();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const bm = record.biomarkers || {};
  const band = bandOf(record.risk_level, record.diagnosis);
  const f = findings(bm);
  const states = spotStates(bm);
  const spots = [...(bm.spots || [])].sort((a, b) => a.spot - b.spot);
  const months = recordAgeMonths(record);
  const signs = (bm.danger_signs || []).map((name) => {
    const key = dangerKeyFromEngine(name);
    return key ? t(`short_${key}`) : name.replace(/_/g, ' ');
  });
  const { headline, explanation } = assessmentText({ diagnosis: record.diagnosis, explanation: bm.explanation }, lang, t);
  const coughDays = coughDaysOf(bm);
  // What the phone showed the health worker: the prompts by id (wording from this app's strings).
  const shownPrompts = bm.prompts?.shown || [];
  const wa = whatsappNumber(record.phone);
  const thresholds = bm.thresholds || {};
  const c = thresholds.crackles?.[1] ?? 0.45;
  const [c1, c2] = thresholds.crackles_two_spot ?? [c, c];
  const w = thresholds.wheeze?.[1] ?? 0.32;
  const recs = (bm.recordings || []).filter((r) => r && r.saved).sort((a, b) => a.spot - b.spot);

  const resolve = async () => {
    if (!window.confirm(t('resolveConfirm', { name: record.name }))) return;
    setBusy(true);
    setError('');
    try {
      await deletePatient(record.id);
      onResolved(record.id);
    } catch (err) {
      setError(err.message);
      setBusy(false);
    }
  };

  return (
    <article className="case" aria-labelledby="case-name">
      <header className="case-head">
        <span className="small">
          {record.location
            ? t('seenAt', { time: dateTimeShort(record.created_at, lang), county: record.location })
            : t('seenAtNoCounty', { time: dateTimeShort(record.created_at, lang) })}
        </span>
        <h1 id="case-name">{record.name}{months !== null ? `, ${shortAge(months)}` : record.age ? `, ${record.age}` : ''}</h1>
        <div className="pill">
          <span className={`word ${band}`}>{t(`band_${band}`)}</span>
          <span className="text">{headline || record.diagnosis}</span>
        </div>
      </header>

      <figure>
        <Chest width={300} spots={states} stridor={f.stridor} labels={[t('childsLeft'), t('childsRight')]} bg="var(--white)" aria={t('figureCaption')} />
        <figcaption>{spots.length ? t('figureCaption') : bm.recorded === false ? t('notRecorded') : t('oldRecord')}</figcaption>
      </figure>

      <div className="case-side">
        {spots.length > 0 && (
          <div>
            <table className="spot-table">
              <thead>
                <tr><th>{t('spot')}</th><th>{t('heard')}</th><th className="r">{t('crackles')}</th><th className="r">{t('wheeze')}</th></tr>
              </thead>
              <tbody>
                {spots.map((s) => (
                  <tr key={s.spot} className={s.usable === false ? 'dim' : ''}>
                    <td>{s.spot}. {t(`spot${s.spot}`)}</td>
                    <td>{heardWords(t, s)}</td>
                    <td className="r num">{s.usable === false ? '' : score(s, 'crackles')}</td>
                    <td className="r num">{s.usable === false ? '' : score(s, 'wheeze')}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="small" style={{ marginTop: 8 }}>{t('scoresNote', { c, c1, c2, w })}</p>
          </div>
        )}
        {explanation && <p style={{ fontSize: 15, lineHeight: 1.45 }}>{explanation}</p>}
        {f.weakCrackles && <p className="note-line">{t('weakCracklesNote')}</p>}
        {f.stridor && <p className="note-line pink"><b>{t('stridorLead')}</b> {t('stridorRest')}</p>}

        <dl className="case-facts">
          <div>
            <dt>{t('breathing')}</dt>
            <dd>
              {bm.breaths_per_minute
                ? t('breathingValue', { n: bm.breaths_per_minute, fast: bm.fast_breathing ? t('fastShort') : t('notFastShort') })
                : t('notCounted')}
            </dd>
          </div>
          {bm.audio_breathing && (
            <div>
              <dt>{t('audioBreathing')}</dt>
              <dd>
                {bm.audio_breathing.breaths_per_minute
                  ? t(bm.audio_breathing.confidence === 'medium' ? 'audioRate' : 'audioRateRough', { n: bm.audio_breathing.breaths_per_minute })
                  : t('audioNone')}
              </dd>
            </div>
          )}
          {bm.spo2 !== null && bm.spo2 !== undefined && (
            <div>
              <dt>{t('spo2Short')}</dt>
              <dd>{t(bm.oxygen_low ? 'spo2Low' : 'spo2Ok', { n: bm.spo2 })}</dd>
            </div>
          )}
          <div>
            <dt>{t('dangerSigns')}</dt>
            <dd>{signs.length ? signs.join(', ') : t('none')}</dd>
          </div>
          <div>
            <dt>{t('coughDaysLabel')}</dt>
            <dd>{coughDays !== null ? t('coughDaysValue', { n: coughDays }) : t('notAsked')}</dd>
          </div>
          {f.analysed && (
            <div>
              <dt>{t('crackles')}</dt>
              <dd>{f.crackles ? (f.weakCrackles ? t('weakSignal') : t('clearSignal')) : t('notHeard')}</dd>
            </div>
          )}
          {shownPrompts.length > 0 && (
            <div style={{ gridColumn: '1 / -1' }}>
              <dt>{t('promptsShown')}</dt>
              <dd>{shownPrompts.map((id) => t(`promptName_${id}`)).join(', ')}</dd>
            </div>
          )}
          <div>
            <dt>{t('phone')}</dt>
            <dd>{record.phone || t('none')}</dd>
          </div>
          {record.symptoms && (
            <div style={{ gridColumn: '1 / -1' }}>
              <dt>{t('caregiverSaysShort')}</dt>
              <dd style={{ fontWeight: 600 }}>{record.symptoms}</dd>
            </div>
          )}
        </dl>

        {recs.length > 0 ? (
          <div className="recordings">
            <h2>{t('recordings')}</h2>
            {recs.map((r) => (
              <div key={r.spot}>
                <span>{r.spot}. {t(`spot${r.spot}`)}</span>
                <RecordingPlayer key={`${record.id}-${r.spot}`} id={record.id} spot={r.spot} label={t('spotN', { n: r.spot })} />
              </div>
            ))}
          </div>
        ) : (
          <p className="small">{t('noRecording')}</p>
        )}
      </div>

      <footer className="case-foot">
        {wa && (
          <a className="btn btn-pen" href={`https://wa.me/${wa}`} target="_blank" rel="noreferrer">{t('whatsapp')}</a>
        )}
        {record.phone && <a className="btn btn-line" href={`tel:${record.phone.replace(/\s+/g, '')}`}>{t('call')}</a>}
        <button type="button" className="btn btn-line" onClick={resolve} disabled={busy} style={{ marginLeft: 'auto' }}>
          {t('resolve')}
        </button>
        <span className="small" style={{ flexBasis: '100%', textAlign: 'right' }}>{error || t('resolveNote')}</span>
      </footer>
    </article>
  );
}

export default function Queue() {
  const { t, lang } = useLang();
  const [rows, setRows] = useState(null);
  const [error, setError] = useState('');
  const [updated, setUpdated] = useState(null);
  const [query, setQuery] = useState('');
  const [selected, setSelected] = useState(null);
  const caseRef = useRef(null);

  const load = useCallback(async () => {
    try {
      const data = await getPatients();
      setRows(withBiomarkers(Array.isArray(data) ? data : []));
      setUpdated(new Date());
      setError('');
    } catch (err) {
      setError(err.code === 'http-401' ? 'access' : err.message);
      setRows((r) => r ?? []);
    }
  }, []);

  useEffect(() => {
    load();
    const id = setInterval(load, POLL_MS);
    return () => clearInterval(id);
  }, [load]);

  const lanes = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = (rows || [])
      .filter((r) => !q || `${r.name} ${r.location || ''}`.toLowerCase().includes(q))
      .sort(queueSort);
    return Object.fromEntries(LANES.map((b) => [b, list.filter((r) => bandOf(r.risk_level, r.diagnosis) === b)]));
  }, [rows, query]);

  const all = LANES.flatMap((b) => lanes[b]);
  const current = all.find((r) => r.id === selected) || null;

  const pick = (id) => {
    setSelected(id);
    if (window.matchMedia('(max-width: 900px)').matches) {
      setTimeout(() => caseRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }), 0);
    }
  };

  const resolved = (id) => {
    setRows((r) => r.filter((x) => x.id !== id));
    setSelected(null);
  };

  return (
    <div className="clinic">
      <ClinicNav meta={updated ? t('lastUpdated', { time: timeOf(updated, lang) }) : null} />
      {error && (
        <p className="banner" role="alert">
          {error === 'access' ? <>{t('codeLost')} <a href="/">{t('typeCodeAgain')}</a></> : t('serverError', { why: error })}
        </p>
      )}
      <div className="clinic-body">
        <section className="queue" aria-label={t('navQueue')}>
          <div className="queue-search">
            <input type="search" value={query} onChange={(e) => setQuery(e.target.value)} placeholder={t('search')} aria-label={t('search')} />
          </div>
          {rows === null && <p className="empty">{t('loading')}</p>}
          {rows !== null && rows.length === 0 && !error && <p className="empty">{t('emptyQueue')}</p>}
          {rows !== null && rows.length > 0 && all.length === 0 && <p className="empty">{t('noMatch')}</p>}
          {LANES.map((b) => lanes[b].length > 0 && (
            <div key={b} className={`lane ${b}`}>
              <h2><span>{t(`band_${b}`)}</span><span className="num">{lanes[b].length}</span></h2>
              {lanes[b].map((r) => {
                const months = recordAgeMonths(r);
                return (
                  <button key={r.id} type="button" className="lane-row" aria-current={r.id === selected} onClick={() => pick(r.id)}>
                    <span className="line1">
                      <b>{r.name}{months !== null ? `, ${shortAge(months)}` : ''}</b>
                      <span>{dateTimeShort(r.created_at, lang)}{r.location ? `, ${r.location}` : ''}</span>
                    </span>
                    <span className="line2">{assessmentText(r, lang, t).headline || r.diagnosis}</span>
                  </button>
                );
              })}
            </div>
          ))}
          {rows !== null && rows.length > 0 && <p className="small" style={{ padding: '12px 16px' }}>{t('queueNote')}</p>}
        </section>
        <div ref={caseRef}>
          {current ? <CaseView key={current.id} record={current} onResolved={resolved} /> : <p className="empty">{t('pickChild')}</p>}
        </div>
      </div>
    </div>
  );
}
