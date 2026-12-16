import { useEffect, useRef, useState } from 'react';
import { useLang } from '../../lib/i18n';
import { followUp, parseDays, promptDetailKey, promptText, promptWhy } from '../../lib/prompts';

// The engine's health-worker prompts (at most 3). Each card has one action and a "Not now"; what the health
// worker does is logged (shown, acted, dismissed). Prompts never change the band or the referral above.
function Card({ p, onAct, onDismiss, onRecount, onRecordAgain }) {
  const { t, lang } = useLang();
  const [days, setDays] = useState('');
  const [done, setDone] = useState(null);
  const { text, draft } = promptText(p, lang);
  const detail = promptDetailKey(p, lang);
  const where = p.spots?.length ? p.spots.map((n) => t('spotN', { n })).join(', ') : '';

  if (done) return <li className="prompt-card done"><p className="small">{t(done === 'acted' ? 'promptDoneNote' : 'promptLaterNote')}</p></li>;

  const act = (value) => { onAct(p, value); setDone('acted'); };
  let action = <button type="button" className="btn btn-line btn-sm" onClick={() => act()}>{t('promptDone')}</button>;
  if (p.id === 'breathing_recount' && onRecount) {
    action = <button type="button" className="btn btn-line btn-sm" onClick={() => { onAct(p); onRecount(); }}>{t('recountBtn')}</button>;
  } else if (p.id === 'record_again_chest' && onRecordAgain) {
    action = <button type="button" className="btn btn-line btn-sm" onClick={() => { onAct(p); onRecordAgain(); }}>{t('recordAgainBtn')}</button>;
  } else if (p.answer === 'days') {
    const n = parseDays(days);
    action = (
      <form className="prompt-days" onSubmit={(e) => { e.preventDefault(); if (n !== null) act(n); }}>
        <label>
          <span className="small">{t('coughDaysLabel')}</span>
          <input className="days-input" inputMode="numeric" pattern="[0-9]*" maxLength={3} value={days} onChange={(e) => setDays(e.target.value)} />
        </label>
        <button type="submit" className="btn btn-line btn-sm" disabled={n === null}>{t('promptSave')}</button>
      </form>
    );
  }

  return (
    <li className={`prompt-card${p.id === 'stridor_listen' ? ' pink' : ''}`}>
      <p className="prompt-text">
        {text}
        {where && <> <b>({where})</b></>}
      </p>
      {detail && <p className="small">{detail.key ? t(detail.key) : detail.text}</p>}
      <p className="small">
        {t('promptWhy')} {promptWhy(p, lang)}
        {draft && <> {t('promptSwDraft')}</>}
        {p.validated === false && <> <b>{t('promptNotValidated')}</b></>}
      </p>
      <div className="prompt-actions">
        {action}
        <button type="button" className="btn btn-quiet btn-sm" onClick={() => { onDismiss(p); setDone('dismissed'); }}>{t('promptNotNow')}</button>
      </div>
    </li>
  );
}

export default function Prompts({ result, onLog, onRecount, onRecordAgain }) {
  const { t } = useLang();
  const [extra, setExtra] = useState([]);
  const logged = useRef(new Set());
  const list = [...(result.prompts || []), ...extra];

  // Log each prompt once as shown, the first time it is on screen.
  useEffect(() => {
    for (const p of list) {
      if (!logged.current.has(p.id)) {
        logged.current.add(p.id);
        onLog(p, 'shown');
      }
    }
  });

  if (!list.length) return null;
  const onAct = (p, value) => {
    onLog(p, 'acted', value);
    const f = followUp(result, p.id, value);
    if (f && !list.some((q) => q.id === f.id)) setExtra((x) => [...x, f]);
  };
  return (
    <section className="prompts" aria-labelledby="prompts-h">
      <h2 id="prompts-h">{t('promptsTitle')}</h2>
      <ul>
        {list.map((p) => (
          <Card key={p.id} p={p} onAct={onAct} onDismiss={(q) => onLog(q, 'dismissed')} onRecount={onRecount} onRecordAgain={onRecordAgain} />
        ))}
      </ul>
      <p className="small">{t('promptsNote')}</p>
    </section>
  );
}
