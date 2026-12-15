import Chest, { resultNotes } from '../../components/Chest';
import Prompts from './Prompts';
import { promptShown } from '../../lib/prompts';
import { useLang } from '../../lib/i18n';
import {
  CAREGIVER_CHIPS, DANGER_SIGNS, RECOUNT_KINDS, audioBreathingCheck, bandOf, findings, headlineFromAssessment,
  isFastBreathing, placeKey, spotStates, spotsWith, whatsappNumber,
} from '../../lib/imci';

function where(t, spots) {
  if (!spots.length) return '';
  const p = placeKey(spots);
  return p.key ? t(p.key) : spots.map((n) => t(`spot${n}`)).join(', ');
}

export default function ResultStep({
  child, firstName, ageMonths, bpm, danger, result, save, onSendAgain, onNextChild, onRecount, onRecordAgain, onPromptLog,
}) {
  const { t } = useLang();
  const bm = result.biomarkers || {};
  const band = bandOf(result.risk_level_output, result.preliminary_assessment);
  const f = findings(bm);
  const states = spotStates(bm);
  const notes = resultNotes(states, f.stridor, t);
  // Breathing rate from the recordings: shown beside the hand count, never used to classify.
  const audio = bm.audio_breathing;
  const ab = audioBreathingCheck(audio, ageMonths, bpm);
  // The engine's prompts replace the older recount and stridor notes when they carry the same message.
  const recount = RECOUNT_KINDS.includes(ab.kind) && !promptShown(result, 'breathing_recount');
  const stridorNote = f.stridor && !promptShown(result, 'stridor_listen');
  const noisy = (bm.spots || []).filter((s) => s.usable === false).map((s) => s.spot).sort();

  const chips = CAREGIVER_CHIPS.filter((c) => child.chips.includes(c.key)).map((c) => t(`chip_${c.key}`));
  const says = [...chips, child.notes.trim()].filter(Boolean).join(', ');
  const signs = DANGER_SIGNS.filter((d) => danger.includes(d.key)).map((d) => t(`short_${d.key}`));
  const headline = headlineFromAssessment(result.preliminary_assessment);

  const wa = whatsappNumber(child.phone);
  const waText = `${t('waMessage', { name: firstName })}${headline}`;

  return (
    <>
      <section className={`band ${band} flood-down`} aria-labelledby="band-word">
        <div className="band-top">
          <span>{child.name}</span>
          <span>{t('screeningAid')}</span>
        </div>
        <p className="band-word" id="band-word">{t(`band_${band}`)}</p>
        <h1>{headline}</h1>
      </section>

      <div className="result-grid">
        <div className="map-card">
          <Chest width={132} spots={f.analysed ? states : {}} stridor={f.stridor} notes={f.analysed ? notes : []} bg="var(--white)" aria={t('figureCaption')} />
        </div>
        <ul className="find-list" style={{ background: 'var(--paper)' }}>
          {f.analysed ? (
            <>
              <li><b>{t('crackles')}</b><span>{f.crackles ? where(t, spotsWith(bm, 'crackles')) || t('possible') : t('notHeard')}{f.weakCrackles && ` · ${t('weakSignal')}`}</span></li>
              <li><b>{t('wheeze')}</b><span>{f.wheeze ? where(t, spotsWith(bm, 'wheeze')) || t('possible') : t('notHeard')}</span></li>
              <li>
                <b className={f.stridor ? 'alarm' : ''}>{t('stridor')}</b>
                <span>{f.stridor ? t('possible') : f.stridorChecked ? t('notHeard') : t('notChecked')}</span>
              </li>
            </>
          ) : (
            <li><b>{t('stepChest')}</b><span>{t('notRecorded')}</span></li>
          )}
        </ul>
      </div>

      <main className="phone-main" style={{ gap: 16, paddingTop: 18 }}>
        {result.explanation && <p style={{ fontSize: 16, lineHeight: 1.45 }}>{result.explanation}</p>}

        <dl className="facts">
          <div>
            <dt>{t('breathing')}</dt>
            <dd>
              {bpm
                ? t('breathingValue', { n: bpm, fast: isFastBreathing(ageMonths, bpm) ? t('fastShort') : t('notFastShort') })
                : t('notCounted')}
            </dd>
          </div>
          {audio && (
            <div>
              <dt>{t('audioBreathing')}</dt>
              <dd>{ab.rate !== null ? t(ab.rough ? 'audioRateRough' : 'audioRate', { n: ab.rate }) : t('audioNone')}</dd>
            </div>
          )}
          <div>
            <dt>{t('dangerSigns')}</dt>
            <dd>{signs.length ? signs.join(', ') : t('none')}</dd>
          </div>
          {says && (
            <div style={{ gridColumn: '1 / -1' }}>
              <dt>{t('caregiverSaysShort')}</dt>
              <dd>{says}</dd>
            </div>
          )}
          {noisy.length > 0 && (
            <div style={{ gridColumn: '1 / -1' }}>
              <dt>{noisy.map((n) => t('spotN', { n })).join(', ')}</dt>
              <dd>{t('spotNoisy')}</dd>
            </div>
          )}
        </dl>

        {recount && (
          <div className="note-line pink recount" role="status">
            <p>{t(ab.kind)}</p>
            {onRecount && <button type="button" className="btn btn-line btn-sm" onClick={onRecount}>{t('recountBtn')}</button>}
          </div>
        )}
        {f.weakCrackles && <p className="note-line">{t('weakCracklesNote')}</p>}
        {stridorNote && (
          <p className="note-line pink"><b>{t('stridorLead')}</b> {t('stridorRest')}</p>
        )}
        <Prompts result={result} onLog={onPromptLog} onRecount={onRecount} onRecordAgain={onRecordAgain} />
        {band === 'home' && <p className="note-line">{t('homeNote', { name: firstName })}</p>}
        {band === 'refer' && <p className="note-line pink">{t('referNote')}</p>}
        {(result.notes || []).map((n) => <p key={n} className="small">{n}</p>)}
        {f.analysed && <p className="small">{t('accuracyNote')}</p>}
        {ab.rate !== null && <p className="small">{t('audioLimits')}</p>}

        <p className={`save-line ${save.state === 'failed' ? 'bad' : save.state === 'saved' ? 'good' : ''}`} aria-live="polite">
          {save.state === 'saving' && t('saving')}
          {save.state === 'saved' && t('saved')}
          {save.state === 'failed' && (
            <>
              <span>{t('saveFailed', { why: save.why })}</span>
              <button type="button" className="btn btn-line btn-sm" onClick={onSendAgain}>{t('sendAgain')}</button>
            </>
          )}
        </p>
      </main>

      <footer className="phone-foot two">
        {wa ? (
          <a className="btn btn-line" href={`https://wa.me/${wa}?text=${encodeURIComponent(waText)}`} target="_blank" rel="noreferrer">
            {t('messageCaregiver')}
          </a>
        ) : <span />}
        <button type="button" className="btn btn-pen" onClick={onNextChild}>{t('nextChildBtn')}</button>
      </footer>
    </>
  );
}
