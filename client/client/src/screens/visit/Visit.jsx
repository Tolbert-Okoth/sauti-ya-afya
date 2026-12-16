import { useCallback, useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useLang } from '../../lib/i18n';
import { analyseChild, wakeEngine } from '../../lib/engine';
import { checkAccess, deletePatient, savePatient, sendPromptEvents } from '../../lib/api';
import { clearAccessCode, getAccessCode, getAccessInfo, setAccessInfo } from '../../lib/access';
import { parseDays, placePrompts, promptEvent } from '../../lib/prompts';
import { saveVisit } from '../../lib/history';
import {
  ageInMonths, bandOf, fastBreathingCutoff, headlineFromAssessment, isFastBreathing, oxygenLow, parseSpo2,
  placeSpots, referSigns, shortAge, symptomText,
} from '../../lib/imci';
import ChildStep from './ChildStep';
import BreathsStep from './BreathsStep';
import DangerStep from './DangerStep';
import ListenStep from './ListenStep';
import CoughStep from './CoughStep';
import AnalysingStep from './AnalysingStep';
import ResultStep from './ResultStep';

// Stored in English whatever the screen language, because the clinic queue reads the band from it.
const SEVERE_DIAGNOSIS = 'Severe illness - refer urgently';
const SEVERE_PNEUMONIA_DIAGNOSIS = 'Severe pneumonia signs - refer urgently';
const YOUNG_INFANT_DIAGNOSIS = 'Young infant: possible serious infection - refer urgently';

const newId = () => (crypto.randomUUID ? crypto.randomUUID() : `v${Date.now()}${Math.random().toString(16).slice(2)}`);

const emptyChild = () => ({
  name: '', dob: '', phone: '', county: localStorage.getItem('sauti.county') || '', chips: [], notes: '', coughDays: '',
});

export default function Visit() {
  const { t } = useLang();
  const navigate = useNavigate();
  const [step, setStep] = useState('child');
  const [child, setChild] = useState(emptyChild);
  const [bpm, setBpm] = useState(null);
  const [danger, setDanger] = useState([]);
  const [spo2Text, setSpo2Text] = useState('');
  const [cough, setCough] = useState(null);
  // Whether the server keeps recordings (and for how long), from the access check; refreshed on each visit.
  const [saving, setSaving] = useState(getAccessInfo);
  const [recordings, setRecordings] = useState({});
  // The caregiver's agreement to keep the recordings. Off by default: without it only the result is saved.
  const [keepRecordings, setKeepRecordings] = useState(false);
  const [stage, setStage] = useState('sending');
  const [analysisError, setAnalysisError] = useState(null);
  const [result, setResult] = useState(null);
  const [save, setSave] = useState({ state: 'idle', why: '' });
  const [visitId] = useState(newId);
  const [recounting, setRecounting] = useState(false);
  const serverIdRef = useRef(null);
  const abortRef = useRef(null);
  const savedRef = useRef(null);
  // Prompt log for this visit (shown / acted / dismissed). The record saved after each analysis carries the log so
  // far; later entries are appended on the server. syncedRef: how many entries the server record already has.
  const promptLogRef = useRef([]);
  const syncedRef = useRef(0);
  const flushingRef = useRef(false);

  useEffect(() => { wakeEngine(); }, []);
  useEffect(() => {
    const code = getAccessCode();
    if (!code) return;
    checkAccess(code).then((answer) => { setAccessInfo(answer); setSaving(getAccessInfo()); }).catch(() => {});
  }, []);
  useEffect(() => { window.scrollTo(0, 0); }, [step]);
  useEffect(() => () => abortRef.current?.abort(), []);

  const ageMonths = ageInMonths(child.dob);
  const firstName = child.name.trim().split(/\s+/)[0] || t('newChild');
  const title = child.name.trim() ? `${child.name.trim()}${ageMonths !== null ? `, ${shortAge(ageMonths)}` : ''}` : t('newChild');
  const right = bpm ? t('countDone', { n: bpm }) : `${t('breathing')} ${t('notCounted')}`;
  const positions = [1, 2, 3, 4].filter((n) => recordings[n]);
  const spo2 = parseSpo2(spo2Text);
  const coughDays = child.chips.includes('cough') ? parseDays(child.coughDays) : null;
  const keep = keepRecordings && saving.saving;

  const flushPromptLog = useCallback(async () => {
    const id = serverIdRef.current;
    const upto = promptLogRef.current.length;
    if (id === null || syncedRef.current >= upto || flushingRef.current) return;
    flushingRef.current = true;
    try {
      await sendPromptEvents(id, promptLogRef.current.slice(syncedRef.current, upto));
      if (serverIdRef.current === id) syncedRef.current = Math.max(syncedRef.current, upto);
    } catch { /* kept on the phone; sent with the next entry */ } finally {
      flushingRef.current = false;
    }
    if (serverIdRef.current === id && syncedRef.current < promptLogRef.current.length) flushPromptLog();
  }, []);

  const logPrompt = useCallback((p, event, value) => {
    promptLogRef.current.push(promptEvent(p, event, value));
    flushPromptLog();
  }, [flushPromptLog]);

  // replace: a re-analysis after a recount saves the new result and removes the first record from the clinic list.
  const persist = useCallback(async (res, record, audios, replace = false) => {
    const band = bandOf(res.risk_level_output, res.preliminary_assessment);
    const visit = {
      id: visitId,
      at: new Date().toISOString(),
      name: child.name.trim(),
      ageMonths,
      band,
      summary: headlineFromAssessment(res.preliminary_assessment),
      assessment: res.preliminary_assessment,
      sent: false,
      pending: record,
    };
    saveVisit(visit);
    savedRef.current = { visit, record, audios, keep };
    setSave({ state: 'saving', why: '' });
    try {
      const saved = await savePatient(record, audios, keep);
      const old = serverIdRef.current;
      serverIdRef.current = saved?.id ?? null;
      syncedRef.current = record.biomarkers?.prompt_log?.length ?? 0;
      flushPromptLog();
      saveVisit({ ...visit, sent: true, serverId: saved?.id ?? null, pending: null });
      setSave({ state: 'saved', why: '' });
      if (replace && old && old !== saved?.id) deletePatient(old).catch(() => {});
    } catch (err) {
      setSave({ state: 'failed', why: err.message, access: err.code === 'http-401' });
    }
  }, [visitId, child.name, ageMonths, flushPromptLog, keep]);

  const buildRecord = (res) => ({
    name: child.name.trim(),
    ageLabel: ageMonths !== null ? shortAge(ageMonths) : '',
    dob: child.dob,
    county: child.county,
    phone: child.phone.trim(),
    symptoms: symptomText(child.notes, child.chips, danger, ageMonths),
    diagnosis: res.preliminary_assessment,
    risk: res.risk_level_output,
    biomarkers: {
      ...res.biomarkers,
      ...(res.prompts_version ? {
        prompts: {
          version: res.prompts_version,
          shown: (res.prompts || []).map((p) => p.id),
          not_shown: (res.prompts_not_shown || []).map((p) => p.id),
        },
      } : {}),
      explanation: res.explanation || '',
      ...(Number.isInteger(coughDays) ? { cough_days: coughDays } : {}),
      ...(cough ? { cough_recorded: true } : {}),
      // How each chest spot was recorded (microphone, browser settings), kept even when the audio is not.
      ...(positions.some((n) => recordings[n]?.capture) ? {
        capture: positions.map((n) => ({ spot: n, ...(recordings[n]?.capture || { input: 'unknown' }) })),
      } : {}),
      prompt_log: promptLogRef.current.slice(),
    },
  });

  // count: the breathing count to send (a recount passes the new one before state has updated). Any new
  // analysis in the same visit (a recount, or recording again) replaces the record already sent to the clinic.
  const runAnalysis = async (count = bpm) => {
    const replace = serverIdRef.current !== null;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setAnalysisError(null);
    setStage('sending');
    setStep('analysing');
    try {
      const raw = await analyseChild({
        recordings: positions.map((n) => recordings[n]),
        symptoms: symptomText(child.notes, child.chips, danger, ageMonths),
        ageMonths,
        breathsPerMinute: count,
        coughDays,
        spo2,
        cough: child.chips.includes('cough') ? cough : null,
        onStage: setStage,
        signal: controller.signal,
      });
      if (controller.signal.aborted) return;
      const res = {
        ...raw,
        biomarkers: { ...placeSpots(raw.biomarkers || {}, positions), client: 'v2', recorded_spots: positions },
        prompts: placePrompts(raw.prompts, positions),
        prompts_not_shown: placePrompts(raw.prompts_not_shown, positions),
      };
      setResult(res);
      setStep('result');
      persist(res, buildRecord(res), positions.map((n) => ({ spot: n, ...recordings[n] })), replace);
    } catch (err) {
      if (err.name === 'AbortError') return;
      setAnalysisError({ kind: err.kind || 'other', message: err.message, problem: err.problem || null });
    }
  };

  // Referral before recording: general danger signs, grunting, low oxygen, young-infant signs under 2 months.
  // Stored in English (the clinic band reads the assessment); the explanation lists the signs in English too.
  const referNow = () => {
    const signs = referSigns(danger, ageMonths);
    const low = oxygenLow(spo2) === true;
    const names = [...signs.map((d) => d.phrase), ...(low ? [`oxygen saturation ${spo2}%`] : [])];
    const general = signs.some((d) => d.general);
    const infantOnly = !general && !low && signs.every((d) => d.infant);
    const res = {
      preliminary_assessment: general ? SEVERE_DIAGNOSIS : infantOnly ? YOUNG_INFANT_DIAGNOSIS : SEVERE_PNEUMONIA_DIAGNOSIS,
      risk_level_output: 'High',
      explanation: `Referred before recording: ${names.join(', ')}.`,
      notes: [],
      biomarkers: {
        danger_signs: [...signs.map((d) => d.engine), ...(low ? ['low_oxygen'] : [])],
        spo2,
        oxygen_low: oxygenLow(spo2),
        age_months: ageMonths,
        breaths_per_minute: bpm,
        fast_breathing_cutoff: ageMonths !== null ? fastBreathingCutoff(ageMonths) : null,
        fast_breathing: bpm && ageMonths !== null ? isFastBreathing(ageMonths, bpm) : null,
        client: 'v2',
        recorded: false,
      },
    };
    setResult(res);
    setStep('result');
    persist(res, buildRecord(res), []);
  };

  const sendAgain = async () => {
    const s = savedRef.current;
    if (!s) return;
    setSave({ state: 'saving', why: '' });
    try {
      const saved = await savePatient(s.record, s.audios, s.keep);
      serverIdRef.current = saved?.id ?? null;
      syncedRef.current = s.record.biomarkers?.prompt_log?.length ?? 0;
      flushPromptLog();
      saveVisit({ ...s.visit, sent: true, serverId: saved?.id ?? null, pending: null });
      setSave({ state: 'saved', why: '' });
    } catch (err) {
      setSave({ state: 'failed', why: err.message, access: err.code === 'http-401' });
    }
  };

  // The engine or server refused the access code: forget it and go back to the first screen to type it again.
  const accessLost = () => {
    abortRef.current?.abort();
    clearAccessCode();
    try { sessionStorage.setItem('sauti.access.lost', '1'); } catch { /* fine */ }
    navigate('/');
  };

  const cancelAnalysis = () => {
    abortRef.current?.abort();
    setStep('listen');
  };

  let body;
  if (step === 'child') {
    body = <ChildStep child={child} setChild={setChild} onNext={() => setStep('breaths')} onBack={() => navigate('/today')} />;
  } else if (step === 'breaths' && recounting) {
    // Recount asked for by the result screen: the new count replaces the old one and the same recordings are
    // analysed again, so the IMCI classification uses the recount. Skipping keeps the first result.
    body = (
      <BreathsStep
        name={firstName}
        ageMonths={ageMonths}
        initial={null}
        recount
        onDone={(n) => {
          setRecounting(false);
          if (n === null) { setStep('result'); return; }
          setBpm(n);
          runAnalysis(n);
        }}
        onBack={() => { setRecounting(false); setStep('result'); }}
      />
    );
  } else if (step === 'breaths') {
    body = (
      <BreathsStep
        name={firstName}
        ageMonths={ageMonths}
        initial={bpm}
        onDone={(n) => { setBpm(n); setStep('danger'); }}
        onBack={() => setStep('child')}
      />
    );
  } else if (step === 'danger') {
    body = (
      <DangerStep
        title={title}
        right={right}
        firstName={firstName}
        ageMonths={ageMonths}
        danger={danger}
        setDanger={setDanger}
        spo2Text={spo2Text}
        setSpo2Text={setSpo2Text}
        onNext={() => setStep('listen')}
        onReferNow={referNow}
        onBack={() => setStep('breaths')}
      />
    );
  } else if (step === 'listen') {
    body = (
      <ListenStep
        title={title}
        right={right}
        firstName={firstName}
        recordings={recordings}
        setRecordings={setRecordings}
        keep={keepRecordings}
        setKeep={setKeepRecordings}
        saving={saving}
        onAnalyse={() => (child.chips.includes('cough') ? setStep('cough') : runAnalysis())}
        onBack={() => setStep('danger')}
      />
    );
  } else if (step === 'cough') {
    body = (
      <CoughStep
        title={title}
        right={right}
        firstName={firstName}
        cough={cough}
        setCough={setCough}
        onAnalyse={() => runAnalysis()}
        onBack={() => setStep('listen')}
      />
    );
  } else if (step === 'analysing') {
    const spots = Object.fromEntries(positions.map((n) => [n, 'done']));
    body = (
      <AnalysingStep
        firstName={firstName}
        count={positions.length}
        spots={spots}
        stage={stage}
        error={analysisError}
        onCancel={cancelAnalysis}
        onRetry={() => runAnalysis()}
        onBackToSpots={cancelAnalysis}
        onRecordAgain={() => { setRecordings({}); setAnalysisError(null); setStep('listen'); }}
        onAccessLost={accessLost}
      />
    );
  } else {
    body = (
      <ResultStep
        child={child}
        firstName={firstName}
        ageMonths={ageMonths}
        bpm={bpm}
        danger={danger}
        result={result}
        save={save}
        onSendAgain={sendAgain}
        onAccessLost={accessLost}
        onNextChild={() => navigate('/today')}
        onRecount={result?.biomarkers?.recorded === false ? null : () => { setRecounting(true); setStep('breaths'); }}
        onRecordAgain={result?.biomarkers?.recorded === false ? null : () => setStep('listen')}
        onPromptLog={logPrompt}
      />
    );
  }

  return <div className="phone">{body}</div>;
}
