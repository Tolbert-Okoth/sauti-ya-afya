import { useCallback, useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useLang } from '../../lib/i18n';
import { analyseChild, wakeEngine } from '../../lib/engine';
import { savePatient } from '../../lib/api';
import { saveVisit } from '../../lib/history';
import {
  DANGER_SIGNS, ageInMonths, bandOf, fastBreathingCutoff, headlineFromAssessment, isFastBreathing,
  placeSpots, shortAge, symptomText,
} from '../../lib/imci';
import ChildStep from './ChildStep';
import BreathsStep from './BreathsStep';
import DangerStep from './DangerStep';
import ListenStep from './ListenStep';
import AnalysingStep from './AnalysingStep';
import ResultStep from './ResultStep';

// Stored in English whatever the screen language, because the clinic queue reads the band from it.
const SEVERE_DIAGNOSIS = 'Severe illness - refer urgently';

const newId = () => (crypto.randomUUID ? crypto.randomUUID() : `v${Date.now()}${Math.random().toString(16).slice(2)}`);

const emptyChild = () => ({
  name: '', dob: '', phone: '', county: localStorage.getItem('sauti.county') || '', chips: [], notes: '',
});

export default function Visit() {
  const { t } = useLang();
  const navigate = useNavigate();
  const [step, setStep] = useState('child');
  const [child, setChild] = useState(emptyChild);
  const [bpm, setBpm] = useState(null);
  const [danger, setDanger] = useState([]);
  const [recordings, setRecordings] = useState({});
  const [stage, setStage] = useState('sending');
  const [analysisError, setAnalysisError] = useState(null);
  const [result, setResult] = useState(null);
  const [save, setSave] = useState({ state: 'idle', why: '' });
  const [visitId] = useState(newId);
  const abortRef = useRef(null);
  const savedRef = useRef(null);

  useEffect(() => { wakeEngine(); }, []);
  useEffect(() => { window.scrollTo(0, 0); }, [step]);
  useEffect(() => () => abortRef.current?.abort(), []);

  const ageMonths = ageInMonths(child.dob);
  const firstName = child.name.trim().split(/\s+/)[0] || t('newChild');
  const title = child.name.trim() ? `${child.name.trim()}${ageMonths !== null ? `, ${shortAge(ageMonths)}` : ''}` : t('newChild');
  const right = bpm ? t('countDone', { n: bpm }) : `${t('breathing')} ${t('notCounted')}`;
  const positions = [1, 2, 3, 4].filter((n) => recordings[n]);

  const persist = useCallback(async (res, record, audios) => {
    const band = bandOf(res.risk_level_output, res.preliminary_assessment);
    const visit = {
      id: visitId,
      at: new Date().toISOString(),
      name: child.name.trim(),
      ageMonths,
      band,
      summary: headlineFromAssessment(res.preliminary_assessment),
      sent: false,
      pending: record,
    };
    saveVisit(visit);
    savedRef.current = { visit, record, audios };
    setSave({ state: 'saving', why: '' });
    try {
      const saved = await savePatient(record, audios);
      saveVisit({ ...visit, sent: true, serverId: saved?.id ?? null, pending: null });
      setSave({ state: 'saved', why: '' });
    } catch (err) {
      setSave({ state: 'failed', why: err.message });
    }
  }, [visitId, child.name, ageMonths]);

  const buildRecord = (res) => ({
    name: child.name.trim(),
    ageLabel: ageMonths !== null ? shortAge(ageMonths) : '',
    dob: child.dob,
    county: child.county,
    phone: child.phone.trim(),
    symptoms: symptomText(child.notes, child.chips, danger),
    diagnosis: res.preliminary_assessment,
    risk: res.risk_level_output,
    biomarkers: res.biomarkers,
  });

  const runAnalysis = async () => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setAnalysisError(null);
    setStage('sending');
    setStep('analysing');
    try {
      const raw = await analyseChild({
        recordings: positions.map((n) => recordings[n]),
        symptoms: symptomText(child.notes, child.chips, danger),
        ageMonths,
        breathsPerMinute: bpm,
        onStage: setStage,
        signal: controller.signal,
      });
      if (controller.signal.aborted) return;
      const res = {
        ...raw,
        biomarkers: { ...placeSpots(raw.biomarkers || {}, positions), client: 'v2', recorded_spots: positions },
      };
      setResult(res);
      setStep('result');
      persist(res, buildRecord(res), positions.map((n) => ({ spot: n, ...recordings[n] })));
    } catch (err) {
      if (err.name === 'AbortError') return;
      setAnalysisError(err.message);
    }
  };

  const referNow = () => {
    const general = DANGER_SIGNS.filter((d) => danger.includes(d.key));
    const res = {
      preliminary_assessment: SEVERE_DIAGNOSIS,
      risk_level_output: 'High',
      explanation: t('dangerSummary', { signs: general.map((d) => t(`short_${d.key}`)).join(', ') }),
      notes: [],
      biomarkers: {
        danger_signs: general.map((d) => d.engine),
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
      const saved = await savePatient(s.record, s.audios);
      saveVisit({ ...s.visit, sent: true, serverId: saved?.id ?? null, pending: null });
      setSave({ state: 'saved', why: '' });
    } catch (err) {
      setSave({ state: 'failed', why: err.message });
    }
  };

  const cancelAnalysis = () => {
    abortRef.current?.abort();
    setStep('listen');
  };

  let body;
  if (step === 'child') {
    body = <ChildStep child={child} setChild={setChild} onNext={() => setStep('breaths')} onBack={() => navigate('/today')} />;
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
        danger={danger}
        setDanger={setDanger}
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
        onAnalyse={runAnalysis}
        onBack={() => setStep('danger')}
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
        onRetry={runAnalysis}
        onBackToSpots={cancelAnalysis}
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
        onNextChild={() => navigate('/today')}
      />
    );
  }

  return <div className="phone">{body}</div>;
}
