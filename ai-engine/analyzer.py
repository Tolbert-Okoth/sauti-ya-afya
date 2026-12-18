import logging
import os

# 🚀 FORCE SINGLE THREADING (Render free tier)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import re
from collections import Counter

import numpy as np
import torch
from torchvision import models

import audio_pipeline as ap
import breathing
import calibration as cal
import chest_check
import cough as cg
import prompts as hp
import imci
import model_store

torch.set_num_threads(1)

ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
# Weights are not in git: model_store finds them locally or downloads them from the private model store.
MODEL_FILE = os.environ.get("MODEL_FILE", "sauti_mobilenet_v8.pth")
MODEL_PATH = model_store.fetch(MODEL_FILE)
# Calibration files stay in the repository, next to the code.
CALIBRATION_PATH = os.path.join(ENGINE_DIR, cal.calibration_path(MODEL_FILE))
CLASSES = ['Asthma', 'Normal', 'Pneumonia']
DEFAULT_THRESHOLD = 0.75
MIN_THRESHOLD, MAX_THRESHOLD = 0.5, 0.99
DISCLAIMER = "AI Analysis Only. Consult a Doctor."
# The model detects audible sound patterns; the class names are kept for API compatibility.
SOUND_FINDING = {"Asthma": "wheeze", "Normal": "normal", "Pneumonia": "crackles", "Stridor": "stridor"}
# Front end per checkpoint pipeline version: v4 = 8-bit 224x224 image (v7), v5 = 25+64 ms float input (v8),
# v6 = 25+128 ms float input (v9).
FRONT_ENDS = {4: ap.window_tensor, 5: ap.window_tensor_v5, 6: ap.window_tensor_v6}
MULTILABEL_OUTPUTS = ["crackle", "wheeze", "stridor"]


class RecordingUnusable(Exception):
    """The recording cannot be analysed; the health worker should record again.

    problem: what was wrong, as a fixed code the app turns into advice in its own language:
    "short", "quiet", "loud" (clipped), "noise", "not_chest" or "unreadable" (the file could not be decoded)."""
    reason = "unusable"

    def __init__(self, message="", problem="unreadable"):
        super().__init__(message)
        self.problem = problem


class NotChestRecording(RecordingUnusable):
    """The recording does not sound like it was made on the chest (cough, voice, crying or breathing in the air)."""
    reason = "not_chest"

    def __init__(self, message="", problem="not_chest"):
        super().__init__(message, problem)


NOT_CHEST_MESSAGE = ("This does not sound like a chest recording (it sounds like coughing, talking or crying "
                     "recorded in the air). Press the phone firmly on the chest, wait until the child is calm "
                     "and not coughing, and record again.")
# Not-a-chest-recording check (chest_check.py + chest_check.json); CHEST_CHECK=off skips it.
CHEST_CHECK = None if os.environ.get("CHEST_CHECK", "on").lower() == "off" else chest_check.load()


# ---------------------------------------------------------------------------
# 🧠 MODEL (fails loudly: a missing or mismatched model must never look like "Low risk")
# ---------------------------------------------------------------------------
def _load_model(path):
    if not os.path.exists(path):
        raise RuntimeError(f"Model file not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    version = checkpoint.get("pipeline_version")
    if version not in FRONT_ENDS:
        raise RuntimeError(f"Model was trained with pipeline v{version}; this engine supports {sorted(FRONT_ENDS)}.")
    multilabel = checkpoint.get("output_type") == "sigmoid"
    if multilabel and checkpoint.get("outputs") != MULTILABEL_OUTPUTS:
        raise RuntimeError(f"Model outputs {checkpoint.get('outputs')} != {MULTILABEL_OUTPUTS}")
    if not multilabel and checkpoint.get("classes") != CLASSES:
        raise RuntimeError(f"Model classes {checkpoint.get('classes')} != {CLASSES}")
    net = models.mobilenet_v2(weights=None)
    n_out = len(MULTILABEL_OUTPUTS) if multilabel else len(CLASSES)
    net.classifier = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(net.last_channel, n_out))
    net.load_state_dict(checkpoint["state_dict"])
    net.eval()
    return net, checkpoint.get("metrics", {}), FRONT_ENDS[version], multilabel


print("🔄 Loading Medical Brain...")
model, MODEL_METRICS, window_tensor, MULTILABEL = _load_model(MODEL_PATH)
# Calibration + thresholds fitted on validation children by calibrate.py (<model>.calibration.json).
# Refuses to start if the file is missing or was fitted for another model file.
CALIBRATION = cal.load(MODEL_PATH, calibration_file=CALIBRATION_PATH)
if cal.is_multilabel(CALIBRATION) != MULTILABEL:
    raise RuntimeError("Calibration file and model disagree on the output type. Re-run the calibration script.")
RECORDING_THRESHOLDS = {k: CALIBRATION["recording_thresholds"][k] for k in ("crackle", "wheeze")}
NORMAL_LOW_MIN = CALIBRATION["normal_low_min"]
# Stridor (v8 only): calibrated stridor score at or above this flags "possible stridor" (urgent referral pathway).
# Chosen on validation to flag at most 1% of recordings without stridor; stridor is rare in SPRSound, so its
# detection is NOT validated (see benchmarks/retrain_v8.json).
STRIDOR_THRESHOLD = CALIBRATION["recording_thresholds"].get("stridor") if MULTILABEL else None
# Optional wheeze source: the calibration may say that the wheeze score comes from another (3-class) model, e.g.
# v7's Asthma probability, while this model gives crackles and stridor. Both models then run on every window.
WHEEZE_SOURCE = None
if MULTILABEL and CALIBRATION.get("wheeze_from"):
    _wf = CALIBRATION["wheeze_from"]
    _wf_path = model_store.fetch(_wf["model"])
    if cal.sha256(_wf_path) != _wf["model_sha256"]:
        raise RuntimeError(f"Wheeze model {_wf['model']} is missing or is not the file the calibration was fitted with.")
    _net, _, _wt, _ml = _load_model(_wf_path)
    if _ml or _wf.get("output") not in CLASSES:
        raise RuntimeError("The wheeze model must be a 3-class model and name its wheeze class.")
    WHEEZE_SOURCE = (_net, _wt, CLASSES.index(_wf["output"]))
# Cough detector (phone microphone, optional cough recording per child). Prompts only: it never changes the
# IMCI classification or the risk level. Its threshold was chosen on validation people (train_cough.py).
COUGH_MODEL_PATH = model_store.fetch(os.environ.get("COUGH_MODEL_FILE", "sauti_cough_v1.pth"))
cough_model, _cough_ck = cg.load_model(COUGH_MODEL_PATH)
COUGH_THRESHOLD = float(_cough_ck["threshold"])
print(f"✅ Model loaded: {os.path.basename(MODEL_PATH)} ({'separate crackle/wheeze/stridor outputs' if MULTILABEL else '3 classes'}, "
      f"{CALIBRATION['method']} calibration, thresholds {CALIBRATION['recording_thresholds']}"
      f"{', wheeze from ' + CALIBRATION['wheeze_from']['model'] if WHEEZE_SOURCE else ''})")


# ---------------------------------------------------------------------------
# 🔬 DSP HEURISTICS — informational flags only, they never change probabilities.
# Thresholds are unvalidated and are kept for clinician context.
# ---------------------------------------------------------------------------
def count_transients_tkeo(y, block_size=320):
    """Teager-Kaiser energy bursts (crackle-like explosive events)."""
    if np.max(np.abs(y)) < 1e-6:
        return 0
    tkeo = np.abs(y[1:-1] ** 2 - y[:-2] * y[2:])
    thresh = np.mean(tkeo) * 8.0
    n_blocks = len(tkeo) // block_size
    blocks = tkeo[:n_blocks * block_size].reshape(n_blocks, block_size).max(axis=1)
    return int(np.sum(blocks > thresh))


def dsp_features(w):
    """Computed on a peak-normalised copy so results don't depend on volume."""
    y = w / (np.max(np.abs(w)) + 1e-9)
    spectrum = np.abs(np.fft.rfft(y)) + 1e-10
    freqs = np.fft.rfftfreq(len(y), 1 / ap.SAMPLE_RATE)
    centroid = float(np.sum(freqs * spectrum) / np.sum(spectrum))
    bandwidth = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * spectrum) / np.sum(spectrum)))
    flatness = float(np.exp(np.mean(np.log(spectrum))) / np.mean(spectrum))
    zcr = float(np.count_nonzero(np.diff(y > 0)) / len(y))
    return {"zcr": zcr, "centroid": centroid, "bandwidth": bandwidth,
            "flatness": flatness, "transients": count_transients_tkeo(y)}


def dsp_flags(f):
    flags = []
    if 600 < f["centroid"] < 2500 and f["bandwidth"] < 1000 and f["flatness"] < 0.25 and f["transients"] < 2:
        flags.append("wheeze_like")
    if f["transients"] >= 5 and f["flatness"] < 0.42 and f["zcr"] <= 0.18:
        flags.append("crackle_like")
    return flags


# ---------------------------------------------------------------------------
# 🏥 SYMPTOMS — English + Kiswahili, negation-aware. Symptoms never change the
# acoustic probabilities; WHO/IMCI danger signs escalate the risk level.
# ---------------------------------------------------------------------------
SYMPTOM_PATTERNS = {
    "fever": r"fever|feverish|febrile|hot body|homa",
    "cough": r"cough\w*|kikohozi|kukohoa|anakohoa",
    "difficulty_breathing": r"short(ness)? of breath|breathless\w*|(difficult\w*|trouble|hard|fast|rapid|labou?red) (in )?breathing|"
                            r"kupumua kwa shida|shida ya kupumua|kupumua haraka|anapumua (kwa )?shida",
    "wheeze": r"wheez\w*|whistl\w*|mluzi|miluzi",
    "chest_pain": r"chest pain|pain in (the )?chest|maumivu ya kifua",
    "chest_tightness": r"tight\w*( chest)?|kifua kubana|kubana kifua",
    "crackles": r"crackl\w*",
}
DANGER_SIGN_PATTERNS = {
    "unable_to_drink_or_breastfeed": r"(unable|can'?t|cannot|not able) to (drink|feed|breastfeed)|hawezi kunywa|hawezi kunyonya",
    "vomits_everything": r"vomit\w* everything|anatapika kila kitu",
    # "coughing fits" is a cough pattern, not convulsions
    "convulsions": r"convuls\w*|seizure\w*|(?<!coughing )(?<!cough )fits?\b|degedege",
    "lethargic_or_unconscious": r"letharg\w*|unconscious|not (waking|responsive)|amelegea|hana fahamu",
    "chest_indrawing": r"(chest|lower chest|subcostal) (wall )?in-?drawing|indrawing|retraction\w*",
    "stridor": r"stridor",
    "cyanosis": r"cyanos\w*|blue (lips|skin|tongue)|midomo ya bluu",
    "grunting": r"grunt\w*",
    # Young infant signs (imci.YOUNG_INFANT_SIGNS); they only change the result under 2 months.
    "not_feeding_well": r"not feeding well|feeding poorly|poor feeding|hanyonyi vizuri",
    "moves_only_when_stimulated": r"moves? only when stimulated|anasonga tu akiguswa",
    "abnormal_temperature": r"(abnormal|low) (body )?temperature|hypotherm\w*",
}
NEGATION = re.compile(r"\b(no|not|without|denies|denied|absent|negative for|hakuna|hana|bila|si)\b")


def parse_symptoms(text):
    """Returns (present_symptoms, danger_signs). Clauses with a negation word are ignored."""
    present, danger = [], []
    if not text:
        return present, danger
    for clause in re.split(r"[,;.\n]|\bbut\b|\blakini\b", text.lower()):
        if NEGATION.search(clause) and not re.search(r"\b(not able|can'?t|cannot|not feeding well|hawezi|hana fahamu)\b", clause):
            continue
        for name, pattern in SYMPTOM_PATTERNS.items():
            if name not in present and re.search(r"\b(" + pattern + r")", clause):
                present.append(name)
        for name, pattern in DANGER_SIGN_PATTERNS.items():
            if name not in danger and re.search(r"\b(" + pattern + r")", clause):
                danger.append(name)
    return present, danger


_UNIT_DAYS = {"day": 1, "days": 1, "siku": 1, "week": 7, "weeks": 7, "wk": 7, "wks": 7, "wiki": 7,
              "month": 30, "months": 30, "mwezi": 30, "miezi": 30}
_UNITS = "|".join(sorted(_UNIT_DAYS, key=len, reverse=True))


def cough_days_from_text(text):
    """Days of cough written in the symptoms ("cough for 3 weeks", "kikohozi siku 20"), or None.
    Only a clause that mentions a cough and has no negation counts; used for prompts only."""
    if not text:
        return None
    for clause in re.split(r"[,;.\n]|\bbut\b|\blakini\b", text.lower()):
        if not re.search(r"\b(cough|kikohozi|kukohoa|anakohoa)", clause) or NEGATION.search(clause):
            continue
        m = (re.search(r"(\d{1,3})\s*(" + _UNITS + r")\b", clause)
             or re.search(r"\b(siku|wiki|mwezi|miezi)\s*(\d{1,3})\b", clause))
        if m:
            a, b = m.groups()
            n, unit = (int(a), b) if a.isdigit() else (int(b), a)
            return n * _UNIT_DAYS[unit]
    return None


# ---------------------------------------------------------------------------
# 🩺 ANALYSIS
# ---------------------------------------------------------------------------
def clamp_threshold(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return DEFAULT_THRESHOLD
    if not np.isfinite(value):
        return DEFAULT_THRESHOLD
    return min(MAX_THRESHOLD, max(MIN_THRESHOLD, value))


def decide(probs, threshold):
    """Diagnosis + risk from one recording's CALIBRATED probabilities (see calibration.decide).

    Crackles / wheeze are reported when their calibrated probability reaches their own threshold
    (RECORDING_THRESHOLDS, chosen on validation recordings), not when they are the top class.
    Below the admin threshold a finding is "Suspected X" (Medium). "Nothing found" is Low risk only when the
    calibrated normal probability reaches the admin threshold AND NORMAL_LOW_MIN (0.90 for v7, chosen so
    recordings with crackles or wheeze get Low risk no more often than before calibration); otherwise it is
    "Inconclusive" (Medium). An unsure result never returns Low risk.
    """
    return cal.decide(probs, threshold, RECORDING_THRESHOLDS, NORMAL_LOW_MIN)


# Window rejection reason (audio_pipeline) -> the problem code the app shows advice for.
PROBLEM_CODES = {"silent": "quiet", "clipped": "loud", "noisy": "noise"}


def sound_finding(probs):
    crackles, wheeze = cal.findings(probs, RECORDING_THRESHOLDS)
    return ("crackles and wheeze" if crackles and wheeze else "crackles" if crackles
            else "wheeze" if wheeze else "normal")


@torch.no_grad()
def score_recording(file_path, input_device=None):
    """Decode, denoise and score one recording.

    input_device: "chestpiece" (stethoscope chestpiece + mic), "phone" (bare phone mic) or None (not told).
    It only picks the not-a-chest check's setting (chest_check.json "inputs"); the lung scores never depend on it.

    Returns (calibrated probs {class: p}, usable windows, rejected reason Counter, total windows, noise report,
    raw model probs {class: p}). The calibrated probabilities still sum to 1.
    Raises RecordingUnusable with advice for the health worker when nothing usable is left.
    """
    y = ap.load_audio(file_path)
    usable, rejected, n_windows, noise_report = ap.analysis_windows(y)
    rejected = Counter(rejected)
    if n_windows == 0:
        raise RecordingUnusable("Recording is too short. Please record at least 5 seconds.", "short")
    is_chest, _ = chest_check.check(y, CHEST_CHECK, input_device=input_device)
    if not is_chest:
        raise NotChestRecording(NOT_CHEST_MESSAGE)
    if not usable:
        worst = rejected.most_common(1)[0][0]
        message = {
            "silent": "too quiet - hold the phone firmly against the chest",
            "clipped": "distorted (too loud) - move the phone slightly away",
            "noisy": "covered by background noise (voices, crying or phone movement) - "
                     "find a quieter spot and keep the phone still",
        }[worst]
        raise RecordingUnusable(f"Recording is {message} and record again.", PROBLEM_CODES[worst])

    batch = torch.stack([window_tensor(w) for w in usable])
    if MULTILABEL:
        # v8: independent yes/no scores for crackles, wheeze and stridor (mean over windows); the wheeze score is
        # replaced by v7's Asthma probability when the calibration names v7 as the wheeze source (shipped setup). In the API dicts
        # "Pneumonia" = crackles, "Asthma" = wheeze, "Normal" = neither ((1-c)(1-w)), "Stridor" = stridor.
        # They do NOT sum to 1: a recording can have crackles and wheeze.
        scores = torch.sigmoid(model(batch)).mean(dim=0).numpy()
        if WHEEZE_SOURCE:
            net, wt, idx = WHEEZE_SOURCE
            scores[1] = float(torch.softmax(net(torch.stack([wt(w) for w in usable])), dim=1).mean(dim=0)[idx])
        raw = _multilabel_dict(scores)
        probs = _multilabel_dict(cal.apply_platt(CALIBRATION, scores))
        return probs, usable, rejected, n_windows, noise_report, raw
    mean_probs = torch.softmax(model(batch), dim=1).mean(dim=0).numpy()
    raw = {c: float(p) for c, p in zip(CLASSES, mean_probs)}
    probs = {c: float(p) for c, p in zip(CLASSES, cal.apply(CALIBRATION, mean_probs))}
    return probs, usable, rejected, n_windows, noise_report, raw


def _multilabel_dict(s):
    c, w, st = (float(v) for v in s)
    return {"Asthma": w, "Normal": (1 - c) * (1 - w), "Pneumonia": c, "Stridor": st}


def stridor_flag(probs):
    return STRIDOR_THRESHOLD is not None and probs.get("Stridor", 0.0) >= STRIDOR_THRESHOLD


STRIDOR_NOTE = ("Possible stridor heard (harsh noise on breathing in). If the child is calm and you hear it too, "
                "this is an IMCI danger sign: refer urgently. The stridor detector is not yet validated.")


def analyze_audio(file_path, symptoms="", sensitivity_threshold=DEFAULT_THRESHOLD):
    threshold = clamp_threshold(sensitivity_threshold)
    probs, usable, rejected, n_windows, noise_report, raw = score_recording(file_path)

    diagnosis, risk = decide(probs, threshold)

    acoustic_flags = Counter()
    for w in usable:
        acoustic_flags.update(dsp_flags(dsp_features(w)))

    present, danger = parse_symptoms(symptoms)
    danger = [d for d in danger if d not in imci.YOUNG_INFANT_SIGNS]   # no age here: young-infant signs need one
    notes = []
    if danger:
        risk = "High"
        notes.append("IMCI danger sign reported: refer urgently regardless of the sound analysis.")
    stridor = stridor_flag(probs)
    if stridor:
        risk = "High"
        notes.append(STRIDOR_NOTE)
    if rejected:
        notes.append(f"{sum(rejected.values())} of {n_windows} segments were unusable ({dict(rejected)}).")

    return {
        "status": "success",
        "biomarkers": {
            "ai_diagnosis": diagnosis,
            # What was actually heard. "Pneumonia" means crackles were detected, "Asthma" wheeze-type
            # sounds; a diagnosis needs the whole child (several chest spots, breathing rate, fever).
            "sound_finding": sound_finding(probs),
            # Calibrated: 0.3 means about 3 in 10 such recordings had the sound (on validation children).
            "prob_pneumonia": round(probs["Pneumonia"], 3),
            "prob_asthma": round(probs["Asthma"], 3),
            "prob_normal": round(probs["Normal"], 3),
            "raw_model_probabilities": {SOUND_FINDING[c]: round(p, 3) for c, p in raw.items()},
            "finding_thresholds": {"crackles": RECORDING_THRESHOLDS["crackle"], "wheeze": RECORDING_THRESHOLDS["wheeze"],
                                   "normal_for_low_risk": max(threshold, NORMAL_LOW_MIN),
                                   **({"stridor": STRIDOR_THRESHOLD} if MULTILABEL else {})},
            # v8 only (None for v7): calibrated stridor probability and whether it reached the stridor threshold.
            "prob_stridor": round(probs["Stridor"], 3) if MULTILABEL else None,
            "stridor_flag": stridor,
            "threshold_used": threshold,
            "segments_analyzed": len(usable),
            "segments_rejected": sum(rejected.values()),
            "acoustic_flags": dict(acoustic_flags),
            "symptoms_reported": present,
            "danger_signs": danger,
            "noise_report": noise_report,
        },
        "visualizer": {"spectrogram_image": ""},
        "preliminary_assessment": f"{diagnosis} Pattern",
        "risk_level_output": risk,
        "notes": notes,
        "disclaimer": DISCLAIMER,
    }



# ---------------------------------------------------------------------------
# 👶 PER-CHILD ANALYSIS: several chest spots + breathing rate + signs (WHO IMCI)
# ---------------------------------------------------------------------------
# How spot scores are combined and the thresholds, chosen on VALIDATION children by evaluate_children.py
# (screening target: >= 80% sensitivity, pooled over 200 simulated visits of up to 4 spots). They apply to the
# RAW model scores of the spots: calibration barely changes how children rank, and a rule re-chosen on
# calibrated scores did worse on test children (benchmarks/calibration_v7.json). Stored in the calibration file.
# Test children (212), shipped v8 + v7 wheeze: crackles (max >= 0.45) sensitivity 0.64 / specificity 0.84
# (v7 alone: 0.68 / 0.78), wheeze (v7, top2_mean >= 0.32) 0.71 / 0.92. See benchmarks/retrain_v8_hybrid.json.
CRACKLE_COMBINE, CRACKLE_THRESHOLD = (CALIBRATION["child_rules"]["crackle"]["strategy"],
                                      CALIBRATION["child_rules"]["crackle"]["threshold"])
WHEEZE_COMBINE, WHEEZE_THRESHOLD = (CALIBRATION["child_rules"]["wheeze"]["strategy"],
                                    CALIBRATION["child_rules"]["wheeze"]["threshold"])
MAX_SPOTS = 4
# Weak vs clear "yes" calls (benchmarks/low_confidence.json). The rules were set for 80% sensitivity, so a child score
# just above the threshold is often a false alarm. "clear_from" is the score from which yes calls were right at least
# 4 in 5 times on VALIDATION children; below it a yes call is "weak". Test children (212): weak crackle calls right
# 30%, clear 72%. Wheeze has no "clear_from": its weak/clear gap was not certain on test children (11 with a clear call).
# The strength is shown beside the finding only: it never changes the call, the assessment, the risk level or referral.
CLEAR_FROM = {f: CALIBRATION["child_rules"][k].get("clear_from")
              for f, k in (("crackles", "crackle"), ("wheeze", "wheeze"))}
# Two-spot crackle rule (Dec 16, benchmarks/two_spot_rule.json): with 2+ usable spots, crackles are called when one
# spot reaches clear_from (0.61) or at least two spots reach two_spot_threshold (0.31). A visit with one usable spot
# keeps the max rule (>= 0.45). Most false crackle calls were one weak spot alone; real crackles are usually heard at
# more than one spot. Chosen on VALIDATION children; test children (212): false alarms 15.9% -> 13.3% (not beyond
# chance alone), sensitivity 0.656 -> 0.645; over all 340 val+test children by 5-fold CV: 18.3% -> 14.1%.
# Absent from the calibration file -> the plain combine/threshold rule.
CRACKLE_TWO_SPOT = CALIBRATION["child_rules"]["crackle"].get("two_spot_threshold")


def call_strength(score, threshold, clear_from):
    """'clear' or 'weak' for a yes call, None when the finding was not called or no band is validated."""
    if score < threshold or clear_from is None:
        return None
    return "clear" if score >= clear_from else "weak"


def crackle_child_call(values):
    """(called, spot_cut) for the child's crackle call from the spots' raw crackle scores.

    spot_cut is the score from which a spot counts toward the call (used for the spot labels)."""
    top = sorted(values, reverse=True)
    if CRACKLE_TWO_SPOT is None or len(top) < 2:
        return combine_spots(top, CRACKLE_COMBINE) >= CRACKLE_THRESHOLD, CRACKLE_THRESHOLD
    return top[0] >= CLEAR_FROM["crackles"] or top[1] >= CRACKLE_TWO_SPOT, CRACKLE_TWO_SPOT


def combine_spots(values, strategy):
    values = sorted(values, reverse=True)
    if strategy == "max":
        return values[0]
    if strategy == "top2_mean":
        return float(np.mean(values[:2]))
    return float(np.mean(values))


def classify_child(crackles, wheeze, fast_breathing, age_months, present, danger, stridor_heard=False):
    """IMCI-style classification of the whole child. Returns (assessment, risk, ai_diagnosis, explanation).

    stridor_heard: the model flagged possible stridor at a spot (v8). Stridor in a calm child is an IMCI general
    danger sign, so it goes to urgent referral, with a request to confirm it by listening."""
    general = [d for d in danger if d in imci.GENERAL_DANGER_SIGNS]
    severe = [d for d in danger if d in imci.SEVERE_PNEUMONIA_SIGNS]
    young = age_months is not None and age_months < imci.YOUNG_INFANT_MONTHS
    infant_signs = [d for d in danger if d in imci.YOUNG_INFANT_SIGNS] if young else []
    indrawing = any(d in imci.PNEUMONIA_SIGNS for d in danger)
    fever = "fever" in present
    heard = ("crackles and wheeze" if crackles and wheeze else "crackles" if crackles
             else "wheeze-type sounds" if wheeze else "no crackles or wheeze")
    sound_dx = "Pneumonia" if crackles else "Asthma" if wheeze else "Normal"

    if general:
        return ("Severe illness - refer urgently", "High", sound_dx,
                f"IMCI general danger sign reported ({', '.join(general)}). Refer urgently. Lung sounds: {heard}.")
    if severe:
        words = {"grunting": "grunting", "low_oxygen": f"oxygen saturation below {imci.SPO2_REFER_BELOW}%"}
        return ("Severe pneumonia signs - refer urgently", "High", sound_dx,
                f"Severe pneumonia sign ({', '.join(words[d] for d in severe)}). Kenya Basic Paediatric Protocols: "
                f"give oxygen if available and refer urgently. Lung sounds: {heard}.")
    if infant_signs:
        words = {"not_feeding_well": "not feeding well", "moves_only_when_stimulated": "moves only when stimulated",
                 "abnormal_temperature": "fever 37.5 C or more, or low temperature"}
        return ("Young infant: possible serious infection - refer urgently", "High", sound_dx,
                f"Under 2 months with {', '.join(words[d] for d in infant_signs)}. IMCI young infant: very severe "
                f"disease, refer urgently. Lung sounds: {heard}.")
    if stridor_heard:
        return ("Possible stridor - confirm and refer urgently", "High", sound_dx,
                "The recording suggests stridor (harsh noise on breathing in). If the child is calm and you hear it, "
                f"this is an IMCI danger sign: refer urgently. Other lung sounds: {heard}.")
    if young and (fast_breathing or indrawing or crackles):
        return ("Young infant: possible serious infection - refer urgently", "High", sound_dx,
                f"Under 2 months with {'fast breathing' if fast_breathing else 'chest indrawing' if indrawing else 'crackles'}."
                " IMCI: possible serious bacterial infection, refer urgently.")
    if fast_breathing or indrawing:
        sign = "fast breathing" if fast_breathing else "chest indrawing"
        if wheeze and not crackles:
            return ("Wheeze with " + sign + " - bronchodilator trial, reassess", "High", "Asthma",
                    f"Wheeze-type sounds with {sign}. IMCI: give a rapid-acting bronchodilator trial and reassess "
                    "breathing before classifying as pneumonia.")
        return ("IMCI pneumonia signs" + (" with crackles" if crackles else ""), "High", "Pneumonia",
                f"{sign.capitalize()} meets the IMCI pneumonia sign. Lung sounds: {heard}. Follow the local IMCI pneumonia protocol.")
    if crackles:
        if fast_breathing is None:
            return ("Crackles heard - count breathing rate", "Medium", "Suspected Pneumonia",
                    "Crackles were heard. Count the breathing rate for a full minute and look for chest indrawing to classify.")
        return ("Crackles heard" + (" with fever" if fever else "") + " - clinician review", "Medium", "Suspected Pneumonia",
                "Crackles were heard but breathing is not fast for age. Have a clinician review"
                + (", especially with fever." if fever else "; reassess if the child gets worse."))
    if wheeze:
        return ("Wheeze heard - IMCI wheeze pathway", "Medium", "Suspected Asthma",
                "Wheeze-type sounds were heard without fast breathing. Follow the IMCI wheeze guidance; refer recurrent wheeze.")
    note = " Count the breathing rate for a full minute to complete the IMCI check." if fast_breathing is None else ""
    return ("No crackles or wheeze heard", "Low", "Normal",
            "No crackles or wheeze-type sounds were detected at the recorded spots." + note)


def _audio_breathing(paths, age_months, breaths_per_minute):
    """Audio breathing-rate block (breathing.py). A failure here never stops the lung result."""
    try:
        return breathing.audio_breathing([ap.load_audio(p) for p in paths], age_months, breaths_per_minute)
    except Exception:       # noqa: BLE001 - the cross-check is optional
        logging.getLogger("engine").exception("audio breathing rate failed")
        return {"breaths_per_minute": None, "reason": "unavailable", "recount_advised": False,
                "used_for_classification": False}


def analyze_cough(file_path):
    """Coughs in one phone-microphone cough recording (20-60 s, 25-50 cm from the child's mouth).
    Returns cough.cough_summary(...) plus "usable"; an undecodable or silent file gives usable False."""
    try:
        y = ap.load_audio(file_path, max_seconds=cg.MAX_SECONDS)
    except ap.AudioDecodeError as e:
        return {"usable": False, "problem": "unreadable", "message": str(e)}
    if len(y) < ap.SAMPLE_RATE or float(np.sqrt(np.mean(y ** 2))) < ap.SILENCE_RMS:
        return {"usable": False, "problem": "short_or_quiet",
                "message": "The cough recording is too short or silent. Record again."}
    times, n_candidates, _ = cg.detect(cough_model, y, COUGH_THRESHOLD)
    return {"usable": True, **cg.cough_summary(times, n_candidates, len(y) / ap.SAMPLE_RATE, COUGH_THRESHOLD)}


def analyze_child(file_paths, symptoms="", age_months=None, breaths_per_minute=None, cough_path=None, cough_days=None,
                  spo2=None, inputs=None):
    """Analyse 1-4 chest-spot recordings of ONE child and classify the child (IMCI-style).

    inputs: optional list, one per recording in file_paths order, of "chestpiece" / "phone" (what recorded it).
    It is saved on each spot and picks the not-a-chest check's setting; the lung scores never depend on it.

    cough_path: optional phone-microphone cough recording. cough_days: days of cough entered by the health worker.
    Both only add prompts (questions for the health worker, prompts.py); prompts never change the assessment, the
    risk level or a referral. spo2: oxygen saturation (%) from a pulse oximeter, if measured; below 90 is a severe
    pneumonia sign (imci.SEVERE_PNEUMONIA_SIGNS)."""
    spots, scored = [], []      # scored: RAW probabilities per usable spot (the scale the child rules use)
    usable_paths = []           # for the audio breathing rate (a cross-check only; never used to classify)
    inputs = list(inputs or [])
    for i, path in enumerate(file_paths[:MAX_SPOTS], start=1):
        device = chest_check.normalize_input(inputs[i - 1] if i <= len(inputs) else None)
        try:
            probs, usable, rejected, n_windows, _, raw = score_recording(path, input_device=device)
        except (RecordingUnusable, ap.AudioDecodeError) as e:
            spots.append({"spot": i, "usable": False, "reason": getattr(e, "reason", "unusable"),
                          "problem": getattr(e, "problem", "unreadable"), "message": str(e),
                          "input": device or "unknown"})
            continue
        scored.append(raw)
        usable_paths.append(path)
        spots.append({"spot": i, "usable": True, "input": device or "unknown", "sound_finding": sound_finding(probs),
                      "prob_crackles": round(probs["Pneumonia"], 3), "prob_wheeze": round(probs["Asthma"], 3),
                      "prob_normal": round(probs["Normal"], 3),     # calibrated, as in /analyze
                      "prob_stridor": round(probs["Stridor"], 3) if MULTILABEL else None,
                      "raw_model_probabilities": {SOUND_FINDING[c]: round(p, 3) for c, p in raw.items()},
                      "segments_analyzed": len(usable)})
    if not scored:
        if all(s["reason"] == "not_chest" for s in spots):
            raise NotChestRecording(NOT_CHEST_MESSAGE)
        first = spots[0]
        raise RecordingUnusable(first["message"], first["problem"])

    crackle_score = combine_spots([p["Pneumonia"] for p in scored], CRACKLE_COMBINE)
    wheeze_score = combine_spots([p["Asthma"] for p in scored], WHEEZE_COMBINE)
    crackles, crackle_cut = crackle_child_call([p["Pneumonia"] for p in scored])
    wheeze = wheeze_score >= WHEEZE_THRESHOLD
    # Spot labels follow the child call: a spot shows a finding only when the child is called for it AND that
    # spot's raw score reaches the child threshold. Below that it shows nothing, so the chest figure and the
    # "heard at" list never name a finding the child result does not have. Display only.
    for spot, raw in zip((s for s in spots if s["usable"]), scored):
        sc, sw = crackles and raw["Pneumonia"] >= crackle_cut, wheeze and raw["Asthma"] >= WHEEZE_THRESHOLD
        spot["sound_finding"] = ("crackles and wheeze" if sc and sw else "crackles" if sc
                                 else "wheeze" if sw else "normal")
    stridor_score = max(s["prob_stridor"] for s in spots if s["usable"]) if MULTILABEL else None
    stridor_heard = MULTILABEL and stridor_score >= STRIDOR_THRESHOLD
    present, danger = parse_symptoms(symptoms)
    oxygen_low = imci.oxygen_low(spo2)
    if oxygen_low and "low_oxygen" not in danger:
        danger.append("low_oxygen")
    fast = imci.is_fast_breathing(age_months, breaths_per_minute)
    assessment, risk, ai_dx, explanation = classify_child(crackles, wheeze, fast, age_months, present, danger,
                                                          stridor_heard)

    audio_breathing = _audio_breathing(usable_paths, age_months, breaths_per_minute)

    notes = []
    if len(scored) < 2:
        notes.append("Only one usable chest spot: record at least 2 spots for a reliable result.")
    unusable = [s["spot"] for s in spots if not s["usable"]]
    if unusable:
        notes.append(f"Spot(s) {unusable} could not be analysed; see each spot's message.")
    cough_result = analyze_cough(cough_path) if cough_path else None
    days_source = "entered" if cough_days is not None else None
    if cough_days is None:
        cough_days = cough_days_from_text(symptoms)
        days_source = "symptoms_text" if cough_days is not None else None
    fired = hp.build(stridor_heard=bool(stridor_heard), unusable_spots=unusable, audio_breathing=audio_breathing,
                     crackles=bool(crackles), wheeze=bool(wheeze), cough_reported="cough" in present,
                     cough_days=cough_days, cough=cough_result)
    logging.getLogger("engine").info("prompts shown=%s not_shown=%s", [p["id"] for p in fired["shown"]],
                                     [p["id"] for p in fired["not_shown"]])
    return {
        "status": "success",
        "biomarkers": {
            "ai_diagnosis": ai_dx,
            "sound_finding": ("crackles and wheeze" if crackles and wheeze else "crackles" if crackles
                              else "wheeze" if wheeze else "normal"),
            # Child-level RAW model scores combined across spots (the scale of the child thresholds);
            # they do not sum to 1. Each spot also carries its calibrated probabilities.
            "prob_pneumonia": round(crackle_score, 3),
            "prob_asthma": round(wheeze_score, 3),
            "prob_normal": round(float(np.mean([p["Normal"] for p in scored])), 3),
            # v8: highest calibrated stridor probability over the spots, and whether it reached the threshold.
            "prob_stridor": round(stridor_score, 3) if MULTILABEL else None,
            "stridor_flag": bool(stridor_heard),
            # How sure a yes call is: "weak" (just above the threshold, often a false alarm), "clear", or None
            # (not called, or no validated band for that finding). Display only.
            # A two-spot crackle call can sit below 0.45, so crackle strength follows the call itself.
            "call_strength": {"crackles": (None if not crackles or CLEAR_FROM["crackles"] is None
                                           else "clear" if crackle_score >= CLEAR_FROM["crackles"] else "weak"),
                              "wheeze": call_strength(wheeze_score, WHEEZE_THRESHOLD, CLEAR_FROM["wheeze"])},
            "spots": spots,
            "age_months": age_months,
            "breaths_per_minute": breaths_per_minute,
            "fast_breathing_cutoff": imci.fast_breathing_cutoff(age_months),
            "fast_breathing": fast,
            # Breathing rate estimated from the recordings: shown beside the hand count, never used to classify.
            "audio_breathing": audio_breathing,
            "symptoms_reported": present,
            "danger_signs": danger,
            # Pulse-oximeter reading entered by the health worker (None if not measured) and whether it is below 90%.
            "spo2": spo2,
            "oxygen_low": oxygen_low,
            "thresholds": {"crackles": [CRACKLE_COMBINE, CRACKLE_THRESHOLD], "wheeze": [WHEEZE_COMBINE, WHEEZE_THRESHOLD],
                           # Two-spot crackle rule: [one spot from, two spots from]; None when not in use.
                           "crackles_two_spot": ([CLEAR_FROM["crackles"], CRACKLE_TWO_SPOT]
                                                 if CRACKLE_TWO_SPOT is not None else None),
                           "scores": "raw", **({"stridor": ["max", STRIDOR_THRESHOLD, "calibrated"]} if MULTILABEL else {})},
            # Phone cough recording, if one was sent (None otherwise). See analyze_cough / cough.cough_summary.
            "cough": cough_result,
            # Days of cough entered by the health worker (None if not asked); used only for prompts.
            "cough_days": cough_days,
            "cough_days_source": days_source,
        },
        # Questions or actions for the health worker (prompts.py), at most 3, in priority order. They add
        # questions only: the assessment, risk level and explanation above do not depend on them.
        "prompts": fired["shown"],
        # Prompts whose rule fired but were held back by the cap of 3 (kept for evaluation, not shown).
        "prompts_not_shown": fired["not_shown"],
        # Prompts the app shows after an answer on the result screen (e.g. cough days at or over the cut-off).
        "prompt_followups": fired["followups"],
        "prompts_version": hp.load_config()["version"],
        "prompts_note": hp.NOTE if fired["shown"] else None,
        "visualizer": {"spectrogram_image": ""},
        "preliminary_assessment": assessment,
        "explanation": explanation,
        "risk_level_output": risk,
        "notes": notes,
        "disclaimer": DISCLAIMER,
    }
