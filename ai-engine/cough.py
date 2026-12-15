"""
Cough detection on phone-microphone audio, and the IMCI prompts built on it.

The cough module PROMPTS the health worker; it never diagnoses and never changes the IMCI
classification, the risk level or a referral (see the cough research doc). It does three things:

1. Finds coughs in a 20-60 s phone recording made 25-50 cm from the child's mouth:
   stage A is an energy-onset gate (explosive sound starts), stage B a small CNN that scores a 1 s
   log-mel window around each onset as cough or not cough (speech, crying, breathing, noise).
2. Quality gate: fewer than MIN_COUGHS coughs -> "record again".
3. Prompts:
   - every child with a cough: ask how many days, run the TB symptom screen (no sound model: a rule);
   - "coughing fits": a run of FIT_MIN_RUN or more coughs in quick succession -> ask about fits,
     vomiting after coughing, breathing pauses and DTP doses. This is a counting rule on detected coughs.
     It has NOT been validated on children with whooping cough (no open data); see benchmarks/cough_v1.json.
   - barking cough (croup): NOT built. No open data with croup labels exists; the field is kept as None.

Training (train_cough.py) and serving (analyzer.py) must both use these functions. If anything that
changes the model input changes, bump COUGH_PIPELINE_VERSION and retrain.
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torchaudio.transforms as T

COUGH_PIPELINE_VERSION = 1

SAMPLE_RATE = 16000
MAX_SECONDS = 60                 # only the first 60 s of a cough recording is analysed
WINDOW_SAMPLES = SAMPLE_RATE     # 1 s window per candidate
PRE_ONSET_SAMPLES = int(0.15 * SAMPLE_RATE)

# Stage A (onset gate). 20 ms frames, 10 ms hop.
FRAME, HOP = 320, 160
REFRACTORY_S = 0.20              # two onsets closer than this are one event
RISE_DB = 10.0                   # energy must rise this much above the last 50 ms minimum
ABOVE_FLOOR_DB = 12.0            # and sit this far above the recording's noise floor
MIN_LEVEL_DBFS = -55.0           # and be louder than this

# Quality gate and coughing-fits rule
MIN_COUGHS = 3
# Fits rule: chosen so it fires on at most 5% of validation people's ordinary cough recordings (Coswara people
# asked to cough; 4.9% on validation, 5.2% on test). The first rule (5 coughs, 0.75 s gaps) fired on a third.
FIT_MAX_GAP_S = 0.5              # successive cough onsets at most this far apart belong to one run
FIT_MIN_RUN = 8                  # a run of this many coughs or more counts as "coughing fits"

_mel = T.MelSpectrogram(sample_rate=SAMPLE_RATE, n_fft=400, win_length=400, hop_length=160,
                        n_mels=64, f_min=50.0, f_max=8000.0, power=2.0)


def frame_db(y):
    """Frame RMS level in dBFS (20 ms frames, 10 ms hop)."""
    if len(y) < FRAME:
        y = np.pad(y, (0, FRAME - len(y)))
    n = 1 + (len(y) - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    rms = np.sqrt(np.mean(y[idx].astype(np.float64) ** 2, axis=1) + 1e-12)
    return 20 * np.log10(rms + 1e-12)


def find_onsets(y):
    """Stage A: sample positions where an explosive sound starts (cough candidates)."""
    db = frame_db(y)
    floor = np.percentile(db, 20)
    onsets, last = [], -10 ** 9
    lookback = 5                                   # 50 ms
    refractory = int(REFRACTORY_S * SAMPLE_RATE / HOP)
    for t in range(1, len(db)):
        lo = db[max(0, t - lookback):t].min()
        if (db[t] - lo >= RISE_DB and db[t] >= floor + ABOVE_FLOOR_DB and db[t] >= MIN_LEVEL_DBFS
                and t - last >= refractory):
            # walk back to the start of the rise so the window catches the whole burst
            s = t
            while s > 0 and db[s - 1] < db[s] and t - s < lookback:
                s -= 1
            onsets.append(s * HOP)
            last = t
    return onsets


def candidate_window(y, onset):
    start = onset - PRE_ONSET_SAMPLES
    w = y[max(0, start):start + WINDOW_SAMPLES]
    if start < 0:
        w = np.concatenate([np.zeros(-start, dtype=np.float32), w])
    if len(w) < WINDOW_SAMPLES:
        w = np.pad(w, (0, WINDOW_SAMPLES - len(w)))
    return w.astype(np.float32)


def features(batch):
    """(N, 16000) float waveforms -> (N, 1, 64, 101) standardised log-mel. Per-window standardisation
    removes the overall level, which depends on the phone and the distance, not on the sound. The log floor is
    relative to each window's mean power, so a quiet phone and a loud phone give the same features."""
    x = torch.as_tensor(batch, dtype=torch.float32)
    p = _mel(x)
    m = torch.log(p + 1e-4 * p.mean(dim=(1, 2), keepdim=True) + 1e-12)
    m = (m - m.mean(dim=(1, 2), keepdim=True)) / (m.std(dim=(1, 2), keepdim=True) + 1e-5)
    return m.unsqueeze(1)


class CoughNet(nn.Module):
    """About 60k parameters (~250 KB): small enough for an offline phone model."""

    def __init__(self):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU())

        self.body = nn.Sequential(block(1, 16), nn.MaxPool2d(2), block(16, 32), nn.MaxPool2d(2),
                                  block(32, 64), nn.MaxPool2d(2), block(64, 64), nn.AdaptiveAvgPool2d(1))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, x):
        return self.head(self.body(x)).squeeze(1)


def load_model(path):
    if not os.path.exists(path):
        raise RuntimeError(f"Cough model file not found: {path}")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("pipeline_version") != COUGH_PIPELINE_VERSION:
        raise RuntimeError(f"Cough model pipeline v{ck.get('pipeline_version')} != v{COUGH_PIPELINE_VERSION}")
    net = CoughNet()
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return net, ck


@torch.no_grad()
def score_windows(net, windows, batch_size=256):
    if len(windows) == 0:
        return np.zeros(0)
    out = []
    for i in range(0, len(windows), batch_size):
        out.append(torch.sigmoid(net(features(np.stack(windows[i:i + batch_size])))).numpy())
    return np.concatenate(out)


def longest_run(times, max_gap=FIT_MAX_GAP_S):
    """Length of the longest run of events whose successive gaps are <= max_gap seconds."""
    if not times:
        return 0
    best = cur = 1
    for a, b in zip(times, times[1:]):
        cur = cur + 1 if b - a <= max_gap else 1
        best = max(best, cur)
    return best


def detect(net, y, threshold):
    """Coughs in one recording. Returns (cough onset times in s, candidate count, cough scores)."""
    onsets = find_onsets(y)
    scores = score_windows(net, [candidate_window(y, o) for o in onsets])
    times = [o / SAMPLE_RATE for o, s in zip(onsets, scores) if s >= threshold]
    return times, len(onsets), scores


# ---------------------------------------------------------------------------
# Prompts (wording from the cough research doc; prompts add questions, never change IMCI)
# ---------------------------------------------------------------------------
PROMPT_TB = ("Ask how many days the child has coughed. If 14 days or more, or the child has two or more of "
             "fever, poor weight gain, lethargy or contact with a coughing adult, follow the TB screen.")
PROMPT_FITS = ("Coughing fits heard. Ask: how long has the cough lasted? Vomiting after coughing? Pauses in "
               "breathing or turning blue? How many DTP doses?")
PROMPT_RERECORD = ("Cough recording unclear (fewer than {n} coughs found). Record again with only the child near "
                   "the phone, or continue the IMCI assessment.")
PROMPT_NOTE = "These prompts add questions; they do not change the IMCI classification."


def cough_summary(times, n_candidates, duration_s, threshold):
    n = len(times)
    run = longest_run(times)
    enough = n >= MIN_COUGHS
    return {
        "coughs_detected": n,
        "candidates_checked": n_candidates,
        "seconds_analyzed": round(duration_s, 1),
        "cough_times_s": [round(t, 2) for t in times],
        "longest_cough_run": run,
        "enough_coughs": enough,
        # Coughing fits: a run of >= FIT_MIN_RUN coughs with gaps <= FIT_MAX_GAP_S. Unvalidated on children
        # with whooping cough; it only adds questions.
        "coughing_fits": bool(enough and run >= FIT_MIN_RUN),
        # Croup bark: not built (no open croup-labelled data). Always None for now.
        "barking_cough": None,
        "detector_threshold": threshold,
        "validated_on_children": False,
    }


def prompts(summary, cough_reported):
    """Prompts for the health worker. summary: cough_summary(...) or None (no cough recording).
    cough_reported: the symptoms text mentions a cough."""
    out = []
    if summary is not None and not summary["enough_coughs"]:
        out.append({"id": "cough_rerecord", "text": PROMPT_RERECORD.format(n=MIN_COUGHS)})
    if summary is not None and summary["coughing_fits"]:
        out.append({"id": "cough_fits", "text": PROMPT_FITS})
    if cough_reported or (summary is not None and summary["coughs_detected"] > 0):
        out.append({"id": "cough_duration_tb_screen", "text": PROMPT_TB})
    return out
