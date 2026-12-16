"""
Not-a-chest-recording check.

The lung model only makes sense for sound recorded through the chest wall (phone or stethoscope pressed
on the chest). A cough, speech, crying or breathing recorded in the air reaches it as loud broadband bursts
and voices, and v8 then reads it as stridor (70 of 99 West China cough clips were flagged). This check looks
at a few acoustic properties that differ between the two and returns a probability that the recording was
NOT made on the chest:

  * chest wall filters sound: energy sits below ~600 Hz; air recordings carry much more 1.2-4 kHz energy,
  * air recordings of coughs and speech are bursty (a few loud events over a quiet floor),
  * voices and cries are strongly periodic (pitched); breath sounds through the chest are noise-like.

Everything is computed after resampling to 8 kHz, so the check never uses content above 4 kHz
(SPRSound is recorded at 8 kHz; a phone records more, and that must not count against it).
Weights are a plain logistic regression fitted by train_chest_check.py and stored in chest_check.json.
"""
import json
import os

import numpy as np
import torch
import torchaudio.functional as F_audio

GATE_RATE = 8000
FRAME = 256          # 32 ms at 8 kHz
HOP = 128
PITCH_FRAME = 512    # 64 ms, long enough for an 80 Hz period
MIN_SECONDS = 1.0    # shorter recordings are left to the existing length check

FEATURE_NAMES = ["high_low_ratio_db", "mid_low_ratio_db", "centroid_khz_median", "flatness_median",
                 "burst_db_p95_p50", "burst_fraction", "voiced_fraction"]

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chest_check.json")


def _frames(x, n, hop):
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    return np.lib.stride_tricks.sliding_window_view(x, n)[::hop]


def _voiced_fraction(x):
    """Share of the loudest 30% of frames, above 300 Hz, that are clearly pitched (voice or cry, 100-800 Hz).

    Only the part above 300 Hz is used: heart sounds and breath sounds through the chest are low-pitched and
    quasi-periodic, and must not count as voice. Voice and cry harmonics reach well above 300 Hz.
    """
    hp = np.fft.irfft(np.fft.rfft(x) * (np.fft.rfftfreq(len(x), 1 / GATE_RATE) >= 300), n=len(x))
    fr = _frames(hp, PITCH_FRAME, PITCH_FRAME // 2)
    energy = (fr ** 2).mean(axis=1)
    loud = fr[energy >= np.percentile(energy, 70)]
    if len(loud) == 0:
        return 0.0
    lo, hi = GATE_RATE // 800, GATE_RATE // 100
    loud = loud - loud.mean(axis=1, keepdims=True)
    spec = np.fft.rfft(loud * np.hanning(PITCH_FRAME), n=2 * PITCH_FRAME, axis=1)
    ac = np.fft.irfft(np.abs(spec) ** 2, axis=1)[:, :PITCH_FRAME]
    ac = ac / (ac[:, :1] + 1e-12)
    return float((ac[:, lo:hi].max(axis=1) > 0.6).mean())


def _band(p, freqs, a, b):
    return p[:, (freqs >= a) & (freqs < b)].sum() + 1e-12


def features(y, sample_rate=16000, floor_percentile=None):
    """Feature vector (len(FEATURE_NAMES)) for a mono float signal, or None if it is too short or silent.

    Below 100 Hz is ignored on purpose: phones and many stethoscopes cut it, so it says more about the
    device than about where the sound came from.
    floor_percentile: if set, each frequency's steady noise floor (that percentile of its power over the
    recording) is subtracted before the spectral features, so steady hiss does not read as air sound.
    """
    y = np.asarray(y, dtype=np.float64)
    if len(y) < MIN_SECONDS * sample_rate:
        return None
    # torchaudio, not scipy: the server installs only requirements.txt
    x = y if sample_rate == GATE_RATE else F_audio.resample(
        torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)), sample_rate, GATE_RATE).numpy().astype(np.float64)
    x = x - x.mean()
    if not np.any(x):
        return None
    fr = _frames(x, FRAME, HOP) * np.hanning(FRAME)
    power = np.abs(np.fft.rfft(fr, axis=1)) ** 2
    if floor_percentile is not None:
        power = np.maximum(power - np.percentile(power, floor_percentile, axis=0, keepdims=True), 0.0)
    freqs = np.fft.rfftfreq(FRAME, 1 / GATE_RATE)
    in_range = (freqs >= 100) & (freqs < 3800)
    energy = power[:, in_range].sum(axis=1) + 1e-12
    edb = 10 * np.log10(energy)
    p = power[edb >= np.percentile(edb, 30)]

    high_low = 10 * np.log10(_band(p, freqs, 1200, 3800) / _band(p, freqs, 100, 1200))
    mid_low = 10 * np.log10(_band(p, freqs, 600, 1200) / _band(p, freqs, 100, 600))
    band = p[:, in_range] + 1e-12
    flatness = np.exp(np.log(band).mean(axis=1)) / band.mean(axis=1)
    centroid = (band * freqs[in_range]).sum(axis=1) / band.sum(axis=1)
    p50, p95 = np.percentile(edb, [50, 95])
    return np.array([high_low, mid_low, float(np.median(centroid)) / 1000.0, float(np.median(flatness)),
                     float(p95 - p50), float((edb > p50 + 15).mean()), _voiced_fraction(x)])


def load(path=DEFAULT_PATH):
    """The fitted check, or None when chest_check.json is missing (the check is then skipped)."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        params = json.load(f)
    if params.get("feature_names") != FEATURE_NAMES:
        raise ValueError("chest_check.json was fitted on different features; refit it")
    return params


def probability_not_chest(params, feats):
    z = (np.asarray(feats) - np.asarray(params["mean"])) / np.asarray(params["std"])
    logit = float(z @ np.asarray(params["weights"]) + params["bias"])
    return 1.0 / (1.0 + np.exp(-logit))


INPUTS = ("chestpiece", "phone")


def normalize_input(value):
    """"chestpiece" / "phone" (case and spaces ignored), anything else -> None (use the shared setting)."""
    v = str(value).strip().lower() if isinstance(value, str) else None
    return v if v in INPUTS else None


def setting_for(params, input_device=None):
    """The check's settings for one microphone. chest_check.json may hold per-input overrides under "inputs"
    (e.g. {"phone": {"threshold": 0.97}}); an input without one, or no input, uses the shared settings.
    Only "threshold" and "floor_percentile" can be overridden: the weights stay the same."""
    if params is None:
        return None
    override = (params.get("inputs") or {}).get(input_device) or {}
    out = dict(params)
    for key in ("threshold", "floor_percentile"):
        if key in override:
            out[key] = override[key]
    return out


def check(y, params, sample_rate=16000, input_device=None):
    """(is_chest_recording, probability_not_chest). Too-short or silent audio passes (other checks handle it).
    input_device: "chestpiece", "phone" or None; picks that microphone's setting (setting_for)."""
    params = setting_for(params, input_device)
    if params is None:
        return True, None
    feats = features(y, sample_rate, params.get("floor_percentile"))
    if feats is None:
        return True, None
    p = probability_not_chest(params, feats)
    return p < params["threshold"], p
