"""Audio breathing rate (breathing.py). Run from ai-engine/:  python -m pytest -q tests"""
import os
import sys

import numpy as np
import pytest

ENGINE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ENGINE_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import breathing  # noqa: E402
import analyzer  # noqa: E402
from test_engine import SR, write_wav  # noqa: E402


def breathing_audio(rate_per_min, seconds=15, seed=0):
    """Chest-filtered noise (< 600 Hz) whose loudness rises once per breath, like breath sounds. Breath lengths
    vary by about 10%, as real breathing does (a perfectly regular rhythm repeats equally at 2 and 3 periods)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    spectrum = np.fft.rfft(rng.standard_normal(len(t)))
    noise = np.fft.irfft(spectrum * (np.fft.rfftfreq(len(t), 1 / SR) <= 600), n=len(t))
    periods = 60 / rate_per_min * rng.normal(1, 0.1, int(seconds * rate_per_min / 30) + 4)
    starts = np.cumsum(periods) - rng.uniform(0, periods[0])
    k = np.searchsorted(starts, t, side="right") - 1
    phase = (t - starts[k]) / periods[k]
    env = 0.15 + np.where(phase < 0.4, np.sin(np.pi * phase / 0.4), 0.0) ** 2     # louder breathing in
    y = env * noise + 0.02 * np.sin(2 * np.pi * 400 * t)
    return (y / np.max(np.abs(y)) * 0.5).astype(np.float32)


@pytest.mark.parametrize("rate", [24, 36, 52, 66])
def test_rate_is_recovered_from_four_spots(rate):
    block = breathing.audio_breathing([breathing_audio(rate, seed=s) for s in range(4)], age_months=24)
    assert block["breaths_per_minute"] is not None
    assert abs(block["breaths_per_minute"] - rate) <= 3
    assert block["used_for_classification"] is False and block["spots_used"] == 4


def test_one_spot_or_short_audio_gives_no_rate():
    block = breathing.audio_breathing([breathing_audio(40)], age_months=24, breaths_per_minute=30)
    assert block["breaths_per_minute"] is None and block["reason"] == "too_short"
    assert block["recount_advised"] is False
    short = [breathing_audio(40, seconds=8, seed=s) for s in range(2)]
    assert breathing.audio_breathing(short, age_months=24)["reason"] == "too_short"


def test_noise_without_rhythm_gives_no_rate():
    rng = np.random.default_rng(1)
    flat = [(0.1 * rng.standard_normal(SR * 15)).astype(np.float32) for _ in range(4)]
    block = breathing.audio_breathing(flat, age_months=24)
    assert block["breaths_per_minute"] is None or block["confidence"] == "low"


@pytest.mark.parametrize("audio, count, age, fast, agrees, recount", [
    (48, 32, 24, True, False, True),       # audio fast, hand count not fast -> recount
    (30, 44, 24, False, False, True),      # audio not fast, hand count fast -> recount
    (46, 42, 24, True, True, False),       # both fast
    (28, 30, 24, False, True, False),      # both not fast
    (52, None, 24, True, None, True),      # no count, audio fast -> count
    (30, None, 24, False, None, False),    # no count, audio not fast -> nothing extra
    (55, 45, 8, True, False, True),        # 2-11 months: cut-off 50
    (70, 20, 72, None, None, False),       # 5 years and over: no IMCI cut-off to compare
    (40, 30, None, None, None, False),     # age unknown
])
def test_recount_only_when_audio_and_count_disagree_at_the_cutoff(audio, count, age, fast, agrees, recount):
    got = breathing.assess(audio, age, count)
    assert got[:3] == (fast, agrees, recount)
    assert (got[3] is not None) == recount


def test_bandpass_matches_the_research_butterworth_filtfilt():
    signal = pytest.importorskip("scipy.signal")
    sos = signal.butter(breathing.BUTTER_ORDER, breathing.BAND_HZ, "bandpass", fs=SR, output="sos")
    f, h = signal.sosfreqz(sos, worN=np.linspace(20, 4000, 400), fs=SR)
    assert np.allclose(breathing._bandpass_power(f, SR), np.abs(h) ** 2, atol=1e-6)


def test_peak_finder_matches_scipy():
    signal = pytest.importorskip("scipy.signal")
    rng = np.random.default_rng(0)
    for _ in range(50):
        s = np.round(rng.standard_normal(140), 1)        # rounding makes plateaus
        assert list(breathing._peaks(s)) == list(signal.find_peaks(s)[0])


def test_audio_breathing_never_changes_the_lung_result(tmp_path, monkeypatch):
    paths = [write_wav(tmp_path / f"s{i}.wav", breathing_audio(48, seed=i)) for i in range(4)]
    with_rate = analyzer.analyze_child(paths, age_months=24, breaths_per_minute=32)
    ab = with_rate["biomarkers"]["audio_breathing"]
    assert ab["breaths_per_minute"] is not None and ab["recount_advised"] is True

    def broken(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(breathing, "audio_breathing", broken)
    without = analyzer.analyze_child(paths, age_months=24, breaths_per_minute=32)
    assert without["biomarkers"]["audio_breathing"]["reason"] == "unavailable"
    # The breathing recount prompt comes from the audio rate; everything else must be identical.
    assert "breathing_recount" in [p["id"] for p in with_rate["prompts"]]
    assert "breathing_recount" not in [p["id"] for p in without["prompts"]]
    for r in (with_rate, without):
        r["biomarkers"].pop("audio_breathing")
        for k in ("prompts", "prompts_not_shown", "prompt_followups", "prompts_note"):
            r.pop(k)
    assert with_rate == without      # same scores, flags, classification and notes
    assert with_rate["biomarkers"]["fast_breathing"] is False     # IMCI still uses the hand count
