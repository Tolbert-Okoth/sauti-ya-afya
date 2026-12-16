"""Not-a-chest-recording check (chest_check.py). Run from ai-engine/:  python -m pytest -q tests"""
import json
import os
import sys
import wave

import numpy as np
import pytest

ENGINE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ENGINE_DIR)

import chest_check as cc  # noqa: E402

SR = 16000
PARAMS = cc.load()


def low_pass(x, hz):
    spectrum = np.fft.rfft(x)
    return np.fft.irfft(spectrum * (np.fft.rfftfreq(len(x), 1 / SR) <= hz), n=len(x))


def norm(x):
    return (x / np.max(np.abs(x)) * 0.5).astype(np.float32)


def chest_like(seconds=8, seed=0, tone_hz=None):
    """Breath noise filtered by the chest wall (nothing much above ~500 Hz), optionally with a wheeze tone."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    y = low_pass(rng.standard_normal(len(t)), 500) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.3 * t))
    if tone_hz:
        y = y + 0.3 * np.std(y) * np.sin(2 * np.pi * tone_hz * t) * (np.sin(2 * np.pi * 0.3 * t) > 0)
    return norm(y)


def coughs_in_air(seconds=8, seed=0):
    """Sharp broadband bursts over a quiet room."""
    rng = np.random.default_rng(seed)
    y = 0.005 * rng.standard_normal(int(seconds * SR))
    for start in np.arange(0.5, seconds - 0.5, 1.2):
        i, n = int(start * SR), int(0.25 * SR)
        y[i:i + n] += rng.standard_normal(n) * np.exp(-np.arange(n) / (0.06 * SR))
    return norm(y)


def voice_in_air(seconds=8, seed=0):
    """A child's voice: a 220 Hz harmonic series up to ~3.5 kHz, in syllables, plus room noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    phase = 2 * np.pi * np.cumsum(220 * (1 + 0.05 * np.sin(2 * np.pi * 3 * t))) / SR
    y = sum(np.sin(k * phase) / k for k in range(1, 16)) * (np.sin(2 * np.pi * 2 * t) > -0.3)
    return norm(y + 0.01 * rng.standard_normal(len(t)))


def test_shipped_parameters_load_and_match_the_features():
    assert PARAMS is not None, "chest_check.json is missing"
    assert PARAMS["feature_names"] == cc.FEATURE_NAMES
    assert len(PARAMS["weights"]) == len(cc.FEATURE_NAMES)
    assert 0.5 < PARAMS["threshold"] < 1.0


def test_features_shape_and_short_or_silent_input():
    f = cc.features(chest_like(5))
    assert f is not None and len(f) == len(cc.FEATURE_NAMES) and np.all(np.isfinite(f))
    assert cc.features(np.zeros(SR * 5, dtype=np.float32)) is None
    assert cc.features(chest_like(5)[: SR // 2]) is None


def test_features_do_not_depend_on_volume_and_hiss_above_4khz_does_not_change_the_verdict():
    y = chest_like(6)
    a, b = np.array(cc.features(y)), np.array(cc.features(y * 0.05))
    assert np.allclose(a, b, atol=1e-3)
    noise = np.random.default_rng(1).standard_normal(len(y))
    hiss = 0.02 * (noise - low_pass(noise, 5000))        # only above 5 kHz, where an 8 kHz stethoscope has nothing
    p_clean, p_hiss = cc.check(y, PARAMS)[1], cc.check((y + hiss).astype(np.float32), PARAMS)[1]
    assert p_hiss < PARAMS["threshold"] and abs(p_hiss - p_clean) < 0.05


@pytest.mark.parametrize("seed", range(3))
def test_chest_like_recordings_pass(seed):
    assert cc.check(chest_like(8, seed), PARAMS)[0]
    assert cc.check(chest_like(8, seed, tone_hz=350), PARAMS)[0]     # wheeze stays a chest sound


@pytest.mark.parametrize("make", [coughs_in_air, voice_in_air])
def test_air_recordings_are_flagged(make):
    is_chest, p = cc.check(make(8), PARAMS)
    assert not is_chest and p >= PARAMS["threshold"]


def test_no_parameters_or_too_short_means_no_verdict():
    assert cc.check(coughs_in_air(8), None) == (True, None)
    assert cc.check(coughs_in_air(8)[: SR // 2], PARAMS) == (True, None)


def test_load_returns_none_for_missing_file_and_refuses_mismatched_features(tmp_path):
    assert cc.load(str(tmp_path / "absent.json")) is None
    bad = dict(PARAMS, feature_names=list(reversed(cc.FEATURE_NAMES)))
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        cc.load(str(path))


# --- analyzer and API -------------------------------------------------------

def write_wav(path, y):
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(SR)
        fh.writeframes((np.clip(y, -1, 1) * 32767).astype(np.int16).tobytes())
    return str(path)


def test_analyzer_refuses_air_recordings_with_a_clear_reason(tmp_path):
    import analyzer
    with pytest.raises(analyzer.NotChestRecording) as err:
        analyzer.analyze_audio(write_wav(tmp_path / "c.wav", coughs_in_air(10)))
    assert err.value.reason == "not_chest"
    assert isinstance(err.value, analyzer.RecordingUnusable)          # old callers still get a retake
    r = analyzer.analyze_audio(write_wav(tmp_path / "ok.wav", chest_like(10)))
    assert r["risk_level_output"] in {"Low", "Medium", "High"}


def test_analyzer_child_marks_air_spots_and_refuses_when_all_are_air(tmp_path):
    import analyzer
    good = write_wav(tmp_path / "a.wav", chest_like(10))
    air = write_wav(tmp_path / "c.wav", voice_in_air(10))
    silent = write_wav(tmp_path / "s.wav", np.zeros(SR * 10, dtype=np.float32))
    r = analyzer.analyze_child([good, air], symptoms="", age_months=24)
    assert [s.get("reason") for s in r["biomarkers"]["spots"]] == [None, "not_chest"]
    with pytest.raises(analyzer.NotChestRecording):
        analyzer.analyze_child([air, air])
    with pytest.raises(analyzer.RecordingUnusable) as err:            # mixed reasons: the general message
        analyzer.analyze_child([air, silent])
    assert not isinstance(err.value, analyzer.NotChestRecording)


def test_check_can_be_switched_off(tmp_path, monkeypatch):
    import analyzer
    monkeypatch.setattr(analyzer, "CHEST_CHECK", None)
    r = analyzer.analyze_audio(write_wav(tmp_path / "c.wav", coughs_in_air(10)))
    assert "risk_level_output" in r


def test_api_reports_not_chest_with_retake(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    import main
    c = TestClient(main.app)
    with open(write_wav(tmp_path / "c.wav", coughs_in_air(10)), "rb") as fh:
        r = c.post("/analyze", files={"file": ("rec.wav", fh, "audio/wav")})
    job = c.get(f"/status/{r.json()['job_id']}").json()
    assert job["status"] == "failed" and job["retake"] is True and job["reason"] == "not_chest"


# --- per-microphone settings ("inputs") -------------------------------------

def test_normalize_input():
    assert cc.normalize_input("Phone ") == "phone" and cc.normalize_input("chestpiece") == "chestpiece"
    assert cc.normalize_input("bluetooth") is None and cc.normalize_input(None) is None and cc.normalize_input(3) is None


def test_setting_for_overrides_only_the_named_input():
    params = dict(PARAMS, inputs={"phone": {"threshold": 0.99, "weights": [0] * 7}})
    assert cc.setting_for(params, "phone")["threshold"] == 0.99
    assert cc.setting_for(params, "phone")["weights"] == PARAMS["weights"]    # weights cannot be overridden
    for other in ("chestpiece", None, "unknown"):
        assert cc.setting_for(params, other)["threshold"] == PARAMS["threshold"]
    assert cc.setting_for(None, "phone") is None


def test_chestpiece_and_untold_verdicts_match_the_shared_setting():
    for seed in range(3):
        for y in (chest_like(seed=seed), coughs_in_air(seed=seed)):
            shared = cc.check(y, PARAMS)
            assert cc.check(y, PARAMS, input_device="chestpiece") == shared
            assert cc.check(y, PARAMS, input_device=None) == shared


def test_a_looser_phone_threshold_passes_more():
    y = coughs_in_air(seed=1)
    _, p = cc.check(y, PARAMS)
    loose = dict(PARAMS, inputs={"phone": {"threshold": min(1.0, p + 0.01)}})
    assert bool(cc.check(y, loose, input_device="phone")[0]) is True
    assert bool(cc.check(y, loose, input_device="chestpiece")[0]) == bool(cc.check(y, PARAMS)[0])


def test_floor_relative_features_shape():
    f = cc.features(chest_like(), SR, floor_percentile=20)
    assert f is not None and len(f) == len(PARAMS["weights"])
