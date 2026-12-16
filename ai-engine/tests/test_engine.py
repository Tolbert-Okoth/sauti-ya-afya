"""Run from ai-engine/:  python -m pytest -q tests"""
import os
import sys
import wave

import numpy as np
import pytest

ENGINE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ENGINE_DIR)

import audio_pipeline as ap  # noqa: E402
import analyzer  # noqa: E402
import imci  # noqa: E402

SR = ap.SAMPLE_RATE


def breath_like(seconds=10, seed=0):
    """Noise low-passed at 600 Hz, as the chest wall filters breath sounds, with a slow breathing envelope
    plus a faint tone. Broadband noise would sound like an air recording and the not-a-chest check would
    (rightly) reject it."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    spectrum = np.fft.rfft(rng.standard_normal(len(t)))
    noise = np.fft.irfft(spectrum * (np.fft.rfftfreq(len(t), 1 / SR) <= 600), n=len(t))
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 0.3 * t)
    y = 0.1 * envelope * noise + 0.02 * np.sin(2 * np.pi * 400 * t)
    return (y / np.max(np.abs(y)) * 0.5).astype(np.float32)


def write_wav(path, y):
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(SR)
        fh.writeframes((np.clip(y, -1, 1) * 32767).astype(np.int16).tobytes())
    return str(path)


# --- pipeline -------------------------------------------------------------

def test_spectrogram_is_not_binary():
    img = np.array(ap.spectrogram_image(breath_like(5)))
    assert len(np.unique(img)) > 50


def test_spectrogram_does_not_depend_on_volume():
    y = breath_like(5)
    loud = np.array(ap.spectrogram_image(y), dtype=float)
    quiet = np.array(ap.spectrogram_image(y * 0.05), dtype=float)
    assert np.mean(np.abs(loud - quiet)) < 2.0


def test_windows_pad_tail_and_drop_tiny_pieces():
    assert len(ap.split_windows(np.zeros(SR * 12, dtype=np.float32))) == 3   # 5 + 5 + 2(padded)
    assert len(ap.split_windows(np.zeros(SR * 11, dtype=np.float32))) == 2   # 1 s tail dropped
    assert all(len(w) == ap.WINDOW_SAMPLES for w in ap.split_windows(np.zeros(SR * 12, dtype=np.float32)))



def test_window_with_a_little_clipping_is_dropped():
    """More than 0.1% of samples at full scale (here 0.5%) marks the window as distorted; a few peaks do not."""
    w = breath_like(5) * 0.5
    clipped = w.copy()
    clipped[::200] = 1.0                       # 0.5% of samples at full scale
    assert ap.window_quality(clipped) == (False, "clipped")
    few = w.copy()
    few[::2000] = 1.0                          # 0.05%
    assert ap.window_quality(few) == (True, "")


def test_too_loud_recording_asks_to_record_again(tmp_path):
    y = np.clip(breath_like(10, seed=4) * 8, -1, 1)   # driven far past full scale
    with pytest.raises(analyzer.RecordingUnusable, match="too loud"):
        analyzer.analyze_audio(write_wav(tmp_path / "loud.wav", y))

# --- analysis -------------------------------------------------------------

def test_analysis_is_deterministic_and_probabilities_are_consistent(tmp_path):
    path = write_wav(tmp_path / "a.wav", breath_like(10))
    r1 = analyzer.analyze_audio(path)
    r2 = analyzer.analyze_audio(path)
    assert r1 == r2
    b = r1["biomarkers"]
    if analyzer.MULTILABEL:
        # v8: independent crackle / wheeze scores; "normal" = neither
        assert abs(b["prob_normal"] - (1 - b["prob_pneumonia"]) * (1 - b["prob_asthma"])) < 0.01
        assert 0.0 <= b["prob_stridor"] <= 1.0 and isinstance(b["stridor_flag"], bool)
    else:
        assert abs(b["prob_pneumonia"] + b["prob_asthma"] + b["prob_normal"] - 1.0) < 0.01


def test_volume_does_not_change_the_verdict(tmp_path):
    y = breath_like(10, seed=3)
    loud = analyzer.analyze_audio(write_wav(tmp_path / "loud.wav", y))["biomarkers"]
    quiet = analyzer.analyze_audio(write_wav(tmp_path / "quiet.wav", y * 0.1))["biomarkers"]
    assert loud["ai_diagnosis"] == quiet["ai_diagnosis"]
    assert abs(loud["prob_pneumonia"] - quiet["prob_pneumonia"]) < 0.05


def test_silence_is_rejected_not_low_risk(tmp_path):
    path = write_wav(tmp_path / "silence.wav", np.zeros(SR * 10, dtype=np.float32))
    with pytest.raises(analyzer.RecordingUnusable):
        analyzer.analyze_audio(path)


def test_too_short_is_rejected(tmp_path):
    path = write_wav(tmp_path / "short.wav", breath_like(1))
    with pytest.raises(analyzer.RecordingUnusable):
        analyzer.analyze_audio(path)


def test_symptoms_do_not_change_probabilities_but_danger_signs_escalate(tmp_path):
    path = write_wav(tmp_path / "a.wav", breath_like(10))
    base = analyzer.analyze_audio(path)
    with_symptoms = analyzer.analyze_audio(path, symptoms="fever, cough, convulsions")
    for k in ("prob_pneumonia", "prob_asthma", "prob_normal"):
        assert base["biomarkers"][k] == with_symptoms["biomarkers"][k]
    assert with_symptoms["risk_level_output"] == "High"
    assert "convulsions" in with_symptoms["biomarkers"]["danger_signs"]


# decide() takes CALIBRATED probabilities; v7 thresholds: crackles 0.27, wheeze 0.22, Low risk needs normal >= 0.90.
@pytest.mark.parametrize("probs,threshold,expected", [
    ({"Asthma": 0.03, "Normal": 0.93, "Pneumonia": 0.04}, 0.75, ("Normal", "Low")),
    ({"Asthma": 0.05, "Normal": 0.8, "Pneumonia": 0.15}, 0.75, ("Inconclusive", "Medium")),   # below the Low gate
    ({"Asthma": 0.2, "Normal": 0.6, "Pneumonia": 0.2}, 0.75, ("Inconclusive", "Medium")),
    ({"Asthma": 0.1, "Normal": 0.1, "Pneumonia": 0.8}, 0.75, ("Pneumonia", "High")),
    ({"Asthma": 0.05, "Normal": 0.65, "Pneumonia": 0.30}, 0.75, ("Suspected Pneumonia", "Medium")),  # not top class
    ({"Asthma": 0.55, "Normal": 0.3, "Pneumonia": 0.15}, 0.75, ("Suspected Asthma", "Medium")),
])
def test_decide(probs, threshold, expected):
    import calibration as cal
    assert cal.decide(probs, threshold, {"crackle": 0.27, "wheeze": 0.22}, 0.9) == expected


def test_shipped_thresholds_come_from_the_calibration_file():
    assert analyzer.RECORDING_THRESHOLDS == {k: analyzer.CALIBRATION["recording_thresholds"][k] for k in ("crackle", "wheeze")}
    assert analyzer.NORMAL_LOW_MIN == analyzer.CALIBRATION["normal_low_min"]


def test_analysis_reports_calibrated_and_raw_probabilities(tmp_path):
    b = analyzer.analyze_audio(write_wav(tmp_path / "c.wav", breath_like(10, seed=5)))["biomarkers"]
    raw = b["raw_model_probabilities"]
    if analyzer.MULTILABEL:
        assert set(raw) == {"crackles", "wheeze", "normal", "stridor"}
        assert b["finding_thresholds"]["stridor"] == analyzer.STRIDOR_THRESHOLD
    else:
        assert set(raw) == {"crackles", "wheeze", "normal"} and abs(sum(raw.values()) - 1) < 0.01
    assert b["finding_thresholds"]["crackles"] == analyzer.RECORDING_THRESHOLDS["crackle"]
    assert b["finding_thresholds"]["normal_for_low_risk"] == max(0.75, analyzer.NORMAL_LOW_MIN)
    assert b["sound_finding"] in {"crackles", "wheeze", "crackles and wheeze", "normal"}


def test_threshold_is_clamped():
    assert analyzer.clamp_threshold(5) == analyzer.MAX_THRESHOLD
    assert analyzer.clamp_threshold(0) == analyzer.MIN_THRESHOLD
    assert analyzer.clamp_threshold("nan") == analyzer.DEFAULT_THRESHOLD


# --- symptoms -------------------------------------------------------------

@pytest.mark.parametrize("text,present,danger", [
    ("no fever, no cough, breathing fine", [], []),
    ("wheezing and coughing", ["cough", "wheeze"], []),
    ("fever but no cough", ["fever"], []),
    ("homa na kikohozi", ["fever", "cough"], []),
    ("hakuna homa", [], []),
    ("unable to drink, chest indrawing", [], ["unable_to_drink_or_breastfeed", "chest_indrawing"]),
    ("mtoto hawezi kunyonya", [], ["unable_to_drink_or_breastfeed"]),
    ("shortness of breath", ["difficulty_breathing"], []),
])
def test_parse_symptoms(text, present, danger):
    got_present, got_danger = analyzer.parse_symptoms(text)
    assert sorted(got_present) == sorted(present)
    assert sorted(got_danger) == sorted(danger)


# --- API ------------------------------------------------------------------

@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    import main
    return TestClient(main.app), main


def test_api_happy_path(client, tmp_path):
    c, _ = client
    path = write_wav(tmp_path / "a.wav", breath_like(10))
    with open(path, "rb") as fh:
        r = c.post("/analyze", files={"file": ("rec.wav", fh, "audio/wav")}, data={"threshold": "0.75"})
    assert r.status_code == 200
    job = c.get(f"/status/{r.json()['job_id']}").json()
    assert job["status"] == "completed"
    assert job["result"]["risk_level_output"] in {"Low", "Medium", "High"}


def test_api_silence_fails_with_retake(client, tmp_path):
    c, _ = client
    path = write_wav(tmp_path / "s.wav", np.zeros(SR * 10, dtype=np.float32))
    with open(path, "rb") as fh:
        r = c.post("/analyze", files={"file": ("rec.wav", fh, "audio/wav")})
    job = c.get(f"/status/{r.json()['job_id']}").json()
    assert job["status"] == "failed" and job.get("retake") is True


def test_api_rejects_bad_extension_and_traversal_name(client):
    c, _ = client
    r = c.post("/analyze", files={"file": ("../../evil.m3u8", b"#EXTM3U", "audio/x-mpegurl")})
    assert r.status_code == 415


def test_api_rejects_oversized_upload(client, monkeypatch):
    c, main = client
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 1000)
    r = c.post("/analyze", files={"file": ("rec.wav", b"0" * 5000, "audio/wav")})
    assert r.status_code == 413
    assert not os.listdir(main.UPLOAD_DIR) or all(not f.endswith(".wav") for f in os.listdir(main.UPLOAD_DIR))


def test_api_key_enforced_when_configured(client, monkeypatch):
    c, main = client
    monkeypatch.setattr(main, "API_KEY", "secret")
    assert c.get("/status/abc").status_code == 401
    assert c.get("/status/abc", headers={"X-API-Key": "secret"}).status_code == 404


def test_api_key_accepts_any_of_several_codes(client, monkeypatch):
    c, main = client
    monkeypatch.setattr(main, "API_KEY", "clinic-code-one, clinic-code-two")
    assert c.get("/status/abc", headers={"X-API-Key": "clinic-code-two"}).status_code == 404
    assert c.get("/status/abc", headers={"X-API-Key": "clinic-code-one"}).status_code == 404
    assert c.get("/status/abc", headers={"X-API-Key": "clinic-code"}).status_code == 401
    assert c.get("/status/abc").status_code == 401
    assert c.get("/").status_code == 200  # the wake-up page stays open


def test_jobs_expire(client, monkeypatch):
    c, main = client
    with main.JOBS_LOCK:
        main.JOBS["old"] = {"status": "completed", "created": 0}
    assert c.get("/status/old").status_code == 404


# --- per-child (several chest spots, IMCI) --------------------------------

@pytest.mark.parametrize("crackles,wheeze,fast,age,present,danger,risk,starts", [
    (False, False, None, 24, [], ["convulsions"], "High", "Severe illness"),
    (True, False, False, 1, [], [], "High", "Young infant"),
    (False, False, True, 24, [], [], "High", "IMCI pneumonia signs"),
    (False, False, False, 24, [], ["chest_indrawing"], "High", "IMCI pneumonia signs"),
    (False, True, True, 24, [], [], "High", "Wheeze with fast breathing"),
    (True, False, None, 24, [], [], "Medium", "Crackles heard - count"),
    (True, False, False, 24, ["fever"], [], "Medium", "Crackles heard with fever"),
    (False, True, False, 24, [], [], "Medium", "Wheeze heard"),
    (False, False, False, 24, [], [], "Low", "No crackles or wheeze"),
])
def test_classify_child(crackles, wheeze, fast, age, present, danger, risk, starts):
    assessment, got_risk, _, explanation = analyzer.classify_child(crackles, wheeze, fast, age, present, danger)
    assert got_risk == risk and assessment.startswith(starts) and explanation


@pytest.mark.parametrize("crackles,wheeze,fast,danger,starts", [
    (False, False, False, [], "Possible stridor"),
    (True, True, None, [], "Possible stridor"),        # stridor outranks crackles / wheeze
    (False, False, False, ["convulsions"], "Severe illness"),
])
def test_stridor_flag_routes_to_urgent_referral(crackles, wheeze, fast, danger, starts):
    assessment, risk, _, explanation = analyzer.classify_child(crackles, wheeze, fast, 24, [], danger, stridor_heard=True)
    assert risk == "High" and assessment.startswith(starts) and "refer urgently" in explanation.lower()


def test_fast_breathing_cutoffs():
    import imci
    assert [imci.fast_breathing_cutoff(m) for m in (1, 6, 24, 72)] == [60, 50, 40, 30]
    assert imci.is_fast_breathing(24, 40) is True and imci.is_fast_breathing(24, 39) is False
    assert imci.is_fast_breathing(None, 50) is None and imci.is_fast_breathing(24, None) is None


def test_analyze_child_combines_spots_and_reports_unusable_ones(tmp_path):
    good = write_wav(tmp_path / "a.wav", breath_like(10))
    silent = write_wav(tmp_path / "s.wav", np.zeros(SR * 10, dtype=np.float32))
    r = analyzer.analyze_child([good, silent], symptoms="", age_months=24, breaths_per_minute=50)
    assert r["biomarkers"]["fast_breathing"] is True
    assert r["risk_level_output"] == "High"          # fast breathing alone meets the IMCI sign
    assert [s["usable"] for s in r["biomarkers"]["spots"]] == [True, False]
    assert set(r["biomarkers"]["call_strength"]) == {"crackles", "wheeze"}
    with pytest.raises(analyzer.RecordingUnusable):
        analyzer.analyze_child([silent])


def test_api_child_happy_path_and_limits(client, tmp_path):
    c, _ = client
    path = write_wav(tmp_path / "a.wav", breath_like(10))
    files = [("files", (f"spot{i}.wav", open(path, "rb"), "audio/wav")) for i in range(2)]
    r = c.post("/analyze_child", files=files, data={"age_months": "30", "breaths_per_minute": "32"})
    assert r.status_code == 200
    job = c.get(f"/status/{r.json()['job_id']}").json()
    assert job["status"] == "completed"
    assert len(job["result"]["biomarkers"]["spots"]) == 2 and job["result"]["explanation"]
    too_many = [("files", (f"s{i}.wav", open(path, "rb"), "audio/wav")) for i in range(5)]
    assert c.post("/analyze_child", files=too_many).status_code == 400


def test_api_child_saves_each_recording_input(client, tmp_path):
    c, _ = client
    path = write_wav(tmp_path / "a.wav", breath_like(10))

    def post(inputs):
        files = [("files", (f"spot{i}.wav", open(path, "rb"), "audio/wav")) for i in range(2)]
        data = {"age_months": "30"} if inputs is None else {"age_months": "30", "recording_inputs": inputs}
        return c.post("/analyze_child", files=files, data=data)

    r = post('["chestpiece", "phone"]')
    spots = c.get(f"/status/{r.json()['job_id']}").json()["result"]["biomarkers"]["spots"]
    assert [s["input"] for s in spots] == ["chestpiece", "phone"]
    none = c.get(f"/status/{post(None).json()['job_id']}").json()["result"]["biomarkers"]["spots"]
    assert [s["input"] for s in none] == ["unknown", "unknown"]
    odd = c.get(f"/status/{post('["usb", "phone"]').json()['job_id']}").json()["result"]["biomarkers"]["spots"]
    assert [s["input"] for s in odd] == ["unknown", "phone"]
    assert post("not json").status_code == 400
    assert post('["phone"]').status_code == 400        # one input per recording


def test_recording_input_never_changes_the_lung_scores(tmp_path):
    good = write_wav(tmp_path / "a.wav", breath_like(10))
    base = analyzer.analyze_child([good, good], age_months=24)["biomarkers"]
    tagged = analyzer.analyze_child([good, good], age_months=24, inputs=["phone", "chestpiece"])["biomarkers"]
    strip = lambda b: [{k: v for k, v in s.items() if k != "input"} for s in b["spots"]]
    assert strip(base) == strip(tagged)
    for key in ("prob_pneumonia", "prob_asthma", "prob_normal", "sound_finding", "ai_diagnosis"):
        assert base[key] == tagged[key]


# --- v8 front end and multi-label targets -----------------------------------

def test_v5_front_end_shape_volume_and_no_quantisation():
    y = breath_like(5)
    loud, quiet = ap.spectrogram_channels_v5(y), ap.spectrogram_channels_v5(y * 0.05)
    assert loud.shape == (2, ap.V5_N_MELS, ap.V5_FRAMES)
    assert float((loud - quiet).abs().mean()) < 0.01           # volume-independent
    assert len(np.unique(loud[0].numpy())) > 1000               # float, not 256 grey levels
    assert ap.window_tensor_v5(y).shape == (3, ap.V5_N_MELS, ap.V5_FRAMES)


def test_v5_short_frames_resolve_crackles_better_than_v4():
    """Clicks of ~5 ms every 400 ms: the short-window channel shows them with more contrast."""
    rng = np.random.default_rng(0)
    y = (rng.standard_normal(SR * 5) * 0.003).astype(np.float32)
    clicks = np.arange(0.3, 4.7, 0.4)
    n = np.arange(80)
    for t in clicks:
        i = int(t * SR)
        y[i:i + 80] += 0.05 * np.exp(-n / 15) * np.sin(2 * np.pi * 600 * n / SR)
    short = ap.spectrogram_channels_v5(y)[0].mean(0).numpy()
    on = np.zeros(len(short), bool)
    on[(clicks * 100).astype(int)] = True
    v5_contrast = (short[on].mean() - short[~on].mean()) * ap.TOP_DB
    old = np.asarray(ap.spectrogram_image(y))[:, :, 0].astype(float).mean(0) / 255.0
    on4 = np.zeros(len(old), bool)
    on4[np.round(clicks * len(old) / 5.0).astype(int)] = True
    v4_contrast = (old[on4].mean() - old[~on4].mean()) * ap.TOP_DB
    assert v5_contrast > 1.5 * v4_contrast


def test_window_targets_teach_both_findings_for_mixed_events():
    from pediatric_data import window_targets
    events = [(0.5, 1.5, "Wheeze+Crackle"), (6.0, 7.0, "Stridor"), (11.0, 12.0, "Normal")]
    assert window_targets(events, 0, 5) == (1.0, 1.0, 0.0)
    assert window_targets(events, 5, 10) == (0.0, 0.0, 1.0)
    assert window_targets(events, 10, 15) == (0.0, 0.0, 0.0)
    assert window_targets(events, 20, 25) is None


def test_v6_long_frames_resolve_wheeze_pitch_better_than_v5():
    """A steady 400 Hz tone (a wheeze) sits in fewer mel bands with the 128 ms channel than with the 64 ms one."""
    t = np.arange(SR * 5) / SR
    y = (0.1 * np.sin(2 * np.pi * 400 * t)).astype(np.float32)
    v5, v6 = ap.spectrogram_channels_v5(y)[1], ap.spectrogram_channels_v6(y)[1]
    assert v6.shape == v5.shape == (ap.V5_N_MELS, ap.V5_FRAMES)
    assert ap.window_tensor_v6(y).shape == (3, ap.V5_N_MELS, ap.V5_FRAMES)
    band = lambda ch: int((ch[:, 100:400].mean(1) > 0.8).sum())     # bands within ~16 dB of the peak
    assert band(v6) < band(v5)


@pytest.mark.skipif(not getattr(analyzer, "WHEEZE_SOURCE", None), reason="model has its own wheeze output")
def test_wheeze_score_comes_from_the_named_wheeze_model(tmp_path):
    """Shipped setup: v8 gives crackles and stridor, v7's Asthma probability gives wheeze."""
    import torch
    path = write_wav(tmp_path / "w.wav", breath_like(10, seed=3))
    _, usable, _, _, _, raw = analyzer.score_recording(path)
    net, wt, idx = analyzer.WHEEZE_SOURCE
    with torch.no_grad():
        v7 = torch.softmax(net(torch.stack([wt(w) for w in usable])), dim=1).mean(dim=0)[idx].item()
    assert raw["Asthma"] == pytest.approx(v7, abs=1e-6)
    assert analyzer.CALIBRATION["wheeze_from"]["model"] == "sauti_mobilenet_v7.pth"


def test_call_strength_is_display_only():
    t, clear = analyzer.CRACKLE_THRESHOLD, analyzer.CLEAR_FROM["crackles"]
    assert clear is not None and clear > t
    assert analyzer.call_strength(t - 0.01, t, clear) is None          # not called
    assert analyzer.call_strength(t, t, clear) == "weak"
    assert analyzer.call_strength(clear - 0.001, t, clear) == "weak"
    assert analyzer.call_strength(clear, t, clear) == "clear"
    assert analyzer.call_strength(0.9, 0.32, None) is None             # no validated band (wheeze)
    # The strength never changes the classification: classify_child takes only the yes/no calls.
    a = analyzer.classify_child(True, False, False, 24, [], [])
    b = analyzer.classify_child(True, False, False, 24, [], [])
    assert a == b


def test_spot_labels_follow_the_child_call(monkeypatch, tmp_path):
    """A spot names a finding only if the child is called for it and the spot reaches the child threshold.
    Here spot 1 is over the per-recording crackle cut but under the child crackle threshold: no crackle label."""
    ct, wt = analyzer.CRACKLE_THRESHOLD, analyzer.WHEEZE_THRESHOLD
    raws = [{"Pneumonia": ct - 0.06, "Asthma": wt + 0.4, "Normal": 0.2, "Stridor": 0.0},
            {"Pneumonia": 0.05, "Asthma": wt + 0.2, "Normal": 0.4, "Stridor": 0.0},
            {"Pneumonia": 0.05, "Asthma": wt - 0.1, "Normal": 0.6, "Stridor": 0.0}]
    calibrated = {"Pneumonia": 0.99, "Asthma": 0.99, "Normal": 0.0, "Stridor": 0.0}   # per-recording reads "both"
    it = iter(raws)
    monkeypatch.setattr(analyzer, "score_recording", lambda p, **k: (calibrated, [0], {}, 1, None, next(it)))
    monkeypatch.setattr(analyzer, "_audio_breathing", lambda *a, **k: None)
    r = analyzer.analyze_child(["a", "b", "c"], age_months=24)
    b = r["biomarkers"]
    assert b["sound_finding"] == "wheeze"
    assert [s["sound_finding"] for s in b["spots"]] == ["wheeze", "wheeze", "normal"]
    assert b["spots"][0]["prob_crackles"] == 0.99          # scores themselves are untouched


def _child_with_crackle_scores(monkeypatch, scores):
    it = iter([{"Pneumonia": c, "Asthma": 0.0, "Normal": 0.5, "Stridor": 0.0} for c in scores])
    calibrated = {"Pneumonia": 0.1, "Asthma": 0.1, "Normal": 0.8, "Stridor": 0.0}
    monkeypatch.setattr(analyzer, "score_recording", lambda p, **k: (calibrated, [0], {}, 1, None, next(it)))
    monkeypatch.setattr(analyzer, "_audio_breathing", lambda *a, **k: None)
    return analyzer.analyze_child([f"s{i}" for i in range(len(scores))], age_months=24)["biomarkers"]


@pytest.mark.parametrize("scores,called,labels,strength", [
    ([0.50, 0.10, 0.05], False, ["normal"] * 3, None),                         # one weak spot alone: no call
    ([0.50, 0.35, 0.05], True, ["crackles", "crackles", "normal"], "weak"),    # two spots >= 0.31
    ([0.40, 0.33], True, ["crackles", "crackles"], "weak"),                    # two-spot call below 0.45
    ([0.65, 0.10], True, ["crackles", "normal"], "clear"),                     # one clear spot is enough
    ([0.50], True, ["crackles"], "weak"),                                      # one usable spot: max >= 0.45
    ([0.40], False, ["normal"], None),
])
def test_two_spot_crackle_rule(monkeypatch, scores, called, labels, strength):
    """Two-spot rule (benchmarks/two_spot_rule.json): with 2+ spots, one spot >= 0.61 or two spots >= 0.31."""
    assert analyzer.CRACKLE_TWO_SPOT == 0.31 and analyzer.CLEAR_FROM["crackles"] == 0.61
    b = _child_with_crackle_scores(monkeypatch, scores)
    assert ("crackles" in b["sound_finding"]) is called
    assert [s["sound_finding"] for s in b["spots"]] == labels
    assert b["call_strength"]["crackles"] == strength
    assert b["prob_pneumonia"] == max(scores)                                  # still the highest spot score
    assert b["thresholds"]["crackles_two_spot"] == [0.61, 0.31]


# --- problem codes, severe pneumonia signs, young infants (Dec 16) ------------

def test_unusable_recordings_carry_a_problem_code(tmp_path):
    """Each failed spot says what was wrong as a fixed code the app turns into advice in its own language."""
    good = write_wav(tmp_path / "a.wav", breath_like(10))
    silent = write_wav(tmp_path / "s.wav", np.zeros(SR * 10, dtype=np.float32))
    loud = write_wav(tmp_path / "l.wav", np.clip(breath_like(10, seed=4) * 8, -1, 1))
    short = write_wav(tmp_path / "t.wav", breath_like(1))
    spots = analyzer.analyze_child([good, silent, loud, short], age_months=24)["biomarkers"]["spots"]
    assert spots[0]["usable"] and "problem" not in spots[0]
    assert [s["problem"] for s in spots[1:]] == ["quiet", "loud", "short"]
    with pytest.raises(analyzer.RecordingUnusable) as e:
        analyzer.analyze_child([loud, silent])
    assert e.value.problem == "loud"           # the first failed spot's problem, as its message


def test_api_failed_job_reports_the_problem(client, tmp_path):
    c, _ = client
    path = write_wav(tmp_path / "s.wav", np.zeros(SR * 10, dtype=np.float32))
    with open(path, "rb") as fh:
        r = c.post("/analyze_child", files=[("files", ("spot1.wav", fh, "audio/wav"))])
    job = c.get(f"/status/{r.json()['job_id']}").json()
    assert job["status"] == "failed" and job["retake"] is True
    assert job["reason"] == "unusable" and job["problem"] == "quiet"


@pytest.mark.parametrize("text,danger", [
    ("grunting", ["grunting"]),
    ("not feeding well", ["not_feeding_well"]),
    ("moves only when stimulated", ["moves_only_when_stimulated"]),
    ("abnormal temperature", ["abnormal_temperature"]),
    ("no grunting", []),
])
def test_new_danger_sign_phrases(text, danger):
    assert analyzer.parse_symptoms(text)[1] == danger


@pytest.mark.parametrize("age,danger,starts", [
    (24, ["grunting"], "Severe pneumonia signs - refer urgently"),
    (24, ["low_oxygen"], "Severe pneumonia signs - refer urgently"),
    (1, ["grunting"], "Severe pneumonia signs - refer urgently"),
    (1, ["not_feeding_well"], "Young infant: possible serious infection - refer urgently"),
    (1, ["moves_only_when_stimulated"], "Young infant: possible serious infection - refer urgently"),
    (1, ["abnormal_temperature"], "Young infant: possible serious infection - refer urgently"),
    (24, ["convulsions", "grunting"], "Severe illness - refer urgently"),   # general danger sign comes first
])
def test_severe_pneumonia_and_young_infant_signs_refer(age, danger, starts):
    assessment, risk, _, explanation = analyzer.classify_child(False, False, False, age, [], danger)
    assert assessment == starts and risk == "High" and "refer urgently" in explanation.lower()


def test_young_infant_signs_do_not_count_after_2_months():
    """Not feeding well is a young-infant sign; from 2 months the IMCI sick-child chart applies instead."""
    assert analyzer.classify_child(False, False, False, 6, [], ["not_feeding_well"])[1] == "Low"
    assert analyzer.classify_child(False, False, None, None, [], ["abnormal_temperature"])[1] == "Low"


def test_oxygen_saturation_cut_off():
    assert imci.oxygen_low(None) is None
    assert imci.oxygen_low(89) is True and imci.oxygen_low(90) is False


def test_low_oxygen_reading_refers_and_is_reported(tmp_path):
    good = write_wav(tmp_path / "a.wav", breath_like(10))
    r = analyzer.analyze_child([good], age_months=24, breaths_per_minute=30, spo2=88)
    assert r["preliminary_assessment"] == "Severe pneumonia signs - refer urgently"
    assert r["biomarkers"]["spo2"] == 88 and r["biomarkers"]["oxygen_low"] is True
    assert "low_oxygen" in r["biomarkers"]["danger_signs"]
    ok = analyzer.analyze_child([good], age_months=24, breaths_per_minute=30, spo2=96)
    assert ok["biomarkers"]["oxygen_low"] is False and "low_oxygen" not in ok["biomarkers"]["danger_signs"]


def test_api_takes_spo2_within_limits(client, tmp_path):
    c, _ = client
    path = write_wav(tmp_path / "a.wav", breath_like(10))
    with open(path, "rb") as fh:
        r = c.post("/analyze_child", files=[("files", ("spot1.wav", fh, "audio/wav"))],
                   data={"age_months": "24", "spo2": "85"})
    job = c.get(f"/status/{r.json()['job_id']}").json()
    assert job["result"]["biomarkers"]["oxygen_low"] is True
    with open(path, "rb") as fh:
        bad = c.post("/analyze_child", files=[("files", ("spot1.wav", fh, "audio/wav"))], data={"spo2": "120"})
    assert bad.status_code == 422
