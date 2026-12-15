"""Cough module: onset gate, prompts, wiring into analyze_child. Run from ai-engine/: python -m pytest -q tests"""
import os
import sys

import numpy as np
import pytest

ENGINE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ENGINE_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cough as cg  # noqa: E402
import prompts as hp  # noqa: E402
import analyzer  # noqa: E402
from test_engine import breath_like, write_wav  # noqa: E402

SR = cg.SAMPLE_RATE


def bursts(times, seconds=10, seed=0):
    """Quiet room noise with short loud noise bursts (cough-like envelopes) starting at `times`."""
    rng = np.random.default_rng(seed)
    y = 0.001 * rng.standard_normal(seconds * SR)
    for t in times:
        n = int(0.25 * SR)
        env = np.exp(-np.arange(n) / (0.06 * SR))
        s = int(t * SR)
        y[s:s + n] += 0.5 * env * rng.standard_normal(n)
    return np.clip(y, -1, 1).astype(np.float32)


def test_onset_gate_finds_each_burst_once():
    on = cg.find_onsets(bursts([1.0, 2.5, 4.0, 6.0]))
    assert [round(o / SR, 1) for o in on] == [1.0, 2.5, 4.0, 6.0]


def test_onset_gate_ignores_silence_and_steady_noise():
    assert cg.find_onsets(np.zeros(5 * SR, np.float32)) == []
    rng = np.random.default_rng(1)
    assert cg.find_onsets((0.1 * rng.standard_normal(5 * SR)).astype(np.float32)) == []


def test_windows_and_features_shape():
    y = bursts([0.05, 9.7])  # windows at the edges are padded to full length
    ws = [cg.candidate_window(y, o) for o in cg.find_onsets(y)]
    assert all(len(w) == SR for w in ws)
    f = cg.features(np.stack(ws))
    assert tuple(f.shape) == (len(ws), 1, 64, 101)
    # level does not matter (phone gain, distance); away from the edges, where padding adds digital silence
    y = bursts([2.0, 5.0])
    ws = [cg.candidate_window(y, o) for o in cg.find_onsets(y)]
    assert np.allclose(cg.features(np.stack(ws)).numpy(), cg.features(0.1 * np.stack(ws)).numpy(), atol=1e-3)


def test_longest_run():
    assert cg.longest_run([]) == 0
    assert cg.longest_run([1.0]) == 1
    assert cg.longest_run([1.0, 1.5, 2.0, 5.0, 5.4]) == 3
    assert cg.longest_run([0, 0.5, 1.0, 1.5, 2.0, 2.5]) == 6


@pytest.mark.parametrize("times,fits,enough", [
    ([1, 3, 5, 7, 9], False, True),                  # separate coughs
    ([1 + 0.4 * i for i in range(8)], True, True),  # a run of 8 within 0.5 s gaps
    ([1 + 0.4 * i for i in range(7)], False, True),  # a run of 7 is not enough
    ([1 + 0.6 * i for i in range(10)], False, True), # gaps over 0.5 s
    ([1, 1.4], False, False),                        # too few coughs
])
def test_summary_and_prompts(times, fits, enough):
    s = cg.cough_summary(times, 10, 20.0, 0.5)
    assert s["coughing_fits"] is fits and s["enough_coughs"] is enough
    assert s["barking_cough"] is None and s["validated_on_children"] is False
    on = hp.load_config(env={})
    on["enabled"]["coughing_fits"] = True       # off in the shipped settings; switched on here to test the rule
    ids = [p["id"] for p in hp.build(cough={"usable": True, **s}, cfg=on, cough_days=3)["shown"]]
    assert ("coughing_fits" in ids) is fits
    assert ("record_cough_again" in ids) is (not enough)
    ids_default = [p["id"] for p in hp.build(cough={"usable": True, **s}, cfg=hp.load_config(env={}))["shown"]]
    assert "coughing_fits" not in ids_default and "cough_how_long" in ids_default


def test_cough_question_from_symptoms_without_a_recording():
    cfg = hp.load_config(env={})
    assert [p["id"] for p in hp.build(cough_reported=True, cfg=cfg)["shown"]] == ["cough_how_long"]
    assert hp.build(cough_reported=False, cfg=cfg)["shown"] == []


def test_coughing_fits_text_is_not_convulsions():
    assert analyzer.parse_symptoms("coughing fits, vomits after cough")[1] == []
    assert analyzer.parse_symptoms("cough fits")[1] == []
    assert analyzer.parse_symptoms("had fits yesterday")[1] == ["convulsions"]
    assert analyzer.parse_symptoms("degedege")[1] == ["convulsions"]


def test_shipped_cough_model_loads_with_a_validation_threshold():
    assert 0 < analyzer.COUGH_THRESHOLD < 1
    assert analyzer._cough_ck["metrics"]["val_specificity_target"] == 0.95


def test_cough_recording_adds_prompts_but_never_changes_the_assessment(tmp_path):
    spot = write_wav(tmp_path / "a.wav", breath_like(10))
    cough_file = write_wav(tmp_path / "c.wav", bursts([1, 3, 5, 7, 9], seconds=12))
    base = analyzer.analyze_child([spot], symptoms="", age_months=24, breaths_per_minute=30)
    with_cough = analyzer.analyze_child([spot], symptoms="", age_months=24, breaths_per_minute=30,
                                        cough_path=cough_file)
    for k in ("preliminary_assessment", "risk_level_output", "explanation"):
        assert base[k] == with_cough[k]
    assert base["biomarkers"]["cough"] is None and base["prompts"] == [] and base["prompts_note"] is None
    c = with_cough["biomarkers"]["cough"]
    assert c["usable"] is True and c["candidates_checked"] == 5 and c["barking_cough"] is None
    assert with_cough["prompts_note"] == hp.NOTE
    assert any(p["id"] in ("cough_how_long", "record_cough_again") for p in with_cough["prompts"])


def test_silent_cough_recording_asks_to_record_again(tmp_path):
    spot = write_wav(tmp_path / "a.wav", breath_like(10))
    silent = write_wav(tmp_path / "c.wav", np.zeros(5 * SR, np.float32))
    r = analyzer.analyze_child([spot], symptoms="cough", cough_path=silent)
    assert r["biomarkers"]["cough"]["usable"] is False
    assert [p["id"] for p in r["prompts"]] == ["cough_how_long", "record_cough_again"]
    r = analyzer.analyze_child([spot], symptoms="cough for 3 weeks", cough_path=silent)
    assert [p["id"] for p in r["prompts"]] == ["cough_14_days", "record_cough_again"]


def test_api_child_accepts_an_optional_cough_file(tmp_path):
    from fastapi.testclient import TestClient
    import main
    c = TestClient(main.app)
    spot = write_wav(tmp_path / "a.wav", breath_like(10))
    cough_file = write_wav(tmp_path / "c.wav", bursts([1, 3, 5], seconds=8))
    files = [("files", ("spot1.wav", open(spot, "rb"), "audio/wav")),
             ("cough_file", ("cough.wav", open(cough_file, "rb"), "audio/wav"))]
    r = c.post("/analyze_child", files=files, data={"age_months": "30"})
    assert r.status_code == 200
    job = c.get(f"/status/{r.json()['job_id']}").json()
    assert job["status"] == "completed"
    assert len(job["result"]["biomarkers"]["spots"]) == 1
    assert job["result"]["biomarkers"]["cough"]["usable"] is True
