"""Health-worker prompts (prompts.py) and their wiring into analyze_child.
Run from ai-engine/: python -m pytest -q tests"""
import os
import re
import sys

import pytest

ENGINE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ENGINE_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import prompts as hp  # noqa: E402
import analyzer  # noqa: E402
from test_engine import breath_like, write_wav  # noqa: E402

ORDER = ["stridor_listen", "record_again_chest", "breathing_recount", "cough_14_days", "crackles_listen_again",
         "wheeze_ask_before", "cough_how_long", "record_cough_again", "coughing_fits"]


def cfg(**env):
    return hp.load_config(env=env)


def everything(c, **over):
    """Inputs that fire every prompt."""
    kw = dict(stridor_heard=True, unusable_spots=[3], crackles=True, wheeze=True, cough_reported=True,
              audio_breathing={"recount_advised": True, "agrees_with_count": False},
              cough={"usable": True, "coughs_detected": 2, "enough_coughs": False, "coughing_fits": True}, cfg=c)
    kw.update(over)
    return hp.build(**kw)


def test_catalogue_order_and_schema():
    assert hp.IDS == ORDER
    for pid in ORDER:
        p = hp.make(pid, cfg())
        for k in ("id", "priority", "group", "text", "text_sw", "text_sw_status", "why", "source", "validated",
                  "changes_classification", "version"):
            assert k in p, (pid, k)
        assert p["changes_classification"] is False and p["text_sw_status"] == "draft"
        assert p["text"] and p["text_sw"] and p["why"] and p["source"]
        if not p["validated"]:
            assert p["validation_note"]


def test_wording_names_no_diagnosis_and_never_says_skip():
    for p in hp.CATALOGUE:
        for text in [p["text"], p["text_sw"]] + [v[k] for v in p.get("variants", {}).values() for k in v]:
            low = text.lower()
            assert "pneumonia" not in low and "nimonia" not in low
            assert not re.search(r"\b(has|have) (pneumonia|asthma|tb|pertussis|whooping)|diagnos", low), text
            assert "skip" not in low and "no need" not in low


def test_stridor_and_cough_rerecord_marked_not_validated_and_fits_off():
    assert hp.make("stridor_listen", cfg())["validated"] is False
    assert hp.make("record_cough_again", cfg())["validated"] is False
    c = cfg()
    assert c["enabled"]["coughing_fits"] is False
    assert all(v for k, v in c["enabled"].items() if k != "coughing_fits")


def test_cap_of_three_in_priority_order():
    r = everything(cfg())
    assert [p["id"] for p in r["shown"]] == ORDER[:3]
    assert [p["id"] for p in r["not_shown"]] == ["crackles_listen_again", "wheeze_ask_before", "cough_how_long",
                                                 "record_cough_again"]      # fits off, cough days unknown
    assert [p["priority"] for p in r["shown"]] == [1, 2, 3]


def test_off_switches():
    r = everything(cfg(PROMPTS_OFF="stridor_listen, record_again_chest,not_a_prompt"))
    assert [p["id"] for p in r["shown"]] == ["breathing_recount", "crackles_listen_again", "wheeze_ask_before"]
    every_off = cfg(PROMPTS_OFF=",".join(ORDER))
    assert everything(every_off, cough_days=40) == {"shown": [], "not_shown": [], "followups": {}}


@pytest.mark.parametrize("setting,days,fires", [("", 13, False), ("", 14, True), ("30", 14, False),
                                                 ("30", 30, True), ("21", 14, True)])   # 21 is not allowed -> 14
def test_cough_days_cut_off_setting(setting, days, fires):
    c = cfg(PROMPTS_COUGH_DAYS=setting)
    r = hp.build(cough_reported=True, cough_days=days, cfg=c)
    ids = [p["id"] for p in r["shown"]]
    assert ("cough_14_days" in ids) is fires
    assert "cough_how_long" not in ids          # the days are known
    if fires:
        assert str(c["cough_days_threshold"]) in r["shown"][0]["text"]


def test_cough_how_long_has_a_follow_up_at_the_cut_off():
    r = hp.build(cough_reported=True, cfg=cfg(PROMPTS_COUGH_DAYS="30"))
    assert [p["id"] for p in r["shown"]] == ["cough_how_long"]
    f = r["followups"]["cough_how_long"]
    assert f["id"] == "cough_14_days" and f["when_days_at_least"] == 30 and "30 days" in f["text"]


def test_breathing_recount_variants_and_record_again_spots():
    c = cfg()
    plain = hp.build(audio_breathing={"recount_advised": True, "agrees_with_count": False}, cfg=c)["shown"][0]
    need = hp.build(audio_breathing={"recount_advised": True, "agrees_with_count": None}, cfg=c)["shown"][0]
    assert "variant" not in plain and need["variant"] == "count_needed" and "IMCI needs your count" in need["text"]
    assert hp.build(audio_breathing={"recount_advised": False}, cfg=c)["shown"] == []
    again = hp.build(unusable_spots=[4, 2], cfg=c)["shown"][0]
    assert again["id"] == "record_again_chest" and again["spots"] == [2, 4]


def test_nothing_fires_for_a_quiet_visit():
    assert hp.build(cfg=cfg()) == {"shown": [], "not_shown": [], "followups": {}}


def test_shipped_config_file_is_valid():
    c = hp.load_config(env={})
    assert c["max_shown"] == 3 and c["cough_days_threshold"] in hp.ALLOWED_COUGH_DAYS
    assert set(c["enabled"]) == set(ORDER)


def test_prompts_never_change_the_child_result(tmp_path, monkeypatch):
    spots = [write_wav(tmp_path / f"s{i}.wav", breath_like(10, seed=i)) for i in range(2)]
    kw = dict(symptoms="cough, fever", age_months=24, breaths_per_minute=30)
    with_prompts = analyzer.analyze_child(spots, cough_days=20, **kw)
    monkeypatch.setenv("PROMPTS_OFF", ",".join(ORDER))
    without = analyzer.analyze_child(spots, **kw)
    for k in ("preliminary_assessment", "risk_level_output", "explanation", "notes"):
        assert with_prompts[k] == without[k]
    for k in ("prob_pneumonia", "prob_asthma", "prob_normal", "prob_stridor", "stridor_flag", "sound_finding",
              "ai_diagnosis", "fast_breathing"):
        assert with_prompts["biomarkers"][k] == without["biomarkers"][k]
    assert without["prompts"] == [] and without["prompts_note"] is None
    ids = [p["id"] for p in with_prompts["prompts"]]
    assert "cough_14_days" in ids and with_prompts["biomarkers"]["cough_days"] == 20
    assert with_prompts["biomarkers"]["cough_days_source"] == "entered"
    assert with_prompts["prompts_version"] == hp.load_config()["version"]


def test_cough_days_read_from_the_symptoms_text():
    assert analyzer.cough_days_from_text("cough for 3 weeks, fever") == 21
    assert analyzer.cough_days_from_text("kikohozi siku 20") == 20
    assert analyzer.cough_days_from_text("anakohoa wiki 2") == 14
    assert analyzer.cough_days_from_text("fever 3 days, cough") is None     # the days belong to the fever
    assert analyzer.cough_days_from_text("no cough for 3 weeks") is None
    assert analyzer.cough_days_from_text("") is None


def test_api_child_accepts_cough_days(tmp_path):
    from fastapi.testclient import TestClient
    import main
    c = TestClient(main.app)
    spot = write_wav(tmp_path / "a.wav", breath_like(10))
    r = c.post("/analyze_child", files=[("files", ("spot1.wav", open(spot, "rb"), "audio/wav"))],
               data={"age_months": "30", "symptoms": "cough", "cough_days": "15"})
    assert r.status_code == 200
    job = c.get(f"/status/{r.json()['job_id']}").json()
    assert job["status"] == "completed"
    assert "cough_14_days" in [p["id"] for p in job["result"]["prompts"]]
    bad = c.post("/analyze_child", files=[("files", ("spot1.wav", open(spot, "rb"), "audio/wav"))],
                 data={"cough_days": "-2"})
    assert bad.status_code == 422


def test_every_prompt_has_a_kiswahili_why_draft():
    for p in hp.CATALOGUE:
        assert p.get("why_sw"), p["id"]
