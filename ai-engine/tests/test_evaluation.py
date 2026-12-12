"""Run from ai-engine/:  python -m pytest -q tests/test_evaluation.py"""
import os
import sys
from collections import Counter

import numpy as np

ENGINE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ENGINE_DIR)

import evaluation as ev  # noqa: E402
import pediatric_data as pdm  # noqa: E402
import train_robust as tr  # noqa: E402


# --- patient grouping of SPRSound files -------------------------------------

def test_named_files_use_patient_number():
    assert pdm.patient_key("00016281_3.7_1_p2_11812", "BioCAS2024/test2024_wav") == "sprs:00016281"
    assert pdm.patient_key("65101170_10.2_0_p1_1", "BioCAS2022/train2022_wav") == "sprs:65101170"


def test_anonymised_files_are_not_one_patient():
    a = pdm.patient_key("_0.5_1_p1_34878", "BioCAS2025/test2025_wav")
    b = pdm.patient_key("_6.2_0_p3_10370", "BioCAS2025/test2025_wav")
    c = pdm.patient_key("_0.5_1_p1_14442", "BioCAS2023/test2023_wav")
    assert a.startswith("sprs-anon:") and len({a, b, c}) == 3
    assert "00000000" not in a
    # same release, age and sex -> same pseudo-patient (kept together in one split)
    assert a == pdm.patient_key("_0.5_1_p4_34880", "BioCAS2025/test2025_wav")


# --- splits -----------------------------------------------------------------

def fake_recordings(n_patients=60, per_patient=3):
    recs = []
    for p in range(n_patients):
        label = p % 3
        for i in range(per_patient):
            recs.append({"key": f"p{p}_{i}.wav", "patient": f"p{p}", "label": label, "patient_label": label,
                         "source": "sprsound", "age": 1 + p % 15})
    return recs


def test_kfold_every_patient_tested_once_and_no_leak():
    recs = fake_recordings()
    tested = Counter()
    for fold in range(5):
        s = tr.kfold_split(recs, 5, fold, seed=42)
        pats = {name: {r["patient"] for r in s[name]} for name in ("train", "val", "test")}
        assert not (pats["train"] & pats["test"]) and not (pats["val"] & pats["test"]) and not (pats["train"] & pats["val"])
        assert sum(len(s[n]) for n in ("train", "val", "test")) == len(recs)
        tested.update(pats["test"])
    assert set(tested.values()) == {1} and len(tested) == 60


def test_split_manifest_round_trip(tmp_path):
    recs = fake_recordings()
    s = tr.split_by_patient(recs, seed=1)
    path = tmp_path / "split.json"
    tr.write_split_manifest(s, path, "test")
    again = tr.apply_split_manifest(recs, path)
    for name in ("train", "val", "test"):
        assert [r["key"] for r in s[name]] == [r["key"] for r in again[name]]


# --- statistics -------------------------------------------------------------

def test_wilson_interval():
    lo, hi = ev.wilson(23, 29)
    assert 0.6 < lo < 0.63 and 0.89 < hi < 0.92
    assert ev.wilson(0, 0) == [None, None]


def test_auc_matches_definition():
    y = [0, 0, 1, 1, 1, 0]
    s = [0.1, 0.4, 0.35, 0.8, 0.9, 0.2]
    pairs = [(a, b) for a, ya in zip(s, y) if ya for b, yb in zip(s, y) if not yb]
    expected = np.mean([1.0 if a > b else 0.5 if a == b else 0.0 for a, b in pairs])
    assert abs(ev.auc(y, s) - expected) < 1e-12
    assert ev.auc([1, 1], [0.2, 0.3]) is None


def test_bootstrap_ci_contains_estimate():
    rng = np.random.default_rng(0)
    groups = [[(int(rng.random() < 0.3),)] for _ in range(200)]
    lo, hi = ev.bootstrap_ci(groups, lambda it: float(np.mean([x[0] for x in it])), n_boot=500)
    est = np.mean([g[0][0] for g in groups])
    assert lo <= est <= hi


def fake_child_recordings(scores, truth):
    recs, probs = [], []
    for i, (sc, t) in enumerate(zip(scores, truth)):
        recs.append({"patient": f"c{i}", "label": ev.CRACKLE if t else ev.NORMAL, "age": 3.0})
        probs.append(np.array([0.0, 1 - sc, sc]))
    return recs, probs


def test_rule_is_chosen_on_validation_only():
    val = ev.child_draws(*fake_child_recordings([0.9, 0.8, 0.7, 0.2, 0.1, 0.6],
                                                [True, True, True, False, False, False]), draws=3)
    rule = ev.select_rule(val, "crackle", min_sensitivity=1.0)
    assert rule["threshold"] == 0.7          # highest threshold keeping all validation positives
    test = ev.child_draws(*fake_child_recordings([0.75, 0.65, 0.1], [True, True, False]), draws=3)
    res = ev.apply_rule(test, "crackle", rule["strategy"], rule["threshold"], n_boot=0)
    assert res["sensitivity"]["value"] == 0.5 and res["specificity"]["value"] == 1.0


def test_child_draws_keep_at_most_four_spots_and_any_rule():
    recs, probs = [], []
    for i in range(10):                      # one child, 10 recordings, one with crackles
        recs.append({"patient": "c0", "label": ev.CRACKLE if i == 0 else ev.NORMAL, "age": 0.5})
        probs.append(np.array([0.0, 0.9, 0.1]) if i else np.array([0.0, 0.2, 0.8]))
    cd = ev.child_draws(recs, probs, draws=400)
    share = cd["crackle"]["truth"].mean()
    assert abs(share - 0.4) < 0.08           # crackle recording is in a 4-of-10 visit 40% of the time
    assert np.all((cd["crackle"]["max"] > 0.5) == cd["crackle"]["truth"])
