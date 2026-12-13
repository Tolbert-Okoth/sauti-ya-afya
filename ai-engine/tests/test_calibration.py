"""Run from ai-engine/:  python -m pytest -q tests/test_calibration.py   (numpy only, no model needed)"""
import json
import os
import sys

import numpy as np
import pytest

ENGINE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ENGINE_DIR)

import calibration as cal  # noqa: E402

THRESHOLDS = {"crackle": 0.3, "wheeze": 0.25}


def overconfident_crackles(n=3000, seed=0):
    """True classes with crackles 15% of the time, and a 'model' that doubles crackle scores."""
    rng = np.random.default_rng(seed)
    y = rng.choice(3, n, p=[0.1, 0.75, 0.15])
    logits = rng.normal(0, 1, (n, 3)) + 2.0 * np.eye(3)[y]
    logits[:, 2] += 1.0                                   # class-balanced training pushes crackles up
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    return p, y


def test_identity_params_change_nothing():
    p = np.array([[0.2, 0.5, 0.3], [0.1, 0.1, 0.8]])
    np.testing.assert_allclose(cal.apply({"w": [1, 1, 1], "b": [0, 0, 0]}, p), p, atol=1e-6)


def test_fit_lowers_log_loss_and_keeps_probabilities_summing_to_one():
    p, y = overconfident_crackles()
    params = cal.fit(p, y, "vector")
    q = cal.apply(params, p)
    np.testing.assert_allclose(q.sum(1), 1.0, atol=1e-9)
    assert cal.nll(params, p, y) < cal.nll({"w": [1, 1, 1], "b": [0, 0, 0]}, p, y) - 0.01
    assert params["b"][cal.NORMAL] == 0.0
    assert q[:, 2].mean() < p[:, 2].mean()                # crackle scores come down
    assert abs(q[:, 2].mean() - (y == 2).mean()) < 0.03    # and match how often crackles really occur


def test_temperature_has_one_scale_and_no_offsets():
    p, y = overconfident_crackles(seed=1)
    params = cal.fit(p, y, "temperature")
    assert len(set(params["w"])) == 1 and params["b"] == [0.0, 0.0, 0.0]


def test_grouped_cv_runs():
    p, y = overconfident_crackles(600, seed=2)
    groups = np.arange(len(y)) // 5
    assert cal.grouped_cv_nll(p, y, groups, "vector") > 0


def test_pick_recording_threshold_keeps_recall():
    scores = np.array([0.9, 0.6, 0.4, 0.2, 0.1, 0.05])
    truth = np.array([1, 1, 1, 0, 1, 0], bool)
    t = cal.pick_recording_threshold(scores, truth, 0.75)
    assert t == 0.4 and (scores[truth] >= t).mean() >= 0.75


@pytest.mark.parametrize("probs,threshold,expected", [
    ({"Pneumonia": 0.8, "Asthma": 0.05, "Normal": 0.15}, 0.75, ("Pneumonia", "High")),
    ({"Pneumonia": 0.35, "Asthma": 0.05, "Normal": 0.60}, 0.75, ("Suspected Pneumonia", "Medium")),
    ({"Pneumonia": 0.35, "Asthma": 0.40, "Normal": 0.25}, 0.75, ("Suspected Pneumonia", "Medium")),  # crackles win
    ({"Pneumonia": 0.10, "Asthma": 0.30, "Normal": 0.60}, 0.75, ("Suspected Asthma", "Medium")),
    ({"Pneumonia": 0.10, "Asthma": 0.05, "Normal": 0.85}, 0.75, ("Normal", "Low")),
    ({"Pneumonia": 0.25, "Asthma": 0.20, "Normal": 0.55}, 0.75, ("Inconclusive", "Medium")),
])
def test_decide(probs, threshold, expected):
    assert cal.decide(probs, threshold, THRESHOLDS) == expected


def test_low_risk_needs_normal_min_too():
    probs = {"Pneumonia": 0.10, "Asthma": 0.05, "Normal": 0.85}
    assert cal.decide(probs, 0.75, THRESHOLDS, normal_min=0.9) == ("Inconclusive", "Medium")
    assert cal.decide(probs, 0.75, THRESHOLDS, normal_min=0.8) == ("Normal", "Low")


def test_load_refuses_missing_or_mismatched_file(tmp_path):
    model = tmp_path / "m.pth"
    model.write_bytes(b"weights")
    with pytest.raises(RuntimeError, match="not found"):
        cal.load(str(model))
    path = cal.calibration_path(str(model))
    with open(path, "w") as fh:
        json.dump({"classes": cal.CLASSES, "model_sha256": "0" * 64}, fh)
    with pytest.raises(RuntimeError, match="different model"):
        cal.load(str(model))
    with open(path, "w") as fh:
        json.dump({"classes": cal.CLASSES, "model_sha256": cal.sha256(str(model))}, fh)
    assert cal.load(str(model))["classes"] == cal.CLASSES


def test_shipped_calibration_matches_shipped_model():
    model = os.path.join(ENGINE_DIR, "sauti_mobilenet_v7.pth")
    c = cal.load(model)
    assert set(c["recording_thresholds"]) == {"crackle", "wheeze"}
    assert set(c["child_rules"]) == {"crackle", "wheeze"}


def test_platt_is_order_preserving_and_identity_at_a1_b0():
    c = {"outputs": ["crackle", "wheeze", "stridor"],
         "platt": {"crackle": {"a": 0.8, "b": -1.0}, "wheeze": {"a": 1.0, "b": 0.0}, "stridor": {"a": 1.0, "b": 0.0}}}
    s = np.array([[0.1, 0.2, 0.3], [0.5, 0.6, 0.7], [0.9, 0.95, 0.99]])
    q = np.array([cal.apply_platt(c, row) for row in s])
    np.testing.assert_allclose(q[:, 1:], s[:, 1:], atol=1e-6)
    assert np.all(np.diff(q[:, 0]) > 0) and np.all(q[:, 0] < s[:, 0])
    assert cal.is_multilabel(c) and not cal.is_multilabel({"classes": cal.CLASSES})
