"""
Score calibration and per-finding decision thresholds (numpy only).

Why: v7 was trained with class-balanced sampling, so its crackle probability runs about twice too high
(recordings scored ~0.5 had crackles ~1 in 4 times) and about 22% of normal recordings came out with
crackles as the top class. Calibration makes a score of 0.3 mean "about 3 in 10 recordings like this
have the finding"; per-finding thresholds then replace "take the top class".

Method: vector scaling on the log of the model's recording-level probabilities (mean of the window
softmax): q = softmax(w * log(p) + b), one scale and one offset per class (offset of Normal fixed at 0).
The three calibrated probabilities still sum to 1, so the API shape does not change. Temperature scaling
(one shared scale, no offsets) is fitted too, for comparison. Everything is fitted on the VALIDATION
split only and checked on the TEST split.

The fitted numbers live next to the model in <model>.calibration.json (written by calibrate.py) and are
loaded by analyzer.py. The file records the model's SHA-256, so a retrained model can't silently reuse
stale calibration.
"""
import hashlib
import json
import os

import numpy as np

EPS = 1e-6
CLASSES = ["Asthma", "Normal", "Pneumonia"]   # same order as analyzer.CLASSES / train_robust.CLASSES
NORMAL = 1


def _log(p):
    return np.log(np.clip(np.asarray(p, float), EPS, 1.0))


def _softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def apply(params, p):
    """Calibrated probabilities for raw probability vector(s) p (shape (3,) or (N, 3))."""
    w = np.asarray(params["w"], float)
    b = np.asarray(params["b"], float)
    return _softmax(w * _log(p) + b)


def nll(params, P, y):
    q = apply(params, P)
    return float(-np.mean(np.log(np.clip(q[np.arange(len(y)), y], 1e-12, 1.0))))


def fit(P, y, method="vector", l2=1e-3, iters=3000):
    """Fit vector scaling (w per class, b per class with b_Normal = 0) or temperature scaling (one w, b = 0)
    by minimising the log loss (convex in w and b) with gradient descent and a backtracking line search."""
    Z, y = _log(P), np.asarray(y, int)
    n, k = Z.shape
    Y = np.eye(k)[y]
    shared = method == "temperature"
    theta = np.array([1.0]) if shared else np.concatenate([np.ones(k), np.zeros(k)])

    def unpack(t):
        if shared:
            return np.full(k, t[0]), np.zeros(k)
        b = t[k:].copy()
        b[NORMAL] = 0.0
        return t[:k], b

    def loss_grad(t):
        w, b = unpack(t)
        q = _softmax(w * Z + b)
        loss = -np.mean(np.log(np.clip((q * Y).sum(1), 1e-12, 1))) + l2 * np.sum((w - 1) ** 2)
        r = (q - Y) / n
        gw = (r * Z).sum(0) + 2 * l2 * (w - 1)
        if shared:
            return loss, np.array([gw.sum()])
        gb = r.sum(0)
        gb[NORMAL] = 0.0
        return loss, np.concatenate([gw, gb])

    loss, g = loss_grad(theta)
    step = 1.0
    for _ in range(iters):
        while True:
            cand = theta - step * g
            c_loss, c_g = loss_grad(cand)
            if c_loss <= loss - 0.5 * step * g @ g or step < 1e-10:
                break
            step /= 2
        if abs(loss - c_loss) < 1e-12:
            theta, loss, g = cand, c_loss, c_g
            break
        theta, loss, g = cand, c_loss, c_g
        step = min(step * 2, 50.0)
    w, b = unpack(theta)
    return {"method": method, "w": [round(float(v), 5) for v in w], "b": [round(float(v), 5) for v in b]}


def grouped_cv_nll(P, y, groups, method, folds=5, seed=0):
    """Log loss of `method` under k-fold cross-validation that keeps each child in one fold."""
    P, y, groups = np.asarray(P, float), np.asarray(y, int), np.asarray(groups)
    ids = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    fold_of = {g: i % folds for i, g in enumerate(ids)}
    f = np.array([fold_of[g] for g in groups])
    losses = []
    for k in range(folds):
        tr, te = f != k, f == k
        if te.any() and tr.any():
            losses.append(nll(fit(P[tr], y[tr], method), P[te], y[te]) * te.sum())
    return float(np.sum(losses) / len(y))


def pick_recording_threshold(scores, truth, min_recall, grid=None):
    """Highest threshold (fewest false alarms) whose recall on these recordings is >= min_recall."""
    scores, truth = np.asarray(scores, float), np.asarray(truth, bool)
    grid = np.round(np.arange(0.99, 0.0, -0.01), 2) if grid is None else grid
    for t in grid:
        if truth.sum() and (scores[truth] >= t).mean() >= min_recall - 1e-12:
            return float(t)
    return float(grid[-1])


def findings(probs, thresholds):
    """(crackles, wheeze) heard in one recording: calibrated probability >= that finding's threshold."""
    return probs["Pneumonia"] >= thresholds["crackle"], probs["Asthma"] >= thresholds["wheeze"]


def decide(probs, threshold, thresholds, normal_min=0.0):
    """Diagnosis + risk for ONE recording from calibrated probabilities.

    A finding is reported when its calibrated probability reaches its own threshold (chosen on validation,
    see calibrate.py); crackles win over wheeze because they point to pneumonia. The admin confidence
    threshold then sets how sure the call is: below it a finding becomes "Suspected X" (Medium).
    "Nothing found" is Low risk only if the calibrated normal probability reaches both the admin threshold
    and normal_min (chosen on validation so recordings with crackles or wheeze get Low risk no more often
    than with the old top-class rule); otherwise it is "Inconclusive" (Medium).
    """
    crackles, wheeze = findings(probs, thresholds)
    if crackles or wheeze:
        top = "Pneumonia" if crackles else "Asthma"
        return (top, "High") if probs[top] >= threshold else (f"Suspected {top}", "Medium")
    low = probs["Normal"] >= max(threshold, normal_min)
    return ("Normal", "Low") if low else ("Inconclusive", "Medium")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def calibration_path(model_path):
    return os.path.splitext(model_path)[0] + ".calibration.json"


def is_multilabel(calibration):
    """True for model v8 calibration files (separate crackle / wheeze / stridor outputs, Platt scaling)."""
    return "outputs" in calibration


def apply_platt(calibration, scores):
    """Calibrated probabilities for raw sigmoid scores in calibration['outputs'] order (v8 models):
    q = sigmoid(a * logit(s) + b) per output, fitted on validation by calibrate_multilabel.py."""
    s = np.clip(np.asarray(scores, float), EPS, 1 - EPS)
    z = np.log(s / (1 - s))
    a = np.array([calibration["platt"][o]["a"] for o in calibration["outputs"]])
    b = np.array([calibration["platt"][o]["b"] for o in calibration["outputs"]])
    return 1.0 / (1.0 + np.exp(-(a * z + b)))


def load(model_path, check_hash=True, calibration_file=None):
    """Calibration file for a model; raises if it is missing or was fitted for a different model file.

    calibration_file: where the calibration lives if not next to the model (the engine keeps calibrations in the
    repository and the weights outside it)."""
    path = calibration_file or calibration_path(model_path)
    if not os.path.exists(path):
        raise RuntimeError(f"Calibration file not found: {path}. Run calibrate.py for this model.")
    with open(path, encoding="utf-8") as fh:
        cal = json.load(fh)
    if is_multilabel(cal):
        if cal["outputs"] != ["crackle", "wheeze", "stridor"]:
            raise RuntimeError(f"Calibration outputs {cal['outputs']} are not crackle, wheeze, stridor")
    elif cal.get("classes") != CLASSES:
        raise RuntimeError(f"Calibration classes {cal.get('classes')} != {CLASSES}")
    if check_hash and cal.get("model_sha256") != sha256(model_path):
        raise RuntimeError(f"{os.path.basename(path)} was fitted for a different model file. Re-run calibrate.py.")
    return cal
