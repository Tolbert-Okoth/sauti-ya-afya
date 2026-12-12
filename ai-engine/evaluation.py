"""
Shared evaluation helpers (numpy only): intervals, AUC, patient-level bootstrap, calibration,
age bands and the per-child decision rules.

Rules of the evaluation, used by evaluate_model.py, evaluate_children.py, train_robust.py and
cross_validate.py:
- Headline numbers come from the TEST split only. Validation is used for epoch selection and for
  choosing decision rules, so validation numbers are optimistic and are labelled as such.
- Child decision rules (how a child's chest spots are combined, and the threshold) are chosen on
  VALIDATION children and then applied unchanged to test children.
- Proportions get Wilson 95% intervals. AUC, macro recall and accuracy get 95% intervals from a
  bootstrap that resamples CHILDREN (recordings of one child are not independent).
"""
import random
from collections import defaultdict

import numpy as np

WHEEZE, NORMAL, CRACKLE = 0, 1, 2          # indices in train_robust.CLASSES: Asthma, Normal, Pneumonia
CLASS_NAMES = ["wheeze", "normal", "crackle"]
FINDINGS = {"crackle": CRACKLE, "wheeze": WHEEZE}
STRATEGIES = ("max", "top2_mean", "mean")
AGE_BANDS = (("<1 y", 0.0, 1.0), ("1-<5 y", 1.0, 5.0), ("5-<18 y", 5.0, 18.0))
MAX_SPOTS = 4                              # the app records up to 4 chest spots per child
N_BOOT = 2000


def r3(x):
    return None if x is None else round(float(x), 3)


def wilson(k, n, z=1.96):
    """Wilson score 95% interval for k successes out of n."""
    if not n:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [r3((c - h) / d), r3((c + h) / d)]


def proportion(k, n):
    return {"value": r3(k / n) if n else None, "k": int(k), "n": int(n), "ci95": wilson(k, n)}


def auc(y, s):
    """Area under the ROC curve (Mann-Whitney, ties averaged). None if only one class is present."""
    y = np.asarray(y, bool)
    s = np.asarray(s, float)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.bincount(inv, ranks) / cnt)[inv]
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def bootstrap_ci(groups, stat, n_boot=N_BOOT, seed=0):
    """95% percentile interval of stat(list_of_items) when whole groups (children) are resampled.

    groups: list of lists of items (one inner list per child). stat returns a number or None.
    """
    if not n_boot or not groups:
        return [None, None]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(groups), len(groups))
        v = stat([item for i in idx for item in groups[i]])
        if v is not None:
            values.append(v)
    if len(values) < n_boot // 2:
        return [None, None]
    return [r3(np.percentile(values, 2.5)), r3(np.percentile(values, 97.5))]


# ---------------------------------------------------------------------------
# Recording level
# ---------------------------------------------------------------------------
def confusion(items):
    """items: (label, prob vector or None). Returns 3x3 confusion (rows true, cols predicted) and #unusable."""
    cm = np.zeros((3, 3), int)
    unusable = 0
    for label, p in items:
        if p is None:
            unusable += 1
        else:
            cm[label, int(np.argmax(p))] += 1
    return cm, unusable


def macro_recall(items):
    cm, _ = confusion(items)
    rows = cm.sum(1)
    rec = [cm[i, i] / rows[i] for i in range(3) if rows[i]]
    return float(np.mean(rec)) if rec else None


def accuracy(items):
    cm, _ = confusion(items)
    return float(np.trace(cm) / cm.sum()) if cm.sum() else None


def finding_auc(items, finding):
    usable = [(lab, p) for lab, p in items if p is not None]
    idx = FINDINGS[finding]
    return auc([lab == idx for lab, _ in usable], [p[idx] for _, p in usable]) if usable else None


def recording_summary(recordings, probs, n_boot=N_BOOT):
    """Recording-level metrics with intervals. recordings carry 'label' and 'patient'; probs are
    mean-pooled class probabilities per recording (None = no usable window)."""
    items = [(r["label"], p) for r, p in zip(recordings, probs)]
    by_child = defaultdict(list)
    for r, item in zip(recordings, items):
        by_child[r["patient"]].append(item)
    groups = list(by_child.values())
    cm, unusable = confusion(items)
    out = {
        "recordings": int(cm.sum()), "unusable_recordings": unusable, "children": len(groups),
        "accuracy": {"value": r3(accuracy(items)), "ci95_child_bootstrap": bootstrap_ci(groups, accuracy, n_boot)},
        "macro_recall": {"value": r3(macro_recall(items)),
                         "ci95_child_bootstrap": bootstrap_ci(groups, macro_recall, n_boot)},
        "recall": {}, "precision": {}, "auc": {},
        "confusion_matrix": {"rows_true_cols_pred": CLASS_NAMES, "matrix": cm.tolist()},
        "note": "Wilson intervals treat recordings as independent and are too narrow when one child has "
                "several recordings; the child-bootstrap intervals do not have that problem.",
    }
    for i, name in enumerate(CLASS_NAMES):
        out["recall"][name] = proportion(cm[i, i], cm[i].sum())
        out["precision"][name] = proportion(cm[i, i], cm[:, i].sum())
    for finding in FINDINGS:
        out["auc"][finding] = {"value": r3(finding_auc(items, finding)),
                               "ci95_child_bootstrap": bootstrap_ci(groups, lambda it, f=finding: finding_auc(it, f),
                                                                    n_boot)}
    return out


def calibration_table(recordings, probs, finding, bins=(0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)):
    """Mean predicted probability vs observed share for one finding, in probability bins."""
    idx = FINDINGS[finding]
    s = np.array([p[idx] for p in probs if p is not None])
    y = np.array([r["label"] == idx for r, p in zip(recordings, probs) if p is not None])
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (s >= lo) & ((s < hi) | (hi == bins[-1]))
        if m.any():
            rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "recordings": int(m.sum()), "mean_predicted": r3(s[m].mean()),
                         "observed": r3(y[m].mean()), "observed_ci95": wilson(int(y[m].sum()), int(m.sum()))})
    ece = float(sum(abs(row["mean_predicted"] - row["observed"]) * row["recordings"] for row in rows) / max(len(s), 1))
    return {"bins": rows, "expected_calibration_error": r3(ece)}


def age_band(age):
    for name, lo, hi in AGE_BANDS:
        if lo <= age < hi:
            return name
    return None


# ---------------------------------------------------------------------------
# Child level
# ---------------------------------------------------------------------------
# One app visit records up to MAX_SPOTS chest spots, but many SPRSound children have 5-20 recordings.
# Earlier code drew ONE random set of 4 per child; with ~15 wheeze children the validation-chosen threshold
# then swung from 0.22 to 0.62 depending on the draw. Here every child gets N_DRAWS random visits and all
# numbers are pooled over the draws, so rules and results no longer depend on one lucky or unlucky draw.
N_DRAWS = 200


def combine(values, strategy):
    values = sorted(values, reverse=True)
    if strategy == "max":
        return values[0]
    if strategy == "top2_mean":
        return float(np.mean(values[:2]))
    return float(np.mean(values))


def child_draws(recordings, probs, draws=N_DRAWS, seed=0, max_spots=MAX_SPOTS):
    """Simulated app visits: for each child and each of `draws` draws, up to max_spots random recordings.

    Returns {"children": [ids], "age": (C,), finding: {"truth": (D, C) bool, strategy: (D, C) scores}}.
    A child "has" a finding in a draw if paediatricians annotated it in any recording of that draw.
    """
    rng = random.Random(seed)
    by_child = defaultdict(list)
    for r, p in zip(recordings, probs):
        if p is not None:
            by_child[r["patient"]].append((r, p))
    ids = sorted(by_child)
    out = {"children": ids, "age": np.array([by_child[c][0][0]["age"] for c in ids], float)}
    for finding, idx in FINDINGS.items():
        out[finding] = {"truth": np.zeros((draws, len(ids)), bool),
                        **{st: np.zeros((draws, len(ids))) for st in STRATEGIES}}
    for d in range(draws):
        for j, c in enumerate(ids):
            items = list(by_child[c])
            rng.shuffle(items)
            items = items[:max_spots]
            for finding, idx in FINDINGS.items():
                out[finding]["truth"][d, j] = any(r["label"] == idx for r, _ in items)
                values = [p[idx] for _, p in items]
                for st in STRATEGIES:
                    out[finding][st][d, j] = combine(values, st)
    return out


def subset(cd, mask):
    """child_draws restricted to children where mask (C,) is True."""
    out = {"children": [c for c, m in zip(cd["children"], mask) if m], "age": cd["age"][mask]}
    for finding in FINDINGS:
        out[finding] = {k: v[:, mask] for k, v in cd[finding].items()}
    return out


def _pooled(y, s, threshold):
    """Per-child counts summed over draws: tp, fn, tn, fp arrays of shape (C,)."""
    pred = s >= threshold
    return ((pred & y).sum(0), (~pred & y).sum(0), (~pred & ~y).sum(0), (pred & ~y).sum(0))


def _ratio(a, b):
    return float(a / b) if b else None


def pick_threshold(y, s, min_sensitivity):
    """Highest threshold (fewest false alarms) whose sensitivity, pooled over draws, is >= min_sensitivity."""
    for t in np.round(np.arange(0.95, 0.04, -0.01), 2):
        tp, fn, _, _ = _pooled(y, s, t)
        if tp.sum() + fn.sum() and tp.sum() / (tp.sum() + fn.sum()) >= min_sensitivity:
            return float(t)
    return 0.05


def mean_auc(y, s, max_draws=10):
    values = [auc(y[d], s[d]) for d in range(min(len(y), max_draws))]
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def select_rule(val_cd, finding, min_sensitivity=0.8, strategies=STRATEGIES):
    """Choose combine strategy AND threshold on validation children only (pooled over draws).

    For each strategy, the threshold is the highest one that keeps validation sensitivity >= target; the
    strategy with the best validation specificity wins (ties: higher validation AUC, then the order given).
    """
    y = val_cd[finding]["truth"]
    candidates = []
    for order, strategy in enumerate(strategies):
        s = val_cd[finding][strategy]
        t = pick_threshold(y, s, min_sensitivity)
        tp, fn, tn, fp = (a.sum() for a in _pooled(y, s, t))
        candidates.append({"strategy": strategy, "threshold": t, "val_sensitivity": r3(_ratio(tp, tp + fn)),
                           "val_specificity": r3(_ratio(tn, tn + fp)), "val_auc": r3(mean_auc(y, s)), "_order": order})
    best = max(candidates, key=lambda c: (c["val_specificity"] or 0, c["val_auc"] or 0, -c["_order"]))
    for c in candidates:
        c.pop("_order")
    return {"strategy": best["strategy"], "threshold": best["threshold"], "candidates_on_validation": candidates}


def _boot_ratio(num, den, n_boot, seed=0):
    """95% child-bootstrap interval of sum(num)/sum(den) (per-child arrays)."""
    if not n_boot or den.sum() == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(num), np.full(len(num), 1 / len(num)), size=n_boot)
    nd = w @ den
    ok = nd > 0
    vals = (w @ num)[ok] / nd[ok]
    return [r3(np.percentile(vals, 2.5)), r3(np.percentile(vals, 97.5))]


def apply_rule(cd, finding, strategy, threshold, n_boot=N_BOOT):
    """Sensitivity, specificity, PPV, NPV and AUC of one rule on a set of children, pooled over draws,
    with child-bootstrap 95% intervals and the 5th-95th percentile spread across single draws."""
    y, s = cd[finding]["truth"], cd[finding][strategy]
    tp, fn, tn, fp = _pooled(y, s, threshold)
    out = {"strategy": strategy, "threshold": threshold, "children": len(cd["children"]), "draws": int(len(y)),
           "children_with_finding_per_draw": r3(y.sum(1).mean())}
    pred = s >= threshold
    for name, num, den in (("sensitivity", tp, tp + fn), ("specificity", tn, tn + fp),
                           ("ppv", tp, tp + fp), ("npv", tn, tn + fn)):
        if name == "sensitivity":
            nd, dd = (pred & y).sum(1), y.sum(1)
        elif name == "specificity":
            nd, dd = (~pred & ~y).sum(1), (~y).sum(1)
        elif name == "ppv":
            nd, dd = (pred & y).sum(1), pred.sum(1)
        else:
            nd, dd = (~pred & ~y).sum(1), (~pred).sum(1)
        per_draw = np.array([a / b for a, b in zip(nd, dd) if b])
        out[name] = {"value": r3(_ratio(num.sum(), den.sum())),
                     "ci95_child_bootstrap": _boot_ratio(num, den, n_boot),
                     "single_draw_p5_p95": ([r3(np.percentile(per_draw, 5)), r3(np.percentile(per_draw, 95))]
                                            if len(per_draw) else [None, None])}
    groups = [[j] for j in range(len(cd["children"]))]
    out["auc"] = {"value": r3(mean_auc(y, s)),
                  "ci95_child_bootstrap": bootstrap_ci(groups, lambda js: mean_auc(y[:, js], s[:, js], 5),
                                                       n_boot // 4 if n_boot else 0)}
    return out


def per_child_table(cd, rules):
    """One row per child: age, share of draws with the finding and share of draws called, per rule."""
    rows = []
    for j, child in enumerate(cd["children"]):
        row = {"child": child, "age": float(cd["age"][j])}
        for finding, (strategy, t) in rules.items():
            y, s = cd[finding]["truth"][:, j], cd[finding][strategy][:, j]
            row[f"{finding}_true_share"] = r3(y.mean())
            row[f"{finding}_mean_score"] = r3(s.mean())
            row[f"{finding}_called_share"] = r3((s >= t).mean())
        rows.append(row)
    return rows
