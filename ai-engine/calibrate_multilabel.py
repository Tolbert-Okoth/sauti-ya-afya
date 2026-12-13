"""
Calibrate model v8 (separate crackle / wheeze / stridor outputs), choose every threshold and child rule on
VALIDATION children, and compare with v7 on TEST children.

    python calibrate_multilabel.py --sprsound-dir /path/to/SPRSound --model sauti_mobilenet_v8.pth \\
        --scores benchmarks/scores_v8_val_test.json --v7-probs benchmarks/probs_v7_val_test.json \\
        --wheeze-from-v7 --report benchmarks/retrain_v8_hybrid.json      # the shipped setup

Writes <model>.calibration.json (loaded by analyzer.py) and a before/after report. Steps, all on validation:
1. Platt scaling per output on the logit of the recording score (mean of window sigmoids):
   q = sigmoid(a * logit(s) + b). Stridor is too rare in validation (8 recordings, 1 child) to fit, so it stays
   uncalibrated.
2. /analyze thresholds: the same screening target v7's calibration used, so false alarms are compared at the
   same sensitivity: for crackles and wheeze, the highest calibrated threshold whose validation recall is at
   least what v7's old top-class rule reached on validation (crackles 0.701, wheeze 0.694; truth = the
   recording's worst sound, exactly as in the v7 reports).
3. Three-way call for the macro recall that the push rule uses: crackles if crackle >= its threshold, else
   wheeze-type if wheeze or stridor >= its threshold, else normal.
4. Stridor threshold: the lowest that flags at most 1% of validation recordings without stridor.
5. "Low risk" gate: the lowest normal probability ((1-q_crackle)(1-q_wheeze)) at which validation recordings with
   crackles or wheeze get Low risk no more often than under v7's shipped (calibrated) rule.
6. Child rules on RAW scores (as for v7): combine strategy and threshold with >= 80% validation sensitivity,
   pooled over 200 simulated 4-spot visits (evaluation.select_rule).
Then everything is applied unchanged to TEST and compared with v7 (shipped calibrated rule and old top-class
rule), with child-bootstrap intervals, by age band, for recordings with both crackles and wheeze, and for stridor.
"""
import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np

import calibration as cal
import evaluation as ev
import train_robust as tr
from pediatric_data import FINDING_NAMES, recording_findings, sprsound_sound_recordings

r3 = ev.r3
CRACKLE, WHEEZE, STRIDOR = 0, 1, 2           # v8 output order (pediatric_data.FINDING_NAMES)
V7_TARGET = {"crackle": 0.701, "wheeze": 0.694}   # v7 old top-class recall on validation (calibration_v7.json)
BASELINE = {"macro_recall_test": 0.675, "crackle_false_alarms_on_normals_test": 0.180}
V7_CHILD_RULES = {"crackle": ("top2_mean", 0.46), "wheeze": ("top2_mean", 0.32)}
STRIDOR_MAX_FALSE_ALARM = 0.01


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def fit_platt(s, y, l2=1e-3, iters=5000):
    """a, b minimising log loss of sigmoid(a * logit(s) + b) (convex), gradient descent with line search."""
    z, y = logit(s), np.asarray(y, float)
    theta = np.array([1.0, 0.0])

    def lg(t):
        q = np.clip(sigmoid(t[0] * z + t[1]), 1e-12, 1 - 1e-12)
        loss = -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)) + l2 * (t[0] - 1) ** 2
        r = (q - y) / len(y)
        return loss, np.array([(r * z).sum() + 2 * l2 * (t[0] - 1), r.sum()])

    loss, g = lg(theta)
    step = 1.0
    for _ in range(iters):
        while True:
            cand = theta - step * g
            c_loss, c_g = lg(cand)
            if c_loss <= loss - 0.5 * step * g @ g or step < 1e-12:
                break
            step /= 2
        done = abs(loss - c_loss) < 1e-12
        theta, loss, g = cand, c_loss, c_g
        if done:
            break
        step = min(step * 2, 50.0)
    return {"a": round(float(theta[0]), 5), "b": round(float(theta[1]), 5)}


def log_loss(q, y):
    q = np.clip(q, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def three_way(c, w, s, thresholds):
    """Worst-sound call: 2 = crackles, 0 = wheeze-type, 1 = normal (train_robust.CLASSES order)."""
    return np.where(c >= thresholds["crackle"], ev.CRACKLE,
                    np.where((w >= thresholds["wheeze"]) | (s >= thresholds["stridor"]), ev.WHEEZE, ev.NORMAL))


def tune_three_way(c, w, s, labels, stridor_threshold):
    """(crackle, wheeze) thresholds maximising macro recall of the worst-sound call on these (validation) recordings."""
    grid = np.round(np.arange(0.02, 0.96, 0.01), 2)
    best = (-1, None)
    for tc in grid:
        for tw in grid:
            pred = three_way(c, w, s, {"crackle": tc, "wheeze": tw, "stridor": stridor_threshold})
            m = np.mean([(pred[labels == k] == k).mean() for k in range(3)])
            if m > best[0] + 1e-12:
                best = (m, {"crackle": float(tc), "wheeze": float(tw), "stridor": stridor_threshold})
    return best[1]


def macro_recall_ci(recs, labels, pred, n_boot=ev.N_BOOT):
    items = [(int(l), np.eye(3)[p]) for l, p in zip(labels, pred)]
    by_child = defaultdict(list)
    for r, it in zip(recs, items):
        by_child[r["patient"]].append(it)
    cm, _ = ev.confusion(items)
    return {"value": r3(ev.macro_recall(items)),
            "ci95_child_bootstrap": ev.bootstrap_ci(list(by_child.values()), ev.macro_recall, n_boot),
            "recall": {n: r3(cm[i, i] / cm[i].sum()) if cm[i].sum() else None for i, n in enumerate(ev.CLASS_NAMES)},
            "confusion_matrix": {"rows_true_cols_pred": ev.CLASS_NAMES, "matrix": cm.tolist()}}


def binary(recs, truth, flagged, normal, n_boot=ev.N_BOOT):
    """Recall, false alarms on normal recordings, precision, with child-bootstrap intervals."""
    by_child = defaultdict(list)
    for r, a, b, c in zip(recs, truth, normal, flagged):
        by_child[r["patient"]].append((a, b, c))
    groups = list(by_child.values())

    def stat(fn):
        return lambda items: fn(*np.array(items, bool).reshape(-1, 3).T)

    defs = {"recall": (lambda y, n, f: (f & y).sum() / y.sum() if y.sum() else None, flagged & truth, truth),
            "false_alarm_rate_on_normal_recordings": (lambda y, n, f: (f & n).sum() / n.sum() if n.sum() else None,
                                                      flagged & normal, normal),
            "precision": (lambda y, n, f: (f & y).sum() / f.sum() if f.sum() else None, flagged & truth, flagged)}
    return {k: {**ev.proportion(int(num.sum()), int(den.sum())), "ci95_child_bootstrap": ev.bootstrap_ci(groups, stat(fn), n_boot)}
            for k, (fn, num, den) in defs.items()}


def auc_ci(recs, truth, score, n_boot=ev.N_BOOT):
    by_child = defaultdict(list)
    for r, y, s in zip(recs, truth, score):
        by_child[r["patient"]].append((y, s))
    def f(items):
        a = np.array(items, float).reshape(-1, 2)
        return ev.auc(a[:, 0].astype(bool), a[:, 1])
    return {"value": r3(ev.auc(np.asarray(truth, bool), np.asarray(score))),
            "ci95_child_bootstrap": ev.bootstrap_ci(list(by_child.values()), f, n_boot)}


def v7_decide_low(q7, admin, thresholds, normal_min):
    return np.array([cal.decide({c: float(v) for c, v in zip(cal.CLASSES, q)}, admin, thresholds, normal_min)[1] == "Low"
                     for q in q7])


def v8_decide(qc, qw, admin, thresholds, normal_min):
    probs = {"Pneumonia": qc, "Asthma": qw, "Normal": (1 - qc) * (1 - qw)}
    return cal.decide(probs, admin, thresholds, normal_min)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sprsound-dir", required=True)
    p.add_argument("--model", default="sauti_mobilenet_v8.pth")
    p.add_argument("--scores", required=True)
    p.add_argument("--v7-probs", required=True, help="v7 mean probabilities per recording key (calibration task)")
    p.add_argument("--v7-calibration", default="sauti_mobilenet_v7.calibration.json")
    p.add_argument("--split-manifest", default="splits/sprsound_v7_seed42.json")
    p.add_argument("--agg", default="mean", choices=["mean", "max"])
    p.add_argument("--min-sensitivity", type=float, default=0.8)
    p.add_argument("--draws", type=int, default=ev.N_DRAWS)
    p.add_argument("--report", default="benchmarks/retrain_v8_hybrid.json")
    p.add_argument("--no-write-calibration", action="store_true")
    p.add_argument("--v7-model", default="sauti_mobilenet_v7.pth", help="v7 checkpoint (hashed into the calibration with --wheeze-from-v7)")
    p.add_argument("--wheeze-from-v7", action="store_true",
                   help="hybrid: use v7's wheeze (Asthma) probability in place of this model's wheeze output, "
                        "to judge running v7 for wheeze and this model for crackles and stridor")
    args = p.parse_args()

    recordings = sprsound_sound_recordings(args.sprsound_dir, tr.CLASS_DIRS, "group")
    splits = tr.apply_split_manifest(recordings, args.split_manifest)
    with open(args.scores) as fh:
        scores = json.load(fh)
    with open(args.v7_probs) as fh:
        v7p = json.load(fh)
    with open(args.v7_calibration) as fh:
        v7cal = json.load(fh)

    def usable(name):
        """Recordings both models could score (same set, so the comparison is like for like)."""
        return [r for r in splits[name] if scores[name].get(r["key"]) and v7p.get(r["key"]) is not None]

    data = {}
    for name in ("val", "test"):
        rs = usable(name)
        S = np.array([scores[name][r["key"]][args.agg] for r in rs])
        P7 = np.array([v7p[r["key"]] for r in rs])
        if args.wheeze_from_v7:
            S[:, WHEEZE] = P7[:, ev.WHEEZE]
        data[name] = {"recs": rs, "S": S, "P7": P7, "Q7": cal.apply(v7cal, P7),
                      "labels": np.array([r["label"] for r in rs]),
                      "F": np.array([recording_findings(r["event_types"]) for r in rs])}
        print(f"{name}: {len(rs)} recordings scored by both models "
              f"(of {len(splits[name])}), {len({r['patient'] for r in rs})} children")

    V, Tst = data["val"], data["test"]

    # 1. Platt per output (crackle, wheeze); stridor identity
    platt = {"crackle": fit_platt(V["S"][:, CRACKLE], V["F"][:, CRACKLE]),
             "wheeze": fit_platt(V["S"][:, WHEEZE], V["F"][:, WHEEZE]),
             "stridor": {"a": 1.0, "b": 0.0}}

    def calibrate(S):
        return np.stack([sigmoid(platt[f]["a"] * logit(S[:, j]) + platt[f]["b"]) for j, f in enumerate(FINDING_NAMES)], 1)

    for d in (V, Tst):
        d["Q"] = calibrate(d["S"])

    # 2. thresholds
    thresholds = {
        "crackle": cal.pick_recording_threshold(V["Q"][:, CRACKLE], V["labels"] == ev.CRACKLE, V7_TARGET["crackle"]),
        "wheeze": cal.pick_recording_threshold(V["Q"][:, WHEEZE], V["labels"] == ev.WHEEZE, V7_TARGET["wheeze"]),
    }
    non_stridor = ~V["F"][:, STRIDOR]
    thresholds["stridor"] = float(min(0.99, np.ceil(np.quantile(V["Q"][non_stridor, STRIDOR], 1 - STRIDOR_MAX_FALSE_ALARM) * 100 + 1e-9) / 100))

    # 3b. three-way thresholds tuned on validation for macro recall (the counterpart of v7's top-class call, which
    #     the push-rule baseline 0.675 uses), for v8 and, for fairness, for v7's calibrated scores
    tuned8 = tune_three_way(V["Q"][:, CRACKLE], V["Q"][:, WHEEZE], V["Q"][:, STRIDOR], V["labels"], thresholds["stridor"])
    tuned7 = tune_three_way(V["Q7"][:, ev.CRACKLE], V["Q7"][:, ev.WHEEZE], np.zeros(len(V["Q7"])), V["labels"], 2.0)

    # 5. Low gate
    admin = 0.75
    v7_low = v7_decide_low(V["Q7"], admin, v7cal["recording_thresholds"], v7cal["normal_low_min"])
    ref = {k: v7_low[V["labels"] == idx].mean() for k, idx in (("crackle", ev.CRACKLE), ("wheeze", ev.WHEEZE))}
    normal_low_min = 0.99
    for t in np.round(np.arange(0.50, 0.995, 0.01), 2):
        low = np.array([v8_decide(q[0], q[1], admin, thresholds, float(t))[1] == "Low" for q in V["Q"]])
        low &= V["Q"][:, STRIDOR] < thresholds["stridor"]
        if all(low[V["labels"] == idx].mean() <= ref[k] + 1e-12 for k, idx in (("crackle", ev.CRACKLE), ("wheeze", ev.WHEEZE))):
            normal_low_min = float(t)
            break

    # 6. child rules on raw scores (probability vectors in evaluation.py order: wheeze, normal, crackle)
    def as_vec(S):
        return [np.array([s[WHEEZE], (1 - s[CRACKLE]) * (1 - s[WHEEZE]), s[CRACKLE]]) for s in S]

    kv = ev.child_draws(V["recs"], as_vec(V["S"]), args.draws)
    child_rules = {f: ev.select_rule(kv, f, args.min_sensitivity) for f in ev.FINDINGS}

    # ---------------- test ----------------
    report = {"model": os.path.basename(args.model), "score_aggregation": args.agg, "wheeze_from_v7": args.wheeze_from_v7,
              "platt": platt, "recording_thresholds": thresholds, "normal_low_min": normal_low_min,
              "child_rules": {f: {"strategy": r["strategy"], "threshold": r["threshold"], "scores": "raw",
                                  "candidates_on_validation": r["candidates_on_validation"]} for f, r in child_rules.items()},
              "baseline_v7": BASELINE, "recordings": {k: len(d["recs"]) for k, d in data.items()},
              "children": {k: len({r["patient"] for r in d["recs"]}) for k, d in data.items()}}

    def results(d, n_boot=ev.N_BOOT):
        lab, F, Q, S, Q7, P7 = d["labels"], d["F"], d["Q"], d["S"], d["Q7"], d["P7"]
        normal = lab == ev.NORMAL
        v7t = {"crackle": v7cal["recording_thresholds"]["crackle"], "wheeze": v7cal["recording_thresholds"]["wheeze"],
               "stridor": 2.0}
        pred8 = three_way(Q[:, CRACKLE], Q[:, WHEEZE], Q[:, STRIDOR], thresholds)
        pred7_cal = three_way(Q7[:, ev.CRACKLE], Q7[:, ev.WHEEZE], np.zeros(len(Q7)), v7t)
        pred7_argmax = np.argmax(P7, 1)
        p8t = three_way(Q[:, CRACKLE], Q[:, WHEEZE], Q[:, STRIDOR], tuned8)
        p7t = three_way(Q7[:, ev.CRACKLE], Q7[:, ev.WHEEZE], np.zeros(len(Q7)), tuned7)
        out = {"macro_recall_three_way_tuned_on_validation": {
                   "v8": {**macro_recall_ci(d["recs"], lab, p8t, n_boot), "thresholds": tuned8},
                   "v7_calibrated": {**macro_recall_ci(d["recs"], lab, p7t, n_boot), "thresholds": tuned7},
                   "v7_top_class_baseline": macro_recall_ci(d["recs"], lab, pred7_argmax, n_boot)},
               "macro_recall_three_way_at_analyze_thresholds": {"v8": macro_recall_ci(d["recs"], lab, pred8, n_boot),
                                          "v7_shipped_calibrated_thresholds": macro_recall_ci(d["recs"], lab, pred7_cal, n_boot),
                                          "v7_top_class_baseline": macro_recall_ci(d["recs"], lab, pred7_argmax, n_boot)}}
        out["recording_level"] = {}
        for f, j7, j8 in (("crackle", ev.CRACKLE, CRACKLE), ("wheeze", ev.WHEEZE, WHEEZE)):
            truth = lab == j7
            out["recording_level"][f] = {
                "v8": binary(d["recs"], truth, Q[:, j8] >= thresholds[f], normal, n_boot),
                "v7_shipped_calibrated": binary(d["recs"], truth, Q7[:, j7] >= v7cal["recording_thresholds"][f], normal, n_boot),
                "auc_worst_sound_truth": {"v8": auc_ci(d["recs"], truth, S[:, j8], n_boot),
                                          "v7": auc_ci(d["recs"], truth, P7[:, j7], n_boot)},
                "auc_any_event_truth": {"v8": auc_ci(d["recs"], F[:, j8], S[:, j8], n_boot),
                                        "v7": auc_ci(d["recs"], F[:, j8], P7[:, j7], n_boot)},
            }
        both = F[:, CRACKLE] & F[:, WHEEZE]
        out["recordings_with_both_crackles_and_wheeze"] = {
            "n": int(both.sum()),
            "v8_both_flagged": int((both & (Q[:, CRACKLE] >= thresholds["crackle"]) & (Q[:, WHEEZE] >= thresholds["wheeze"])).sum()),
            "v8_wheeze_flagged": int((both & (Q[:, WHEEZE] >= thresholds["wheeze"])).sum()),
            "v7_both_flagged": int((both & (Q7[:, ev.CRACKLE] >= v7t["crackle"]) & (Q7[:, ev.WHEEZE] >= v7t["wheeze"])).sum()),
            "v7_wheeze_flagged": int((both & (Q7[:, ev.WHEEZE] >= v7t["wheeze"])).sum()),
        }
        st = F[:, STRIDOR]
        out["stridor"] = {"recordings_with_stridor": int(st.sum()),
                          "children_with_stridor": len({r["patient"] for r, x in zip(d["recs"], st) if x}),
                          "flagged_with_stridor": int((st & (Q[:, STRIDOR] >= thresholds["stridor"])).sum()),
                          "false_alarms_without_stridor": proportion(int((~st & (Q[:, STRIDOR] >= thresholds["stridor"])).sum()), int((~st).sum())),
                          "auc": r3(ev.auc(st, S[:, STRIDOR])) if 0 < st.sum() < len(st) else None,
                          "scores_of_stridor_recordings": [r3(x) for x in S[st, STRIDOR]]}
        out["calibration_ece"] = {}
        for f, j7, j8 in (("crackle", ev.CRACKLE, CRACKLE), ("wheeze", ev.WHEEZE, WHEEZE)):
            vec8 = [np.eye(3)[j7] * q for q in Q[:, j8]]
            out["calibration_ece"][f] = {
                "v8_calibrated_any_event": r3(ece_binary(Q[:, j8], F[:, j8])),
                "v7_calibrated_worst_sound": ev.calibration_table(d["recs"], list(Q7), f)["expected_calibration_error"]}
        out["log_loss_calibrated_any_event"] = {f: r3(log_loss(Q[:, j], F[:, j])) for j, f in enumerate(FINDING_NAMES[:2])}
        # /analyze outcome mix and Low-risk share
        mix = {}
        for name, idx in (("normal", ev.NORMAL), ("crackle", ev.CRACKLE), ("wheeze", ev.WHEEZE)):
            m = lab == idx
            dx8 = [v8_decide(q[0], q[1], admin, thresholds, normal_low_min) for q in Q[m]]
            dx8 = [("Possible stridor", "High") if s >= thresholds["stridor"] else x for x, s in zip(dx8, Q[m][:, STRIDOR])]
            dx7 = [cal.decide({c: float(v) for c, v in zip(cal.CLASSES, q)}, admin, v7cal["recording_thresholds"],
                              v7cal["normal_low_min"]) for q in Q7[m]]
            mix[name] = {"v8": dict(Counter(x[0] for x in dx8).most_common()),
                         "v7": dict(Counter(x[0] for x in dx7).most_common()),
                         "low_risk_share": {"v8": r3(np.mean([x[1] == "Low" for x in dx8])),
                                            "v7": r3(np.mean([x[1] == "Low" for x in dx7]))}}
        out["analyze_outcomes"] = mix
        return out

    report["test"] = results(Tst)
    report["validation_used_for_choices"] = results(V, n_boot=0)
    report["test_by_age"] = {}
    for band, lo, hi in ev.AGE_BANDS:
        m = np.array([lo <= r["age"] < hi for r in Tst["recs"]])
        sub = {k: (v[m] if isinstance(v, np.ndarray) else [x for x, keep in zip(v, m) if keep]) for k, v in Tst.items()}
        res = {"recordings": int(m.sum()), "children": len({r["patient"] for r in sub["recs"]})}
        for f, j7, j8 in (("crackle", ev.CRACKLE, CRACKLE), ("wheeze", ev.WHEEZE, WHEEZE)):
            truth, normal = sub["labels"] == j7, sub["labels"] == ev.NORMAL
            res[f] = {"v8": binary(sub["recs"], truth, sub["Q"][:, j8] >= thresholds[f], normal, 500),
                      "v7_shipped_calibrated": binary(sub["recs"], truth, sub["Q7"][:, j7] >= v7cal["recording_thresholds"][f], normal, 500),
                      "auc": {"v8": r3(ev.auc(truth, sub["S"][:, j8])) if 0 < truth.sum() < len(truth) else None,
                              "v7": r3(ev.auc(truth, sub["P7"][:, j7])) if 0 < truth.sum() < len(truth) else None}}
        report["test_by_age"][band] = res

    # child level on test
    kt8 = ev.child_draws(Tst["recs"], as_vec(Tst["S"]), args.draws)
    kt7 = ev.child_draws(Tst["recs"], list(Tst["P7"]), args.draws)
    report["child_level_test"] = {}
    for f in ev.FINDINGS:
        s8, t8 = child_rules[f]["strategy"], child_rules[f]["threshold"]
        s7, t7 = V7_CHILD_RULES[f]
        report["child_level_test"][f] = {"v8": ev.apply_rule(kt8, f, s8, t8), "v7_shipped": ev.apply_rule(kt7, f, s7, t7)}
    # child-level stridor false alarms: any of up to 4 spots >= threshold, children without stridor
    rng = np.random.default_rng(0)
    by_child = defaultdict(list)
    for r, q, fl in zip(Tst["recs"], Tst["Q"][:, STRIDOR], Tst["F"][:, STRIDOR]):
        by_child[r["patient"]].append((q, fl))
    fa, n = 0, 0
    for _ in range(args.draws):
        for items in by_child.values():
            pick = [items[i] for i in rng.permutation(len(items))[:ev.MAX_SPOTS]]
            if not any(fl for _, fl in pick):
                n += 1
                fa += any(q >= thresholds["stridor"] for q, _ in pick)
    report["child_level_test"]["stridor_false_alarm_rate_children_without_stridor"] = r3(fa / n) if n else None

    t = report["test"]
    mr = t["macro_recall_three_way_tuned_on_validation"]["v8"]["value"]
    mr_an = t["macro_recall_three_way_at_analyze_thresholds"]["v8"]["value"]
    mr_an7 = t["macro_recall_three_way_at_analyze_thresholds"]["v7_shipped_calibrated_thresholds"]["value"]
    fa_c = t["recording_level"]["crackle"]["v8"]["false_alarm_rate_on_normal_recordings"]["value"]
    report["push_rule"] = {"test_macro_recall_v8 (three-way, thresholds tuned on validation)": mr,
                           "baseline": BASELINE["macro_recall_test"],
                           "extra_guard_macro_recall_at_analyze_thresholds": {"v8": mr_an, "v7_shipped": mr_an7},
                           "test_crackle_false_alarms_on_normals_v8": fa_c,
                           "baseline_false_alarms": BASELINE["crackle_false_alarms_on_normals_test"],
                           "passes_metrics": bool(mr >= BASELINE["macro_recall_test"] and
                                                  fa_c <= BASELINE["crackle_false_alarms_on_normals_test"] and
                                                  mr_an >= mr_an7)}
    report["notes"] = [
        "All thresholds, calibration and child rules were chosen on VALIDATION children; TEST was used once.",
        "Same patient split as v7 (splits/sprsound_v7_seed42.json); only recordings both models could score.",
        "Recording thresholds use v7's calibration target (validation recall >= v7's old top-class recall), so "
        "false alarms are compared at matched sensitivity.",
        "Stridor: 2 test recordings from 1 child and 8 validation recordings from 1 child; its numbers are "
        "anecdotes, not a validation.",
    ]
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)

    if not args.no_write_calibration:
        calib = {"model": os.path.basename(args.model), "model_sha256": cal.sha256(args.model),
                 "outputs": list(FINDING_NAMES), "method": "platt", "platt": platt,
                 "recording_thresholds": thresholds, "normal_low_min": normal_low_min,
                 "child_rules": {f: {"strategy": r["strategy"], "threshold": r["threshold"], "scores": "raw"}
                                 for f, r in child_rules.items()},
                 "child_stridor": {"strategy": "max", "threshold": thresholds["stridor"], "scores": "calibrated"},
                 "fitted_on": "validation children of splits/sprsound_v7_seed42.json",
                 "report": os.path.basename(args.report)}
        if args.wheeze_from_v7:
            calib["wheeze_from"] = {"model": os.path.basename(args.v7_model), "model_sha256": cal.sha256(args.v7_model),
                                    "output": "Asthma"}
        with open(cal.calibration_path(args.model), "w", encoding="utf-8") as fh:
            json.dump(calib, fh, indent=1)

    print(json.dumps({"thresholds": thresholds, "normal_low_min": normal_low_min, "platt": platt,
                      "child_rules": report["child_rules"] and {f: (r["strategy"], r["threshold"]) for f, r in child_rules.items()},
                      "push_rule": report["push_rule"]}, indent=1))
    for f in ("crackle", "wheeze"):
        rl = t["recording_level"][f]
        print(f, "v8", {k: rl["v8"][k]["value"] for k in rl["v8"]}, "v7", {k: rl["v7_shipped_calibrated"][k]["value"] for k in rl["v8"]},
              "AUC v8", rl["auc_worst_sound_truth"]["v8"]["value"], "v7", rl["auc_worst_sound_truth"]["v7"]["value"])
        c = report["child_level_test"][f]
        print("  child v8", c["v8"]["strategy"], c["v8"]["threshold"], c["v8"]["sensitivity"]["value"], c["v8"]["specificity"]["value"],
              "| v7", c["v7_shipped"]["sensitivity"]["value"], c["v7_shipped"]["specificity"]["value"])
    for key in ("macro_recall_three_way_tuned_on_validation", "macro_recall_three_way_at_analyze_thresholds"):
        print(key, {k: (v["value"], v["recall"]) for k, v in t[key].items()})
    print("both", t["recordings_with_both_crackles_and_wheeze"], "stridor", t["stridor"])


def proportion(k, n):
    return ev.proportion(k, n)


def ece_binary(q, y, bins=(0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)):
    q, y = np.asarray(q), np.asarray(y, float)
    total = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (q >= lo) & ((q < hi) | (hi == bins[-1]))
        if m.any():
            total += abs(q[m].mean() - y[m].mean()) * m.sum()
    return total / len(q)


if __name__ == "__main__":
    main()
