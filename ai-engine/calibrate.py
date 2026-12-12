"""
Fit score calibration and per-finding thresholds on VALIDATION children, then report test before/after.

    python calibrate.py --sprsound-dir /path/to/SPRSound \\
        [--model sauti_mobilenet_v7.pth] [--split-manifest splits/sprsound_v7_seed42.json] \\
        [--cache probs.json] [--report benchmarks/calibration_v7.json]

Writes <model>.calibration.json (loaded by analyzer.py) and a before/after report. Steps:
1. Score validation + test recordings with the model (mean of window probabilities, cached).
2. Fit vector scaling and temperature scaling on validation recordings; keep the one with the lower
   5-fold child-grouped cross-validated log loss on validation.
3. Single-recording thresholds (/analyze): for each finding, the highest calibrated threshold whose
   validation recall is at least the recall the old "top class" rule had on validation. So the screening
   target is: catch as many recordings with the finding as before, with fewer false alarms.
   "Low risk" gate: the lowest calibrated normal probability at which validation recordings WITH crackles
   or wheeze are called Low risk no more often than under the old rule (default admin threshold 0.75).
4. Child rules (/analyze_child): calibration barely changes how children rank, so the child rules stay the
   validated ones on RAW scores (PREVIOUS_RAW_CHILD_RULES, from evaluate_children.py). A rule re-chosen on
   calibrated validation children (same target, >= --min-sensitivity) is reported as an alternative only.
5. Report on TEST: log loss and calibration error, recording-level recall / false alarms on normal
   recordings / precision with child-bootstrap intervals, by age band, the /analyze outcome mix, and the
   child-level results before and after. Everything for anonymised files grouped and excluded.
"""
import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np
import torch

import calibration as cal
import evaluate_model as em
import evaluation as ev
import train_robust as tr
from pediatric_data import sprsound_sound_recordings

r3 = ev.r3
# Child rules analyzer.py used on RAW scores before calibration (commit 84828bf), for the "before" column.
PREVIOUS_RAW_CHILD_RULES = {"crackle": ("top2_mean", 0.46), "wheeze": ("top2_mean", 0.32)}


def old_decide(probs, threshold):
    """analyzer.decide before calibration: top class, confident if >= admin threshold."""
    top = max(probs, key=probs.get)
    confident = probs[top] >= threshold
    if top == "Normal":
        return ("Normal", "Low") if confident else ("Inconclusive", "Medium")
    return (top, "High") if confident else (f"Suspected {top}", "Medium")


def as_dict(p):
    return {c: float(v) for c, v in zip(cal.CLASSES, p)}


def flags_argmax(P, finding):
    return np.argmax(P, 1) == ev.FINDINGS[finding]


def flags_threshold(Q, finding, thresholds):
    return Q[:, ev.FINDINGS[finding]] >= thresholds[finding]


def binary_metrics(recs, labels, flagged, finding, n_boot=ev.N_BOOT):
    """Recall, false alarms on normal recordings, false alarms on all other recordings, precision."""
    idx = ev.FINDINGS[finding]
    y = labels == idx
    normal = labels == ev.NORMAL
    by_child = defaultdict(list)
    for r, a, b, c in zip(recs, y, normal, flagged):
        by_child[r["patient"]].append((a, b, c))
    groups = list(by_child.values())

    def stat(fn):
        def f(items):
            arr = np.array(items, bool).reshape(-1, 3)
            return fn(arr[:, 0], arr[:, 1], arr[:, 2])
        return f

    defs = {
        "recall": (lambda yy, nn, ff: (ff & yy).sum() / yy.sum() if yy.sum() else None, y),
        "false_alarm_rate_on_normal_recordings":
            (lambda yy, nn, ff: (ff & nn).sum() / nn.sum() if nn.sum() else None, normal),
        "false_alarm_rate_on_all_recordings_without_it":
            (lambda yy, nn, ff: (ff & ~yy).sum() / (~yy).sum() if (~yy).sum() else None, ~y),
        "precision": (lambda yy, nn, ff: (ff & yy).sum() / ff.sum() if ff.sum() else None, flagged),
    }
    out = {}
    for name, (fn, den) in defs.items():
        num = {"recall": flagged & y, "false_alarm_rate_on_normal_recordings": flagged & normal,
               "false_alarm_rate_on_all_recordings_without_it": flagged & ~y, "precision": flagged & y}[name]
        out[name] = {**ev.proportion(int(num.sum()), int(den.sum())),
                     "ci95_child_bootstrap": ev.bootstrap_ci(groups, stat(fn), n_boot)}
    return out


def decision_block(recs, P, Q, thresholds, n_boot=ev.N_BOOT):
    labels = np.array([r["label"] for r in recs])
    out = {}
    for finding in ev.FINDINGS:
        out[finding] = {
            "before_top_class_raw": binary_metrics(recs, labels, flags_argmax(P, finding), finding, n_boot),
            "after_threshold_calibrated": binary_metrics(recs, labels, flags_threshold(Q, finding, thresholds),
                                                         finding, n_boot),
        }
    return out


def low_share(P, Q, labels, thresholds, normal_min, admin=0.75):
    """Share of recordings called Low risk, by true class, old rule vs new rule."""
    old = np.array([old_decide(as_dict(p), admin)[1] == "Low" for p in P])
    new = np.array([cal.decide(as_dict(q), admin, thresholds, normal_min)[1] == "Low" for q in Q])
    return {name: {"old": float(old[labels == idx].mean()), "new": float(new[labels == idx].mean())}
            for name, idx in (("normal", ev.NORMAL), ("crackle", ev.CRACKLE), ("wheeze", ev.WHEEZE))}


def pick_normal_min(P, Q, labels, thresholds, admin=0.75):
    """Lowest calibrated-normal gate keeping Low risk on crackle/wheeze recordings at or below the old rule."""
    for t in np.round(np.arange(0.50, 0.995, 0.01), 2):
        s = low_share(P, Q, labels, thresholds, float(t), admin)
        if all(s[k]["new"] <= s[k]["old"] + 1e-12 for k in ("crackle", "wheeze")):
            return float(t)
    return 0.99


def outcome_mix(recs, P, Q, thresholds, normal_min, admin=0.75):
    """/analyze ai_diagnosis counts by true sound class, before and after, at the default admin threshold."""
    out = {"admin_threshold": admin, "before": {}, "after": {}}
    for name, idx in (("normal", ev.NORMAL), ("crackle", ev.CRACKLE), ("wheeze", ev.WHEEZE)):
        m = [i for i, r in enumerate(recs) if r["label"] == idx]
        out["before"][name] = dict(Counter(old_decide(as_dict(P[i]), admin)[0] for i in m).most_common())
        out["after"][name] = dict(Counter(cal.decide(as_dict(Q[i]), admin, thresholds, normal_min)[0]
                                          for i in m).most_common())
    return out


def ece(recs, probs):
    return {f: ev.calibration_table(recs, probs, f) for f in ev.FINDINGS}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=tr.MODEL_PATH)
    parser.add_argument("--sprsound-dir", required=True)
    parser.add_argument("--split-manifest", default="")
    parser.add_argument("--cache", default="", help="JSON cache of per-recording probabilities")
    parser.add_argument("--min-sensitivity", type=float, default=0.8, help="child-level screening target")
    parser.add_argument("--draws", type=int, default=ev.N_DRAWS)
    parser.add_argument("--report", default="benchmarks/calibration_v7.json")
    parser.add_argument("--children-csv", default="", help="per-child table on calibrated scores (test)")
    args = parser.parse_args()

    manifest = args.split_manifest or os.path.splitext(args.model)[0] + ".split.json"
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=False)
    model = tr.build_model(pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    recordings = sprsound_sound_recordings(args.sprsound_dir, tr.CLASS_DIRS, anonymised="group")
    splits = tr.apply_split_manifest(recordings, manifest)
    assert not ({r["patient"] for r in splits["train"]} & {r["patient"] for r in splits["test"]}), "patient leak"
    probs = em.score(model, splits["val"] + splits["test"], args.cache)

    def usable(rs):
        return [r for r in rs if probs[r["key"]] is not None]

    val_all, test_all = usable(splits["val"]), usable(splits["test"])
    Pv = np.array([probs[r["key"]] for r in val_all])
    yv = np.array([r["label"] for r in val_all])
    gv = [r["patient"] for r in val_all]

    # 2. calibration on validation
    fits = {m: cal.fit(Pv, yv, m) for m in ("vector", "temperature")}
    cv = {m: r3(cal.grouped_cv_nll(Pv, yv, gv, m)) for m in fits}
    cv["none"] = r3(cal.nll({"w": [1, 1, 1], "b": [0, 0, 0]}, Pv, yv))
    method = min(fits, key=lambda m: cv[m])
    params = fits[method]
    Qv = cal.apply(params, Pv)

    # 3. single-recording thresholds on validation
    thresholds, targets = {}, {}
    for finding, idx in ev.FINDINGS.items():
        truth = yv == idx
        targets[finding] = float((np.argmax(Pv, 1)[truth] == idx).mean())
        thresholds[finding] = cal.pick_recording_threshold(Qv[:, idx], truth, targets[finding])
    normal_min = pick_normal_min(Pv, Qv, yv, thresholds)

    # 4. child rules on calibrated validation children
    q_of = {r["key"]: cal.apply(params, probs[r["key"]]) for r in val_all + test_all}
    shipped = PREVIOUS_RAW_CHILD_RULES
    kv = ev.child_draws(val_all, [q_of[r["key"]] for r in val_all], args.draws)
    alt_child_rules = {f: ev.select_rule(kv, f, args.min_sensitivity) for f in ev.FINDINGS}
    child_rules = {f: {"strategy": s, "threshold": t, "scores": "raw"} for f, (s, t) in shipped.items()}

    # 5. reports
    report = {
        "model": os.path.basename(args.model), "split_manifest": os.path.basename(manifest),
        "calibration": {"method_chosen": method, "params": params, "all_fits": fits,
                        "validation_cv_log_loss_5fold_by_child": cv},
        "recording_thresholds": thresholds,
        "normal_low_min": normal_min,
        "low_risk_share_validation": low_share(Pv, Qv, yv, thresholds, normal_min),
        "recording_threshold_target": {f"{f}_min_validation_recall (= old top-class rule)": r3(t)
                                       for f, t in targets.items()},
        "child_rules": child_rules,
        "alternative_child_rules_on_calibrated_scores_not_used": alt_child_rules,
        "notes": ["Everything here was chosen on VALIDATION recordings/children and is reported on TEST.",
                  "Recording level: before = raw probabilities, top class; after = calibrated probabilities, "
                  "per-finding thresholds.",
                  "Child level: shipped = the raw-score child rules analyzer.py keeps; alternative = rule "
                  "re-chosen on calibrated validation children (not used, see README).",
                  "Calibration is (almost) order-preserving per finding, so it barely changes AUC; the gain is "
                  "honest scores and thresholds that trade false alarms for recall on purpose."]}
    table = None
    for policy in ("grouped", "excluded"):
        keep = (lambda r: True) if policy == "grouped" else (lambda r: not r["anonymised"])
        val = [r for r in val_all if keep(r)]
        test = [r for r in test_all if keep(r)]
        Pt = np.array([probs[r["key"]] for r in test])
        Qt = np.array([q_of[r["key"]] for r in test])
        yt = np.array([r["label"] for r in test])
        block = {
            "test_log_loss": {"raw": r3(cal.nll({"w": [1, 1, 1], "b": [0, 0, 0]}, Pt, yt)),
                              **{m: r3(cal.nll(p, Pt, yt)) for m, p in fits.items()}},
            "calibration_test": {"before_raw": ece(test, list(Pt)), "after_calibrated": ece(test, list(Qt))},
            "recording_decisions_test": decision_block(test, Pt, Qt, thresholds),
            "recording_decisions_test_by_age": {},
            "recording_decisions_validation": decision_block(
                val, np.array([probs[r["key"]] for r in val]), np.array([q_of[r["key"]] for r in val]),
                thresholds, n_boot=0),
            "analyze_outcomes_test": outcome_mix(test, Pt, Qt, thresholds, normal_min),
            "low_risk_share_test": low_share(Pt, Qt, yt, thresholds, normal_min),
            "auc_test": {"before_raw": {f: r3(ev.finding_auc(list(zip(yt, Pt)), f)) for f in ev.FINDINGS},
                         "after_calibrated": {f: r3(ev.finding_auc(list(zip(yt, Qt)), f)) for f in ev.FINDINGS}},
        }
        for band, _, _ in ev.AGE_BANDS:
            idx = [i for i, r in enumerate(test) if ev.age_band(r["age"]) == band]
            if idx:
                block["recording_decisions_test_by_age"][band] = decision_block(
                    [test[i] for i in idx], Pt[idx], Qt[idx], thresholds)
        # child level: shipped raw-score rules vs the alternative re-chosen on calibrated validation children
        kt_raw = ev.child_draws(test, list(Pt), args.draws)
        kt_cal = ev.child_draws(test, list(Qt), args.draws)
        bands = np.array([ev.age_band(a) for a in kt_cal["age"]])
        block["child_level_test"] = {}
        for f in ev.FINDINGS:
            s, t = alt_child_rules[f]["strategy"], alt_child_rules[f]["threshold"]
            block["child_level_test"][f] = {
                "shipped_raw_rule": ev.apply_rule(kt_raw, f, *shipped[f]),
                "shipped_raw_rule_by_age": {b: ev.apply_rule(ev.subset(kt_raw, bands == b), f, *shipped[f])
                                            for b, _, _ in ev.AGE_BANDS if (bands == b).any()},
                "alternative_calibrated_rule_not_used": ev.apply_rule(kt_cal, f, s, t),
            }
        block["children"] = {"validation": len({r["patient"] for r in val}), "test": len(kt_cal["children"])}
        report[f"anonymised_{policy}"] = block
        if table is None:
            table = ev.per_child_table(kt_raw, shipped)

    calibration_file = {
        "model": os.path.basename(args.model), "model_sha256": cal.sha256(args.model), "classes": cal.CLASSES,
        "method": method, "w": params["w"], "b": params["b"],
        "recording_thresholds": thresholds,
        "normal_low_min": normal_min,
        "child_rules": child_rules,
        "fitted_on": f"validation split of {os.path.basename(manifest)}: {len(val_all)} recordings, "
                     f"{len(set(gv))} children (anonymised files grouped)",
        "made_by": "calibrate.py; test results in benchmarks/" + os.path.basename(args.report),
    }
    with open(cal.calibration_path(args.model), "w", encoding="utf-8") as fh:
        json.dump(calibration_file, fh, indent=1)
    with open(args.report, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    if args.children_csv and table:
        import csv
        with open(args.children_csv, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)

    g = report["anonymised_grouped"]
    print(f"method {method}, CV log loss {cv}; params {params}")
    print(f"thresholds {thresholds} (targets {targets}), normal_low_min {normal_min}")
    print("test log loss", g["test_log_loss"])
    for f in ev.FINDINGS:
        d = g["recording_decisions_test"][f]
        for k in ("before_top_class_raw", "after_threshold_calibrated"):
            m = d[k]
            print(f"  {f} {k}: recall {m['recall']['value']} {m['recall']['ci95_child_bootstrap']}, "
                  f"FA normals {m['false_alarm_rate_on_normal_recordings']['value']} "
                  f"{m['false_alarm_rate_on_normal_recordings']['ci95_child_bootstrap']}, "
                  f"precision {m['precision']['value']}")
        ece_b = g["calibration_test"]["before_raw"][f]["expected_calibration_error"]
        ece_a = g["calibration_test"]["after_calibrated"][f]["expected_calibration_error"]
        print(f"  {f} ECE {ece_b} -> {ece_a}")
        c = g["child_level_test"][f]
        for k in ("shipped_raw_rule", "alternative_calibrated_rule_not_used"):
            print(f"  child {f} {k} {c[k]['strategy']}>={c[k]['threshold']}: sens {c[k]['sensitivity']['value']} "
                  f"{c[k]['sensitivity']['ci95_child_bootstrap']} spec {c[k]['specificity']['value']} "
                  f"{c[k]['specificity']['ci95_child_bootstrap']}")
    print("outcomes", g["analyze_outcomes_test"])
    print("low risk share test", g["low_risk_share_test"])


if __name__ == "__main__":
    main()
