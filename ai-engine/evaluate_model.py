"""
Honest evaluation of a trained model on SPRSound children: the baseline every upgrade is compared with.

    python evaluate_model.py --sprsound-dir /path/to/SPRSound \\
        [--model sauti_mobilenet_v7.pth] [--split-manifest splits/sprsound_v7_seed42.json] \\
        [--out benchmarks/baseline_v7.json]

What it reports (see evaluation.py for the rules):
- TEST split only for headline numbers, with child-bootstrap intervals for accuracy, macro recall and AUC
  and Wilson intervals for proportions. Validation numbers are included but labelled as optimistic.
- Results per age band (<1, 1-<5, 5-<18 years) and a calibration table per finding.
- Child level: combine strategy AND threshold chosen on VALIDATION children (>= --min-sensitivity), then
  applied unchanged to test children; plus the rule currently shipped in analyzer.py, for comparison only;
  every child gets --draws simulated app visits (<= 4 random recordings each) and child numbers are pooled
  over them, so they do not hinge on one random draw of chest spots.
- Everything twice: anonymised SPRSound files grouped into pseudo-patients (release + age + sex), and
  anonymised files excluded.

The split must be the one the model was trained with (train_robust.py writes <model>.split.json; v7's is
frozen in splits/sprsound_v7_seed42.json), otherwise test children may have been seen in training.
"""
import argparse
import ast
import csv
import json
import os

import numpy as np
import torch

import evaluation as ev
import train_robust as tr
from pediatric_data import sprsound_sound_recordings

ANALYZER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyzer.py")


def shipped_rules():
    """The child rules hard-coded in analyzer.py (read from the source, without importing the server)."""
    values = {}
    for node in ast.parse(open(ANALYZER, encoding="utf-8").read()).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Tuple):
            names = [t.id for t in node.targets[0].elts if isinstance(t, ast.Name)]
            if names and names[0] in ("CRACKLE_COMBINE", "WHEEZE_COMBINE"):
                values.update(zip(names, ast.literal_eval(node.value)))
    return {"crackle": (values["CRACKLE_COMBINE"], values["CRACKLE_THRESHOLD"]),
            "wheeze": (values["WHEEZE_COMBINE"], values["WHEEZE_THRESHOLD"])}


@torch.no_grad()
def score(model, recordings, cache_path=""):
    """Mean-pooled class probabilities per recording key (None = no usable window). Cached as JSON."""
    cache = {}
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as fh:
            cache = json.load(fh)
    todo = [r for r in recordings if r["key"] not in cache]
    if todo:
        feats = tr.featurise(todo)
        for r, p in zip(todo, tr.recording_probs(model, feats, torch.device("cpu"))):
            cache[r["key"]] = None if p is None else [float(x) for x in p]
        if cache_path:
            with open(cache_path, "w", encoding="utf-8") as fh:
                json.dump(cache, fh)
    return {k: (None if v is None else np.array(v)) for k, v in cache.items()}


def report(val, test, probs, min_sensitivity, draws, shipped):
    pv = [probs[r["key"]] for r in val]
    pt = [probs[r["key"]] for r in test]
    out = {
        "recording_level": {
            "test": ev.recording_summary(test, pt),
            "validation_used_for_epoch_selection": ev.recording_summary(val, pv),
        },
        "recording_level_test_by_age": {},
        "calibration_test": {f: ev.calibration_table(test, pt, f) for f in ev.FINDINGS},
        "child_level": {},
    }
    for band, _, _ in ev.AGE_BANDS:
        idx = [i for i, r in enumerate(test) if ev.age_band(r["age"]) == band]
        if idx:
            out["recording_level_test_by_age"][band] = ev.recording_summary([test[i] for i in idx], [pt[i] for i in idx])

    kv, kt = ev.child_draws(val, pv, draws), ev.child_draws(test, pt, draws)
    bands = np.array([ev.age_band(a) for a in kt["age"]])
    rules = {}
    for finding in ev.FINDINGS:
        chosen = ev.select_rule(kv, finding, min_sensitivity)
        strategy, threshold = chosen["strategy"], chosen["threshold"]
        rules[finding] = (strategy, threshold)
        by_age = {band: ev.apply_rule(ev.subset(kt, bands == band), finding, strategy, threshold)
                  for band, _, _ in ev.AGE_BANDS if (bands == band).any()}
        out["child_level"][finding] = {
            "rule_chosen_on_validation": chosen,
            "test": ev.apply_rule(kt, finding, strategy, threshold),
            "test_by_age": by_age,
            "shipped_analyzer_rule_on_test_for_comparison":
                ev.apply_rule(kt, finding, *shipped[finding]) if finding in shipped else None,
        }
    out["child_level"]["children"] = {"validation": len(kv["children"]), "test": len(kt["children"]),
                                      "visits_simulated_per_child": draws}
    return out, ev.per_child_table(kt, rules)


def short(res):
    """A few headline lines for the console."""
    t = res["recording_level"]["test"]
    lines = [f"  recordings {t['recordings']} / children {t['children']}: macro recall {t['macro_recall']['value']} "
             f"{t['macro_recall']['ci95_child_bootstrap']}, AUC crackle {t['auc']['crackle']['value']} "
             f"{t['auc']['crackle']['ci95_child_bootstrap']}, wheeze {t['auc']['wheeze']['value']} "
             f"{t['auc']['wheeze']['ci95_child_bootstrap']}"]
    for f in ev.FINDINGS:
        c = res["child_level"][f]
        rule = c["rule_chosen_on_validation"]
        t = c["test"]
        lines.append(f"  child {f}: rule {rule['strategy']} >= {rule['threshold']} (chosen on validation) -> "
                     f"sens {t['sensitivity']['value']} {t['sensitivity']['ci95_child_bootstrap']}, "
                     f"spec {t['specificity']['value']} {t['specificity']['ci95_child_bootstrap']} "
                     f"(~{t['children_with_finding_per_draw']} of {t['children']} children with finding)")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=tr.MODEL_PATH)
    parser.add_argument("--sprsound-dir", required=True)
    parser.add_argument("--split-manifest", default="",
                        help="split the model was trained with (default: <model>.split.json)")
    parser.add_argument("--min-sensitivity", type=float, default=0.8)
    parser.add_argument("--draws", type=int, default=ev.N_DRAWS, help="simulated visits (<= 4 spots) per child")
    parser.add_argument("--cache", default="", help="JSON file to cache per-recording probabilities")
    parser.add_argument("--out", default="evaluation_report.json")
    parser.add_argument("--children-csv", default="", help="per-child table (test, anonymised grouped)")
    args = parser.parse_args()

    manifest = args.split_manifest or os.path.splitext(args.model)[0] + ".split.json"
    if not os.path.exists(manifest):
        raise SystemExit(f"No split manifest {manifest}: evaluate a model only on the split it was trained with")
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=False)
    model = tr.build_model(pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    recordings = sprsound_sound_recordings(args.sprsound_dir, tr.CLASS_DIRS, anonymised="group")
    splits = tr.apply_split_manifest(recordings, manifest)
    assert not ({r["patient"] for r in splits["train"]} & {r["patient"] for r in splits["test"]}), "patient leak"
    probs = score(model, splits["val"] + splits["test"], args.cache)
    shipped = shipped_rules()

    results = {"model": os.path.basename(args.model), "split_manifest": os.path.basename(manifest),
               "min_sensitivity_target": args.min_sensitivity, "shipped_analyzer_rules": shipped,
               "notes": ["Headline = test. Validation chose the epoch and the child rules, so it is optimistic.",
                         "ci95_child_bootstrap: 2000 resamples of children; Wilson ci95 for proportions.",
                         "Child level: each child gets --draws simulated visits of <= 4 random recordings; truth = "
                         "finding annotated in any recording of the visit; sensitivity etc. pooled over visits. "
                         "single_draw_p5_p95 shows how much one visit draw can move the number."]}
    table = None
    for policy in ("grouped", "excluded"):
        keep = (lambda r: True) if policy == "grouped" else (lambda r: not r["anonymised"])
        val = [r for r in splits["val"] if keep(r)]
        test = [r for r in splits["test"] if keep(r)]
        res, rows = report(val, test, probs, args.min_sensitivity, args.draws, shipped)
        results[f"anonymised_{policy}"] = res
        table = table or rows
        print(f"Anonymised files {policy}:\n{short(res)}")
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1)
    if args.children_csv:
        with open(args.children_csv, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
