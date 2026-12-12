"""
Child-level evaluation: combine a child's recordings (chest spots) into one finding.

    python evaluate_children.py --sprsound-dir /path/to/SPRSound [--model sauti_mobilenet_v7.pth]
        [--split-manifest splits/sprsound_v7_seed42.json]

Each child gets many simulated app visits (at most 4 randomly drawn recordings each); in a visit the child
"has crackles" if paediatricians annotated crackles in ANY of its recordings, and likewise for wheeze-type
sounds. Results are pooled over the visits. The whole decision rule - which way of combining
per-recording probabilities (max / top2_mean / mean) AND the threshold - is chosen on VALIDATION children
(highest validation specificity at >= --min-sensitivity), then applied unchanged to TEST children.
Earlier versions picked the threshold on validation but the combine strategy by looking at test results;
that made the shipped wheeze rule optimistic. A single random draw of spots also made the chosen threshold
unstable (validation wheeze threshold anywhere from 0.22 to 0.62 depending on the draw).

Prints the rule (copy it into child_rules of <model>.calibration.json, which analyzer.py reads) and writes child_level_metrics.json.
evaluate_model.py gives the full report (recording level, age bands, calibration, both anonymised policies).
"""
import argparse
import json
import os

import torch

import evaluation as ev
import train_robust as tr
from evaluate_model import score, shipped
from pediatric_data import ANONYMISED_POLICIES, sprsound_sound_recordings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=tr.MODEL_PATH)
    parser.add_argument("--sprsound-dir", required=True)
    parser.add_argument("--split-manifest", default="",
                        help="split the model was trained with (default: <model>.split.json)")
    parser.add_argument("--anonymised", choices=ANONYMISED_POLICIES, default="group")
    parser.add_argument("--min-sensitivity", type=float, default=0.8,
                        help="screening target: rules keep at least this sensitivity on validation children")
    parser.add_argument("--cache", default="")
    parser.add_argument("--out", default="child_level_metrics.json")
    args = parser.parse_args()

    manifest = args.split_manifest or os.path.splitext(args.model)[0] + ".split.json"
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=False)
    model = tr.build_model(pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    recordings = sprsound_sound_recordings(args.sprsound_dir, tr.CLASS_DIRS, args.anonymised)
    splits = tr.apply_split_manifest(recordings, manifest)
    probs = score(model, splits["val"] + splits["test"], args.cache)
    kids = {name: ev.child_draws(splits[name], [probs[r["key"]] for r in splits[name]])
            for name in ("val", "test")}

    results = {"model": args.model, "split_manifest": manifest, "anonymised": args.anonymised,
               "min_sensitivity_target": args.min_sensitivity,
               "children": {k: len(v["children"]) for k, v in kids.items()}, "findings": {}}
    current = shipped(args.model) or {}
    for finding in ev.FINDINGS:
        chosen = ev.select_rule(kids["val"], finding, args.min_sensitivity)
        results["findings"][finding] = {
            "rule_chosen_on_validation": chosen,
            "test": ev.apply_rule(kids["test"], finding, chosen["strategy"], chosen["threshold"]),
            "shipped_analyzer_rule_on_test": (ev.apply_rule(kids["test"], finding, *current[finding])
                                              if finding in current else None),
        }
        t = results["findings"][finding]["test"]
        print(f"{finding}: {chosen['strategy']} >= {chosen['threshold']} -> test sensitivity "
              f"{t['sensitivity']['value']} {t['sensitivity']['ci95_child_bootstrap']}, specificity "
              f"{t['specificity']['value']} {t['specificity']['ci95_child_bootstrap']} "
              f"(~{t['children_with_finding_per_draw']}/{t['children']} children with finding)")
    print("Rule for the child_rules of <model>.calibration.json (read by analyzer.py): "
          + ", ".join(f"{f.upper()}_COMBINE, {f.upper()}_THRESHOLD = \"{v['rule_chosen_on_validation']['strategy']}\", "
                      f"{v['rule_chosen_on_validation']['threshold']}" for f, v in results["findings"].items()))
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
