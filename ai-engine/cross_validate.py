"""
Patient-grouped K-fold cross-validation of the SPRSound sound-label recipe.

    python cross_validate.py --sprsound-dir /path/to/SPRSound [--folds 5] [--out-dir cv] \\
        [--epochs 12] [--max-train-per-class 1300] [--noise-aug-dir noise_train --noise-copies 1] [--only-fold i]

One test split of ~130 children gives wide intervals (a handful of wheeze children decides the wheeze
numbers). Cross-validation trains the same recipe K times; every child is a test child exactly once
(kfold_split in train_robust.py: folds are built from whole children, stratified by the child's worst
sound), and each fold's validation part (15% of the remaining children) picks the epoch and the child rules.
Reports per-fold test results and their mean, standard deviation and range. Use it to compare recipes
(e.g. a new spectrogram) with the same folds and seed.

It retrains K models, so it is slow on CPU (hours per fold with the v7 settings); --only-fold runs one fold
and --summarise-only re-reads finished folds.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
import torch

import evaluation as ev
import train_robust as tr
from evaluate_model import score
from pediatric_data import ANONYMISED_POLICIES, sprsound_sound_recordings

HERE = os.path.dirname(os.path.abspath(__file__))


def evaluate_fold(model_path, recordings, min_sensitivity):
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    model = tr.build_model(pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    splits = tr.apply_split_manifest(recordings, os.path.splitext(model_path)[0] + ".split.json")
    probs = score(model, splits["val"] + splits["test"], os.path.splitext(model_path)[0] + ".probs.json")
    val, test = splits["val"], splits["test"]
    pv, pt = [probs[r["key"]] for r in val], [probs[r["key"]] for r in test]
    rec = ev.recording_summary(test, pt, n_boot=0)
    out = {"test_recordings": rec["recordings"], "test_children": rec["children"],
           "macro_recall": rec["macro_recall"]["value"], "accuracy": rec["accuracy"]["value"],
           "auc_crackle": rec["auc"]["crackle"]["value"], "auc_wheeze": rec["auc"]["wheeze"]["value"]}
    kv, kt = ev.child_draws(val, pv), ev.child_draws(test, pt)
    for finding in ev.FINDINGS:
        rule = ev.select_rule(kv, finding, min_sensitivity)
        res = ev.apply_rule(kt, finding, rule["strategy"], rule["threshold"], n_boot=0)
        out[f"child_{finding}_rule"] = f"{rule['strategy']}>={rule['threshold']}"
        out[f"child_{finding}_sensitivity"] = res["sensitivity"]["value"]
        out[f"child_{finding}_specificity"] = res["specificity"]["value"]
        out[f"child_{finding}_positives"] = res["children_with_finding_per_draw"]
    return out


def summarise(per_fold):
    summary = {}
    for key in [k for k in per_fold[0] if k != "fold"]:
        values = [f[key] for f in per_fold if isinstance(f.get(key), (int, float))]
        if values and len(values) == len(per_fold):
            summary[key] = {"mean": ev.r3(np.mean(values)), "sd": ev.r3(np.std(values, ddof=1)) if len(values) > 1 else None,
                            "min": ev.r3(min(values)), "max": ev.r3(max(values))}
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sprsound-dir", required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="cv")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--max-train-per-class", type=int, default=1300)
    parser.add_argument("--noise-aug-dir", default="")
    parser.add_argument("--noise-copies", type=int, default=1)
    parser.add_argument("--anonymised", choices=ANONYMISED_POLICIES, default="group")
    parser.add_argument("--min-sensitivity", type=float, default=0.8)
    parser.add_argument("--no-pretrained", action="store_true", help="passed to train_robust.py (offline smoke tests)")
    parser.add_argument("--only-fold", type=int, default=None)
    parser.add_argument("--summarise-only", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    folds = [args.only_fold] if args.only_fold is not None else list(range(args.folds))
    if not args.summarise_only:
        for fold in folds:
            model_path = os.path.join(args.out_dir, f"fold{fold}.pth")
            if os.path.exists(model_path):
                print(f"fold {fold}: {model_path} exists, skipping training")
                continue
            cmd = [sys.executable, os.path.join(HERE, "train_robust.py"), "--labels", "sound",
                   "--sprsound-dir", args.sprsound_dir, "--folds", str(args.folds), "--fold", str(fold),
                   "--seed", str(args.seed), "--epochs", str(args.epochs),
                   "--max-train-per-class", str(args.max_train_per_class), "--anonymised", args.anonymised,
                   "--model-out", model_path, "--metrics-out", os.path.join(args.out_dir, f"fold{fold}_metrics.json")]
            if args.no_pretrained:
                cmd.append("--no-pretrained")
            if args.noise_aug_dir:
                cmd += ["--noise-aug-dir", args.noise_aug_dir, "--noise-copies", str(args.noise_copies)]
            print("Running:", " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True, cwd=HERE)

    recordings = sprsound_sound_recordings(args.sprsound_dir, tr.CLASS_DIRS, args.anonymised)
    per_fold = []
    for fold in range(args.folds):
        model_path = os.path.join(args.out_dir, f"fold{fold}.pth")
        if os.path.exists(model_path):
            result = {"fold": fold, **evaluate_fold(model_path, recordings, args.min_sensitivity)}
            per_fold.append(result)
            print(result)
    report = {"folds": args.folds, "seed": args.seed, "completed_folds": [f["fold"] for f in per_fold],
              "recipe": {"epochs": args.epochs, "max_train_per_class": args.max_train_per_class,
                         "noise_aug_dir": args.noise_aug_dir or None, "anonymised": args.anonymised,
                         "pretrained": not args.no_pretrained},
              "per_fold_test": per_fold, "summary": summarise(per_fold) if per_fold else {}}
    with open(os.path.join(args.out_dir, "cv_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(report["summary"], indent=1))


if __name__ == "__main__":
    main()
