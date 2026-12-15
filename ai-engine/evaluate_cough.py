"""
Held-out evaluation of the cough detector (cough.py + the trained checkpoint). Headline numbers are TEST only.

1. Window level (stage B alone): test-split people (Coswara adults, cry-app instances) and the children's test
   (every Coswara participant under 18, never trained on). AUC with a bootstrap over PEOPLE; sensitivity and
   specificity at the shipped threshold with Wilson intervals, specificity broken down by sound type.
   Note: "cough" window labels are a proxy (loud bursts in a cough recording), not hand-marked coughs.
2. Recording level (the full serving path, analyzer-equivalent): test people's and children's recordings,
   decoded with audio_pipeline.load_audio. How often a cough recording passes the quality gate (>= MIN_COUGHS),
   how often speech, breathing, vowels or infant crying produce 1 or >= MIN_COUGHS false coughs, and how often
   the coughing-fits rule fires on recordings of people who are not known to have whooping cough.
3. ESC-50 (external, CC BY-NC, used for testing only): for each of its 50 sound types, the share of 5 s clips
   in which at least one cough is detected.
4. Speed and size on one CPU thread.

    python evaluate_cough.py --model sauti_cough_v1.pth --data /path/windows --coswara DIR [DIR ...]
        --cries DIR --esc50 DIR --kids kid_ids.txt --out benchmarks/cough_v1.json
"""
import argparse
import csv
import glob
import json
import os
import time
from collections import defaultdict

import numpy as np
import torch

import audio_pipeline as ap
import cough as cg
from evaluation import auc, bootstrap_ci, proportion, r3
from train_cough import load as load_windows, predict

KIND_GROUP = {"cough-heavy": "cough", "cough-shallow": "cough", "counting-normal": "speech", "counting-fast": "speech",
              "breathing-deep": "breathing", "breathing-shallow": "breathing", "vowel-a": "vowel", "vowel-e": "vowel",
              "vowel-o": "vowel"}


def window_report(X, meta, net, thr, split):
    idx = np.array([i for i, d in enumerate(meta) if d["split"] == split])
    if not len(idx):
        return None
    y = np.array([meta[i]["label"] for i in idx])
    s = predict(net, X, idx)
    groups = defaultdict(list)
    for j, i in enumerate(idx):
        groups[meta[i]["group"]].append((y[j], s[j]))
    stat = lambda items: auc([a for a, _ in items], [b for _, b in items])  # noqa: E731
    out = {"windows": int(len(idx)), "people_or_devices": len(groups), "cough_windows": int(y.sum()),
           "auc": r3(auc(y, s)), "auc_ci95_people_bootstrap": bootstrap_ci(list(groups.values()), stat, n_boot=1000),
           "sensitivity": proportion(int((s[y == 1] >= thr).sum()), int((y == 1).sum())),
           "specificity_by_sound": {}}
    subs = np.array([meta[i]["sub"] for i in idx])
    for sub in sorted(set(subs[y == 0])):
        m = (y == 0) & (subs == sub)
        out["specificity_by_sound"][sub] = proportion(int((s[m] < thr).sum()), int(m.sum()))
    out["specificity_all_non_cough"] = proportion(int((s[y == 0] < thr).sum()), int((y == 0).sum()))
    return out


def recording_report(net, thr, files):
    """files: list of (group, kind, path). Runs the full serving path on each recording."""
    per_kind = defaultdict(list)
    for group, kind, path in files:
        try:
            y = ap.load_audio(path, max_seconds=cg.MAX_SECONDS)
        except ap.AudioDecodeError:
            continue
        if len(y) < ap.SAMPLE_RATE:
            continue
        times, _, _ = cg.detect(net, y, thr)
        summ = cg.cough_summary(times, 0, len(y) / ap.SAMPLE_RATE, thr)
        per_kind[kind].append((summ["coughs_detected"], summ["coughing_fits"]))
    out = {}
    for kind, rows in sorted(per_kind.items()):
        n = len(rows)
        counts = np.array([c for c, _ in rows])
        out[kind] = {"recordings": n, "median_coughs_detected": float(np.median(counts)),
                     "at_least_1_cough": proportion(int((counts >= 1).sum()), n),
                     f"at_least_{cg.MIN_COUGHS}_coughs": proportion(int((counts >= cg.MIN_COUGHS).sum()), n),
                     "coughing_fits_rule_fired": proportion(sum(f for _, f in rows), n)}
    return out


def china_report(net, thr, root, pad_s=0.5):
    """West China children's cough clips (Liao et al. 2022; one clip per child, 0-11 years, bronchitis or pneumonia).
    Every clip is a cough clip, so this measures detection only (no false-alarm rate). The clips are cut tightly
    around the coughs; in the app a cough sits inside a longer recording, so each clip is also scored with
    `pad_s` of very quiet noise on both sides (gives the onset gate the lead-in it gets in real use)."""
    rng = np.random.default_rng(0)
    out = {}
    for label in ("bronchitis", "pneumonia"):
        raw, padded, durs = [], [], []
        for f in sorted(glob.glob(f"{root}/{label}/*.mp3")):
            try:
                y = ap.load_audio(f, max_seconds=cg.MAX_SECONDS)
            except ap.AudioDecodeError:
                continue
            durs.append(len(y) / ap.SAMPLE_RATE)
            raw.append(len(cg.detect(net, y, thr)[0]))
            pad = (rng.standard_normal(int(pad_s * ap.SAMPLE_RATE)) * 1e-3).astype(np.float32)
            padded.append(len(cg.detect(net, np.concatenate([pad, y, pad[::-1]]), thr)[0]))
        raw, padded = np.array(raw), np.array(padded)
        n = len(raw)
        out[label] = {"children": n, "median_clip_seconds": r3(float(np.median(durs))),
                      "at_least_1_cough_as_given": proportion(int((raw >= 1).sum()), n),
                      "at_least_1_cough_with_lead_in": proportion(int((padded >= 1).sum()), n),
                      f"at_least_{cg.MIN_COUGHS}_coughs_with_lead_in": proportion(int((padded >= cg.MIN_COUGHS).sum()), n),
                      "median_coughs_detected_with_lead_in": float(np.median(padded))}
    for key in ("at_least_1_cough_as_given", "at_least_1_cough_with_lead_in"):
        out.setdefault("all_children", {})[key] = proportion(sum(out[k][key]["k"] for k in ("bronchitis", "pneumonia")),
                                                             sum(out[k][key]["n"] for k in ("bronchitis", "pneumonia")))
    out["note"] = ("Clips are pre-cut coughs, so only detection is measured. No croup or whoop labels: this set "
                   "cannot test the bark or fits prompts. Licence not confirmed (figshare unreachable here); "
                   "used for testing only, never for training or threshold choice.")
    return out


def coswara_files(dirs, keep):
    files = []
    for d in dirs:
        for p in sorted(glob.glob(f"{d}/*")):
            pid = os.path.basename(p)
            if not keep(pid):
                continue
            for kind, grp in KIND_GROUP.items():
                f = f"{p}/{kind}.wav"
                if os.path.exists(f):
                    files.append((pid, grp, f))
    return files


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", required=True)
    a.add_argument("--data", required=True)
    a.add_argument("--coswara", nargs="+", required=True)
    a.add_argument("--kids_dir", required=True)
    a.add_argument("--cries", required=True)
    a.add_argument("--esc50", required=True)
    a.add_argument("--kids", required=True)
    a.add_argument("--coswara_meta", required=True, help="combined_data.csv (ages)")
    a.add_argument("--china", help="folder with bronchitis/ and pneumonia/ MP3 clips (West China children)")
    a.add_argument("--out", required=True)
    args = a.parse_args()
    torch.set_num_threads(4)
    net, ck = cg.load_model(args.model)
    thr = float(ck["threshold"])
    kids = set(open(args.kids).read().split())
    X, meta = load_windows(args.data, kids)
    from train_cough import split_of

    rep = {"model": os.path.basename(args.model), "threshold": thr, "training_metrics": ck["metrics"],
           "note": ("Cough window labels are a proxy: loud bursts in Coswara cough recordings. Coswara is adults "
                    "15-90 plus a few children, recorded on their own phones in India; no African data, no "
                    "clinic recordings, almost no under-5s. Coughing fits and croup bark are not validated.")}
    rep["window_level"] = {"test_adults_and_cries": window_report(X, meta, net, thr, "test"),
                           "validation_optimistic": window_report(X, meta, net, thr, "val"),
                           "children_under_18": window_report(X, meta, net, thr, "children_test")}

    ages = {r["id"]: r["a"] for r in csv.DictReader(open(args.coswara_meta))}
    test_people = coswara_files(args.coswara, lambda pid: split_of("coswara", pid, kids) == "test")
    # children: those inside the main Coswara folders plus the folder that holds only children's participant dirs
    child_files = coswara_files(args.coswara, lambda pid: pid in kids)
    child_files += [(os.path.basename(p), grp, f"{p}/{kind}.wav") for p in sorted(glob.glob(f"{args.kids_dir}/*"))
                    for kind, grp in KIND_GROUP.items() if os.path.exists(f"{p}/{kind}.wav")]
    child_files = sorted(set(child_files))
    cries = sorted(glob.glob(f"{args.cries}/*/*.wav"))
    test_cries = [(os.path.basename(f)[:36], "infant_cry", f) for f in cries
                  if split_of("donateacry", os.path.basename(f)[:36], kids) == "test"]
    rep["recording_level"] = {
        "test_adults": recording_report(net, thr, test_people),
        "test_infant_cries": recording_report(net, thr, test_cries),
        "children_under_18": recording_report(net, thr, child_files),
    }
    child_ids = sorted({g for g, _, _ in child_files})
    child_ages = sorted(int(ages[i]) for i in child_ids if ages.get(i, "").isdigit())
    rep["children_under_18_ages"] = {"n": len(child_ids), "ages": child_ages,
                                     "under_5": sum(x < 5 for x in child_ages)}

    if args.china:
        rep["west_china_children"] = china_report(net, thr, args.china)

    # ESC-50: clip level per category
    rows = list(csv.DictReader(open(f"{args.esc50}/meta/esc50.csv")))
    per_cat = defaultdict(list)
    for r in rows:
        y = ap.load_audio(f"{args.esc50}/audio/{r['filename']}")
        times, _, _ = cg.detect(net, y, thr)
        per_cat[r["category"]].append(len(times))
    rep["esc50_external"] = {
        "share_of_clips_with_a_detected_cough": {c: proportion(sum(n > 0 for n in v), len(v)) for c, v in sorted(per_cat.items())},
        "coughing_clips_detected": proportion(sum(n > 0 for n in per_cat["coughing"]), len(per_cat["coughing"])),
        "non_cough_clips_with_false_cough": proportion(sum(n > 0 for c, v in per_cat.items() if c != "coughing" for n in v),
                                                       sum(len(v) for c, v in per_cat.items() if c != "coughing")),
    }

    # speed / size (one thread, like the server)
    torch.set_num_threads(1)
    y = ap.load_audio(test_people[0][2]) if test_people else np.zeros(30 * 16000, np.float32)
    y = np.tile(y, int(np.ceil(30 * 16000 / max(len(y), 1))))[:30 * 16000]
    t0 = time.time()
    for _ in range(5):
        cg.detect(net, y, thr)
    rep["speed"] = {"seconds_per_30s_recording_1_thread": r3((time.time() - t0) / 5),
                    "parameters": int(sum(p.numel() for p in net.parameters())),
                    "file_kb": round(os.path.getsize(args.model) / 1024)}
    json.dump(rep, open(args.out, "w"), indent=1)
    print(json.dumps(rep, indent=1)[:6000])


if __name__ == "__main__":
    main()
