"""
Build the feature file that train_chest_check.py fits the not-a-chest-recording check on.

    python build_chest_check_data.py --sprsound-dir /data/SPRSound --coswara-dir /data/coswara_extracted \
        --cough-dir /data/west_china_coughs [--extra-chest-dir ../raw_data_phase4] --out chest_check_features.json

Chest (label 0):
  * SPRSound, with the frozen lung-model split (splits/sprsound_v7_seed42.json): the lung model's test
    children stay test children here too.
  * --extra-chest-dir: other stethoscopes (ICBHI Meditron / Littmann, King Abdullah University Hospital,
    teaching clips), split by file, so the check is not tied to SPRSound's one device.
Not chest (label 1):
  * Coswara (CC BY 4.0): cough, breathing, counting and vowels recorded in the air on phones and laptops,
    split by participant. Unpack some of its dated archives into --coswara-dir (<date>/<participant>/*.wav).
  * West China children's coughs (Liao et al., PLoS ONE 2022; figshare 10.6084/m9.figshare.21176197),
    split by child (one clip per child).
Features come from chest_check.features() on audio decoded exactly as the app decodes it (load_audio).
"""
import argparse
import glob
import hashlib
import json
import os
import re
import multiprocessing

import audio_pipeline as ap
import chest_check as cc

SPLIT_MANIFEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "splits", "sprsound_v7_seed42.json")


def hashed_split(key, val=0.2, test=0.2):
    h = int(hashlib.sha1(key.encode()).hexdigest(), 16) % 1000 / 1000
    return "test" if h < test else ("val" if h < test + val else "train")


def extra_chest_source(name):
    if "Meditron" in name or "LittC2SE" in name:
        return "icbhi"
    if re.match(r"^[BDE]P\d", name):
        return "kauh"
    if re.match(r"^P\d+", name):
        return "p_healthy"
    return "teaching_clips"


def items(args):
    out = []
    for key, split in json.load(open(SPLIT_MANIFEST))["recordings"].items():
        out.append(dict(path=os.path.join(args.sprsound_dir, key), source="sprsound", label=0, split=split,
                        group=os.path.basename(key).split("_")[0], kind="chest"))
    if args.extra_chest_dir:
        for p in sorted(glob.glob(os.path.join(args.extra_chest_dir, "*", "*"))):
            name = os.path.basename(p)
            out.append(dict(path=p, source=extra_chest_source(name), label=0, split=hashed_split("chest" + name),
                            group=name, kind="chest"))
    for p in sorted(glob.glob(os.path.join(args.coswara_dir, "*", "*", "*.wav"))):
        pid = p.split(os.sep)[-2]
        out.append(dict(path=p, source="coswara", label=1, split=hashed_split("cosw" + pid), group=pid,
                        kind=os.path.basename(p)[:-4]))
    for p in sorted(glob.glob(os.path.join(args.cough_dir, "*", "*.mp3"))):
        child = os.path.basename(p)[:-4]
        out.append(dict(path=p, source="westchina", label=1, split=hashed_split("wc" + child), group=child,
                        kind="cough"))
    return out


def featurise(item):
    try:
        y = ap.load_audio(item["path"])
        f = cc.features(y)
        return dict(item, feats=None if f is None else [float(v) for v in f])
    except Exception as e:      # undecodable file: kept with feats None so it is counted, not silently lost
        return dict(item, feats=None, error=str(e)[:100])


def _one_thread():
    import torch
    torch.set_num_threads(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sprsound-dir", required=True)
    parser.add_argument("--coswara-dir", required=True)
    parser.add_argument("--cough-dir", required=True)
    parser.add_argument("--extra-chest-dir", default="")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", default="chest_check_features.json")
    args = parser.parse_args()
    # spawn, not fork: a forked copy of torch's thread pool can hang the workers
    with multiprocessing.get_context("spawn").Pool(args.workers, initializer=_one_thread) as pool:
        rows = pool.map(featurise, items(args), chunksize=20)
    roots = {"sprsound": args.sprsound_dir, "coswara": args.coswara_dir, "westchina": args.cough_dir}
    for r in rows:      # store paths relative to each source's folder, so the file names no local paths
        root = roots.get(r["source"], args.extra_chest_dir)
        r["path"] = os.path.relpath(r["path"], root)
    json.dump(rows, open(args.out, "w"))
    print(f"{len(rows)} recordings, {sum(r['feats'] is None for r in rows)} too short or undecodable")


if __name__ == "__main__":
    main()
