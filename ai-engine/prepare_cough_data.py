"""
Build the 1 s candidate windows (cough.py stage A onsets) that train_cough.py and evaluate_cough.py use.

Sources (all open, no sign-up; see benchmarks/cough_v1.json for what each is used for):
  Coswara  https://github.com/iiscleap/Coswara-Data  (CC BY 4.0) - extract the date folders you want
  Donate-a-cry  https://github.com/gveres/donateacry-corpus  (ODbL) - infant cries, not-cough examples
  ESC-50  https://github.com/karolpiczak/ESC-50  (CC BY-NC) - external TEST only, never trained on

    python prepare_cough_data.py --coswara DIR/*/ --coswara_kids DIR --cries DIR --esc50 DIR --out OUTDIR

Labels in a Coswara cough recording: onsets whose peak is within 12 dB of the recording's loudest frame are
coughs; onsets 25 dB or more below it are breaths/noise (not cough); the ones in between are left out.
Every onset in breathing, counting and vowel recordings is not cough (at most 12 per recording).
"""
import argparse, os, glob, json, subprocess, random, csv
import numpy as np
from multiprocessing import Pool
import cough

def load(p, max_s=60):
    r = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", p, "-t", str(max_s), "-ac", "1",
                        "-ar", "16000", "-f", "f32le", "-"], capture_output=True)
    return np.frombuffer(r.stdout, np.float32).copy()

POS_DB, NEG_DB = -12.0, -25.0       # cough files: loud bursts = cough, much quieter = inhalation/noise
NEG_CAP = 12
COS_KINDS = ["cough-heavy", "cough-shallow", "breathing-deep", "breathing-shallow", "counting-normal",
             "counting-fast", "vowel-a", "vowel-e", "vowel-o"]

def coswara_participant(pdir):
    pid = os.path.basename(pdir); rng = random.Random(pid)
    out = []
    for kind in COS_KINDS:
        f = f"{pdir}/{kind}.wav"
        if not os.path.exists(f): continue
        y = load(f)
        if len(y) < 1600 or np.max(np.abs(y)) < 1e-4: continue
        on = cough.find_onsets(y)
        if not on: continue
        db = cough.frame_db(y); mx = db.max()
        items = []
        for o in on:
            pk = db[o // 160: o // 160 + 20].max() - mx
            if kind.startswith("cough"):
                if pk >= POS_DB: items.append((o, 1, "cough"))
                elif pk <= NEG_DB: items.append((o, 0, "quiet_in_cough_file"))
            else:
                items.append((o, 0, kind.split("-")[0]))
        neg = [i for i in items if i[1] == 0]; pos = [i for i in items if i[1] == 1]
        if len(neg) > NEG_CAP: neg = rng.sample(neg, NEG_CAP)
        for o, lab, sub in pos + neg:
            out.append((cough.candidate_window(y, o).astype(np.float16), lab, "coswara", pid, sub, kind, round(o / 16000, 2)))
    return out

def cry_file(f):
    uid = os.path.basename(f)[:36]
    y = load(f)
    on = cough.find_onsets(y)
    rng = random.Random(f)
    if len(on) > NEG_CAP: on = rng.sample(on, NEG_CAP)
    return [(cough.candidate_window(y, o).astype(np.float16), 0, "donateacry", uid, "cry", "cry", round(o / 16000, 2)) for o in on]

ESC50 = "."


def esc_file(row):
    y = load(os.path.join(ESC50, "audio", row["filename"]))
    on = cough.find_onsets(y)
    return [(cough.candidate_window(y, o).astype(np.float16), int(row["category"] == "coughing"), "esc50",
             row["filename"], row["category"], "fold" + row["fold"], round(o / 16000, 2)) for o in on] or \
           [(None, int(row["category"] == "coughing"), "esc50", row["filename"], row["category"], "fold" + row["fold"], -1)]

OUT = "."


def save(name, rows):
    rows_w = [r for r in rows if r[0] is not None]
    X = np.stack([r[0] for r in rows_w]) if rows_w else np.zeros((0, 16000), np.float16)
    meta = [dict(label=r[1], source=r[2], group=r[3], sub=r[4], kind=r[5], t=r[6], has_window=r[0] is not None) for r in rows]
    np.save(f"{OUT}/windows_{name}.npy", X)
    json.dump(meta, open(f"{OUT}/meta_{name}.json", "w"))
    print(name, X.shape, sum(m["label"] for m in meta))

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--coswara", nargs="*", default=[], help="extracted Coswara date folders")
    a.add_argument("--coswara_kids", default=None, help="folder of participant dirs of under-18s (test only)")
    a.add_argument("--cries", default=None, help="donateacry_corpus_cleaned_and_updated_data")
    a.add_argument("--esc50", default=None)
    a.add_argument("--out", required=True)
    args = a.parse_args()
    OUT, ESC50 = args.out, args.esc50 or "."
    with Pool(4) as pool:
        if args.coswara:
            pdirs = sorted(p for d in args.coswara for p in glob.glob(f"{d}/*") if os.path.isdir(p))
            save("coswara", [r for rs in pool.map(coswara_participant, pdirs, chunksize=8) for r in rs])
        if args.coswara_kids:
            pdirs = sorted(glob.glob(f"{args.coswara_kids}/*"))
            save("coswara_kids", [r for rs in pool.map(coswara_participant, pdirs) for r in rs])
        if args.cries:
            cries = sorted(glob.glob(f"{args.cries}/*/*.wav"))
            save("cry", [r for rs in pool.map(cry_file, cries) for r in rs])
        if args.esc50:
            esc = list(csv.DictReader(open(os.path.join(args.esc50, "meta", "esc50.csv"))))
            save("esc50", [r for rs in pool.map(esc_file, esc) for r in rs])
