"""
SPRSound (SJTU Paediatric Respiratory Sound Database) loader.

    https://github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound   (CC-BY-4.0, cite the TBioCAS 2022 paper)

Children aged 1 month - 18 years, Shanghai Children's Medical Center, Yunting II stethoscope (8 kHz).
Recording file names: <patient>_<age>_<sex>_<location>_<number>.wav. Patient-level diagnoses come from
the "Patient Summary" CSVs; recordings rated "Poor Quality" by the annotating paediatricians are skipped.

Anonymised files: the BioCAS 2023-2025 test releases contain 390 files with NO patient number
(e.g. "_0.5_1_p1_34878.wav"). They come from many children (at least 84 distinct release/age/sex groups),
so they must not be treated as one patient (the old code made them all patient "00000000", one giant
pseudo-child that landed in a single split). patient_key() gives each release + age + sex group its own
pseudo-patient. Two real children of the same age and sex in the same release are merged, which keeps
them in the same split (safe against leakage) but slightly understates the number of children.
Pass anonymised="exclude" to drop them instead; evaluate_model.py reports both.
"""
import csv
import glob
import json
import os

# SPRSound diagnosis -> engine class directory name (same names as raw_data_phase4/)
DIAGNOSIS_TO_CLASS = {
    "pneumonia (non-severe)": "pneumonia",
    "pneumonia (severe)": "pneumonia",
    "asthma": "asthma_wheeze",
    "bronchiolitis": "asthma_wheeze",   # grouped with wheeze, as in raw_data_phase4
    "control group": "normal",
}
# Everything else (bronchitis, URTI, bronchiectasis, ...) does not fit the 3 classes and is left out.

RECORDING_DIRS = [
    ("BioCAS2022/train2022_wav", "BioCAS2022/train2022_json"),
    ("BioCAS2022/test2022_wav", "BioCAS2022/test2022_json"),
    ("BioCAS2023/test2023_wav", "BioCAS2023/test2023_json"),
    ("BioCAS2024/test2024_wav", "BioCAS2024/test2024_json"),
    ("BioCAS2025/test2025_wav", "BioCAS2025/test2025_json"),
]


ANONYMISED_POLICIES = ("group", "exclude")


def is_anonymised(name):
    """True for SPRSound files without a patient number ("_<age>_<sex>_<location>_<number>")."""
    return name.startswith("_")


def patient_key(name, wav_dir):
    """Patient id for a recording file name (without .wav) found in wav_dir (e.g. "BioCAS2024/test2024_wav").

    Named files: "sprs:<8-digit patient number>". Anonymised files: one pseudo-patient per
    release + age + sex, "sprs-anon:<release>:<age>:<sex>".
    """
    parts = name.split("_")
    if is_anonymised(name):
        release = wav_dir.split("/")[0]
        return f"sprs-anon:{release}:{parts[1]}:{parts[2]}"
    return f"sprs:{parts[0].zfill(8)}"


def load_diagnoses(root):
    """patient id -> lower-case diagnosis. Patients with conflicting diagnoses are dropped."""
    seen = {}
    for path in glob.glob(os.path.join(root, "Patient Summary", "*.csv")):
        with open(path, encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                pid = row["patient_num"].strip().zfill(8)
                seen.setdefault(pid, set()).add(row["disease"].strip().lower())
    return {pid: next(iter(d)) for pid, d in seen.items() if len(d) == 1}


def sprsound_recordings(root, class_dirs, anonymised="group"):
    """Recordings as dicts compatible with train_robust.collect_recordings().

    Anonymised files have no patient number and so no diagnosis; they are always skipped here."""
    diagnoses = load_diagnoses(root)
    recordings, skipped = [], {"poor_quality": 0, "no_diagnosis": 0, "other_diagnosis": 0, "adult": 0}
    for wav_dir, json_dir in RECORDING_DIRS:
        annotations = {os.path.basename(p)[:-5]: p
                       for p in glob.glob(os.path.join(root, json_dir, "**", "*.json"), recursive=True)}
        for wav in sorted(glob.glob(os.path.join(root, wav_dir, "*.wav"))):
            name = os.path.basename(wav)[:-4]
            pid, age = name.split("_")[0].zfill(8), float(name.split("_")[1])
            if is_anonymised(name):
                skipped["no_diagnosis"] += 1
                continue
            if name in annotations:
                with open(annotations[name], encoding="utf-8") as fh:
                    if json.load(fh).get("record_annotation") == "Poor Quality":
                        skipped["poor_quality"] += 1
                        continue
            if pid not in diagnoses:
                skipped["no_diagnosis"] += 1
                continue
            cls = DIAGNOSIS_TO_CLASS.get(diagnoses[pid])
            if cls is None:
                skipped["other_diagnosis"] += 1
                continue
            if age >= 18:
                skipped["adult"] += 1
                continue
            recordings.append({"path": wav, "key": f"{wav_dir}/{name}.wav", "label": class_dirs.index(cls),
                               "patient": patient_key(name, wav_dir),
                               "source": "sprsound", "age_group": "child", "age": age})
    print(f"SPRSound: {len(recordings)} recordings used, skipped {skipped}")
    return recordings


# ---------------------------------------------------------------------------
# Sound-pattern labels (what is AUDIBLE), from the paediatricians' event annotations.
# A child's diagnosis is not audible in most single recordings (70-80% of recordings
# of sick children sound normal), so the model learns sounds; diagnosis is per child.
# ---------------------------------------------------------------------------
CONTINUOUS_EVENTS = {"Wheeze", "Rhonchi", "Stridor"}        # CAS -> "asthma_wheeze" class
CRACKLE_EVENTS = {"Fine Crackle", "Coarse Crackle"}         # DAS -> "pneumonia" class
BOTH_EVENTS = {"Wheeze+Crackle"}
SEVERITY = {"normal": 0, "asthma_wheeze": 1, "pneumonia": 2}  # crackles outrank wheeze (pneumonia pathway)


def event_class(event_type):
    if event_type in CRACKLE_EVENTS or event_type in BOTH_EVENTS:
        return "pneumonia"
    if event_type in CONTINUOUS_EVENTS:
        return "asthma_wheeze"
    return "normal"


def worst(classes):
    return max(classes, key=SEVERITY.get, default="normal")


def sprsound_sound_recordings(root, class_dirs, anonymised="group"):
    """Every annotated SPRSound recording, labelled by audible sound pattern.

    anonymised: "group" (one pseudo-patient per release + age + sex, see patient_key) or "exclude".

    Each recording dict carries 'events' [(start_s, end_s, class_dir)] so training can label
    each 5 s window by what is heard inside it; 'label' is the recording-level pattern and
    'patient_label' the child's worst pattern (used to stratify the split).
    """
    if anonymised not in ANONYMISED_POLICIES:
        raise ValueError(f"anonymised must be one of {ANONYMISED_POLICIES}")
    recordings, skipped = [], {"poor_quality": 0, "no_annotation": 0, "adult": 0, "anonymised": 0}
    for wav_dir, json_dir in RECORDING_DIRS:
        annotations = {os.path.basename(p)[:-5]: p
                       for p in glob.glob(os.path.join(root, json_dir, "**", "*.json"), recursive=True)}
        for wav in sorted(glob.glob(os.path.join(root, wav_dir, "*.wav"))):
            name = os.path.basename(wav)[:-4]
            age = float(name.split("_")[1])
            if is_anonymised(name) and anonymised == "exclude":
                skipped["anonymised"] += 1
                continue
            if name not in annotations:
                skipped["no_annotation"] += 1
                continue
            with open(annotations[name], encoding="utf-8") as fh:
                ann = json.load(fh)
            if ann.get("record_annotation") == "Poor Quality":
                skipped["poor_quality"] += 1
                continue
            events = [(int(e["start"]) / 1000, int(e["end"]) / 1000, event_class(e["type"]))
                      for e in ann.get("event_annotation") or []]
            if not events:
                skipped["no_annotation"] += 1
                continue
            if age >= 18:
                skipped["adult"] += 1
                continue
            recordings.append({"path": wav, "key": f"{wav_dir}/{name}.wav",
                               "label": class_dirs.index(worst(c for _, _, c in events)),
                               "events": [(s, e, class_dirs.index(c)) for s, e, c in events],
                               "event_types": [(int(e["start"]) / 1000, int(e["end"]) / 1000, e["type"])
                                               for e in ann.get("event_annotation") or []],
                               "patient": patient_key(name, wav_dir), "source": "sprsound", "age_group": "child",
                               "age": age, "sex": name.split("_")[2], "release": wav_dir.split("/")[0],
                               "anonymised": is_anonymised(name)})
    by_patient = {}
    for r in recordings:
        by_patient[r["patient"]] = max(by_patient.get(r["patient"], 0), SEVERITY[class_dirs[r["label"]]])
    inverse = {v: k for k, v in SEVERITY.items()}
    for r in recordings:
        r["patient_label"] = class_dirs.index(inverse[by_patient[r["patient"]]])
    print(f"SPRSound (sound labels): {len(recordings)} recordings, {len(by_patient)} children, skipped {skipped}")
    return recordings


def window_label(events, start_s, end_s, class_dirs):
    """Worst sound class (index) among events overlapping [start_s, end_s); None if no event overlaps."""
    overlapping = [c for s, e, c in events if s < end_s and e > start_s]
    if not overlapping:
        return None
    return max(overlapping, key=lambda c: SEVERITY[class_dirs[c]])


# ---------------------------------------------------------------------------
# Multi-label sound targets (model v8): crackles and wheeze are separate yes/no findings, so a window with
# "Wheeze+Crackle" teaches BOTH (the 3-class labels above train it as crackles only), and stridor gets its
# own output instead of being lumped in with wheeze: stridor in a calm child is an IMCI danger sign.
# ---------------------------------------------------------------------------
FINDING_NAMES = ("crackle", "wheeze", "stridor")
FINDING_EVENTS = {
    "crackle": {"Fine Crackle", "Coarse Crackle", "Wheeze+Crackle"},
    "wheeze": {"Wheeze", "Rhonchi", "Wheeze+Crackle"},
    "stridor": {"Stridor"},
}


def window_targets(event_types, start_s, end_s):
    """(crackle, wheeze, stridor) 0/1 targets for one window; None if no annotated event overlaps it."""
    overlapping = [t for s, e, t in event_types if s < end_s and e > start_s]
    if not overlapping:
        return None
    return tuple(float(any(t in FINDING_EVENTS[f] for t in overlapping)) for f in FINDING_NAMES)


def recording_findings(event_types):
    """(crackle, wheeze, stridor) booleans for a whole recording."""
    types = {t for _, _, t in event_types}
    return tuple(bool(types & FINDING_EVENTS[f]) for f in FINDING_NAMES)
