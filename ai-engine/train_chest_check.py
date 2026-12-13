"""
Fit the not-a-chest-recording check (chest_check.py) and write chest_check.json.

    python train_chest_check.py --features features.json [--out chest_check.json] [--max-chest-reject 0.005]

features.json is a list of {"source", "label" (0 chest, 1 not chest), "split" (train/val/test),
"group", "kind", "feats"}.
Built by build_chest_check_data.py (see there for sources and splits). The report also refits the check
without each chest source in turn, to show how it treats a chest device it has never seen.

The model is a ridge-penalised logistic regression (numpy only). The threshold is the lowest one that rejects
at most --max-chest-reject of the VALIDATION chest recordings; test numbers are reported, not tuned on.
"""
import argparse
import json

import numpy as np

from chest_check import FEATURE_NAMES


def fit_logistic(X, y, w_pos, l2=1.0, iters=3000, lr=0.1):
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    sw = np.where(y == 1, w_pos, 1.0)
    sw = sw / sw.mean()
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        g = (p - y) * sw
        w -= lr * (X.T @ g / n + l2 * w / n)
        b -= lr * g.mean()
    return w, b


def fit(X, y, train_mask, val_chest_mask, max_chest_reject):
    """Standardise on train, fit, and set the threshold that rejects at most max_chest_reject of val chest."""
    mean, std = X[train_mask].mean(axis=0), X[train_mask].std(axis=0) + 1e-9
    Z = (X - mean) / std
    yt = y[train_mask]
    w, b = fit_logistic(Z[train_mask], yt, w_pos=(yt == 0).sum() / max((yt == 1).sum(), 1))
    p = 1 / (1 + np.exp(-(Z @ w + b)))
    val_chest = np.sort(p[val_chest_mask])
    k = int(np.floor(max_chest_reject * len(val_chest)))
    threshold = float(val_chest[len(val_chest) - 1 - k] + 1e-6) if len(val_chest) else 0.5
    return mean, std, w, b, p, threshold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", default="chest_check.json")
    ap.add_argument("--report", default="benchmarks/chest_check.json")
    ap.add_argument("--max-chest-reject", type=float, default=0.005)
    args = ap.parse_args()

    rows = [r for r in json.load(open(args.features)) if r.get("feats") is not None]
    X = np.array([r["feats"] for r in rows])
    y = np.array([r["label"] for r in rows], dtype=float)
    split = np.array([r["split"] for r in rows])
    source = np.array([r["source"] for r in rows])
    tr = split == "train"
    mean, std, w, b, p, threshold = fit(X, y, tr, (split == "val") & (y == 0), args.max_chest_reject)

    def rate(mask):
        return {"n": int(mask.sum()), "flagged_not_chest": int((p[mask] >= threshold).sum()),
                "rate": round(float((p[mask] >= threshold).mean()), 4) if mask.sum() else None}

    report = {"threshold": threshold, "max_chest_reject_on_validation": args.max_chest_reject,
              "feature_names": FEATURE_NAMES,
              "weights_on_standardised_features": dict(zip(FEATURE_NAMES, [round(float(v), 3) for v in w])),
              "by_source_split": {}, "by_kind_test": {}}
    for s in sorted(set(source)):
        for sp in ("train", "val", "test"):
            m = (source == s) & (split == sp)
            if m.any():
                report["by_source_split"][f"{s}/{sp}"] = rate(m)
    # How the check treats a chest device it has never seen: refit without one chest source at a time.
    report["leave_one_chest_source_out"] = {}
    negatives_test = (y == 1) & (split == "test")
    for held in sorted(set(source[y == 0])):
        keep = source != held
        _, _, _, _, ph, th = fit(X, y, tr & keep, (split == "val") & (y == 0) & keep, args.max_chest_reject)
        report["leave_one_chest_source_out"][held] = {
            "n": int((source == held).sum()),
            "rejected_as_not_chest": round(float((ph[source == held] >= th).mean()), 4),
            "not_chest_test_caught": round(float((ph[negatives_test] >= th).mean()), 4)}
    kinds = np.array([r["kind"] for r in rows])
    for kd in sorted(set(kinds[(y == 1)])):
        m = (kinds == kd) & (y == 1) & (split == "test")
        if m.any():
            report["by_kind_test"][kd] = rate(m)
    report["auc_test"] = auc(p[(split == "test") & (y == 1)], p[(split == "test") & (y == 0)])

    json.dump({"feature_names": FEATURE_NAMES, "mean": mean.tolist(), "std": std.tolist(),
               "weights": w.tolist(), "bias": float(b), "threshold": threshold,
               "fitted_on": "chest: SPRSound (v7 split) + other stethoscopes; not chest: Coswara + West China coughs; "
                            "train split, threshold on validation chest recordings",
               "report": args.report}, open(args.out, "w"), indent=1)
    json.dump(report, open(args.report, "w"), indent=1)
    print(json.dumps(report, indent=1))


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return None
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1
    return round(float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))), 4)


if __name__ == "__main__":
    main()
