"""
Train the phone-microphone cough detector (cough.py, stage B) on open data.

Input: the candidate windows written by prepare_cough_data.py (stage A onsets, 1 s at 16 kHz):
  - Coswara (CC BY 4.0, IISc Bangalore; ages 15-90 plus a few children, many phones):
      cough recordings: loud bursts = cough (label 1), much quieter onsets = inhalation/noise (label 0);
      breathing, counting (speech) and sustained vowels from the SAME people and phones = not cough (0).
  - Donate-a-cry corpus (ODbL; infant cries recorded on parents' phones) = not cough (0).
  - ESC-50 (CC BY-NC) is NOT used for training (non-commercial licence); it is an external test only.

Splits (by person, never by window): every Coswara participant under 18 is held out as the children's
test set. Adults and cry-app instances are split 70/15/15 into train / validation / test by a hash of
their id. The epoch and the decision threshold are chosen on validation; headline numbers are test only
(evaluate_cough.py).

Augmentation, applied to both classes so it carries no label information: speed/pitch change
(0.85-1.4x, biased up to mimic smaller children's airways), additive white/pink noise at 3-30 dB SNR,
random low-pass (3-8 kHz, cheap phone microphones), and a small time shift.

    python train_cough.py --data /path/to/windows --out sauti_cough_v1.pth
"""
import argparse
import hashlib
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio.functional as AF

import cough
from evaluation import auc

SEED = 0
NEG_PER_POS = 3


def split_of(source, group, kids):
    if source == "esc50":
        return "external"
    if source == "coswara" and group in kids:
        return "children_test"
    h = int(hashlib.sha256(f"{source}:{group}".encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else "val" if h < 85 else "test"


def load(data_dir, kids):
    X, meta = [], []
    for name in ("coswara", "cry", "coswara_kids", "esc50"):
        try:
            x = np.load(f"{data_dir}/windows_{name}.npy", mmap_mode="r")
            m = json.load(open(f"{data_dir}/meta_{name}.json"))
        except FileNotFoundError:
            continue
        m = [d for d in m if d["has_window"]]
        assert len(m) == len(x), name
        for d in m:
            d["split"] = split_of(d["source"], d["group"], kids)
        X.append(x)
        meta += m
    return np.concatenate(X), meta


# Speed/pitch factors as small-integer ratios, so resampling is cheap (num/den: >1 = faster, higher pitch).
RATES = [(17, 20), (9, 10), (19, 20), (1, 1), (21, 20), (11, 10), (6, 5), (13, 10), (7, 5)]
RATE_P = np.array([1, 1, 1, 2, 1, 2, 2, 2, 1], float) / 13      # biased up, towards children's airways


def _fit(w):
    return w[..., :16000] if w.shape[-1] >= 16000 else F.pad(w, (0, 16000 - w.shape[-1]))


def augment(wave, gen):
    """wave: (B, 16000) float tensor. Vectorised per sub-batch."""
    b = wave.shape[0]
    out = wave.clone()
    choice = gen.choice(len(RATES), size=b, p=RATE_P)
    for r in np.unique(choice):
        num, den = RATES[r]
        if num != den:
            m = torch.as_tensor(choice == r)
            out[m] = _fit(AF.resample(out[m], num, den))
    lp = torch.as_tensor(gen.random(b) < 0.5)
    if lp.any():
        out[lp] = AF.lowpass_biquad(out[lp], 16000, float(gen.uniform(3000, 7500)))
    shifts = gen.integers(-1600, 1600, size=b)
    out = torch.stack([torch.roll(out[i], int(shifts[i])) for i in range(b)])
    noise = torch.randn(b, 16000)
    pink = torch.as_tensor(gen.random(b) < 0.5)
    if pink.any():
        p = torch.cumsum(noise[pink], 1)
        noise[pink] = p - AF.lowpass_biquad(p, 16000, 20.0)
    snr = torch.as_tensor(gen.uniform(3, 30, size=b), dtype=torch.float32)
    ps = out.pow(2).mean(1) + 1e-10
    pn = noise.pow(2).mean(1) + 1e-10
    scale = torch.sqrt(ps / pn / (10 ** (snr / 10))) * torch.as_tensor(gen.random(b) < 0.7, dtype=torch.float32)
    return out + noise * scale[:, None]


def predict(net, X, idx, bs=512):
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            out.append(torch.sigmoid(net(cough.features(np.asarray(X[idx[i:i + bs]], np.float32)))).numpy())
    return np.concatenate(out) if out else np.zeros(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--kids", required=True, help="file with Coswara ids of participants under 18")
    ap.add_argument("--out", default="sauti_cough_v1.pth")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()
    torch.manual_seed(SEED)
    gen = np.random.default_rng(SEED)
    kids = set(open(args.kids).read().split())
    X, meta = load(args.data, kids)
    y = np.array([d["label"] for d in meta], np.float32)
    split = np.array([d["split"] for d in meta])
    tr, va = np.where(split == "train")[0], np.where(split == "val")[0]
    print({s: int((split == s).sum()) for s in np.unique(split)}, "train positives", int(y[tr].sum()))

    net = cough.CoughNet()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    # Each epoch: every training cough window plus a fresh random sample of NEG_PER_POS times as many
    # non-cough windows (keeps an epoch short on CPU; over the epochs most non-cough windows are seen).
    tr_pos, tr_neg = tr[y[tr] == 1], tr[y[tr] == 0]
    n_epoch = len(tr_pos) * (1 + NEG_PER_POS)
    steps = args.epochs * (n_epoch // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    pos_w = torch.tensor(float(NEG_PER_POS))
    best, history = (-1, None, None), []
    for ep in range(args.epochs):
        net.train()
        t0 = time.time()
        perm = gen.permutation(np.concatenate([tr_pos, gen.choice(tr_neg, len(tr_pos) * NEG_PER_POS, replace=False)]))
        losses = []
        for i in range(n_epoch // args.batch):
            b = np.sort(perm[i * args.batch:(i + 1) * args.batch])
            wave = augment(torch.as_tensor(np.asarray(X[b], np.float32)), gen)
            loss = F.binary_cross_entropy_with_logits(net(cough.features(wave)), torch.as_tensor(y[b]),
                                                      pos_weight=pos_w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        pv = predict(net, X, va)
        a = auc(y[va], pv)
        history.append({"epoch": ep + 1, "loss": round(float(np.mean(losses)), 4), "val_auc": round(a, 4),
                        "seconds": round(time.time() - t0)})
        print(history[-1], flush=True)
        if a > best[0]:
            best = (a, {k: v.clone() for k, v in net.state_dict().items()}, ep + 1)

    net.load_state_dict(best[1])
    pv = predict(net, X, va)
    neg = np.sort(pv[y[va] == 0])
    # Threshold: 95% specificity on validation non-cough windows (speech, breathing, crying, quiet sounds),
    # so a health worker talking near the phone rarely counts as a cough.
    threshold = float(neg[int(np.ceil(0.95 * len(neg))) - 1])
    sens = float((pv[y[va] == 1] >= threshold).mean())
    print("best epoch", best[2], "val auc", round(best[0], 4), "threshold", round(threshold, 4), "val sens", round(sens, 3))
    torch.save({"state_dict": best[1], "pipeline_version": cough.COUGH_PIPELINE_VERSION, "threshold": round(threshold, 4),
                "metrics": {"val_auc": round(best[0], 4), "val_sensitivity_at_threshold": round(sens, 3),
                            "val_specificity_target": 0.95, "best_epoch": best[2], "history": history},
                "data": "Coswara (CC BY 4.0) adults + Donate-a-cry (ODbL); children and ESC-50 held out"}, args.out)


if __name__ == "__main__":
    main()
