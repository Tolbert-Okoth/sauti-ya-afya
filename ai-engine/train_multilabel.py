"""
Train model v8: separate yes/no outputs for crackles, wheeze and stridor on the short-frame front end (v5).

    python train_multilabel.py --sprsound-dir /path/to/SPRSound \\
        [--split-manifest splits/sprsound_v7_seed42.json] [--init sauti_mobilenet_v7.pth] [--epochs 10]

What changes from train_robust.py (model v7):
- Front end v5 (audio_pipeline.window_tensor_v5): 25 ms and 64 ms frames on a 10 ms grid, 50-2000 Hz, float,
  no 8-bit quantisation and no 224x224 stretch. --frontend v4 keeps the old image, for the ablation.
- Three independent sigmoid outputs (pediatric_data.FINDING_NAMES): a window with "Wheeze+Crackle" teaches
  both crackles and wheeze, and stridor has its own output instead of being trained as wheeze.
- Binary cross-entropy with a moderate positive weight (sqrt of the negative/positive ratio) instead of
  class-balanced sampling, which made v7's crackle scores about twice too high.
- The same patient split as v7 (--split-manifest), so test children are the ones v7 never saw.
- The epoch is picked on VALIDATION children (mean of the crackle and wheeze recording-level AUCs); test is
  scored once at the end. Decision thresholds, calibration and child rules are chosen afterwards on
  validation by calibrate_multilabel.py.
- Initial weights: ImageNet weights cannot be downloaded on every machine, so --init can start the backbone
  from an earlier checkpoint (v7: ImageNet MobileNetV2 fine-tuned on the same TRAINING children). Its
  classifier is replaced. --init imagenet / random are the alternatives.

Writes the checkpoint, <model>.metrics.json and <model>.scores.json (validation and test recording scores).
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models

import audio_pipeline as ap
import evaluation as ev
import train_robust as tr
from noise_mix import SYNTHETIC, mix, noise_groups, synthetic_noise
from pediatric_data import FINDING_NAMES, recording_findings, sprsound_sound_recordings, window_targets

MODEL_PATH = 'sauti_mobilenet_v8.pth'


def features(w, frontend):
    if frontend == 'v6':
        return ap.spectrogram_channels_v6(w).half()
    if frontend == 'v5':
        return ap.spectrogram_channels_v5(w).half()      # 2 channels; the onset channel is added per batch
    return ap.window_tensor(w).half()


def to_input(batch, frontend):
    batch = batch.float()
    return ap.channels_to_input_v5(batch) if frontend in ('v5', 'v6') else batch


def featurise(recordings, frontend, noise_dir='', noise_copies=0, seed=0):
    """Per recording: list of (features, targets or None). Noisy copies only for training recordings."""
    groups = noise_groups(noise_dir) if noise_dir and os.path.isdir(noise_dir) else {}
    choices = list(groups) + list(SYNTHETIC)
    rng = np.random.default_rng(seed)
    out = []
    for i, r in enumerate(recordings):
        y = ap.load_audio(r['path'])
        versions = [y]
        for _ in range(noise_copies):
            g = choices[rng.integers(len(choices))]
            noise = (ap.load_audio(groups[g][rng.integers(len(groups[g]))]) if g in groups
                     else synthetic_noise(g, len(y), rng))
            versions.append(mix(y, noise, rng.uniform(0, 20), rng))
        items = []
        for v_i, v in enumerate(versions):
            usable, _, _, _, starts = ap.analysis_windows(v, return_starts=True)
            for w, start in zip(usable, starts):
                items.append((features(w, frontend), window_targets(r['event_types'], start, start + ap.WINDOW_SECONDS),
                              v_i))
        out.append(items)
        if (i + 1) % 500 == 0:
            print(f"   featurised {i + 1}/{len(recordings)}", flush=True)
    return out


def build_model(init, n_out=len(FINDING_NAMES)):
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT if init == 'imagenet' else None)
    if init not in ('imagenet', 'random'):
        state = torch.load(init, map_location='cpu', weights_only=False)['state_dict']
        backbone = {k: v for k, v in state.items() if not k.startswith('classifier.')}
        missing, unexpected = model.load_state_dict(backbone, strict=False)
        assert not unexpected and all(k.startswith('classifier.') for k in missing), (missing, unexpected)
    model.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(model.last_channel, n_out))
    return model


def spec_augment(batch, frontend):
    """Frequency and time masks plus a circular time shift, sized for the input."""
    batch = batch.clone()
    F, T = batch.shape[-2], batch.shape[-1]
    fmax, tmax, shift = (16, 50, 50) if frontend in ('v5', 'v6') else (20, 20, 20)
    for x in batch:
        f0 = random.randint(0, F - 1); x[..., f0:f0 + random.randint(0, fmax), :] = 0
        t0 = random.randint(0, T - 1); x[..., :, t0:t0 + random.randint(0, tmax)] = 0
    return torch.roll(batch, shifts=random.randint(-shift, shift), dims=-1)


@torch.no_grad()
def recording_scores(model, feats, frontend, batch=64):
    """Per recording: {'mean': [3], 'max': [3]} of window sigmoid scores (clean version only), or None."""
    model.eval()
    out = []
    for items in feats:
        xs = [x for x, _, v in items if v == 0]
        if not xs:
            out.append(None)
            continue
        probs = []
        for i in range(0, len(xs), batch):
            probs.append(torch.sigmoid(model(to_input(torch.stack(xs[i:i + batch]), frontend))))
        p = torch.cat(probs)
        out.append({'mean': p.mean(0).tolist(), 'max': p.max(0).values.tolist(), 'windows': len(xs)})
    return out


def finding_aucs(recordings, scores, agg='mean'):
    res = {}
    for j, f in enumerate(FINDING_NAMES):
        y = [recording_findings(r['event_types'])[j] for r, s in zip(recordings, scores) if s is not None]
        s = [s[agg][j] for s in scores if s is not None]
        res[f] = ev.auc(np.array(y), np.array(s)) if 0 < sum(y) < len(y) else None
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sprsound-dir', required=True)
    p.add_argument('--split-manifest', default='splits/sprsound_v7_seed42.json')
    p.add_argument('--anonymised', default='group')
    p.add_argument('--frontend', choices=['v6', 'v5', 'v4'], default='v5')
    p.add_argument('--wheeze-share', type=float, default=0.0,
                   help='if > 0, sample training windows so this share of each epoch has wheeze (v7 trained on balanced '
                        'classes, about a third wheeze); the wheeze loss weight is then 1 so wheeze is not boosted twice')
    p.add_argument('--init', default='sauti_mobilenet_v7.pth', help="checkpoint path, 'imagenet' or 'random'")
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--noise-aug-dir', default='', help='noise clips (one folder per group); synthetic hiss/hum always')
    p.add_argument('--noise-copies', type=int, default=1)
    p.add_argument('--max-pos-weight', type=float, default=10.0)
    p.add_argument('--threads', type=int, default=os.cpu_count())
    p.add_argument('--model-out', default=MODEL_PATH)
    p.add_argument('--smoke', type=int, default=0, help='use only the first N recordings of each split (code check)')
    p.add_argument('--soft-crackle-negatives', type=float, default=0.0,
                   help='crackle target for windows without annotated crackles in children who have crackles in some '
                        'recording (likely missed crackles); 0 keeps hard labels')
    p.add_argument('--mixup', type=float, default=0.0, help='mixup Beta(alpha, alpha) on inputs and targets; 0 = off')
    p.add_argument('--mixup-prob', type=float, default=0.5, help='share of batches that are mixed')
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    recordings = sprsound_sound_recordings(args.sprsound_dir, tr.CLASS_DIRS, args.anonymised)
    splits = tr.apply_split_manifest(recordings, args.split_manifest)
    splits['train'] = splits['train'] + splits.get('train_unused', [])
    if args.smoke:
        for name in ('train', 'val', 'test'):
            splits[name] = splits[name][::max(1, len(splits[name]) // args.smoke)][:args.smoke]
    assert not ({r['patient'] for r in splits['train']} & {r['patient'] for r in splits['test']}), 'patient leak'
    assert not ({r['patient'] for r in splits['val']} & {r['patient'] for r in splits['test']}), 'patient leak'
    for name in ('train', 'val', 'test'):
        counts = np.sum([recording_findings(r['event_types']) for r in splits[name]], 0)
        print(f"{name}: {len(splits[name])} recordings, {len({r['patient'] for r in splits[name]})} children, "
              f"recordings with {dict(zip(FINDING_NAMES, counts.tolist()))}", flush=True)

    t0 = time.time()
    cache = f"{os.path.splitext(args.model_out)[0]}.train_cache_{args.frontend}_n{args.noise_copies}_s{args.seed}.pt"
    crackle_children = {r['patient'] for r in splits['train']
                        if recording_findings(r['event_types'])[FINDING_NAMES.index('crackle')]}
    if os.path.exists(cache):
        loaded = torch.load(cache)
        x_train, y_train = loaded[0], loaded[1]
        in_crackle_child = loaded[2] if len(loaded) > 2 else None
        print(f"Loaded training windows from {cache}", flush=True)
    else:
        train_feats = featurise(splits['train'], args.frontend, args.noise_aug_dir, args.noise_copies, args.seed)
        xs, ys, kid = [], [], []
        for r, items in zip(splits['train'], train_feats):
            for x, y, _ in items:
                if y is not None:
                    xs.append(x); ys.append(y); kid.append(r['patient'] in crackle_children)
        del train_feats
        # copy into one preallocated tensor while releasing the per-window tensors (avoids holding two copies)
        x_train = torch.empty((len(xs),) + tuple(xs[0].shape), dtype=xs[0].dtype)
        xs.reverse()
        for i in range(len(x_train)):
            x_train[i] = xs.pop()
        y_train = torch.tensor(ys, dtype=torch.float32)
        in_crackle_child = torch.tensor(kid, dtype=torch.bool)
        torch.save((x_train, y_train, in_crackle_child), cache)
    feats = {'val': featurise(splits['val'], args.frontend), 'test': featurise(splits['test'], args.frontend)}
    pos = (y_train > 0.5).sum(0).float()
    softened = 0
    if args.soft_crackle_negatives > 0:
        assert in_crackle_child is not None, 'cache lacks child flags: delete it and featurise again'
        j = FINDING_NAMES.index('crackle')
        mask = in_crackle_child & (y_train[:, j] < 0.5)
        y_train[mask, j] = args.soft_crackle_negatives
        softened = int(mask.sum())
        print(f"Soft crackle negatives: {softened} windows of {len(crackle_children)} crackle children set to "
              f"{args.soft_crackle_negatives}", flush=True)
    pos_weight = torch.clamp(torch.sqrt((len(y_train) - pos) / pos.clamp(min=1)), 1.0, args.max_pos_weight)
    print(f"Featurised in {time.time() - t0:.0f} s. Training windows {len(y_train)}, positives "
          f"{dict(zip(FINDING_NAMES, pos.int().tolist()))}, pos_weight {[round(v, 2) for v in pos_weight.tolist()]}",
          flush=True)

    if args.wheeze_share > 0:
        wz = y_train[:, FINDING_NAMES.index('wheeze')] > 0.5
        n_pos = int(wz.sum())
        weights = torch.where(wz, args.wheeze_share / n_pos, (1.0 - args.wheeze_share) / (len(wz) - n_pos)).double()
        sampler = torch.utils.data.WeightedRandomSampler(weights, num_samples=len(y_train), replacement=True,
                                                         generator=torch.Generator().manual_seed(args.seed))
        pos_weight[FINDING_NAMES.index('wheeze')] = 1.0
        print(f"Wheeze-rich sampling: {args.wheeze_share:.0%} of each epoch; pos_weight now "
              f"{[round(v, 2) for v in pos_weight.tolist()]}", flush=True)
        loader = DataLoader(TensorDataset(x_train, y_train), batch_size=args.batch_size, sampler=sampler)
    else:
        loader = DataLoader(TensorDataset(x_train, y_train), batch_size=args.batch_size, shuffle=True)
    model = build_model(args.init)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best, best_state, best_epoch, history = -1.0, None, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t1, total = time.time(), 0.0
        for xb, yb in loader:
            xb = to_input(xb, args.frontend)
            if args.mixup > 0 and random.random() < args.mixup_prob:
                lam = float(np.random.beta(args.mixup, args.mixup))
                perm = torch.randperm(len(yb))
                xb, yb = lam * xb + (1 - lam) * xb[perm], lam * yb + (1 - lam) * yb[perm]
            xb = spec_augment(xb, args.frontend)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(yb)
        scheduler.step()
        val_scores = recording_scores(model, feats['val'], args.frontend)
        aucs = finding_aucs(splits['val'], val_scores)
        score = float(np.mean([aucs['crackle'], aucs['wheeze']]))
        history.append({'epoch': epoch, 'train_loss': round(total / len(y_train), 4),
                        'val_auc': {k: ev.r3(v) for k, v in aucs.items()}, 'seconds': round(time.time() - t1)})
        print(f"Epoch {epoch}/{args.epochs} loss={total / len(y_train):.4f} val AUC "
              f"{ {k: ev.r3(v) for k, v in aucs.items()} } ({time.time() - t1:.0f} s)", flush=True)
        if score > best:
            best, best_epoch = score, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    scores = {name: dict(zip([r['key'] for r in splits[name]], recording_scores(model, feats[name], args.frontend)))
              for name in ('val', 'test')}
    metrics = {
        'model': os.path.basename(args.model_out), 'outputs': list(FINDING_NAMES), 'output_type': 'sigmoid',
        'wheeze_share': args.wheeze_share, 'frontend': args.frontend, 'pipeline_version': {'v6': 6, 'v5': 5, 'v4': 4}[args.frontend],
        'init': os.path.basename(args.init), 'seed': args.seed, 'epochs': args.epochs, 'best_epoch': best_epoch,
        'pos_weight': [round(v, 3) for v in pos_weight.tolist()], 'training_windows': len(y_train),
        'noise_augmentation': {'dir': os.path.basename(os.path.normpath(args.noise_aug_dir)) if args.noise_aug_dir else None,
                               'synthetic': list(SYNTHETIC), 'copies': args.noise_copies, 'snr_db': [0, 20]},
        'label_softening': {'soft_crackle_negatives': args.soft_crackle_negatives, 'windows_softened': softened},
        'mixup': {'alpha': args.mixup, 'prob': args.mixup_prob},
        'split': {'manifest': os.path.basename(args.split_manifest), 'anonymised': args.anonymised},
        'history': history,
        'validation_auc_used_for_epoch_selection': history[best_epoch - 1]['val_auc'],
        'test_auc_mean_pooled': {k: ev.r3(v) for k, v in finding_aucs(splits['test'], list(scores['test'].values())).items()},
        'note': 'Thresholds, calibration and child rules are chosen on validation by calibrate_multilabel.py.',
    }
    torch.save({'state_dict': best_state, 'outputs': list(FINDING_NAMES), 'output_type': 'sigmoid',
                'wheeze_share': args.wheeze_share, 'frontend': args.frontend, 'pipeline_version': metrics['pipeline_version'], 'metrics': metrics},
               args.model_out)
    base = os.path.splitext(args.model_out)[0]
    with open(base + '.metrics.json', 'w', encoding='utf-8') as fh:
        json.dump(metrics, fh, indent=2)
    with open(base + '.scores.json', 'w', encoding='utf-8') as fh:
        json.dump(scores, fh)
    print(json.dumps({k: metrics[k] for k in ('best_epoch', 'validation_auc_used_for_epoch_selection',
                                              'test_auc_mean_pooled')}, indent=1))


if __name__ == '__main__':
    main()
