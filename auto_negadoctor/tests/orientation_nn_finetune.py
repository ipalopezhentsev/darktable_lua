"""Orientation model — EXPERIMENT 2 (2026-12-10): a network TRAINED on the
4-way task (which quarter turn shows this picture upright?), leave-one-roll-out
over the orientation ground-truth rolls (orientation_nn_dataset.py).

  --arch convnext_tiny : ImageNet ConvNeXt-tiny, its stages from --train-from on
                         fine-tuned + a new head on a 2x2 pooled grid;
  --arch head          : the WHOLE ConvNeXt-tiny frozen (--train-from 8), a
                         small head trained on its last feature map;
  --arch small         : a small CNN trained FROM SCRATCH (no outside weights).

Samples: each training frame's upright picture and its left-right mirror (also
upright), turned 0..3 quarter turns (answer (4 - q) % 4), with random crops
(scale 0.75–1 per side), brightness / contrast jitter and random grey. Input
keeps the shape (aspect mode: short side S, long side 1.5 S).

Judged like experiment 1 (orientation_nn_experiment.py) on the frames as
EXPORTED: TTA over the export's 4 turns + its mirror's 4 (mean log p), plus the
prior over turns from the training rolls. The prior's weight is CROSS-FITTED:
each held-out roll's weight is the one with the fewest errors on the OTHER
rolls' held-out predictions — a roll never picks its own weight.

CLI: uv run --group nn python auto_negadoctor/tests/orientation_nn_finetune.py
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))

import orientation_nn_dataset as ond          # noqa: E402
import orientation_nn_experiment as one       # noqa: E402

MEAN = one.MEAN
STD = one.STD


def shape_for(h, w, size):
    long_ = int(round(size * 1.5 / 32)) * 32
    return (long_, size) if w >= h else (size, long_)          # cv2 (w, h)


def prep(img, size, rng=None):
    """uint8 view -> normalized CHW float32 at its aspect shape; with `rng`:
    random crop + photometric jitter."""
    import cv2
    h, w = img.shape[:2]
    if rng is not None:
        sy, sx = rng.uniform(0.75, 1.0, 2)
        ch, cw = max(8, int(h * sy)), max(8, int(w * sx))
        y0, x0 = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
        img = img[y0:y0 + ch, x0:x0 + cw]
    x = cv2.resize(np.ascontiguousarray(img), shape_for(h, w, size),
                   interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    if rng is not None:
        if rng.random() < 0.2:
            x = np.repeat(x.mean(2, keepdims=True), 3, 2)
        x = np.clip((x - 0.5) * rng.uniform(0.8, 1.25) + 0.5
                    + rng.uniform(-0.08, 0.08), 0, 1)
    return ((x - MEAN) / STD).transpose(2, 0, 1)


def view(up, q, mirror):
    im = up[:, ::-1] if mirror else up
    return np.ascontiguousarray(np.rot90(im, -q))


def build_net(arch, train_from):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision.models as tvm
    if arch == "head":
        train_from = 8           # the whole backbone frozen

    class Finetune(nn.Module):
        def __init__(self):
            super().__init__()
            f = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1).features
            self.frozen, self.top = f[:train_from], f[train_from:]
            for p in self.frozen.parameters():
                p.requires_grad_(False)
            # --train-from 8 (the whole backbone frozen): a small trained head
            # on the last feature MAP instead (1x1 conv 768 -> 64, GELU)
            self.conv = (nn.Sequential(nn.Conv2d(768, 64, 1), nn.GELU())
                         if arch == "head" else None)
            dim = 64 * 4 if self.conv is not None else 768 * 4
            self.norm = nn.LayerNorm(dim)
            self.drop = nn.Dropout(0.3)
            self.head = nn.Linear(dim, 4)

        def forward(self, x):
            self.frozen.eval()
            with torch.no_grad():
                x = self.frozen(x)
            x = self.top(x)
            if self.conv is not None:
                x = self.conv(x)
            x = F.adaptive_avg_pool2d(x, 2).flatten(1)
            return self.head(self.drop(self.norm(x)))

    class Small(nn.Module):
        def __init__(self):
            super().__init__()
            chans = (3, 24, 48, 96, 160, 256)
            layers = []
            for a, b in zip(chans, chans[1:]):
                layers += [nn.Conv2d(a, b, 3, 2, 1), nn.BatchNorm2d(b), nn.GELU(),
                           nn.Conv2d(b, b, 3, 1, 1), nn.BatchNorm2d(b), nn.GELU()]
            self.body = nn.Sequential(*layers)
            self.drop = nn.Dropout(0.3)
            self.head = nn.Linear(256 * 4, 4)

        def forward(self, x):
            x = F.adaptive_avg_pool2d(self.body(x), 2).flatten(1)
            return self.head(self.drop(x))

    return Small() if arch == "small" else Finetune()


def _batches(items, ups, size, rng):
    """Two tensors per step (landscape / portrait views have different shapes)."""
    import torch
    groups = {}
    for i, q, m in items:
        v = view(ups[i], q, m)
        x = prep(v, size, rng)
        groups.setdefault(x.shape, ([], []))
        groups[x.shape][0].append(x)
        groups[x.shape][1].append((4 - q) % 4)
    return [(torch.from_numpy(np.stack(xs)), torch.tensor(ys))
            for xs, ys in groups.values()]


def train_fold(ups, tr, o, seed, log):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = build_net(o.arch, o.train_from).to(dev)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=o.lr, weight_decay=o.wd)
    items = [(i, q, m) for i in tr for q in range(4) for m in (0, 1)]
    steps = o.epochs * ((len(items) + o.batch - 1) // o.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, o.lr, total_steps=steps,
                                                pct_start=0.15)
    net.train()
    for ep in range(o.epochs):
        order = rng.permutation(len(items))
        tot, n = 0.0, 0
        for b in range(0, len(items), o.batch):
            batch = [items[k] for k in order[b:b + o.batch]]
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for x, y in _batches(batch, ups, o.size, rng):
                x, y = x.to(dev), y.to(dev)
                with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                    logits = net(x)
                loss = F.cross_entropy(logits.float(), y, reduction="sum",
                                       label_smoothing=0.05) / len(batch)
                loss.backward()
                loss_sum += float(loss.detach()) * len(batch)
            opt.step()
            sched.step()
            tot += loss_sum
            n += len(batch)
        if o.verbose:
            log(f"    epoch {ep + 1}/{o.epochs} loss {tot / n:.4f}")
    return net.eval()


def view_logp(net, ups, idx, size):
    """[len(idx), 2 mirrors, 4 views, 4 answers] log p (no augmentation)."""
    import torch
    dev = next(net.parameters()).device
    out = np.zeros((len(idx), 2, 4, 4))
    with torch.no_grad():
        for k, i in enumerate(idx):
            for m in (0, 1):
                for pair in ((0, 2), (1, 3)):
                    x = torch.from_numpy(np.stack([prep(view(ups[i], q, m), size)
                                                   for q in pair])).to(dev)
                    with torch.autocast(dev.type, dtype=torch.bfloat16,
                                        enabled=dev.type == "cuda"):
                        lp = torch.log_softmax(net(x).float(), 1).cpu().numpy()
                    for j, q in enumerate(pair):
                        out[k, m, q] = lp[j]
    return out


def export_logp(V, gt_q):
    """Experiment 1's TTA over the export's turns + its mirror's turns, from the
    per-view log p table V [frames, mirror, view, answer]."""
    res = []
    for P, g in zip(V, gt_q):
        qe = (4 - g) % 4
        lp = np.array([np.mean([P[0, (qe + r) % 4, (h - r) % 4] for r in range(4)]
                               + [P[1, (r - qe) % 4, (-h - r) % 4] for r in range(4)])
                       for h in range(4)])
        res.append(lp - np.logaddexp.reduce(lp))
    return np.array(res)


def run(o):
    data = ond.load_all(o.rolls, log=print)
    rolls = np.array([ds["roll"] for ds in data for _s in ds["stems"]])
    stems = [s for ds in data for s in ds["stems"]]
    ups = [im for ds in data for im in ds["upright"]]
    gt = np.array([one.quarter_of(t) for ds in data for t in ds["turns"]])
    n = len(gt)
    print(f"{n} frames on {len(data)} rolls; turned {int((gt != 0).sum())}; "
          f"never turning = {int((gt != 0).sum())} errors; arch {o.arch} "
          f"train_from {o.train_from} size {o.size} epochs {o.epochs} lr {o.lr}",
          flush=True)
    lp, pri, acc = np.zeros((n, 4)), np.zeros((n, 4)), {}
    t_all = time.perf_counter()
    held_list = sorted(set(rolls)) if not o.only else o.only
    for held in held_list:
        t0 = time.perf_counter()
        tr, te = np.where(rolls != held)[0], np.where(rolls == held)[0]
        net = train_fold(ups, tr, o, o.seed, print)
        V = view_logp(net, ups, te, o.size)
        acc[held] = float(np.mean([V[k, m, q].argmax() == (4 - q) % 4
                                   for k in range(len(te)) for m in (0, 1)
                                   for q in range(4)]))
        lp[te] = export_logp(V, gt[te])
        pri[te] = one.prior_logp(gt[tr])
        e = int((lp[te].argmax(1) != gt[te]).sum())
        print(f"  {held}: 4-way acc {acc[held]:.3f}, errors without prior {e} "
              f"[{time.perf_counter() - t0:.0f} s]", flush=True)
        del net
    done = [r for r in held_list]
    mask = np.isin(rolls, done)
    pred = np.zeros(n, int)
    ws = {}
    for held in done:
        te = np.where(rolls == held)[0]
        other = np.where(mask & (rolls != held))[0]
        w = one.pick_weight(lp[other], pri[other], gt[other])
        ws[held] = w
        pred[te] = (lp[te] + w * pri[te]).argmax(1)
    t = one.tally(pred[mask], gt[mask])
    print(f"\n== {o.arch}: 4-way acc {np.mean(list(acc.values())):.3f}; cross-fitted "
          f"prior weights {sorted(set(ws.values()))} -> ERRORS {t['errors']} of "
          f"{int(mask.sum())} (missed {t['missed']}, false turn {t['false_turn']}, "
          f"wrong way {t['wrong_way']}); baseline {int((gt[mask] != 0).sum())} "
          f"[{(time.perf_counter() - t_all) / 60:.1f} min]")
    for w in one.PRIOR_GRID:
        tw = one.tally((lp[mask] + w * pri[mask]).argmax(1), gt[mask])
        print(f"     fixed prior×{w:<4}: errors {tw['errors']:3d} (missed {tw['missed']}, "
              f"false turn {tw['false_turn']}, wrong way {tw['wrong_way']})")
    for i in np.where(mask & (pred != gt))[0]:
        p = np.exp(lp[i] + ws[rolls[i]] * pri[i])
        p /= p.sum()
        print(f"     {rolls[i]} {stems[i]}: gt {gt[i]} pred {pred[i]} "
              f"p={np.round(p, 2).tolist()}")
    if o.save:
        np.savez(o.save, lp=lp, pri=pri, gt=gt, rolls=rolls, stems=np.array(stems),
                 opts=json.dumps(vars(o)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rolls", nargs="*")
    ap.add_argument("--only", nargs="*", help="hold out only these rolls")
    ap.add_argument("--arch", default="convnext_tiny", choices=["convnext_tiny", "head", "small"])
    ap.add_argument("--train-from", type=int, default=6)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save")
    ap.add_argument("--verbose", action="store_true")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
