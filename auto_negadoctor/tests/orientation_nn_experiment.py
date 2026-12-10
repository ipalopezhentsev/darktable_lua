"""Orientation model — EXPERIMENT (2026-12-10): can a network find the turn that
shows a frame upright? Leave-one-roll-out over the orientation ground-truth rolls
(orientation_nn_dataset.py).

Samples: every upright picture — and its left-right MIRROR, also upright —
turned by q = 0..3 clockwise quarter turns; the answer = the quarter turns back,
(4 - q) % 4. Judged on the frames as EXPORTED (the approved turn), with:
  * TTA — the export's 4 quarter turns (+ those of its mirror) all vote, each
    view's answer shifted by its own turn (mean log p);
  * a PRIOR over the turns from the training rolls' ground truth (your portrait
    frames all need the same turn): the 4-way samples are uniform over the
    turns, real frames are not. Its weight is chosen by an INNER leave-one-roll-
    out on the training rolls only (nested), so the held-out number is honest.

Input modes (the export is 3:2; a turned view 2:3):
  stretch = squeezed to a square (the squeeze direction leaks the shot's shape);
  aspect  = short side S, long side 1.5 S (no squeeze, no padding);
  center  = the centre square.
Heads on FROZEN ImageNet backbone features (torchvision; cached weights):
  gap = global average pool of the last stage; gridN = an N x N average pool
  (keeps where things are: sky at the top).

CLI: uv run --group nn python auto_negadoctor/tests/orientation_nn_experiment.py
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))

import orientation_nn_dataset as ond   # noqa: E402

FEAT_DIR = ond.CACHE_DIR / "features"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
PRIOR_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)


def views(up):
    """The upright picture turned 0..3 clockwise quarter turns."""
    return [np.ascontiguousarray(np.rot90(up, -q)) for q in range(4)]


def _backbone(name):
    import torch
    import torchvision.models as tvm
    if name == "convnext_tiny":
        return tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1).features
    if name == "convnext_small":
        return tvm.convnext_small(weights=tvm.ConvNeXt_Small_Weights.IMAGENET1K_V1).features
    if name == "resnet50":
        m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)
        return torch.nn.Sequential(*list(m.children())[:-2])
    if name == "resnet18":
        m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
        return torch.nn.Sequential(*list(m.children())[:-2])
    if name == "mobilenet_v3_large":
        return tvm.mobilenet_v3_large(weights=tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V2).features
    if name == "efficientnet_b0":
        return tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1).features
    if name == "regnet_y_800mf":
        m = tvm.regnet_y_800mf(weights=tvm.RegNet_Y_800MF_Weights.IMAGENET1K_V2)
        return torch.nn.Sequential(m.stem, m.trunk_output)
    raise SystemExit(f"unknown backbone {name}")


def to_input(img, size, mode):
    """uint8 HxWx3 -> float CHW, ImageNet-normalized."""
    import cv2
    h, w = img.shape[:2]
    if mode == "stretch":
        dst = (size, size)
    elif mode == "aspect":
        long_ = int(round(size * 1.5 / 32)) * 32
        dst = (long_, size) if w >= h else (size, long_)
    elif mode == "center":
        s = min(h, w)
        y0, x0 = (h - s) // 2, (w - s) // 2
        img, dst = img[y0:y0 + s, x0:x0 + s], (size, size)
    else:
        raise SystemExit(f"unknown input mode {mode}")
    x = cv2.resize(img, dst, interpolation=cv2.INTER_AREA)
    x = (x.astype(np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)


def features(data, backbone, size, mode, grids, log=print):
    """{grid: [frames, 2 mirrors, 4 views, dim]} over every roll's frames (cached)."""
    import torch
    import torch.nn.functional as F
    keys = [f"{ds['roll']}:{s}" for ds in data for s in ds["stems"]]
    tag = f"{backbone}_{mode}{size}"
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    path = FEAT_DIR / f"{tag}.npz"
    if path.is_file():
        z = np.load(path)
        if list(z["keys"]) == keys and all(f"g{g}" in z for g in grids):
            return {g: z[f"g{g}"] for g in grids}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = _backbone(backbone).eval().to(dev)
    out = {g: [] for g in grids}
    t0 = time.perf_counter()
    ups = [im for ds in data for im in ds["upright"]]
    with torch.no_grad():
        for up in ups:
            fs = {g: [] for g in grids}
            for m in (up, np.ascontiguousarray(up[:, ::-1])):
                vs = views(m)
                # views 0/2 and 1/3 share a shape (aspect mode): batch by pairs
                for pair in ((0, 2), (1, 3)):
                    x = torch.from_numpy(np.stack([to_input(vs[q], size, mode)
                                                   for q in pair])).to(dev)
                    fm = net(x)
                    for g in grids:
                        fs[g].append((pair, F.adaptive_avg_pool2d(fm, g)
                                      .flatten(1).cpu().numpy()))
            for g in grids:
                arr = np.zeros((2, 4, fs[g][0][1].shape[1]), np.float32)
                for k, (pair, f) in enumerate(fs[g]):
                    for j, q in enumerate(pair):
                        arr[k // 2, q] = f[j]
                out[g].append(arr)
    res = {g: np.stack(v) for g, v in out.items()}
    np.savez(path, keys=np.array(keys), **{f"g{g}": v for g, v in res.items()})
    log(f"features {tag}: {len(ups)} frames x 8 views in "
        f"{time.perf_counter() - t0:.0f} s")
    return res


def quarter_of(code):
    from common import orientation as ori
    q = ori.quarter_turns(code)
    if q is None:
        raise ValueError(f"mirrored turn {code}")
    return q


def fit_head(X, y, C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
    clf.fit(X, y)
    return clf


ANSWER = np.array([(4 - q) % 4 for q in range(4)])   # view q needs this


def train_samples(F, idx, mirrors):
    X = F[idx][:, :mirrors].reshape(-1, F.shape[3])
    y = np.tile(ANSWER, len(idx) * mirrors)
    return X, y


def export_logp(clf, F, idx, gt_q, tta, mirrors):
    """log p(h) per frame's EXPORT (h = the clockwise quarters it needs). The
    export is view qe = (4 - gt) % 4 of the upright; its turn by r is view
    qe + r, needing h - r. Its mirror is view -qe of the mirrored upright,
    needing -h; turned by r: view r - qe, needing -h - r. Mean log p of the
    votes."""
    out = []
    for i, g in zip(idx, gt_q):
        qe = (4 - g) % 4
        rs = range(4) if tta else (0,)
        votes = []           # (mirror, view, function h -> answer that view needs)
        for r in rs:
            votes.append((0, (qe + r) % 4, lambda h, r=r: (h - r) % 4))
            if mirrors == 2 and tta:
                votes.append((1, (r - qe) % 4, lambda h, r=r: (-h - r) % 4))
        P = clf.predict_log_proba(np.stack([F[i, m, v] for m, v, _f in votes]))
        lp = np.array([np.mean([P[k, f(h)] for k, (_m, _v, f) in enumerate(votes)])
                       for h in range(4)])
        out.append(lp - np.logaddexp.reduce(lp))
    return np.array(out)


def prior_logp(gt_q, alpha=0.5):
    c = np.bincount(gt_q, minlength=4).astype(float) + alpha
    return np.log(c / c.sum())


def tally(pred, gt):
    pred, gt = np.asarray(pred), np.asarray(gt)
    return {"errors": int((pred != gt).sum()),
            "missed": int(((gt != 0) & (pred == 0)).sum()),
            "false_turn": int(((gt == 0) & (pred != 0)).sum()),
            "wrong_way": int(((gt != 0) & (pred != 0) & (pred != gt)).sum())}


def pick_weight(lp, pri, gt):
    """The prior weight with the fewest errors (ties: closest to 1 = Bayes)."""
    errs = [(int(((lp + w * pri).argmax(1) != gt).sum()), abs(w - 1.0), w)
            for w in PRIOR_GRID]
    return min(errs)[2]


def loro(F, rolls, gt, C, mirrors, tta):
    """Held-out export log p + per-fold prior log p + held-out 4-way accuracy."""
    n = len(gt)
    lp, pri, acc = np.zeros((n, 4)), np.zeros((n, 4)), []
    for held in sorted(set(rolls)):
        tr, te = np.where(rolls != held)[0], np.where(rolls == held)[0]
        clf = fit_head(*train_samples(F, tr, mirrors), C)
        Xt, yt = train_samples(F, te, 1)
        acc.append((clf.predict(Xt) == yt).mean())
        lp[te] = export_logp(clf, F, te, gt[te], tta, mirrors)
        pri[te] = prior_logp(gt[tr])
    return lp, pri, float(np.mean(acc))


def run(args):
    data = ond.load_all(args.rolls, log=print)
    rolls = np.array([ds["roll"] for ds in data for _s in ds["stems"]])
    stems = [s for ds in data for s in ds["stems"]]
    gt = np.array([quarter_of(t) for ds in data for t in ds["turns"]])
    print(f"{len(gt)} frames on {len(data)} rolls; turned {int((gt != 0).sum())} "
          f"(by quarters: {np.bincount(gt, minlength=4).tolist()}); "
          f"never turning = {int((gt != 0).sum())} errors", flush=True)
    for bb in args.backbones:
        for mode in args.modes:
            feats = features(data, bb, args.size, mode, tuple(args.grids))
            for g in args.grids:
                F = feats[g]
                for C in args.C:
                    for mirrors in args.mirrors:
                        t0 = time.perf_counter()
                        lp, pri, acc = loro(F, rolls, gt, C, mirrors, True)
                        # nested: each held-out roll's prior weight from an inner
                        # leave-one-roll-out over its training rolls
                        pred = np.zeros(len(gt), int)
                        w_of = np.ones(len(gt))
                        ws = []
                        for held in sorted(set(rolls)):
                            tr = np.where(rolls != held)[0]
                            te = np.where(rolls == held)[0]
                            if args.nested:
                                ilp, ipri, _a = loro(F[tr], rolls[tr], gt[tr], C,
                                                     mirrors, True)
                                w = pick_weight(ilp, ipri, gt[tr])
                            else:
                                w = 1.0
                            ws.append(w)
                            w_of[te] = w
                            pred[te] = (lp[te] + w * pri[te]).argmax(1)
                        t = tally(pred, gt)
                        name = "gap" if g == 1 else f"grid{g}"
                        print(f"\n== {bb} {mode}{args.size} {name} (dim {F.shape[3]}) "
                              f"C={C} mirrors={mirrors}: 4-way acc {acc:.3f}; "
                              f"{'nested' if args.nested else 'Bayes'} prior weights "
                              f"{sorted(set(ws))} -> ERRORS {t['errors']} (missed "
                              f"{t['missed']}, false turn {t['false_turn']}, wrong way "
                              f"{t['wrong_way']}) [{time.perf_counter() - t0:.0f} s]",
                              flush=True)
                        for w in args.prior_w:
                            tw = tally((lp + w * pri).argmax(1), gt)
                            print(f"     fixed prior×{w:<4}: errors {tw['errors']:3d} "
                                  f"(missed {tw['missed']}, false turn "
                                  f"{tw['false_turn']}, wrong way {tw['wrong_way']})")
                        if args.details:
                            for i in np.where(pred != gt)[0]:
                                p = np.exp(lp[i] + w_of[i] * pri[i])
                                p /= p.sum()
                                print(f"     {rolls[i]} {stems[i]}: gt {gt[i]} "
                                      f"pred {pred[i]} p={np.round(p, 2).tolist()}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rolls", nargs="*")
    ap.add_argument("--backbones", nargs="*", default=["convnext_tiny"])
    ap.add_argument("--modes", nargs="*", default=["aspect"])
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--grids", nargs="*", type=int, default=[2])
    ap.add_argument("--C", nargs="*", type=float, default=[0.1])
    ap.add_argument("--mirrors", nargs="*", type=int, default=[2])
    ap.add_argument("--prior-w", nargs="*", type=float, default=[0.0, 0.5, 1.0])
    ap.add_argument("--nested", type=int, default=1)
    ap.add_argument("--details", action="store_true")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
