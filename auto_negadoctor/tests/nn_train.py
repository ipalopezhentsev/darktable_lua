"""Train / cross-validate / evaluate the NN inversion model (specs/07_nn_inversion.md).

The engine behind the calibration kind `inversion_nn` (run_calibration.py wires it
into the shared runner as a TRAINER; the calibration manager queues it like any
other kind). Methods:

  train     train an ensemble on the selected rolls (minibatches of frames x
            sampled pixels, through the differentiable render, loss = picture-vs-
            picture histogram distance to the user's GT render). With
            `cross_validate`, first does LEAVE-ONE-ROLL-OUT: per held-out roll,
            fit everything (feature scaling, embedding PCA, the networks) on the
            OTHER rolls only and score the held-out roll against the analytical
            result on the same frames -> the ADOPT / DON'T verdict. The final model
            (trained on ALL rolls) is written when not cross-validating, or with
            `cv_final_fit`.
  evaluate  score a saved model (`model` = name / folder / session) — or, with no
            model, the analytical base itself — on the selected rolls.
  oracle    diagnostic: optimize each frame's corrections DIRECTLY against its own
            GT (no network) — the floor reachable inside the correction ranges.

Scoring always uses the SAME numpy metric and pixels as the `inversion` kind
(nega_model.histogram_distance_to at 14-bit bins over the user's hand-drawn crop;
clip = render_negadoctor >= 0.999 at the print-tune stride), so the numbers are
directly comparable with inversion sessions.

Generalization measures (small data — ~150 frames): zero-initialised bounded
corrections + a shrink penalty toward the analytical value, label-consistent
augmentation (random sub-crop feature views, fresh pixel samples every step,
flipped / cropped / exposure-jittered thumbnails), AdamW weight decay, dropout,
LayerNorm, warmup + cosine LR, EMA weight averaging, and an ensemble whose
disagreement shrinks the correction back toward the analytical value.

CLI (stand-alone; normally run through run_calibration.py --config <inversion_nn>):
  uv run python auto_negadoctor/tests/nn_train.py --method train --cv [--rolls ...]
"""

import argparse
import copy
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR.parent.parent))   # repo root -> common
sys.path.insert(0, str(TESTS_DIR.parent))
sys.path.insert(0, str(TESTS_DIR))

import auto_negadoctor as an          # noqa: E402
import nega_model as nm               # noqa: E402
import nega_torch as nt               # noqa: E402
import nn_dataset                     # noqa: E402
import nn_model                       # noqa: E402
import nn_spec                        # noqa: E402
import run_quality_tests as rqt       # noqa: E402
from common.calibration import runner  # noqa: E402

BIG_PENALTY = runner.BIG_PENALTY

# Every training knob + loss option lives (torch-free) in nn_spec.py so the
# calibration manager can show them without torch installed.
DEFAULTS = nn_spec.TRAIN_DEFAULTS
TOLERANCE_DEFAULTS = dict(
    nn_spec.TOLERANCE_DEFAULTS,
    clip_max_frac=rqt.CLIP_MAX_FRAC,                       # hard per-frame budget
    clip_budget=an.DEFAULT_TUNING.PRINT_CLIP_BUDGET)       # soft hinge in training


def resolve_opts(fit):
    o = dict(DEFAULTS)
    o.update({k: v for k, v in fit.items() if k in DEFAULTS and v is not None})
    tol = dict(TOLERANCE_DEFAULTS)
    tol.update({k: v for k, v in (fit.get("tolerances") or {}).items()
                if v is not None})
    o["tolerances"] = tol
    o["hidden"] = tuple(int(h) for h in str(o["hidden"]).replace(" ", "").split(",")
                        if h)
    # "none" = NO inputs: with hidden "" the model is a single learned GLOBAL
    # correction (the head bias) — the NN analogue of re-calibrating constants,
    # i.e. the baseline that tells how much of a gain is per-frame at all
    o["features"] = tuple(g for g in str(o["features"]).replace(" ", "").split(",")
                          if g and g != "none")
    bad = set(o["features"]) - set(nn_model.FEATURE_GROUPS)
    if bad:
        raise ValueError(f"unknown feature groups {sorted(bad)} "
                         f"(known: {', '.join(nn_model.FEATURE_GROUPS)})")
    # evaluate a model with no explicit base -> on the model's OWN frozen copy of
    # the base preset it was trained on (the result it actually corrects)
    if not o["base_preset"] and fit.get("method") == "evaluate" and o["model"]:
        o["base_preset"] = nn_spec.base_source(o["model"])
    o["base_preset"] = o["base_preset"] or an.DEFAULT_PRESET
    if o["device"] == "auto":
        o["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    return o


def _loss_weights(tol):
    return {"total": tol["w_total"], "luma": tol["w_luma"], "color": tol["w_color"],
            "hi999": tol["w_hi999"], "pixel": tol["w_pixel"], "clip": tol["w_clip"],
            "clip_budget": tol["clip_budget"]}


# ---------------------------------------------------------------------------
# Data: every roll's cached dataset, concatenated, + its GPU tensors
# ---------------------------------------------------------------------------

def _feature_columns(groups):
    """Column slices of the FULL feature vector (all FEATURE_GROUPS, as cached)
    that belong to the requested groups."""
    sizes = _group_sizes()
    cols, start = [], 0
    for g in nn_model.FEATURE_GROUPS:
        if g in groups:
            cols.extend(range(start, start + sizes[g]))
        start += sizes[g]
    return np.array(cols, np.int64)


def _group_sizes():
    """Width of each feature group (probe on a tiny synthetic frame)."""
    lin = np.full((40, 60, 3), 0.2) * np.linspace(0.5, 1.0, 60)[None, :, None]
    p = {"Dmin": [0.8, 0.33, 0.17], "wb_low": [1, 1, 1], "wb_high": [1, 1, 1],
         "D_max": 2.0, "offset": 0.0, "black": 0.1, "gamma": 5.0, "soft_clip": 0.75,
         "exposure": 1.0}
    ctx = np.zeros(3 * len(nn_model.DENS_SUMMARY_PCTS))
    return {g: len(nn_model.frame_features(lin, (0, 0, 0, 0), p, {}, ctx, (g,)))
            for g in nn_model.FEATURE_GROUPS}


class Data:
    def __init__(self, datasets, device, groups):
        self.device = torch.device(device)
        self.rolls, self.stems, self.base, self.gt = [], [], [], []
        feats, thumbs, eval_rows, clip_rows = [], [], [], []
        cols = _feature_columns(groups)
        for ds in datasets:
            n = len(ds["stems"])
            self.rolls += [ds["roll"]] * n
            self.stems += list(ds["stems"])
            self.base += list(ds["base"])
            self.gt += list(ds["gt"])
            feats.append(ds["feats"][:, :, cols])
            thumbs.append(ds["thumbs"])
            for i in range(n):
                eval_rows.append(ds["eval_rows"][ds["eval_off"][i]:ds["eval_off"][i + 1]])
                clip_rows.append(ds["clip_rows"][ds["clip_off"][i]:ds["clip_off"][i + 1]])
        self.n = len(self.stems)
        self.feats = np.concatenate(feats).astype(np.float64)        # (n, V, F)
        self.thumbs = np.concatenate(thumbs)                          # (n, T, S, S, 3)
        self.eval_rows, self.clip_rows = eval_rows, clip_rows
        counts = np.array([len(r) for r in eval_rows], np.int64)
        off = np.concatenate([[0], np.cumsum(counts)])
        self.rows_t = torch.from_numpy(np.concatenate(eval_rows)).to(self.device)
        self.starts_t = torch.from_numpy(off[:-1]).to(self.device)
        self.counts_t = torch.from_numpy(counts).to(self.device)
        self.base_P = nt.params_to_tensors(self.base, device=self.device)
        self.gt_P = nt.params_to_tensors(self.gt, device=self.device)
        self._gt_stats = {}
        self.roll_ids = list(dict.fromkeys(self.rolls))

    def idx_of(self, roll_ids):
        want = set(roll_ids)
        return [i for i, r in enumerate(self.rolls) if r in want]

    def sample_pixels(self, idx_t, n_pix, gen):
        u = torch.rand((len(idx_t), n_pix), device=self.device, generator=gen)
        pick = self.starts_t[idx_t, None] + (u * self.counts_t[idx_t, None]).long()
        return self.rows_t[pick]                                       # (B, N, 3)

    def gt_stats(self, i):
        st = self._gt_stats.get(i)
        if st is None:
            gt_f = nm.working_to_srgb(nm.render_negadoctor(
                self.eval_rows[i].astype(np.float64), self.gt[i]))
            st = nm.histogram_b_stats(gt_f, rqt.HIST_BINS)
            self._gt_stats[i] = st
        return st


def gather(P, idx_t):
    return {k: v[idx_t] for k, v in P.items()}


# ---------------------------------------------------------------------------
# Scoring (the official numpy metric — identical to the inversion kind)
# ---------------------------------------------------------------------------

def score_frames(data, idx, params_list, clip_budget):
    """Per-frame picture-match records for frames `idx` rendered with
    `params_list` (aligned) — total/luma/color/hi999 + hard clip fraction."""
    def one(k):
        i, p = idx[k], params_list[k]
        prod = nm.working_to_srgb(nm.render_negadoctor(
            data.eval_rows[i].astype(np.float64), p))
        d = nm.histogram_distance_to(prod, data.gt_stats(i))
        out = nm.render_negadoctor(data.clip_rows[i].astype(np.float64), p)
        clip = float(np.mean((out >= rqt.CLIP_OUT_THR).any(axis=1)))
        return {"roll": data.rolls[i], "stem": data.stems[i],
                "total": d["total"], "luma": d["luma"], "color": d["color"],
                "hi999": abs(d["hi999"]), "clip": clip,
                "over_clip": clip > clip_budget}
    with ThreadPoolExecutor(max_workers=an._proc_workers(len(idx)),
                            thread_name_prefix=nm._POOL_PREFIX) as ex:
        return list(ex.map(one, range(len(idx))))


def objective(records, clip_budget):
    tot = [r["total"] for r in records]
    n_clip = sum(1 for r in records if r["clip"] > clip_budget)
    return (runner._median(tot) if tot else BIG_PENALTY) + BIG_PENALTY * n_clip


# ---------------------------------------------------------------------------
# Inputs: feature standardization + optional embedding PCA (fit on TRAIN only)
# ---------------------------------------------------------------------------

def embeddings(data, backbone, device, log):
    log(f"[nn] embedding {data.n} frames x {data.thumbs.shape[1]} views with "
        f"{backbone} on {device}…")
    bb = nn_model.Backbone(backbone, device)
    flat = data.thumbs.reshape(-1, *data.thumbs.shape[2:])
    e = bb.embed(list(flat))
    del bb
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return e.reshape(data.n, data.thumbs.shape[1], -1).astype(np.float64)


def fit_inputs(data, train_idx, E, k):
    """Standardizer (+ PCA of the embedding) fitted on the TRAIN frames' views."""
    Xv = data.feats[train_idx]
    X = Xv.reshape(Xv.shape[0] * Xv.shape[1], Xv.shape[2])   # (also when F == 0)
    mean, std = X.mean(0), X.std(0)
    std = np.where(std < 1e-8, 1.0, std)
    pca = None
    if E is not None:
        Et = E[train_idx].reshape(-1, E.shape[-1])
        mu = Et.mean(0)
        _u, sv, vt = np.linalg.svd(Et - mu, full_matrices=False)
        k = min(k, vt.shape[0])
        scale = sv[:k] / math.sqrt(max(1, len(Et) - 1))
        pca = {"mean": mu, "comp": vt[:k], "scale": np.where(scale < 1e-8, 1.0, scale)}
    return mean, std, pca


def _inputs_all_views(data, mean, std, E, pca):
    X = np.clip((data.feats - mean) / std, -5, 5)                   # (n, V, F)
    Z = None
    if pca is not None:
        Z = np.clip(((E - pca["mean"]) @ pca["comp"].T) / pca["scale"], -5, 5)
    return X, Z


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _lr_lambda(total, warmup_frac):
    warm = max(1, int(total * warmup_frac))

    def f(step):
        if step < warm:
            return (step + 1) / warm
        t = (step - warm) / max(1, total - warm)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * t))
    return f


def train_member(data, train_idx, X, Z, spec, o, seed, log, heldout_idx=None,
                 tag=""):
    dev = data.device
    torch.manual_seed(seed)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_in = X.shape[-1] + (Z.shape[-1] if Z is not None else 0)
    net = nn_model.NegaNet(n_in, nn_model.n_outputs(spec), o["hidden"],
                           o["dropout"], o["in_dropout"]).to(dev)
    ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    # GLOBAL vs PER-FRAME split (2026-11-29, after leave-one-roll-out showed the
    # per-frame net overfitting while a single global correction generalized):
    # the head BIAS is the global correction shared by every frame — free (no
    # weight decay); everything else produces the per-frame DEVIATION, which is
    # weight-decayed AND penalized directly (`shrink`), so a frame-specific
    # departure must pay for itself on the training rolls.
    bias = [net.head.bias]
    rest = [p for n_, p in net.named_parameters() if n_ != "head.bias"]
    opt = torch.optim.AdamW([{"params": rest, "weight_decay": o["weight_decay"]},
                             {"params": bias, "weight_decay": 0.0}], lr=o["lr"])
    B = min(o["batch_frames"], len(train_idx))
    spe = math.ceil(len(train_idx) / B)
    total = o["epochs"] * spe
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(total,
                                                              o["warmup_frac"]))
    Xt = torch.as_tensor(X, dtype=torch.float32, device=dev)
    Zt = torch.as_tensor(Z, dtype=torch.float32, device=dev) if Z is not None else None
    V, T = X.shape[1], (Z.shape[1] if Z is not None else 1)
    w = _loss_weights(o["tolerances"])
    curve = []
    if heldout_idx:      # epoch 0 = the analytical start (zero-init head)
        h0 = _quick_total(data, ema, heldout_idx, X, Z, spec)
        curve.append({"epoch": 0, "heldout_total": round(h0, 6)})
        log(f"[nn]{tag} epoch 0: held-out W1 {h0:.5f} (analytical start)")
    for ep in range(o["epochs"]):
        net.train()
        perm = rng.permutation(train_idx)
        # accumulate ON the device: a float() per step would force a GPU sync
        # every step (the GPU then idles waiting for Python)
        ep_loss = torch.zeros((), device=dev)
        ep_tot = torch.zeros((), device=dev)
        for b0 in range(0, len(perm), B):
            bi = perm[b0:b0 + B]
            idx_t = torch.as_tensor(bi, device=dev)
            v = torch.randint(0, V, (len(bi),), device=dev, generator=gen)
            x = Xt[idx_t, v]
            if Zt is not None:
                u = torch.randint(0, T, (len(bi),), device=dev, generator=gen)
                x = torch.cat([x, Zt[idx_t, u]], dim=1)
            lin = data.sample_pixels(idx_t, o["pixels_per_frame"], gen)
            with torch.no_grad():
                gts = nt.gt_side(nt.render_srgb(lin, gather(data.gt_P, idx_t))[1])
            deviation = net.head(net.body(x)) - net.head.bias   # per-frame part
            s = torch.tanh(deviation + net.head.bias)
            P = nn_model.apply_corrections(gather(data.base_P, idx_t), s, spec)
            work, srgb = nt.render_srgb(lin, P)
            terms = nt.picture_loss(srgb, gts, work, w)
            loss = (terms["loss"].mean()
                    + o["shrink"] * (deviation * deviation).mean())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for pe, pn in zip(ema.parameters(), net.parameters()):
                    pe.mul_(o["ema"]).add_(pn.detach(), alpha=1.0 - o["ema"])
                for be, bn in zip(ema.buffers(), net.buffers()):
                    be.copy_(bn)
            ep_loss += loss.detach() * len(bi)
            ep_tot += terms["total"].detach().sum()
        ep_loss = float(ep_loss) / len(perm)
        ep_tot = float(ep_tot) / len(perm)
        rec = {"epoch": ep + 1, "loss": round(ep_loss, 6), "train_total": round(ep_tot, 6)}
        if (ep + 1) % o["eval_every"] == 0 or ep + 1 == o["epochs"]:
            if heldout_idx:
                rec["heldout_total"] = round(_quick_total(data, ema, heldout_idx, X, Z,
                                                          spec), 6)
            log(f"[nn]{tag} epoch {ep + 1}/{o['epochs']}: loss {ep_loss:.5f}  "
                f"train W1 {ep_tot:.5f}"
                + (f"  held-out W1 {rec['heldout_total']:.5f} (diagnostic only)"
                   if "heldout_total" in rec else ""))
        curve.append(rec)
    return ema.eval(), curve


@torch.no_grad()
def _quick_total(data, net, idx, X, Z, spec, n_pix=65536):
    """Held-out W1 on a fixed pixel sample (training-curve DIAGNOSTIC only — never
    used to choose anything; the official score is score_frames)."""
    dev = data.device
    gen = torch.Generator(device=dev)
    gen.manual_seed(12345)
    idx_t = torch.as_tensor(idx, device=dev)
    x = torch.as_tensor(X[idx, 0], dtype=torch.float32, device=dev)
    if Z is not None:
        x = torch.cat([x, torch.as_tensor(Z[idx, 0], dtype=torch.float32,
                                          device=dev)], dim=1)
    lin = data.sample_pixels(idx_t, n_pix, gen)
    gts = nt.gt_side(nt.render_srgb(lin, gather(data.gt_P, idx_t))[1])
    P = nn_model.apply_corrections(gather(data.base_P, idx_t), torch.tanh(net(x)),
                                   spec, leak=0.0)
    return float(nt.picture_loss(nt.render_srgb(lin, P, 0.0)[1], gts)["total"].mean())


def build_model(data, train_idx, E, spec, o, log, heldout_idx=None, tag=""):
    """Fit inputs on train_idx, train the ensemble, return an NNModel."""
    mean, std, pca = fit_inputs(data, train_idx, E, o["embed_dims"])
    X, Z = _inputs_all_views(data, mean, std, E, pca)
    members, curves = [], []
    for m in range(o["ensemble"]):
        t0 = time.perf_counter()
        net, curve = train_member(data, train_idx, X, Z, spec, o,
                                  o["seed"] * 1000 + m, log, heldout_idx,
                                  f"{tag} member {m + 1}/{o['ensemble']}")
        members.append(net.cpu())
        curves.append(curve)
        log(f"[nn]{tag} member {m + 1}/{o['ensemble']} trained in "
            f"{time.perf_counter() - t0:.1f}s")
    meta = {
        "spec": [list(s) for s in spec], "feature_groups": list(o["features"]),
        "n_in": int(X.shape[-1] + (Z.shape[-1] if Z is not None else 0)),
        "n_out": nn_model.n_outputs(spec), "hidden": list(o["hidden"]),
        "dropout": o["dropout"], "in_dropout": o["in_dropout"],
        "agree_kappa": o["agree_kappa"], "base_preset": o["base_preset"],
        "embedding": ({"backbone": o["embedding"], "dims": int(Z.shape[-1])}
                      if Z is not None else None),
    }
    model = nn_model.NNModel(meta, members, mean, std, pca)
    return model.to(data.device), curves


def predict_params(model, data, idx, X0, Z0):
    """Corrected params for frames idx, from their ORIGINAL feature view."""
    x = X0[idx] if Z0 is None else np.concatenate([X0[idx], Z0[idx]], axis=1)
    s = model.predict_s(x)
    return model.correct([data.base[i] for i in idx], s), s.cpu().numpy()


def model_inputs(model, data, E):
    """(X0, Z0) original-view inputs for every frame under a model's scaling."""
    X0 = np.clip((data.feats[:, 0] - model.feat_mean) / model.feat_std, -5, 5)
    Z0 = None
    if model.pca is not None:
        Z0 = np.clip(((E[:, 0] - model.pca["mean"]) @ model.pca["comp"].T)
                     / model.pca["scale"], -5, 5)
    return X0, Z0


# ---------------------------------------------------------------------------
# Oracle (per-frame direct optimization of the corrections — no network)
# ---------------------------------------------------------------------------

def run_oracle(data, idx, spec, o, log):
    dev = data.device
    idx_t = torch.as_tensor(idx, device=dev)
    raw = torch.zeros((len(idx), nn_model.n_outputs(spec)), device=dev,
                      requires_grad=True)
    opt = torch.optim.Adam([raw], lr=0.05)
    gen = torch.Generator(device=dev)
    gen.manual_seed(o["seed"])
    w = _loss_weights(o["tolerances"])
    for step in range(o["oracle_steps"]):
        lin = data.sample_pixels(idx_t, o["pixels_per_frame"], gen)
        with torch.no_grad():
            gts = nt.gt_side(nt.render_srgb(lin, gather(data.gt_P, idx_t))[1])
        P = nn_model.apply_corrections(gather(data.base_P, idx_t), torch.tanh(raw),
                                       spec)
        work, srgb = nt.render_srgb(lin, P)
        loss = nt.picture_loss(srgb, gts, work, w)["loss"].mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % 100 == 0:
            log(f"[nn] oracle step {step + 1}/{o['oracle_steps']}: loss {float(loss):.5f}")
    with torch.no_grad():
        P = nn_model.apply_corrections(gather(data.base_P, idx_t), torch.tanh(raw),
                                       spec, leak=0.0)
    out = []
    for k, i in enumerate(idx):
        p = dict(data.base[i])
        p.update(nt.tensors_to_params(P, k))
        out.append(p)
    return out, torch.tanh(raw).detach().cpu().numpy()


# ---------------------------------------------------------------------------
# The trainer entry point (called by the shared runner for kind inversion_nn)
# ---------------------------------------------------------------------------

def _merge(base_recs, nn_recs):
    out = []
    for b, n in zip(base_recs, nn_recs):
        r = dict(n)
        r["base_total"] = b["total"]
        r["base_clip"] = b["clip"]
        r["delta"] = n["total"] - b["total"]
        out.append(r)
    return out


def _summ(recs):
    return {"n": len(recs),
            "median_total": runner._median([r["total"] for r in recs]),
            "median_base_total": runner._median([r["base_total"] for r in recs]),
            "median_delta": runner._median([r["delta"] for r in recs]),
            "frames_improved": sum(1 for r in recs if r["delta"] < 0),
            "over_clip": sum(1 for r in recs if r["over_clip"])}


def _correction_stats(spec, S):
    """Mean |correction| per param in its own units (from s in [-1, 1])."""
    out, col = {}, 0
    for name, kind, lo, hi in spec:
        width = 3 if kind == "wbchroma" else 1
        sv = S[:, col:col + width]
        col += width
        d = np.where(sv >= 0, sv * hi, sv * (-lo))
        out[name] = {"mean_abs": float(np.abs(d).mean()),
                     "max_abs": float(np.abs(d).max()) if d.size else 0.0}
    return out


def train(rolls, config, session_dir=None, log=print):
    """Run one inversion_nn session. Returns the runner's results dict (+ a
    `report_md` body); writes the model to session_dir/model when one is trained."""
    fit = config.get("fit") or {}
    method = fit.get("method", "train")
    cv = bool(fit.get("cross_validate"))
    o = resolve_opts(fit)
    spec = nn_model.param_spec(fit.get("params", "all"))
    clip_budget = float(o["tolerances"]["clip_max_frac"])
    t_prep = time.perf_counter()
    prep_by_roll = {}
    datasets = []
    for r in rolls:
        t0 = time.perf_counter()
        datasets.append(nn_dataset.load_roll(r, o["base_preset"], log))
        prep_by_roll[r["id"]] = round(time.perf_counter() - t0, 2)
    data = Data(datasets, o["device"], o["features"])
    log(f"[nn] {data.n} GT frames over {len(data.roll_ids)} roll(s); "
        f"{data.feats.shape[-1]} features x {data.feats.shape[1]} views; "
        f"{len(data.rows_t)} scoring pixels on {o['device']}; "
        f"corrects: {', '.join(s[0] for s in spec)}")
    E = embeddings(data, o["embedding"], o["device"], log) if o["embedding"] else None
    prep_s = round(time.perf_counter() - t_prep, 2)

    all_idx = list(range(data.n))
    base_recs = score_frames(data, all_idx, [data.base[i] for i in all_idx],
                             clip_budget)
    obj_init = objective(base_recs, clip_budget)
    md = [f"## NN inversion — {method}{' + leave-one-roll-out CV' if cv else ''}\n",
          f"- base preset: `{o['base_preset']}` (analytical result the corrections "
          "start from)",
          f"- corrected params: {', '.join(f'{n} [{lo:g}, {hi:g}]' for n, _k, lo, hi in spec)}",
          f"- features: {', '.join(o['features'])} ({data.feats.shape[-1]} dims, "
          f"{data.feats.shape[1]} views)"
          + (f"; embedding {o['embedding']} -> PCA {o['embed_dims']}"
             if o["embedding"] else "; no image embedding"),
          f"- network: hidden {list(o['hidden'])}, dropout {o['dropout']}/"
          f"{o['in_dropout']}, ensemble {o['ensemble']} (agree_kappa "
          f"{o['agree_kappa']}), shrink {o['shrink']}",
          f"- training: {o['epochs']} epochs, {o['batch_frames']} frames x "
          f"{o['pixels_per_frame']} px per batch, AdamW lr {o['lr']} wd "
          f"{o['weight_decay']}, EMA {o['ema']}, device {o['device']}",
          f"- loss weights: {json.dumps(_loss_weights(o['tolerances']))}",
          f"- scoring: inversion-kind metric (14-bit histogram EMD over the user's "
          f"crop), clip budget {clip_budget:g}", ""]
    trace = {"method": f"nn_{method}", "trials": 0, "improvements": []}
    model, recs, verdict, extra = None, None, None, {}

    if method == "evaluate":
        if o["model"]:
            model = nn_model.NNModel.load(o["model"], o["device"])
            if (nn_spec.preset_digest(o["base_preset"])
                    != nn_spec.preset_digest(nn_spec.base_source(model.path))):
                log(f"[nn] WARNING: evaluating on base {o['base_preset']!r}, whose "
                    f"values differ from the base the model was trained on "
                    f"({model.base_preset!r} as of training)")
            if model.pca is not None and E is None:
                E = embeddings(data, model.embedding["backbone"], o["device"], log)
            X0, Z0 = model_inputs(model, data, E)
            params, S = predict_params(model, data, all_idx, X0, Z0)
            recs = _merge(base_recs, score_frames(data, all_idx, params, clip_budget))
            extra["corrections"] = _correction_stats(model.spec, S)
            md.append(f"Evaluated model `{model.path}` (in-sample if these rolls "
                      "were in its training set).\n")
        else:
            recs = _merge(base_recs, base_recs)
            md.append("No model given — evaluated the ANALYTICAL base alone.\n")
    elif method == "oracle":
        params, S = run_oracle(data, all_idx, spec, o, log)
        recs = _merge(base_recs, score_frames(data, all_idx, params, clip_budget))
        extra["corrections"] = _correction_stats(spec, S)
        md.append("ORACLE: each frame's corrections optimized directly against "
                  "its OWN GT (no network, no generalization) — the floor "
                  "reachable inside the correction ranges. Not a model.\n")
    elif method == "train":
        n_tr = 0
        if cv:
            if len(data.roll_ids) < 2:
                raise ValueError("cross-validation needs >= 2 rolls")
            oof = [None] * data.n
            folds = []
            for k, held in enumerate(data.roll_ids, 1):
                tr = [i for i in all_idx if data.rolls[i] != held]
                te = [i for i in all_idx if data.rolls[i] == held]
                log(f"[nn] fold {k}/{len(data.roll_ids)}: hold out {held} "
                    f"({len(te)} frames), train on {len(tr)}")
                m, _c = build_model(data, tr, E, spec, o, log, te,
                                    f" fold {k}")
                X0, Z0 = model_inputs(m, data, E)
                params, _S = predict_params(m, data, te, X0, Z0)
                fr = _merge([base_recs[i] for i in te],
                            score_frames(data, te, params, clip_budget))
                for i, r in zip(te, fr):
                    oof[i] = r
                s = _summ(fr)
                s["base_over_clip"] = sum(1 for r in fr if r["base_clip"] > clip_budget)
                s["roll"] = held
                folds.append(s)
                n_tr += o["ensemble"] * o["epochs"]
                log(f"[nn] fold {k}: held-out median EMD {s['median_base_total']:.4f}"
                    f" (analytical) -> {s['median_total']:.4f} (NN); improved "
                    f"{s['frames_improved']}/{s['n']} frames")
            recs = oof
            wins = sum(1 for f in folds if f["median_total"] < f["median_base_total"])
            new_clip = sum(max(0, f["over_clip"] - f["base_over_clip"]) for f in folds)
            need = math.ceil(0.75 * len(folds))
            adopt = wins >= need and new_clip == 0
            verdict = {"adopt": adopt, "wins": wins, "folds": len(folds),
                       "needed": need, "new_clip_frames": new_clip,
                       "mean_holdout_delta": float(np.mean(
                           [f["median_total"] - f["median_base_total"] for f in folds]))}
            extra["folds"] = folds
            md.append("### Leave-one-roll-out (each roll scored by a model that "
                      "never saw it)\n")
            md.append("| held-out roll | frames | analytical median EMD | NN median EMD "
                      "| Δ | frames improved | over clip (NN / analytical) |")
            md.append("|---|---|---|---|---|---|---|")
            for f in folds:
                md.append(f"| {f['roll']} | {f['n']} | {f['median_base_total']:.4f} | "
                          f"{f['median_total']:.4f} | "
                          f"{f['median_total'] - f['median_base_total']:+.4f} | "
                          f"{f['frames_improved']}/{f['n']} | {f['over_clip']} / "
                          f"{f['base_over_clip']} |")
            md.append("")
            md.append(f"**Verdict: {'ADOPT' if adopt else 'DO NOT ADOPT'}** — NN "
                      f"better on {wins}/{len(folds)} held-out rolls (needs "
                      f"{need}), {new_clip} new frame(s) over the clip budget "
                      f"(needs 0). Mean held-out Δ "
                      f"{verdict['mean_holdout_delta']:+.4f}.\n")
        if not cv or fit.get("cv_final_fit"):
            log(f"[nn] final model: training on ALL {data.n} frames")
            model, curves = build_model(data, all_idx, E, spec, o, log, None,
                                        " final")
            n_tr += o["ensemble"] * o["epochs"]
            extra["final_curves_last"] = [c[-1] for c in curves]
            X0, Z0 = model_inputs(model, data, E)
            params, S = predict_params(model, data, all_idx, X0, Z0)
            extra["corrections"] = _correction_stats(spec, S)
            if not cv:
                recs = _merge(base_recs, score_frames(data, all_idx, params,
                                                      clip_budget))
                md.append("Scores below are IN-SAMPLE (the model trained on these "
                          "frames) — run with cross-validation for the honest "
                          "unseen-roll estimate.\n")
        trace["trials"] = n_tr
    else:
        raise ValueError(f"unknown inversion_nn method {method!r} "
                         "(train / evaluate / oracle)")

    if extra.get("corrections"):
        md.append("### Mean |correction| applied (param units)\n")
        md.append("| param | mean | max |")
        md.append("|---|---|---|")
        for n, c in extra["corrections"].items():
            md.append(f"| {n} | {c['mean_abs']:.4f} | {c['max_abs']:.4f} |")
        md.append("")

    if model is not None and session_dir is not None:
        model.meta.update({
            "trained_on_rolls": data.roll_ids,
            "n_frames": data.n, "git_commit": config.get("git_commit"),
            "created": config.get("created"), "verdict": verdict,
            "train_options": {k: (list(v) if isinstance(v, tuple) else v)
                              for k, v in o.items()},
        })
        model.save(Path(session_dir) / "model")
        # FROZEN copy of the base preset: the model runs on exactly the values it
        # was trained against, whatever later happens to the parent preset
        (Path(session_dir) / "model" / nn_spec.BASE_SNAPSHOT).write_bytes(
            nn_spec.preset_file(o["base_preset"]).read_bytes())
        # (session_dir is the runner's STAGING folder — never print its path)
        md.append("### Model\n\nWritten to this session's `model/` folder. To USE "
                  "it: copy that folder to `auto_negadoctor/presets/<name>/` — it "
                  "then appears in the debug UI's preset dropdown as `nn: <name>` "
                  "(and `presets/active.txt` can make it darktable's default).\n")

    obj_final = objective(recs, clip_budget)
    agg = {
        "median_total": runner._median([r["total"] for r in recs]),
        "median_base_total": runner._median([r["base_total"] for r in recs]),
        "median_delta": runner._median([r["delta"] for r in recs]),
        "frames_improved": sum(1 for r in recs if r["delta"] < 0),
        "median_luma": runner._median([r["luma"] for r in recs]),
        "median_color": runner._median([r["color"] for r in recs]),
        "median_hi999": runner._median([r["hi999"] for r in recs]),
        "max_clip": max((r["clip"] for r in recs), default=0.0),
        "frames_over_clip_budget": sum(1 for r in recs if r["over_clip"]),
        "clip_budget": clip_budget,
        "n_frames": len(recs),
        "scored": ("out-of-fold (held-out)" if (method == "train" and cv)
                   else "in-sample" if method == "train" else method),
    }
    if verdict:
        agg["verdict"] = "ADOPT" if verdict["adopt"] else "DO NOT ADOPT"
    per_roll = runner.per_roll_summary(recs, "total")
    for rid, s in per_roll.items():
        rr = [r for r in recs if r["roll"] == rid]
        s["median_base_total"] = runner._median([r["base_total"] for r in rr])
        s["frames_improved"] = sum(1 for r in rr if r["delta"] < 0)
    if method == "train":
        desc = (f"train{'+cv' if cv else ''}(epochs={o['epochs']}, "
                f"ensemble={o['ensemble']}, hidden={','.join(map(str, o['hidden']))}, "
                f"emb={o['embedding'] or 'off'}, base={o['base_preset']})")
    elif method == "evaluate":
        desc = f"evaluate({o['model'] or 'analytical'}, base={o['base_preset']})"
    else:
        desc = f"oracle(steps={o['oracle_steps']}, base={o['base_preset']})"
    return {
        "method_desc": desc,
        "prep_seconds": prep_s, "prep_seconds_by_roll": prep_by_roll,
        "trial_count": trace["trials"], "objective_initial": obj_init,
        "objective_final": obj_final, "trace": trace, "aggregate": agg,
        "per_roll": per_roll, "per_frame": recs, "verdict": verdict,
        "nn": extra, "report_md": "\n".join(md),
    }


def main():
    ap = argparse.ArgumentParser(description="NN inversion trainer (stand-alone)")
    ap.add_argument("--method", default="train", choices=["train", "evaluate", "oracle"])
    ap.add_argument("--cv", action="store_true", help="leave-one-roll-out")
    ap.add_argument("--rolls", nargs="+")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override any training option, e.g. epochs=200")
    args = ap.parse_args()
    rolls = rqt.discover_rolls(gt="look")
    if args.rolls:
        rolls = [r for r in rolls if r["id"] in set(args.rolls)]
    fit = {"method": args.method, "cross_validate": args.cv}
    for kv in args.set:
        k, v = kv.split("=", 1)
        try:
            fit[k] = json.loads(v)
        except json.JSONDecodeError:
            fit[k] = v
    res = train(rolls, {"fit": fit})
    # the report uses Δ/≥ etc.; a piped Windows console is cp1252
    sys.stdout.reconfigure(errors="replace")
    print(res["report_md"])
    print(json.dumps(res["aggregate"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
