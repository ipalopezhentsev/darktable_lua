"""Train / cross-validate / evaluate the DIRECT NN inversion
(specs/09_nn_inversion_direct.md) — the engine behind the calibration kind
`inversion_nn_direct` (run_calibration.py wires it into the shared runner as a
TRAINER of the inversion stage).

  train     fit the PRIOR (the best single decision-space setting for the training
            rolls, closed form) and an ensemble of small networks that move each
            frame away from it, trained through the differentiable render against
            the user's GT pictures. With `cross_validate`: LEAVE-ONE-ROLL-OUT first —
            per held-out roll everything (standardizer, prior, networks) is fit on
            the OTHER rolls and the roll is scored against the base preset's
            OWN inversion (the baseline, below) -> the ADOPT / DON'T verdict. The final model (all
            rolls) is written when not cross-validating, or with `cv_final_fit`.
  evaluate  score a saved model — or, with no model, the baseline inversion.

The BASELINE every verdict compares with is the base preset's OWN inversion: its
direct model (so a retrain must beat the adopted model). A base preset without
one has no baseline and is refused (the analytical inversion was removed
2026-12-05).
  bw_prior  fit the BLACK & WHITE look (`prior_bw`) of an existing model
            (`model`) on the B&W ground-truth rolls — no colour training: with
            `cross_validate` leave-one-B&W-roll-out vs the baseline B&W inversion
            first; the model is written with `prior_bw` only when that passes.

BLACK & WHITE rolls never train the network (its inputs are colour). A B&W frame
gets the model's B&W mode (nn_direct: the prior alone, the frame's neutralizing
wb + film stock from the analysis); `train` also fits its `prior_bw` on the B&W
rolls (closed form, nn_direct.fit_bw_prior) and scores it leave-one-B&W-roll-out;
the final model carries the new `prior_bw` only when that verdict passes. When it
loses, B&W rolls keep their CURRENT look: the base model's `prior_bw` is carried
into the new model (`_carry_base_prior_bw`, since 2026-12-07 — production fails
B&W rolls on a model without one, and chain 06Dec2026 had adopted such a model).
Knob `bw_prior_always` = 1 writes the NEW prior even when it loses (the retrain
chain's adopt_all = from scratch: no old model may shape the result).
The B&W baseline is the base model's B&W mode: its `prior_bw`, or — without
one — its colour prior printed B&W.

Scoring = the picture metric (14-bit histogram EMD over the user's hand-drawn
crop; clip at the clip-check stride), so numbers are comparable with the retired
inversion / inversion_nn kinds' sessions. The predictions are made by
the numpy runtime (nn_direct.DirectModel) — exactly production's code path.

Torch is imported only by `train` (tests/nn_direct_net.py); evaluate needs none.

CLI: uv run python auto_negadoctor/tests/nn_direct_train.py --method train --cv
         [--rolls ...] [--set key=value ...]
"""

import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR.parent.parent))   # repo root -> common
sys.path.insert(0, str(TESTS_DIR.parent))
sys.path.insert(0, str(TESTS_DIR))

import auto_negadoctor as an          # noqa: E402
import nega_model as nm               # noqa: E402
import nn_direct as nd                # noqa: E402
import nn_direct_dataset              # noqa: E402
import run_quality_tests as rqt       # noqa: E402
from common.calibration import runner  # noqa: E402

BIG_PENALTY = runner.BIG_PENALTY
DEFAULTS = nd.TRAIN_DEFAULTS
SCORED_PARAMS = ("wb_low", "wb_high", "D_max", "offset", "black", "exposure",
                 "gamma", "soft_clip")


def resolve_opts(fit):
    o = dict(DEFAULTS)
    # "" means "not set" — except for `hidden`, where "" IS a value (no hidden
    # layer = a linear model)
    o.update({k: v for k, v in fit.items() if k in DEFAULTS and v is not None
              and (v != "" or k == "hidden")})
    tol = dict(nd.TOLERANCE_DEFAULTS, clip_max_frac=rqt.CLIP_MAX_FRAC,
               clip_budget=an.CLIP_BUDGET)
    tol.update({k: v for k, v in (fit.get("tolerances") or {}).items()
                if v is not None and v != ""})
    o["tolerances"] = tol
    o["hidden"] = tuple(int(h) for h in str(o["hidden"]).replace(" ", "").split(",")
                        if h)
    if o["tone_mode"] not in nd.TONE_MODES:
        raise ValueError(f"tone_mode must be one of {nd.TONE_MODES}, got "
                         f"{o['tone_mode']!r}")
    o["wb_gray"] = bool(int(o["wb_gray"]))
    o["bw_prior_always"] = bool(int(o["bw_prior_always"] or 0))
    o["spatial"] = bool(int(o["spatial"] or 0))
    for k in ("epochs", "batch_frames", "pixels_per_frame", "ensemble",
              "jitter_views", "seed", "eval_every"):
        o[k] = int(o[k])
    o["jitter_views"] = max(0, min(o["jitter_views"], nn_direct_dataset.N_JITTER_VIEWS))
    if not o["base_preset"] and fit.get("method") in ("evaluate", "bw_prior") \
            and o["model"]:
        o["base_preset"] = nd.model_meta(o["model"]).get("base_preset") or ""
    o["base_preset"] = o["base_preset"] or an.DEFAULT_PRESET
    if o["device"] == "auto":
        o["device"] = _auto_device()
    return o


def _auto_device():
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _net():
    try:
        import nn_direct_net
    except ImportError as e:
        raise SystemExit("training the direct NN inversion needs the optional "
                         f"torch stack — run `uv sync --group nn` ({e})")
    return nn_direct_net


def _loss_weights(tol):
    return {"total": tol["w_total"], "luma": tol["w_luma"], "color": tol["w_color"],
            "hi999": tol["w_hi999"], "pixel": tol["w_pixel"], "clip": tol["w_clip"],
            "clip_budget": tol["clip_budget"]}


# ---------------------------------------------------------------------------
# Data (numpy)
# ---------------------------------------------------------------------------

class Data:
    """The frames of `datasets` (all colour, or all black & white — B&W ones
    also carry the GT-Dmin anchors / samples of the B&W prior fit)."""

    def __init__(self, datasets, n_views, spatial=False):
        self.rolls, self.stems, self.base, self.gt = [], [], [], []
        self.bw_wb, self.film_stock = [], []
        feats, anchors, samples, dmin = [], [], [], []
        self.eval_rows, self.clip_rows = [], []
        for ds in datasets:
            n = len(ds["stems"])
            self.rolls += [ds["roll"]] * n
            self.stems += list(ds["stems"])
            self.base += list(ds["base"])
            self.gt += list(ds["gt"])
            self.bw_wb += list(ds.get("bw_wb") or [None] * n)
            self.film_stock += list(ds.get("film_stock") or [1] * n)
            feats.append(ds["feats"][:, :n_views])
            anchors.append(ds["anchors"][:, :n_views])
            samples.append(ds["samples"][:, :n_views])
            dmin.append(ds["dmin"])
            for i in range(n):
                self.eval_rows.append(ds["eval_rows"][ds["eval_off"][i]:ds["eval_off"][i + 1]])
                self.clip_rows.append(ds["clip_rows"][ds["clip_off"][i]:ds["clip_off"][i + 1]])
        self.n = len(self.stems)
        self.feats = np.concatenate(feats).astype(np.float64)      # (n, V, F)
        # the dataset stores the optional spatial inputs as its last columns
        self.feats = self.feats[..., :nd.N_FEATURES + (nd.N_SPATIAL if spatial else 0)]
        self.anchors = np.concatenate(anchors).astype(np.float64)  # (n, V, 4, 3)
        self.samples = np.concatenate(samples).astype(np.float32)  # (n, V, S, 3)
        self.dmin = np.concatenate(dmin).astype(np.float64)        # (n, 3)
        self.roll_ids = list(dict.fromkeys(self.rolls))
        self._gt_stats = {}
        self.bw = bool(datasets) and all(ds.get("bw") for ds in datasets)
        self.gt_anchors = (np.concatenate([ds["gt_anchors"] for ds in datasets])
                           .astype(np.float64) if self.bw else None)
        self.gt_samples = (np.concatenate([ds["gt_samples"] for ds in datasets])
                           .astype(np.float64) if self.bw else None)

    def gt_stats(self, i):
        st = self._gt_stats.get(i)
        if st is None:
            gt_f = nm.working_to_srgb(nm.render_negadoctor(
                self.eval_rows[i].astype(np.float64), self.gt[i]))
            st = nm.histogram_b_stats(gt_f, rqt.HIST_BINS)
            self._gt_stats[i] = st
        return st


def score_frames(data, idx, params_list, clip_budget):
    """Per-frame picture-match records: the histogram EMD between the render of
    `params_list` and the GT picture over the scoring crop, + the hard-clip
    fraction (the retired inversion kind's metric on the same pixels)."""
    def one(k):
        i, p = idx[k], params_list[k]
        prod = nm.working_to_srgb(nm.render_negadoctor(
            data.eval_rows[i].astype(np.float64), p))
        d = nm.histogram_distance_to(prod, data.gt_stats(i))
        out = nm.render_negadoctor(data.clip_rows[i].astype(np.float64), p)
        clip = float(np.mean((out >= rqt.CLIP_OUT_THR).any(axis=1)))
        return {"roll": data.rolls[i], "stem": data.stems[i],
                "total": d["total"], "luma": d["luma"], "color": d["color"],
                "hi999": abs(d["hi999"]), "clip": clip, "over_clip": clip > clip_budget}
    with ThreadPoolExecutor(max_workers=an._proc_workers(len(idx)),
                            thread_name_prefix=nm._POOL_PREFIX) as ex:
        return list(ex.map(one, range(len(idx))))


def objective(records, clip_budget):
    tot = [r["total"] for r in records]
    n_clip = sum(1 for r in records if r["clip"] > clip_budget)
    return (runner._median(tot) if tot else BIG_PENALTY) + BIG_PENALTY * n_clip


# ---------------------------------------------------------------------------
# The prior: the best SINGLE decision-space setting for the training frames,
# in closed form from their GT params (what a zero network output reproduces)
# ---------------------------------------------------------------------------

def _zs(x):
    return x - x.mean(axis=-1, keepdims=True)


def _slope(y, G):
    """Least-squares strength a (clipped to [0, 1]) of y ≈ c + a·G over frames,
    both zero-sum log-chroma (n, 3); returns (a, c)."""
    yc, Gc = y - y.mean(axis=0), G - G.mean(axis=0)
    den = float((Gc * Gc).sum())
    a = float((yc * Gc).sum()) / den if den > 1e-12 else 0.0
    a = min(1.0, max(0.0, a))
    return a, (y - a * G).mean(axis=0)


def fit_prior(data, idx, modes):
    gt = [data.gt[i] for i in idx]
    A = data.anchors[idx, 0]

    def arr(k):
        return np.array([p[k] for p in gt], np.float64)

    dmx, off = arr("D_max"), arr("offset")
    wl = np.array([p["wb_low"][:3] for p in gt], np.float64)
    wh = np.array([p["wb_high"][:3] for p in gt], np.float64)
    prior = {"D_max": math.log(float(np.median(dmx))),
             "offset": float(np.median(off)),
             "gamma": math.log(float(np.median(arr("gamma")))),
             "soft_clip": float(np.median(arr("soft_clip")))}
    y_l = _zs(np.log(wl))
    g_l = _zs(-np.log(np.maximum(A[:, 2], nd.D_FLOOR)))
    a_l, c_l = _slope(y_l, g_l) if modes["wb_gray"] else (0.0, y_l.mean(axis=0))
    r = A[:, 3] / dmx[:, None] - off[:, None] * wl
    g_h = _zs(-np.log(np.maximum(r, nd.D_FLOOR)))
    y_h = _zs(np.log(wh))
    a_h, c_h = _slope(y_h, g_h) if modes["wb_gray"] else (0.0, y_h.mean(axis=0))
    prior.update({"wb_low": _zs(c_l).tolist(), "wb_low_gray": a_l,
                  "wb_high": _zs(c_h).tolist(), "wb_high_gray": a_h})
    if modes["tone"] in ("anchored", "quantile"):
        e, b = arr("exposure"), arr("black")
        t_lo, t_hi = nd.tone_ends(modes, A, data.samples[idx, 0], wh, wl, dmx, off)
        prior["tone_lo"] = float(np.median(e * (1.0 + b - t_lo)))
        prior["tone_hi"] = float(np.median(e * (1.0 + b - t_hi)))
    else:
        prior["tone_lo"] = float(np.median(arr("black")))
        prior["tone_hi"] = math.log(float(np.median(arr("exposure"))))
    return prior


def fit_standardizer(data, idx):
    X = data.feats[idx].reshape(-1, data.feats.shape[-1])
    mu, sd = X.mean(axis=0), X.std(axis=0)
    return mu, np.where(sd < 1e-8, 1.0, sd)


def _modes(o):
    return {"tone": o["tone_mode"], "wb_gray": o["wb_gray"]}


def prior_model(prior, modes, mu, sd, o):
    """A model with NO network: always the prior (the per-fold diagnostic)."""
    meta = {"kind": nd.MODEL_KIND, "feature_version": nd.FEATURE_VERSION,
            "members": 1, "hidden": [], "agree_kappa": 0.0, "prior": prior,
            "tone_mode": modes["tone"], "wb_gray": modes["wb_gray"],
            "spatial": len(mu) > nd.N_FEATURES}     # = the inputs it is given
    w = {"mu": mu, "sd": sd, "m0.head.w": np.zeros((nd.N_OUT, len(mu))),
         "m0.head.b": np.zeros(nd.N_OUT)}
    return nd.DirectModel(meta, w)


def build_model(data, td, idx, o, log, heldout_idx=None, tag=""):
    """Fit standardizer + prior on frames `idx`, train the ensemble, return a
    numpy nn_direct.DirectModel (+ the members' training curves)."""
    net = _net()
    modes = _modes(o)
    mu, sd = fit_standardizer(data, idx)
    prior = fit_prior(data, idx, modes)
    X = np.clip((data.feats - mu) / sd, -5.0, 5.0)
    weights = {"mu": mu, "sd": sd}
    curves = []
    for k in range(o["ensemble"]):
        t0 = time.perf_counter()
        m, curve = net.train_member(td, idx, X, prior, modes, o,
                                    _loss_weights(o["tolerances"]),
                                    o["seed"] * 1000 + k, log, heldout_idx,
                                    f"{tag} member {k + 1}/{o['ensemble']}")
        weights.update(net.export_member(m, f"m{k}."))
        curves.append(curve)
        log(f"[nn-direct]{tag} member {k + 1}/{o['ensemble']} trained in "
            f"{time.perf_counter() - t0:.1f}s")
    meta = {"kind": nd.MODEL_KIND, "feature_version": nd.FEATURE_VERSION,
            "members": o["ensemble"], "hidden": list(o["hidden"]),
            "spatial": bool(o["spatial"]),
            "dropout": o["dropout"], "in_dropout": o["in_dropout"],
            "agree_kappa": o["agree_kappa"], "prior": prior,
            "tone_mode": modes["tone"], "wb_gray": modes["wb_gray"],
            "ranges": nd.ranges_for(modes["tone"]),
            "feature_names": list(nd.FEATURE_NAMES)
            + (list(nd.SPATIAL_NAMES) if o["spatial"] else []),
            "base_preset": o["base_preset"]}
    return nd.DirectModel(meta, weights), curves


def predict(model, data, idx):
    return model.predict(data.feats[idx, 0], data.anchors[idx, 0], data.dmin[idx],
                         data.samples[idx, 0])


# ---------------------------------------------------------------------------
# Black & white rolls: the B&W look (prior_bw) — closed form, no network
# ---------------------------------------------------------------------------

def predict_bw(model, data, idx):
    """B&W frames through the model's B&W mode, as production runs it: each
    frame's analysed Dmin + neutralizing wb + the roll's film stock."""
    out = []
    for i in idx:
        wl, wh = data.bw_wb[i]
        out.append(model.predict(
            data.feats[i:i + 1, 0], data.anchors[i:i + 1, 0], [data.dmin[i]],
            data.samples[i:i + 1, 0], bw=True, film_stock=int(data.film_stock[i]),
            bw_wb=(wl[:3], wh[:3]))[0])
    return out


def fit_prior_bw(data, idx, modes):
    """nn_direct.fit_bw_prior on B&W frames `idx`: their (neutralized) GT params
    with the anchors under the GT's own Dmin."""
    gts = [data.gt[i] for i in idx]
    return nd.fit_bw_prior(gts, data.gt_anchors[idx], data.gt_samples[idx], modes,
                           wbs=[(g["wb_low"], g["wb_high"]) for g in gts])


UPSTREAM_STAGES = ("vignette", "film_base", "crop")


def upstream_digests(preset):
    """{stage: value digest} of the stages a direct model reads (vignette, film
    base, crop) under `preset` — recorded in the model so a later run can tell
    whether it still sits on the upstream it learned on."""
    cfg = nn_direct_dataset._base_cfg(preset)
    return {s: an._tuning.stage_digest(cfg, s) for s in UPSTREAM_STAGES}


def _hb():
    import heldout_baseline
    return heldout_baseline


def _fold_baseline(base, fsess, rec, data, roll, clip_budget, bw):
    """The base model's KEPT fold model for `roll` (trained without it; B&W: the
    fold's B&W prior) scored on the roll's CURRENT ground truth + upstream ->
    (median EMD, frames over the clip budget), or None when it can't be run on
    these inputs."""
    te = [i for i in range(data.n) if data.rolls[i] == roll]
    if not te:
        return None
    if bw:
        F = data.feats.shape[-1]
        fm = prior_model(rec["prior_bw"], base.modes, np.zeros(F), np.ones(F), None)
        params = predict_bw(fm, data, te)
    else:
        try:
            fm = nd.DirectModel.load(_hb().fold_model_dir(fsess, rec))
        except (OSError, ValueError, KeyError):
            return None
        if len(fm.mu) != data.feats.shape[-1]:
            return None          # spatial inputs on one side only
        params = predict(fm, data, te)
    fr = score_frames(data, te, params, clip_budget)
    return (runner._median([r["total"] for r in fr]),
            sum(1 for r in fr if r["over_clip"]))


def _heldout_baselines(folds, base_preset, bw=False, gt_now=None, data=None,
                       clip_budget=None):
    """Where the base preset's direct model was TRAINED on a fold's roll (bw:
    its B&W prior was fitted on it), replace the fold's (in-sample) baseline with
    a held-out one: with `data`, its KEPT fold model for the roll scored on the
    roll's current ground truth (§, heldout_baseline.fold_source; fold
    ["base_refold"]), else its own held-out result recorded in its training
    session (†). Returns [(roll, session, live median)] of the † ones. For B&W, a
    model without a B&W prior has no in-sample baseline: nothing changes. A
    record of a roll whose ground truth changed since (`gt_now`,
    heldout_baseline.stale_reason) is not used."""
    cfg = nn_direct_dataset._base_cfg(base_preset)
    if not cfg.INVERSION_NN_MODEL:
        return []
    try:
        m = nd.get_model(cfg.INVERSION_NN_MODEL)
    except (OSError, ValueError, KeyError):
        return []
    if bw and m.prior_bw is None:
        return []
    fsess, frec = (_hb().fold_source(m, "nn_direct", bw=bw) if data is not None
                   else (None, {}))
    sess, rec = _hb().recorded(m, "nn_direct", bw=bw)
    subs = []
    for f in folds:
        fr_ = frec.get(f["roll"])
        got = (_fold_baseline(m, fsess, fr_, data, f["roll"], clip_budget, bw)
               if fr_ is not None else None)
        if got is not None:
            live = f["median_base_total"]
            f["median_base_total_insample"] = live
            f["median_base_total"], f["base_over_clip"] = got
            f["base_from"] = f["base_refold"] = fsess
            f["base_refold_live"] = f"{live:.4f}"
            f.pop("base_stale", None)
            continue
        r = rec.get(f["roll"])
        if r is None or r.get("median_total") is None:
            continue
        why = _hb().stale_reason(r, f["roll"], (gt_now or {}).get(f["roll"]), m)
        if why:
            f["base_stale"] = f"{sess}: {why}"
            continue
        live = f["median_base_total"]
        f["median_base_total_insample"] = live
        f["median_base_total"] = r["median_total"]
        f["base_over_clip"] = r.get("over_clip", f["base_over_clip"])
        f["base_from"] = sess
        subs.append((f["roll"], sess, f"{live:.4f}"))
    return subs


def _carry_base_prior_bw(model, base_preset):
    """The new B&W prior lost its verdict, so it is not written. B&W rolls keep
    their CURRENT look: the base preset's direct model's `prior_bw`, copied into
    `model` (a model without one makes production refuse every B&W roll). Also
    records the session holding that prior's held-out result
    (`bw_prior_session`, read by heldout_baseline.recorded): the sessions holding
    the new model's weights recorded the prior that was not written. Returns the
    base model's name, or None when it has no B&W prior to carry."""
    cfg = nn_direct_dataset._base_cfg(base_preset)
    if not cfg.INVERSION_NN_MODEL:
        return None
    try:
        base = nd.get_model(cfg.INVERSION_NN_MODEL)
    except (OSError, ValueError, KeyError):
        return None
    bm = base.meta or {}
    if base.prior_bw is None or not bm.get("prior_bw"):
        return None
    sess = bm.get("bw_prior_session") or _hb().recorded(base, "nn_direct", bw=True)[0]
    carried = {
        "prior_bw": json.loads(json.dumps(bm["prior_bw"])),
        "bw_prior_rolls": bm.get("bw_prior_rolls"),
        "bw_prior_carried_from": base.name,
        "bw_prior_session": sess,
        "bw_prior_upstream_digests": (bm.get("bw_prior_upstream_digests")
                                      or bm.get("upstream_digests")),
    }
    model.meta.update({k: v for k, v in carried.items() if v is not None})
    model.prior_bw = {k: np.asarray(v, np.float64)
                      for k, v in carried["prior_bw"].items()}
    return base.name


def bw_section(data_bw, o, modes, clip_budget, cv, log, md, gt_now=None):
    """Fit + score the B&W prior on the B&W rolls. With `cv` and >= 2 B&W rolls:
    leave-one-B&W-roll-out vs the baseline B&W inversion -> verdict (better on
    >= 3/4 of the held-out rolls, 0 new clip frames). Returns (prior_bw to write
    or None, per-frame records, verdict or None, extra)."""
    n = data_bw.n
    idx = list(range(n))
    F = data_bw.feats.shape[-1]
    base = score_frames(data_bw, idx, [data_bw.base[i] for i in idx], clip_budget)

    def as_model(prior):     # the B&W mode reads no network: a prior-only model
        return prior_model(prior, modes, np.zeros(F), np.ones(F), o)

    rolls = data_bw.roll_ids
    md.append("### Black & white rolls — the B&W look (`prior_bw`)\n")
    md.append(f"{n} GT frames over {len(rolls)} B&W roll(s) "
              f"({', '.join(rolls)}). A B&W frame gets the prior alone: neutral "
              "per-frame wb, and its own thin / dense ends set black + exposure. "
              "`prior_bw` is fitted in closed form on the B&W GT; the network "
              "(colour inputs) is not used.\n")
    verdict, folds = None, []
    if cv and len(rolls) >= 2:
        oof = [None] * n
        for held in rolls:
            tr = [i for i in idx if data_bw.rolls[i] != held]
            te = [i for i in idx if data_bw.rolls[i] == held]
            pb = fit_prior_bw(data_bw, tr, modes)
            fr = _merge([base[i] for i in te],
                        score_frames(data_bw, te, predict_bw(as_model(pb), data_bw, te),
                                     clip_budget))
            for i, r in zip(te, fr):
                oof[i] = r
            sm = _summ(fr)
            sm["base_over_clip"] = sum(1 for r in fr if r["base_clip"] > clip_budget)
            sm["roll"] = held
            sm["gt_digest"] = (gt_now or {}).get(held)
            sm["prior_bw"] = pb          # the fold's "model" (kept: heldout_baseline)
            folds.append(sm)
            log(f"[nn-direct] B&W hold-out {held}: median EMD "
                f"{sm['median_base_total']:.4f} (baseline B&W) -> "
                f"{sm['median_total']:.4f} (B&W prior); improved "
                f"{sm['frames_improved']}/{sm['n']} frames")
        recs = oof
        # a base model WITH a B&W prior fitted on these rolls: its own held-out
        # result is the baseline (heldout_baseline), not an in-sample score
        subs = _heldout_baselines(folds, o["base_preset"], bw=True, gt_now=gt_now,
                                  data=data_bw, clip_budget=clip_budget)
        for roll, sess, live in subs:
            log(f"[nn-direct] B&W {roll}: baseline = the base model's held-out "
                f"result from {sess} (live in-sample {live})")
        for f in folds:
            if f.get("base_refold"):
                log(f"[nn-direct] B&W {f['roll']}: baseline = the base model's fold "
                    f"prior from {f['base_refold']} on today's ground truth: "
                    f"{f['median_base_total']:.4f} (live in-sample "
                    f"{f['base_refold_live']})")
        wins = sum(1 for f in folds if f["median_total"] < f["median_base_total"])
        new_clip = sum(max(0, f["over_clip"] - f["base_over_clip"]) for f in folds)
        need = math.ceil(0.75 * len(folds))
        verdict = {"adopt": wins >= need and new_clip == 0, "wins": wins,
                   "folds": len(folds), "needed": need, "new_clip_frames": new_clip}
        md.append("| held-out B&W roll | frames | baseline B&W | B&W prior | Δ | "
                  "frames improved | over clip (prior / baseline) |")
        md.append("|---|---|---|---|---|---|---|")
        for f in folds:
            md.append(f"| {f['roll']} | {f['n']} | {f['median_base_total']:.4f}"
                      f"{_hb().mark(f)} | "
                      f"{f['median_total']:.4f} | "
                      f"{f['median_total'] - f['median_base_total']:+.4f} | "
                      f"{f['frames_improved']}/{f['n']} | {f['over_clip']} / "
                      f"{f['base_over_clip']} |")
        md.append("")
        md += _hb().note_lines(subs)
        md += _hb().refold_lines(folds)
        md += _hb().stale_lines(folds)
        md.append(f"**B&W verdict: {'ADOPT' if verdict['adopt'] else 'DO NOT ADOPT'}**"
                  f" — the B&W prior beats the baseline B&W inversion on "
                  f"{wins}/{len(folds)} held-out B&W rolls (needs {need}), "
                  f"{new_clip} new frame(s) over the clip budget (needs 0).\n")
    else:
        pb = fit_prior_bw(data_bw, idx, modes)
        recs = _merge(base, score_frames(data_bw, idx,
                                         predict_bw(as_model(pb), data_bw, idx),
                                         clip_budget))
        md.append("Scores are IN-SAMPLE" + (" (a held-out verdict needs >= 2 B&W "
                                             "rolls)" if cv else "") + ".\n")
    prior = fit_prior_bw(data_bw, idx, modes)
    keep = verdict["adopt"] if verdict is not None else not cv
    forced = not keep and bool(o.get("bw_prior_always"))
    keep = keep or forced
    md.append(f"- the B&W prior (all {len(rolls)} B&W roll(s)): D_max "
              f"{math.exp(prior['D_max']):.3f}, offset {prior['offset']:+.4f}, gamma "
              f"{math.exp(prior['gamma']):.2f}, soft_clip {prior['soft_clip']:.3f}, "
              f"tone {prior['tone_lo']:.4f} / {prior['tone_hi']:.4f} — "
              + ("written to the model (`prior_bw`) DESPITE the lost verdict "
                 "(`bw_prior_always`): darktable runs B&W rolls on it."
                 if forced else
                 "written to the model (`prior_bw`): darktable runs B&W rolls on it."
                 if keep else "NOT written: B&W rolls keep their current inversion.")
              + "\n")
    if forced:
        log("[nn-direct] B&W prior written despite its lost verdict (bw_prior_always)")
    return (prior if keep else None), recs, verdict, {
        "folds": folds, "verdict": verdict, "prior_bw": prior, "written": keep,
        "written_despite_verdict": forced}


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------

def _merge(base_recs, nn_recs, prior_recs=None):
    out = []
    for k, (b, n) in enumerate(zip(base_recs, nn_recs)):
        r = dict(n)
        r["base_total"] = b["total"]
        r["base_clip"] = b["clip"]
        r["delta"] = n["total"] - b["total"]
        if prior_recs is not None:
            r["prior_total"] = prior_recs[k]["total"]
        out.append(r)
    return out


def _summ(recs):
    return {"n": len(recs),
            "median_total": runner._median([r["total"] for r in recs]),
            "median_base_total": runner._median([r["base_total"] for r in recs]),
            "median_prior_total": (runner._median([r["prior_total"] for r in recs])
                                   if recs and "prior_total" in recs[0] else None),
            "median_delta": runner._median([r["delta"] for r in recs]),
            "frames_improved": sum(1 for r in recs if r["delta"] < 0),
            "over_clip": sum(1 for r in recs if r["over_clip"])}


def _param_err(params, gts, name):
    if name in ("wb_low", "wb_high"):
        return float(np.median([np.abs(np.log(np.asarray(p[name][:3]))
                                       - np.log(np.asarray(g[name][:3]))).max()
                                for p, g in zip(params, gts)]))
    return float(np.median([abs(p[name] - g[name]) for p, g in zip(params, gts)]))


def train(rolls, config, session_dir=None, log=print):
    """Run one inversion_nn_direct session; returns the runner's results dict
    (+ `report_md`); writes the model to session_dir/model when one is trained
    and asks the runner for a fitted_stage.json (`stage_model_field`)."""
    fit = config.get("fit") or {}
    refold = None
    if fit.get("method") == "refold":
        # rebuild a recorded session's fold models: its own options + base preset,
        # the ground truth as it was then (heldout_baseline "KEPT FOLD MODELS")
        refold, fit, rolls = _hb().refold_setup(fit, "inversion_nn_direct")
        config["rolls"] = [r["id"] for r in rolls]
        config["gt_as_of"] = json.loads((refold / "config.json").read_text(
            encoding="utf-8"))["created"]
        log(f"[nn-direct] refold {refold.name}: its options + base preset "
            f"{fit.get('base_preset')!r}, ground truth as of {config['gt_as_of']}")
    method = fit.get("method", "train")
    cv = bool(fit.get("cross_validate"))
    o = resolve_opts(fit)
    modes = _modes(o)
    clip_budget = float(o["tolerances"]["clip_max_frac"])
    if method == "bw_prior":
        if not o["model"]:
            raise ValueError("bw_prior needs `model`: the model to give a B&W prior")
        rolls = [r for r in rolls if nn_direct_dataset.stored_bw(r)]
        if not rolls:
            raise ValueError("no black & white ground-truth rolls")
    t_prep = time.perf_counter()
    prep_by_roll, datasets = {}, []
    for r in rolls:
        t0 = time.perf_counter()
        datasets.append(nn_direct_dataset.load_roll(r, o["base_preset"], log))
        prep_by_roll[r["id"]] = round(time.perf_counter() - t0, 2)
    col_ds = [ds for ds in datasets if len(ds["stems"]) and not ds.get("bw")]
    bw_ds = [ds for ds in datasets if len(ds["stems"]) and ds.get("bw")]
    data_bw = Data(bw_ds, 1) if bw_ds else None
    gt_now = _hb().gt_digests(rolls, "nn_direct")   # stale-baseline check
    prep_s = round(time.perf_counter() - t_prep, 2)
    if any(b is None for ds in col_ds + bw_ds for b in ds["base"]):
        raise ValueError(
            f"base preset {o['base_preset']!r} names no direct NN model "
            "(INVERSION_NN_MODEL): there is no inversion to compare with (the "
            "analytical one was removed 2026-12-05) — choose a base preset with one")
    if method == "bw_prior":
        if data_bw is None:
            raise ValueError("no GT frames on the black & white rolls")
        return _train_bw_prior(data_bw, o, config, clip_budget, cv, session_dir,
                               log, prep_s, prep_by_roll, gt_now)
    if not col_ds:
        raise ValueError("no colour GT frames (the network trains on colour rolls; "
                         "B&W rolls only fit its B&W prior)")
    if method == "evaluate" and o["model"]:
        o["spatial"] = bool(nd.model_meta(o["model"]).get("spatial"))
    data = Data(col_ds, 1 + o["jitter_views"], spatial=o["spatial"])
    log(f"[nn-direct] {data.n} GT frames over {len(data.roll_ids)} colour roll(s)"
        + (f" (+ {data_bw.n} on {len(data_bw.roll_ids)} B&W roll(s) for the B&W "
           "prior)" if data_bw else "")
        + f"; {data.feats.shape[-1]} features x {data.feats.shape[1]} views; base "
        f"preset {o['base_preset']}")

    all_idx = list(range(data.n))
    base_recs = score_frames(data, all_idx, [data.base[i] for i in all_idx],
                             clip_budget)
    obj_init = objective(base_recs, clip_budget)
    md = [f"## Direct NN inversion — {method}"
          f"{' + leave-one-roll-out CV' if cv else ''}\n",
          f"- base preset: `{o['base_preset']}` — its vignette / film base / crop "
          "feed the model; its OWN inversion (its direct model) is the baseline "
          "(the model never reads it)",
          f"- decision space: tone `{o['tone_mode']}`, wb gray-world "
          f"{'on' if o['wb_gray'] else 'off'}; {data.feats.shape[-1]} features"
          f"{' (incl. the ' + str(nd.N_SPATIAL) + ' spatial ones)' if o['spatial'] else ''} x "
          f"{data.feats.shape[1]} crop views",
          f"- network: hidden {list(o['hidden'])}, dropout {o['dropout']}/"
          f"{o['in_dropout']}, ensemble {o['ensemble']} (agree_kappa "
          f"{o['agree_kappa']}), shrink {o['shrink']}",
          f"- training: {o['epochs']} epochs, {o['batch_frames']} frames x "
          f"{o['pixels_per_frame']} px per batch, AdamW lr {o['lr']} wd "
          f"{o['weight_decay']}, EMA {o['ema']}, device {o['device']}",
          f"- loss weights: {json.dumps(_loss_weights(o['tolerances']))}",
          f"- scoring: the picture metric (14-bit histogram EMD over your crop), "
          f"clip budget {clip_budget:g}", ""]
    trace = {"method": f"nn_direct_{method}", "trials": 0, "improvements": []}
    model, recs, verdict, extra = None, None, None, {}

    if method == "evaluate":
        if o["model"]:
            model = nd.DirectModel.load(o["model"])
            recs = _merge(base_recs, score_frames(data, all_idx,
                                                  predict(model, data, all_idx),
                                                  clip_budget))
            md.append(f"Evaluated model `{model.path}` (in-sample if these rolls "
                      "were in its training set).\n")
            if data_bw is not None:
                bwi = list(range(data_bw.n))
                b_base = score_frames(data_bw, bwi, [data_bw.base[i] for i in bwi],
                                      clip_budget)
                if model.prior_bw is not None:
                    b_rec = _merge(b_base, score_frames(
                        data_bw, bwi, predict_bw(model, data_bw, bwi), clip_budget))
                    sm = _summ(b_rec)
                    md.append(f"Black & white rolls ({data_bw.n} frames): median EMD "
                              f"{sm['median_base_total']:.4f} (baseline B&W) -> "
                              f"{sm['median_total']:.4f} (its B&W prior).\n")
                    extra["bw"] = sm
                else:
                    md.append("Black & white rolls: the model has no B&W prior — "
                              "darktable can't invert them with it.\n")
            model = None          # nothing to write
        else:
            recs = _merge(base_recs, base_recs)
            md.append("No model given — evaluated the base preset's own inversion "
                      "(its direct model) alone.\n")
    elif method == "train":
        td = _net().TorchData(data, o["device"])
        n_tr = 0
        if cv:
            if len(data.roll_ids) < 2:
                raise ValueError("cross-validation needs >= 2 rolls")
            oof, oof_params, folds = [None] * data.n, [None] * data.n, []
            for k, held in enumerate(data.roll_ids, 1):
                tr = [i for i in all_idx if data.rolls[i] != held]
                te = [i for i in all_idx if data.rolls[i] == held]
                log(f"[nn-direct] fold {k}/{len(data.roll_ids)}: hold out {held} "
                    f"({len(te)} frames), train on {len(tr)}")
                m, _c = build_model(data, td, tr, o, log, te, f" fold {k}")
                params = predict(m, data, te)
                pm = prior_model(m.meta["prior"], modes, m.mu, m.sd, o)
                fr = _merge([base_recs[i] for i in te],
                            score_frames(data, te, params, clip_budget),
                            score_frames(data, te, predict(pm, data, te), clip_budget))
                for i, r, p in zip(te, fr, params):
                    oof[i], oof_params[i] = r, p
                s = _summ(fr)
                s["base_over_clip"] = sum(1 for r in fr if r["base_clip"] > clip_budget)
                s["roll"] = held
                s["gt_digest"] = gt_now.get(held)
                if session_dir is not None:
                    # kept: a later verdict scores it on the roll's ground truth
                    # of THEN (heldout_baseline "KEPT FOLD MODELS")
                    m.meta.update({"fold_held_out": held, "trained_on_rolls":
                                   [r for r in data.roll_ids if r != held]})
                    m.save(_hb().fold_dir(session_dir, held))
                    s["fold_model"] = f"{_hb().FOLDS_DIR}/{held}"
                folds.append(s)
                n_tr += o["ensemble"] * o["epochs"]
                log(f"[nn-direct] fold {k}: held-out median EMD "
                    f"{s['median_base_total']:.4f} (baseline) -> "
                    f"{s['median_prior_total']:.4f} (prior only) -> "
                    f"{s['median_total']:.4f} (NN); improved "
                    f"{s['frames_improved']}/{s['n']} frames")
            recs = oof
            # on rolls the base model was trained on, its baseline is its own
            # held-out result (heldout_baseline), not an in-sample score
            subs = _heldout_baselines(folds, o["base_preset"], gt_now=gt_now,
                                      data=data, clip_budget=clip_budget)
            for roll, sess, live in subs:
                log(f"[nn-direct] {roll}: baseline = the base model's held-out "
                    f"result from {sess} (live in-sample {live})")
            for f in folds:
                if f.get("base_refold"):
                    log(f"[nn-direct] {f['roll']}: baseline = the base model's fold "
                        f"model from {f['base_refold']} on today's ground truth: "
                        f"{f['median_base_total']:.4f} (live in-sample "
                        f"{f['base_refold_live']})")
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
            md.append("| held-out roll | frames | baseline | prior only | NN | Δ vs "
                      "baseline | frames improved | over clip (NN / baseline) |")
            md.append("|---|---|---|---|---|---|---|---|")
            for f in folds:
                md.append(f"| {f['roll']} | {f['n']} | {f['median_base_total']:.4f}"
                          f"{_hb().mark(f)} | "
                          f"{f['median_prior_total']:.4f} | {f['median_total']:.4f} | "
                          f"{f['median_total'] - f['median_base_total']:+.4f} | "
                          f"{f['frames_improved']}/{f['n']} | {f['over_clip']} / "
                          f"{f['base_over_clip']} |")
            md.append("")
            md += _hb().note_lines(subs)
            md += _hb().refold_lines(folds)
            md += _hb().stale_lines(folds)
            md.append(f"**Verdict: {'ADOPT' if adopt else 'DO NOT ADOPT'}** — NN "
                      f"better than the baseline inversion on {wins}/{len(folds)} "
                      f"held-out rolls (needs {need}), {new_clip} new frame(s) over "
                      f"the clip budget (needs 0). Mean held-out Δ "
                      f"{verdict['mean_holdout_delta']:+.4f}.\n")
            md.append("### How far the params land from your edits (held-out, "
                      "median |Δ|; wb = largest per-channel log ratio)\n")
            md.append("| param | baseline | NN |")
            md.append("|---|---|---|")
            gts = [data.gt[i] for i in all_idx]
            perr = {}
            for name in SCORED_PARAMS:
                a = _param_err([data.base[i] for i in all_idx], gts, name)
                n_ = _param_err(oof_params, gts, name)
                perr[name] = {"baseline": a, "nn": n_}
                md.append(f"| {name} | {a:.4f} | {n_:.4f} |")
            md.append("")
            extra["param_error"] = perr
        if not cv or fit.get("cv_final_fit"):
            log(f"[nn-direct] final model: training on ALL {data.n} frames")
            model, curves = build_model(data, td, all_idx, o, log, None, " final")
            n_tr += o["ensemble"] * o["epochs"]
            extra["final_curves_last"] = [c[-1] for c in curves]
            if not cv:
                recs = _merge(base_recs, score_frames(data, all_idx,
                                                      predict(model, data, all_idx),
                                                      clip_budget))
                md.append("Scores below are IN-SAMPLE (the model trained on these "
                          "frames) — run with cross-validation for the honest "
                          "unseen-roll estimate.\n")
            pr = model.meta["prior"]
            md.append("### The final model's prior (the best single setting)\n")
            md.append(f"- gray-world strength: shadows {pr['wb_low_gray']:.2f}, "
                      f"highlights {pr['wb_high_gray']:.2f}; D_max "
                      f"{math.exp(pr['D_max']):.3f}, offset {pr['offset']:+.4f}, "
                      f"gamma {math.exp(pr['gamma']):.2f}, soft_clip "
                      f"{pr['soft_clip']:.3f}; tone ({o['tone_mode']}) "
                      f"{pr['tone_lo']:.4f} / {pr['tone_hi']:.4f}\n")
        trace["trials"] = n_tr
        # black & white rolls: the B&W prior (scored either way; written into
        # the final model when its verdict passes)
        if data_bw is not None:
            prior_bw, _brecs, bverdict, bextra = bw_section(
                data_bw, o, modes, clip_budget, cv, log, md, gt_now)
            extra["bw"] = {k: v for k, v in bextra.items() if k != "folds"}
            extra["bw_folds"] = bextra["folds"]
            if model is not None:
                if prior_bw is not None:
                    model.meta["prior_bw"] = prior_bw
                    model.meta["bw_prior_rolls"] = data_bw.roll_ids
                    model.prior_bw = {k: np.asarray(v, np.float64)
                                      for k, v in prior_bw.items()}
                else:
                    src = _carry_base_prior_bw(model, o["base_preset"])
                    extra["bw"]["carried_from"] = src
                    if src:
                        msg = (f"the base model's B&W prior is CARRIED into this "
                               f"model (from `{src}`, its held-out record in "
                               f"`{model.meta.get('bw_prior_session')}`): B&W "
                               "rolls keep exactly their current B&W look.")
                    else:
                        msg = ("WARNING: the base model has no B&W prior to carry "
                               "either — this model has none, so darktable REFUSES "
                               "every B&W roll on it.")
                    log(f"[nn-direct] {msg}")
                    md.append(f"- {msg}\n")
                model.meta["bw_verdict"] = bverdict
    else:
        raise ValueError(f"unknown inversion_nn_direct method {method!r} "
                         "(train / evaluate / bw_prior / refold)")
    reproduced = None
    if refold is not None:
        reproduced = _hb().reproduction(refold, "nn_direct", "median_total",
                                        extra.get("folds") or [],
                                        extra.get("bw_folds") or [])
        md[:0] = _hb().reproduction_lines(reproduced, config["gt_as_of"])
        log(f"[nn-direct] refold {refold.name}: ground truth "
            f"{'the same' if reproduced['gt_match'] else 'NOT the same'}; max "
            f"|recorded - rebuilt| {reproduced['max_abs_diff']}")

    if model is not None and session_dir is not None:
        model.meta.update({
            # the upstream stages the network learned on (retrain_chain checks
            # it before keeping the model on another upstream)
            "upstream_digests": upstream_digests(o["base_preset"]),
            "trained_on_rolls": data.roll_ids, "n_frames": data.n,
            "git_commit": config.get("git_commit"), "created": config.get("created"),
            "verdict": verdict,
            "train_options": {k: (list(v) if isinstance(v, tuple) else v)
                              for k, v in o.items()}})
        model.save(Path(session_dir) / "model")
        md.append("### Model\n\nWritten to this session's `model/` folder. To USE it: "
                  "Results → *Adopt as stage preset…* in the calibration manager "
                  "(copies it to `presets/stages/inversion/<name>/` and points an "
                  "inversion stage preset's `INVERSION_NN_MODEL` at it).\n")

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
        "clip_budget": clip_budget, "n_frames": len(recs),
        "scored": ("out-of-fold (held-out)" if (method == "train" and cv)
                   else "in-sample" if method == "train" else method),
    }
    if verdict:
        agg["verdict"] = "ADOPT" if verdict["adopt"] else "DO NOT ADOPT"
    held = [f["roll"] for f in extra.get("folds") or [] if f.get("base_from")]
    if held:
        # the per-frame baseline stays LIVE (in-sample on these rolls); the
        # verdict used their recorded held-out medians (fold table, †)
        agg["base_heldout_rolls"] = held
    per_roll = runner.per_roll_summary(recs, "total")
    for rid, s in per_roll.items():
        rr = [r for r in recs if r["roll"] == rid]
        s["median_base_total"] = runner._median([r["base_total"] for r in rr])
        s["frames_improved"] = sum(1 for r in rr if r["delta"] < 0)
    if refold is not None:
        desc = f"refold({refold.name}, base={o['base_preset']})"
    elif method == "train":
        desc = (f"train{'+cv' if cv else ''}(epochs={o['epochs']}, ensemble="
                f"{o['ensemble']}, hidden={','.join(map(str, o['hidden']))}, tone="
                f"{o['tone_mode']}, wb_gray={int(o['wb_gray'])}, base={o['base_preset']})")
    else:
        desc = f"evaluate({o['model'] or 'baseline'}, base={o['base_preset']})"
    out = {
        "method_desc": desc, "prep_seconds": prep_s,
        "prep_seconds_by_roll": prep_by_roll, "trial_count": trace["trials"],
        "objective_initial": obj_init, "objective_final": obj_final, "trace": trace,
        "aggregate": agg, "per_roll": per_roll, "per_frame": recs, "verdict": verdict,
        "nn_direct": extra, "report_md": "\n".join(md),
    }
    if reproduced is not None:
        out["reproduces"] = refold.name
        out["reproduction"] = reproduced
    if model is not None and session_dir is not None:
        out["stage_model_field"] = "INVERSION_NN_MODEL"
    return out


def _train_bw_prior(data_bw, o, config, clip_budget, cv, session_dir, log, prep_s,
                    prep_by_roll, gt_now=None):
    """The `bw_prior` method: an existing model + a B&W prior fitted on the B&W
    rolls (no colour training). Writes the model with `prior_bw` when the B&W
    verdict passes (or without cross-validation)."""
    base_model = nd.DirectModel.load(o["model"])
    md = [f"## Direct NN inversion — B&W prior for `{base_model.name}`"
          f"{' + leave-one-B&W-roll-out' if cv else ''}\n",
          f"- base preset: `{o['base_preset']}` — its vignette / film base / crop "
          "feed the B&W frames; its OWN B&W inversion is the baseline (its "
          "direct model's B&W prior, or its colour prior printed B&W when it has "
          "none)",
          f"- the model's colour part is unchanged; tone mode "
          f"`{base_model.modes['tone']}`", ""]
    log(f"[nn-direct] B&W prior for {base_model.name}: {data_bw.n} GT frames over "
        f"{len(data_bw.roll_ids)} B&W roll(s)")
    prior_bw, recs, verdict, bextra = bw_section(data_bw, o, base_model.modes,
                                                 clip_budget, cv, log, md, gt_now)
    base_recs = [{"total": r["base_total"], "clip": r["base_clip"]} for r in recs]
    model = None
    if prior_bw is not None and session_dir is not None:
        model = base_model
        model.meta.update({"prior_bw": prior_bw, "bw_verdict": verdict,
                           "bw_prior_rolls": data_bw.roll_ids,
                           "bw_prior_of": str(base_model.path),
                           "bw_prior_upstream_digests":
                               upstream_digests(o["base_preset"])})
        model.save(Path(session_dir) / "model")
        md.append("### Model\n\nThe model + its B&W prior are in this session's "
                  "`model/` folder. To USE it: Results → *Adopt as stage preset…* "
                  "(an inversion stage preset whose `INVERSION_NN_MODEL` points at "
                  "it).\n")
    agg = {"median_total": runner._median([r["total"] for r in recs]),
           "median_base_total": runner._median([r["base_total"] for r in recs]),
           "median_delta": runner._median([r["delta"] for r in recs]),
           "frames_improved": sum(1 for r in recs if r["delta"] < 0),
           "frames_over_clip_budget": sum(1 for r in recs if r["over_clip"]),
           "clip_budget": clip_budget, "n_frames": len(recs),
           "scored": "out-of-fold (held-out B&W rolls)" if verdict else "in-sample"}
    if verdict:
        agg["verdict"] = "ADOPT" if verdict["adopt"] else "DO NOT ADOPT"
    per_roll = runner.per_roll_summary(recs, "total")
    out = {"method_desc": f"bw_prior({base_model.name}, base={o['base_preset']})",
           "prep_seconds": prep_s, "prep_seconds_by_roll": prep_by_roll,
           "trial_count": len(bextra["folds"]) + 1,
           "objective_initial": objective(base_recs, clip_budget),
           "objective_final": objective(recs, clip_budget),
           "trace": {"method": "nn_direct_bw_prior", "trials": 0, "improvements": []},
           "aggregate": agg, "per_roll": per_roll, "per_frame": recs,
           "verdict": verdict, "nn_direct": {"bw": bextra},
           "report_md": "\n".join(md)}
    if model is not None:
        out["stage_model_field"] = "INVERSION_NN_MODEL"
    return out


def main():
    ap = argparse.ArgumentParser(description="direct NN inversion trainer")
    ap.add_argument("--method", default="train",
                    choices=["train", "evaluate", "bw_prior", "refold"])
    ap.add_argument("--cv", action="store_true", help="leave-one-roll-out")
    ap.add_argument("--rolls", nargs="+")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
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
    sys.stdout.reconfigure(errors="replace")
    print(res["report_md"])
    print(json.dumps(res["aggregate"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
