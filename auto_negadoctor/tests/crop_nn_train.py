"""Train / cross-validate / evaluate the NN crop stage (specs/08_nn_crop.md).

The engine behind the calibration kind `crop_nn` (run_calibration.py wires it into
the shared runner as a TRAINER of the `crop` stage). Methods:

  train     train an ensemble of 1-D edge networks on the hand-drawn crops of the
            selected rolls. With `cross_validate`, first LEAVE-ONE-ROLL-OUT: per
            held-out roll, fit everything (feature scaling, the networks) on the
            OTHER rolls only and score the held-out roll against the base preset's
            own crop on the same frames -> the ADOPT / DON'T verdict. The
            final model (trained on ALL rolls) is written when not cross-validating,
            or with `cv_final_fit`.
  evaluate  score a saved model (`model` = name / folder / session) — or, with no
            model, the base preset's own crop alone — on the selected rolls. Needs
            no torch.

Scoring is the `crop` kind's metric (run_quality_tests.crop_overtrim on the export
pixels: content cut inside your crop = over-trim, holder/rebate left in = under-trim,
both as frame-area fractions; objective = over + W·under, W = containment_weight),
and the predicted crop goes through the SAME numpy code production runs
(crop_nn.CropModel), so held-out numbers are what a new roll will see.

The network (EdgeNet below; numpy mirror in crop_nn.forward): per edge profile
(statistics of every scan line, edge -> inward), a 1x1 conv, residual blocks of
[masked GroupNorm, GELU, dilated k=3 conv, masked GroupNorm, GELU, dropout, 1x1
conv], and a 1x1 conv to one logit per bin. Trained with cross-entropy against a
Gaussian (sigma_bins) around your crop line; the crop margin is the
W/(1+W)-quantile of the predicted distribution (crop_nn module doc).

CLI (stand-alone; normally run through run_calibration.py --config <crop_nn>):
  uv run python auto_negadoctor/tests/crop_nn_train.py --method train --cv
      [--rolls ...] [--set epochs=300 ...]
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR.parent.parent))   # repo root -> common
sys.path.insert(0, str(TESTS_DIR.parent))
sys.path.insert(0, str(TESTS_DIR))

import auto_negadoctor as an          # noqa: E402
import crop_nn                        # noqa: E402
import crop_nn_dataset                # noqa: E402
import run_quality_tests as rqt       # noqa: E402
from common.calibration import runner  # noqa: E402

DEFAULTS = crop_nn.TRAIN_DEFAULTS
TOLERANCE_DEFAULTS = crop_nn.TOLERANCE_DEFAULTS


def resolve_opts(fit):
    o = dict(DEFAULTS)
    o.update({k: v for k, v in fit.items() if k in DEFAULTS and v is not None
              and v != ""})
    tol = dict(TOLERANCE_DEFAULTS)
    tol.update({k: v for k, v in (fit.get("tolerances") or {}).items()
                if v is not None and v != ""})
    o["tolerances"] = tol
    o["dilations"] = tuple(int(v) for v in str(o["dilations"]).replace(" ", "")
                           .split(",") if v)
    if fit.get("method") == "evaluate" and o["model"]:
        meta = crop_nn.model_meta(o["model"])
        if not o["base_preset"]:
            o["base_preset"] = meta.get("base_preset") or ""
        o["mono"] = int(bool(meta.get("mono")))    # score it on what it reads
    o["base_preset"] = o["base_preset"] or an.DEFAULT_PRESET
    if o["device"] == "auto":
        o["device"] = _auto_device()
    for k in ("epochs", "batch_edges", "channels", "groups", "ensemble",
              "jitter_views", "seed", "mono"):
        o[k] = int(o[k])
    return o


def _auto_device():
    try:
        import torch
    except ImportError:       # evaluate needs no torch; train says so itself
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _net():
    """The torch half (tests/crop_nn_net.py) — only `train` needs it."""
    try:
        import crop_nn_net
    except ImportError as e:
        raise SystemExit("training the NN crop needs the optional torch stack — "
                         f"run `uv sync --group nn` ({e})")
    return crop_nn_net


def decision_quantile(tol):
    """The crop margin's quantile: tolerances.quantile, else W/(1+W) — the
    Bayes-optimal margin when leaving holder in costs W x cutting picture."""
    q = tol.get("quantile")
    if q not in (None, ""):
        return float(q)
    w = float(tol["containment_weight"])
    return w / (1.0 + w)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

class Data:
    """Every hand-cropped frame of the selected rolls (their profiles as the
    model reads them: grey ones for a MONO model). B&W rolls join only a mono
    model: a colour model is never run on B&W."""

    def __init__(self, datasets, log, mono=False):
        self.frames = []
        self.mono = bool(mono)
        for ds in datasets:
            if ds["bw"] and not self.mono:
                log(f"[crop-nn] roll {ds['roll']}: B&W — not used (a colour model "
                    "is never run on B&W; train with mono=1 to include it)")
                continue
            for fr in ds["frames"]:
                self.frames.append(dict(fr, roll=ds["roll"], bw=bool(ds["bw"])))
        self.n = len(self.frames)
        self.rolls = [f["roll"] for f in self.frames]
        self.roll_ids = list(dict.fromkeys(self.rolls))

    def profile(self, i, v, e):
        """Edge e's profile of frame i, view v (float32)."""
        return self.frames[i]["views"][v][e].astype(np.float32)

    def edge_items(self, idx, views):
        """Padded arrays for edges of frames `idx`: views 'all' (training: every
        jitter view) or 0 (scoring). -> X (N, C, L), M (N, L) bool, G (N,) target
        bin, plus (frame index, edge, view) per item."""
        # filled in place: a list of per-edge arrays + np.stack held X twice
        # (~1.5 GB each on 12 rolls' training folds)
        key = [(i, e, v) for i in idx
               for v in (range(len(self.frames[i]["views"])) if views == "all"
                         else [views])
               for e in range(4)]
        X = None
        M = np.zeros((len(key), crop_nn.MAX_BINS), bool)
        G = np.empty(len(key), np.float32)
        for k, (i, e, v) in enumerate(key):
            fr = self.frames[i]
            hc, wc = fr["canon"]
            p = crop_nn.edge_input(self.profile(i, v, e), e)
            if X is None:       # the channel count is the profile's (mono differs)
                X = np.zeros((len(key), p.shape[0], crop_nn.MAX_BINS), np.float32)
            L = p.shape[1]
            X[k, :, :L] = p
            M[k, :L] = True
            G[k] = fr["gt_margins"][e] * (wc, hc, wc, hc)[e]
        if X is None:
            X = np.zeros((0, crop_nn.N_INPUT, crop_nn.MAX_BINS), np.float32)
        return X, M, G, key


# ---------------------------------------------------------------------------
# Scoring — production's decision code on the cached profiles
# ---------------------------------------------------------------------------

def predict_frames(model, data, idx):
    """{frame index: the 4 edge distributions} (view 0 = production input)."""
    return {i: model.distributions([p.astype(np.float32)
                                    for p in data.frames[i]["views"][0]])
            for i in idx}


def _edge_errs(border, fr):
    h, w = fr["dims"]
    dims = (w, h, w, h)
    return [border[e] / dims[e] - fr["gt_margins"][e] for e in range(4)]


def score(data, idx, dists, quantile, use_wide, W, wide_min_p=0.05):
    """Per-frame records: the NN crop — production's ROLL decision
    (crop_nn.decide_roll over each roll's frames in `idx`: quantile, wide-rebate
    check, roll guards) — and the BASELINE crop (the base preset's own crop: its
    model's, or NO crop where it names none), both scored with the crop kind's
    metric. dists None = the baseline alone."""
    nn = {}
    if dists is not None:
        by_roll = {}
        for i in idx:
            by_roll.setdefault(data.rolls[i], []).append(i)
        for ii in by_roll.values():
            items = [{"dists": dists[i], "canon": data.frames[i]["canon"],
                      "dims_hw": tuple(data.frames[i]["dims"]),
                      "profiles": [p.astype(np.float32)
                                   for p in data.frames[i]["views"][0]]}
                     for i in ii]
            for i, res in zip(ii, crop_nn.decide_roll(items, quantile, wide_min_p,
                                                      use_wide)):
                nn[i] = res
    recs = []
    for i in idx:
        fr = data.frames[i]
        h, w = fr["dims"]
        base = tuple(fr["baseline"])
        if dists is None:
            border, info = base, {}
        else:
            border, info = nn[i]
            if border is None:          # degenerate, nothing to fall back on
                border = base
        s = rqt.crop_overtrim(border, fr["gt_rect"], w, h)
        b = rqt.crop_overtrim(base, fr["gt_rect"], w, h)
        cost = s["overtrim_area"] + W * s["undertrim_area"]
        bcost = b["overtrim_area"] + W * b["undertrim_area"]
        errs, berrs = _edge_errs(border, fr), _edge_errs(base, fr)
        recs.append({
            "roll": data.rolls[i], "stem": fr["stem"], "cost": cost,
            "overtrim_area": s["overtrim_area"], "undertrim_area": s["undertrim_area"],
            "contained": s["contained"], "max_edge_err": max(abs(v) for v in errs),
            "base_cost": bcost, "base_overtrim_area": b["overtrim_area"],
            "base_undertrim_area": b["undertrim_area"],
            "base_contained": b["contained"],
            "base_max_edge_err": max(abs(v) for v in berrs),
            "delta": cost - bcost, "edge_errs": [round(v, 5) for v in errs],
            "base_edge_errs": [round(v, 5) for v in berrs],
            "wide_guard": any(str(s_).startswith(("wide rebate", "nn (wide rebate)"))
                              for s_ in info.get("source", [])),
            "wide_rejected": any("unsupported" in str(s_)
                                 for s_ in info.get("source", [])),
            "deep_guard": any(str(s_).startswith("guard:")
                              for s_ in info.get("source", [])),
        })
    return recs


def _hb():
    import heldout_baseline
    return heldout_baseline


def _redecide(old, frames, W, use_wide):
    """A recorded held-out roll re-scored under TODAY's roll decision. A record
    from before the roll guard (no `deep_guard` key — sessions before
    2026-12-04) was decided without it; the margins it cut are recoverable
    (your crop + its signed edge errors), so the guard is re-applied to them:
    an edge cut > crop_nn.DEEP_TRIM_GUARD deeper than the roll's median takes
    the median. With `use_wide` (a colour model's wide-rebate check), an edge cut
    at a wide rebate band (crop_nn.wide_rebate on the frame's own profiles, the
    "nn (wide rebate)" rule of decide_roll) is exempt and kept out of the median.
    -> fold stats like the record's (objective, over / under-trim, violations,
    median edge error, guarded edges), or None when the record was decided with
    the guard already or its frames don't match."""
    if not old or all("deep_guard" in r for r in old):
        return None
    by = {fr["stem"]: fr for fr in frames}
    if len(old) != len(frames) or any(r.get("stem") not in by for r in old):
        return None
    rows = []
    for r in old:
        fr = by[r["stem"]]
        m = [fr["gt_margins"][e] + float(r["edge_errs"][e]) for e in range(4)]
        ex = [False] * 4
        if use_wide:
            hc, wc = fr["canon"]
            dims_c = (wc, hc, wc, hc)
            for e in range(4):
                d = crop_nn.wide_rebate(
                    np.asarray(fr["views"][0][e], dtype=np.float32), dims_c[e])
                ex[e] = d is not None and m[e] <= d + crop_nn.DEEP_TRIM_GUARD
        rows.append((fr, m, ex))
    med = []
    for e in range(4):
        v = [m[e] for _f, m, ex in rows if not ex[e]]
        med.append(float(np.median(v)) if v else None)
    tot = over = under = 0.0
    viol, guarded, errs = 0, 0, []
    for fr, m, ex in rows:
        for e in range(4):
            if (not ex[e] and med[e] is not None
                    and m[e] > med[e] + crop_nn.DEEP_TRIM_GUARD):
                m[e], guarded = med[e], guarded + 1
        h, w = fr["dims"]
        dims = (w, h, w, h)
        border = tuple(int(round(m[e] * dims[e])) for e in range(4))
        s = rqt.crop_overtrim(border, fr["gt_rect"], w, h)
        tot += s["overtrim_area"] + W * s["undertrim_area"]
        over += s["overtrim_area"]
        under += s["undertrim_area"]
        viol += 0 if s["contained"] else 1
        errs += [abs(v) for v in _edge_errs(border, fr)]
    return {"objective": tot, "total_overtrim_area": over,
            "total_undertrim_area": under, "containment_violations": viol,
            "median_edge_err": float(np.median(errs)) if errs else 0.0,
            "guarded_edges": guarded}


def _fold_baseline(fsess, rec, data, roll, W):
    """The base model's KEPT fold model for `roll` (trained without it) scored on
    the roll's CURRENT ground truth + upstream with its own decision (quantile,
    wide-rebate check) -> fold stats (_summ), or None when it can't read these
    profiles (mono vs colour)."""
    te = [i for i in range(data.n) if data.rolls[i] == roll]
    if not te:
        return None
    try:
        fm = crop_nn.CropModel.load(_hb().fold_model_dir(fsess, rec))
    except (OSError, ValueError, KeyError):
        return None
    if bool(fm.mono) != bool(data.mono):
        return None
    recs = score(data, te, predict_frames(fm, data, te), fm.quantile,
                 bool(fm.meta.get("wide_guard", True)) and not fm.mono, W,
                 float(fm.meta.get("wide_guard_min_p", 0.05)))
    return _summ(recs, W)


def _heldout_baselines(folds, base_cfg, bw_rolls, W, data=None, gt_now=None):
    """Where the base preset's crop model was TRAINED on a fold's roll, replace
    the fold's (in-sample) baseline with a held-out one: with `data`, its KEPT
    fold model for the roll scored on the roll's current ground truth (§,
    heldout_baseline.fold_source; fold["base_refold"]), else its own held-out
    result recorded in its training session (†) — only when that record covers
    the same number of frames at the same containment weight (the objective is
    a sum over frames). With `data`, a record from before the roll guard is
    re-scored under it (_redecide). A record of a roll whose ground truth
    changed since (`gt_now`, heldout_baseline.stale_reason) is not used.
    Returns [(roll, session, live objective)] of the † ones."""
    hb, subs, cache, fcache = _hb(), [], {}, {}
    for f in folds:
        try:
            m, _why = an.crop_model_for(base_cfg, f["roll"] in bw_rolls)
        except (OSError, ValueError):
            m = None
        if m is None:
            continue
        key = str(m.path)
        if data is not None:
            if key not in fcache:
                fcache[key] = hb.fold_source(m, "crop_nn")
            fsess, frec = fcache[key]
            fr_ = frec.get(f["roll"])
            got = (_fold_baseline(fsess, fr_, data, f["roll"], W)
                   if fr_ is not None else None)
            if got is not None:
                live = f["base_objective"]
                f["base_objective_insample"] = live
                for k in ("objective", "total_overtrim_area", "total_undertrim_area",
                          "containment_violations", "median_edge_err"):
                    f["base_" + k] = got[k]
                f["base_from"] = f["base_refold"] = fsess
                f["base_refold_live"] = f"{live:.4f}"
                f.pop("base_stale", None)
                continue
        if key not in cache:
            cache[key] = hb.recorded(m, "crop_nn")
        sess, rec = cache[key]
        r = rec.get(f["roll"])
        if (r is None or r.get("n") != f["n"]
                or abs(float(r.get("containment_weight", W)) - W) > 1e-9):
            continue
        why = hb.stale_reason(r, f["roll"], (gt_now or {}).get(f["roll"]), m)
        if why:
            f["base_stale"] = f"{sess}: {why}"
            continue
        live = f["base_objective"]
        f["base_objective_insample"] = live
        src = r
        if data is not None:
            frames = [fr for fr, rl in zip(data.frames, data.rolls)
                      if rl == f["roll"]]
            red = _redecide(hb.frame_records(sess, f["roll"]), frames, W,
                                bool(m.meta.get("wide_guard", True)) and not m.mono)
            if red is not None:
                f["base_objective_recorded"] = r["objective"]
                f["base_guarded_edges"] = red["guarded_edges"]
                src = red
        for k in ("objective", "total_overtrim_area", "total_undertrim_area",
                  "containment_violations", "median_edge_err"):
            f["base_" + k] = src[k]
        f["base_from"] = sess
        subs.append((f["roll"], sess, f"{live:.4f}"))
    return subs


def _summ(recs, W):
    def tot(k):
        return float(sum(r[k] for r in recs))
    errs = np.abs([e for r in recs for e in r["edge_errs"]]) if recs else np.zeros(1)
    berrs = (np.abs([e for r in recs for e in r["base_edge_errs"]])
             if recs else np.zeros(1))
    return {
        "n": len(recs),
        "objective": tot("cost"), "base_objective": tot("base_cost"),
        "total_overtrim_area": tot("overtrim_area"),
        "total_undertrim_area": tot("undertrim_area"),
        "base_total_overtrim_area": tot("base_overtrim_area"),
        "base_total_undertrim_area": tot("base_undertrim_area"),
        "containment_violations": sum(1 for r in recs if not r["contained"]),
        "base_containment_violations": sum(1 for r in recs if not r["base_contained"]),
        "frames_improved": sum(1 for r in recs if r["delta"] < -1e-12),
        "frames_worse": sum(1 for r in recs if r["delta"] > 1e-12),
        "median_edge_err": float(np.median(errs)),
        "p90_edge_err": float(np.percentile(errs, 90)),
        "max_edge_err": float(errs.max()),
        "base_median_edge_err": float(np.median(berrs)),
        "base_p90_edge_err": float(np.percentile(berrs, 90)),
        "base_max_edge_err": float(berrs.max()),
        "edges_over_half_pct": int((errs > 0.005).sum()),
        "base_edges_over_half_pct": int((berrs > 0.005).sum()),
        "containment_weight": W,
    }


def _pct(v):
    return f"{100.0 * v:.2f}%"


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------

def train(rolls, config, session_dir=None, log=print):
    """Run one crop_nn session. Returns the runner's results dict (+ a
    `report_md` body); writes the model to session_dir/model when one is trained
    and asks the runner for a fitted_stage.json (`stage_model_field`)."""
    fit = config.get("fit") or {}
    refold = None
    if fit.get("method") == "refold":
        # rebuild a recorded session's fold models: its own options + base preset,
        # the ground truth as it was then (heldout_baseline "KEPT FOLD MODELS")
        refold, fit, rolls = _hb().refold_setup(fit, "crop_nn")
        config["rolls"] = [r["id"] for r in rolls]
        config["gt_as_of"] = json.loads((refold / "config.json").read_text(
            encoding="utf-8"))["created"]
        log(f"[crop-nn] refold {refold.name}: its options + base preset "
            f"{fit.get('base_preset')!r}, ground truth as of {config['gt_as_of']}")
    method = fit.get("method", "train")
    cv = bool(fit.get("cross_validate"))
    o = resolve_opts(fit)
    W = float(o["tolerances"]["containment_weight"])
    q = decision_quantile(o["tolerances"])
    base_cfg = an._tuning.load(o["base_preset"])
    # the model's own wide-rebate check (colour models only: a mono profile
    # carries no hue)
    use_wide = bool(o["wide_guard"]) and not bool(o["mono"])
    wmp = float(o["wide_guard_min_p"])
    t_prep = time.perf_counter()
    prep_by_roll, datasets = {}, []
    for r in rolls:
        t0 = time.perf_counter()
        datasets.append(crop_nn_dataset.load_roll(r, o["base_preset"],
                                                  o["jitter_views"], log,
                                                  mono=bool(o["mono"])))
        prep_by_roll[r["id"]] = round(time.perf_counter() - t0, 2)
    data = Data(datasets, log, o["mono"])
    gt_now = _hb().gt_digests(rolls, "crop_nn")     # stale-baseline check
    if data.n == 0:
        raise ValueError("no hand-cropped frames on the selected rolls"
                         + ("" if o["mono"] else " (B&W rolls need mono=1)"))
    prep_s = round(time.perf_counter() - t_prep, 2)
    log(f"[crop-nn] {data.n} hand-cropped frames over {len(data.roll_ids)} "
        f"roll(s); margin = {q:.3f}-quantile (containment weight {W:g}); "
        f"device {o['device']}")

    all_idx = list(range(data.n))
    bw_rolls = sorted({fr["roll"] for fr in data.frames if fr.get("bw")})
    base_recs = score(data, all_idx, None, q, use_wide, W, wmp)
    obj_init = _summ(base_recs, W)["objective"]
    md = [f"## NN crop — {method}{' + leave-one-roll-out CV' if cv else ''}\n",
          f"- base preset: `{o['base_preset']}` (its vignette + film base feed the "
          "profiles; its OWN crop is the baseline — its crop model where it names "
          "one (CROP_NN_MODEL, B&W: CROP_NN_MODEL_BW), else no crop)",
          f"- decision: margin = the {q:.3f}-quantile of each edge's predicted "
          f"distribution (containment weight W = {W:g}"
          + (", quantile set explicitly" if o["tolerances"].get("quantile")
             not in (None, "") else " → W/(1+W)") + ")"
          + ("; wide-rebate check ON (crop_nn.wide_rebate: a solid base-coloured "
             "band past the holder, kept when the NN gives it ≥ "
             f"{o['wide_guard_min_p']:g} probability)"
             if use_wide else "; wide-rebate check off")
          + f"; roll guard: an edge cut > {crop_nn.DEEP_TRIM_GUARD:g} deeper than the "
          "roll's median takes the median",
          f"- network: {o['channels']} channels, dilations {list(o['dilations'])}, "
          f"GroupNorm {o['groups']}, dropout {o['dropout']}, ensemble "
          f"{o['ensemble']}; inputs {crop_nn.N_INPUT} channels x up to "
          f"{crop_nn.MAX_BINS} bins"
          + ("; MONO (reads frames in grey — crops B&W too)"
             if o["mono"] else ""),
          f"- training: {o['epochs']} epochs, batch {o['batch_edges']} edges, AdamW "
          f"lr {o['lr']} wd {o['weight_decay']}, target sigma {o['sigma_bins']} "
          f"bins, {o['jitter_views']} film-base jitter view(s), device {o['device']}",
          "- scoring: the crop kind's metric (export px; over-trim + W·under-trim, "
          "frame-area fractions) vs the baseline (the base preset's own crop)"
          + (f"; a MONO model's verdict is judged on the B&W rolls "
             f"({', '.join(bw_rolls)}) — it is adopted as their crop"
             if o["mono"] and bw_rolls else ""), ""]
    model, recs, verdict, extra = None, None, None, {}
    n_nets = 0

    if method == "evaluate":
        if o["model"]:
            model = crop_nn.CropModel.load(o["model"])
            if o["tolerances"].get("quantile") in (None, ""):
                q = model.quantile
            if fit.get("wide_guard_min_p") in (None, ""):
                wmp = float(model.meta.get("wide_guard_min_p", wmp))
            recs = score(data, all_idx, predict_frames(model, data, all_idx), q,
                         bool(model.meta.get("wide_guard", True)) and not model.mono,
                         W, wmp)
            md.append(f"Evaluated model `{model.path}` (in-sample if these rolls "
                      "were in its training set).\n")
        else:
            recs = base_recs
            md.append("No model given — evaluated the BASELINE crop alone.\n")
    elif method == "train":
        if cv:
            if len(data.roll_ids) < 2:
                raise ValueError("cross-validation needs >= 2 rolls")
            oof, folds, oof_dists = [None] * data.n, [], {}
            # a MONO model only ever crops B&W rolls and its verdict is judged on
            # them, so only they are held out (2026-12-09, user: "Shouldn't it
            # apply just to bw rolls?"); every fold still TRAINS on all the other
            # rolls, colour ones in grey (the holder / rebate / gap edges look the
            # same on any film). Holding out the colour rolls too cost ~2 h per
            # chain for scores nothing used.
            cv_rolls = ([r for r in data.roll_ids if r in bw_rolls]
                        if o["mono"] and bw_rolls else list(data.roll_ids))
            held_idx = [i for i in all_idx if data.rolls[i] in cv_rolls]
            if len(cv_rolls) < len(data.roll_ids):
                log(f"[crop-nn] MONO: holding out only the B&W rolls "
                    f"({', '.join(cv_rolls)}); the colour rolls train every fold")
            for k, held in enumerate(cv_rolls, 1):
                tr = [i for i in all_idx if data.rolls[i] != held]
                te = [i for i in all_idx if data.rolls[i] == held]
                log(f"[crop-nn] fold {k}/{len(cv_rolls)}: hold out {held} "
                    f"({len(te)} frames), train on {len(tr)}")
                m = _net().build_model(data, tr, o, q, log, f" fold {k}")
                n_nets += o["ensemble"]
                d = predict_frames(m, data, te)
                oof_dists.update(d)
                fr = score(data, te, d, q, use_wide, W, wmp)
                for i, r in zip(te, fr):
                    oof[i] = r
                s = _summ(fr, W)
                s["roll"] = held
                s["gt_digest"] = gt_now.get(held)
                if session_dir is not None:
                    # kept: a later verdict scores it on the roll's ground truth
                    # of THEN (heldout_baseline "KEPT FOLD MODELS")
                    m.meta.update({"fold_held_out": held, "base_preset":
                                   o["base_preset"], "trained_on_rolls":
                                   [r for r in data.roll_ids if r != held]})
                    m.save(_hb().fold_dir(session_dir, held))
                    s["fold_model"] = f"{_hb().FOLDS_DIR}/{held}"
                folds.append(s)
                log(f"[crop-nn] fold {k}: held-out crop objective "
                    f"{s['base_objective']:.4f} (baseline) -> {s['objective']:.4f} "
                    f"(NN); violations {s['base_containment_violations']} -> "
                    f"{s['containment_violations']}")
            recs = [oof[i] for i in held_idx]
            # on rolls the base model was trained on, its baseline is its own
            # held-out result (heldout_baseline), not an in-sample score
            subs = _heldout_baselines(folds, base_cfg, bw_rolls, W, data, gt_now)
            for f in folds:
                if f.get("base_refold"):
                    log(f"[crop-nn] {f['roll']}: baseline = the base model's fold "
                        f"model from {f['base_refold']} on today's ground truth: "
                        f"{f['base_objective']:.4f} (live in-sample "
                        f"{f['base_refold_live']})")
            for roll, sess, live in subs:
                f = next(f for f in folds if f["roll"] == roll)
                red = ("" if "base_objective_recorded" not in f else
                       f"; recorded {f['base_objective_recorded']:.4f} before the "
                       f"roll guard, re-scored under it: {f['base_objective']:.4f}, "
                       f"{f['base_guarded_edges']} edge(s) guarded")
                log(f"[crop-nn] {roll}: baseline = the base model's held-out "
                    f"result from {sess} (live in-sample {live}{red})")
            # a mono model becomes the B&W rolls' crop: judged on them
            judged = ([f for f in folds if f["roll"] in bw_rolls]
                      if o["mono"] and bw_rolls else folds)
            wins = sum(1 for f in judged if f["objective"] < f["base_objective"])
            need = math.ceil(0.75 * len(judged))
            tot, btot = (sum(f["objective"] for f in judged),
                         sum(f["base_objective"] for f in judged))
            adopt = wins >= need and tot < btot
            verdict = {"adopt": adopt, "wins": wins, "folds": len(judged),
                       "needed": need, "objective": tot, "base_objective": btot,
                       "judged_rolls": [f["roll"] for f in judged]}
            extra["folds"] = folds
            md.append("### Leave-one-roll-out (each roll scored by a model that "
                      "never saw it)\n")
            if len(cv_rolls) < len(data.roll_ids):
                md.append("A MONO model crops only B&W rolls, so only they are held "
                          "out; the colour rolls (in grey) train every fold.\n")
            md.append("| held-out roll | frames | baseline objective | NN objective "
                      "| Δ | over-trim (NN / baseline) | under-trim (NN / baseline)"
                      " | violations (NN / baseline) | median edge error (NN / "
                      "baseline) |")
            md.append("|---|---|---|---|---|---|---|---|---|")
            for f in folds:
                md.append(
                    f"| {f['roll']} | {f['n']} | {f['base_objective']:.4f}"
                    f"{_hb().mark(f)} | "
                    f"{f['objective']:.4f} | {f['objective'] - f['base_objective']:+.4f}"
                    f" | {f['total_overtrim_area']:.4f} / "
                    f"{f['base_total_overtrim_area']:.4f} | "
                    f"{f['total_undertrim_area']:.4f} / "
                    f"{f['base_total_undertrim_area']:.4f} | "
                    f"{f['containment_violations']} / "
                    f"{f['base_containment_violations']} | "
                    f"{_pct(f['median_edge_err'])} / {_pct(f['base_median_edge_err'])} |")
            md.append("")
            md += _hb().note_lines(subs)
            md += _hb().refold_lines(folds)
            md += _hb().stale_lines(folds)
            red = [f for f in folds if "base_objective_recorded" in f]
            if red:
                md.append("Recorded before the roll guard (2026-12-04), so "
                          "re-scored under today's roll decision from its recorded "
                          "margins: " + "; ".join(
                              f"{f['roll']} {f['base_objective_recorded']:.4f} → "
                              f"{f['base_objective']:.4f} ({f['base_guarded_edges']} "
                              "edge(s) guarded)" for f in red) + "\n")
            md.append(f"**Verdict:{'ADOPT' if adopt else 'DO NOT ADOPT'}** — NN "
                      f"better on {wins}/{len(judged)} held-out "
                      f"{'B&W ' if judged is not folds else ''}rolls (needs {need}); "
                      f"total held-out objective {tot:.4f} vs baseline "
                      f"{btot:.4f} ({(tot - btot) / max(btot, 1e-12):+.0%}).\n")
            # how the decision quantile trades the two errors (informational: the
            # session uses the fixed q above — picking q here would flatter it)
            md.append("Held-out objective at other decision quantiles (diagnostic; "
                      "not used to pick anything):\n")
            md.append("| quantile | objective | over-trim | under-trim | violations |")
            md.append("|---|---|---|---|---|")
            for qq in sorted({0.5, 0.7, 0.8, q, 0.9, 0.95}):
                ss = _summ(score(data, held_idx, oof_dists, qq, use_wide, W, wmp), W)
                md.append(f"| {qq:.3f}{' (used)' if abs(qq - q) < 1e-9 else ''} | "
                          f"{ss['objective']:.4f} | {ss['total_overtrim_area']:.4f} | "
                          f"{ss['total_undertrim_area']:.4f} | "
                          f"{ss['containment_violations']} |")
            md.append("")
        if not cv or fit.get("cv_final_fit"):
            log(f"[crop-nn] final model: training on ALL {data.n} frames")
            model = _net().build_model(data, all_idx, o, q, log, " final")
            n_nets += o["ensemble"]
            if not cv:
                recs = score(data, all_idx, predict_frames(model, data, all_idx), q,
                             use_wide, W, wmp)
                md.append("Scores below are IN-SAMPLE (the model trained on these "
                          "frames) — run with cross-validation for the honest "
                          "unseen-roll estimate.\n")
    else:
        raise ValueError(f"unknown crop_nn method {method!r} (train / evaluate / "
                         "refold)")
    reproduced = None
    if refold is not None:
        reproduced = _hb().reproduction(refold, "crop_nn", "objective",
                                        extra.get("folds") or [])
        md[:0] = _hb().reproduction_lines(reproduced, config["gt_as_of"])
        log(f"[crop-nn] refold {refold.name}: ground truth "
            f"{'the same' if reproduced['gt_match'] else 'NOT the same'}; max "
            f"|recorded - rebuilt| {reproduced['max_abs_diff']}")

    agg = _summ(recs, W)
    if cv and method == "train" and any(f.get("base_from") for f in folds):
        # the baseline totals = the verdict's (held-out where substituted); the
        # per-frame records keep the live in-sample baseline, which the edge-error
        # table below still shows (no per-edge held-out record exists)
        agg["base_objective_insample"] = agg["base_objective"]
        for k in ("objective", "total_overtrim_area", "total_undertrim_area",
                  "containment_violations"):
            v = sum(f["base_" + k] for f in folds)
            agg["base_" + k] = int(v) if k == "containment_violations" else float(v)
        agg["base_heldout_rolls"] = [f["roll"] for f in folds if f.get("base_from")]
        obj_init = agg["base_objective"]
    md.append("### Edge errors (|crop line − your line|, fraction of the edge's "
              "dimension)\n")
    if cv and method == "train" and any(f.get("base_from") for f in folds):
        md.append("(The baseline row here is the base model's LIVE score — "
                  "in-sample on the † / § rolls.)\n")
    md.append("| | median | p90 | max | edges > 0.5% |")
    md.append("|---|---|---|---|---|")
    md.append(f"| baseline | {_pct(agg['base_median_edge_err'])} | "
              f"{_pct(agg['base_p90_edge_err'])} | {_pct(agg['base_max_edge_err'])} | "
              f"{agg['base_edges_over_half_pct']} |")
    md.append(f"| NN | {_pct(agg['median_edge_err'])} | {_pct(agg['p90_edge_err'])} | "
              f"{_pct(agg['max_edge_err'])} | {agg['edges_over_half_pct']} |")
    md.append("")
    guarded = [r for r in recs if r.get("wide_guard")]
    if guarded:
        md.append("Wide-rebate check (a deliberately scanned rebate band) on: "
                  + ", ".join(f"{r['roll']}/{r['stem']}" for r in guarded) + "\n")
    rejected = [r for r in recs if r.get("wide_rejected")]
    if rejected:
        md.append("Wide-rebate check found a band the network gave < "
                  "wide_guard_min_p support on (not used): "
                  + ", ".join(f"{r['roll']}/{r['stem']}" for r in rejected) + "\n")
    deep = [r for r in recs if r.get("deep_guard")]
    if deep:
        md.append("Roll guard (an edge cut far deeper than the roll's median) on: "
                  + ", ".join(f"{r['roll']}/{r['stem']}" for r in deep) + "\n")

    if model is not None and session_dir is not None and method == "train":
        model.meta.update({
            "base_preset": o["base_preset"],
            "upstream_digests": {s: an._tuning.stage_digest(base_cfg, s)
                                 for s in ("vignette", "film_base")},
            "trained_on_rolls": data.roll_ids, "n_frames": data.n,
            "git_commit": config.get("git_commit"), "created": config.get("created"),
            "verdict": verdict,
            "train_options": {k: (list(v) if isinstance(v, tuple) else v)
                              for k, v in o.items()},
        })
        model.save(Path(session_dir) / "model")
        md.append("### Model\n\nWritten to this session's `model/` folder, and "
                  "`fitted_stage.json` = the base preset's crop stage with "
                  "`CROP_NN_MODEL` pointing at it. To USE it: calibration manager → "
                  "Results → *Adopt as stage preset…* (copies the model to "
                  "`presets/stages/crop/<name>/` and writes "
                  "`presets/stages/crop/<name>.json`), then pick a preset that uses "
                  "that crop stage.\n")

    agg["scored"] = ("out-of-fold (held-out)" if (method == "train" and cv)
                     else "in-sample" if method == "train" else method)
    agg["quantile"] = q
    if verdict:
        agg["verdict"] = "ADOPT" if verdict["adopt"] else "DO NOT ADOPT"
    per_roll = runner.per_roll_summary(recs, "cost")
    for rid, s in per_roll.items():
        rr = [r for r in recs if r["roll"] == rid]
        s["base_cost_total"] = float(sum(r["base_cost"] for r in rr))
        s["cost_total"] = float(sum(r["cost"] for r in rr))
    if refold is not None:
        desc = f"refold({refold.name}, base={o['base_preset']})"
    elif method == "train":
        desc = (f"train{'+cv' if cv else ''}(epochs={o['epochs']}, "
                f"ensemble={o['ensemble']}, ch={o['channels']}, q={q:.3f}, "
                f"base={o['base_preset']})")
    else:
        desc = f"evaluate({o['model'] or 'baseline'}, base={o['base_preset']})"
    out = {
        "method_desc": desc,
        "prep_seconds": prep_s, "prep_seconds_by_roll": prep_by_roll,
        "trial_count": n_nets, "objective_initial": obj_init,
        "objective_final": agg["objective"],
        "trace": {"method": f"crop_nn_{method}", "trials": n_nets,
                  "improvements": []},
        "aggregate": agg, "per_roll": per_roll, "per_frame": recs,
        "verdict": verdict, "crop_nn": extra, "report_md": "\n".join(md),
    }
    if reproduced is not None:
        out["reproduces"] = refold.name
        out["reproduction"] = reproduced
    if model is not None and session_dir is not None and method == "train":
        # a mono model is adopted as the B&W rolls' crop (the colour model stays);
        # set CROP_NN_MODEL to it as well to use it on colour too
        out["stage_model_field"] = "CROP_NN_MODEL_BW" if o["mono"] else "CROP_NN_MODEL"
    return out


def main():
    ap = argparse.ArgumentParser(description="NN crop trainer (stand-alone)")
    ap.add_argument("--method", default="train",
                    choices=["train", "evaluate", "refold"])
    ap.add_argument("--cv", action="store_true", help="leave-one-roll-out")
    ap.add_argument("--rolls", nargs="+")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override any option, e.g. epochs=300 or "
                         "containment_weight=5 (tolerances too)")
    args = ap.parse_args()
    rolls = rqt.discover_rolls(gt="crop")
    if args.rolls:
        rolls = [r for r in rolls if r["id"] in set(args.rolls)]
    fit = {"method": args.method, "cross_validate": args.cv, "tolerances": {}}
    for kv in args.set:
        k, v = kv.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        (fit["tolerances"] if k in TOLERANCE_DEFAULTS else fit)[k] = v
    res = train(rolls, {"fit": fit})
    sys.stdout.reconfigure(errors="replace")
    print(res["report_md"])
    print(json.dumps(res["aggregate"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
