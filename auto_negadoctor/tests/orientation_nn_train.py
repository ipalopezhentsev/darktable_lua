"""Train / cross-validate / evaluate the NN orientation model
(specs/11_nn_orientation.md).

The engine behind the calibration kind `orientation_nn` (run_calibration.py wires
it into the shared runner as a TRAINER of the `orientation` stage). Methods:

  train     fit the classifier (+ its prior weight) on the approved orientation
            of every frame of the selected rolls. With `cross_validate`, first
            LEAVE-ONE-ROLL-OUT: per held-out roll, fit everything on the OTHER
            rolls only and score the held-out roll's frames against the base
            preset's own suggestions (its orientation model; none = every frame
            as exported) -> the ADOPT / DON'T verdict (fewer wrong turns). Each
            fold's model is kept (folds/<roll>/). The final model (trained on
            ALL rolls) is written when not cross-validating, or with
            `cv_final_fit`.
  evaluate  score a saved model (`model` = name / folder / session) — or, with
            no model, the baseline alone — on the selected rolls.
  refold    rebuild a recorded cross-validated session's fold models on the
            ground truth it had (heldout_baseline "KEPT FOLD MODELS").

No torch: the features come from the frozen backbone through OpenCV's dnn
(orientation_nn.Backbone), exactly as in production, and the classifier is
sklearn's logistic regression, run by orientation_nn in numpy. Held-out numbers
are production's numbers on the approved pictures.

Samples: each frame's APPROVED picture (orientation_nn_dataset: the `shown`
record's params + crop, small) turned upright, then turned 0 / 90 / 180 / 270°
— four samples with known answers. A frame is scored as exported: the four
turns of the export vote, the prior is added, the most likely turn must be the
approved one.

CLI (stand-alone; normally run through run_calibration.py --config <orientation_nn>):
  uv run python auto_negadoctor/tests/orientation_nn_train.py --method train --cv
      [--rolls ...] [--set C=0.05 ...]
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR.parent.parent))   # repo root -> common
sys.path.insert(0, str(TESTS_DIR.parent))
sys.path.insert(0, str(TESTS_DIR))

import auto_negadoctor as an          # noqa: E402
import orientation_nn as on           # noqa: E402
import orientation_nn_dataset as ond  # noqa: E402
from common import orientation as ori  # noqa: E402

KEY = "orientation_nn"            # results key + heldout_baseline key
DEFAULTS = on.TRAIN_DEFAULTS
FEAT_DIR = ond.CACHE_DIR / "features"
ANSWER = np.array(on.ANSWER)


def resolve_opts(fit):
    o = dict(DEFAULTS)
    o.update({k: v for k, v in fit.items() if k in DEFAULTS and v is not None
              and v != ""})
    if not o["base_preset"] and fit.get("method") == "evaluate" and o["model"]:
        o["base_preset"] = on.model_meta(o["model"]).get("base_preset") or ""
    o["base_preset"] = o["base_preset"] or an.DEFAULT_PRESET
    o["C"] = float(o["C"])
    o["mirrors"] = int(o["mirrors"])
    if o["mirrors"] not in (1, 2):
        raise ValueError(f"mirrors must be 1 or 2, not {o['mirrors']}")
    o["prior_alpha"] = float(o["prior_alpha"])
    o["flag_below"] = float(o["flag_below"])
    return o


def _hb():
    import heldout_baseline
    return heldout_baseline


# ---------------------------------------------------------------------------
# Data: the approved pictures (orientation_nn_dataset) + their backbone features
# ---------------------------------------------------------------------------

def load_data(rolls, log=print):
    """Per roll: {roll, stems, q (approved clockwise quarters), bw, marked, ds,
    src (the discover_rolls dict)}. A frame approved MIRRORED (no quarter turn
    reaches it) is left out."""
    data = []
    for r in rolls:
        ds = ond.load_roll(r, log)
        keep = [i for i, t in enumerate(ds["turns"])
                if ori.quarter_turns(t) is not None]
        if len(keep) < len(ds["turns"]):
            log(f"[orientation-nn] {r['id']}: {len(ds['turns']) - len(keep)} "
                "frame(s) approved mirrored — not used (the model turns, it "
                "doesn't mirror)")
        if not keep:
            continue
        data.append({
            "roll": r["id"], "src": r, "ds": ds, "keep": keep,
            "stems": [ds["stems"][i] for i in keep],
            "q": np.array([ori.quarter_turns(ds["turns"][i]) for i in keep]),
            "bw": [bool(ds["bw"][i]) for i in keep],
            "marked": [bool(ds["marked"][i]) for i in keep]})
    return data


def _feat_key(d, bb, mirror):
    h = hashlib.sha256()
    h.update(f"{ond._cache_key(d['src'])}|{bb.sha256}|fv{on.FEATURE_VERSION}|"
             f"{on.INPUT_SHORT}x{on.INPUT_LONG}|g{on.POOL_GRID}|m{mirror}".encode())
    return h.hexdigest()[:16]


class Features:
    """Backbone features of each roll's upright pictures, cached in memory and
    in tests/nn_cache/orientation/features/ (keyed by the dataset, the backbone
    file's SHA-256 and the input settings). F(d, backbone) = [frames, mirrors,
    4 views, dim]; view q = the upright picture turned q quarters clockwise,
    mirror 1 = of its mirror image."""

    def __init__(self, log=print):
        self.log = log
        self.mem = {}

    def get(self, d, backbone, mirrors=1):
        bb = on.get_backbone(backbone["file"], backbone.get("sha256"))
        out = []
        for m in range(mirrors):
            k = (d["roll"], bb.sha256, m)
            if k not in self.mem:
                self.mem[k] = self._load(d, bb, m)
            out.append(self.mem[k][d["keep"]])
        return np.stack(out, axis=1)

    def _load(self, d, bb, m):
        key = _feat_key(d, bb, m)
        FEAT_DIR.mkdir(parents=True, exist_ok=True)
        path = FEAT_DIR / f"{d['roll']}__m{m}__{key}.npz"
        n = len(d["ds"]["upright"])
        if path.is_file():
            with np.load(path) as z:
                F = z["F"]
            if len(F) == n:
                return F
        t0 = time.perf_counter()
        ups = d["ds"]["upright"]
        F = np.stack([bb.view_features(np.ascontiguousarray(u[:, ::-1]) if m else u)
                      for u in ups])
        for old in FEAT_DIR.glob(f"{d['roll']}__m{m}__*.npz"):
            old.unlink()
        np.savez(path, F=F)
        self.log(f"[orientation-nn] {d['roll']}: backbone features of {n} frames"
                 f"{' (mirrored)' if m else ''} in {time.perf_counter() - t0:.1f} s")
        return F


def export_views(F, i, q):
    """[4, dim] features of frame i's EXPORT turned 0..3 quarters, from its
    upright views: the export needs q quarters, so the export turned r = the
    upright turned r - q."""
    return F[i, 0][[(r - q) % 4 for r in range(4)]]


# ---------------------------------------------------------------------------
# The classifier (sklearn) -> orientation_nn.OrientationModel (numpy)
# ---------------------------------------------------------------------------

def fit_head(X, y, C):
    """StandardScaler + multinomial logistic regression -> the numpy weights
    orientation_nn reads (float32, as saved)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(X), y)
    assert list(lr.classes_) == [0, 1, 2, 3], lr.classes_
    return {"mean": sc.mean_.astype(np.float32), "scale": sc.scale_.astype(np.float32),
            "coef": lr.coef_.astype(np.float32),
            "intercept": lr.intercept_.astype(np.float32)}


def train_samples(parts, mirrors):
    """(X, y) from [(F, idx)]: each frame's upright views (+ its mirror's),
    labelled with the quarters each view needs back."""
    X = np.concatenate([F[idx][:, :mirrors].reshape(-1, F.shape[-1])
                        for F, idx in parts])
    n = sum(len(idx) for _F, idx in parts)
    return X, np.tile(ANSWER, n * mirrors)


def _head_model(parts, o, backbone):
    X, y = train_samples(parts, o["mirrors"])
    meta = {"kind": on.MODEL_KIND, "feature_version": on.FEATURE_VERSION,
            "backbone": backbone, "flag_below": o["flag_below"]}
    return on.OrientationModel(meta, fit_head(X, y, o["C"]))


def export_lp(model, F, q):
    """[n, 4] log p(the export needs h quarters) of a roll's frames, before the
    prior."""
    return np.array([on.export_logp(model.view_logp(export_views(F, i, q[i])))
                     for i in range(len(q))])


def pick_weight(lp, pri, q):
    """The prior weight with the fewest errors (ties: closest to 1 = plain
    Bayes), and the error count of every weight tried."""
    errs = {w: int(((lp + w * pri).argmax(1) != q).sum()) for w in on.PRIOR_GRID}
    return min(on.PRIOR_GRID, key=lambda w: (errs[w], abs(w - 1.0))), errs


def build_model(train, feats, o, log=print, tag=""):
    """The model trained on the rolls `train` (load_data dicts): the classifier
    on all their frames, the prior from their approved turns, the prior weight
    from a leave-one-roll-out inside them."""
    backbone = _backbone_ref()
    F = {d["roll"]: feats.get(d, backbone, o["mirrors"]) for d in train}
    model = _head_model([(F[d["roll"]], np.arange(len(d["q"]))) for d in train],
                        o, backbone)
    q_all = np.concatenate([d["q"] for d in train])
    model.prior = on.prior_logp(q_all, o["prior_alpha"])
    weight, errs = 1.0, {}
    if len(train) >= 2:
        lp, pri, qs = [], [], []
        for held in train:
            rest = [d for d in train if d is not held]
            m = _head_model([(F[d["roll"]], np.arange(len(d["q"]))) for d in rest],
                            o, backbone)
            lp.append(export_lp(m, F[held["roll"]], held["q"]))
            pri.append(np.tile(on.prior_logp(np.concatenate([d["q"] for d in rest]),
                                             o["prior_alpha"]), (len(held["q"]), 1)))
            qs.append(held["q"])
        weight, errs = pick_weight(np.concatenate(lp), np.concatenate(pri),
                                   np.concatenate(qs))
    model.prior_weight = weight
    model.meta.update({
        "prior_logp": [float(v) for v in model.prior], "prior_weight": weight,
        "prior_alpha": o["prior_alpha"], "prior_weight_errors": errs,
        "turn_counts": np.bincount(q_all, minlength=4).tolist(),
        "C": o["C"], "mirrors": o["mirrors"],
        "input": {"long_side": on.LONG_SIDE, "short": on.INPUT_SHORT,
                  "long": on.INPUT_LONG, "pool_grid": on.POOL_GRID}})
    log(f"[orientation-nn]{tag}: {len(q_all)} frames of {len(train)} roll(s), "
        f"prior weight {weight:g}")
    return model


def _backbone_ref():
    p = on.backbone_path(on.DEFAULT_BACKBONE + ".onnx")
    bb = on.get_backbone(p.name)
    return {"file": p.name, "sha256": bb.sha256}


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def predict_roll(model, d, feats):
    """[suggestion dict] of a roll's frames by `model` (on its own backbone)."""
    F = feats.get(d, model.meta["backbone"], 1)
    return [model.predict_features(export_views(F, i, d["q"][i]))
            for i in range(len(d["q"]))]


def base_model_of(preset, log=print):
    """(the base preset's orientation model or None, a note)."""
    cfg = an._tuning.load(preset)
    name = cfg.ORIENTATION_NN_MODEL
    if not name:
        return None, "the base preset names no orientation model: baseline = " \
                     "every frame as exported"
    try:
        return on.OrientationModel.load(name), f"the base preset's model `{name}`"
    except (OSError, ValueError, KeyError) as e:
        log(f"[orientation-nn] the base preset's model {name!r} can't load ({e}) — "
            "baseline = every frame as exported")
        return None, f"the base preset's model `{name}` can't load ({e}): baseline " \
                     "= every frame as exported"


def score_roll(d, sugg, base):
    """Per-frame records of one roll: the model's suggestions `sugg` (None =
    the baseline alone) vs the approved turns; `base` = the baseline's
    suggested quarters per frame."""
    recs = []
    for i, stem in enumerate(d["stems"]):
        q = int(d["q"][i])
        r = {"roll": d["roll"], "stem": stem, "approved": q,
             "approved_turn": ori.describe(ori.QUARTERS[q]),
             "marked": d["marked"][i], "bw": d["bw"][i],
             "base_pred": int(base[i]), "base_right": int(base[i]) == q}
        if sugg is None:
            r.update(pred=r["base_pred"], right=r["base_right"], conf=None,
                     flag=False, cost=0.0 if r["base_right"] else 1.0)
        else:
            s = sugg[i]
            r.update(pred=int(s["quarters"]), right=int(s["quarters"]) == q,
                     conf=s["conf"], flag=s["flag"], p=s["p"],
                     cost=round(1.0 - float(s["p"][q]), 4))
        recs.append(r)
    return recs


def _summ(recs):
    n = len(recs)
    wrong = [r for r in recs if not r["right"]]
    return {
        "n_frames": n, "n_rolls": len({r["roll"] for r in recs}),
        "turned": sum(1 for r in recs if r["approved"] != 0),
        "errors": len(wrong),
        "base_errors": sum(1 for r in recs if not r["base_right"]),
        "new_errors": sum(1 for r in recs if r["base_right"] and not r["right"]),
        "fixed": sum(1 for r in recs if r["right"] and not r["base_right"]),
        "accuracy": round(1.0 - len(wrong) / n, 4) if n else 0.0,
        "flagged": sum(1 for r in recs if r["flag"]),
        "misses_flagged": sum(1 for r in wrong if r["flag"]),
        "objective": float(len(wrong)),
        "base_objective": float(sum(1 for r in recs if not r["base_right"])),
    }


def verdict_of(agg):
    """ADOPT when the model gets fewer frames wrong than the baseline."""
    return {"adopt": agg["errors"] < agg["base_errors"], "errors": agg["errors"],
            "base_errors": agg["base_errors"], "new_errors": agg["new_errors"],
            "fixed": agg["fixed"]}


def _heldout_baselines(folds, recs, base_model, data, feats, gt_now):
    """Where the base preset's model was TRAINED on a roll, its in-sample
    suggestions are no fair baseline: use its KEPT fold model for the roll (§,
    trained without it) on today's approved pictures, else its held-out
    suggestions recorded in its training session (†) — unless the roll's
    ground truth changed since (‡: the live score stays). Updates the frame
    records `recs` and marks the roll records `folds`. Returns [(roll,
    session, live errors)] of the † ones."""
    if base_model is None:
        return []
    fsess, frec = _hb().fold_source(base_model, KEY)
    sess, rec = _hb().recorded(base_model, KEY)
    by_roll = {d["roll"]: d for d in data}
    subs = []
    for f in folds:
        roll = f["roll"]
        mine = [r for r in recs if r["roll"] == roll]
        live = sum(1 for r in mine if not r["base_right"])
        fr_ = frec.get(roll)
        if fr_ is not None:
            try:
                fm = on.OrientationModel.load(_hb().fold_model_dir(fsess, fr_))
            except (OSError, ValueError, KeyError):
                fm = None
            if fm is not None:
                preds = [s["quarters"] for s in predict_roll(fm, by_roll[roll], feats)]
                _set_base(mine, preds)
                f.update(base_refold=fsess, base_from=fsess,
                         base_refold_live=f"{live} wrong")
                f.pop("base_stale", None)
                continue
        old = rec.get(roll)
        if old is None or not isinstance(old.get("preds"), dict):
            continue
        why = _hb().stale_reason(old, roll, gt_now.get(roll), base_model)
        if why:
            f["base_stale"] = f"{sess}: {why}"
            continue
        if any(r["stem"] not in old["preds"] for r in mine):
            continue
        _set_base(mine, [old["preds"][r["stem"]] for r in mine])
        f["base_from"] = sess
        subs.append((roll, sess, f"{live} wrong"))
    for f in folds:
        mine = [r for r in recs if r["roll"] == f["roll"]]
        f["base_errors"] = sum(1 for r in mine if not r["base_right"])
    return subs


def _set_base(recs, preds):
    for r, q in zip(recs, preds):
        r["base_pred"] = int(q)
        r["base_right"] = int(q) == r["approved"]


def _fold_record(d, recs, gt_digest):
    mine = [r for r in recs if r["roll"] == d["roll"]]
    return {"roll": d["roll"], "n": len(mine),
            "errors": sum(1 for r in mine if not r["right"]),
            "base_errors": sum(1 for r in mine if not r["base_right"]),
            "flagged": sum(1 for r in mine if r["flag"]),
            "preds": {r["stem"]: r["pred"] for r in mine},
            "gt_digest": gt_digest}


def _q_words(q):
    return ori.describe(ori.QUARTERS[int(q)])


def _table(md, folds, recs):
    md.append("| roll | frames | turned | baseline wrong | NN wrong | NN flagged "
              "| misses flagged |")
    md.append("|---|---|---|---|---|---|---|")
    for f in folds:
        mine = [r for r in recs if r["roll"] == f["roll"]]
        wrong = [r for r in mine if not r["right"]]
        md.append(f"| {f['roll']} | {len(mine)} | "
                  f"{sum(1 for r in mine if r['approved'])} | "
                  f"{sum(1 for r in mine if not r['base_right'])}{_hb().mark(f)} | "
                  f"{len(wrong)} | {sum(1 for r in mine if r['flag'])} | "
                  f"{sum(1 for r in wrong if r['flag'])}/{len(wrong)} |")
    md.append("")


def _misses(md, recs, title):
    wrong = [r for r in recs if not r["right"]]
    if not wrong:
        return
    md.append(f"{title}\n")
    for r in wrong:
        conf = "" if r["conf"] is None else f", sure {r['conf']:.2f}"
        md.append(f"- {r['roll']} {r['stem']}: approved {r['approved_turn']}, "
                  f"suggested {_q_words(r['pred'])}{conf}"
                  f"{' — FLAGGED' if r['flag'] else ''}")
    md.append("")


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------

def train(rolls, config, session_dir=None, log=print):
    """Run one orientation_nn session. Returns the runner's results dict (+ a
    `report_md` body); writes the model to session_dir/model when one is trained
    and asks the runner for a fitted_stage.json (`stage_model_field`)."""
    fit = config.get("fit") or {}
    refold = None
    if fit.get("method") == "refold":
        refold, fit, rolls = _hb().refold_setup(fit, KEY)
        config["rolls"] = [r["id"] for r in rolls]
        config["gt_as_of"] = json.loads((refold / "config.json").read_text(
            encoding="utf-8"))["created"]
        log(f"[orientation-nn] refold {refold.name}: its options + base preset "
            f"{fit.get('base_preset')!r}, ground truth as of {config['gt_as_of']}")
    method = fit.get("method", "train")
    cv = bool(fit.get("cross_validate"))
    o = resolve_opts(fit)
    t_prep = time.perf_counter()
    data = load_data(rolls, log)
    if not data:
        raise ValueError("no roll with approved orientations (a saved session "
                         "that reviewed 'orientation')")
    feats = Features(log)
    prep_by_roll = {}
    for d in data:
        t0 = time.perf_counter()
        feats.get(d, _backbone_ref(), o["mirrors"])
        prep_by_roll[d["roll"]] = round(time.perf_counter() - t0, 2)
    gt_now = _hb().gt_digests([d["src"] for d in data], KEY)

    base_model, base_note = base_model_of(o["base_preset"], log)
    base_preds = {d["roll"]: ([s["quarters"] for s in predict_roll(base_model, d, feats)]
                              if base_model is not None else [0] * len(d["q"]))
                  for d in data}
    prep_s = round(time.perf_counter() - t_prep, 2)
    ids = [d["roll"] for d in data]
    n_frames = sum(len(d["q"]) for d in data)
    log(f"[orientation-nn] {n_frames} frames on {len(data)} roll(s): {', '.join(ids)}")

    base_recs = [r for d in data for r in score_roll(d, None, base_preds[d["roll"]])]
    obj_init = _summ(base_recs)["objective"]
    q_all = np.concatenate([d["q"] for d in data])
    md = [f"## NN orientation — {method}{' + leave-one-roll-out CV' if cv else ''}\n",
          f"- base preset: `{o['base_preset']}` — baseline: {base_note}",
          f"- {n_frames} frames, approved turns (none / 90° cw / 180° / 90° ccw): "
          f"{np.bincount(q_all, minlength=4).tolist()}",
          f"- backbone: `{on.DEFAULT_BACKBONE}` (frozen, ImageNet; features pooled "
          f"{on.POOL_GRID}x{on.POOL_GRID}, input {on.INPUT_LONG}x{on.INPUT_SHORT}); "
          f"classifier: logistic regression C {o['C']:g}, "
          f"{'4 turns + their mirrors' if o['mirrors'] == 2 else '4 turns'} per "
          f"frame; prior smoothing {o['prior_alpha']:g}, weight picked by an inner "
          "leave-one-roll-out",
          f"- scoring: a frame is right when the suggested turn is the approved one; "
          f"flagged = less sure than {o['flag_below']:g}", ""]
    model, recs, verdict, extra, folds = None, None, None, {}, []
    n_fits = 0

    if method == "evaluate":
        if o["model"]:
            model = on.OrientationModel.load(o["model"])
            model.flag_below = o["flag_below"]
            recs = [r for d in data
                    for r in score_roll(d, predict_roll(model, d, feats),
                                        base_preds[d["roll"]])]
            md.append(f"Evaluated model `{model.path}` (in-sample if these rolls were "
                      "in its training set).\n")
        else:
            recs = base_recs
            md.append("No model given — evaluated the baseline alone.\n")
        folds = [_fold_record(d, recs, gt_now.get(d["roll"])) for d in data]
    elif method == "train":
        if cv:
            if len(data) < 2:
                raise ValueError("cross-validation needs >= 2 rolls")
            recs = []
            for k, held in enumerate(data, 1):
                tr = [d for d in data if d is not held]
                log(f"[orientation-nn] fold {k}/{len(data)}: hold out {held['roll']}")
                m = build_model(tr, feats, o, log, f" fold {k}")
                n_fits += 1 + len(tr)
                rr = score_roll(held, predict_roll(m, held, feats),
                                base_preds[held["roll"]])
                recs += rr
                f = _fold_record(held, rr, gt_now.get(held["roll"]))
                f["prior_weight"] = m.prior_weight
                if session_dir is not None:
                    m.meta.update({"fold_held_out": held["roll"],
                                   "base_preset": o["base_preset"],
                                   "trained_on_rolls": [d["roll"] for d in tr]})
                    m.save(_hb().fold_dir(session_dir, held["roll"]))
                    f["fold_model"] = f"{_hb().FOLDS_DIR}/{held['roll']}"
                folds.append(f)
                log(f"[orientation-nn] fold {k}: {held['roll']} wrong "
                    f"{f['base_errors']} (baseline) -> {f['errors']} (NN) of {f['n']}")
            subs = _heldout_baselines(folds, recs, base_model, data, feats, gt_now)
            for roll, sess, live in subs:
                log(f"[orientation-nn] {roll}: baseline = the base model's held-out "
                    f"suggestions from {sess} (live in-sample {live})")
            for f in folds:
                if f.get("base_refold"):
                    log(f"[orientation-nn] {f['roll']}: baseline = the base model's "
                        f"fold model from {f['base_refold']} on today's ground "
                        f"truth: {f['base_errors']} wrong (live in-sample "
                        f"{f['base_refold_live']})")
            agg_cv = _summ(recs)
            verdict = verdict_of(agg_cv)
            md.append("### Leave-one-roll-out (each roll scored by a model that "
                      "never saw it)\n")
            _table(md, folds, recs)
            md += _hb().note_lines(subs)
            md += _hb().refold_lines(folds)
            md += _hb().stale_lines(folds)
            md.append(f"**Verdict: {'ADOPT' if verdict['adopt'] else 'DO NOT ADOPT'}**"
                      f" — wrong frames {agg_cv['base_errors']} (baseline) -> "
                      f"{agg_cv['errors']} (NN) of {agg_cv['n_frames']}; newly wrong "
                      f"{agg_cv['new_errors']}, fixed {agg_cv['fixed']}; the NN's "
                      f"misses flagged {agg_cv['misses_flagged']}/{agg_cv['errors']}, "
                      f"frames flagged {agg_cv['flagged']}.\n")
            _misses(md, recs, "Held-out misses:")
        if not cv or fit.get("cv_final_fit"):
            log(f"[orientation-nn] final model: training on ALL {len(data)} rolls")
            model = build_model(data, feats, o, log, " final")
            n_fits += 1 + len(data)
            final = [r for d in data
                     for r in score_roll(d, predict_roll(model, d, feats),
                                         base_preds[d["roll"]])]
            extra["final_in_sample"] = _summ(final)
            if not cv:
                recs = final
                folds = [_fold_record(d, recs, gt_now.get(d["roll"])) for d in data]
                md.append("Scores below are IN-SAMPLE (the model trained on these "
                          "rolls) — run with cross-validation for the honest "
                          "unseen-roll estimate.\n")
                _table(md, folds, recs)
            else:
                fs = _summ(final)
                md.append(f"Final model (all rolls), IN-SAMPLE for reference: "
                          f"{fs['errors']} wrong of {fs['n_frames']}, flagged "
                          f"{fs['flagged']}.\n")
            md.append(f"Final model: prior weight {model.prior_weight:g} (errors per "
                      f"weight, inner leave-one-roll-out: "
                      f"{model.meta.get('prior_weight_errors')}).\n")
    else:
        raise ValueError(f"unknown orientation_nn method {method!r} (train / "
                         "evaluate / refold)")
    if cv and method == "train":
        extra["folds"] = folds
    reproduced = None
    if refold is not None:
        reproduced = _hb().reproduction(refold, KEY, "errors", folds)
        md[:0] = _hb().reproduction_lines(reproduced, config["gt_as_of"])
        log(f"[orientation-nn] refold {refold.name}: ground truth "
            f"{'the same' if reproduced['gt_match'] else 'NOT the same'}; max "
            f"|recorded - rebuilt| {reproduced['max_abs_diff']}")

    if method == "evaluate":
        _table(md, folds, recs)
        _misses(md, recs, "Misses:")
    agg = _summ(recs)
    if model is not None and session_dir is not None and method == "train":
        model.meta.update({
            "base_preset": o["base_preset"],
            # an INDEPENDENT stage: it learns from the approved pictures, whatever
            # stages made them (tuning.INDEPENDENT)
            "upstream_digests": {},
            "trained_on_rolls": ids,
            "heldout_gt_digests": {k: str(v) for k, v in gt_now.items()},
            "git_commit": config.get("git_commit"), "created": config.get("created"),
            "verdict": verdict,
            "train_options": {k: v for k, v in o.items()},
        })
        model.save(Path(session_dir) / "model")
        md.append("### Model\n\nWritten to this session's `model/` folder, and "
                  "`fitted_stage.json` = the base preset's orientation stage with "
                  "`ORIENTATION_NN_MODEL` pointing at it. To USE it: calibration "
                  "manager → Results → *Adopt as stage preset…* (copies the model to "
                  "`presets/stages/orientation/<name>/` and writes "
                  "`presets/stages/orientation/<name>.json`), then pick a preset that "
                  "uses that orientation stage. The backbone it was trained on "
                  f"(`presets/backbones/{model.meta['backbone']['file']}`, SHA-256 "
                  f"`{model.meta['backbone']['sha256'][:12]}…`) must stay.\n")

    agg["scored"] = ("out-of-fold (held-out)" if (method == "train" and cv)
                     else "in-sample" if method == "train" else method)
    if verdict:
        agg["verdict"] = "ADOPT" if verdict["adopt"] else "DO NOT ADOPT"
    per_roll = {f["roll"]: {"n": f["n"], "errors": f["errors"],
                            "base_errors": f["base_errors"], "flagged": f["flagged"]}
                for f in folds}
    if refold is not None:
        desc = f"refold({refold.name}, base={o['base_preset']})"
    elif method == "train":
        desc = (f"train{'+cv' if cv else ''}(C={o['C']:g}, mirrors={o['mirrors']}, "
                f"prior_alpha={o['prior_alpha']:g}, base={o['base_preset']})")
    else:
        desc = f"evaluate({o['model'] or 'baseline'}, base={o['base_preset']})"
    out = {
        "method_desc": desc,
        "prep_seconds": prep_s, "prep_seconds_by_roll": prep_by_roll,
        "trial_count": n_fits, "objective_initial": obj_init,
        "objective_final": agg["objective"],
        "trace": {"method": f"orientation_nn_{method}", "trials": n_fits,
                  "improvements": []},
        "aggregate": agg, "per_roll": per_roll, "per_frame": recs,
        "verdict": verdict, KEY: extra, "report_md": "\n".join(md),
    }
    if reproduced is not None:
        out["reproduces"] = refold.name
        out["reproduction"] = reproduced
    if model is not None and session_dir is not None and method == "train":
        out["stage_model_field"] = "ORIENTATION_NN_MODEL"
    return out


def main():
    import run_calibration as rc
    ap = argparse.ArgumentParser(description="NN orientation trainer (stand-alone)")
    ap.add_argument("--method", default="train",
                    choices=["train", "evaluate", "refold"])
    ap.add_argument("--cv", action="store_true", help="leave-one-roll-out")
    ap.add_argument("--rolls", nargs="+")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override any option, e.g. C=0.05 or mirrors=2")
    args = ap.parse_args()
    rolls = rc.discover_kind_rolls(KEY, args.rolls)
    fit = {"method": args.method, "cross_validate": args.cv}
    for kv in args.set:
        k, v = kv.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        fit[k] = v
    res = train(rolls, {"fit": fit})
    sys.stdout.reconfigure(errors="replace")
    print(res["report_md"])
    print(json.dumps(res["aggregate"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
