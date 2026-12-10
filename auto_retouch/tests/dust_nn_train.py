"""Train / cross-validate / evaluate the NN dust-dot model
(specs/07_nn_dust_spec.md).

The engine behind the calibration kind `dust_nn` (run_calibration.py wires it
into the shared runner as a TRAINER). Methods:

  train     fit the model on every candidate of every ground-truth frame
            (dust_nn_dataset: production's stage 1 + cascade verdicts +
            features; labels = the approved brushes). With `cross_validate`,
            first the HELD-OUT test: leave-one-roll-out — or, with a single roll, `frame_folds`
            interleaved frame folds (frame i in fold i mod K; weaker evidence:
            the folds share the roll) — one model per group trained WITHOUT it,
            its frames DETECTED by production's detector with that model
            (detect_dust.detect(dot_model=…): threads, brushes and healing
            sources as in darktable) and scored by the healed-picture metric
            (retouch_gt.score_frame) against the base preset's own detection
            (its cascade + RF post-filter, or its model) -> the ADOPT / DON'T
            verdict. Each fold's model is kept (folds/<group>/). The final
            model (all frames) is written when not cross-validating, or with
            `cv_final_fit`.
  evaluate  score a saved model (`model` = name / folder / session) — or, with
            no model, the base preset alone — on the selected rolls.

No torch: the model (knob `arch`) is gradient-boosted trees — scikit-learn's
HistGradientBoostingClassifier, exported to plain node arrays (export_gbm) —
or a small ensemble of tanh MLPs fitted with L-BFGS (scipy), class-balanced
either way; inference is dust_nn's numpy (no sklearn at run time). The
acceptance threshold is fitted on the TRAINING data (out-of-fold
over `thr_folds` inner frame folds), minimizing W_FP x false dots + W_MISS x
missed dust at the candidate level — the picture score's own weights, each
candidate PRICED by what healing it changes in the score's terms
(dust_nn_dataset.heal_costs, floored at COST_FLOOR): a brush on grain or flat
sky is ~free, a missed speck costs its structure. (Counting every candidate
alike, as at first, put the cut at p 0.9998: held out on 2512-2601-1 the model
then healed 291 of 942 approved dots.)

CLI (stand-alone; normally run through run_calibration.py --config <dust_nn>):
  uv run python auto_retouch/tests/dust_nn_train.py --method train --cv
      [--rolls ...] [--set hidden=32,16 ...]
"""

import argparse
import contextlib
import io
import json
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR.parent.parent))   # repo root -> common
sys.path.insert(0, str(TESTS_DIR.parent))          # auto_retouch
sys.path.insert(0, str(TESTS_DIR))

import detect_dust as dd          # noqa: E402
import dust_nn                    # noqa: E402
import dust_nn_dataset as dsn     # noqa: E402
import retouch_gt                 # noqa: E402
import tuning                     # noqa: E402

KEY = "dust_nn"
FOLDS_DIR = "folds"
# the threshold fit's least price of a candidate (gray levels): accepting a
# brush that heals nothing visible is still not free
COST_FLOOR = 0.25

# ---------------------------------------------------------------------------
# Knobs (the manager's "method parameters") + in-manager help
# ---------------------------------------------------------------------------
# Defaults = the probe of 2026-12-10 (roll 2512-2601-1, 36 frames, 6 frame
# folds, candidate-level average precision): boosted trees 0.757–0.772 over 5
# settings (300 trees at learning rate 0.03, no early stopping: 0.772); the MLP
# 32-16 × 3: 0.703, at 10x the training time.
TRAIN_DEFAULTS = {
    "arch": "gbm",          # gbm = boosted trees, mlp = tanh MLP ensemble
    "trees": 300,           # gbm: boosting iterations
    "learning_rate": 0.03,  # gbm
    "leaves": 31,           # gbm: leaves per tree
    "min_leaf": 20,         # gbm: candidates per leaf at least
    "l2": 0.0,              # gbm: leaf-value regularization
    "hidden": "32,16",      # mlp: hidden layer widths ("" = logistic regression)
    "members": 3,           # mlp: ensemble members (different seeds), logits averaged
    "weight_decay": 1e-4,   # mlp
    "iters": 300,           # mlp: L-BFGS iterations per member
    "neg_frac": 0.15,       # fraction of the non-dust candidates trained on (weighted back)
    "frame_folds": 6,       # one roll: held-out frame folds
    "thr_folds": 3,         # inner frame folds the threshold is fitted on (0 = in-sample)
    "seed": 0,
    "model": "",            # evaluate: the model to score ("" = the base preset alone)
}
TOLERANCE_DEFAULTS = {"w_fp": 3.0, "w_miss": 1.0}
METHOD_KEYS = {
    "train": [k for k in TRAIN_DEFAULTS if k != "model"],
    "evaluate": ["model"],
}


def method_params():
    from common.calibration import runner
    arch = runner.Choice([("gbm", "gbm — boosted trees"), ("mlp", "mlp — tanh MLPs")])
    return {m: [(k, arch if k == "arch" else type(TRAIN_DEFAULTS[k]), TRAIN_DEFAULTS[k])
                for k in keys]
            for m, keys in METHOD_KEYS.items()}


def tolerance_fields():
    return [(k, float) for k in TOLERANCE_DEFAULTS]


GUIDE_FILE = TESTS_DIR.parent / "docs" / "calibration_dust_nn.md"

METHOD_DOCS = {
    "train": (
        "TRAIN the model that decides which stage-1 candidates are dust DOTS, "
        "stacked on the dot gate cascade (it sees the cascade's verdict on each "
        "candidate, so it learns where the ground truth disagrees; threads, brush "
        "sizes and healing sources stay rule-based). It learns from every frame "
        "of the ground-truth rolls: a candidate under an approved dot brush is dust, one under an "
        "approved thread is left out, every other one must stay. Tick "
        "'cross-validate' for the honest test: each roll (one roll: each frame "
        "fold) is detected by a model that never saw it — production's own "
        "detector with that model — and the healed picture is scored against "
        "the base preset's detection → the ADOPT / DON'T verdict. Tick 'cv "
        "final fit' to also train the model you can adopt (on ALL frames), "
        "written to the session's model/ folder + fitted_preset.json."),
    "evaluate": (
        "SCORE an existing dust model without training ('model' = a name under "
        "presets/dust_nn/, a model folder, or a calibration session), against "
        "the base preset's detection. Leave 'model' empty to score the base "
        "preset alone."),
}

KNOB_DOCS = {
    "arch": "gbm = gradient-boosted decision trees (the default: better and ~10x "
            "faster to train in the first experiment); mlp = an ensemble of small "
            "tanh networks. Both run in numpy in darktable.",
    "trees": "gbm: boosting iterations (trees).",
    "learning_rate": "gbm: how much each tree corrects the ones before it.",
    "leaves": "gbm: leaves per tree (more = more detailed rules).",
    "min_leaf": "gbm: each leaf must hold at least this many training candidates.",
    "l2": "gbm: pull of the leaf values toward 0. Larger = simpler.",
    "hidden": "mlp: hidden layer widths, comma-separated (e.g. 32,16). Empty = a "
              "logistic regression on the features.",
    "members": "mlp: ensemble members — the same network trained from different "
               "random starts; their logits are averaged.",
    "weight_decay": "mlp: pull toward small weights. Larger = simpler.",
    "iters": "mlp: L-BFGS iterations per member.",
    "neg_frac": "Fraction of the non-dust candidates (~10 000 a frame) used in "
                "training, weighted back up — faster, same balance.",
    "frame_folds": "With ONE roll, cross-validation holds out this many "
                   "interleaved frame folds (weaker than holding out a roll: the "
                   "folds share the roll's film and dust).",
    "thr_folds": "The acceptance threshold is fitted on predictions for training "
                 "frames the model didn't see (this many inner folds). 0 = on the "
                 "model's own training predictions (optimistic: too many dots).",
    "seed": "Random seed (members, negative sampling).",
    "model": "evaluate: the model to score — a name under presets/dust_nn/, a "
             "model folder, or a calibration session. Empty = the base preset "
             "alone.",
}

TOLERANCE_DOCS = {
    "w_fp": "Weight of detail LOST (a brush where no dust was approved, or a "
            "heal that changed more than the approved one) in the picture score "
            "— and of a false dot when the threshold is fitted (each candidate "
            "priced by what healing it changes in the picture).",
    "w_miss": "Weight of dust LEFT where the ground truth healed — and of a "
              "missed dust candidate when the threshold is fitted.",
}

TOGGLE_DOCS = {
    "cross_validate": "Hold out each roll (one roll: each frame fold), train "
                      "without it, detect + score its frames — the honest numbers "
                      "and the ADOPT / DON'T verdict.",
    "cv_final_fit": "After the folds, also train the final model on ALL frames "
                    "and write it (model/ + fitted_preset.json). Off = verdict "
                    "only.",
}


def calibration_docs():
    """The `dust_nn` entry of CalibrationAdapter.docs."""
    try:
        guide = GUIDE_FILE.read_text(encoding="utf-8")
    except OSError:
        guide = ""
    return {"methods": METHOD_DOCS, "knobs": KNOB_DOCS, "tolerances": TOLERANCE_DOCS,
            "toggles": TOGGLE_DOCS, "guide": guide}


def resolve_opts(fit):
    o = dict(TRAIN_DEFAULTS)
    o.update({k: v for k, v in fit.items() if k in TRAIN_DEFAULTS and v is not None
              and v != ""})
    h = o["hidden"]
    if isinstance(h, (int, float)):
        h = str(int(h))
    o["hidden"] = [int(x) for x in str(h).replace(" ", "").split(",") if x]
    if o["arch"] not in dust_nn.ARCHES:
        raise ValueError(f"arch must be one of {', '.join(dust_nn.ARCHES)}, not "
                         f"{o['arch']!r}")
    for k in ("trees", "leaves", "min_leaf", "members", "iters", "frame_folds",
              "thr_folds", "seed"):
        o[k] = int(o[k])
    for k in ("learning_rate", "l2", "weight_decay", "neg_frac"):
        o[k] = float(o[k])
    if not 0.0 < o["neg_frac"] <= 1.0:
        raise ValueError(f"neg_frac must be in (0, 1], not {o['neg_frac']}")
    if o["members"] < 1:
        raise ValueError("members must be >= 1")
    tol = dict(TOLERANCE_DEFAULTS)
    tol.update({k: float(v) for k, v in (fit.get("tolerances") or {}).items()
                if k in TOLERANCE_DEFAULTS})
    o["w_fp"], o["w_miss"] = tol["w_fp"], tol["w_miss"]
    return o


def base_of(fit):
    """(preset name, Tuning) the session calibrates on: fit.base_preset, else
    detect_dust's own (RETOUCH_PRESET or 'default')."""
    name = fit.get("base_preset") or ""
    if name:
        return name, tuning.load(name)
    import os
    return os.environ.get("RETOUCH_PRESET") or "default", dd.DEFAULT_TUNING


# ---------------------------------------------------------------------------
# The network: numpy tanh MLP, weighted BCE, L-BFGS
# ---------------------------------------------------------------------------

def _sizes(n_in, hidden):
    return [n_in, *hidden, 1]


def _init(rng, sizes):
    ws = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        ws.append(rng.normal(0.0, 1.0 / np.sqrt(a), (a, b)))
        ws.append(np.zeros(b))
    return ws


def _pack(ws):
    return np.concatenate([w.ravel() for w in ws])


def _unpack(theta, sizes):
    out, i = [], 0
    for a, b in zip(sizes[:-1], sizes[1:]):
        out.append(theta[i:i + a * b].reshape(a, b))
        i += a * b
        out.append(theta[i:i + b])
        i += b
    return out


def _loss(theta, sizes, x, y, sw, lam):
    ws = _unpack(theta, sizes)
    nl = len(sizes) - 1
    hs = [x]
    h = x
    for li in range(nl):
        z = h @ ws[2 * li] + ws[2 * li + 1]
        h = np.tanh(z) if li < nl - 1 else z
        hs.append(h)
    z = h[:, 0]
    tot = sw.sum()
    loss = float(np.sum(sw * (y * np.logaddexp(0.0, -z) + (1.0 - y) * np.logaddexp(0.0, z))) / tot)
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
    d = (sw * (p - y) / tot)[:, None]                 # d loss / d logit
    grads = [None] * len(ws)
    for li in range(nl - 1, -1, -1):
        grads[2 * li] = hs[li].T @ d
        grads[2 * li + 1] = d.sum(0)
        if li > 0:
            d = (d @ ws[2 * li].T) * (1.0 - hs[li] ** 2)
    for li in range(nl):
        loss += 0.5 * lam * float(np.sum(ws[2 * li] ** 2))
        grads[2 * li] = grads[2 * li] + lam * ws[2 * li]
    return loss, _pack(grads)


def _sample(X, y, neg_frac, seed):
    """Training rows (labels 0/1) with every dust candidate and `neg_frac` of
    the others, + weights restoring the full set's balance."""
    keep = y >= 0
    X, y = X[keep], y[keep].astype(np.float64)
    w = np.ones(len(y))
    if neg_frac < 1.0:
        rng = np.random.default_rng(seed)
        sel = (y > 0) | (rng.random(len(y)) < neg_frac)
        X, y = X[sel], y[sel]
        w = np.where(y > 0, 1.0, 1.0 / neg_frac)
    return np.asarray(X, np.float64), y, w


def _meta(o, **kw):
    return {"kind": dust_nn.MODEL_KIND, "feature_version": dust_nn.FEATURE_VERSION,
            "feature_names": list(dust_nn.FEATURE_NAMES), "arch": o["arch"],
            "threshold": 0.5, **kw}


def export_gbm(clf):
    """A fitted sklearn HistGradientBoostingClassifier (binary) as dust_nn's
    GBM_ARRAYS (numeric splits only — our features are all numeric)."""
    roots, parts, off = [], [], 0
    for it in clf._predictors:
        nodes = it[0].nodes
        if "is_categorical" in nodes.dtype.names and nodes["is_categorical"].any():
            raise ValueError("categorical splits are not supported")
        roots.append(off)
        parts.append((nodes, off))
        off += len(nodes)
    feat = np.concatenate([n["feature_idx"] for n, _ in parts]).astype(np.int32)
    thr = np.concatenate([n["num_threshold"] for n, _ in parts]).astype(np.float64)
    leaf = np.concatenate([n["is_leaf"] for n, _ in parts]).astype(bool)
    left = np.concatenate([np.where(n["is_leaf"], 0, n["left"].astype(np.int64) + o)
                           for n, o in parts]).astype(np.int32)
    right = np.concatenate([np.where(n["is_leaf"], 0, n["right"].astype(np.int64) + o)
                            for n, o in parts]).astype(np.int32)
    value = np.concatenate([n["value"] for n, _ in parts]).astype(np.float64)
    mleft = np.concatenate([n["missing_go_to_left"] for n, _ in parts]).astype(bool)
    return {"roots": np.asarray(roots, np.int32), "feature": feat, "threshold": thr,
            "left": left, "right": right, "leaf": leaf, "value": value,
            "missing_left": mleft,
            "baseline": np.asarray(clf._baseline_prediction, np.float64).ravel()[:1]}


def _fit_gbm(Xs, ys, sw, o, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier
    clf = HistGradientBoostingClassifier(
        max_iter=o["trees"], learning_rate=o["learning_rate"],
        max_leaf_nodes=o["leaves"], min_samples_leaf=o["min_leaf"],
        l2_regularization=o["l2"], early_stopping=False, random_state=seed)
    clf.fit(Xs, ys.astype(np.int64), sample_weight=sw)
    weights = export_gbm(clf)
    meta = _meta(o, trees=len(clf._predictors), learning_rate=o["learning_rate"],
                 leaves=o["leaves"], min_leaf=o["min_leaf"], l2=o["l2"])
    return weights, meta, clf


def fit_network(X, y, o, seed, members=None):
    """(weights dict, meta) of a model (o['arch']) fitted on candidates X /
    labels y (0 / 1; -1 rows are dropped), the classes balanced."""
    Xs, ys, w = _sample(X, y, o["neg_frac"], seed)
    if ys.sum() < 1 or (1 - ys).sum() < 1:
        raise ValueError("training needs dust AND non-dust candidates")
    npos, nneg = float((w * ys).sum()), float((w * (1 - ys)).sum())
    sw = w * np.where(ys > 0, nneg / max(npos, 1.0), 1.0)      # balanced classes
    if o["arch"] == "gbm":
        weights, meta, _clf = _fit_gbm(Xs, ys, sw, o, seed)
        return weights, meta
    from scipy.optimize import minimize
    mu = Xs.mean(0)
    sd = Xs.std(0) + 1e-6
    x = np.clip((Xs - mu) / sd, -8.0, 8.0)
    sizes = _sizes(x.shape[1], o["hidden"])
    weights = {"mu": mu, "sd": sd}
    n_mem = o["members"] if members is None else members
    for k in range(n_mem):
        rng = np.random.default_rng(seed * 1000 + k)
        r = minimize(_loss, _pack(_init(rng, sizes)),
                     args=(sizes, x, ys, sw, o["weight_decay"]),
                     jac=True, method="L-BFGS-B", options={"maxiter": o["iters"]})
        ws = _unpack(r.x, sizes)
        nh = len(o["hidden"])
        for i in range(nh):
            weights[f"m{k}.l{i}.w"] = ws[2 * i]
            weights[f"m{k}.l{i}.b"] = ws[2 * i + 1]
        weights[f"m{k}.head.w"] = ws[2 * nh]
        weights[f"m{k}.head.b"] = ws[2 * nh + 1]
    return weights, _meta(o, members=n_mem, hidden=list(o["hidden"]),
                          weight_decay=o["weight_decay"])


def best_threshold(logit, y, w_fp, w_miss, cost=None):
    """(p threshold, cost) minimizing w_fp x accepted non-dust + w_miss x
    rejected dust over candidates (labels 0 / 1), each weighed by `cost` (its
    heal cost in the picture score's gray levels, dust_nn_dataset.heal_costs;
    floored at COST_FLOOR) — or counted alike when `cost` is None."""
    keep = y >= 0
    s, t = logit[keep], y[keep]
    if len(s) == 0:
        return 0.5, 0.0
    c = np.ones(len(s)) if cost is None else np.maximum(np.asarray(cost)[keep], COST_FLOOR)
    o = np.argsort(-s)
    ts, cs = t[o], c[o]
    tp = np.cumsum(np.where(ts == 1, cs, 0.0))
    fp = np.cumsum(np.where(ts == 0, cs, 0.0))
    fn = float(np.where(ts == 1, cs, 0.0).sum()) - tp
    cost = w_fp * fp + w_miss * fn
    i = int(np.argmin(cost))
    none_cost = w_miss * float(np.where(ts == 1, cs, 0.0).sum())     # accept nothing
    if none_cost <= cost[i]:
        return 1.0, float(none_cost)
    # midway between the last accepted and the first rejected logit
    lo = s[o][i]
    hi = s[o][i + 1] if i + 1 < len(s) else lo - 1.0
    return float(dust_nn._sigmoid(0.5 * (lo + hi))), float(cost[i])


def build_model(frames, o, log=print, tag=""):
    """A DustModel trained on `frames` (dataset dicts), its threshold fitted
    out-of-fold (o['thr_folds'] inner frame folds) or in-sample."""
    t0 = time.perf_counter()
    X = np.concatenate([d["X"] for d in frames])
    y = np.concatenate([d["y"] for d in frames])
    weights, meta = fit_network(X, y, o, o["seed"])
    model = dust_nn.DustModel(meta, weights)
    K = min(o["thr_folds"], len(frames))
    if K >= 2:
        oof = []
        for k in range(K):
            tr = [d for i, d in enumerate(frames) if i % K != k]
            te = [d for i, d in enumerate(frames) if i % K == k]
            w_k, m_k = fit_network(np.concatenate([d["X"] for d in tr]),
                                   np.concatenate([d["y"] for d in tr]), o,
                                   o["seed"] + 101 + k, members=1)
            mk = dust_nn.DustModel(m_k, w_k)
            oof += [(mk.logits(d["X"]), d["y"], d["cost"]) for d in te]
        lg = np.concatenate([a for a, _b, _c in oof])
        yy = np.concatenate([b for _a, b, _c in oof])
        cc = np.concatenate([c for _a, _b, c in oof])
        how = f"out-of-fold over {K} inner frame folds"
    else:
        lg, yy = model.logits(X), y
        cc = np.concatenate([d["cost"] for d in frames])
        how = "in-sample"
    thr, cost = best_threshold(lg, yy, o["w_fp"], o["w_miss"], cc)
    model.threshold = thr
    model.meta["threshold"] = thr
    model.meta["threshold_fit"] = {"how": how, "candidate_cost": cost,
                                   "w_fp": o["w_fp"], "w_miss": o["w_miss"]}
    model.meta["train_candidates"] = int((y >= 0).sum())
    model.meta["train_dust"] = int((y == 1).sum())
    log(f"[dust-nn]{tag}: {len(frames)} frames, {int((y >= 0).sum())} candidates "
        f"({int((y == 1).sum())} dust), threshold p {thr:.3f} ({how}), "
        f"{time.perf_counter() - t0:.0f}s")
    return model


# ---------------------------------------------------------------------------
# Detection + the picture score
# ---------------------------------------------------------------------------

def base_spots(roll_id, frame, cfg):
    """The base preset's detection of a frame (cached by detect_dust.py's
    source, the preset's values, the RF model and the export)."""
    d = dsn.CACHE_DIR / "base" / roll_id
    path = d / f"{frame['stem']}__{dsn.detector_key(frame, cfg)}.json"
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    spots, _rej, err, _ls = dd.detect(str(frame["image"]), cfg=cfg)
    if err:
        raise RuntimeError(f"{frame['stem']}: {err}")
    spots = json.loads(json.dumps(spots or [], cls=dd.NumpyEncoder))
    d.mkdir(parents=True, exist_ok=True)
    for old in d.glob(f"{frame['stem']}__*.json"):
        old.unlink(missing_ok=True)
    path.write_text(json.dumps(spots), encoding="utf-8")
    return spots


def model_spots(frame, cfg, model):
    spots, _rej, err, _ls = dd.detect(str(frame["image"]), cfg=cfg, dot_model=model)
    if err:
        raise RuntimeError(f"{frame['stem']}: {err}")
    return spots or []


def _n_kind(spots, kind):
    return sum(1 for s in spots if (s.get("kind") or "dot") == kind)


def score_frames(items, cfg, o, log=print):
    """Detect + score (roll_id, frame, model-or-None, group) items. Returns
    per-frame records with the model's score and the base's."""
    def one(it):
        rid, fr, model, group = it
        gray = retouch_gt.load_gray(fr["image"])
        h, w = gray.shape[:2]
        truth = retouch_gt.FrameTruth(gray, dsn.gt_spots_at(fr, w, h))
        bs = base_spots(rid, fr, cfg)
        b = retouch_gt.score_frame(truth, bs, w_fp=o["w_fp"], w_miss=o["w_miss"])
        rec = {"roll": rid, "stem": fr["stem"], "group": group,
               "base_score": round(b["score"], 3), "base_left": round(b["left"], 3),
               "base_lost": round(b["lost"], 3), "base_missed": b["n_missed"],
               "base_fp": b["n_fp"], "base_dots": _n_kind(bs, "dot"),
               "gt_dots": _n_kind(truth.gt_spots, "dot"),
               "gt_strokes": _n_kind(truth.gt_spots, "stroke")}
        if model is None:
            rec.update(score=rec["base_score"], left=rec["base_left"],
                       lost=rec["base_lost"], missed=rec["base_missed"],
                       fp=rec["base_fp"], dots=rec["base_dots"])
        else:
            ms = model_spots(fr, cfg, model)
            m = retouch_gt.score_frame(truth, ms, w_fp=o["w_fp"], w_miss=o["w_miss"])
            rec.update(score=round(m["score"], 3), left=round(m["left"], 3),
                       lost=round(m["lost"], 3), missed=m["n_missed"], fp=m["n_fp"],
                       dots=_n_kind(ms, "dot"))
        return rec

    t0 = time.perf_counter()
    real = sys.stdout
    done = [0]
    lock = threading.Lock()

    def tracked(it):
        r = one(it)
        with lock:
            done[0] += 1
            if done[0] % 6 == 0 or done[0] == len(items):
                print(f"[dust-nn] detected + scored {done[0]}/{len(items)} frames",
                      file=real, flush=True)
        return r

    # the detector prints a lot per frame: silenced ONCE around the whole pool
    # (redirect_stdout swaps the process-wide sys.stdout, so never per thread)
    with contextlib.redirect_stdout(io.StringIO()):
        with ThreadPoolExecutor(max_workers=dsn._workers(len(items)),
                                thread_name_prefix="dust-nn-score") as ex:
            recs = list(ex.map(tracked, items))
    log(f"[dust-nn] detected + scored {len(items)} frames in "
        f"{time.perf_counter() - t0:.0f}s")
    return recs


# ---------------------------------------------------------------------------
# Summaries + report
# ---------------------------------------------------------------------------

def _summ(recs):
    s = {k: round(sum(r[k] for r in recs), 3)
         for k in ("score", "base_score", "left", "lost", "base_left", "base_lost")}
    s.update({k: int(sum(r[k] for r in recs))
              for k in ("missed", "fp", "base_missed", "base_fp", "dots",
                        "base_dots", "gt_dots")})
    s["n_frames"] = len(recs)
    s["frames_better"] = sum(1 for r in recs if r["score"] < r["base_score"])
    s["frames_worse"] = sum(1 for r in recs if r["score"] > r["base_score"])
    s["objective"] = s["score"]
    return s


def _groups(recs):
    out = {}
    for r in recs:
        out.setdefault(r["group"], []).append(r)
    return out


def verdict_of(recs):
    """ADOPT when the model's held-out picture score is lower in total and no
    worse on at least 3/4 of the held-out groups."""
    gs = _groups(recs)
    ok = sum(1 for g in gs.values()
             if sum(r["score"] for r in g) <= sum(r["base_score"] for r in g))
    tot = sum(r["score"] for r in recs)
    base = sum(r["base_score"] for r in recs)
    need = int(np.ceil(0.75 * len(gs)))
    return {"adopt": bool(tot < base and ok >= need), "groups_not_worse": ok,
            "groups": len(gs), "need": need, "score": round(tot, 3),
            "base_score": round(base, 3)}


def _table(md, recs):
    md.append("| held out | frames | approved dots | base: score (left / lost) "
              "| base dots | NN: score (left / lost) | NN dots | regions missed "
              "base → NN | fp base → NN |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for g, rs in _groups(recs).items():
        s = _summ(rs)
        md.append(f"| {g} | {len(rs)} | {s['gt_dots']} | {s['base_score']:.0f} "
                  f"({s['base_left']:.0f} / {s['base_lost']:.0f}) | {s['base_dots']} "
                  f"| {s['score']:.0f} ({s['left']:.0f} / {s['lost']:.0f}) | "
                  f"{s['dots']} | {s['base_missed']} → {s['missed']} | "
                  f"{s['base_fp']} → {s['fp']} |")
    md.append("")


def _worst(md, recs, title, n=8):
    rs = sorted(recs, key=lambda r: r["base_score"] - r["score"])[:n]
    rs = [r for r in rs if r["score"] > r["base_score"]]
    if not rs:
        return
    md.append(f"{title}\n")
    for r in rs:
        md.append(f"- {r['roll']} {r['stem']}: {r['base_score']:.0f} → {r['score']:.0f} "
                  f"(dots {r['base_dots']} → {r['dots']}, approved {r['gt_dots']}; "
                  f"missed {r['base_missed']} → {r['missed']}, fp {r['base_fp']} → "
                  f"{r['fp']})")
    md.append("")


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------

def _arch_words(o):
    if o["arch"] == "gbm":
        return (f"boosted trees ({o['trees']} trees, {o['leaves']} leaves, learning "
                f"rate {o['learning_rate']:g}, ≥ {o['min_leaf']} per leaf, l2 "
                f"{o['l2']:g})")
    return (f"tanh MLP {o['hidden'] or '(logistic)'} × {o['members']} members, "
            f"weight decay {o['weight_decay']:g}, {o['iters']} L-BFGS iterations")


def _arch_args(o):
    if o["arch"] == "gbm":
        return (f"gbm, trees={o['trees']}, leaves={o['leaves']}, "
                f"lr={o['learning_rate']:g}")
    return (f"mlp, hidden={','.join(map(str, o['hidden'])) or '-'}, "
            f"members={o['members']}")


def _fold_groups(data, o):
    """[(group name, held-out frames, training frames)]."""
    rolls = list(dict.fromkeys(d["roll"] for d in data))
    if len(rolls) >= 2:
        return [(r, [d for d in data if d["roll"] == r],
                 [d for d in data if d["roll"] != r]) for r in rolls]
    K = max(2, min(o["frame_folds"], len(data)))
    return [(f"{rolls[0]} fold {k + 1}/{K}",
             [d for i, d in enumerate(data) if i % K == k],
             [d for i, d in enumerate(data) if i % K != k]) for k in range(K)]


def _save(model, path, extra):
    model.meta.update(extra)
    model.save(path)


def adopt(session, name, presets_dir=None, model_dir=None):
    """Install a dust_nn session's final model as a preset the debug UI's
    'Detect with:' (and RETOUCH_PRESET) can pick: the model copied to
    presets/dust_nn/<name>/ (so the preset outlives the session) + presets/
    <name>.json = the session's fitted_preset.json (its base preset's values,
    which the model was trained under) with DOT_NN_MODEL = <name>. Refuses to
    overwrite either. Returns (model folder, preset file)."""
    sess = Path(session)
    if not sess.is_dir():
        sess = dust_nn.CALIB_DIR / str(session)
    src, fitted = sess / "model", sess / "fitted_preset.json"
    if not (src / dust_nn.META_FILE).is_file() or not fitted.is_file():
        raise FileNotFoundError(f"{sess}: no model/ + fitted_preset.json (a dust_nn "
                                "session trained with cv_final_fit, or without cross-validation)")
    dst_model = Path(model_dir or dust_nn.MODEL_DIR) / name
    dst_preset = Path(presets_dir or tuning.PRESETS_DIR) / f"{name}.json"
    for dst in (dst_model, dst_preset):
        if dst.exists():
            raise FileExistsError(f"{dst} exists — pick another name")
    dust_nn.DustModel.load(src)                       # refuses a stale model
    shutil.copytree(src, dst_model)
    meta = json.loads((dst_model / dust_nn.META_FILE).read_text(encoding="utf-8"))
    meta["session"] = sess.name
    (dst_model / dust_nn.META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    cfg = tuning.load(str(fitted))._replace(DOT_NN_MODEL=name, DOT_NN_MIN_P=0.0)
    tuning.dump(cfg, str(dst_preset))
    return dst_model, dst_preset


def train(rolls, config, session_dir=None, log=print):
    """Run one dust_nn session. Returns the runner's results dict (+ a
    `report_md` body); writes model/ + fitted_preset.json when a model is
    trained (the runner points its DOT_NN_MODEL at the session)."""
    fit = config.get("fit") or {}
    method = fit.get("method", "train")
    cv = bool(fit.get("cross_validate"))
    o = resolve_opts(fit)
    base_name, cfg = base_of(fit)
    config["base_preset"] = base_name
    if cfg.DOT_NN_MODEL:
        log(f"[dust-nn] NOTE: the base preset {base_name!r} already uses a dust model "
            f"({cfg.DOT_NN_MODEL}); it is the baseline (in-sample on the rolls it "
            "was trained on)")
    t_prep = time.perf_counter()
    data, prep_by_roll = [], {}
    for r in rolls:
        t0 = time.perf_counter()
        data += dsn.load_roll(r, cfg, log)
        prep_by_roll[r["id"]] = round(time.perf_counter() - t0, 2)
    if not data:
        raise ValueError("no ground-truth frames (save a roll from the debug UI: "
                         "Ground truth → Save as ground-truth roll…)")
    prep_s = round(time.perf_counter() - t_prep, 2)
    ids = list(dict.fromkeys(d["roll"] for d in data))
    n_cand = sum(len(d["y"]) for d in data)
    n_dust = sum(int((d["y"] == 1).sum()) for d in data)
    md = [f"## NN dust dots — {method}{' + cross-validation' if cv else ''}\n",
          f"- base preset: `{base_name}` — its detection is the baseline "
          f"({'its model ' + cfg.DOT_NN_MODEL if cfg.DOT_NN_MODEL else 'the gate cascade + RF post-filter'})",
          f"- {len(data)} frames on {len(ids)} roll(s) ({', '.join(ids)}); "
          f"{n_cand} stage-1 candidates, {n_dust} under an approved dot brush",
          f"- model: {_arch_words(o)}, non-dust candidates sampled "
          f"{o['neg_frac']:g}; threshold fitted for W_FP {o['w_fp']:g} : W_MISS "
          f"{o['w_miss']:g}",
          "- scoring: production's detector (threads, brushes, sources as in "
          "darktable) with the model's dots, the healed picture vs the approved "
          "one (retouch_gt.score_frame; lower = better)", ""]
    model, recs, verdict, extra = None, None, None, {}
    n_fits = 0

    if method == "evaluate":
        if o["model"]:
            model = dust_nn.DustModel.load(o["model"])
            items = [(d["roll"], d["frame"], model, d["roll"]) for d in data]
            md.append(f"Evaluated model `{model.path}` (threshold p "
                      f"{model.threshold:.3f}; in-sample if these frames were in its "
                      "training set).\n")
        else:
            items = [(d["roll"], d["frame"], None, d["roll"]) for d in data]
            md.append("No model given — evaluated the base preset alone.\n")
        recs = score_frames(items, cfg, o, log)
        _table(md, recs)
        _worst(md, recs, "Frames the model made worse:")
    elif method == "train":
        if cv:
            groups = _fold_groups(data, o)
            if len(ids) < 2:
                md.append(f"ONE roll: held out {len(groups)} interleaved frame "
                          "folds — weaker evidence than leave-one-roll-out (the "
                          "folds share the roll's film, scanner and dust).\n")
            items, folds = [], []
            for k, (g, held, tr) in enumerate(groups, 1):
                log(f"[dust-nn] fold {k}/{len(groups)}: hold out {g}")
                m = build_model(tr, o, log, f" fold {k}")
                n_fits += 1 + (o["thr_folds"] if o["thr_folds"] >= 2 else 0)
                items += [(d["roll"], d["frame"], m, g) for d in held]
                fold = {"group": g, "frames": [d["stem"] for d in held],
                        "threshold": m.threshold}
                if session_dir is not None:
                    sub = g.replace("/", "of").replace(" ", "_")
                    _save(m, Path(session_dir) / FOLDS_DIR / sub,
                          {"fold_held_out": g, "base_preset": base_name,
                           "held_out_frames": fold["frames"]})
                    fold["fold_model"] = f"{FOLDS_DIR}/{sub}"
                folds.append(fold)
            recs = score_frames(items, cfg, o, log)
            verdict = verdict_of(recs)
            extra["folds"] = folds
            md.append("### Held out (each frame detected by a model that never saw "
                      "it)\n")
            _table(md, recs)
            agg = _summ(recs)
            md.append(f"**Verdict: {'ADOPT' if verdict['adopt'] else 'DO NOT ADOPT'}**"
                      f" — picture score {agg['base_score']:.0f} (base) → "
                      f"{agg['score']:.0f} (NN); no worse on "
                      f"{verdict['groups_not_worse']}/{verdict['groups']} held-out "
                      f"groups (needs {verdict['need']}); frames better "
                      f"{agg['frames_better']}, worse {agg['frames_worse']}.\n")
            _worst(md, recs, "Held-out frames the model made worse:")
        if not cv or fit.get("cv_final_fit"):
            log(f"[dust-nn] final model: training on ALL {len(data)} frames")
            model = build_model(data, o, log, " final")
            n_fits += 1 + (o["thr_folds"] if o["thr_folds"] >= 2 else 0)
            if not cv:
                recs = score_frames([(d["roll"], d["frame"], model, d["roll"])
                                     for d in data], cfg, o, log)
                md.append("Scores below are IN-SAMPLE (the model trained on these "
                          "frames) — run with cross-validation for the honest "
                          "numbers.\n")
                _table(md, recs)
            md.append(f"Final model: threshold p {model.threshold:.3f} "
                      f"({model.meta['threshold_fit']['how']}).\n")
    else:
        raise ValueError(f"unknown dust_nn method {method!r} (train / evaluate)")

    agg = _summ(recs)
    if model is not None and session_dir is not None and method == "train":
        _save(model, Path(session_dir) / "model", {
            "base_preset": base_name, "trained_on_rolls": ids,
            "trained_on_frames": len(data),
            "git_commit": config.get("git_commit"), "created": config.get("created"),
            "verdict": verdict, "train_options": {k: v for k, v in o.items()}})
        tuning.dump(cfg, str(Path(session_dir) / "fitted_preset.json"))
        md.append("### Model\n\nWritten to this session's `model/` folder, and "
                  "`fitted_preset.json` = the base preset with `DOT_NN_MODEL` "
                  "naming this session. To USE it: copy the `model/` folder to "
                  "`auto_retouch/presets/dust_nn/<name>/`, copy fitted_preset.json "
                  "to `auto_retouch/presets/<preset>.json` with `DOT_NN_MODEL` = "
                  "`<name>`, and pick that preset ('Detect with:' in the debug UI, "
                  "or RETOUCH_PRESET).\n")
    agg["scored"] = ("held-out" if (method == "train" and cv)
                     else "in-sample" if method == "train" else method)
    if verdict:
        agg["verdict"] = "ADOPT" if verdict["adopt"] else "DO NOT ADOPT"
    per_roll = {g: _summ(rs) for g, rs in _groups(recs).items()}
    if method == "train":
        desc = f"train{'+cv' if cv else ''}({_arch_args(o)}, base={base_name})"
    else:
        desc = f"evaluate({o['model'] or 'base'}, base={base_name})"
    out = {
        "method_desc": desc,
        "prep_seconds": prep_s, "prep_seconds_by_roll": prep_by_roll,
        "trial_count": n_fits, "objective_initial": agg["base_score"],
        "objective_final": agg["score"],
        "trace": {"method": f"dust_nn_{method}", "trials": n_fits, "improvements": []},
        "aggregate": agg, "per_roll": per_roll, "per_frame": recs,
        "verdict": verdict, KEY: extra, "report_md": "\n".join(md),
    }
    if model is not None and session_dir is not None and method == "train":
        out["preset_model_field"] = "DOT_NN_MODEL"
    return out


def main():
    import run_calibration as rc
    ap = argparse.ArgumentParser(description="NN dust-dot trainer (stand-alone)")
    ap.add_argument("--method", default="train", choices=["train", "evaluate"])
    ap.add_argument("--cv", action="store_true", help="hold out rolls / frame folds")
    ap.add_argument("--rolls", nargs="+")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override any option, e.g. hidden=16 or members=1")
    ap.add_argument("--adopt", metavar="SESSION",
                    help="install a session's model as preset --name (no training)")
    ap.add_argument("--name", help="the preset + model name for --adopt")
    args = ap.parse_args()
    if args.adopt:
        if not args.name:
            ap.error("--adopt needs --name")
        m, pf = adopt(args.adopt, args.name)
        print(f"model  -> {m}")
        print(f"preset -> {pf}")
        print(f"(pick '{args.name}' in the debug UI's 'Detect with:', or "
              f"RETOUCH_PRESET={args.name})")
        return 0
    rolls = rc.discover_rolls(args.rolls)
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
