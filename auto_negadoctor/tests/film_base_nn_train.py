"""Train / cross-validate / evaluate the NN film base (specs/10_nn_film_base.md).

The engine behind the calibration kind `film_base_nn` (run_calibration.py wires it
into the shared runner as a TRAINER of the `film_base` stage). Methods:

  train     train an ensemble of cell-scoring networks on the approved film bases
            of the selected rolls. With `cross_validate`, first LEAVE-ONE-ROLL-OUT:
            per held-out roll, fit everything (feature scaling, the networks, the
            bias) on the OTHER rolls only and score the held-out roll against the
            base preset's own film base (its model; where it names none there
            is no baseline base: every roll counts wrong) -> the ADOPT / DON'T
            verdict. The
            final model (trained on ALL rolls) is written when not cross-validating,
            or with `cv_final_fit`.
  evaluate  score a saved model (`model` = name / folder / session) — or, with no
            model, the baseline film base alone — on the selected rolls. No torch.

Scoring is the film_base kind's metric: per roll, the worst-channel density error
(D) of the chosen base vs your approved base; a roll is right within base_tol_d;
objective = sum over rolls of the error beyond base_tol_d. The prediction goes
through film_base_nn.FilmBaseModel (numpy) — production's code — so held-out
numbers are what a new roll will see.

The network (numpy mirror: film_base_nn.forward): per colour cell,
Linear -> GELU (per hidden layer) -> Linear = one score. Loss per roll = a
class-balanced BCE (is this cell within pos_d of the approved colour?) +
w_pool x the squared error (in units of 0.01 D) of the softmax-pooled colour.
Full-batch Adam; the members differ by seed.

CLI (stand-alone; normally run through run_calibration.py --config <film_base_nn>):
  uv run python auto_negadoctor/tests/film_base_nn_train.py --method train --cv
      [--rolls ...] [--set hidden=32 ...]
"""

import argparse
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
import film_base_nn as fbn            # noqa: E402
import film_base_nn_dataset           # noqa: E402
from common.calibration import runner  # noqa: E402

DEFAULTS = fbn.TRAIN_DEFAULTS
TOLERANCE_DEFAULTS = fbn.TOLERANCE_DEFAULTS
X_CLIP = 8.0             # standardized features are clipped to +-this (both sides)


def resolve_opts(fit):
    o = dict(DEFAULTS)
    o.update({k: v for k, v in fit.items() if k in DEFAULTS and v is not None
              and (v != "" or k == "hidden")})
    tol = dict(TOLERANCE_DEFAULTS)
    tol.update({k: v for k, v in (fit.get("tolerances") or {}).items()
                if v is not None and v != ""})
    o["tolerances"] = tol
    o["hidden"] = [int(v) for v in str(o["hidden"]).replace(" ", "").split(",") if v]
    if not o["base_preset"] and fit.get("method") == "evaluate" and o["model"]:
        o["base_preset"] = fbn.model_meta(o["model"]).get("base_preset") or ""
    o["base_preset"] = o["base_preset"] or an.DEFAULT_PRESET
    for k in ("ensemble", "epochs", "seed", "bias", "train_bw"):
        o[k] = int(o[k])
    for k in ("lr", "weight_decay", "w_pool", "pos_d", "mode_radius"):
        o[k] = float(o[k])
    return o


# ---------------------------------------------------------------------------
# Training (torch, lazily imported)
# ---------------------------------------------------------------------------

def _device(name):
    import torch
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def _standardizer(rolls):
    X = np.concatenate([r["X"] for r in rolls])
    return X.mean(axis=0), X.std(axis=0) + 1e-9


def _std(X, mu, sd):
    return np.clip((X - mu) / sd, -X_CLIP, X_CLIP)


def train_member(rolls, mu, sd, o, seed, log=print, tag=""):
    """One cell-scoring network on `rolls` (datasets) -> numpy weights dict
    (prefix-free names: l{i}.w / l{i}.b / head.w / head.b)."""
    try:
        import torch
    except ImportError as e:
        raise SystemExit("training the NN film base needs the optional torch stack "
                         f"— run `uv sync --group nn` ({e})")
    dev = _device(o["device"])
    torch.manual_seed(seed)
    T = []
    for r in rolls:
        y = np.log10(np.asarray(r["gt_norm"], np.float64))
        lab = (np.abs(r["m"] - y).max(axis=1) <= o["pos_d"]).astype(np.float32)
        T.append(tuple(torch.tensor(a, dtype=torch.float32, device=dev) for a in (
            _std(r["X"], mu, sd), r["m"], np.log(r["cnt"].astype(np.float64)),
            y, lab)))
    net = make_net(o["hidden"]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=o["lr"], weight_decay=o["weight_decay"])
    for ep in range(o["epochs"]):
        opt.zero_grad()
        loss = 0.0
        for X, m, lc, y, lab in T:
            z = net(X)[:, 0]
            pw = (1 - lab).sum() / lab.sum().clamp(min=1)
            bce = torch.nn.functional.binary_cross_entropy_with_logits(
                z, lab, pos_weight=pw)
            p = torch.softmax(z + lc, 0)
            pool = (((p @ m) - y) ** 2).sum() / 1e-4
            loss = loss + bce + o["w_pool"] * pool
        loss = loss / len(T)
        loss.backward()
        opt.step()
        if ep == o["epochs"] - 1:
            log(f"[film-base-nn]{tag} seed {seed}: final loss {loss.item():.4f}")
    return export_net(net)


def make_net(hidden):
    """The torch cell scorer: (Linear -> GELU) per hidden size -> Linear(1)."""
    import torch
    layers, n_in = [], fbn.N_FEATURES
    for h in hidden:
        layers += [torch.nn.Linear(n_in, h), torch.nn.GELU()]
        n_in = h
    layers.append(torch.nn.Linear(n_in, 1))
    return torch.nn.Sequential(*layers)


def export_net(net):
    """Torch net -> the numpy weights film_base_nn.forward reads (prefix-free
    names: l{i}.w / l{i}.b / head.w / head.b)."""
    import torch
    w, i = {}, 0
    for mod in net:
        if isinstance(mod, torch.nn.Linear):
            name = "head" if mod is net[-1] else f"l{i}"
            w[name + ".w"] = mod.weight.detach().cpu().numpy().astype(np.float64)
            w[name + ".b"] = mod.bias.detach().cpu().numpy().astype(np.float64)
            i += 1
    return w


def build_model(rolls, o, log=print, tag=""):
    """Train the ensemble on `rolls` and fit the bias on them -> FilmBaseModel.
    The bias is the COLOUR rolls' median residual per channel; when B&W rolls
    are among `rolls` (train_bw) they get their own, `bias_bw`: the median of
    their channel-mean residuals (B&W mode applies one value to every channel)."""
    mu, sd = _standardizer(rolls)
    weights = {"mu": mu, "sd": sd}
    for k in range(o["ensemble"]):
        for n, v in train_member(rolls, mu, sd, o, o["seed"] + k, log, tag).items():
            weights[f"m{k}.{n}"] = v
    meta = {"kind": fbn.MODEL_KIND, "feature_version": fbn.FEATURE_VERSION,
            "members": o["ensemble"], "hidden": list(o["hidden"]),
            "mode_radius": o["mode_radius"], "bias": [0.0, 0.0, 0.0],
            "feature_names": list(fbn.FEATURE_NAMES)}
    model = fbn.FilmBaseModel(meta, weights)
    if o["bias"]:
        def resid(r):
            return (model.predict_cells(r, bias=False)[0]
                    - np.log10(np.asarray(r["gt_norm"])))
        colour = [r for r in rolls if not r.get("bw")]
        if colour:
            model.bias = np.median([resid(r) for r in colour], axis=0)
            model.meta["bias"] = [float(v) for v in model.bias]
        bw = [r for r in rolls if r.get("bw")]
        if bw:
            model.bias_bw = float(np.median([float(np.mean(resid(r))) for r in bw]))
            model.meta["bias_bw"] = model.bias_bw
    return model


def combine(colour, bw):
    """One model: `colour`'s network + `bw` as its SEPARATE B&W network (meta
    `bw_net`, weights under film_base_nn.BW_PREFIX) — B&W mode runs it."""
    meta = {k: v for k, v in colour.meta.items() if k != "bw_net"}
    meta["bw_net"] = {k: bw.meta[k] for k in ("members", "hidden", "mode_radius",
                                               "bias", "bias_bw", "feature_names")
                      if k in bw.meta}
    w = {k: v for k, v in colour.weights.items() if not k.startswith(fbn.BW_PREFIX)}
    w.update({fbn.BW_PREFIX + k: v for k, v in bw.weights.items()})
    return fbn.FilmBaseModel(meta, w)


TRAIN_BW_MODES = {0: "the network trains on the colour rolls only, so every "
                     "model is held out on them",
                  1: "they TRAIN the same network too, with their own correction",
                  2: "a SEPARATE B&W network trains on them alone (the colour "
                     "network on the colour rolls alone); B&W mode runs it"}


class _Networks:
    """The networks a session trains, and on which rolls (`train_bw`):
    0 = one network on the colour rolls; 1 = one network on colour + B&W rolls;
    2 = the colour network + a SEPARATE B&W network on the B&W rolls only,
    combined into one model (`combine`). `model(held)` = the model that never
    saw `held`: each network trained without it, or that network's all-rolls
    model (built once) when `held` isn't among its rolls; `model()` = the final
    model. Returns (model, the rolls its networks trained on)."""

    def __init__(self, data, o, log):
        colour = [d for d in data if not d["bw"]]
        bw = [d for d in data if d["bw"]]
        self.parts = {"main": list(data) if o["train_bw"] == 1 else colour}
        if o["train_bw"] == 2 and bw:
            self.parts["bw"] = bw
        self.o, self.log, self.n_nets, self._all = o, log, 0, {}

    def rolls(self):
        return [d for p in self.parts.values() for d in p]

    def _part(self, name, held, tag):
        rolls = self.parts[name]
        if held is not None and any(d is held for d in rolls):
            tr = [d for d in rolls if d is not held]
            self.n_nets += self.o["ensemble"]
            return build_model(tr, self.o, self.log, tag), tr
        if name not in self._all:
            self.n_nets += self.o["ensemble"]
            self._all[name] = build_model(
                rolls, self.o, self.log,
                " all B&W rolls" if name == "bw" else " all rolls")
        return self._all[name], rolls

    def model(self, held=None, tag=""):
        m, tr = self._part("main", held, tag)
        trained = list(tr)
        if "bw" in self.parts:
            b, trb = self._part("bw", held, tag + " B&W net")
            m = combine(m, b)
            trained += trb
        return m, [d["roll"] for d in trained]


# ---------------------------------------------------------------------------
# Scoring — production's numpy model on the cached cells
# ---------------------------------------------------------------------------

def score_roll(ds, model, tol):
    """One roll's record: the NN base (model; None = the baseline only) and the
    baseline base (the base preset's own film base), both vs the approved base.
    A B&W roll is predicted in the model's B&W mode, as production does."""
    gt = ds["gt_norm"]
    bw = bool(ds.get("bw"))
    an_norm = ds.get("baseline_norm", ds.get("analytical_norm"))
    berr = rqt_density(an_norm, gt) if an_norm else 1.0
    rec = {"roll": ds["roll"], "bw": bw, "stem": ds["gt"]["stem"],
           "gt_source": ds["gt"]["source"], "gt_value": ds["gt_how"],
           "analytical_stem": ds.get("baseline_stem", ds.get("analytical_stem")),
           "base_error_d": round(berr, 4), "base_right": berr <= tol,
           "gt_norm": [round(float(v), 4) for v in gt],
           "analytical_norm": [round(float(v), 4) for v in an_norm] if an_norm else None}
    if model is None:
        rec.update(error_d=rec["base_error_d"], right=rec["base_right"])
        return rec
    col, p, near = model.predict_cells(ds, bw=bw)
    nn = [float(v) for v in 10.0 ** col]
    err = rqt_density(nn, gt)
    rec.update(error_d=round(err, 4), right=err <= tol,
               nn_norm=[round(v, 4) for v in nn], mass=round(float(p[near].sum()), 3))
    return rec


def rqt_density(a, b):
    import run_quality_tests as rqt
    return rqt.density_error(a, b)


def _summ(recs, tol, split=True):
    """The aggregate over every scored roll (the verdict's), plus with `split`
    the colour / B&W rolls' own wrong counts + median errors (colour_* / bw_*)."""
    errs = [r["error_d"] for r in recs]
    berrs = [r["base_error_d"] for r in recs]
    out = {
        "n_rolls": len(recs),
        "wrong_rolls": sum(1 for r in recs if not r["right"]),
        "base_wrong_rolls": sum(1 for r in recs if not r["base_right"]),
        "new_wrong_rolls": sum(1 for r in recs if r["base_right"] and not r["right"]),
        "objective": float(sum(max(0.0, e - tol) for e in errs)),
        "base_objective": float(sum(max(0.0, e - tol) for e in berrs)),
        "median_error_d": float(np.median(errs)) if errs else 0.0,
        "base_median_error_d": float(np.median(berrs)) if berrs else 0.0,
        "max_error_d": float(max(errs)) if errs else 0.0,
        "base_max_error_d": float(max(berrs)) if berrs else 0.0,
        "base_tol_d": tol,
    }
    if split:
        for name, sel in (("colour", False), ("bw", True)):
            sub = _summ([r for r in recs if bool(r.get("bw")) == sel], tol, False)
            for k in ("n_rolls", "wrong_rolls", "base_wrong_rolls",
                      "median_error_d", "base_median_error_d"):
                out[f"{name}_{k}"] = sub[k]
    return out


def _split_line(agg):
    """'colour rolls …; B&W rolls …' — the verdict is over both."""
    parts = []
    for name, label in (("colour", "colour"), ("bw", "B&W (B&W mode)")):
        if agg.get(f"{name}_n_rolls"):
            parts.append(f"{agg[f'{name}_n_rolls']} {label} roll(s): wrong "
                         f"{agg[f'{name}_base_wrong_rolls']} -> "
                         f"{agg[f'{name}_wrong_rolls']}, median "
                         f"{agg[f'{name}_base_median_error_d']:.4f} -> "
                         f"{agg[f'{name}_median_error_d']:.4f} D")
    return "; ".join(parts)


def _hb():
    import heldout_baseline
    return heldout_baseline


def _heldout_baselines(recs, base_preset, tol, gt_now=None, data=None):
    """Where the base preset's film-base model was TRAINED on a roll, replace the
    roll's (in-sample) baseline error with a held-out one: with `data` (the
    rolls' datasets), its KEPT fold model for the roll scored on the roll's
    current approved base (§, heldout_baseline.fold_source; rec["base_refold"]),
    else its own held-out error recorded in its training session (†) — unless
    the approved base changed since (another frame / source): the model then
    never learned this target, so its live score is already a held-out one — or
    its ground truth changed otherwise (`gt_now`, heldout_baseline.stale_reason).
    Returns [(roll, session, live error)] of the † ones."""
    cfg = an._tuning.load(base_preset)
    if not cfg.FILM_BASE_NN_MODEL:
        return []
    try:
        m = fbn.get_model(cfg.FILM_BASE_NN_MODEL)
    except (OSError, ValueError, KeyError):
        return []
    fsess, frec = (_hb().fold_source(m, "film_base_nn") if data is not None
                   else (None, {}))
    by_roll = {d["roll"]: d for d in data or []}
    sess, rec = _hb().recorded(m, "film_base_nn")
    subs = []
    for r in recs:
        fr_ = frec.get(r["roll"])
        if fr_ is not None and r["roll"] in by_roll:
            try:
                fm = fbn.FilmBaseModel.load(_hb().fold_model_dir(fsess, fr_))
            except (OSError, ValueError, KeyError):
                fm = None
            if fm is not None:
                # the base model's fold model (trained without this roll) on the
                # roll's CURRENT approved base
                live = r["base_error_d"]
                r["base_error_d_insample"] = live
                r["base_error_d"] = score_roll(by_roll[r["roll"]], fm, tol)["error_d"]
                r["base_right"] = r["base_error_d"] <= tol
                r["base_from"] = r["base_refold"] = fsess
                r["base_refold_live"] = f"{live:.4f} D"
                r.pop("base_stale", None)
                continue
        old = rec.get(r["roll"])
        if old is None or old.get("error_d") is None:
            continue
        if (old.get("stem"), old.get("gt_source")) != (r["stem"], r["gt_source"]):
            continue
        why = _hb().stale_reason(old, r["roll"], (gt_now or {}).get(r["roll"]), m)
        if why:
            r["base_stale"] = f"{sess}: {why}"
            continue
        live = r["base_error_d"]
        r["base_error_d_insample"] = live
        r["base_error_d"] = float(old["error_d"])
        r["base_right"] = r["base_error_d"] <= tol
        r["base_from"] = sess
        subs.append((r["roll"], sess, f"{live:.4f} D"))
    return subs


def verdict_of(agg):
    """ADOPT when no roll the baseline film base gets right goes wrong, and the
    model gets fewer rolls wrong — or as few, with no larger total excess error
    and no larger median error."""
    adopt = agg["new_wrong_rolls"] == 0 and (
        agg["wrong_rolls"] < agg["base_wrong_rolls"]
        or (agg["wrong_rolls"] == agg["base_wrong_rolls"]
            and agg["objective"] <= agg["base_objective"]
            and agg["median_error_d"] <= agg["base_median_error_d"]))
    return {"adopt": adopt, "wrong": agg["wrong_rolls"],
            "base_wrong": agg["base_wrong_rolls"], "new_wrong": agg["new_wrong_rolls"],
            "objective": agg["objective"], "base_objective": agg["base_objective"]}


def _table(md, recs):
    md.append("| roll | approved base | baseline (frame) | baseline err | NN err "
              "| NN cluster weight |")
    md.append("|---|---|---|---|---|---|")
    for r in recs:
        md.append(f"| {r['roll']}{' (B&W)' if r.get('bw') else ''} | "
                  f"{r['gt_source']} {r['stem']} | "
                  f"{r.get('analytical_stem') or '-'} | {r['base_error_d']:.4f}"
                  f"{'' if r['base_right'] else ' ✗'}"
                  f"{_hb().mark(r)} | {r['error_d']:.4f}"
                  f"{'' if r['right'] else ' ✗'} | {r.get('mass', '-')} |")
    md.append("")


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------

def train(rolls, config, session_dir=None, log=print):
    """Run one film_base_nn session. Returns the runner's results dict (+ a
    `report_md` body); writes the model to session_dir/model when one is trained
    and asks the runner for a fitted_stage.json (`stage_model_field`)."""
    fit = config.get("fit") or {}
    refold = None
    if fit.get("method") == "refold":
        # rebuild a recorded session's fold models: its own options + base preset,
        # the ground truth as it was then (heldout_baseline "KEPT FOLD MODELS")
        refold, fit, rolls = _hb().refold_setup(fit, "film_base_nn")
        config["rolls"] = [r["id"] for r in rolls]
        config["gt_as_of"] = json.loads((refold / "config.json").read_text(
            encoding="utf-8"))["created"]
        log(f"[film-base-nn] refold {refold.name}: its options + base preset "
            f"{fit.get('base_preset')!r}, ground truth as of {config['gt_as_of']}")
    method = fit.get("method", "train")
    cv = bool(fit.get("cross_validate"))
    o = resolve_opts(fit)
    tol = float(o["tolerances"]["base_tol_d"])
    t_prep = time.perf_counter()
    # `data` = every roll SCORED (colour + B&W, each with an approved base);
    # `nets` (_Networks) = which networks learn from which of them (train_bw).
    # A B&W roll no network trains on is held out by every model.
    if o["train_bw"] not in TRAIN_BW_MODES:
        raise ValueError(f"train_bw must be 0, 1 or 2 (got {o['train_bw']})")
    prep_by_roll, data = {}, []
    for r in rolls:
        t0 = time.perf_counter()
        ds = film_base_nn_dataset.load_roll(r, o["base_preset"], log)
        prep_by_roll[r["id"]] = round(time.perf_counter() - t0, 2)
        if not ds.get("gt") or ds.get("gt_norm") is None:
            log(f"[film-base-nn] roll {r['id']}: no approved film base (no session "
                "where you tuned the look or set the base) — not used")
            continue
        if ds["bw"]:
            log(f"[film-base-nn] roll {r['id']}: B&W — scored in the model's B&W "
                "mode; " + {0: "not trained on (train_bw=0)",
                            1: "trains the network too (train_bw=1)",
                            2: "trains the separate B&W network (train_bw=2)"}
                [o["train_bw"]])
        data.append(ds)
    if refold is not None:
        # score only the rolls that session recorded folds for (before
        # 2026-12-12 B&W rolls were neither trained on nor scored)
        had = _hb().recorded_fold_rolls(refold, "film_base_nn")
        for d in data:
            if d["roll"] not in had:
                log(f"[film-base-nn] {d['roll']}: no fold recorded in "
                    f"{refold.name} — not scored")
        data = [d for d in data if d["roll"] in had]
    nets = _Networks(data, o, log)
    if not any(not d["bw"] for d in data):
        raise ValueError("no colour roll with an approved film base")
    prep_s = round(time.perf_counter() - t_prep, 2)
    gt_now = _hb().gt_digests(rolls, "film_base_nn")   # stale-baseline check
    ids = [d["roll"] for d in nets.rolls()]
    log(f"[film-base-nn] {len(data)} roll(s) with an approved base, "
        f"{sum(1 for d in data if d['bw'])} of them B&W; training on "
        f"{len(ids)}: {', '.join(ids)}")

    base_recs = [score_roll(d, None, tol) for d in data]
    obj_init = _summ(base_recs, tol)["objective"]
    md = [f"## NN film base — {method}{' + leave-one-roll-out CV' if cv else ''}\n",
          f"- base preset: `{o['base_preset']}` (its vignette corrects the frames; "
          "its own film base — its model; none where it names none, every roll "
          "then counts wrong — is the baseline)",
          f"- network: hidden {o['hidden'] or 'none (linear)'}, ensemble "
          f"{o['ensemble']}; {fbn.N_FEATURES} features per colour cell "
          f"({fbn.CELL_D:g} D cubes, frames at {fbn.CANON_W} px wide)",
          f"- training: {o['epochs']} full-batch Adam steps, lr {o['lr']:g}, weight "
          f"decay {o['weight_decay']:g}, w_pool {o['w_pool']:g}, labels within "
          f"{o['pos_d']:g} D; pooling radius {o['mode_radius']:g} D; bias "
          f"{'on' if o['bias'] else 'off'}",
          f"- B&W rolls: scored in the model's B&W mode (one correction on every "
          f"channel) and counted in the verdict; "
          + f"{TRAIN_BW_MODES[o['train_bw']]} (train_bw={o['train_bw']})",
          f"- scoring: worst-channel density error vs your approved base; right "
          f"within {tol:g} D", ""]
    model, recs, verdict, extra = None, None, None, {}

    if method == "evaluate":
        if o["model"]:
            model = fbn.FilmBaseModel.load(o["model"])
            recs = [score_roll(d, model, tol) for d in data]
            md.append(f"Evaluated model `{model.path}` (in-sample if these rolls "
                      "were in its training set).\n")
        else:
            recs = base_recs
            md.append("No model given — evaluated the base preset's own film base "
                      "(its film-base model).\n")
    elif method == "train":
        if cv:
            if any(len(p) < 2 for p in nets.parts.values()):
                raise ValueError("cross-validation needs >= 2 rolls per network "
                                 "(train_bw=2: >= 2 B&W rolls)")
            recs = []
            for k, held in enumerate(data, 1):
                log(f"[film-base-nn] fold {k}/{len(data)}: hold out {held['roll']}")
                m, tr = nets.model(held, f" fold {k}")
                r = score_roll(held, m, tol)
                r["gt_digest"] = gt_now.get(held["roll"])
                if session_dir is not None:
                    # kept: a later verdict scores it on the roll's ground truth
                    # of THEN (heldout_baseline "KEPT FOLD MODELS")
                    fbn.FilmBaseModel(
                        dict(m.meta, fold_held_out=held["roll"],
                             base_preset=o["base_preset"], trained_on_rolls=tr),
                        m.weights).save(_hb().fold_dir(session_dir, held["roll"]))
                    r["fold_model"] = f"{_hb().FOLDS_DIR}/{held['roll']}"
                recs.append(r)
                log(f"[film-base-nn] fold {k}: {held['roll']} error "
                    f"{r['base_error_d']:.4f} D (baseline) -> {r['error_d']:.4f} "
                    "D (NN)")
            # on rolls the base model was trained on, its baseline is its own
            # held-out result (heldout_baseline), not an in-sample score
            subs = _heldout_baselines(recs, o["base_preset"], tol, gt_now, data)
            for roll, sess, live in subs:
                log(f"[film-base-nn] {roll}: baseline = the base model's held-out "
                    f"result from {sess} (live in-sample {live})")
            for r in recs:
                if r.get("base_refold"):
                    log(f"[film-base-nn] {r['roll']}: baseline = the base model's "
                        f"fold model from {r['base_refold']} on today's ground "
                        f"truth: {r['base_error_d']:.4f} D (live in-sample "
                        f"{r['base_refold_live']})")
            extra["folds"] = recs
            agg_cv = _summ(recs, tol)
            verdict = verdict_of(agg_cv)
            md.append("### Leave-one-roll-out (each roll scored by a model that "
                      "never saw it)\n")
            _table(md, recs)
            md += _hb().note_lines(subs)
            md += _hb().refold_lines(recs)
            md += _hb().stale_lines(recs)
            md.append(f"**Verdict: {'ADOPT' if verdict['adopt'] else 'DO NOT ADOPT'}**"
                      f" — wrong rolls {agg_cv['base_wrong_rolls']} (baseline) -> "
                      f"{agg_cv['wrong_rolls']} (NN), newly wrong "
                      f"{agg_cv['new_wrong_rolls']}; median error "
                      f"{agg_cv['base_median_error_d']:.4f} -> "
                      f"{agg_cv['median_error_d']:.4f} D; max "
                      f"{agg_cv['base_max_error_d']:.4f} -> "
                      f"{agg_cv['max_error_d']:.4f} D.\n")
            md.append(f"Of which {_split_line(agg_cv)}.\n")
        if not cv or fit.get("cv_final_fit"):
            # each network on ALL its rolls (reused when a fold built it)
            log(f"[film-base-nn] final model: all {len(ids)} training roll(s)")
            model, _tr = nets.model(None, " final")
            final = [score_roll(d, model, tol) for d in data]
            extra["final_in_sample"] = final
            if not cv:
                recs = final
                md.append("Scores below are IN-SAMPLE (the model trained on these "
                          "rolls) — run with cross-validation for the honest "
                          "unseen-roll estimate.\n")
                _table(md, recs)
            else:
                md.append("Final model (all training rolls), IN-SAMPLE for "
                          "reference" + ("" if o["train_bw"] else
                                         " — held out on the B&W rolls") + ":\n")
                _table(md, final)
            bwm = model.bw_model or model
            md.append(f"Final model bias (log10 R, G, B): "
                      f"{', '.join(f'{v:+.4f}' for v in model.bias)}"
                      + ("; separate B&W network" if model.bw_model else "")
                      + (f"; B&W bias {bwm.bias_bw:+.4f} (every channel)"
                         if bwm.bias_bw is not None else
                         "; B&W mode: their mean") + "\n")
    else:
        raise ValueError(f"unknown film_base_nn method {method!r} (train / evaluate"
                         " / refold)")
    reproduced = None
    if refold is not None:
        reproduced = _hb().reproduction(refold, "film_base_nn", "error_d",
                                        extra.get("folds") or [])
        md[:0] = _hb().reproduction_lines(reproduced, config["gt_as_of"])
        log(f"[film-base-nn] refold {refold.name}: ground truth "
            f"{'the same' if reproduced['gt_match'] else 'NOT the same'}; max "
            f"|recorded - rebuilt| {reproduced['max_abs_diff']}")

    if method == "evaluate":
        _table(md, recs)
    agg = _summ(recs, tol)
    if model is not None and session_dir is not None and method == "train":
        base_cfg = an._tuning.load(o["base_preset"])
        model.meta.update({
            "base_preset": o["base_preset"],
            "upstream_digests": {"vignette": an._tuning.stage_digest(base_cfg,
                                                                     "vignette")},
            "trained_on_rolls": ids,
            "train_bw": o["train_bw"],
            "git_commit": config.get("git_commit"), "created": config.get("created"),
            "verdict": verdict,
            "train_options": {k: v for k, v in o.items()},
        })
        model.save(Path(session_dir) / "model")
        md.append("### Model\n\nWritten to this session's `model/` folder, and "
                  "`fitted_stage.json` = the base preset's film_base stage with "
                  "`FILM_BASE_NN_MODEL` pointing at it. To USE it: calibration "
                  "manager → Results → *Adopt as stage preset…* (copies the model to "
                  "`presets/stages/film_base/<name>/` and writes "
                  "`presets/stages/film_base/<name>.json`), then pick a preset that "
                  "uses that film_base stage. Retrain the NN crop / inversion on it "
                  "afterwards — they read the film base.\n")

    agg["scored"] = ("out-of-fold (held-out)" if (method == "train" and cv)
                     else "in-sample" if method == "train" else method)
    if verdict:
        agg["verdict"] = "ADOPT" if verdict["adopt"] else "DO NOT ADOPT"
    per_roll = {r["roll"]: {"n": 1, "error_d": r["error_d"], "right": r["right"],
                            "base_error_d": r["base_error_d"], "bw": r["bw"],
                            "approved": r["stem"], "approved_source": r["gt_source"]}
                for r in recs}
    if refold is not None:
        desc = f"refold({refold.name}, base={o['base_preset']})"
    elif method == "train":
        desc = (f"train{'+cv' if cv else ''}(hidden={o['hidden']}, "
                f"ensemble={o['ensemble']}, epochs={o['epochs']}, "
                f"radius={o['mode_radius']:g}, bias={o['bias']}, "
                f"{'train_bw=1, ' if o['train_bw'] else ''}"
                f"base={o['base_preset']})")
    else:
        desc = f"evaluate({o['model'] or 'baseline'}, base={o['base_preset']})"
    out = {
        "method_desc": desc,
        "prep_seconds": prep_s, "prep_seconds_by_roll": prep_by_roll,
        "trial_count": nets.n_nets, "objective_initial": obj_init,
        "objective_final": agg["objective"],
        "trace": {"method": f"film_base_nn_{method}", "trials": nets.n_nets,
                  "improvements": []},
        "aggregate": agg, "per_roll": per_roll, "per_frame": recs,
        "verdict": verdict, "film_base_nn": extra, "report_md": "\n".join(md),
    }
    if reproduced is not None:
        out["reproduces"] = refold.name
        out["reproduction"] = reproduced
    if model is not None and session_dir is not None and method == "train":
        out["stage_model_field"] = "FILM_BASE_NN_MODEL"
    return out


def main():
    import run_calibration as rc
    ap = argparse.ArgumentParser(description="NN film-base trainer (stand-alone)")
    ap.add_argument("--method", default="train",
                    choices=["train", "evaluate", "refold"])
    ap.add_argument("--cv", action="store_true", help="leave-one-roll-out")
    ap.add_argument("--rolls", nargs="+")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override any option, e.g. hidden=32 or base_tol_d=0.02")
    args = ap.parse_args()
    rolls = rc.discover_kind_rolls("film_base_nn", args.rolls)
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
