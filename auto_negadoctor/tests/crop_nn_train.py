"""Train / cross-validate / evaluate the NN crop stage (specs/08_nn_crop.md).

The engine behind the calibration kind `crop_nn` (run_calibration.py wires it into
the shared runner as a TRAINER of the `crop` stage). Methods:

  train     train an ensemble of 1-D edge networks on the hand-drawn crops of the
            selected rolls. With `cross_validate`, first LEAVE-ONE-ROLL-OUT: per
            held-out roll, fit everything (feature scaling, the networks) on the
            OTHER rolls only and score the held-out roll against the base preset's
            analytical crop on the same frames -> the ADOPT / DON'T verdict. The
            final model (trained on ALL rolls) is written when not cross-validating,
            or with `cv_final_fit`.
  evaluate  score a saved model (`model` = name / folder / session) — or, with no
            model, the analytical crop alone — on the selected rolls. Needs no torch.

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
    if not o["base_preset"] and fit.get("method") == "evaluate" and o["model"]:
        o["base_preset"] = crop_nn.model_meta(o["model"]).get("base_preset") or ""
    o["base_preset"] = o["base_preset"] or an.DEFAULT_PRESET
    if o["device"] == "auto":
        o["device"] = _auto_device()
    for k in ("epochs", "batch_edges", "channels", "groups", "ensemble",
              "jitter_views", "seed"):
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
    """Every hand-cropped frame of the selected rolls (B&W rolls are left out —
    production keeps the analytical crop on them)."""

    def __init__(self, datasets, log):
        self.frames = []
        for ds in datasets:
            if ds["bw"]:
                log(f"[crop-nn] roll {ds['roll']}: B&W — not used (the NN crop "
                    "is colour-only; B&W keeps the analytical crop)")
                continue
            for fr in ds["frames"]:
                self.frames.append(dict(fr, roll=ds["roll"]))
        self.n = len(self.frames)
        self.rolls = [f["roll"] for f in self.frames]
        self.roll_ids = list(dict.fromkeys(self.rolls))

    def edge_items(self, idx, views):
        """Padded arrays for edges of frames `idx`: views 'all' (training: every
        jitter view) or 0 (scoring). -> X (N, C, L), M (N, L) bool, G (N,) target
        bin, plus (frame index, edge, view) per item."""
        X, M, G, key = [], [], [], []
        for i in idx:
            fr = self.frames[i]
            hc, wc = fr["canon"]
            dims_c = (wc, hc, wc, hc)
            vs = range(len(fr["views"])) if views == "all" else [views]
            for v in vs:
                for e in range(4):
                    p = crop_nn.edge_input(fr["views"][v][e].astype(np.float32), e)
                    L = p.shape[1]
                    x = np.zeros((p.shape[0], crop_nn.MAX_BINS), np.float32)
                    x[:, :L] = p
                    m = np.zeros(crop_nn.MAX_BINS, bool)
                    m[:L] = True
                    X.append(x)
                    M.append(m)
                    G.append(fr["gt_margins"][e] * dims_c[e])
                    key.append((i, e, v))
        return np.stack(X), np.stack(M), np.asarray(G, np.float32), key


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


def score(data, idx, dists, quantile, wide_floor, W, wide_min_p=0.05):
    """Per-frame records: the NN crop (dists -> margins via crop_nn.decide)
    and the analytical crop, both scored with the crop kind's metric."""
    recs = []
    for i in idx:
        fr = data.frames[i]
        h, w = fr["dims"]
        base = tuple(fr["analytical"])
        if dists is None:
            border, info = base, {}
        else:
            border, info = crop_nn.decide(dists[i], fr["canon"], (h, w), base,
                                          wide_floor, quantile, wide_min_p)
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
            "wide_guard": any(str(s_).startswith("analytical")
                              for s_ in info.get("source", [])),
            "wide_rejected": any("unsupported" in str(s_)
                                 for s_ in info.get("source", [])),
        })
    return recs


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
    method = fit.get("method", "train")
    cv = bool(fit.get("cross_validate"))
    o = resolve_opts(fit)
    W = float(o["tolerances"]["containment_weight"])
    q = decision_quantile(o["tolerances"])
    base_cfg = an._tuning.load(o["base_preset"])
    wide_floor = base_cfg.BORDER_MAX_FRAC if o["wide_guard"] else None
    wmp = float(o["wide_guard_min_p"])
    t_prep = time.perf_counter()
    prep_by_roll, datasets = {}, []
    for r in rolls:
        t0 = time.perf_counter()
        datasets.append(crop_nn_dataset.load_roll(r, o["base_preset"],
                                                  o["jitter_views"], log))
        prep_by_roll[r["id"]] = round(time.perf_counter() - t0, 2)
    data = Data(datasets, log)
    if data.n == 0:
        raise ValueError("no hand-cropped colour frames on the selected rolls")
    prep_s = round(time.perf_counter() - t_prep, 2)
    log(f"[crop-nn] {data.n} hand-cropped frames over {len(data.roll_ids)} "
        f"roll(s); margin = {q:.3f}-quantile (containment weight {W:g}); "
        f"device {o['device']}")

    all_idx = list(range(data.n))
    base_recs = score(data, all_idx, None, q, wide_floor, W, wmp)
    obj_init = _summ(base_recs, W)["objective"]
    md = [f"## NN crop — {method}{' + leave-one-roll-out CV' if cv else ''}\n",
          f"- base preset: `{o['base_preset']}` (its vignette + film base feed the "
          "profiles; its analytical crop is the baseline)",
          f"- decision: margin = the {q:.3f}-quantile of each edge's predicted "
          f"distribution (containment weight W = {W:g}"
          + (", quantile set explicitly" if o["tolerances"].get("quantile")
             not in (None, "") else " → W/(1+W)") + ")"
          + ("; wide-rebate guard ON (an analytical margin past BORDER_MAX_FRAC "
             f"{base_cfg.BORDER_MAX_FRAC:g} that is deeper than the NN's is kept "
             f"when the NN gives it ≥ {o['wide_guard_min_p']:g} probability)"
             if wide_floor is not None else "; wide-rebate guard off"),
          f"- network: {o['channels']} channels, dilations {list(o['dilations'])}, "
          f"GroupNorm {o['groups']}, dropout {o['dropout']}, ensemble "
          f"{o['ensemble']}; inputs {crop_nn.N_INPUT} channels x up to "
          f"{crop_nn.MAX_BINS} bins",
          f"- training: {o['epochs']} epochs, batch {o['batch_edges']} edges, AdamW "
          f"lr {o['lr']} wd {o['weight_decay']}, target sigma {o['sigma_bins']} "
          f"bins, {o['jitter_views']} film-base jitter view(s), device {o['device']}",
          "- scoring: the crop kind's metric (export px; over-trim + W·under-trim, "
          "frame-area fractions) vs the base preset's analytical crop", ""]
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
                         wide_floor if model.meta.get("wide_guard", True) else None,
                         W, wmp)
            md.append(f"Evaluated model `{model.path}` (in-sample if these rolls "
                      "were in its training set).\n")
        else:
            recs = base_recs
            md.append("No model given — evaluated the ANALYTICAL crop alone.\n")
    elif method == "train":
        if cv:
            if len(data.roll_ids) < 2:
                raise ValueError("cross-validation needs >= 2 rolls")
            oof, folds, oof_dists = [None] * data.n, [], {}
            for k, held in enumerate(data.roll_ids, 1):
                tr = [i for i in all_idx if data.rolls[i] != held]
                te = [i for i in all_idx if data.rolls[i] == held]
                log(f"[crop-nn] fold {k}/{len(data.roll_ids)}: hold out {held} "
                    f"({len(te)} frames), train on {len(tr)}")
                m = _net().build_model(data, tr, o, q, log, f" fold {k}")
                n_nets += o["ensemble"]
                d = predict_frames(m, data, te)
                oof_dists.update(d)
                fr = score(data, te, d, q, wide_floor, W, wmp)
                for i, r in zip(te, fr):
                    oof[i] = r
                s = _summ(fr, W)
                s["roll"] = held
                folds.append(s)
                log(f"[crop-nn] fold {k}: held-out crop objective "
                    f"{s['base_objective']:.4f} (analytical) -> {s['objective']:.4f} "
                    f"(NN); violations {s['base_containment_violations']} -> "
                    f"{s['containment_violations']}")
            recs = oof
            wins = sum(1 for f in folds if f["objective"] < f["base_objective"])
            need = math.ceil(0.75 * len(folds))
            tot, btot = (sum(f["objective"] for f in folds),
                         sum(f["base_objective"] for f in folds))
            adopt = wins >= need and tot < btot
            verdict = {"adopt": adopt, "wins": wins, "folds": len(folds),
                       "needed": need, "objective": tot, "base_objective": btot}
            extra["folds"] = folds
            md.append("### Leave-one-roll-out (each roll scored by a model that "
                      "never saw it)\n")
            md.append("| held-out roll | frames | analytical objective | NN objective "
                      "| Δ | over-trim (NN / analytical) | under-trim (NN / analytical)"
                      " | violations (NN / analytical) | median edge error (NN / "
                      "analytical) |")
            md.append("|---|---|---|---|---|---|---|---|---|")
            for f in folds:
                md.append(
                    f"| {f['roll']} | {f['n']} | {f['base_objective']:.4f} | "
                    f"{f['objective']:.4f} | {f['objective'] - f['base_objective']:+.4f}"
                    f" | {f['total_overtrim_area']:.4f} / "
                    f"{f['base_total_overtrim_area']:.4f} | "
                    f"{f['total_undertrim_area']:.4f} / "
                    f"{f['base_total_undertrim_area']:.4f} | "
                    f"{f['containment_violations']} / "
                    f"{f['base_containment_violations']} | "
                    f"{_pct(f['median_edge_err'])} / {_pct(f['base_median_edge_err'])} |")
            md.append("")
            md.append(f"**Verdict: {'ADOPT' if adopt else 'DO NOT ADOPT'}** — NN "
                      f"better on {wins}/{len(folds)} held-out rolls (needs {need}); "
                      f"total held-out objective {tot:.4f} vs analytical "
                      f"{btot:.4f} ({(tot - btot) / max(btot, 1e-12):+.0%}).\n")
            # how the decision quantile trades the two errors (informational: the
            # session uses the fixed q above — picking q here would flatter it)
            md.append("Held-out objective at other decision quantiles (diagnostic; "
                      "not used to pick anything):\n")
            md.append("| quantile | objective | over-trim | under-trim | violations |")
            md.append("|---|---|---|---|---|")
            for qq in sorted({0.5, 0.7, 0.8, q, 0.9, 0.95}):
                ss = _summ(score(data, all_idx, oof_dists, qq, wide_floor, W, wmp), W)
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
                             wide_floor, W, wmp)
                md.append("Scores below are IN-SAMPLE (the model trained on these "
                          "frames) — run with cross-validation for the honest "
                          "unseen-roll estimate.\n")
    else:
        raise ValueError(f"unknown crop_nn method {method!r} (train / evaluate)")

    agg = _summ(recs, W)
    md.append("### Edge errors (|crop line − your line|, fraction of the edge's "
              "dimension)\n")
    md.append("| | median | p90 | max | edges > 0.5% |")
    md.append("|---|---|---|---|---|")
    md.append(f"| analytical | {_pct(agg['base_median_edge_err'])} | "
              f"{_pct(agg['base_p90_edge_err'])} | {_pct(agg['base_max_edge_err'])} | "
              f"{agg['base_edges_over_half_pct']} |")
    md.append(f"| NN | {_pct(agg['median_edge_err'])} | {_pct(agg['p90_edge_err'])} | "
              f"{_pct(agg['max_edge_err'])} | {agg['edges_over_half_pct']} |")
    md.append("")
    guarded = [r for r in recs if r.get("wide_guard")]
    if guarded:
        md.append("Wide-rebate guard kept the analytical margin (network-supported) "
                  "on: " + ", ".join(f"{r['roll']}/{r['stem']}" for r in guarded)
                  + "\n")
    rejected = [r for r in recs if r.get("wide_rejected")]
    if rejected:
        md.append("Wide-rebate guard REJECTED an analytical wide trim the network "
                  "gave < wide_guard_min_p support on: "
                  + ", ".join(f"{r['roll']}/{r['stem']}" for r in rejected) + "\n")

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
    if method == "train":
        desc = (f"train{'+cv' if cv else ''}(epochs={o['epochs']}, "
                f"ensemble={o['ensemble']}, ch={o['channels']}, q={q:.3f}, "
                f"base={o['base_preset']})")
    else:
        desc = f"evaluate({o['model'] or 'analytical'}, base={o['base_preset']})"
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
    if model is not None and session_dir is not None and method == "train":
        out["stage_model_field"] = "CROP_NN_MODEL"
    return out


def main():
    ap = argparse.ArgumentParser(description="NN crop trainer (stand-alone)")
    ap.add_argument("--method", default="train", choices=["train", "evaluate"])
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
