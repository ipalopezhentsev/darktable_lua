"""Reproducible, RECORDED calibration sessions (spec 05) — auto_negadoctor.

The shared engine (optimizers, recorded-session lifecycle, CLI) lives in
`common/calibration/runner.py`; this module supplies only the negadoctor-specific
pieces: the per-kind EVALUATORS (the metric), roll discovery, the parallel map, the
per-kind cosmetics, and the `--review` debug-UI hook — wired through a
`runner.CalibrationAdapter`.

Four optimizer KINDS (+ the inversion_nn trainer), each with its own metric and
history index (INDEX_<kind>.md), listed in PIPELINE order:

  vignette   per roll: did fit_vignette_profile produce a valid fit? + its residual.
  film_base  per roll: density error of the chosen global film base vs the
             APPROVED base (your override, else the inversion GT session's
             stored winner); zero when every roll is within base_tol_d.
  crop       total OVER-TRIM (fraction of frame area of content the detected crop
             removed inside the user's hand-drawn rect); containment is a HARD
             constraint.
  inversion  median histogram EMD between the algorithm's RENDER and the user's
             GT-param render over the content crop; rendered hard-clip is a HARD
             constraint.

TUNING ORDER = pipeline order: vignette, then film_base (measured on vignette-
corrected frames), then crop (needs the base), then inversion. RECORD-ONLY: the
runner never edits auto_negadoctor.py; the user adopts fitted values by hand.

Run (evaluate the current algorithm, no search):
  uv run python auto_negadoctor/tests/run_calibration.py \
      --config .../configs/inversion_default.json --method none
Run a fit:           ... --method coordinate_descent
Review a session:    ... --review <session_dir> [roll_id]
"""

import contextlib
import json
import shutil
import subprocess
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import cv2

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR.parent.parent))   # repo root -> common
sys.path.insert(0, str(TESTS_DIR.parent))
sys.path.insert(0, str(TESTS_DIR))


def _apply_base_preset_from_argv(argv):
    """Select the preset this session calibrates ON TOP OF before auto_negadoctor
    is imported: its DEFAULT_TUNING (the base of every trial's cfg, and every
    function default) is fixed at import. `--base-preset NAME` wins, else the
    --config's `fit.base_preset`; it is applied as $NEGA_PRESET. Only when this
    file runs as the session's own process (the CLI / the manager's job)."""
    name = None
    for i, a in enumerate(argv):
        if a == "--base-preset" and i + 1 < len(argv):
            name = argv[i + 1]
        elif a.startswith("--base-preset="):
            name = a.split("=", 1)[1]
    if name is None:
        for i, a in enumerate(argv):
            path = (argv[i + 1] if a == "--config" and i + 1 < len(argv)
                    else a.split("=", 1)[1] if a.startswith("--config=") else None)
            if path:
                try:
                    name = ((json.loads(Path(path).read_text()).get("fit") or {})
                            .get("base_preset")) or None
                except (OSError, ValueError):
                    pass
    if name:
        if str(name).startswith("nn:"):
            raise SystemExit(f"base preset {name!r}: an NN model can't be a base for "
                             "constant fitting — name its tuning preset instead")
        os.environ["NEGA_PRESET"] = str(name)


if __name__ == "__main__":
    _apply_base_preset_from_argv(sys.argv[1:])

import auto_negadoctor as an          # noqa: E402
import nega_model as nm               # noqa: E402
import run_quality_tests as rqt       # noqa: E402
import calibration_registry as reg    # noqa: E402
import nn_spec                        # noqa: E402  (torch-free)
import crop_nn                        # noqa: E402  (torch-free: the NN crop stage)
import nn_direct                      # noqa: E402  (torch-free: the direct NN inversion)
import film_base_nn                   # noqa: E402  (torch-free: the NN film base)
import retrain_chain                  # noqa: E402  (the retrain_chain pipeline kind)
from common.calibration import runner  # noqa: E402

CALIB_DIR = TESTS_DIR / "calibrations"
ROLLS_DIR = rqt.ROLLS_DIR
BIG_PENALTY = runner.BIG_PENALTY

# Thin aliases so the evaluator bodies (below) read exactly as before, while the
# generic machinery lives in the shared runner.
_median = runner._median
_proc_cb = runner._proc_cb
_per_roll_summary = runner.per_roll_summary


def _eval_frames(items, fn):
    return runner.eval_frames(ADAPTER, items, fn)


def _map_frames_prep(roll_id, label, fn, items):
    return runner.map_frames_prep(ADAPTER, roll_id, label, fn, items)


METRIC_NAME = {
    retrain_chain.KIND: "each step's own held-out verdict — a step is adopted when "
                        "it wins (see the steps' sessions)",
    "crop": "crop_overtrim_area_fraction (containment HARD unless "
            "containment_weight set -> soft overtrim + W*undertrim)",
    "inversion": "histogram_emd_total (render vs GT-render, picture-vs-picture)",
    "vignette": "vignette_fit_rejected_count + median_residual",
    "film_base": "sum over rolls of the global film base's density error beyond "
                 "base_tol_d vs the APPROVED base (your override, else the "
                 "inversion GT session's stored winner)",
    "inversion_nn": "histogram_emd_total of the NN-CORRECTED render vs GT-render "
                    "(the inversion metric + pixels; with cross-validation every "
                    "frame is scored by a model that never saw its roll)",
    "crop_nn": "crop objective of the NN crop vs your hand-drawn crop: over-trim "
               "+ W*under-trim (frame-area fractions; the crop kind's soft "
               "containment), vs the base preset's analytical crop; with "
               "cross-validation every frame is scored by a model that never saw "
               "its roll",
    "film_base_nn": "the film_base metric for the NN film base (the base COLOUR "
                    "picked from all frames' colours): sum over rolls of the "
                    "density error beyond base_tol_d vs your approved base, vs the "
                    "base preset's analytical film base; with cross-validation "
                    "every roll is scored by a model that never saw it",
    "inversion_nn_direct": "histogram_emd_total of the DIRECT NN's render (params "
                           "predicted from the negative alone) vs GT-render — the "
                           "inversion metric + pixels; with cross-validation every "
                           "frame is scored by a model that never saw its roll",
}


# ---------------------------------------------------------------------------
# Roll discovery
# ---------------------------------------------------------------------------

def discover_image_rolls(roll_ids=None):
    """Rolls with local TIFFs (every kind derives what it needs from them — crop &
    inversion render, vignette captures its envelope). Optionally filtered."""
    rolls = rqt.discover_rolls()
    if roll_ids:
        want = set(roll_ids)
        rolls = [r for r in rolls if r["id"] in want]
    return rolls


# The ground truth each kind needs (rqt.roll_gt_kinds: what a roll's sessions
# reviewed). None = no ground truth: the vignette needs only the TIFFs, so it
# checks every roll.
KIND_GT = {"vignette": None, "film_base": "film_base", "film_base_nn": "film_base",
           "crop": "crop", "crop_nn": "crop", "inversion": "look",
           "inversion_nn": "look", "inversion_nn_direct": "look"}


def kind_gt(kind):
    if kind in KIND_GT:
        return KIND_GT[kind]
    for prefix, gt in (("film_base", "film_base"), ("crop", "crop"),
                       ("inversion", "look")):
        if str(kind).startswith(prefix):
            return gt
    return None


def discover_kind_rolls(kind, roll_ids=None):
    """The rolls `kind` calibrates on: the rolls (with local TIFFs) that are
    ground truth for what it needs — a roll whose film base alone was reviewed
    reaches only the film-base kinds (and the vignette, which needs no ground
    truth). A roll without a "gt" record (a test's stand-in) is kept."""
    need = kind_gt(kind)
    return [r for r in discover_image_rolls(roll_ids)
            if need is None or r.get("gt") is None or need in r["gt"]]


# ---------------------------------------------------------------------------
# Per-kind evaluators. Each returns an `evaluate(overrides) -> result` closure plus
# the rolls it loaded; result = {objective, per_frame, per_roll, aggregate}.
# ---------------------------------------------------------------------------

def _crop_containment_weight(tolerances):
    """How hard the crop objective punishes leaving film border outside the user
    rect. None (the key absent) keeps the original HARD rule (+BIG_PENALTY per
    violating frame). A NUMBER switches to a symmetric soft penalty: objective =
    overtrim_total + W * undertrim_total (both frame-area fractions)."""
    w = tolerances.get("containment_weight")
    return None if w is None else float(w)


def make_crop_evaluator(rolls, tolerances, fit_params=()):
    """Crop detection runs on the per-frame buffer + the global-base dmin, neither of
    which depends on the crop constants. We prep those ONCE and also precompute
    detect_content_crop's heavy trial-INVARIANT pixel math (`_crop_fields`) so per
    trial only the cheap `_crop_decide` runs (reads every fittable crop constant)."""
    prepped, prep_secs = [], {}
    nrolls = len(rolls)
    for i, roll in enumerate(rolls, 1):
        t0 = time.perf_counter()
        print(f"[prep {i}/{nrolls}] roll {roll['id']}: analysing "
              f"{len(roll['images'])} frame(s)…", flush=True)
        frames, _ = an.process_roll(roll["images"], roll["exif"],
                                    progress=_proc_cb(roll["id"]))
        by_stem = {fr["stem"]: fr for fr in frames if not fr.get("error")}
        prep_items = []
        if rqt.gt_manifest_digest(roll["fixtures"]):
            # a saved GT session (untouched = approved): one verdict per frame,
            # hand-drawn or the approved auto crop (rqt._load_gt_crops)
            for stem, rect in rqt._load_gt_crops(roll["fixtures"]).items():
                fr = by_stem.get(stem)
                if fr and "border" in fr:
                    prep_items.append((stem, fr, {"corrected": rect}))
        else:
            # legacy rolls: every hand-drawn crop of every session, as the
            # recorded crop sessions were scored (a frame cropped in two
            # sessions counts twice)
            crop_fix = [f for f in roll["fixtures"]
                        if (json.loads(f.read_text()).get("crop_correction") or {})
                        .get("corrected")]
            for f in crop_fix:
                data = json.loads(f.read_text())
                crop = data["crop_correction"]
                stem = data.get("stem") or f.name.replace("_annotations.json", "")
                fr = by_stem.get(stem)
                if fr and "border" in fr:
                    prep_items.append((stem, fr, crop))

        def _prep_one(item):
            stem, fr, crop = item
            try:
                enc_f, lin = an.load_frame(fr["path"], fr.get("vignette"))
            except Exception:
                return None
            return stem, {"fields": an._crop_fields(lin, fr["dmin"]),
                          "width": fr["width"], "height": fr["height"],
                          "crop": crop["corrected"]}

        done = _map_frames_prep(roll["id"], "crop", _prep_one, prep_items)
        cache = {stem: c for stem, c in done}
        prepped.append({"id": roll["id"], "cache": cache})
        prep_secs[roll["id"]] = round(time.perf_counter() - t0, 2)
        print(f"[prep {i}/{nrolls}] roll {roll['id']}: {len(cache)} crop frame(s) "
              f"ready in {prep_secs[roll['id']]}s", flush=True)

    items = [(roll["id"], stem, c) for roll in prepped
             for stem, c in roll["cache"].items()]
    cw = _crop_containment_weight(tolerances)

    def evaluate(overrides):
        cfg = reg.to_tuning(overrides)   # immutable per-trial config (no globals)

        def _one(it):
            rid, stem, c = it
            border = an._crop_decide(c["fields"], cfg)
            rec = rqt.crop_overtrim(border, c["crop"], c["width"], c["height"])
            return dict(rec, roll=rid, stem=stem)

        per_frame = _eval_frames(items, _one)
        viols = [r for r in per_frame if not r["contained"]]
        overtrim = [r["overtrim_area"] for r in per_frame]
        undertrim = [r["undertrim_area"] for r in per_frame]
        if cw is None:                       # HARD containment (original rule)
            objective = sum(overtrim) + BIG_PENALTY * len(viols)
        else:                                # soft, area-weighted containment
            objective = sum(overtrim) + cw * sum(undertrim)
        aggregate = {
            "total_overtrim_area": sum(overtrim),
            "median_overtrim_area": _median(overtrim),
            "max_overtrim_area": max(overtrim) if overtrim else 0.0,
            "total_undertrim_area": sum(undertrim),
            "max_undertrim_area": max(undertrim) if undertrim else 0.0,
            "containment_violations": len(viols),
            "containment_weight": cw,
            "n_frames": len(per_frame),
        }
        per_roll = _per_roll_summary(per_frame, "overtrim_area")
        return {"objective": objective, "per_frame": per_frame,
                "per_roll": per_roll, "aggregate": aggregate}

    return evaluate, prep_secs


# ---------------------------------------------------------------------------
# OPTIONAL calibration downsampling (inversion only). The per-trial param
# re-derivation (stage B1/B2 in the full path; tune_print_params in the fast
# path) is the slow part and is memory-bandwidth bound, so running it on a
# buffer downsampled Nx makes each trial ~Nx cheaper. Vignette + film base stay
# at full resolution (computed once in the prefix; their params are fractions /
# a colour, resolution-independent), the full path's content crop is computed
# once at full res and scaled down, and the EMD that scores each trial is still
# measured on the FULL-res buffer — only the params are derived on fewer pixels.
# Measured effect on roll 2506-1 at 2x: per-trial ~2.7x faster, params drift
# within GT tolerances (exposure ~0.01, wb ~0.01), median per-frame EMD shift
# ~4%. ALWAYS re-validate the fitted preset at full res before adopting it.
# OFF (factor None/1) => byte-identical to the previous behavior.
# ---------------------------------------------------------------------------

def _downsample_lin(arr, factor):
    """Area-resample a linear working buffer by `factor` (the faithful analog of a
    smaller darktable export). factor in (None, 1) -> the array unchanged."""
    if not factor or factor == 1:
        return arr
    h, w = arr.shape[:2]
    nw, nh = max(1, int(round(w / factor))), max(1, int(round(h / factor)))
    return cv2.resize(np.asarray(arr, np.float32), (nw, nh),
                      interpolation=cv2.INTER_AREA)


def _scale_border(border, w_src, w_dst):
    """Scale a (l, t, r, b) crop from a w_src-wide grid to a w_dst-wide grid."""
    s = w_dst / w_src
    return tuple(int(round(v * s)) for v in border)


def _down_prefix(prefix, factor):
    """A copy of a process_roll_prefix result with every frame's decoded buffer +
    film-base rect downsampled by `factor`; the roll-wide vignette + global film
    base (winner_rgb/winner_factor — a colour + a scalar) stay at full res, and a
    precomputed content crop (`_crop_cache`, an.attach_crop_cache) is the FULL-res
    crop scaled onto the small grid. The per-trial process_roll(prep=...) then
    runs stage B1/B2 on the small buffers. factor None/1 -> the prefix unchanged
    (no copy)."""
    if not factor or factor == 1:
        return prefix
    new = dict(prefix)
    frames = []
    for fr in prefix["frames"]:
        g = dict(fr)
        loaded = fr.get("_loaded")
        if not fr.get("error") and loaded is not None:
            enc_f, lin = loaded
            lin_d = _downsample_lin(lin, factor)
            enc_d = (_downsample_lin(enc_f, factor) if enc_f.any()
                     else np.zeros_like(lin_d))
            g["_loaded"] = (enc_d, lin_d)
            g["width"], g["height"] = lin_d.shape[1], lin_d.shape[0]
            if fr.get("base") and fr["base"].get("rect"):
                x, y, w, h = fr["base"]["rect"]
                g["base"] = dict(fr["base"], rect=[
                    int(round(x / factor)), int(round(y / factor)),
                    max(1, int(round(w / factor))), max(1, int(round(h / factor)))])
            cc = fr.get("_crop_cache")
            if cc:
                # the FULL-res crop (= production's), scaled onto the small grid
                w_src = cc["shape"][1]
                extra = dict(cc["extra"])
                if "border_analytical" in extra:
                    extra["border_analytical"] = list(_scale_border(
                        extra["border_analytical"], w_src, lin_d.shape[1]))
                g["_crop_cache"] = dict(
                    cc, shape=lin_d.shape[:2], extra=extra,
                    border=_scale_border(cc["border"], w_src, lin_d.shape[1]))
        frames.append(g)
    new["frames"] = frames
    return new


def _inversion_result(per_frame, clip_budget):
    """Common aggregate/objective for both inversion paths (median histogram EMD; a
    frame clipping past the budget adds BIG_PENALTY)."""
    totals = [r["total"] for r in per_frame]
    n_clip = sum(1 for r in per_frame if r["clip"] > clip_budget)
    objective = (_median(totals) if totals else BIG_PENALTY) \
        + BIG_PENALTY * n_clip
    aggregate = {
        "median_total": _median(totals),
        "median_luma": _median([r["luma"] for r in per_frame]),
        "median_color": _median([r["color"] for r in per_frame]),
        "median_hi999": _median([r["hi999"] for r in per_frame]),
        "max_clip": max((r["clip"] for r in per_frame), default=0.0),
        "frames_over_clip_budget": n_clip,
        "clip_budget": clip_budget,
        "n_frames": len(per_frame),
    }
    return {"objective": objective, "per_frame": per_frame,
            "per_roll": _per_roll_summary(per_frame, "total"),
            "aggregate": aggregate}


def _clip_frac(lin, border, params):
    """Hard-clip fraction of the rendered production params over the content crop."""
    l, t, r, b = border
    h, w = lin.shape[:2]
    s = max(1, int(round(w * an.PRINT_TUNE_SUBSAMPLE_FRAC)))
    region = lin[t:h - b:s, l:w - r:s].reshape(-1, 3)
    if region.size == 0:
        return 0.0
    out = nm.render_negadoctor(region, params)
    return float(np.mean((out >= rqt.CLIP_OUT_THR).any(axis=1)))


def make_inversion_evaluator(rolls, tolerances, fit_params=()):
    """Picture-vs-picture histogram EMD between the algorithm's render and the user's
    GT-param render. Dispatches FAST (print-tune-only) vs FULL (any wb/picker param).

    tolerances["downsample"] (optional int): re-derive params per trial on a buffer
    downsampled this many times — ~Nx faster trials, params drift slightly, EMD
    still measured full-res (see _downsample_lin and the section comment)."""
    clip_budget = float(tolerances.get("clip_max_frac", rqt.CLIP_MAX_FRAC))
    downsample = int(tolerances.get("downsample") or 1)
    fast = set(fit_params) <= set(reg.PRINT_TUNE_PARAMS)
    if fast:
        return _make_inversion_fast(rolls, clip_budget, downsample)
    return _make_inversion_full(rolls, clip_budget, fit_params, downsample)


def _make_inversion_fast(rolls, clip_budget, downsample=1):
    prepped, prep_secs = [], {}
    nrolls = len(rolls)
    for i, roll in enumerate(rolls, 1):
        t0 = time.perf_counter()
        print(f"[prep {i}/{nrolls}] roll {roll['id']}: analysing "
              f"{len(roll['images'])} frame(s)…", flush=True)
        frames, _ = an.process_roll(roll["images"], roll["exif"],
                                    progress=_proc_cb(roll["id"]))
        gt = rqt._load_ground_truth(roll["fixtures"])
        gt_base = rqt._load_gt_base(roll["fixtures"])
        gt_crops = rqt._load_gt_crops(roll["fixtures"])
        by_stem = {fr["stem"]: fr for fr in frames if not fr.get("error")}
        prep_items = [(stem, by_stem[stem], g) for stem, g in gt.items()
                      if by_stem.get(stem) and "params" in by_stem[stem]
                      and by_stem[stem].get("border")]

        def _prep_one(item):
            stem, fr, g = item
            try:
                enc_f, lin = an.load_frame(fr["path"], fr.get("vignette"))
            except Exception:
                return None
            # The picture is SCORED over the user's hand-drawn crop (photo
            # content only); the algorithm itself still tunes inside its own
            # auto border, exactly as in production.
            sb = rqt.score_border(fr, gt_crops.get(stem), lin.shape)
            # GT render = FIXED stored GT-folder settings + annotations (the
            # candidate render varies per trial). Trial-invariant: built once.
            gt_f = rqt._render_crop_rows(
                lin, sb, rqt.gt_params_for_frame(fr, g, gt_base.get(stem)))
            if gt_f is None:
                return None
            # tune_print_params runs per trial; downsample the buffer it sees
            # (the wb/pickers are full-res-derived above and unchanged). The EMD
            # render below still uses the full-res `lin`/score border.
            lin_tune = _downsample_lin(lin, downsample)
            border_tune = (_scale_border(fr["border"], lin.shape[1],
                                         lin_tune.shape[1])
                           if downsample > 1 else fr["border"])
            return stem, {
                "lin": lin, "border": sb, "dmin": fr["dmin"],
                "d_max": fr["d_max"], "offset": fr["offset"],
                "wb_low": fr["wb_low"], "wb_high": fr["wb_high"],
                "picked_min": fr["picked_min"], "picked_max": fr["picked_max"],
                # GT histogram is FIXED (GT params are fixed) -> hoist it OUT of
                # the per-trial loop: precompute the B side once here.
                "gt_stats": nm.histogram_b_stats(gt_f, rqt.HIST_BINS),
                "lin_tune": lin_tune, "border_tune": border_tune,
            }

        done = _map_frames_prep(roll["id"], "GT", _prep_one, prep_items)
        cache = {stem: c for stem, c in done}
        prepped.append({"id": roll["id"], "cache": cache})
        prep_secs[roll["id"]] = round(time.perf_counter() - t0, 2)
        print(f"[prep {i}/{nrolls}] roll {roll['id']}: {len(cache)} GT frame(s) "
              f"ready in {prep_secs[roll['id']]}s", flush=True)

    items = [(roll["id"], stem, c) for roll in prepped
             for stem, c in roll["cache"].items()]

    def evaluate(overrides):
        cfg = reg.to_tuning(overrides)   # immutable per-trial config (no globals)

        def _one(it):
            rid, stem, c = it
            p = an.make_params(c["dmin"], c["d_max"], c["offset"],
                               c["wb_low"], c["wb_high"],
                               c["picked_min"], c["picked_max"], cfg=cfg)
            tuned, _info = an.tune_print_params(c["lin_tune"], p, c["border_tune"],
                                                c["dmin"], cfg=cfg)
            prod_f = rqt._render_crop_rows(c["lin"], c["border"], tuned)
            if prod_f is None:
                return None
            d = nm.histogram_distance_to(prod_f, c["gt_stats"])
            # clip is measured over the SAME scoring region as the histogram
            # (the tuner's own info["clip"] is over its auto border, which may
            # include an inverted-white holder strip)
            return {"roll": rid, "stem": stem,
                    "total": d["total"], "luma": d["luma"],
                    "color": d["color"], "hi999": abs(d["hi999"]),
                    "clip": _clip_frac(c["lin"], c["border"], tuned)}

        return _inversion_result(_eval_frames(items, _one), clip_budget)

    return evaluate, prep_secs


def _make_inversion_full(rolls, clip_budget, fit_params=(), downsample=1):
    """Stage-B1 params (wb / pickers) reshape the analysis, so the pipeline is re-run
    per trial. The roll-wide vignette + film-base PREFIX is computed ONCE and reused.

    When `downsample` > 1 the per-trial process_roll runs on a downsampled copy of
    the prefix (stage B1/B2 on ~Nx fewer pixels), while the prefix itself
    (vignette + film base) and the EMD scoring buffers stay full-res."""
    leaked = set(fit_params) & set(reg.BASE_PREFIX_PARAMS)
    assert not leaked, (
        f"inversion cannot fit the vignette/film-base PREFIX constants {sorted(leaked)} "
        "— they are computed once per session, never calibrated by inversion")
    prepped, prep_secs = [], {}
    nrolls = len(rolls)
    for i, roll in enumerate(rolls, 1):
        t0 = time.perf_counter()
        print(f"[prep {i}/{nrolls}] roll {roll['id']} (full path): analysing "
              f"{len(roll['images'])} frame(s)…", flush=True)
        prefix = an.process_roll_prefix(roll["images"], roll["exif"],
                                        progress=_proc_cb(roll["id"]),
                                        cfg=an.DEFAULT_TUNING)
        frames, _ = an.process_roll(roll["images"], roll["exif"],
                                    cfg=an.DEFAULT_TUNING, prep=prefix)
        # The content crop is trial-INVARIANT here (inversion fits no crop
        # constant; vignette + film base are this fixed prefix): compute it ONCE
        # (full res, = production's crop) and let every trial's stage B1 reuse it.
        # process_roll recomputes it itself if a trial's crop key ever differs.
        n_crop = an.attach_crop_cache(prefix, frames, an.DEFAULT_TUNING)
        gt = rqt._load_ground_truth(roll["fixtures"])
        gt_base = rqt._load_gt_base(roll["fixtures"])
        gt_crops = rqt._load_gt_crops(roll["fixtures"])
        by_stem = {fr["stem"]: fr for fr in frames if not fr.get("error")}
        prep_items = [(stem, by_stem[stem], g) for stem, g in gt.items()
                      if by_stem.get(stem) and "params" in by_stem[stem]
                      and by_stem[stem].get("border")]

        def _prep_one(item):
            stem, fr, g = item
            try:
                enc_f, lin = an.load_frame(fr["path"], fr.get("vignette"))
            except Exception:
                return None
            # scored over the user's hand-drawn crop (see rqt.score_border)
            sb = rqt.score_border(fr, gt_crops.get(stem), lin.shape)
            # GT render = FIXED stored GT-folder settings + annotations (the
            # candidate render varies per trial). Trial-invariant: built once.
            gt_f = rqt._render_crop_rows(
                lin, sb, rqt.gt_params_for_frame(fr, g, gt_base.get(stem)))
            if gt_f is None:
                return None
            return stem, {"lin": lin, "border": sb,
                          "gt_stats": nm.histogram_b_stats(gt_f, rqt.HIST_BINS)}

        done = _map_frames_prep(roll["id"], "GT", _prep_one, prep_items)
        cache = {stem: c for stem, c in done}
        # the per-trial process_roll reuses a (optionally downsampled) prefix; the
        # full-res prefix is no longer needed once its copy is built (it is GC'd).
        prepped.append({"id": roll["id"], "images": roll["images"],
                        "exif": roll["exif"], "cache": cache,
                        "prefix": _down_prefix(prefix, downsample)})
        prep_secs[roll["id"]] = round(time.perf_counter() - t0, 2)
        ds_note = (f" (B1/B2 buffers downsampled {downsample}x)"
                   if downsample > 1 else "")
        print(f"[prep {i}/{nrolls}] roll {roll['id']}: {len(cache)} GT frame(s) "
              f"ready in {prep_secs[roll['id']]}s. NOTE: full path re-runs only "
              f"stage B1/B2 per trial — vignette + film base + the content crop "
              f"({n_crop} frame(s)) computed ONCE{ds_note}.",
              flush=True)

    def _one(it):
        rid, stem, c, params = it
        prod_f = rqt._render_crop_rows(c["lin"], c["border"], params)
        if prod_f is None:
            return None
        d = nm.histogram_distance_to(prod_f, c["gt_stats"])
        return {"roll": rid, "stem": stem,
                "total": d["total"], "luma": d["luma"],
                "color": d["color"], "hi999": abs(d["hi999"]),
                "clip": _clip_frac(c["lin"], c["border"], params)}

    def evaluate(overrides):
        cfg = reg.to_tuning(overrides)   # immutable per-trial config (no globals)
        per_frame = []
        # When this trial is ALREADY running in a parallel optimizer worker
        # (cmaes/random/spsa), process_roll must not spawn its own per-frame pool
        # on top — that nests P trials * 8 workers and thrashes the memory bus
        # (_eval_frames already serializes itself the same way via _trial_local).
        ctx = (an.serial_frames() if getattr(runner._trial_local, "serial", False)
               else contextlib.nullcontext())
        with ctx:
            for roll in prepped:
                frames, _ = an.process_roll(roll["images"], roll["exif"], cfg=cfg,
                                            prep=roll["prefix"])
                by_stem = {fr["stem"]: fr for fr in frames if not fr.get("error")}
                items = [(roll["id"], stem, c, by_stem[stem]["params"])
                         for stem, c in roll["cache"].items()
                         if by_stem.get(stem) and "params" in by_stem[stem]]
                per_frame += _eval_frames(items, _one)
        return _inversion_result(per_frame, clip_budget)

    return evaluate, prep_secs


def _vignette_result(per_frame):
    residuals = [r["residual"] for r in per_frame
                 if not r["rejected"] and r["residual"] is not None]
    n_rej = sum(1 for r in per_frame if r["rejected"])
    objective = BIG_PENALTY * n_rej + (_median(residuals) if residuals else 0.0)
    aggregate = {"rejected_rolls": n_rej, "median_residual": _median(residuals),
                 "max_residual": max(residuals) if residuals else 0.0,
                 "n_frames": len(per_frame)}
    per_roll = {r["roll"]: {"n": 1, "rejected": r["rejected"],
                            "residual": r["residual"],
                            "corner_falloff": r["corner_falloff"]}
                for r in per_frame}
    return {"objective": objective, "per_frame": per_frame,
            "per_roll": per_roll, "aggregate": aggregate}


def _vig_record(roll_id, params, info):
    return {"roll": roll_id, "stem": "(roll)", "rejected": params is None,
            "residual": info.get("residual"),
            "corner_falloff": info.get("corner_falloff"),
            "reason": info.get("reason"), "strength": (params or {}).get("strength")}


def _envelope_record(roll_id, env, cfg=None):
    """A vignette per-roll record from a (possibly empty) captured envelope."""
    if env["r"] is None:
        return _vig_record(roll_id, None, {"reason": env["reason"],
                                           "frames": env["used"]})
    cfg = cfg if cfg is not None else an.DEFAULT_TUNING
    return _vig_record(roll_id,
                       *an.fit_vignette_profile(env["r"], env["e"], env["used"],
                                                cfg))


def make_vignette_evaluator(rolls, tolerances, fit_params=()):
    """A roll whose fit_vignette_profile returns None (rejected) dominates the
    objective. Dispatches FAST (profile-fit only) vs FULL (re-fold the envelope)."""
    fast = set(fit_params) <= set(reg.VIG_FIT_PARAMS)
    prep_secs = {}

    if fast:
        env_rolls, nrolls = [], len(rolls)
        for i, roll in enumerate(rolls, 1):
            t0 = time.perf_counter()
            print(f"[prep {i}/{nrolls}] roll {roll['id']}: capturing vignette "
                  f"envelope from {len(roll['images'])} frame(s)…", flush=True)
            env = an.vignette_envelope(roll["images"], roll["exif"])
            env_rolls.append({"id": roll["id"], "env": env})
            prep_secs[roll["id"]] = round(time.perf_counter() - t0, 2)
            ok = "captured" if env["r"] else f"UNAVAILABLE ({env['reason']})"
            print(f"[prep {i}/{nrolls}] roll {roll['id']}: envelope {ok} in "
                  f"{prep_secs[roll['id']]}s", flush=True)

        def evaluate(overrides):
            cfg = reg.to_tuning(overrides)
            return _vignette_result([_envelope_record(er["id"], er["env"], cfg)
                                     for er in env_rolls])
    else:
        cached, nrolls = [], len(rolls)
        for i, roll in enumerate(rolls, 1):
            t0 = time.perf_counter()
            print(f"[prep {i}/{nrolls}] roll {roll['id']}: decoding "
                  f"{len(roll['images'])} frame(s) for the vignette cache…",
                  flush=True)
            fc = an.vignette_frame_cache(roll["images"], roll["exif"])
            cached.append({"id": roll["id"], "images": roll["images"],
                           "exif": roll["exif"], "frame_cache": fc})
            prep_secs[roll["id"]] = round(time.perf_counter() - t0, 2)
            ndec = sum(1 for c in fc if c is not None)
            print(f"[prep {i}/{nrolls}] roll {roll['id']}: {ndec}/{len(fc)} "
                  f"frame(s) decoded + cached in {prep_secs[roll['id']]}s "
                  "(trials re-fold from RAM — no more disk reads)", flush=True)

        def evaluate(overrides):
            cfg = reg.to_tuning(overrides)
            # See _make_inversion_full: keep the per-frame envelope re-fold serial
            # when this trial is itself a parallel optimizer worker.
            ctx = (an.serial_frames()
                   if getattr(runner._trial_local, "serial", False)
                   else contextlib.nullcontext())
            with ctx:
                return _vignette_result([
                    _vig_record(roll["id"],
                                *an.estimate_vignette(roll["images"], roll["exif"],
                                                      frame_cache=roll["frame_cache"],
                                                      cfg=cfg))
                    for roll in cached])

    return evaluate, prep_secs


# ---------------------------------------------------------------------------
# FILM BASE — the roll-wide Dmin, judged against each roll's APPROVED base.
# ---------------------------------------------------------------------------

FILM_BASE_TOL_D = 0.02      # tolerances.base_tol_d: a roll's base counts as right
                            # within this density error (D, worst channel). Same-
                            # region sampling noise is <0.005 D; a wrong region on
                            # the reference rolls is 0.1-0.7 D.
FILM_BASE_DOWNSAMPLE = 2    # fit.downsample default for this kind: the base search
                            # is resolution-invariant (fractions); 2x = same picks on
                            # every reference roll, 1/4 the RAM of the frame cache,
                            # ~3x faster trials. fit.downsample 1 = production-exact.
FILM_BASE_MISSING_D = 1.0   # error charged when a trial finds no base on a roll


_density_error = rqt.density_error     # the film_base metric (shared with film_base_nn)


def _gt_base_now(gt, fr, lin):
    """The approved base re-measured on the current vignette-corrected frame
    (rqt.gt_film_base_now). -> (rgb_norm, how)."""
    if fr is None:
        return gt["rgb_norm"], "stored"
    return rqt.gt_film_base_now(gt, fr["exposure_factor"], lin)


def make_film_base_evaluator(rolls, tolerances, fit_params=()):
    """Per roll: the global film base the search picks under the trial's BASE_*
    constants vs the roll's APPROVED base (rqt._load_gt_film_base: your explicit
    global-base override, else the stored winner of the inversion GT session).
    A roll is right when the worst-channel density error is <= base_tol_d.

    Objective = sum over rolls of max(0, error - base_tol_d): ZERO when every roll
    is right, so on the plateau of equally-right settings nothing moves — a
    constant only changes when some roll needs it to (e.g. a new roll whose base
    is wrong at the current value). Run `grid` over one constant to see its whole
    right-on-every-roll range.

    Prep (trial-invariant): the roll's vignette (under the base preset — the
    upstream stage) + every frame decoded, vignette-corrected, downsampled
    (fit.downsample, default FILM_BASE_DOWNSAMPLE) and cached; the GT base is
    re-measured on its full-res frame. Per trial only find_film_base_candidate +
    choose_global_base run (frame-parallel)."""
    tol_d = float(tolerances.get("base_tol_d", FILM_BASE_TOL_D))
    ds = int(tolerances.get("downsample") or FILM_BASE_DOWNSAMPLE)
    prepped, prep_secs = [], {}
    nrolls = len(rolls)
    for i, roll in enumerate(rolls, 1):
        t0 = time.perf_counter()
        gt = rqt._load_gt_film_base(roll["fixtures"])
        if gt is None:
            print(f"[prep {i}/{nrolls}] roll {roll['id']}: SKIP — no inversion GT "
                  "session (no approved film base)", flush=True)
            continue
        print(f"[prep {i}/{nrolls}] roll {roll['id']}: decoding "
              f"{len(roll['images'])} frame(s); approved base = {gt['source']} "
              f"{gt['stem']} ({gt['session']})…", flush=True)
        prefix = an.process_roll_prefix(roll["images"], roll["exif"],
                                        progress=_proc_cb(roll["id"]),
                                        cfg=an.DEFAULT_TUNING)
        bw = bool(prefix.get("bw"))
        items, gt_now, how = [], None, "stored"
        for fr in prefix["frames"]:
            if fr.get("error"):
                continue
            enc, lin = an._get_loaded(fr)
            if fr["stem"] == gt["stem"]:
                gt_now, how = _gt_base_now(gt, fr, lin)
            lin_d = _downsample_lin(lin, ds)
            enc_d = _downsample_lin(enc, ds) if enc.any() else None
            items.append((roll["id"], {"stem": fr["stem"], "lin": lin_d, "enc": enc_d,
                                       "factor": fr["exposure_factor"], "bw": bw}))
            fr.pop("_loaded", None)            # free the full-res decode now
        if gt_now is None:
            gt_now = gt["rgb_norm"]
        stored_vs_now = _density_error(gt_now, gt["rgb_norm"])
        prepped.append({"id": roll["id"], "items": items, "gt": gt,
                        "gt_norm": gt_now, "gt_how": how,
                        "gt_drift": stored_vs_now})
        prep_secs[roll["id"]] = round(time.perf_counter() - t0, 2)
        drift = (f"; stored vs re-measured {stored_vs_now:.3f} D (the vignette "
                 "changed since that session)" if stored_vs_now > tol_d else "")
        print(f"[prep {i}/{nrolls}] roll {roll['id']}: {len(items)} frame(s) cached "
              f"at 1/{ds} res in {prep_secs[roll['id']]}s; GT base {how}{drift}",
              flush=True)

    all_items = [it for r in prepped for it in r["items"]]

    def evaluate(overrides):
        cfg = reg.to_tuning(overrides)

        def _one(it):
            rid, c = it
            lin = c["lin"]
            enc = c["enc"] if c["enc"] is not None else np.zeros_like(lin)
            win = max(int(round(lin.shape[1] * cfg.BASE_WIN_FRAC)), 3)
            return rid, {"stem": c["stem"], "exposure_factor": c["factor"],
                         "base": an.find_film_base_candidate(lin, enc, win, cfg,
                                                             bw=c["bw"])}

        by_roll = {}
        for rid, fr in _eval_frames(all_items, _one):
            by_roll.setdefault(rid, []).append(fr)
        per_frame = []
        for r in prepped:
            stem, rgb, fac = an.choose_global_base(by_roll.get(r["id"], []), cfg)
            rect = None
            if stem is None:
                err = FILM_BASE_MISSING_D
            else:
                err = _density_error([v / fac for v in rgb], r["gt_norm"])
                h, w = r["items"][0][1]["lin"].shape[:2]
                rect = rqt._norm_rect(next(f["base"]["rect"] for f in by_roll[r["id"]]
                                           if f["stem"] == stem), w, h)
            per_frame.append({
                "roll": r["id"], "stem": stem or "(none)",
                "error_d": round(err, 4), "right": err <= tol_d,
                "gt_stem": r["gt"]["stem"], "gt_source": r["gt"]["source"],
                "gt_value": r["gt_how"],
                "winner_rect_frac": [round(v, 4) for v in rect] if rect else None})
        errs = [p["error_d"] for p in per_frame]
        objective = sum(max(0.0, e - tol_d) for e in errs)
        aggregate = {"wrong_rolls": sum(1 for p in per_frame if not p["right"]),
                     "n_rolls": len(per_frame),
                     "max_error_d": max(errs) if errs else 0.0,
                     "median_error_d": _median(errs),
                     "base_tol_d": tol_d, "downsample": ds}
        per_roll = {p["roll"]: {"n": 1, "winner": p["stem"], "error_d": p["error_d"],
                                "right": p["right"], "approved": p["gt_stem"],
                                "approved_source": p["gt_source"]}
                    for p in per_frame}
        return {"objective": objective, "per_frame": per_frame,
                "per_roll": per_roll, "aggregate": aggregate}

    return evaluate, prep_secs


EVALUATORS = {
    "vignette": make_vignette_evaluator,
    "film_base": make_film_base_evaluator,
    "crop": make_crop_evaluator,
    "inversion": make_inversion_evaluator,
}


# ---------------------------------------------------------------------------
# Per-kind cosmetics + review (the adapter hooks)
# ---------------------------------------------------------------------------

def _worst_key(kind):
    return {"crop": ("overtrim_area", True),
            "inversion": ("total", True),
            "inversion_nn": ("total", True),
            "inversion_nn_direct": ("total", True),
            "crop_nn": ("cost", True),
            "vignette": ("residual", True),
            "film_base": ("error_d", True),
            "film_base_nn": ("error_d", True)}[kind]


def _headline(kind, agg):
    if kind == "crop":
        cw = agg.get("containment_weight")
        tail = (f"viol {agg['containment_violations']} (HARD)" if cw is None
                else f"undertrim {runner._fmt(agg.get('total_undertrim_area', 0.0))} "
                     f"(W={runner._fmtv(cw)}, viol {agg['containment_violations']})")
        return f"overtrim {runner._fmt(agg['total_overtrim_area'])} " + tail
    if kind == "inversion":
        return (f"EMD {runner._fmt(agg['median_total'])} "
                f"clip {agg['frames_over_clip_budget']}")
    if kind in ("inversion_nn", "inversion_nn_direct"):
        v = f" {agg['verdict']}" if agg.get("verdict") else ""
        return (f"EMD {runner._fmt(agg['median_base_total'])}->"
                f"{runner._fmt(agg['median_total'])} ({agg['scored']}; "
                f"{agg['frames_improved']}/{agg['n_frames']} better) "
                f"clip {agg['frames_over_clip_budget']}{v}")
    if kind == "crop_nn":
        v = f" {agg['verdict']}" if agg.get("verdict") else ""
        return (f"crop obj {runner._fmt(agg['base_objective'])}->"
                f"{runner._fmt(agg['objective'])} ({agg['scored']}; over "
                f"{runner._fmt(agg['total_overtrim_area'])}, under "
                f"{runner._fmt(agg['total_undertrim_area'])}, viol "
                f"{agg['base_containment_violations']}->"
                f"{agg['containment_violations']}, median edge err "
                f"{100 * agg['base_median_edge_err']:.2f}%->"
                f"{100 * agg['median_edge_err']:.2f}%){v}")
    if kind == "film_base_nn":
        v = f" {agg['verdict']}" if agg.get("verdict") else ""
        return (f"wrong {agg['base_wrong_rolls']}->{agg['wrong_rolls']}/"
                f"{agg['n_rolls']} rolls ({agg['scored']}), median err "
                f"{runner._fmt(agg['base_median_error_d'])}->"
                f"{runner._fmt(agg['median_error_d'])} D, max "
                f"{runner._fmt(agg['base_max_error_d'])}->"
                f"{runner._fmt(agg['max_error_d'])} D{v}")
    if kind == "film_base":
        return (f"wrong {agg['wrong_rolls']}/{agg['n_rolls']} rolls, "
                f"max err {runner._fmt(agg['max_error_d'])} D "
                f"(tol {runner._fmt(agg['base_tol_d'])})")
    return (f"rejected {agg['rejected_rolls']} "
            f"resid {runner._fmt(agg['median_residual'])}")


def _review_payload(kind, fr, roll_meta):
    """The kind-specific result the debug UI's R toggle swaps (live vs fitted)."""
    if kind == "crop":
        return {"border": list(fr["border"])}
    if kind == "vignette":
        return {"vignette": (roll_meta or {}).get("vignette")}
    return {"params": fr["params"], "params_hex": fr["params_hex"]}  # inversion


def _review_run(kind, roll, cfg, progress=None, model=None):
    """Run the pipeline once with `cfg` (+ an optional NN `model`) and return
    {stem: payload} + roll_meta. `progress(done, total)` (optional) is forwarded
    to process_roll."""
    frames, roll_meta = an.process_roll(roll["images"], roll["exif"], progress,
                                        cfg=cfg, model=model)
    out = {}
    for fr in frames:
        if fr.get("error") or "params" not in fr or not fr.get("border"):
            continue
        out[fr["stem"]] = _review_payload(kind, fr, roll_meta)
    return out, frames, roll_meta


def _review_gt_payloads(kind, roll, base_frames):
    """The GROUND-TRUTH payload per stem, built from the user's annotations (the
    calibration target), so the debug UI's R cycle can show GT as a third source.
    A frame with NO annotation for this kind gets no entry (the UI cycle then
    skips GT for it). `base_frames` supply per-frame context (production params
    for the un-annotated fields, frame dims) — the LIVE run's frames."""
    by_stem = {fr["stem"]: fr for fr in base_frames if not fr.get("error")}
    out = {}
    if kind == "inversion":
        gt = rqt._load_ground_truth(roll["fixtures"])
        gt_base = rqt._load_gt_base(roll["fixtures"])
        for stem, g in gt.items():
            fr = by_stem.get(stem)
            if not fr or "params" not in fr:
                continue
            # GT = the FIXED stored GT-folder base + annotations (unmovable —
            # the preset dropdown only re-runs 'live', never this).
            p = rqt.gt_params_for_frame(fr, g, gt_base.get(stem))
            out[stem] = {"params": p, "params_hex": nm.encode_negadoctor_params(p)}
    elif kind == "crop":
        for stem, rect in rqt._load_gt_crops(roll["fixtures"]).items():
            fr = by_stem.get(stem)
            if fr is None or "width" not in fr or "height" not in fr:
                continue
            x, y, cw, ch = rqt._rect_to_px(rect, fr["width"], fr["height"])
            out[stem] = {"border": [x, y, fr["width"] - x - cw,
                                    fr["height"] - y - ch]}
    # vignette: no per-frame GT annotation -> no GT source
    return out


def build_roll_review(session_dir, roll_id, review_dir, progress=None):
    """Build the fitted/live/GT review payloads for ONE roll of a finished session
    into `review_dir` (the debug-session dir the UI loads), REPLACING any previous
    roll's frames there, and (re)write `review_meta.json` so the UI can offer an
    in-window roll switcher. Returns the resolved roll id, or None if the roll has
    no local source images. Shared by review_session (the first roll, before the UI
    launches) and the UI's roll switcher (subsequent rolls, via a lazy import — it
    runs IN the UI process on a background thread, no window restart).

    `progress(pct)` (optional, 0..100) is called as the two pipeline passes run, so
    the UI's switch overlay shows real progress instead of stalling."""
    session = Path(session_dir)
    config = json.loads((session / "config.json").read_text())
    results = json.loads((session / "results.json").read_text())
    kind = config["kind"]
    fitted = results.get("fitted") or {}
    rolls = discover_kind_rolls(kind, [roll_id] if roll_id else config["rolls"])
    if not rolls:
        return None
    roll = rolls[0]

    review_dir = Path(review_dir)
    review_dir.mkdir(parents=True, exist_ok=True)
    # Drop the previous roll's frame files so the UI reload sees ONLY this roll.
    for p in review_dir.glob("*_debug_nega.json"):
        p.unlink()

    # Two full pipeline passes (live + fitted) dominate the wall time; map each to
    # a band of the overlay bar (the GT build + write are cheap → snap to 100).
    def _phase(lo, hi):
        def cb(done, total):
            if progress and total:
                progress(lo + (hi - lo) * done / total)
        return cb if progress else None

    # An inversion_nn session reviews exactly like inversion (its per-frame payload
    # is params): FITTED = its model's corrected params on top of the model's base
    # preset (or that base alone when the session trained no final model). So does
    # a film_base session: its fitted base reaches the picture through the params.
    # A crop_nn session reviews like crop: FITTED = the base preset with its crop
    # stage switched to the session's model.
    # An inversion_nn_direct session reviews like inversion: FITTED = the base
    # preset with its inversion stage switched to the session's model. A
    # film_base_nn session likewise, with its film_base stage switched.
    ui_kind = ("inversion" if kind in ("inversion_nn", "inversion_nn_direct",
                                       "film_base", "film_base_nn")
               else "crop" if kind == "crop_nn" else kind)
    live_payloads, live_frames, _ = _review_run(ui_kind, roll, an.DEFAULT_TUNING,
                                                _phase(0, 48))
    if kind == "inversion_nn":
        model, base_cfg = None, an.DEFAULT_TUNING
        try:
            import nn_model
            model = nn_model.NNModel.load(session)
            base_cfg = an._tuning.load(nn_spec.base_source(model.path))
        except FileNotFoundError:
            print("This inversion_nn session has no final model (cross-validation "
                  "without cv_final_fit) — FITTED shows the analytical base.")
            base_cfg = an._tuning.load(
                (config.get("fit") or {}).get("base_preset") or an.DEFAULT_PRESET)
        fit_payloads, frames, roll_meta = _review_run(ui_kind, roll, base_cfg,
                                                      _phase(50, 98), model)
    elif kind == "inversion_nn_direct":
        base_cfg = an.DEFAULT_TUNING
        if (session / "model" / "model.json").is_file():
            base_cfg = base_cfg._replace(INVERSION_NN_MODEL=str(session / "model"))
        else:
            print("This inversion_nn_direct session has no final model (cross-"
                  "validation without cv_final_fit) — FITTED shows the analytical "
                  "inversion.")
        fit_payloads, frames, roll_meta = _review_run(ui_kind, roll, base_cfg,
                                                      _phase(50, 98))
    elif kind == "film_base_nn":
        base_cfg = an.DEFAULT_TUNING
        if (session / "model" / "model.json").is_file():
            base_cfg = base_cfg._replace(FILM_BASE_NN_MODEL=str(session / "model"))
        else:
            print("This film_base_nn session has no final model (cross-validation "
                  "without cv_final_fit) — FITTED shows the analytical film base.")
        fit_payloads, frames, roll_meta = _review_run(ui_kind, roll, base_cfg,
                                                      _phase(50, 98))
    elif kind == "crop_nn":
        base_cfg = an.DEFAULT_TUNING
        if (session / "model" / "model.json").is_file():
            base_cfg = base_cfg._replace(CROP_NN_MODEL=str(session / "model"))
        else:
            print("This crop_nn session has no final model (cross-validation "
                  "without cv_final_fit) — FITTED shows the analytical crop.")
        fit_payloads, frames, roll_meta = _review_run(ui_kind, roll, base_cfg,
                                                      _phase(50, 98))
    else:
        fit_payloads, frames, roll_meta = _review_run(kind, roll,
                                                      reg.to_tuning(fitted),
                                                      _phase(50, 98))
    gt_payloads = _review_gt_payloads(ui_kind, roll, live_frames)

    for fr in frames:
        if fr.get("error") or fr["stem"] not in fit_payloads:
            continue
        fr["review_kind"] = ui_kind
        review = {"fitted": fit_payloads[fr["stem"]],
                  "live": live_payloads.get(fr["stem"],
                                            fit_payloads[fr["stem"]])}
        if fr["stem"] in gt_payloads:        # only frames with an annotation
            # GT is UNMOVABLE: the FIXED stored GT-folder settings + annotations
            # (built in _review_gt_payloads). The preset dropdown re-runs only the
            # 'live' source; GT/fitted stay frozen, so no preset-tracking overrides.
            review["gt"] = gt_payloads[fr["stem"]]
        fr["review"] = review
    an.write_debug_sessions(frames, roll_meta, review_dir)
    # The UI reads this to populate its roll dropdown + drive the switcher.
    (review_dir / "review_meta.json").write_text(json.dumps({
        "session_dir": str(session), "kind": kind,
        "rolls": list(config["rolls"]), "current_roll": roll["id"],
    }, indent=2))
    if progress:
        progress(100)
    return roll["id"]


def review_session(session_dir, roll_id=None):
    """Open the debug UI on a finished session showing its FITTED result, with the R
    toggle flipping to the LIVE (current source-code) result. N toggles vignette.
    A multi-roll session also gets an in-window roll dropdown.

    The UI opens IMMEDIATELY on a meta-only dir and builds the first roll IN-WINDOW
    (progress overlay) — the same path a roll switch uses — instead of blocking here
    on the build before the window appears."""
    session = Path(session_dir)
    config = json.loads((session / "config.json").read_text())
    rolls = config.get("rolls") or []
    if not rolls:
        print("This session has no rolls to review.")
        return None
    current = roll_id or rolls[0]
    review_dir = Path(tempfile.mkdtemp(prefix="nega_review_"))
    try:
        (review_dir / "review_meta.json").write_text(json.dumps({
            "session_dir": str(session), "kind": config["kind"],
            "rolls": list(rolls), "current_roll": current}, indent=2))
        ui = TESTS_DIR.parent / "debug_ui.py"
        print(f"Opening debug UI for {session.name} — building roll {current} "
              "in-window (close the window to return)")
        print("  R: FITTED (from this session) -> GT (your annotation) -> "
              "live (current preset)   N: vignette on/off")
        if len(rolls) > 1:
            print(f"  Roll dropdown: switch among {len(rolls)} rolls in-window")
        subprocess.run([sys.executable, str(ui), str(review_dir)])
    finally:
        shutil.rmtree(review_dir, ignore_errors=True)
    return session


# ---------------------------------------------------------------------------
# Adapter — the negadoctor surface the shared runner drives
# ---------------------------------------------------------------------------

FILM_BASE_GUIDE = TESTS_DIR.parent / "docs" / "calibration_film_base.md"


def _film_base_docs():
    """The calibration manager's help for the film_base kind."""
    try:
        guide = FILM_BASE_GUIDE.read_text(encoding="utf-8")
    except OSError:
        guide = ""
    return {
        "tolerances": {
            "base_tol_d": "A roll's global film base counts as RIGHT when its "
                          "worst-channel density error vs your approved base is "
                          f"at most this (D). Default {FILM_BASE_TOL_D}: same-region "
                          "sampling noise is <0.005 D, a wrong region 0.1–0.7 D."},
        "toggles": {
            "downsample": "FILM BASE: the resolution the frames are cached at for "
                          f"the base search (default {FILM_BASE_DOWNSAMPLE} = half "
                          "size: same picks, 1/4 the RAM, ~3x faster). 1 = exactly "
                          "what production does — use it to confirm a result."},
        "guide": guide,
    }


class NegaAdapter(runner.CalibrationAdapter):
    registry = reg
    schema = an._tuning
    evaluators = EVALUATORS     # same dict object — in-place test patches are seen
    metric_name = METRIC_NAME
    description = "Recorded calibration sessions (spec 05)"

    # Dynamic so tests that rebind the module globals (CALIB_DIR /
    # discover_image_rolls) are still honoured by the shared runner.
    @property
    def calib_dir(self):
        return CALIB_DIR

    def worst_key(self, kind):
        return _worst_key(kind)

    def headline(self, kind, agg):
        return _headline(kind, agg)

    def discover_rolls(self, roll_ids=None):
        return discover_image_rolls(roll_ids)

    def discover_rolls_for(self, kind, roll_ids=None):
        return discover_kind_rolls(kind, roll_ids)

    def proc_workers(self, n):
        return an._proc_workers(n)

    def map_frames(self, fn, items, workers, on_done=None):
        return an._map_frames(fn, items, workers, on_done=on_done)

    def review(self, session_dir, roll_id=None):
        return review_session(session_dir, roll_id)

    def base_preset(self):
        # the preset auto_negadoctor loaded at import ($NEGA_PRESET, set from
        # fit.base_preset by _apply_base_preset_from_argv, else "default")
        return an.DEFAULT_PRESET

    # -- the NN inversion TRAINER kind (specs/07_nn_inversion.md) ----------
    trainers = {"inversion_nn": lambda rolls, config, session_dir, log:
                _train_nn(rolls, config, session_dir, log),
                # the NN crop stage (specs/08_nn_crop.md)
                "crop_nn": lambda rolls, config, session_dir, log:
                _train_crop_nn(rolls, config, session_dir, log),
                # the direct NN inversion (specs/09_nn_inversion_direct.md)
                "inversion_nn_direct": lambda rolls, config, session_dir, log:
                _train_nn_direct(rolls, config, session_dir, log),
                # the NN film base (specs/10_nn_film_base.md)
                "film_base_nn": lambda rolls, config, session_dir, log:
                _train_film_base_nn(rolls, config, session_dir, log)}
    trainer_methods = {"inversion_nn": nn_spec.method_params(),
                       "crop_nn": crop_nn.method_params(),
                       "inversion_nn_direct": nn_direct.method_params(),
                       "film_base_nn": film_base_nn.method_params()}
    tolerance_fields = {"inversion_nn": nn_spec.tolerance_fields(),
                        "crop_nn": crop_nn.tolerance_fields(),
                        "inversion_nn_direct": nn_direct.tolerance_fields(),
                        "film_base_nn": film_base_nn.tolerance_fields(),
                        "film_base": [("base_tol_d", float)]}
    # crop_nn trains a model the CROP stage selects (CROP_NN_MODEL): its sessions
    # record base preset + upstream and write fitted_stage.json like a stage kind
    # (inversion_nn_direct likewise for the INVERSION stage: INVERSION_NN_MODEL)
    # (film_base_nn likewise for the FILM_BASE stage: FILM_BASE_NN_MODEL)
    trainer_stage = {"crop_nn": "crop", "inversion_nn_direct": "inversion",
                     "film_base_nn": "film_base"}
    # the PIPELINE kind retrain_chain: vignette (re-fit only if needed) -> NN film
    # base -> NN crop -> direct NN inversion, each step on the preset the step
    # before produced (tests/retrain_chain.py, docs/adding_a_gt_roll.md)
    pipelines = {retrain_chain.KIND: lambda config: retrain_chain.run_config(config)}
    pipeline_methods = {retrain_chain.KIND: retrain_chain.METHODS}
    docs = {retrain_chain.KIND: retrain_chain.calibration_docs(),
            "inversion_nn": nn_spec.calibration_docs(),   # the manager's help
            "crop_nn": crop_nn.calibration_docs(),
            "inversion_nn_direct": nn_direct.calibration_docs(),
            "film_base_nn": film_base_nn.calibration_docs(),
            "film_base": _film_base_docs()}
    # the manager's pipeline-stage headers (kinds() order = processing order)
    stage_notes = {
        retrain_chain.KIND: "the whole NN pipeline in order — vignette check → NN "
                            "film base → NN crop → direct NN inversion — each step "
                            "trained on the previous one's result, adopted when it "
                            "wins",
        "vignette": "lens + backlight falloff, estimated per roll (runs first)",
        "film_base": "roll-wide film base (Dmin), on vignette-corrected frames",
        "film_base_nn": "NN alternative to the analytical film base: the base "
                        "COLOUR picked from all frames' colours, learned from your "
                        "approved bases (a film_base stage preset selects the model)",
        "crop": "content rectangle; classifies rebate/leak against the film base",
        "crop_nn": "NN alternative to the analytical crop, learned from your "
                   "hand-drawn crops (a crop stage preset selects the model)",
        "inversion": "the picture: pickers, white balance, print tune",
        "inversion_nn": "NN corrections on top of the inversion result",
        "inversion_nn_direct": "NN alternative to the analytical inversion: params "
                               "straight from the negative + film base + crop (an "
                               "inversion stage preset selects the model)",
    }

    def kinds(self):
        # pipeline order, each trainer right after the stage it belongs to
        order = ["vignette", "film_base", "film_base_nn", "crop", "crop_nn",
                 "inversion", "inversion_nn", "inversion_nn_direct"]
        ks = super().kinds()
        return [k for k in order if k in ks] + [k for k in ks if k not in order]

    # the manager's "Ground truth" tab: every roll in fixtures/rolls/, opened in
    # the debug UI on its newest session (in-place editing, untouched = approved)
    def gt_rolls(self):
        import contextlib
        import io
        import check_gt_rolls
        out = []
        for r in rqt.discover_rolls():
            sessions = []
            for d in sorted({f.parent for f in r["fixtures"]}):
                rev = rqt.gt_session_reviewed(d)
                sessions.append({
                    "name": d.relative_to(r["dir"]).as_posix(), "dir": str(d),
                    "reviewed": ", ".join(sorted(rev)) if rev is not None else "legacy",
                    "frames": len(list(d.glob("*_annotations.json")))})
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                check_gt_rolls.check_roll(r)
            kinds = [k for k in ("film_base", "crop", "look") if k in r["gt"]]
            out.append({"id": r["id"], "dir": str(r["dir"]),
                        "gt": ", ".join(kinds) or "— (vignette only)",
                        "frames": len(r["images"]), "sessions": sessions,
                        "summary": buf.getvalue().strip()})
        return out

    def gt_edit_argv(self, session_dir):
        return [str(TESTS_DIR.parent / "debug_ui.py"), str(session_dir)]

    def default_base_label(self, kind, method=None):
        if kind == retrain_chain.KIND:
            return retrain_chain.default_base_label(method)
        if kind in self.trainers and method == "evaluate":
            return f"the model's own base preset, else {self.base_preset()}"
        return self.base_preset()

    def fittable(self, kind):
        if kind == "inversion_nn":
            return nn_spec.fittable()
        if kind in ("crop_nn", "inversion_nn_direct", "film_base_nn",
                    retrain_chain.KIND):
            return {}            # a trained model / a pipeline: no constants to fit
        return reg.fittable(kind)


def _train_crop_nn(rolls, config, session_dir, log):
    """The crop_nn trainer (its `train` method imports torch lazily)."""
    import crop_nn_train
    return crop_nn_train.train(rolls, config, session_dir, log)


def _train_film_base_nn(rolls, config, session_dir, log):
    """The film_base_nn trainer (its `train` method imports torch lazily)."""
    import film_base_nn_train
    return film_base_nn_train.train(rolls, config, session_dir, log)


def _train_nn_direct(rolls, config, session_dir, log):
    """The inversion_nn_direct trainer (its `train` method imports torch lazily)."""
    import nn_direct_train
    return nn_direct_train.train(rolls, config, session_dir, log)


def _train_nn(rolls, config, session_dir, log):
    """The inversion_nn trainer (lazy: torch is only needed when it runs)."""
    try:
        import nn_train
    except ImportError as e:
        raise SystemExit("the inversion_nn kind needs the optional torch stack — "
                         f"run `uv sync --group nn` ({e})")
    return nn_train.train(rolls, config, session_dir, log)


ADAPTER = NegaAdapter()


# Back-compat shims so existing callers / self-tests keep their old entry points
# even though the machinery now lives in common.calibration.runner.
optimize = runner.optimize
principal_components = runner.principal_components


def build_spec(kind, fit_params):
    return runner.build_spec(reg, kind, fit_params)


def run_session(config):
    return runner.run_session(ADAPTER, config)


def run_cross_validation(config):
    return runner.run_cross_validation(ADAPTER, config)


if __name__ == "__main__":
    sys.exit(runner.run_main(ADAPTER))
