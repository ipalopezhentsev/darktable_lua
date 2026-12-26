"""Reproducible, RECORDED calibration sessions (spec 05) — auto_negadoctor.

The shared engine (optimizers, recorded-session lifecycle, CLI) lives in
`common/calibration/runner.py`; this module supplies only the negadoctor-specific
pieces: the per-kind EVALUATORS (the metric), roll discovery, the parallel map, the
per-kind cosmetics, and the `--review` debug-UI hook — wired through a
`runner.CalibrationAdapter`.

One optimizer KIND + the NN trainers (film_base_nn, crop_nn,
inversion_nn_direct, orientation_nn) + the retrain_chain pipeline, each with its
own metric and history index (INDEX_<kind>.md), listed in PIPELINE order:

  vignette   per roll: did fit_vignette_profile produce a valid fit? + its residual.

The analytical `film_base` and `crop` kinds were removed with their code
(2026-12-04), the analytical `inversion` kind and spec 07's corrective
`inversion_nn` with the analytical inversion (2026-12-05): the film base, the crop
and the inversion are NN stages (film_base_nn / crop_nn / inversion_nn_direct).
Their old configs and sessions stay under tests/calibrations/ as history
(`NegaAdapter.retired_kinds`).
TUNING ORDER = pipeline order: vignette, film base, crop, inversion.
RECORD-ONLY: the runner never edits auto_negadoctor.py; the user adopts fitted
values by hand.

Run (evaluate the current algorithm, no search):
  uv run python auto_negadoctor/tests/run_calibration.py \
      --config .../configs/vignette_default.json --method none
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
                    fit = json.loads(Path(path).read_text()).get("fit") or {}
                    name = fit.get("base_preset") or None
                    if not name and fit.get("method") == "refold" and fit.get("session"):
                        # a refold runs on the base preset of the session it rebuilds
                        old = json.loads((TESTS_DIR / "calibrations" / fit["session"]
                                          / "config.json").read_text())
                        name = ((old.get("fit") or {}).get("base_preset")
                                or old.get("base_preset") or None)
                except (OSError, ValueError):
                    pass
    if name:
        os.environ["NEGA_PRESET"] = str(name)


if __name__ == "__main__":
    _apply_base_preset_from_argv(sys.argv[1:])

import auto_negadoctor as an          # noqa: E402
import nega_model as nm               # noqa: E402
import run_quality_tests as rqt       # noqa: E402
import calibration_registry as reg    # noqa: E402
import crop_nn                        # noqa: E402  (torch-free: the NN crop stage)
import nn_direct                      # noqa: E402  (torch-free: the direct NN inversion)
import film_base_nn                   # noqa: E402  (torch-free: the NN film base)
import orientation_nn                 # noqa: E402  (torch-free: the NN orientation)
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
    "vignette": "vignette_fit_rejected_count + median_residual",
    "crop_nn": "crop objective of the NN crop vs your hand-drawn crop: over-trim "
               "+ W*under-trim (frame-area fractions; the crop kind's soft "
               "containment), vs the base preset's own crop (its model); with "
               "cross-validation every frame is scored by a model that never saw "
               "its roll",
    "film_base_nn": "the film_base metric for the NN film base (the base COLOUR "
                    "picked from all frames' colours): sum over rolls of the "
                    "density error beyond base_tol_d vs your approved base, vs the "
                    "base preset's own film base (its model); with cross-validation "
                    "every roll is scored by a model that never saw it",
    "inversion_nn_direct": "histogram_emd_total of the DIRECT NN's render (params "
                           "predicted from the negative alone) vs your edit's "
                           "render, picture vs picture over your crop; with "
                           "cross-validation every frame is scored by a model that "
                           "never saw its roll",
    "orientation_nn": "frames whose suggested upright turn differs from your "
                      "approved one, vs the base preset's own suggestions (its "
                      "model; none = as exported); with cross-validation every "
                      "frame is scored by a model that never saw its roll",
}


# ---------------------------------------------------------------------------
# Roll discovery
# ---------------------------------------------------------------------------

def discover_image_rolls(roll_ids=None):
    """Rolls with local TIFFs (every kind derives what it needs from them — the
    trainers' datasets, the vignette's envelope). Optionally filtered."""
    rolls = rqt.discover_rolls()
    if roll_ids:
        want = set(roll_ids)
        rolls = [r for r in rolls if r["id"] in want]
    return rolls


# The ground truth each kind needs (rqt.roll_gt_kinds: what a roll's sessions
# reviewed). None = no ground truth: the vignette needs only the TIFFs, so it
# checks every roll.
KIND_GT = {"vignette": None, "film_base_nn": "film_base", "crop_nn": "crop",
           "inversion_nn_direct": "look", "orientation_nn": "orientation"}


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


def _vig_record(roll_id, params, info, camera=True):
    """A roll's vignette record. No fit = rejected — except a FILM-SCANNER roll
    (`camera` False: no shutter time in the EXIF, an.camera_scan) whose envelope
    fits as negligible: production then applies no correction
    (an.vignette_fallback), and that is the right answer — a scanner's envelope
    is flat (roll 2208-1, within 1% out to r = 0.86). Counting it as rejected
    made the retrain chain re-fit the estimator until it forced a vignette onto
    that flat scanner (2026-12-16). A camera roll's negligible fit stays
    rejected (production falls back to the rig's DEFAULT_VIGNETTE: the data was
    unreadable), and so does a scanner roll's fit that FAILED. The negligible
    fit's residual still counts in the median."""
    reason = info.get("reason")
    flat_scanner = (params is None and not camera
                    and reason == "vignette negligible")
    return {"roll": roll_id, "stem": "(roll)",
            "rejected": params is None and not flat_scanner,
            "residual": info.get("residual"),
            "corner_falloff": info.get("corner_falloff"),
            "reason": reason, "strength": (params or {}).get("strength")}


def _envelope_record(roll_id, env, cfg=None, camera=True):
    """A vignette per-roll record from a (possibly empty) captured envelope;
    `camera` = an.camera_scan of the roll (see _vig_record)."""
    if env["r"] is None:
        return _vig_record(roll_id, None, {"reason": env["reason"],
                                           "frames": env["used"]}, camera)
    cfg = cfg if cfg is not None else an.DEFAULT_TUNING
    return _vig_record(roll_id,
                       *an.fit_vignette_profile(env["r"], env["e"], env["used"],
                                                cfg), camera)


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
            env_rolls.append({"id": roll["id"], "env": env,
                              "camera": an.camera_scan(roll["images"], roll["exif"])})
            prep_secs[roll["id"]] = round(time.perf_counter() - t0, 2)
            ok = "captured" if env["r"] else f"UNAVAILABLE ({env['reason']})"
            print(f"[prep {i}/{nrolls}] roll {roll['id']}: envelope {ok} in "
                  f"{prep_secs[roll['id']]}s", flush=True)

        def evaluate(overrides):
            cfg = reg.to_tuning(overrides)
            return _vignette_result([_envelope_record(er["id"], er["env"], cfg,
                                                     er["camera"])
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
                           "exif": roll["exif"], "frame_cache": fc,
                           "camera": an.camera_scan(roll["images"], roll["exif"])})
            prep_secs[roll["id"]] = round(time.perf_counter() - t0, 2)
            ndec = sum(1 for c in fc if c is not None)
            print(f"[prep {i}/{nrolls}] roll {roll['id']}: {ndec}/{len(fc)} "
                  f"frame(s) decoded + cached in {prep_secs[roll['id']]}s "
                  "(trials re-fold from RAM — no more disk reads)", flush=True)

        def evaluate(overrides):
            cfg = reg.to_tuning(overrides)
            # Keep the per-frame envelope re-fold serial when this trial is
            # itself a parallel optimizer worker (cmaes / random / spsa): nesting
            # P trials x 8 workers thrashes the memory bus.
            ctx = (an.serial_frames()
                   if getattr(runner._trial_local, "serial", False)
                   else contextlib.nullcontext())
            with ctx:
                return _vignette_result([
                    _vig_record(roll["id"],
                                *an.estimate_vignette(roll["images"], roll["exif"],
                                                      frame_cache=roll["frame_cache"],
                                                      cfg=cfg),
                                roll["camera"])
                    for roll in cached])

    return evaluate, prep_secs


EVALUATORS = {
    "vignette": make_vignette_evaluator,
}


# ---------------------------------------------------------------------------
# Per-kind cosmetics + review (the adapter hooks)
# ---------------------------------------------------------------------------

def _worst_key(kind):
    return {"inversion_nn_direct": ("total", True),
            "crop_nn": ("cost", True),
            "vignette": ("residual", True),
            "film_base_nn": ("error_d", True),
            "orientation_nn": ("cost", True)}[kind]


def _headline(kind, agg):
    if kind == "inversion_nn_direct":
        v = f" {agg['verdict']}" if agg.get("verdict") else ""
        hb = agg.get("base_heldout_rolls")
        note = (f"; baseline in-sample on {len(hb)} roll(s) — the verdict used "
                "their held-out results" if hb else "")
        return (f"EMD {runner._fmt(agg['median_base_total'])}->"
                f"{runner._fmt(agg['median_total'])} ({agg['scored']}; "
                f"{agg['frames_improved']}/{agg['n_frames']} better{note}) "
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
    if kind == "orientation_nn":
        v = f" {agg['verdict']}" if agg.get("verdict") else ""
        return (f"wrong {agg['base_errors']}->{agg['errors']}/{agg['n_frames']} "
                f"frames ({agg['scored']}), misses flagged "
                f"{agg['misses_flagged']}/{agg['errors']}, flagged "
                f"{agg['flagged']}{v}")
    return (f"rejected {agg['rejected_rolls']} "
            f"resid {runner._fmt(agg['median_residual'])}")


def _review_payload(kind, fr, roll_meta):
    """The kind-specific result the debug UI's R toggle swaps (live vs fitted).
    `kind` is the REVIEW kind: crop (a crop_nn session), vignette, else inversion
    (an inversion_nn_direct / film_base_nn session: the params)."""
    if kind == "crop":
        return {"border": list(fr["border"])}
    if kind == "vignette":
        return {"vignette": (roll_meta or {}).get("vignette")}
    return {"params": fr["params"], "params_hex": fr["params_hex"]}  # inversion


def _review_run(kind, roll, cfg, progress=None):
    """Run the pipeline once with `cfg` and return {stem: payload} + roll_meta.
    `progress(done, total)` (optional) is forwarded to process_roll."""
    frames, roll_meta = an.process_roll(roll["images"], roll["exif"], progress,
                                        cfg=cfg)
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
    if kind in NegaAdapter.retired_kinds:
        raise ValueError(f"a {kind} session can't be reviewed: the kind was "
                         f"retired — {NegaAdapter.retired_kinds[kind]}")
    if kind in NOT_REVIEWABLE:
        raise ValueError(f"a {kind} session can't be reviewed in the debug UI: "
                         f"{NOT_REVIEWABLE[kind]}")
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

    # A crop_nn session reviews the crop: FITTED = the base preset with its crop
    # stage switched to the session's model.
    # An inversion_nn_direct session reviews like inversion: FITTED = the base
    # preset with its inversion stage switched to the session's model. A
    # film_base_nn session likewise, with its film_base stage switched.
    ui_kind = ("inversion" if kind in ("inversion_nn_direct", "film_base_nn")
               else "crop" if kind == "crop_nn" else kind)
    live_payloads, live_frames, _ = _review_run(ui_kind, roll, an.DEFAULT_TUNING,
                                                _phase(0, 48))
    if kind == "inversion_nn_direct":
        base_cfg = an.DEFAULT_TUNING
        if (session / "model" / "model.json").is_file():
            base_cfg = base_cfg._replace(INVERSION_NN_MODEL=str(session / "model"))
        else:
            print("This inversion_nn_direct session has no final model (cross-"
                  "validation without cv_final_fit) — FITTED shows the base "
                  "preset's inversion.")
        fit_payloads, frames, roll_meta = _review_run(ui_kind, roll, base_cfg,
                                                      _phase(50, 98))
    elif kind == "film_base_nn":
        base_cfg = an.DEFAULT_TUNING
        if (session / "model" / "model.json").is_file():
            base_cfg = base_cfg._replace(FILM_BASE_NN_MODEL=str(session / "model"))
        else:
            print("This film_base_nn session has no final model (cross-validation "
                  "without cv_final_fit) — FITTED shows the base preset's film base.")
        fit_payloads, frames, roll_meta = _review_run(ui_kind, roll, base_cfg,
                                                      _phase(50, 98))
    elif kind == "crop_nn":
        base_cfg = an.DEFAULT_TUNING
        if (session / "model" / "model.json").is_file():
            base_cfg = base_cfg._replace(CROP_NN_MODEL=str(session / "model"))
        else:
            print("This crop_nn session has no final model (cross-validation "
                  "without cv_final_fit) — FITTED shows the base preset's crop.")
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


# kinds whose sessions --review can't show (it swaps the params / crop /
# vignette the R key cycles; an orientation is none of those)
NOT_REVIEWABLE = {
    "orientation_nn": "its report lists every held-out miss; to see a model's "
                      "suggestions, pick a preset whose orientation stage uses it "
                      "in the debug UI (the auto turn)"}


def review_session(session_dir, roll_id=None):
    """Open the debug UI on a finished session showing its FITTED result, with the R
    toggle flipping to the LIVE (current source-code) result. N toggles vignette.
    A multi-roll session also gets an in-window roll dropdown.

    The UI opens IMMEDIATELY on a meta-only dir and builds the first roll IN-WINDOW
    (progress overlay) — the same path a roll switch uses — instead of blocking here
    on the build before the window appears."""
    session = Path(session_dir)
    config = json.loads((session / "config.json").read_text())
    if config.get("kind") in NegaAdapter.retired_kinds:
        print(f"This {config['kind']} session can't be reviewed: the kind was "
              f"retired — {NegaAdapter.retired_kinds[config['kind']]}. Its "
              "report.md / results.json stay as history.")
        return None
    if config.get("kind") in NOT_REVIEWABLE:
        print(f"This {config['kind']} session can't be reviewed in the debug UI: "
              f"{NOT_REVIEWABLE[config['kind']]}")
        return None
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

    # -- the TRAINER kinds: one per NN stage ---------------------------------
    trainers = {# the NN crop stage (specs/08_nn_crop.md)
                "crop_nn": lambda rolls, config, session_dir, log:
                _train_crop_nn(rolls, config, session_dir, log),
                # the direct NN inversion (specs/09_nn_inversion_direct.md)
                "inversion_nn_direct": lambda rolls, config, session_dir, log:
                _train_nn_direct(rolls, config, session_dir, log),
                # the NN film base (specs/10_nn_film_base.md)
                "film_base_nn": lambda rolls, config, session_dir, log:
                _train_film_base_nn(rolls, config, session_dir, log),
                # the NN orientation (specs/11_nn_orientation.md)
                "orientation_nn": lambda rolls, config, session_dir, log:
                _train_orientation_nn(rolls, config, session_dir, log)}
    trainer_methods = {"crop_nn": crop_nn.method_params(),
                       "inversion_nn_direct": nn_direct.method_params(),
                       "film_base_nn": film_base_nn.method_params(),
                       "orientation_nn": orientation_nn.method_params()}
    tolerance_fields = {"crop_nn": crop_nn.tolerance_fields(),
                        "inversion_nn_direct": nn_direct.tolerance_fields(),
                        "film_base_nn": film_base_nn.tolerance_fields(),
                        "orientation_nn": orientation_nn.tolerance_fields()}
    # crop_nn trains a model the CROP stage selects (CROP_NN_MODEL): its sessions
    # record base preset + upstream and write fitted_stage.json like a stage kind
    # (inversion_nn_direct likewise for the INVERSION stage: INVERSION_NN_MODEL)
    # (film_base_nn likewise for the FILM_BASE stage: FILM_BASE_NN_MODEL)
    # (orientation_nn likewise for the ORIENTATION stage: ORIENTATION_NN_MODEL —
    # an independent stage: no upstream recorded)
    trainer_stage = {"crop_nn": "crop", "inversion_nn_direct": "inversion",
                     "film_base_nn": "film_base", "orientation_nn": "orientation"}
    # the analytical film-base search + content crop were deleted 2026-12-04, the
    # analytical inversion (and spec 07's NN that corrected it) 2026-12-05; their
    # old configs / sessions stay listed as history in the manager
    retired_kinds = {
        "film_base": "the analytical film-base search was deleted 2026-12-04 "
                     "(film_base_nn replaces it)",
        "crop": "the analytical content crop was deleted 2026-12-04 "
                "(crop_nn replaces it)",
        "inversion": "the analytical inversion was deleted 2026-12-05 "
                     "(inversion_nn_direct replaces it)",
        "inversion_nn": "spec 07's NN corrected the analytical inversion, deleted "
                        "2026-12-05 (inversion_nn_direct replaces both)"}
    # the PIPELINE kind retrain_chain: vignette (re-fit only if needed) -> NN film
    # base -> NN crop -> direct NN inversion, each step on the preset the step
    # before produced (tests/retrain_chain.py, docs/adding_a_gt_roll.md)
    pipelines = {retrain_chain.KIND: lambda config: retrain_chain.run_config(config)}
    pipeline_methods = {retrain_chain.KIND: retrain_chain.METHODS}
    docs = {retrain_chain.KIND: retrain_chain.calibration_docs(),
            "crop_nn": crop_nn.calibration_docs(),
            "inversion_nn_direct": nn_direct.calibration_docs(),
            "film_base_nn": film_base_nn.calibration_docs(),
            "orientation_nn": orientation_nn.calibration_docs()}
    # the manager's pipeline-stage headers (kinds() order = processing order)
    stage_notes = {
        retrain_chain.KIND: "the whole NN pipeline in order — vignette check → NN "
                            "film base → NN crop → direct NN inversion — each step "
                            "trained on the previous one's result, adopted when it "
                            "wins",
        "vignette": "lens + backlight falloff, estimated per roll (runs first)",
        "film_base_nn": "the roll-wide film base (Dmin): its COLOUR picked from all "
                        "frames' colours by a network learned from your approved "
                        "bases (a film_base stage preset selects the model)",
        "crop_nn": "the content crop: a network learned from your hand-drawn "
                   "crops (a crop stage preset selects the model)",
        "inversion_nn_direct": "the picture: every negadoctor param straight from "
                               "the negative + film base + crop, by a network "
                               "learned from your edits (an inversion stage preset "
                               "selects the model)",
        "orientation_nn": "the upright turn the debug UI suggests for each frame, "
                          "by a network learned from your approved orientations "
                          "(an orientation stage preset selects the model; it "
                          "doesn't depend on the stages before it)",
    }

    def kinds(self):
        # pipeline order, each trainer right after the stage it belongs to
        order = ["vignette", "film_base_nn", "crop_nn", "inversion_nn_direct",
                 "orientation_nn"]
        ks = super().kinds()
        return [k for k in order if k in ks] + [k for k in ks if k not in order]

    # the manager's "Ground truth" tab: every roll in fixtures/rolls/, opened in
    # the debug UI on its newest session (in-place editing, untouched = approved)
    def gt_rolls(self):
        import contextlib
        import io
        import check_gt_rolls
        out = []
        for r in rqt.discover_rolls(require_images=False):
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
            kinds = [k for k in check_gt_rolls.GT_ORDER if k in r["gt"]]
            no_tifs = not r["images"]
            out.append({"id": r["id"], "dir": str(r["dir"]),
                        "gt": ", ".join(kinds) or "— (vignette only)",
                        "frames": "no TIFFs" if no_tifs else len(r["images"]),
                        "no_tiffs": no_tifs, "sessions": sessions,
                        "summary": buf.getvalue().strip()})
        return out

    def gt_edit_argv(self, session_dir):
        return [str(TESTS_DIR.parent / "debug_ui.py"), str(session_dir)]

    def gt_signature(self):
        # A save adds a session folder (the roll folder's mtime moves) or a roll
        # folder (the rolls folder's); an in-place edit rewrites files inside a
        # session folder (its mtime). Directory mtimes only — no file reads.
        root = rqt.ROLLS_DIR
        sig = []
        try:
            sig.append(("", root.stat().st_mtime_ns))
            for d in sorted(p for p in root.iterdir() if p.is_dir()):
                sig.append((d.name, d.stat().st_mtime_ns))
                sig += [(f"{d.name}/{s.name}", s.stat().st_mtime_ns)
                        for s in sorted(p for p in d.iterdir() if p.is_dir())]
        except OSError:
            return None
        return tuple(sig)

    def gt_session_info(self, session_dir):
        return gt_session_text(session_dir)

    def default_base_label(self, kind, method=None):
        if kind == retrain_chain.KIND:
            return retrain_chain.default_base_label(method)
        if kind in self.trainers and method == "evaluate":
            return f"the model's own base preset, else {self.base_preset()}"
        return self.base_preset()

    def fittable(self, kind):
        if kind in ("crop_nn", "inversion_nn_direct", "film_base_nn",
                    "orientation_nn", retrain_chain.KIND):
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


def _train_orientation_nn(rolls, config, session_dir, log):
    """The orientation_nn trainer (no torch: OpenCV's dnn + sklearn)."""
    import orientation_nn_train
    return orientation_nn_train.train(rolls, config, session_dir, log)


_GT_MODEL_FIELDS = (("film base", "FILM_BASE_NN_MODEL"), ("crop", "CROP_NN_MODEL"),
                    ("crop B&W", "CROP_NN_MODEL_BW"),
                    ("inversion", "INVERSION_NN_MODEL"),
                    ("orientation", "ORIENTATION_NN_MODEL"))


def _counted(counter):
    """'a (3), b (1)' — most frequent first; a single value without a count."""
    items = counter.most_common()
    if len(items) == 1:
        return str(items[0][0])
    return ", ".join(f"{k} ({n})" for k, n in items)


def gt_session_text(session_dir):
    """The Ground truth tab's description of ONE session folder: its manifest
    (saved when / from where / what was reviewed), the preset + models its frames
    were analysed with (baked into each *_debug_nega.json), the film type and
    film base, what the annotations edit, and which newer session of the roll
    overrides it for which kinds (the last session by name wins per kind)."""
    import collections
    d = Path(session_dir)
    lines = [f"Session {d.name}"]
    presets_dir = TESTS_DIR.parent / "presets"

    def row(label, value):
        lines.append(f"  {label + ':':<17}{value}")

    man = {}
    try:
        man = json.loads((d / rqt.GT_MANIFEST).read_text())
    except (OSError, ValueError):
        man = {}
    if man:
        saved = str(man.get("saved", "?")).replace("T", " ")
        row("saved", saved)
        if man.get("from"):
            row("from", man["from"])
        if man.get("converted_from"):
            row("converted", "from " + ", ".join(man["converted_from"]))
        row("reviewed", ", ".join(sorted(man.get("reviewed") or [])) or "nothing")
    else:
        lines.append("  legacy session (no gt_session.json): only explicit edits "
                     "are ground truth")

    presets, models, film, winners, overrides, base_models, inv_models = (
        collections.Counter() for _i in range(7))
    n_debug = 0
    for f in sorted(d.glob("*_debug_nega.json")):
        try:
            fr = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        n_debug += 1
        presets[fr.get("preset") or "(not recorded)"] += 1
        const = fr.get("constants") or {}
        for label, field in _GT_MODEL_FIELDS:
            if const.get(field):
                models[(label, const[field])] += 1
        film["B&W" if fr.get("bw") else "colour"] += 1
        fb = fr.get("film_base") or {}
        if fb.get("global_winner_stem"):
            winners[fb["global_winner_stem"]] += 1
        ovr = fb.get("base_override") or {}
        if ovr.get("source_stem"):
            overrides[ovr["source_stem"]] += 1
        if isinstance(fb.get("nn"), dict) and fb["nn"].get("model"):
            base_models[fb["nn"]["model"]] += 1
        inv = fr.get("inversion_nn") or {}
        if isinstance(inv, dict) and (inv.get("model") or inv.get("model_ref")):
            inv_models[inv.get("model") or inv.get("model_ref")] += 1

    n_ann = len(list(d.glob("*_annotations.json")))
    row("frames", f"{n_debug} analysed, {n_ann} annotation files"
        + (f", {man['edited']} edited when saved" if "edited" in man else ""))
    if n_debug:
        row("preset", _counted(collections.Counter({
            n + ("" if n.startswith("(") or (presets_dir / f"{n}.json").is_file()
                 else " (deleted since)"): c for n, c in presets.items()})))
        for label, _field in _GT_MODEL_FIELDS:
            names = collections.Counter({m: n for (lab, m), n in models.items()
                                         if lab == label})
            if names:
                row(f"{label} model", _counted(names))
        if inv_models and not any(lab == "inversion" for lab, _m in models):
            row("inversion model", _counted(inv_models))
        row("film", _counted(film))
        base = _counted(winners) if winners else "(not recorded)"
        if overrides:
            base += f"  — set by hand from {_counted(overrides)}"
        elif base_models:
            base += f"  — NN {_counted(base_models)}"
        row("film base", f"frame {base}")

    edits = collections.Counter()
    for f in sorted(d.glob("*_annotations.json")):
        try:
            a = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if a.get("crop_correction"):
            edits["crop"] += 1
        if a.get("print_overrides") or a.get("wb_overrides"):
            edits["look (print / wb)"] += 1
        pc = a.get("patch_corrections") or {}
        if "film_base" in pc:
            edits["film-base patch"] += 1
        if a.get("global_base"):
            edits["global film base set here"] += 1
        if a.get("patch_notes"):
            edits["notes"] += 1
    row("edits", ", ".join(f"{k} {n}" for k, n in edits.items())
        or "none — every frame approved as shown")

    # newer sessions of the same roll win per reviewed kind
    roll = d.parent
    mine = set(man.get("reviewed") or []) if man else None
    later = [s for s in sorted(p for p in roll.iterdir() if p.is_dir())
             if s.name > d.name and any(s.glob("*_annotations.json"))]
    if mine is not None and later:
        beaten = []
        for s in later:
            rev = rqt.gt_session_reviewed(s)
            hit = sorted(mine & rev) if rev is not None else []
            if hit:
                beaten.append(f"{s.name} ({', '.join(hit)})")
        if beaten:
            row("overridden by", "; ".join(beaten) + " (newer)")
    elif later == []:
        row("newest", "yes — it wins for what it reviewed")
    return "\n".join(lines)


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
