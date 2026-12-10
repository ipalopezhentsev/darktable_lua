"""Reproducible, RECORDED calibration sessions — auto_retouch (dust + stroke).

The shared engine (optimizers, recorded-session lifecycle, CLI) lives in
`common/calibration/runner.py` — the SAME engine auto_negadoctor uses. This module
supplies only the retouch-specific pieces: the per-kind EVALUATORS (the metric),
roll discovery, the parallel map, the per-kind cosmetics, and the `--review` hook —
wired through a `runner.CalibrationAdapter`.

GROUND TRUTH (since 2026-12-10, the negadoctor way — retouch_gt.py): one folder
per roll under `tests/fixtures/rolls/<roll_id>/` holding the roll's JPEG exports
and its saved sessions (`gt_<date>_<time>/`, written by the debug UI's Ground
truth → Save as ground-truth roll…). The roll's newest session that reviewed
the dust is its ground truth: every frame's `shown` record = the brushes the
screen showed (untouched = approved). Every frame of such a roll counts.

THE METRIC judges the healed PICTURE, not brush positions (retouch_gt.score_frame):
the trial's detections and the ground truth are both healed with darktable's
heal (heal_render) and compared region by region — dust LEFT where the ground
truth healed (W_MISS) and detail LOST where the candidate healed more or where
it alone healed (W_FP), in gray levels. PRECISION-WEIGHTED (W_FP > W_MISS, default
3:1, `fit.tolerances`). The two kinds fit different constants (dot / stroke
gates) against the SAME objective: the whole detection set heals the frame.

RECORD-ONLY: the runner never edits detect_dust.py. A session writes its best
constants to `fitted_params.json` + a drop-in `fitted_preset.json`; adopt by hand
(`RETOUCH_PRESET=<preset>`), exactly like negadoctor.

Run (evaluate current detector, no search; needs roll images present):
  uv run python auto_retouch/tests/run_calibration.py \
      --config .../calibrations/configs/dust_default.json --method none
Fit:        ... --method coordinate_descent   (slow — detection per frame per trial)
Review:     ... --review <session_dir> [roll_id]
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR.parent.parent))   # repo root -> common
sys.path.insert(0, str(TESTS_DIR.parent))          # auto_retouch -> detect_dust/tuning
sys.path.insert(0, str(TESTS_DIR))

import detect_dust as dd              # noqa: E402
import tuning                         # noqa: E402
import retouch_gt                     # noqa: E402
import calibration_registry as reg    # noqa: E402
import dust_nn_train                  # noqa: E402
from common.calibration import runner  # noqa: E402

ROLLS_DIR = retouch_gt.ROLLS_DIR
CALIB_DIR = TESTS_DIR / "calibrations"

BIG_PENALTY = runner.BIG_PENALTY
_median = runner._median
_per_roll_summary = runner.per_roll_summary

_OUTCOME = ("healed picture vs ground truth: W_FP*detail lost + W_MISS*dust left "
            "(gray levels, precision-weighted)")
METRIC_NAME = {"dust": _OUTCOME, "stroke": _OUTCOME,
               "dust_nn": "the same healed-picture score, held out (frames detected "
                          "by a model that never saw them) vs the base preset's "
                          "detection"}


def _eval_frames(items, fn):
    return runner.eval_frames(ADAPTER, items, fn)


# ---------------------------------------------------------------------------
# Roll discovery (fixtures/rolls/<roll_id>/ with a dust GT session)
# ---------------------------------------------------------------------------

def discover_rolls(roll_ids=None):
    """[{id, dir, session, frames}] — every roll with a dust ground-truth session
    (its newest), `frames` = retouch_gt.gt_frames with the export present."""
    rolls = []
    for d in retouch_gt.gt_rolls(ROLLS_DIR):
        rid = d.name
        if roll_ids and rid not in roll_ids:
            continue
        frames = retouch_gt.gt_frames(d)
        missing = [f["stem"] for f in frames if f["image"] is None]
        frames = [f for f in frames if f["image"] is not None]
        if missing:
            print(f"roll {rid}: {len(missing)} frame(s) without their JPEG export "
                  f"skipped ({', '.join(missing[:6])}{' …' if len(missing) > 6 else ''})")
        if not frames:
            print(f"SKIP roll {rid}: no JPEG exports in {d} (see fixtures/rolls/README.md)")
            continue
        rolls.append({"id": rid, "dir": d, "session": frames[0]["session"],
                      "frames": frames})
    return rolls


# ---------------------------------------------------------------------------
# Evaluators
# ---------------------------------------------------------------------------

def score_detection(frame, spots, w_fp, w_miss):
    """retouch_gt.score_frame of a detection on one GT frame (its export read
    + the ground truth healed here: cheap next to the detection itself)."""
    gray = retouch_gt.load_gray(frame["image"])
    h, w = gray.shape[:2]
    gt = frame["spots"]
    if (w, h) != tuple(frame["size"]):          # a re-export at another size
        gt = retouch_gt.spots_from_record(
            retouch_gt.shown_record(gt, *frame["size"]), w, h)
    return retouch_gt.score_frame(retouch_gt.FrameTruth(gray, gt), spots,
                                  w_fp=w_fp, w_miss=w_miss)


def _make_evaluator(rolls, tolerances, kind):
    w_fp = float(tolerances.get("w_fp", 3.0))     # precision priority: FP costs more
    w_miss = float(tolerances.get("w_miss", 1.0))
    items = [(roll["id"], fr) for roll in rolls for fr in roll["frames"]]
    prep_secs = {roll["id"]: 0.0 for roll in rolls}  # detection IS the per-trial work

    def evaluate(overrides):
        cfg = reg.to_tuning(overrides)   # immutable per-trial cfg (no globals touched)

        def _one(it):
            rid, fr = it
            spots, _rej, err, _ls = dd.detect(str(fr["image"]), cfg=cfg)
            sc = score_detection(fr, spots or [], w_fp, w_miss)
            return {"roll": rid, "stem": fr["stem"], "error": err, **sc}

        per_frame = _eval_frames(items, _one)
        tot = {k: sum(r[k] for r in per_frame)
               for k in ("score", "left", "lost", "n_missed", "n_fp", "n_gt", "n_cand")}
        aggregate = {"objective_weighted": tot["score"],
                     "total_left": tot["left"], "total_lost": tot["lost"],
                     "total_missed": tot["n_missed"], "total_fp": tot["n_fp"],
                     "total_gt_spots": tot["n_gt"], "total_detected": tot["n_cand"],
                     "w_fp": w_fp, "w_miss": w_miss, "n_frames": len(per_frame)}
        return {"objective": tot["score"], "per_frame": per_frame,
                "per_roll": _per_roll_summary(per_frame, "score"),
                "aggregate": aggregate}

    return evaluate, prep_secs


def make_dust_evaluator(rolls, tolerances, fit_params=()):
    return _make_evaluator(rolls, tolerances, "dust")


def make_stroke_evaluator(rolls, tolerances, fit_params=()):
    return _make_evaluator(rolls, tolerances, "stroke")


EVALUATORS = {"dust": make_dust_evaluator, "stroke": make_stroke_evaluator}


# ---------------------------------------------------------------------------
# Per-kind cosmetics + review
# ---------------------------------------------------------------------------

def _worst_key(kind):
    return ("score", True)


def _headline(kind, agg):
    if kind == "dust_nn":
        verdict = f"; {agg['verdict']}" if agg.get("verdict") else ""
        return (f"picture {agg['base_score']:.0f} (base) -> {agg['score']:.0f} (NN, "
                f"{agg.get('scored')}); regions missed {agg['base_missed']} -> "
                f"{agg['missed']}, fp {agg['base_fp']} -> {agg['fp']}{verdict}")
    if "total_left" not in agg:                       # a session from before 2026-12-10
        return (f"fp {agg.get('total_fp')} missed {agg.get('total_missed')} "
                f"(W_fp={runner._fmtv(agg.get('w_fp'))})")
    return (f"left {agg['total_left']:.0f} lost {agg['total_lost']:.0f} "
            f"(regions missed {agg['total_missed']} fp {agg['total_fp']}; "
            f"W_fp={runner._fmtv(agg['w_fp'])})")


def _gt_review_payload(frame):
    """The GROUND-TRUTH spot set for the R cycle's GT source: the brushes the
    frame showed when it was saved (its `shown` record)."""
    return {"detected": list(frame["spots"]), "rejected": []}


def build_roll_review(session_dir, roll_id, review_dir, progress=None):
    """Build the fitted/live/GT review for ONE roll of a finished session into
    `review_dir` (the debug-session dir the UI loads), REPLACING any previous
    roll's frames there, and (re)write `review_meta.json` so the UI can offer an
    in-window roll switcher. Returns the resolved roll id, or None if the roll has
    no images. Shared by review_session (the first roll, before the UI launches)
    and the UI's roll switcher (subsequent rolls, via a lazy import — it runs IN
    the UI process on a background thread, no window restart).

    `progress(pct)` (optional, 0..100) is called as the two detection passes run,
    so the UI's switch overlay shows real progress instead of stalling."""
    from PIL import Image
    session = Path(session_dir)
    config = json.loads((session / "config.json").read_text())
    results = json.loads((session / "results.json").read_text())
    kind = config["kind"]
    fitted = results.get("fitted") or {}
    rolls = discover_rolls([roll_id] if roll_id else config["rolls"])
    if not rolls:
        return None
    roll = rolls[0]
    frames = {f["stem"]: f for f in roll["frames"]}
    n = max(1, len(frames))

    def _detect_all(cfg, lo, hi):
        items = [(st, str(f["image"])) for st, f in frames.items()]

        def one(it):
            stem, path = it
            try:
                spots, rej, _err, _ls = dd.detect(path, cfg=cfg)
                return stem, {"detected": spots or [], "rejected": rej or []}
            except Exception as ex:   # noqa: BLE001
                print(f"  {stem}: detect failed ({ex})")
                return stem, {"detected": [], "rejected": []}

        # Detection is full-res + slow, so report progress per finished frame,
        # mapped to the [lo, hi] band of the overlay bar.
        state = {"d": 0}

        def tick():
            state["d"] += 1
            if progress:
                progress(lo + (hi - lo) * state["d"] / n)

        res = ADAPTER.map_frames(one, items, ADAPTER.proc_workers(len(items)),
                                 on_done=(tick if progress else None))
        return dict(res)

    print(f"Detecting {len(frames)} frame(s) twice (fitted + live)…")
    fit = _detect_all(reg.to_tuning(fitted), 0, 48)
    live = _detect_all(dd.DEFAULT_TUNING, 50, 98)

    review_dir = Path(review_dir)
    review_dir.mkdir(parents=True, exist_ok=True)
    # Drop the previous roll's frame files so the UI reload sees ONLY this roll.
    for p in review_dir.glob("*_debug_spots.json"):
        p.unlink()
    for stem, fr in frames.items():
        p = fr["image"]
        try:
            with Image.open(p) as im:
                w, h = im.size
        except Exception:
            continue
        fp = fit.get(stem, {"detected": [], "rejected": []})
        lp = live.get(stem, fp)
        review = {"fitted": fp, "live": lp, "gt": _gt_review_payload(fr)}
        data = {
            "stem": stem, "image_path": str(p),
            "width": int(w), "height": int(h),
            "detected": fp["detected"], "rejected": fp["rejected"],
            "review_kind": kind,
            "review": review,
        }
        (review_dir / f"{stem}_debug_spots.json").write_text(
            json.dumps(data, indent=2, cls=dd.NumpyEncoder))
    # The UI reads this to populate its roll dropdown + drive the switcher.
    (review_dir / "review_meta.json").write_text(json.dumps({
        "session_dir": str(session), "kind": kind,
        "rolls": list(config["rolls"]), "current_roll": roll["id"],
    }, indent=2))
    if progress:
        progress(100)
    return roll["id"]


def review_session(session_dir, roll_id=None):
    """Open the dust debug UI on a finished session showing its FITTED detection,
    with R cycling FITTED -> GT (your annotation, the corrected output) -> LIVE
    (the current source-code detection) -> FITTED. A multi-roll session also gets
    an in-window roll dropdown.

    The UI opens IMMEDIATELY on a meta-only dir and builds the first roll IN-WINDOW
    (progress overlay) — the same path a roll switch uses — instead of blocking here
    on the detection before the window appears."""
    import shutil
    import subprocess
    import tempfile
    session = Path(session_dir)
    config = json.loads((session / "config.json").read_text())
    rolls = config.get("rolls") or []
    if not rolls:
        print("This session has no rolls to review.")
        return None
    current = roll_id or rolls[0]
    review_dir = Path(tempfile.mkdtemp(prefix="retouch_review_"))
    try:
        (review_dir / "review_meta.json").write_text(json.dumps({
            "session_dir": str(session), "kind": config["kind"],
            "rolls": list(rolls), "current_roll": current}, indent=2))
        ui = TESTS_DIR.parent / "debug_ui.py"
        print(f"Opening dust debug UI for {session.name} — building roll {current} "
              f"in-window (R: FITTED [{config['kind']}] -> GT -> live)")
        if len(rolls) > 1:
            print(f"  Roll dropdown: switch among {len(rolls)} rolls in-window")
        subprocess.run([sys.executable, str(ui), str(review_dir)])
    finally:
        shutil.rmtree(review_dir, ignore_errors=True)
    return session


# ---------------------------------------------------------------------------
# Adapter — the retouch surface the shared runner drives
# ---------------------------------------------------------------------------

class RetouchAdapter(runner.CalibrationAdapter):
    registry = reg
    schema = tuning                  # has .dump + .Tuning
    evaluators = EVALUATORS
    metric_name = METRIC_NAME
    description = "Recorded dust/stroke calibration sessions"
    # the NN dust dots (specs/07_nn_dust_spec.md): a TRAINER — its model is
    # selected by a preset's DOT_NN_MODEL (no staged presets here: the session
    # writes fitted_preset.json = the base preset naming its model)
    trainers = {"dust_nn": lambda rolls, config, session_dir, log:
                dust_nn_train.train(rolls, config, session_dir, log)}
    trainer_methods = {"dust_nn": dust_nn_train.method_params()}
    tolerance_fields = {"dust_nn": dust_nn_train.tolerance_fields()}
    docs = {"dust_nn": dust_nn_train.calibration_docs()}
    stage_notes = {
        "dust": "the dust DOTS' gate cascade constants (fitted by optimizers)",
        "stroke": "the thread / scratch constants (fitted by optimizers)",
        "dust_nn": "a trained model that picks the dust dots from every stage-1 "
                   "candidate, stacked on the gate cascade (it sees the cascade's "
                   "verdict; a preset selects it: DOT_NN_MODEL)",
    }

    def fittable(self, kind):
        if kind in self.trainers:
            return {}            # a trained model: no constants to fit
        return reg.fittable(kind)

    @property
    def calib_dir(self):
        return CALIB_DIR

    def worst_key(self, kind):
        return _worst_key(kind)

    def headline(self, kind, agg):
        return _headline(kind, agg)

    def discover_rolls(self, roll_ids=None):
        return discover_rolls(roll_ids)

    def proc_workers(self, n):
        # Detection is full-res + memory-heavy; keep the per-frame fan-out modest
        # (the gate OOMs at cpu_count workers). Override via RETOUCH_CALIB_WORKERS.
        w = int(os.environ.get("RETOUCH_CALIB_WORKERS", "3"))
        return max(1, min(w, n))

    def map_frames(self, fn, items, workers, on_done=None):
        if workers <= 1:
            out = []
            for it in items:
                out.append(fn(it))
                if on_done:
                    on_done()
            return out
        out = [None] * len(items)
        with ThreadPoolExecutor(max_workers=workers,
                                thread_name_prefix="retouch-frame") as ex:
            futs = {ex.submit(fn, it): i for i, it in enumerate(items)}
            for fut in as_completed(futs):
                out[futs[fut]] = fut.result()
                if on_done:
                    on_done()
        return out

    def review(self, session_dir, roll_id=None):
        return review_session(session_dir, roll_id)

    # the manager's "Ground truth" tab: every dust GT roll in fixtures/rolls/,
    # opened in the debug UI on a session (read-only: Save as new keeps edits)
    def gt_rolls(self):
        out = []
        for roll in retouch_gt.gt_rolls(ROLLS_DIR):
            sessions = []
            for d in retouch_gt.roll_sessions(roll):
                rev = retouch_gt.STORE.session_reviewed(d)
                sessions.append({
                    "name": d.name, "dir": str(d),
                    "reviewed": ", ".join(sorted(rev)) if rev is not None else "legacy",
                    "frames": len(list(d.glob(f"*{retouch_gt.DBG}")))})
            images = {p.stem for g in retouch_gt.SPEC.image_globs for p in roll.glob(g)}
            out.append({"id": roll.name, "dir": str(roll), "gt": "dust",
                        "frames": len(images), "sessions": sessions,
                        "summary": "\n".join(retouch_gt.roll_check_lines(roll))})
        return out

    def gt_edit_argv(self, session_dir):
        return [str(TESTS_DIR.parent / "debug_ui.py"), str(session_dir)]

    def gt_signature(self):
        # A save adds a session folder (the roll folder's mtime moves) or a roll
        # folder (the rolls folder's). Directory mtimes only — no file reads.
        root = ROLLS_DIR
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
        return retouch_gt.session_text(session_dir)


ADAPTER = RetouchAdapter()

# Back-compat / self-test entry points (mirror auto_negadoctor's run_calibration).
optimize = runner.optimize
principal_components = runner.principal_components


def build_spec(kind, fit_params):
    return runner.build_spec(reg, kind, fit_params)


def run_session(config):
    return runner.run_session(ADAPTER, config)


if __name__ == "__main__":
    sys.exit(runner.run_main(ADAPTER))
