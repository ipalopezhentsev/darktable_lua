"""What each ground-truth roll gives the calibration — a fast check after adding one.

    uv run python auto_negadoctor/tests/check_gt_rolls.py [roll_id ...]

Per roll (fixtures/rolls/): frames with a local TIFF, frames with EXIF (the
exposure compensation needs it), the annotation session folders (+ what each
saved one reviewed), what the roll is ground truth FOR (run_quality_tests.
roll_gt_kinds) and so which calibrations use it, and per kind:
  * crop  — frames with a hand-drawn crop (`crop_correction`), or approved as
            shown: crop / crop_nn;
  * look  — frames with wb / print edits, or approved as shown: inversion /
            inversion_nn_direct (each needs its `*_debug_nega.json` beside the
            annotations — the settings the edits were made on / shown);
  * film base — your override, else the base the look session was tuned on (or
            a saved session approving the base shown): film_base / film_base_nn;
  * orientation — the turn that shows each frame upright (what the screen
            showed: your marking, else darktable's turn at that session, else
            the orientation model's suggestion): orientation_nn.
The vignette check uses every roll (it needs no ground truth).
"Approved as shown" = an untouched frame in a session saved with
gt_session.json (Ground truth -> "Save as ground-truth roll…") that declares
that kind reviewed. Frames of a crop / look roll that lack that ground truth are
listed: the calibrations simply skip them. Reads only the JSON / text files
(seconds). See auto_negadoctor/docs/adding_a_gt_roll.md."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import run_quality_tests as rqt  # noqa: E402

# the calibration kinds that read each kind of ground truth (the analytical
# film_base / crop / inversion kinds and spec 07's inversion_nn are retired)
USED_BY = {"film_base": "film_base_nn", "crop": "crop_nn",
           "look": "inversion_nn_direct", "orientation": "orientation_nn"}
# the order the summary lists the kinds in
GT_ORDER = ("film_base", "crop", "look", "orientation")


def _short(stems, limit=12):
    stems = sorted(stems)
    more = len(stems) - limit
    return ", ".join(stems[:limit]) + (f" … (+{more})" if more > 0 else "")


def _missing_models(fixtures, looks):
    """{model ref: [stems]}: look ground-truth frames WITHOUT a record of what
    the screen showed (`shown`) whose session's direct-NN model can't be loaded
    any more, though their crop / film-base correction re-runs it in the debug
    UI — the picture they were approved with can't be rebuilt. A frame WITH the
    record needs no model (since 2026-12-09): calibration reads the record, and
    the debug UI moves such a session onto darktable's active preset, keeping
    the recorded picture."""
    import nn_direct as nd
    out, loads = {}, {}
    for f in map(Path, fixtures):
        stem = f.name.replace("_annotations.json", "")
        g = looks.get(stem)
        if not g or f.parent.name != g.get("session"):
            continue
        ref = ((rqt._debug_json(f) or {}).get("inversion_nn") or {}).get("model_ref")
        if not ref:
            continue
        try:
            ann = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if rqt.shown_record(ann):
            continue
        if not (ann.get("crop_correction")
                or (ann.get("patch_corrections") or {}).get("film_base")):
            continue
        if ref not in loads:
            try:
                nd.get_model(ref)
                loads[ref] = True
            except Exception:      # noqa: BLE001
                loads[ref] = False
        if not loads[ref]:
            out.setdefault(ref, []).append(stem)
    return out


def check_roll(roll):
    """Print one roll's summary; return its problem lines."""
    problems = []
    stems = {Path(p).stem for p in roll["images"]}
    fixtures = roll["fixtures"]
    kinds = roll.get("gt")
    if kinds is None:
        kinds = rqt.roll_gt_kinds(fixtures)
    sessions = []
    for d in sorted({f.parent for f in fixtures}):
        rev = rqt.gt_session_reviewed(d)
        name = d.relative_to(roll["dir"]).as_posix()
        sessions.append(name + (f" [reviewed: {', '.join(sorted(rev))}]"
                                if rev is not None else " [legacy]"))
    crop_detail = rqt._gt_crops_detail(fixtures)
    crops = {s: v["rect"] for s, v in crop_detail.items()}
    looks = rqt._load_ground_truth(fixtures)
    base = rqt._load_gt_film_base(fixtures)
    no_debug = sorted(f.name.replace("_annotations.json", "") for f in fixtures
                      if not (f.parent / f.name.replace("_annotations.json",
                                                         "_debug_nega.json")).is_file())
    exif = set(roll["exif"])
    order = [k for k in GT_ORDER if k in kinds]
    orient = rqt._load_gt_orientation(fixtures) if "orientation" in kinds else {}

    print(f"\nROLL {roll['id']}")
    print(f"  frames with TIFF : {len(stems)}"
          + ("" if stems else " (NO local TIFFs — repopulate them: "
             "fixtures/rolls/README.md)"))
    if stems:
        print(f"  EXIF             : {len(stems & exif)}/{len(stems)}")
    print(f"  sessions         : {', '.join(sessions) or '(none)'}")
    print(f"  ground truth for : {', '.join(order) or 'nothing (vignette check only)'}")
    print(f"  used by          : vignette"
          + "".join(f", {USED_BY[k]}" for k in order if USED_BY[k]))
    if stems and "crop" in kinds:
        n_ok = len(stems & {s for s, v in crop_detail.items() if v["source"] == "approved"})
        print(f"  crop ground truth: {len(stems & set(crops))}/{len(stems)} frames"
              + (f" ({n_ok} approved as shown)" if n_ok else ""))
    if stems and "look" in kinds:
        n_ok = len(stems & {s for s, g in looks.items() if g.get("approved")})
        n_rec = len(stems & {s for s, g in looks.items() if g.get("shown")})
        print(f"  look ground truth: {len(stems & set(looks))}/{len(stems)} frames"
              + (f" ({n_ok} approved as shown)" if n_ok else "")
              + (f"; {n_rec} with the record of what the screen showed"
                 if n_rec else ""))
    if stems and "orientation" in kinds:
        n_turn = sum(1 for s in stems if (orient.get(s) or {}).get("turn"))
        n_mark = sum(1 for s in stems if (orient.get(s) or {}).get("marked"))
        print(f"  orientation      : {len(stems & set(orient))}/{len(stems)} frames, "
              f"{n_turn} turned ({n_mark} marked by you)")
    if base:
        print(f"  film base        : {base['source']} — {base['stem']} "
              f"(session {base['session']})")
    else:
        print("  film base        : NONE")

    if not stems:
        problems.append("no TIFFs in the roll folder — every calibration skips it "
                        "(repopulate them: see fixtures/rolls/README.md)")
    if stems and (stems - exif):
        problems.append(f"no EXIF line for: {_short(stems - exif)} "
                        "(copy exif_params.txt from the darktable temp folder)")
    if base is None:
        problems.append("no approved film base: it needs a session with wb / print "
                        "edits (and its *_debug_nega.json files), a saved session "
                        "that reviewed the film base, or a 'Set global film base' "
                        "override")
    if stems and "crop" in kinds and stems - set(crops):
        problems.append(f"no crop ground truth (not scored by crop / crop_nn): "
                        f"{_short(stems - set(crops))}")
    if stems and "look" in kinds and stems - set(looks):
        problems.append(f"no look ground truth (not scored by the inversion "
                        f"kinds): {_short(stems - set(looks))}")
    if stems and "orientation" in kinds and stems - set(orient):
        problems.append(f"no orientation ground truth: {_short(stems - set(orient))}")
    orphan = (set(crops) | set(looks)) - stems
    if stems and orphan and ({"crop", "look"} & kinds):
        problems.append(f"annotated but no TIFF (skipped): {_short(orphan)}")
    if no_debug:
        problems.append(f"annotations without their *_debug_nega.json beside them: "
                        f"{_short(no_debug)}")
    # a film-scanner roll's look approved under an older scanner-banding fix than
    # today's: calibration decodes its frames with today's (specs/12)
    import banding_pattern
    old_band = sorted(s for s, b in rqt.gt_shown_banding(fixtures).items()
                      if s in stems and b["version"] != banding_pattern.VERSION)
    if old_band and "look" in kinds:
        problems.append(
            f"the look of {_short(old_band)} was approved with an older scanner-"
            "banding fix than today's (calibration decodes the frames with "
            "today's): open the session in the debug UI, Ground truth -> Update "
            "scanner banding fix, then Save as new")
    for ref, gone in sorted(_missing_models(fixtures, looks).items()):
        problems.append(
            f"inversion model {ref!r} can't be loaded, and the look of "
            f"{_short(gone)} was approved with it but has no record of what the "
            "screen showed (a corrected crop / film base re-runs the model): the "
            "debug UI can't show those frames as approved — restore "
            f"presets/stages/inversion/{ref}/ and re-save the session")
    for p in problems:
        print(f"  ! {p}")
    return problems


def main(argv):
    want = set(argv)
    rolls = rqt.discover_rolls(require_images=False)
    if want:
        rolls = [r for r in rolls if r["id"] in want]
        for m in sorted(want - {r["id"] for r in rolls}):
            print(f"roll {m!r}: not found under {rqt.ROLLS_DIR}")
    n_bad = sum(bool(check_roll(r)) for r in rolls)
    print(f"\n{len(rolls)} roll(s) checked, {n_bad} with notes (!)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
