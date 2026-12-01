"""What each ground-truth roll gives the calibration — a fast check after adding one.

    uv run python auto_negadoctor/tests/check_gt_rolls.py [roll_id ...]

Per roll (fixtures/rolls/ and fixtures/film_base_rolls/): frames with a local
TIFF, frames with EXIF (the exposure compensation needs it), the annotation
session folders, and the three kinds of ground truth the calibrations read:
  * crop  — frames with a hand-drawn crop (`crop_correction`), or approved as
            shown: crop / crop_nn;
  * look  — frames with wb / print edits, or approved as shown: inversion /
            inversion_nn_direct (each needs its `*_debug_nega.json` beside the
            annotations — the settings the edits were made on / shown);
  * film base — your override, else the base the look session was tuned on (or
            a saved session approving the base shown): film_base / film_base_nn.
"Approved as shown" = an untouched frame in a session saved with
gt_session.json (Ground truth -> "Save as ground-truth roll…") that declares
that kind reviewed; the sessions line lists what each one reviewed.
Frames that have a TIFF but no crop / look ground truth are listed: the
calibrations simply skip them. Reads only the JSON / text files (seconds).
See auto_negadoctor/docs/adding_a_gt_roll.md."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import run_quality_tests as rqt  # noqa: E402


def _short(stems, limit=12):
    stems = sorted(stems)
    more = len(stems) - limit
    return ", ".join(stems[:limit]) + (f" … (+{more})" if more > 0 else "")


def check_roll(roll, film_base_only):
    """Print one roll's summary; return its problem lines."""
    problems = []
    stems = {Path(p).stem for p in roll["images"]}
    fixtures = roll["fixtures"]
    sessions = []
    for d in sorted({f.parent for f in fixtures}):
        rev = rqt.gt_session_reviewed(d)
        name = d.relative_to(roll["dir"]).as_posix()
        sessions.append(name + (f" [reviewed: {', '.join(sorted(rev))}]"
                                if rev is not None else ""))
    crop_detail = rqt._gt_crops_detail(fixtures)
    crops = {s: v["rect"] for s, v in crop_detail.items()}
    looks = rqt._load_ground_truth(fixtures)
    base = rqt._load_gt_film_base(fixtures)
    no_debug = sorted(f.name.replace("_annotations.json", "") for f in fixtures
                      if not (f.parent / f.name.replace("_annotations.json",
                                                         "_debug_nega.json")).is_file())
    exif = set(roll["exif"])

    where = "film_base_rolls (film base only)" if film_base_only else "rolls"
    print(f"\nROLL {roll['id']}   [{where}]")
    print(f"  frames with TIFF : {len(stems)}")
    print(f"  EXIF             : {len(stems & exif)}/{len(stems)}")
    print(f"  sessions         : {', '.join(sessions) or '(none)'}")
    if not film_base_only:
        n_ok = len(stems & {s for s, v in crop_detail.items() if v["source"] == "approved"})
        print(f"  crop ground truth: {len(stems & set(crops))}/{len(stems)} frames"
              + (f" ({n_ok} approved as shown)" if n_ok else ""))
        n_ok = len(stems & {s for s, g in looks.items() if g.get("approved")})
        print(f"  look ground truth: {len(stems & set(looks))}/{len(stems)} frames"
              + (f" ({n_ok} approved as shown)" if n_ok else ""))
    if base:
        print(f"  film base        : {base['source']} — {base['stem']} "
              f"(session {base['session']})")
    else:
        print("  film base        : NONE")

    if not stems:
        problems.append("no TIFFs in the roll folder — every calibration skips it")
    if stems - exif:
        problems.append(f"no EXIF line for: {_short(stems - exif)} "
                        "(copy exif_params.txt from the darktable temp folder)")
    if base is None:
        problems.append("no approved film base: it needs a session with wb / print "
                        "edits (and its *_debug_nega.json files), a saved session "
                        "that reviewed the film base, or a 'Set global film base' "
                        "override")
    if not film_base_only:
        if stems - set(crops):
            problems.append(f"no crop ground truth (not scored by crop / crop_nn): "
                            f"{_short(stems - set(crops))}")
        if stems - set(looks):
            problems.append(f"no look ground truth (not scored by the inversion "
                            f"kinds): {_short(stems - set(looks))}")
    orphan = (set(crops) | set(looks)) - stems
    if orphan:
        problems.append(f"annotated but no TIFF (skipped): {_short(orphan)}")
    if no_debug:
        problems.append(f"annotations without their *_debug_nega.json beside them: "
                        f"{_short(no_debug)}")
    for p in problems:
        print(f"  ! {p}")
    return problems


def main(argv):
    want = set(argv)
    rolls = ([(r, False) for r in rqt.discover_rolls()]
             + [(r, True) for r in rqt.discover_film_base_rolls()])
    if want:
        rolls = [(r, fb) for r, fb in rolls if r["id"] in want]
        missing = want - {r["id"] for r, _fb in rolls}
        for m in sorted(missing):
            print(f"roll {m!r}: not found (or no local TIFFs) under "
                  f"{rqt.ROLLS_DIR} / {rqt.FILM_BASE_ROLLS_DIR}")
    n_bad = sum(bool(check_roll(r, fb)) for r, fb in rolls)
    print(f"\n{len(rolls)} roll(s) checked, {n_bad} with notes (!)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
