"""convert_legacy_gt.py — fixture-free (temp folders):
  - a legacy roll (correct-crops + correct-inversion) converts into ONE saved
    session with the same ground truth: the later hand crop wins, look fields
    merged across sessions, the look renders from its session's settings, the
    approved film base kept — checked alone and next to the legacy folders
  - a kind is declared reviewed only where every frame has explicit ground truth
    (a frame without a crop -> crop not reviewed, so nothing new gets approved)
  - a film-base override is carried on its frame only
  - dry run writes nothing; write adds the session; a roll without legacy
    sessions has nothing to convert; ordering clashes are refused
Run: uv run python tests/test_convert_legacy_gt.py
"""
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(TESTS_DIR.parent.parent), str(TESTS_DIR.parent), str(TESTS_DIR)]

import convert_legacy_gt as clg  # noqa: E402
import run_quality_tests as rqt  # noqa: E402

FAILURES = []
NOW = datetime(2026, 12, 2)


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(name)


def dbg(stem, wb=1.0, winner=False):
    return {"stem": stem, "width": 1000, "height": 800, "border": [40, 30, 50, 20],
            "params": {"Dmin": [1.2, 0.7, 0.4], "wb_low": [wb, 1.0, 1.0],
                       "wb_high": [1.0, 1.0, 1.0], "D_max": 2.0, "offset": 0.0,
                       "black": 0.01, "exposure": 1.0, "gamma": 4.0,
                       "soft_clip": 0.75},
            "exif": {"exposure_factor": 0.5},
            "film_base": {"is_global_winner": winner, "applied_dmin": [0.6, 0.35, 0.2],
                          "global_rect_on_winner": [10, 10, 20, 200]}}


def write(d, stem, ann, debug=None):
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{stem}_annotations.json").write_text(json.dumps(dict({"stem": stem}, **ann)))
    if debug is not None:
        (d / f"{stem}_debug_nega.json").write_text(json.dumps(debug))


def crop(rect):
    return {"crop_correction": {"auto_border": [0.04, 0.04, 0.05, 0.03],
                                "corrected": rect}}


def legacy_roll(root, override=False, missing_crop=False):
    roll = root / "2501-1"
    cc, ci = roll / "correct-crops", roll / "correct-inversion"
    for i, s in enumerate(("DSC_0001", "DSC_0002", "DSC_0003")):
        if not (missing_crop and s == "DSC_0003"):
            write(cc, s, crop([0.1, 0.1, 0.8, 0.8]), dbg(s, wb=0.3))
    # inversion session: wb on every frame, print on one, a re-drawn crop on one
    write(ci, "DSC_0001", dict(crop([0.12, 0.1, 0.78, 0.8]),
                               wb_overrides={"shadows": {"applied": [1, 1, 1],
                                                         "corrected": [1.1, 0.9, 0.8]}}),
          dbg("DSC_0001", winner=True))
    write(ci, "DSC_0002", {"wb_overrides": {"highlights": {"corrected": [1.2, 1.0, 1.0]}},
                           "print_overrides": {"gamma": {"corrected": 4.4}}},
          dbg("DSC_0002"))
    a3 = {"wb_overrides": {"shadows": {"corrected": [1.0, 0.95, 0.9]}}}
    if override:
        a3.update(global_base={"winner_rgb": [0.7, 0.4, 0.25], "winner_factor": 0.5},
                  patch_corrections={"film_base": {"corrected": [0.02, 0.02, 0.01, 0.2]}})
    write(ci, "DSC_0003", a3, dbg("DSC_0003"))
    return roll


def fx(roll, names=None):
    return sorted(f for f in roll.rglob("*_annotations.json")
                  if names is None or f.parent.name in names)


def test_convert(tmp):
    print("a legacy roll converts with the same ground truth:")
    roll = legacy_roll(Path(tmp) / "a")
    want = clg.fingerprint(fx(roll))
    r = clg.convert(roll, write=False, now=NOW, log=lambda m: None)
    check("dry run: ok, nothing written",
          r["status"].startswith("ok") and not (roll / r["session"]).exists(), r)
    r = clg.convert(roll, write=True, now=NOW, log=lambda m: None)
    sess = roll / r["session"]
    check("session gt_0_converted_<date>, all three reviewed",
          sess.name == "gt_0_converted_2026-12-02"
          and json.loads((sess / "gt_session.json").read_text())["reviewed"]
          == ["crop", "film_base", "look"], r["reviewed"])
    alone = clg.fingerprint(fx(roll, {sess.name}))
    check("the converted session ALONE gives the same ground truth", alone == want,
          clg._diff(want, alone))
    check("the later (inversion-session) hand crop won",
          alone["crops"]["DSC_0001"] == [0.12, 0.1, 0.78, 0.8])
    check("look fields merged; settings from the look's session",
          alone["look"]["DSC_0002"] == {"wb_high": [1.2, 1.0, 1.0], "gamma": 4.4}
          and json.loads((sess / "DSC_0002_debug_nega.json").read_text())
          ["params"]["wb_low"] == [1.0, 1.0, 1.0])
    check("approved film base kept", alone["film_base"]["source"] == "approved_auto"
          and alone["film_base"]["stem"] == "DSC_0001")
    check("nothing to convert any more (legacy + saved: still identical)",
          clg.fingerprint(fx(roll)) == want)


def test_partial_and_override(tmp):
    print("partial coverage and an override:")
    roll = legacy_roll(Path(tmp) / "b", override=True, missing_crop=True)
    want = clg.fingerprint(fx(roll))
    r = clg.convert(roll, write=True, now=NOW, log=lambda m: None)
    sess = roll / r["session"]
    check("a frame without a hand crop -> crop NOT declared reviewed",
          r["reviewed"] == ["film_base", "look"], r["reviewed"])
    alone = clg.fingerprint(fx(roll, {sess.name}))
    check("same ground truth (DSC_0003 still has no crop GT)",
          alone == want and "DSC_0003" not in alone["crops"], clg._diff(want, alone))
    anns = {f.name: json.loads(f.read_text()) for f in sess.glob("*_annotations.json")}
    check("the override sits on its frame only",
          [n for n, a in anns.items() if a.get("global_base")]
          == ["DSC_0003_annotations.json"]
          and alone["film_base"]["source"] == "override")


def test_refusals(tmp):
    print("nothing to convert / ordering:")
    roll = Path(tmp) / "c" / "2502-1"
    write(roll / "gt_2026-11-30_2000", "DSC_0001", {}, dbg("DSC_0001"))
    (roll / "gt_2026-11-30_2000" / "gt_session.json").write_text(
        json.dumps({"reviewed": ["crop"]}))
    check("a roll with only saved sessions: nothing to convert",
          clg.convert(roll, now=NOW)["status"] == "nothing to convert")
    write(roll / "correct-crops", "DSC_0001", crop([0.1, 0.1, 0.8, 0.8]),
          dbg("DSC_0001"))
    r = clg.convert(roll, now=NOW)
    check("legacy + a later dated review: converts between them (the review "
          "still wins)", r["status"].startswith("ok"), r)
    early = Path(tmp) / "c" / "2503-1"
    write(early / "early_review", "DSC_0001", {}, dbg("DSC_0001"))
    (early / "early_review" / "gt_session.json").write_text(
        json.dumps({"reviewed": ["crop"]}))
    write(early / "correct-crops", "DSC_0001", crop([0.1, 0.1, 0.8, 0.8]),
          dbg("DSC_0001"))
    try:
        clg.convert(early, now=NOW)
        refused = False
    except clg.ConvertError as ex:
        refused = "sorts before" in str(ex)
    check("a saved session that would sort before the converted one is refused",
          refused)


def main():
    sys.stdout.reconfigure(errors="replace")
    with tempfile.TemporaryDirectory() as tmp:
        test_convert(tmp)
        test_partial_and_override(tmp)
        test_refusals(tmp)
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        sys.exit(1)
    print("ALL CONVERT-LEGACY-GT TESTS PASSED")


if __name__ == "__main__":
    main()
