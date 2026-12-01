"""add_gt_roll.py + the ground-truth loaders' UNTOUCHED = APPROVED rule + the
debug UI's Ground truth → "Save as ground-truth roll…" — fixture-free (temp
folders only; the real fixtures are never touched):
  - the roll id is guessed from the raws' folders (source_paths.txt)
  - TIFFs are HARD-LINKED into the roll folder; every frame's settings file and
    marking (an empty one when untouched) + gt_session.json COPIED into the
    session subfolder (the UI keeps rewriting its own); EXIF / source paths merged
  - untouched = approved: in a saved session, a frame without a crop / look edit
    gets its stored auto crop / auto look as ground truth, the session's base is
    the approved film base — for the kinds the session declares reviewed only
  - sessions: a later saved session's verdict replaces earlier ones (also a legacy
    hand crop); a legacy session (no gt_session.json) keeps the old meaning; the
    look is rendered from the settings of the session the look comes from
  - a second pass reuses the TIFFs; refused: an existing session folder, different
    TIFFs under the same names, no EXIF, no settings files, a bad name
  - only the film base reviewed -> film_base_rolls/
  - the debug UI command writes the same files (dialog patched) and reports
    check_gt_rolls' summary
Run: uv run python tests/test_add_gt_roll.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR.parent.parent))
sys.path.insert(0, str(TESTS_DIR.parent))
sys.path.insert(0, str(TESTS_DIR))

import add_gt_roll as agr  # noqa: E402
import run_quality_tests as rqt  # noqa: E402

FAILURES = []
W, H = 1000, 800


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(name)


def debug_json(stem, border=(40, 30, 50, 20), wb_low=(1.0, 1.0, 1.0), winner=False):
    return {"stem": stem, "width": W, "height": H, "border": list(border),
            "params": {"Dmin": [1.2, 0.7, 0.4], "wb_low": list(wb_low),
                       "wb_high": [1.0, 1.0, 1.0], "D_max": 2.0, "offset": 0.0,
                       "black": 0.01, "exposure": 1.0, "gamma": 4.0,
                       "soft_clip": 0.75},
            "exif": {"exposure_factor": 0.5},
            "film_base": {"is_global_winner": winner, "applied_dmin": [0.6, 0.35, 0.2],
                          "global_rect_on_winner": [10, 10, 20, 200]}}


def fake_session(d, stems=("DSC_0001", "DSC_0002", "DSC_0003"), roll="2603-1",
                 crop_edit=("DSC_0001",), look_edit=("DSC_0002",), exif=True,
                 debug=True, wb=(1.0, 1.0, 1.0)):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(stems):
        (d / f"{s}.tif").write_bytes(b"II*\0" + s.encode() * 50)
        if debug:
            (d / f"{s}_debug_nega.json").write_text(json.dumps(
                debug_json(s, wb_low=wb, winner=(i == 0))))
        ann = {"stem": s}
        if s in crop_edit:
            ann["crop_correction"] = {"corrected": [0.1, 0.1, 0.8, 0.8]}
        if s in look_edit:
            ann["wb_overrides"] = {"shadows": {"corrected": [1.1, 0.9, 0.8]}}
        if len(ann) > 1:
            (d / f"{s}_annotations.json").write_text(json.dumps(ann))
    if exif:
        (d / "exif_params.txt").write_text("".join(
            f"{s}|exposure=0.010000|aperture=8.000000|iso=100.000000\n" for s in stems))
    (d / "source_paths.txt").write_text("".join(
        f"{s}|D:\\Photo\\Film\\2026\\{roll}\\auto-scan-setup/{s}.nef\n" for s in stems))
    return d


def raises(fn):
    try:
        fn()
    except ValueError as e:
        return str(e)
    return None


def fixtures(roll):
    return sorted(Path(roll).rglob("*_annotations.json"))


def quiet(_m):
    pass


AUTO_RECT = [40 / W, 30 / H, (W - 40 - 50) / W, (H - 30 - 20) / H]


def test_save(tmp):
    print("save a session as a ground-truth roll:")
    src = fake_session(Path(tmp) / "dt_session")
    rolls = Path(tmp) / "rolls"
    check("roll id guessed from the raws' folder", agr.guess_roll_id(src) == "2603-1",
          agr.guess_roll_id(src))
    out = agr.save_gt_roll(src, "2603-1", "gt_a", rolls_dir=rolls, log=quiet)
    roll = rolls / "2603-1"
    sess = roll / "gt_a"
    check("every TIFF hard-linked (one copy on disk)",
          out["tifs_linked"] == 3
          and all(os.path.samefile(src / f"DSC_000{i}.tif", roll / f"DSC_000{i}.tif")
                  for i in (1, 2, 3)), out)
    man = json.loads((sess / agr.MANIFEST).read_text())
    check("gt_session.json: all three kinds reviewed by default",
          man["reviewed"] == ["crop", "film_base", "look"], man)
    check("every frame's settings + marking copied (an empty one when untouched)",
          all((sess / f"DSC_000{i}{s}").is_file() for i in (1, 2, 3)
              for s in (agr.ANN, agr.DBG))
          and json.loads((sess / "DSC_0003_annotations.json").read_text())
          == {"stem": "DSC_0003"}
          and not os.path.samefile(src / "DSC_0001_annotations.json",
                                   sess / "DSC_0001_annotations.json"))
    check("EXIF + source paths written",
          len((roll / "exif_params.txt").read_text().splitlines()) == 3
          and (roll / "source_paths.txt").is_file())
    (src / "DSC_0001_annotations.json").write_text("{}")
    check("a later edit in the session doesn't leak into the fixture",
          json.loads((sess / "DSC_0001_annotations.json").read_text())
          .get("crop_correction") is not None)

    print("untouched = approved (loaders):")
    fx = fixtures(roll)
    det = rqt._gt_crops_detail(fx)
    check("hand crop kept, untouched frames get the auto crop AS SHOWN",
          det["DSC_0001"]["source"] == "hand"
          and det["DSC_0001"]["rect"] == [0.1, 0.1, 0.8, 0.8]
          and det["DSC_0002"]["source"] == "approved"
          and all(abs(a - b) < 1e-9 for a, b in zip(det["DSC_0002"]["rect"], AUTO_RECT)),
          {s: v["source"] for s, v in det.items()})
    look = rqt._load_ground_truth(fx)
    check("edited look kept, untouched looks approved",
          look["DSC_0002"].get("wb_low") == [1.1, 0.9, 0.8]
          and look["DSC_0001"] == {"session": "gt_a", "approved": True}
          and look["DSC_0003"].get("approved"), look)
    base = rqt._load_gt_base(fx)
    gtp = rqt.gt_params_for_frame({"params": {}}, look["DSC_0001"], base["DSC_0001"])
    check("an approved look renders the stored settings unchanged",
          gtp == debug_json("DSC_0001")["params"])
    fb = rqt._load_gt_film_base(fx)
    check("the film base shown is the approved base",
          fb and fb["source"] == "approved_auto" and fb["stem"] == "DSC_0001", fb)
    check("the saved session changes the datasets' cache keys",
          rqt.gt_manifest_digest(fx) != "")

    print("second pass: crops only reviewed:")
    src2 = fake_session(Path(tmp) / "dt_pass2", crop_edit=(), look_edit=(),
                        wb=(0.5, 0.5, 0.5))
    out2 = agr.save_gt_roll(src2, "2603-1", "gt_b", reviewed=["crop"],
                            rolls_dir=rolls, log=quiet)
    check("TIFFs reused, new session folder", out2["tifs_present"] == 3
          and out2["tifs_linked"] == 0 and (roll / "gt_b").is_dir(), out2)
    fx = fixtures(roll)
    det = rqt._gt_crops_detail(fx)
    check("the later crop review replaces the earlier hand crop",
          det["DSC_0001"]["source"] == "approved" and det["DSC_0001"]["session"] == "gt_b")
    look = rqt._load_ground_truth(fx)
    check("…but approves no look: the look still comes from gt_a",
          look["DSC_0002"].get("wb_low") == [1.1, 0.9, 0.8]
          and all(g["session"] == "gt_a" for g in look.values()), look)
    base = rqt._load_gt_base(fx)
    check("the look renders from gt_a's settings, not the later crops pass",
          base["DSC_0001"]["wb_low"] == [1.0, 1.0, 1.0], base["DSC_0001"]["wb_low"])
    check("film base still from gt_a (gt_b didn't review it)",
          rqt._load_gt_film_base(fx)["session"] == "gt_a")

    print("refusals:")
    check("existing session folder",
          "exists already" in (raises(lambda: agr.save_gt_roll(
              src, "2603-1", "gt_a", rolls_dir=rolls)) or ""))
    other = fake_session(Path(tmp) / "dt_other", stems=("DSC_0001",))
    (other / "DSC_0001.tif").write_bytes(b"different size")
    check("different TIFFs under the same names",
          "DIFFERENT TIFFs" in (raises(lambda: agr.save_gt_roll(
              other, "2603-1", "gt_c", rolls_dir=rolls)) or ""))
    noexif = fake_session(Path(tmp) / "dt_noexif", exif=False)
    check("no EXIF", "exif_params" in (raises(lambda: agr.save_gt_roll(
        noexif, "x-1", "gt", rolls_dir=rolls)) or ""))
    nodbg = fake_session(Path(tmp) / "dt_nodbg", debug=False)
    check("no settings files", "debug_nega" in (raises(lambda: agr.save_gt_roll(
        nodbg, "x-2", "gt", rolls_dir=rolls)) or ""))
    check("bad name", "letters, digits" in (raises(lambda: agr.save_gt_roll(
        src, "a b", "gt", rolls_dir=rolls)) or ""))
    check("bad reviewed kind", "reviewed must be" in (raises(lambda: agr.save_gt_roll(
        src, "x-3", "gt", reviewed=["vignette"], rolls_dir=rolls)) or ""))
    check("nothing half-written by a refusal",
          not any((rolls / r).exists() for r in ("x-1", "x-2", "x-3"))
          and not (roll / "gt_c").exists())

    print("an all-untouched session approves everything:")
    clean = fake_session(Path(tmp) / "dt_clean", crop_edit=(), look_edit=(), roll="2605-1")
    agr.save_gt_roll(clean, "2605-1", "gt", rolls_dir=rolls, log=quiet)
    fx = fixtures(rolls / "2605-1")
    check("3/3 crops + 3/3 looks approved, base approved",
          len(rqt._load_gt_crops(fx)) == 3
          and all(g.get("approved") for g in rqt._load_ground_truth(fx).values())
          and len(rqt._load_ground_truth(fx)) == 3
          and rqt._load_gt_film_base(fx)["source"] == "approved_auto")


def test_legacy_then_saved(tmp):
    print("legacy sessions keep their meaning; a later saved review wins:")
    roll = Path(tmp) / "legacy" / "2401-1"
    leg = roll / "correct-crops"
    leg.mkdir(parents=True)
    for s in ("DSC_0001", "DSC_0002"):
        (leg / f"{s}_debug_nega.json").write_text(json.dumps(debug_json(s)))
    (leg / "DSC_0001_annotations.json").write_text(json.dumps(
        {"stem": "DSC_0001", "crop_correction": {"corrected": [0.2, 0.2, 0.6, 0.6]}}))
    (leg / "DSC_0002_annotations.json").write_text(json.dumps({"stem": "DSC_0002"}))
    fx = fixtures(roll)
    check("legacy: only the hand crop counts, nothing approved",
          rqt._load_gt_crops(fx) == {"DSC_0001": [0.2, 0.2, 0.6, 0.6]}
          and rqt._load_ground_truth(fx) == {} and rqt._load_gt_film_base(fx) is None
          and rqt.gt_manifest_digest(fx) == "")
    new = roll / "gt_2026-12-05_2100"
    new.mkdir()
    for s in ("DSC_0001", "DSC_0002"):
        (new / f"{s}_debug_nega.json").write_text(json.dumps(debug_json(s)))
        (new / f"{s}_annotations.json").write_text(json.dumps({"stem": s}))
    (new / "gt_session.json").write_text(json.dumps({"reviewed": ["crop"]}))
    det = rqt._gt_crops_detail(fixtures(roll))
    check("the later saved crop review approves both frames as shown",
          {s: v["source"] for s, v in det.items()} == {"DSC_0001": "approved",
                                                       "DSC_0002": "approved"})


def test_film_base_only(tmp):
    print("only the film base reviewed -> film_base_rolls/:")
    src = fake_session(Path(tmp) / "dt_fb", roll="2402-1")
    o_r, o_f = agr.ROLLS_DIR, agr.FILM_BASE_ROLLS_DIR
    agr.ROLLS_DIR, agr.FILM_BASE_ROLLS_DIR = Path(tmp) / "R", Path(tmp) / "FB"
    try:
        res = agr.save_gt_roll(src, "2402-1", "s", reviewed=["film_base"], log=quiet)
        check("written under film_base_rolls", (Path(tmp) / "FB" / "2402-1" / "s").is_dir()
              and not (Path(tmp) / "R").exists() and res["reviewed"] == ["film_base"])
        fx = fixtures(Path(tmp) / "FB" / "2402-1")
        check("approves the base but no crop / look",
              rqt._load_gt_film_base(fx)["source"] == "approved_auto"
              and rqt._load_gt_crops(fx) == {"DSC_0001": [0.1, 0.1, 0.8, 0.8]}
              and set(rqt._load_ground_truth(fx)) == {"DSC_0002"})
    finally:
        agr.ROLLS_DIR, agr.FILM_BASE_ROLLS_DIR = o_r, o_f


def test_debug_ui_command(tmp):
    print("debug UI: Ground truth -> Save as ground-truth roll…:")
    import auto_negadoctor as an
    from test_bw import _make_roll, ORANGE_TINT
    from PySide6 import QtWidgets
    sess = Path(tmp) / "ui_session"
    sess.mkdir()
    paths = _make_roll(str(sess), ORANGE_TINT, n=3, w=240, h=180)
    (sess / "exif_params.txt").write_text("".join(
        f"{Path(p).stem}|exposure=0.010000|aperture=8.000000|iso=100.000000\n"
        for p in paths))
    (sess / "source_paths.txt").write_text("".join(
        f"{Path(p).stem}|E:\\scans\\2604-05-2\\setup/{Path(p).stem}.nef\n" for p in paths))
    cfg = an.DEFAULT_TUNING._replace(FILM_BASE_NN_MODEL="", CROP_NN_MODEL="",
                                     INVERSION_NN_MODEL="")
    frames, roll = an.process_roll(paths, an.parse_exif_params(
        str(sess / "exif_params.txt")), cfg=cfg)
    an.write_debug_sessions(frames, roll, str(sess))
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    import debug_ui
    ui = debug_ui.NegadoctorDebugUI(str(sess))
    stem = ui.images[0]["stem"]
    ui.annotations[stem]["crop_correction"] = [10, 10, 200, 150]
    ui._auto_save(stem)
    rolls, fbr = Path(tmp) / "UR", Path(tmp) / "UFB"
    saved = (agr.ROLLS_DIR, agr.FILM_BASE_ROLLS_DIR, rqt.ROLLS_DIR)
    agr.ROLLS_DIR, agr.FILM_BASE_ROLLS_DIR, rqt.ROLLS_DIR = rolls, fbr, rolls
    shown, errors, asked = [], [], []
    o_i, o_c = QtWidgets.QMessageBox.information, QtWidgets.QMessageBox.critical
    QtWidgets.QMessageBox.information = staticmethod(lambda *a, **k: shown.append(a[2]))
    QtWidgets.QMessageBox.critical = staticmethod(lambda *a, **k: errors.append(a[2]))
    ui._gt_roll_dialog = lambda guess: (asked.append(guess)
                                        or (guess, "gt_ui", ["film_base", "crop", "look"]))
    try:
        ui._save_as_gt_roll()
    finally:
        agr.ROLLS_DIR, agr.FILM_BASE_ROLLS_DIR, rqt.ROLLS_DIR = saved
        QtWidgets.QMessageBox.information, QtWidgets.QMessageBox.critical = o_i, o_c
        ui.root.close()
    check("dialog offered the guessed roll id", asked == ["2604-05-2"], asked)
    check("no error box", not errors, errors)
    r = rolls / "2604-05-2"
    check("TIFFs + EXIF + every frame's files + gt_session.json saved",
          len(list(r.glob("*.tif"))) == 3 and (r / "exif_params.txt").is_file()
          and len(list((r / "gt_ui").glob("*_annotations.json"))) == 3
          and len(list((r / "gt_ui").glob("*_debug_nega.json"))) == 3
          and (r / "gt_ui" / "gt_session.json").is_file())
    report = shown[0] if shown else ""
    check("report: 3/3 crops (2 approved as shown), 3/3 looks approved, a base",
          "crop ground truth: 3/3 frames (2 approved as shown)" in report
          and "look ground truth: 3/3 frames (3 approved as shown)" in report
          and "film base        : approved_auto" in report, report[-400:])


def main():
    sys.stdout.reconfigure(errors="replace")
    with tempfile.TemporaryDirectory() as tmp:
        test_save(tmp)
        test_legacy_then_saved(tmp)
        test_film_base_only(tmp)
        test_debug_ui_command(tmp)
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        sys.exit(1)
    print("ALL ADD-GT-ROLL TESTS PASSED")


if __name__ == "__main__":
    main()
