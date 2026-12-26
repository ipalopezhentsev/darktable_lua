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
  - only the film base reviewed: the roll still goes to fixtures/rolls/, and only
    the film-base calibrations use it
  - the calibration manager's Ground truth tab lists the rolls and opens the
    debug UI on a roll's newest session (refreshing when it closes)
  - the debug UI command writes the same files (dialog patched) and reports
    check_gt_rolls' summary
  - a saved session re-opened in the debug UI: Ground truth → "Save as new
    ground-truth session…" writes what the window shows (edits + a preset
    switch's re-baked settings) as a new session of the roll, puts the opened
    one back byte for byte, and the window then edits the new one
  - a saved session of a film-scanner roll with an older scanner-banding fix:
    Ground truth → Update scanner banding fix re-runs its own preset (today's
    fix), the approved picture kept; refused on a camera roll or without the
    scanner files; the loaders' session_banding (the fix shown, your strength)
Run: uv run python tests/test_add_gt_roll.py
"""
import json
import os
import shutil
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


def _check_real_tiffs(tmp, rolls):
    """Real float TIFFs: a MIRRORED re-export keeps the size and must still be
    refused (roll 2410-1, 2026-12-07); a pixel-identical one with other bytes
    (metadata) is the same picture and passes."""
    import cv2
    import numpy as np
    rng = np.random.default_rng(1)
    img = rng.random((60, 90, 3), dtype=np.float32)
    first = fake_session(tmp / "dt_real_a", stems=("DSC_0001",), roll="2607-1")
    cv2.imwrite(str(first / "DSC_0001.tif"), img)
    agr.save_gt_roll(first, "2607-1", "gt_a", rolls_dir=rolls, log=quiet)
    mirrored = fake_session(tmp / "dt_real_b", stems=("DSC_0001",), roll="2607-1")
    cv2.imwrite(str(mirrored / "DSC_0001.tif"), np.ascontiguousarray(img[:, ::-1]))
    check("a mirrored re-export (same size) is refused",
          (mirrored / "DSC_0001.tif").stat().st_size
          == (rolls / "2607-1" / "DSC_0001.tif").stat().st_size
          and "DIFFERENT TIFFs" in (raises(lambda: agr.save_gt_roll(
              mirrored, "2607-1", "gt_b", rolls_dir=rolls)) or ""))
    same = fake_session(tmp / "dt_real_c", stems=("DSC_0001",), roll="2607-1")
    cv2.imwrite(str(same / "DSC_0001.tif"), img,
                [cv2.IMWRITE_TIFF_COMPRESSION, 5])        # other bytes, same pixels
    msg = raises(lambda: agr.save_gt_roll(same, "2607-1", "gt_c", rolls_dir=rolls,
                                          log=quiet))
    check("a pixel-identical re-export with other bytes is accepted",
          msg is None and (rolls / "2607-1" / "gt_c").is_dir(), msg)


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
    same_size = fake_session(Path(tmp) / "dt_same_size", stems=("DSC_0001",))
    old = (roll / "DSC_0001.tif").read_bytes()
    (same_size / "DSC_0001.tif").write_bytes(old[:-1] + bytes([old[-1] ^ 1]))
    check("same-size TIFF with other bytes (not decodable) refused",
          "DIFFERENT TIFFs" in (raises(lambda: agr.save_gt_roll(
              same_size, "2603-1", "gt_c", rolls_dir=rolls)) or ""))
    _check_real_tiffs(Path(tmp), rolls)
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


def test_manager_gt_tab(tmp):
    print("calibration manager: Ground truth tab -> the debug UI on a roll:")
    from PySide6 import QtWidgets
    from common.calibration import calib_ui
    import run_calibration as rcal
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    o_dir = rqt.ROLLS_DIR
    rqt.ROLLS_DIR = Path(tmp) / "rolls"          # test_save's rolls: 2603-1, 2605-1
    # a roll whose TIFFs are missing (gitignored, e.g. deleted) — still listed
    no_tifs_dir = Path(tmp) / "rolls" / "2608-1"
    shutil.copytree(Path(tmp) / "rolls" / "2603-1", no_tifs_dir)
    for tif in no_tifs_dir.glob("*.tif"):
        tif.unlink()
    launched = []

    class FakeProc:
        def __init__(self, argv, **kw):
            launched.append(argv)
            self.code = None

        def poll(self):
            return self.code

    o_popen = calib_ui.subprocess.Popen
    calib_ui.subprocess.Popen = FakeProc
    ui = calib_ui.CalibManagerUI(rcal.NegaAdapter(), rcal.__file__,
                                 rcal.CALIB_DIR / "configs")
    try:
        tabs = [ui.nb.tabText(i) for i in range(ui.nb.count())]
        check("a Ground truth tab", "Ground truth" in tabs, tabs)
        roll_dir = str(Path(tmp) / "rolls" / "2603-1")
        check("it lists the rolls", ui.gt_tree.exists(roll_dir)
              and ui.gt_tree.exists(str(Path(tmp) / "rolls" / "2605-1")))
        ui.gt_tree.select(roll_dir)
        ui._show_gt_roll()
        sessions = [ui.gt_session_cb.itemData(i) for i in range(ui.gt_session_cb.count())]
        check("the roll's sessions, newest preselected",
              [Path(s).name for s in sessions] == ["gt_a", "gt_b"]
              and Path(ui.gt_session_cb.currentData()).name == "gt_b", sessions)
        check("its check summary shown",
              "ROLL 2603-1" in ui.gt_detail.toPlainText()
              and "ground truth for" in ui.gt_detail.toPlainText())
        text = ui.gt_detail.toPlainText()
        check("the picked session described above it (saved / reviewed / preset)",
              text.startswith("Session gt_b") and "reviewed:" in text
              and "preset:" in text and "newest:" in text, text[:300])
        ui.gt_session_cb.setCurrentIndex(0)
        text = ui.gt_detail.toPlainText()
        check("picking another session describes THAT one",
              text.startswith("Session gt_a") and "ROLL 2603-1" in text, text[:300])
        ui.gt_session_cb.setCurrentIndex(1)

        print("  a session saved meanwhile shows up by itself:")
        shutil.copytree(Path(roll_dir) / "gt_b", Path(roll_dir) / "gt_c")
        ui.nb.setCurrentWidget(ui._gt_tab)
        ui._gt_polled = 0.0
        ui._poll_gt_folders()
        sessions = [Path(ui.gt_session_cb.itemData(i)).name
                    for i in range(ui.gt_session_cb.count())]
        check("the new session is listed, the picked one kept",
              sessions == ["gt_a", "gt_b", "gt_c"]
              and Path(ui.gt_session_cb.currentData()).name == "gt_b", sessions)
        shutil.rmtree(Path(roll_dir) / "gt_c")
        ui._gt_polled = 0.0
        ui._poll_gt_folders()
        check("and goes again when deleted", ui.gt_session_cb.count() == 2)
        ui._gt_polled = 0.0
        sig = ui._gt_sig
        ui._poll_gt_folders()
        check("no change -> no re-list", ui._gt_sig == sig)
        ui._open_gt()
        check("Open in debug UI launches the debug UI on that session",
              len(launched) == 1 and launched[0][1] == "-u"
              and Path(launched[0][2]).name == "debug_ui.py"
              and Path(launched[0][3]) == Path(roll_dir) / "gt_b", launched)
        ui._gt_editors[0][0].code = 0             # the debug UI closed
        ui._poll_gt_editors()
        check("closing it refreshes the tab (roll still selected)",
              not ui._gt_editors and ui.gt_tree.selected_iid() == roll_dir)
        print("  a roll without local TIFFs is still listed, and says why:")
        nt = str(no_tifs_dir)
        check("listed with 'no TIFFs' in the frames column",
              ui.gt_tree.exists(nt)
              and ui.gt_tree._items[nt].text(2) == "no TIFFs",
              ui.gt_tree._items.get(nt).text(2) if ui.gt_tree.exists(nt) else "")
        ui.gt_tree.select(nt)
        ui._show_gt_roll()
        text = ui.gt_detail.toPlainText()
        check("its summary says the TIFFs are missing (repopulate)",
              "NO local TIFFs" in text and "fixtures/rolls/README.md" in text,
              text[:300])
        check("Open in debug UI is disabled until the TIFFs are back",
              not ui.gt_open_btn.isEnabled())
        ui.gt_tree.select(roll_dir)
        ui._show_gt_roll()
        check("a roll with TIFFs can still be opened", ui.gt_open_btn.isEnabled())
    finally:
        calib_ui.subprocess.Popen = o_popen
        rqt.ROLLS_DIR = o_dir
        ui.close()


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
    print("only the film base reviewed: fixtures/rolls/, film-base calibrations only:")
    src = fake_session(Path(tmp) / "dt_fb", roll="2402-1")
    o_r = agr.ROLLS_DIR
    agr.ROLLS_DIR = Path(tmp) / "R"
    try:
        res = agr.save_gt_roll(src, "2402-1", "s", reviewed=["film_base"], log=quiet)
        fx = fixtures(Path(tmp) / "R" / "2402-1")
        check("written under rolls/, reviewed = film base",
              (Path(tmp) / "R" / "2402-1" / "s").is_dir()
              and res["reviewed"] == ["film_base"])
        check("ground truth for: the film base only (its edits elsewhere don't count)",
              rqt.roll_gt_kinds(fx) == {"film_base"}, rqt.roll_gt_kinds(fx))
        check("the base is approved as shown",
              rqt._load_gt_film_base(fx)["source"] == "approved_auto")
    finally:
        agr.ROLLS_DIR = o_r


def _write_orientation_state(d, lines):
    (Path(d) / agr.ORIENT_STATE).write_text(
        "".join(f"{s}|base={b}|now={n}\n" for s, b, n in lines), encoding="utf-8")


def test_orientation_files(tmp):
    """2026-12-09, the user: mark each frame's orientation while reviewing, so a
    model can learn it later. "orientation" is a reviewable kind (not ticked by
    default); the session keeps darktable's orientation at export (the turns are
    relative to the exported TIFF)."""
    from common import orientation as ori
    import check_gt_rolls
    import contextlib
    import io
    print("orientation ground truth (files):")
    src = fake_session(Path(tmp) / "dt_orient", roll="2609-1")
    # DSC_0001 as exported; darktable showed DSC_0002 turned clockwise
    # (preset FLIP_Y 1 -> 4 = compose(1, CW)); you turned DSC_0003 counter-clockwise
    _write_orientation_state(src, [("DSC_0001", 1, 1), ("DSC_0002", 1, 4),
                                   ("DSC_0003", 1, 1), ("DSC_0099", 1, 1)])
    (src / "DSC_0003_annotations.json").write_text(json.dumps(
        {"stem": "DSC_0003", "orientation": {"auto": 0, "corrected": ori.CCW}}))
    rolls = Path(tmp) / "rolls_orient"
    roll = rolls / "2609-1"
    agr.save_gt_roll(src, "2609-1", "gt_a", rolls_dir=rolls, log=quiet)
    sess = roll / "gt_a"
    check("not reviewed by default (the dialog leaves it unticked)",
          json.loads((sess / agr.MANIFEST).read_text())["reviewed"]
          == ["crop", "film_base", "look"]
          and "orientation" not in rqt.roll_gt_kinds(fixtures(roll))
          and rqt._load_gt_orientation(fixtures(roll)) == {})
    check("the session keeps darktable's orientation of its own frames",
          (sess / agr.ORIENT_STATE).read_text().splitlines()
          == ["DSC_0001|base=1|now=1", "DSC_0002|base=1|now=4", "DSC_0003|base=1|now=1"])
    check("a marking that only turns the frame counts as an edit",
          agr._has_edits(sess / "DSC_0003_annotations.json"))
    agr.save_gt_roll(src, "2609-1", "gt_b", rolls_dir=rolls, log=quiet,
                     reviewed=["crop", "film_base", "look", "orientation"])
    fx = fixtures(roll)
    got = rqt._load_gt_orientation(fx)
    check("reviewed: the roll is orientation ground truth",
          "orientation" in rqt.roll_gt_kinds(fx), rqt.roll_gt_kinds(fx))
    check("every frame: as exported / darktable's turn (untouched = approved) / "
          "your marking",
          {s: (g["turn"], g["marked"], g["session"]) for s, g in got.items()}
          == {"DSC_0001": (ori.NONE, False, "gt_b"), "DSC_0002": (ori.CW, False, "gt_b"),
              "DSC_0003": (ori.CCW, True, "gt_b")}, got)
    a1 = roll / "gt_b" / "DSC_0001_annotations.json"
    a1.write_text(json.dumps({"stem": "DSC_0001",
                              "shown": {"params": {"gamma": 4.0}, "orientation": ori.HALF}}))
    check("the record of what the screen showed wins",
          rqt._load_gt_orientation(fixtures(roll))["DSC_0001"]["turn"] == ori.HALF)
    # a later session that doesn't review it leaves the verdict alone
    agr.save_gt_roll(src, "2609-1", "gt_c", rolls_dir=rolls, log=quiet,
                     reviewed=["crop"])
    check("a later session not reviewing it changes nothing",
          rqt._load_gt_orientation(fixtures(roll))["DSC_0003"]["session"] == "gt_b")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        check_gt_rolls.check_roll({"id": "2609-1", "dir": roll, "fixtures": fixtures(roll),
                                   "images": [str(roll / f"DSC_000{i}.tif")
                                              for i in (1, 2, 3)],
                                   "exif": {f"DSC_000{i}": {} for i in (1, 2, 3)}})
    text = buf.getvalue()
    check("check_gt_rolls lists it: 3/3 frames, 3 turned, 1 marked by you; used "
          "by orientation_nn",
          "orientation      : 3/3 frames, 3 turned (1 marked by you)" in text
          and "orientation_nn" in text and "no model yet" not in text, text)
    work = agr.open_working_copy(roll / "gt_b")
    try:
        check("the working copy carries the state file",
              (work / agr.ORIENT_STATE).read_bytes()
              == (roll / "gt_b" / agr.ORIENT_STATE).read_bytes())
        res = agr.save_gt_session_as(work, "gt_d", log=quiet, source=roll / "gt_b",
                                     reviewed=["orientation"])
        check("Save as new from it keeps it",
              (Path(res["session"]) / agr.ORIENT_STATE).is_file()
              and rqt._load_gt_orientation(fixtures(roll))["DSC_0002"]
              == {"turn": ori.CW, "marked": False, "session": "gt_d"})
    finally:
        agr.discard_working_copy(work)


def test_new_session_files(tmp):
    print("a saved session saved again as a NEW session (files):")
    src = fake_session(Path(tmp) / "dt_resave", roll="2607-1")
    rolls = Path(tmp) / "rolls_resave"
    agr.save_gt_roll(src, "2607-1", "gt_2026-12-01_1000", reviewed=["crop", "look"],
                     rolls_dir=rolls, log=quiet)
    roll = rolls / "2607-1"
    old = roll / "gt_2026-12-01_1000"
    check("a saved session is recognised, a darktable temp folder is not",
          agr.gt_session_roll(old) == (roll.resolve(), old.name)
          and agr.gt_session_roll(src) is None)
    legacy = roll / "correct-crops"
    legacy.mkdir()
    check("a legacy session (no gt_session.json) under the rolls folder too",
          agr.gt_session_roll(legacy, rolls_dir=rolls) == (roll.resolve(), "correct-crops")
          and agr.session_reviewed(legacy) is None)
    legacy.rmdir()
    check("its reviewed kinds read back", agr.session_reviewed(old) == ["crop", "look"],
          agr.session_reviewed(old))
    before = {p.name: p.read_bytes() for p in old.iterdir()}
    snap = agr.snapshot_session(old)
    # the window edits the opened session in place: a marking, a re-baked
    # settings file (a preset switch), a marking file made since, the report
    (old / "DSC_0003_annotations.json").write_text(json.dumps(
        {"stem": "DSC_0003", "crop_correction": {"corrected": [0.2, 0.2, 0.6, 0.6]}}))
    (old / "DSC_0001_debug_nega.json").write_text(json.dumps(
        debug_json("DSC_0001", border=(10, 10, 10, 10), winner=True)))
    (old / "DSC_0009_annotations.json").write_text("{}")
    (old / "debug_report.txt").write_text("report")
    res = agr.save_gt_session_as(old, "gt_2026-12-07_1530",
                                 reviewed=["crop", "film_base", "look"], log=quiet)
    new = roll / "gt_2026-12-07_1530"
    man = json.loads((new / agr.MANIFEST).read_text())
    check("the new session holds what the window shows",
          json.loads((new / "DSC_0003_annotations.json").read_text())
          .get("crop_correction") is not None
          and json.loads((new / "DSC_0001_debug_nega.json").read_text())["border"]
          == [10, 10, 10, 10])
    check("only the roll's frames (a stray marking without settings is left out)",
          not (new / "DSC_0009_annotations.json").exists()
          and len(list(new.glob("*_debug_nega.json"))) == 3)
    check("its manifest: the ticked kinds, where it came from, 3 frames all edited",
          man["reviewed"] == ["crop", "film_base", "look"]
          and man["from"] == "2607-1/gt_2026-12-01_1000"
          and man["frames"] == 3 and man["edited"] == 3
          and res["from"] == "gt_2026-12-01_1000", man)
    n = agr.restore_session(old, snap)
    after = {p.name: p.read_bytes() for p in old.iterdir() if p.name != "debug_report.txt"}
    check("the opened session is put back byte for byte (the report left alone)",
          after == before and (old / "debug_report.txt").exists() and n == 3, n)
    check("an unchanged folder: nothing to put back", agr.restore_session(old, snap) == 0)
    det = rqt._gt_crops_detail(fixtures(roll))
    check("the ground truth now comes from the new session (it sorts last)",
          det["DSC_0003"]["session"] == new.name
          and det["DSC_0003"]["rect"] == [0.2, 0.2, 0.6, 0.6], det["DSC_0003"])
    check("refused: an existing session name", "exists already" in (raises(
        lambda: agr.save_gt_session_as(old, new.name, log=quiet)) or ""))
    check("refused: a folder that isn't a saved session", "not a saved" in (raises(
        lambda: agr.save_gt_session_as(src, "gt_x", log=quiet)) or ""))
    check("refused: a bad name", "letters, digits" in (raises(
        lambda: agr.save_gt_session_as(old, "a b", log=quiet)) or ""))


def test_working_copy(tmp):
    """2026-12-09, the user: a saved ground-truth session is read-only — the
    debug UI edits a working copy (add_gt_roll.open_working_copy)."""
    print("a saved session's working copy (read-only sessions):")
    src = fake_session(Path(tmp) / "dt_work", roll="2608-1")
    rolls = Path(tmp) / "rolls_work"
    agr.save_gt_roll(src, "2608-1", "gt_a", rolls_dir=rolls, log=quiet)
    sess = rolls / "2608-1" / "gt_a"
    before = {p.name: p.read_bytes() for p in sess.iterdir()}
    work = agr.open_working_copy(sess)
    check("a fresh folder under the working root, the session's files + its meta",
          work.parent == agr.WORK_ROOT and work.name.startswith("2608-1__gt_a__")
          and {p.name for p in work.iterdir()} - {agr.WORK_META}
          == {n for n in before if agr._is_session_file(n)}
          and agr._work_meta(work)["source"] == str(sess.resolve()))
    check("nothing changed yet", not agr.work_changed(work)
          and agr.changed_frames(work) == [])
    a1 = work / "DSC_0001_annotations.json"
    data = json.loads(a1.read_text())
    a1.write_text(json.dumps(dict(data, shown={"params": {"gamma": 9}},
                                  print_overrides={}), indent=2) + "\n")
    check("a re-save that only adds the derived record / empty containers is no "
          "change", not agr.work_changed(work))
    a1.write_text(json.dumps(dict(data, print_overrides={"gamma": {"corrected": 5.5}})))
    check("an edit is", agr.work_changed(work)
          and agr.changed_frames(work) == ["DSC_0001"], agr.changed_frames(work))
    check("the saved session is untouched",
          {p.name: p.read_bytes() for p in sess.iterdir()} == before)
    res = agr.save_gt_session_as(work, "gt_b", reviewed=["crop", "look"], log=quiet,
                                 source=sess)
    new = rolls / "2608-1" / "gt_b"
    check("Save as new from the working copy: a sibling of the saved session, "
          "holding the edit, 'from' the saved one",
          Path(res["session"]) == new and json.loads(
              (new / "DSC_0001_annotations.json").read_text())["print_overrides"]
          and json.loads((new / agr.MANIFEST).read_text())["from"] == "2608-1/gt_a")
    check("…without its source it can't tell the roll", "not a saved" in (raises(
        lambda: agr.save_gt_session_as(work, "gt_c", log=quiet)) or ""))
    agr.set_baseline(work)
    check("set_baseline: what it holds now is the start", not agr.work_changed(work))
    # left behind by a window that is gone
    check("a running window's copy is no leftover", agr.leftover_copies(sess) == [])
    meta = agr._work_meta(work)
    agr._write_work_meta(work, dict(meta, pid=0))
    a1.write_text(json.dumps(dict(data, print_overrides={"gamma": {"corrected": 6.0}})))
    left = agr.leftover_copies(sess)
    check("a gone window's copy is one, with its edits",
          left == [(work, True)], left)
    fresh = agr.open_working_copy(sess)
    claimed = agr.claim_leftover(work)
    check("a window opening the session claims it (a rename + its own pid)",
          claimed is not None and claimed.name.endswith(f"__claimed{os.getpid()}")
          and not work.exists() and agr._work_meta(claimed)["pid"] == os.getpid())
    check("…so another window opening it at the same time can't take it too",
          agr.claim_leftover(work) is None and agr.leftover_copies(sess) == [])
    agr.recover_into(claimed, fresh)
    check("recovered into a fresh copy: the edits count as unsaved there",
          agr.work_changed(fresh) and json.loads(
              (fresh / "DSC_0001_annotations.json").read_text())["print_overrides"]
          == {"gamma": {"corrected": 6.0}})
    agr.discard_working_copy(claimed)
    gone = agr.open_working_copy(sess)          # a leftover another window takes
    agr._write_work_meta(gone, dict(agr._work_meta(gone), pid=0))  # while we scan
    o_wc = agr.work_changed
    agr.work_changed = lambda d: (shutil.rmtree(d), o_wc(d))[1]
    try:
        left = agr.leftover_copies(sess)
    except OSError as e:
        left = e
    finally:
        agr.work_changed = o_wc
    check("a leftover that vanishes mid-scan is skipped", left == [], left)
    agr.discard_working_copy(fresh)
    plain = Path(tmp) / "not_a_copy"
    plain.mkdir()
    agr.discard_working_copy(plain)
    check("discard removes working copies only, and the root once empty",
          not work.exists() and not fresh.exists() and plain.is_dir()
          and not agr.WORK_ROOT.exists())
    o_mk, n = agr.tempfile.mkdtemp, []

    def racing_mkdtemp(*a, **k):       # another window removes the empty root
        n.append(1)                    # between our mkdir and mkdtemp
        if len(n) == 1:
            agr.WORK_ROOT.rmdir()
        return o_mk(*a, **k)
    agr.tempfile.mkdtemp = racing_mkdtemp
    try:
        w2 = agr.open_working_copy(sess)
    except OSError as e:
        w2 = e
    finally:
        agr.tempfile.mkdtemp = o_mk
    check("opening survives another window removing the empty root meanwhile",
          isinstance(w2, Path) and w2.is_dir() and len(n) == 2, (w2, n))
    for d in list(agr.WORK_ROOT.iterdir()):
        agr.discard_working_copy(d)
    check("_pid_alive: this process yes, a bad pid no",
          agr._pid_alive(os.getpid()) and not agr._pid_alive(0)
          and not agr._pid_alive(None))


def _menu_texts(menubar):
    out = []

    def walk(menu):
        for a in menu.actions():
            out.append(a.text())
            if a.menu():
                walk(a.menu())
    walk(menubar)
    return out


def test_debug_ui_new_session(tmp):
    print("debug UI on a saved session: read-only; Save as new ground-truth session…:")
    from PySide6 import QtWidgets
    import debug_ui
    rolls = Path(tmp) / "UR"                   # test_debug_ui_command's roll
    old = rolls / "2604-05-2" / "gt_ui"
    before = {p.name: p.read_bytes() for p in old.iterdir()}
    same_old = lambda: {p.name: p.read_bytes() for p in old.iterdir()} == before  # noqa: E731
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    ui = debug_ui.NegadoctorDebugUI(str(old))
    saved = (agr.ROLLS_DIR, rqt.ROLLS_DIR)
    agr.ROLLS_DIR, rqt.ROLLS_DIR = rolls, rolls
    shown, errors, asked = [], [], []
    o_i, o_c = QtWidgets.QMessageBox.information, QtWidgets.QMessageBox.critical
    QtWidgets.QMessageBox.information = staticmethod(lambda *a, **k: shown.append(a[2]))
    QtWidgets.QMessageBox.critical = staticmethod(lambda *a, **k: errors.append(a[2]))
    new_name = "gt_2099-01-01_0000"
    ui._gt_new_session_dialog = lambda roll, o, rev: (asked.append((roll, o, rev))
                                                      or (new_name, ["crop", "look"]))
    new = rolls / "2604-05-2" / new_name
    work0 = Path(ui.session_dir)
    try:
        check("the window edits a working copy, not the saved session",
              ui._gt_source == old.resolve() and work0 != old
              and work0.parent == agr.WORK_ROOT and (work0 / agr.WORK_META).is_file())
        check("the title names the saved session, read-only",
              "2604-05-2 · gt_ui" in ui.root.windowTitle()
              and "read-only" in ui.root.windowTitle(), ui.root.windowTitle())
        items = _menu_texts(ui.root.menuBar())
        check("the menu offers Save as new (and not the darktable-only save)",
              "Save as new ground-truth session…" in items
              and "Save as ground-truth roll…" not in items, [t for t in items if "Save" in t])
        check("opened, nothing changed", not ui._gt_changed())
        s0, s1 = ui.images[0]["stem"], ui.images[1]["stem"]
        ui.annotations[s1]["crop_correction"] = [20, 20, 180, 140]
        ui._auto_save(s1)                       # edits save into the working copy…
        ui.images[0]["params"]["gamma"] = 9.5   # …and so does a preset switch
        ui._session_switched = True
        check("an edit lands in the working copy only: the saved session is "
              "unchanged", same_old() and json.loads(
                  (work0 / f"{s1}_annotations.json").read_text()).get("crop_correction")
              and ui._gt_changed())
        ok = ui._save_as_new_gt_session()
        check("dialog: the roll, the opened session, its reviewed kinds",
              ok and asked == [("2604-05-2", "gt_ui", ["crop", "film_base", "look"])],
              asked)
        check("no error box", not errors, errors)
        check("the new session: every frame's files + gt_session.json",
              len(list(new.glob("*_annotations.json"))) == 3
              and len(list(new.glob("*_debug_nega.json"))) == 3
              and json.loads((new / "gt_session.json").read_text())["reviewed"]
              == ["crop", "look"])
        check("…holding the edit and the re-baked settings",
              json.loads((new / f"{s1}_annotations.json").read_text())
              .get("crop_correction") is not None
              and json.loads((new / f"{s0}_debug_nega.json").read_text())
              ["params"]["gamma"] == 9.5)
        check("the opened session never changed", same_old())
        work1 = Path(ui.session_dir)
        check("the window now shows the new session, on a fresh working copy "
              "(the old one removed), nothing unsaved",
              ui._gt_source == new.resolve() and work1 != work0 and work1 != new
              and not work0.exists() and new_name in ui.root.windowTitle()
              and not ui._gt_changed(), ui.root.windowTitle())
        report = shown[0] if shown else ""
        check("the message says so + the roll summary",
              "gt_ui is unchanged" in report and f"now shows {new_name}" in report
              and "ROLL 2604-05-2" in report, report[:300])
        new_before = {p.name: p.read_bytes() for p in new.iterdir()}
        for _i in range(len(ui.images)):        # looking around changes nothing
            ui._nav_image(+1 if ui.current_idx < len(ui.images) - 1 else -1)
        check("navigating the new session is no change", not ui._gt_changed())
        ui.annotations[s0]["crop_correction"] = [5, 5, 200, 160]
        ui._auto_save(s0)
        check("a later edit is unsaved again: the new session doesn't change either",
              ui._gt_changed()
              and {p.name: p.read_bytes() for p in new.iterdir()} == new_before)
        questions = []
        ui._ask_unsaved_gt = lambda: questions.append(1) or "cancel"
        ui._on_close()
        check("closing with unsaved edits asks; Cancel keeps the window open",
              questions == [1] and ui.alive and work1.is_dir())
        ui._ask_unsaved_gt = lambda: questions.append(2) or "discard"
    finally:
        agr.ROLLS_DIR, rqt.ROLLS_DIR = saved
        QtWidgets.QMessageBox.information, QtWidgets.QMessageBox.critical = o_i, o_c
        ui.root.close()
    check("Discard closes it: the working copy is gone, no session changed",
          questions == [1, 2] and not ui.alive and not work1.exists()
          and {p.name: p.read_bytes() for p in new.iterdir()} == new_before
          and same_old())


def test_debug_ui_command(tmp):
    print("debug UI: Ground truth -> Save as ground-truth roll…:")
    import auto_negadoctor as an
    from test_bw import _make_roll, crop_fallback, ORANGE_TINT
    from PySide6 import QtWidgets
    sess = Path(tmp) / "ui_session"
    sess.mkdir()
    paths = _make_roll(str(sess), ORANGE_TINT, n=3, w=240, h=180)
    (sess / "exif_params.txt").write_text("".join(
        f"{Path(p).stem}|exposure=0.010000|aperture=8.000000|iso=100.000000\n"
        for p in paths))
    (sess / "source_paths.txt").write_text("".join(
        f"{Path(p).stem}|E:\\scans\\2604-05-2\\setup/{Path(p).stem}.nef\n" for p in paths))
    cfg = an.DEFAULT_TUNING      # the NN film base + crop + direct inversion
    with crop_fallback():
        frames, roll = an.process_roll(paths, an.parse_exif_params(
            str(sess / "exif_params.txt")), cfg=cfg)
    an.write_debug_sessions(frames, roll, str(sess))
    # a roll whose every frame failed opens an empty window behind a MODAL error
    # box, which no test can click: fail here instead of hanging there
    failed = [f.get("error") for f in frames if not f.get("params")]
    check("the synthetic roll analyses under the default preset", not failed, failed)
    if failed:
        return
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    import debug_ui
    ui = debug_ui.NegadoctorDebugUI(str(sess))
    check("a darktable temp folder is no saved session: edited in place, no "
          "'Save as new …'",
          ui._gt_source is None and ui._gt_work is None
          and Path(ui.session_dir) == sess
          and "Save as new ground-truth session…" not in _menu_texts(ui.root.menuBar()))
    stem = ui.images[0]["stem"]
    ui.annotations[stem]["crop_correction"] = [10, 10, 200, 150]
    ui._auto_save(stem)
    rolls = Path(tmp) / "UR"
    saved = (agr.ROLLS_DIR, rqt.ROLLS_DIR)
    agr.ROLLS_DIR, rqt.ROLLS_DIR = rolls, rolls
    shown, errors, asked = [], [], []
    o_i, o_c = QtWidgets.QMessageBox.information, QtWidgets.QMessageBox.critical
    QtWidgets.QMessageBox.information = staticmethod(lambda *a, **k: shown.append(a[2]))
    QtWidgets.QMessageBox.critical = staticmethod(lambda *a, **k: errors.append(a[2]))
    ui._gt_roll_dialog = lambda guess: (asked.append(guess)
                                        or (guess, "gt_ui", ["film_base", "crop", "look"]))
    try:
        ui._save_as_gt_roll()
    finally:
        agr.ROLLS_DIR, rqt.ROLLS_DIR = saved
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


def _changed_analysis(images, base_override=None, keep_dmin=True, move_crop=None):
    """A re-analysis that differs from `images` in the look, the crop (of the
    frames at `move_crop`, default all) and the vignette — on the film base
    `base_override` (what a real re-analysis on a pinned base records; Dmin then
    stays, unless `keep_dmin` is False). A moved crop that becomes your crop
    re-runs the frame's NN on it — with THIS fake's unchanged model that gives
    back the old values, so the look overrides show on the other frames."""
    import copy
    out = copy.deepcopy(images)
    for i, im in enumerate(out):
        p = im["params"]
        p["gamma"] = p["gamma"] + 1.0
        p["black"] = p["black"] + 0.05
        p["wb_low"] = [v * 0.9 for v in p["wb_low"][:2]] + [1.0]
        if not keep_dmin:
            p["Dmin"] = [v * 1.1 for v in p["Dmin"]]
        im["params_hex"] = debug_ui_nm().encode_negadoctor_params(p)
        if move_crop is None or i in move_crop:
            im["border"] = [v + 3 for v in im["border"]]
        im["film_base"] = dict(im.get("film_base") or {},
                               applied_dmin=list(p["Dmin"]), marker="new")
        if base_override:
            im["film_base"]["base_override"] = dict(base_override)
        else:
            im["film_base"].pop("base_override", None)
        if im.get("vignette"):
            im["vignette"] = dict(im["vignette"], strength=0.123)
    return out


def debug_ui_nm():
    import debug_ui
    return debug_ui.nm


def _edits(sess):
    """Every frame's EDITS (corrected values only), whatever the file layout."""
    out = {}
    for p in sorted(Path(sess).glob("*_annotations.json")):
        a = json.loads(p.read_text())
        out[p.name] = {k: {n: e.get("corrected") for n, e in (a.get(k) or {}).items()}
                       for k in ("print_overrides", "wb_overrides", "patch_corrections")}
        out[p.name]["crop"] = (a.get("crop_correction") or {}).get("corrected")
        out[p.name]["global_base"] = a.get("global_base")
    return out


def _picture(ui):
    """What every frame shows: its params with your edits, its crop, its vignette."""
    shown = ui._shown_params_of(ui.images, "test")
    return {im["stem"]: (shown.get(im["stem"]), ui._shown_border(im), im.get("vignette"))
            for im in ui.images}


def _same_picture(a, b):
    import debug_ui
    same = debug_ui.NegadoctorDebugUI._same_param
    return a.keys() == b.keys() and all(
        a[s][1] == b[s][1] and a[s][2] == b[s][2]
        and a[s][0].keys() == b[s][0].keys()
        and all(same(a[s][0][k], b[s][0][k]) for k in a[s][0]) for s in a)


def _gt_base(sess):
    g = rqt._load_gt_film_base(sorted(Path(sess).glob("*_annotations.json")))
    return g and (g["stem"], [round(v, 9) for v in g["rgb_norm"]], g["rect"])


def test_debug_ui_gt_frozen(tmp):
    """2026-12-08: a preset switch re-baked every frame of an opened ground-truth
    session, so every value never edited (film base, crops, D_max / gamma / wb …)
    became the new preset's output and the approved picture changed. Now the
    new preset gives the AUTO values and the approved picture is kept as your
    overrides: the picture stays, X shows the preset's look, resetting an
    override falls back to it."""
    print("debug UI: a ground-truth session keeps the picture it approved:")
    from PySide6 import QtWidgets
    import debug_ui
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    roll = Path(tmp) / "UR" / "2604-05-2"
    full, base, part = (roll / "gt_frozen_full", roll / "gt_frozen_base",
                        roll / "gt_frozen_fb")
    for d, reviewed in ((full, ["crop", "film_base", "look"]),
                        (base, ["crop", "film_base", "look"]), (part, ["film_base"])):
        shutil.copytree(roll / "gt_ui", d)
        m = json.loads((d / "gt_session.json").read_text())
        (d / "gt_session.json").write_text(json.dumps(dict(m, reviewed=reviewed)))
    tmp_ui = debug_ui.NegadoctorDebugUI(str(Path(tmp) / "ui_session"))
    check("a darktable temp session keeps nothing (a preset switch re-derives)",
          tmp_ui._gt_frozen == frozenset() and tmp_ui.preset_combo.isEnabled())
    tmp_ui.root.close()

    gt_before = _gt_base(full)
    ui = debug_ui.NegadoctorDebugUI(str(full))
    try:
        label = ui._current_preset_label
        check("film base + crops + look reviewed: the preset dropdown stays usable",
              ui._gt_frozen == frozenset({"film_base", "crop", "look"})
              and ui.preset_combo.isEnabled())
        s1, s2 = ui.images[1]["stem"], ui.images[2]["stem"]
        mine = ui._shown_params_of(ui.images[1:2], "test")[s1]["offset"] + 0.01
        ui.annotations[s1]["print_overrides"]["offset"] = mine     # your own edit
        ui._auto_save(s1)
        before = _picture(ui)
        ovr = ui._approved_base_override()
        check("a preset switch is computed on the approved film base",
              bool(ovr) and ovr.get("winner_rgb") and ovr.get("winner_factor")
              and ui.global_base_override is None, ovr)
        new = _changed_analysis(ui.images, base_override=ovr, move_crop=(2,))
        new[1]["params"]["offset"] = mine         # the new preset agrees with you
        ui._apply_reanalysis_result(new, "some_other_preset")
        check("the picture is unchanged: params, crop, vignette",
              _same_picture(before, _picture(ui)))
        check("the AUTO column is the new preset's",
              all(im["params"]["gamma"] == n["params"]["gamma"]
                  and im["border"] == n["border"] for im, n in zip(ui.images, new)))
        a1 = ui.annotations[s1]
        check("…and the approved values became your overrides (print, wheel, crop)",
              a1["print_overrides"].get("gamma") == before[s1][0]["gamma"]
              and a1["print_overrides"].get("black") == before[s1][0]["black"]
              and a1["wb_overrides"].get("shadows") == before[s1][0]["wb_low"]
              and not a1.get("crop_correction")
              and list(ui.annotations[s2].get("crop_correction") or [])
              == [before[s2][1][0], before[s2][1][1],
                  ui.images[2]["width"] - before[s2][1][0] - before[s2][1][2],
                  ui.images[2]["height"] - before[s2][1][1] - before[s2][1][3]],
              (a1, ui.annotations[s2]))
        check("an override the new auto value equals is dropped",
              "offset" not in a1["print_overrides"])
        check("the film base is pinned as your global film base",
              ui.global_base_override is not None
              and ui.global_base_source == ovr["source_stem"]
              and ui.annotations[ovr["source_stem"]].get("global_base"))
        check("…so the film-base ground truth is the same (what a Save as new "
              "would give)", _gt_base(ui.session_dir) == gt_before,
              (gt_before, _gt_base(ui.session_dir)))
        check("the info text says what was kept",
              "Kept the picture" in ui._get_info_text(), ui._get_info_text()[:200])
        check("X has something to compare (your overrides vs the preset's look)",
              ui._has_corrections())
        # the preset's own value for this frame (on your crop: a corrected crop
        # re-runs the preset's NN on it, as always)
        keep = (dict(a1["print_overrides"]), dict(a1["wb_overrides"]))
        a1["print_overrides"], a1["wb_overrides"] = {}, {}
        preset_gamma = ui._shown_params_of([ui.images[1]], "test")[s1]["gamma"]
        a1["print_overrides"], a1["wb_overrides"] = keep
        del a1["print_overrides"]["gamma"]
        check("resetting an override falls back to the new preset's value",
              ui._shown_params_of([ui.images[1]], "test")[s1]["gamma"] == preset_gamma
              != before[s1][0]["gamma"], (preset_gamma, before[s1][0]["gamma"]))
        a1["print_overrides"]["gamma"] = before[s1][0]["gamma"]
        ui._auto_save(s1)
        full_bytes = {p.name: p.read_bytes() for p in full.iterdir()}
        # keep it: closing asks, and Save as new writes a new session
        ui._ask_unsaved_gt = lambda: "save"
        ui._gt_new_session_dialog = lambda *a: ("gt_frozen_full2",
                                                ["crop", "film_base", "look"])
        o_i = QtWidgets.QMessageBox.information
        QtWidgets.QMessageBox.information = staticmethod(lambda *a, **k: None)
    finally:
        try:
            ui.root.close()
        finally:
            QtWidgets.QMessageBox.information = o_i
    check("the opened session never changed (read-only)",
          {p.name: p.read_bytes() for p in full.iterdir()} == full_bytes)
    ui = debug_ui.NegadoctorDebugUI(str(roll / "gt_frozen_full2"))
    try:
        check("the session saved on close, re-opened: the same picture, on the "
              "new preset", _same_picture(before, _picture(ui))
              and ui._current_preset_label == "some_other_preset")
    finally:
        ui.root.close()

    # you change the film base yourself: the crops stay, the look follows it
    ui = debug_ui.NegadoctorDebugUI(str(base))
    try:
        before = _picture(ui)
        new = _changed_analysis(ui.images, keep_dmin=False)
        ui._apply_reanalysis_result(new, ui._current_preset_label, intent="base")
        after = _picture(ui)
        s0 = ui.images[0]["stem"]
        check("a film base you set: crops kept, the look follows the new base "
              "(no overrides added)",
              all(after[s][1] == before[s][1] for s in before)
              and after[s0][0]["Dmin"] == new[0]["params"]["Dmin"]
              and not any(a["print_overrides"] or a["wb_overrides"]
                          for a in ui.annotations.values()))
    finally:
        ui.root.close()

    ui = debug_ui.NegadoctorDebugUI(str(part))
    try:
        check("film base reviewed only", ui._gt_frozen == frozenset({"film_base"}))
        before = _picture(ui)
        ovr = ui._approved_base_override()
        new = _changed_analysis(ui.images, base_override=ovr)
        ui._apply_reanalysis_result(new, ui._current_preset_label)
        after = _picture(ui)
        s1 = ui.images[1]["stem"]                 # a frame you never edited
        check("…a preset switch keeps the film base and takes the new crop + look",
              ui.global_base_source == ovr["source_stem"]
              and after[s1][0]["Dmin"] == before[s1][0]["Dmin"]
              and after[s1][1] == tuple(new[1]["border"])
              and after[s1][0]["gamma"] == new[1]["params"]["gamma"]
              and not ui.annotations[s1]["print_overrides"]
              and not ui.annotations[s1].get("crop_correction"),
              (after[s1], ui.annotations[s1]))
        bw = ui.bw_mode
        ui._set_bw_mode("on" if bw != "on" else "off")
        check("the film-type switch is refused (it would re-derive the base)",
              ui.bw_mode == bw and not ui._reanalyzing)
    finally:
        ui.root.close()


def test_debug_ui_shown_record(tmp):
    """2026-12-08, the user: "calibrate to EXACTLY what I saw and saved as GT —
    film base, crop and look". The stored settings + the overrides did not always
    add up to the screen (a corrected crop / film base re-runs the NN), so every
    save records `shown` and the ground-truth loaders read it."""
    print("debug UI: every save records what the frame shows; calibration reads it:")
    from PySide6 import QtWidgets
    import debug_ui
    import check_gt_rolls
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    roll = Path(tmp) / "UR" / "2604-05-2"
    sess = roll / "gt_shown"
    shutil.copytree(roll / "gt_ui", sess)
    fx = lambda: sorted(sess.glob("*_annotations.json"))   # noqa: E731
    gt_old = rqt._load_ground_truth(fx())
    crops_old, fb_old = rqt._gt_crops_detail(fx()), rqt._load_gt_film_base(fx())
    sess_bytes = {p.name: p.read_bytes() for p in sess.iterdir()}
    ui = debug_ui.NegadoctorDebugUI(str(sess))
    w = Path(ui.session_dir)        # the saved session is read-only: its working copy
    fx = lambda: sorted(w.glob("*_annotations.json"))   # noqa: E731
    try:
        s0, s1, s2 = (im["stem"] for im in ui.images[:3])
        img1 = ui.images[1]
        W1, H1 = img1["width"], img1["height"]
        # a crop the stored settings can't express: it re-runs the frame's NN
        ui.annotations[s1]["crop_correction"] = [W1 // 5, H1 // 5, W1 // 2, H1 // 2]
        ui.annotations[s1]["print_overrides"]["gamma"] = 6.5
        ui._auto_save(s1)
        rec = json.loads((w / f"{s1}_annotations.json").read_text()).get("shown")
        screen = ui._corrected_params(img1)
        check("a save records the picture: the params on screen, exactly",
              rec is not None and all(debug_ui.NegadoctorDebugUI._same_param(
                  rec["params"][k], screen[k]) for k in screen)
              and rec["params"]["gamma"] == 6.5, rec and rec.get("params"))
        stored = json.loads((w / f"{s1}_debug_nega.json").read_text())["params"]
        check("…which the stored settings + your overrides do NOT give (the NN re-ran)",
              rqt.gt_params_for_frame(None, {"gamma": 6.5}, stored)["exposure"]
              != screen["exposure"]
              or rqt.gt_params_for_frame(None, {"gamma": 6.5}, stored)["black"]
              != screen["black"])
        check("its crop = your rect (normalized), its vignette, the film base",
              rec["crop_source"] == "hand"
              and rec["crop"] == debug_ui._norm_xywh(
                  ui.annotations[s1]["crop_correction"], W1, H1)
              and rec["vignette"] == img1.get("vignette")
              and rec.get("film_base", {}).get("rgb_norm") is not None)
        ui.vignette_on = False                 # the N view toggle doesn't matter
        ui._neg_cache_key = None
        check("recorded with the vignette correction ON whatever N shows",
              ui._shown_record(img1)["params"] == rec["params"])
        ui.vignette_on = True
        ui._neg_cache_key = None
        # every frame (a GT session holds a marking for each)
        ui._persist_active_session(ui._current_preset_label)
        recs = {p.name: json.loads(p.read_text()).get("shown") for p in fx()}
        check("a re-save of the session records every frame",
              len(recs) == 3 and all(recs.values()), list(recs))
        check("an untouched frame's record: the auto crop as the crop GT reads it",
              recs[f"{s2}_annotations.json"]["crop_source"] == "auto"
              and recs[f"{s2}_annotations.json"]["crop"] == crops_old[s2]["rect"],
              (recs[f"{s2}_annotations.json"]["crop"], crops_old.get(s2)))
        # the loaders
        gt, base = rqt._load_ground_truth(fx()), rqt._load_gt_base(fx())
        check("the look GT IS the record on every frame",
              all(gt[s].get("shown") and rqt.gt_params_for_frame(None, gt[s], base[s])
                  == json.loads((w / f"{s}_annotations.json").read_text())
                  ["shown"]["params"] for s in (s0, s1, s2)))
        check("…an untouched frame stays 'approved' (no explicit edits)",
              gt[s2].get("approved") and gt_old[s2].get("approved"))
        check("…your edits stay the explicit fields (reports, the strict gate)",
              gt[s1].get("gamma") == 6.5 and "exposure" not in gt[s1], gt[s1])
        nosess = lambda fb: {k: v for k, v in (fb or {}).items()   # noqa: E731
                             if k != "session"}   # (the copy's folder name)
        check("the crop + film base GT read from the records: unchanged",
              {k: v for k, v in rqt._gt_crops_detail(fx())[s2].items()
               if k != "session"}
              == {k: v for k, v in crops_old[s2].items() if k != "session"}
              and nosess(rqt._load_gt_film_base(fx())) == nosess(fb_old),
              (rqt._load_gt_film_base(fx()), fb_old))
        fb = rqt._load_gt_film_base(fx())
        now, how = rqt.gt_film_base_now(fb, 1.0, None, ui.images[0].get("vignette"))
        check("the film-base calibration takes the recorded base AS SHOWN",
              fb.get("shown") and how == "as shown" and now == fb["rgb_norm"], (fb, how))
        check("…but re-measures it under another vignette",
              rqt.gt_film_base_now(fb, 1.0, None, {"strength": 9.0})[1] != "as shown")
        # a GT preset switch that could not rebuild a frame exactly keeps its
        # saved record until you edit that frame
        held = json.loads((w / f"{s2}_annotations.json").read_text())["shown"]
        ui._keep_record[s2] = ui._edit_state(s2)
        ui.images[2]["params"]["gamma"] = ui.images[2]["params"]["gamma"] + 0.5
        ui._auto_save(s2)                       # e.g. navigating away
        check("an inexactly rebuilt frame keeps its saved record on a save",
              json.loads((w / f"{s2}_annotations.json").read_text())["shown"] == held)
        ui.annotations[s2]["print_overrides"]["black"] = 0.2      # your own edit
        ui._auto_save(s2)
        check("…until you edit it: then the screen is recorded",
              json.loads((w / f"{s2}_annotations.json").read_text())["shown"]
              ["params"]["black"] == 0.2 and s2 not in ui._keep_record)
        del ui.annotations[s2]["print_overrides"]["black"]
        ui.images[2]["params"]["gamma"] -= 0.5
        ui._auto_save(s2)
        check("a marking holding only the record is no edit",
              not agr._has_edits(w / f"{s2}_annotations.json")
              and agr._has_edits(w / f"{s1}_annotations.json"))
        # Save as new ground-truth session: every frame's record in the new one
        res = agr.save_gt_session_as(w, "gt_shown_new", reviewed=["crop", "look"],
                                     shown=ui._shown_records(), log=quiet,
                                     source=sess)
        new = Path(res["session"])
        check("a saved-as session gets every frame's record",
              all(json.loads(p.read_text()).get("shown")
                  for p in new.glob("*_annotations.json"))
              and res["edited"] == 2, res)
        # a frame whose model is gone: shown is NOT the approved picture
        before = json.loads((w / f"{s1}_annotations.json").read_text())["shown"]
        ui.images[1]["inversion_nn"] = dict(ui.images[1]["inversion_nn"],
                                            model_ref="nn_direct_gone_for_test")
        ui._auto_save(s1)
        after = json.loads((w / f"{s1}_annotations.json").read_text())["shown"]
        check("a gone model: warned, and the frame's saved record is KEPT",
              "nn_direct_gone_for_test" in ui._missing_model_refs
              and s1 in ui._repredict_failed and after == before)
    finally:
        ui.root.close()
    check("the saved session never changed (the window edited a working copy)",
          not w.exists() and {p.name: p.read_bytes() for p in sess.iterdir()}
          == sess_bytes)
    fx = lambda: sorted(sess.glob("*_annotations.json"))   # noqa: E731
    # check_gt_rolls: a gone model matters only to a frame without the record
    p = sess / f"{s1}_debug_nega.json"
    d = json.loads(p.read_text())
    d["inversion_nn"]["model_ref"] = "nn_direct_gone_for_test"
    p.write_text(json.dumps(d))
    shutil.rmtree(new)
    gone = check_gt_rolls._missing_models(fx(), rqt._load_ground_truth(fx()))
    check("check_gt_rolls: a gone model is no problem for a frame with the record",
          gone == {}, gone)
    a = sess / f"{s1}_annotations.json"         # a crop that re-runs the model,
    a.write_text(json.dumps(dict(                # without the record
        {k: v for k, v in json.loads(a.read_text()).items() if k != "shown"},
        crop_correction={"corrected": [0.2, 0.2, 0.5, 0.5]})))
    gone = check_gt_rolls._missing_models(fx(), rqt._load_ground_truth(fx()))
    check("…but names it for one without (its picture can't be rebuilt)",
          gone == {"nn_direct_gone_for_test": [s1]}, gone)
    shutil.rmtree(sess)


def test_debug_ui_gone_model(tmp):
    """2026-12-09, the user: "Why would I keep that old models? GTs are supposed
    to record EVERYTHING I SAW AND APPROVED". A ground-truth session made with an
    inversion model deleted since moves onto darktable's active preset when it
    opens, keeping the approved picture from each frame's saved record. Only the
    window's working copy moves (a saved session is read-only, same day): the
    move is no edit, so closing asks nothing; Save as new keeps it moved."""
    print("debug UI: a GT session whose inversion model is gone keeps its picture:")
    from PySide6 import QtWidgets
    import debug_ui
    import heldout_baseline as hb
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    same = debug_ui.NegadoctorDebugUI._same_param
    roll = Path(tmp) / "UR" / "2604-05-2"
    src = roll / "gt_gone_src"
    shutil.copytree(roll / "gt_ui", src)
    o_i = QtWidgets.QMessageBox.information
    QtWidgets.QMessageBox.information = staticmethod(lambda *a, **k: None)
    ui = debug_ui.NegadoctorDebugUI(str(src))
    try:
        s1 = ui.images[1]["stem"]
        W1, H1 = ui.images[1]["width"], ui.images[1]["height"]
        real = ui.images[1]["inversion_nn"]["model_ref"]
        # approved with the model: a crop (re-runs it) + a print edit, saved
        ui.annotations[s1]["crop_correction"] = [W1 // 5, H1 // 5, W1 // 2, H1 // 2]
        ui.annotations[s1]["print_overrides"]["gamma"] = 6.5
        ui._auto_save(s1)
        before = _picture(ui)
        ui._gt_new_session_dialog = lambda *a: ("gt_gone", ["crop", "film_base", "look"])
        check("(set-up) saved as a new session", ui._save_as_new_gt_session())
    finally:
        ui.root.close()
        QtWidgets.QMessageBox.information = o_i
    sess = roll / "gt_gone"
    fx = lambda d=sess: sorted(Path(d).glob("*_annotations.json"))   # noqa: E731
    recs = {p.name: json.loads(p.read_text())["shown"] for p in fx()}
    gt_before = rqt._load_ground_truth(fx())
    base_before = rqt._load_gt_base(fx())
    fb_before = _gt_base(sess)
    for p in sess.glob("*_debug_nega.json"):            # the model is deleted
        d = json.loads(p.read_text())
        d["inversion_nn"]["model_ref"] = "nn_direct_gone_for_test"
        p.write_text(json.dumps(d))
    sess_bytes = {p.name: p.read_bytes() for p in sess.iterdir()}
    digest_before = hb.gt_digest(fx(), "nn_direct")

    def opened():
        ui = debug_ui.NegadoctorDebugUI(str(sess))
        ran = []

        def fake_reanalysis(name, base_override=None, message=None, intent="preset"):
            ran.append((name, message))
            new = _changed_analysis(ui.images, base_override=base_override)
            for im in new:                  # the active preset's (loadable) model
                im["inversion_nn"] = dict(im["inversion_nn"], model_ref=real)
            ui._apply_reanalysis_result(new, name, intent)

        ui._start_reanalysis = fake_reanalysis
        ui._active_preset_name = lambda: "the_active_preset"
        gone = set(ui._gone_refs)
        import time
        t0 = time.time()           # the window's own timers: the first frame
        while not ran and time.time() - t0 < 5:      # loads, then the move fires
            app.processEvents()
        return ui, ran, gone

    ui, ran, gone = opened()
    asked = []
    ui._ask_unsaved_gt = lambda: asked.append(1) or "discard"
    try:
        w = Path(ui.session_dir)
        check("opening it finds the gone model (no 'restore it' warning)",
              gone == {"nn_direct_gone_for_test"}
              and "WARNING" not in ui._get_info_text(), gone)
        check("…and moves the window onto darktable's active preset",
              [r[0] for r in ran] == ["the_active_preset"]
              and ui._current_preset_label == "the_active_preset"
              and not ui._gone_refs, ran)
        after = _picture(ui)
        check("the picture is the approved one on every frame (from the records)",
              all(same(recs[f"{s}_annotations.json"]["params"][k], after[s][0][k])
                  for s in after for k in after[s][0])
              and all(after[s][1] == before[s][1] and after[s][2] == before[s][2]
                      for s in after), (after.get(s1), recs.get(f"{s1}_annotations.json")))
        check("…kept as your overrides on the new preset (approved values differ)",
              ui.annotations[s1]["print_overrides"].get("gamma") == 6.5
              and any(a["print_overrides"] for a in ui.annotations.values()))
        check("the info text says what happened",
              "is gone" in ui._get_info_text(), ui._get_info_text()[:200])
        check("the move is no edit of yours: nothing unsaved", not ui._gt_changed())
        check("the working copy names the active model",
              all(json.loads(p.read_text())["inversion_nn"]["model_ref"] == real
                  for p in w.glob("*_debug_nega.json")))
        now = {p.name: json.loads(p.read_text())["shown"] for p in fx(w)}
        diff = sorted({(n, k) for n in recs for k in recs[n]["params"]
                       if not same(recs[n]["params"][k], now[n]["params"].get(k))}
                      | {(n, k) for n in recs for k in ("crop", "vignette")
                         if recs[n][k] != now[n][k]})
        check("every frame's record is unchanged in it (params, crop, vignette)",
              now.keys() == recs.keys() and not diff, diff)
        gt, base = rqt._load_ground_truth(fx(w)), rqt._load_gt_base(fx(w))
        check("…so calibration's look, crop and film base GT would be the same",
              all(all(same(rqt.gt_params_for_frame(None, gt_before[s], base_before[s])[k],
                           rqt.gt_params_for_frame(None, gt[s], base[s])[k])
                      for k in rqt.gt_params_for_frame(None, gt[s], base[s]))
                  for s in gt_before)
              and _gt_base(w) == fb_before, (_gt_base(w), fb_before))
        check("…and so is the direct inversion's digest of it (the picture)",
              hb.gt_digest(fx(w), "nn_direct") == digest_before)
    finally:
        ui.root.close()
    check("closing asks nothing, and the saved session never changed (it still "
          "names the gone model)", asked == [] and not w.exists()
          and {p.name: p.read_bytes() for p in sess.iterdir()} == sess_bytes)
    ui, ran, gone = opened()
    try:
        check("re-opened: it moves again, the same picture",
              gone == {"nn_direct_gone_for_test"} and len(ran) == 1
              and all(same(recs[f"{s}_annotations.json"]["params"][k], p[0][k])
                      for s, p in _picture(ui).items() for k in p[0]))
    finally:
        ui.root.close()
    shutil.rmtree(sess)
    shutil.rmtree(src)


def test_debug_ui_read_only(tmp):
    """2026-12-09, the user: "make GT immutable: any edits to it should force the
    user to save new GT if he wants to keep the edits". Closing without Save as
    new kept every edit IN the opened session before."""
    print("debug UI: a saved session is read-only (close, crash, apply):")
    from PySide6 import QtWidgets
    import debug_ui
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    UI = debug_ui.NegadoctorDebugUI
    roll = Path(tmp) / "UR" / "2604-05-2"
    sess = roll / "gt_ro"
    shutil.copytree(roll / "gt_ui", sess)
    before = {p.name: p.read_bytes() for p in sess.iterdir()}
    same = lambda: {p.name: p.read_bytes() for p in sess.iterdir()} == before  # noqa: E731
    copies = lambda: [d for d in (agr.WORK_ROOT.iterdir()           # noqa: E731
                                  if agr.WORK_ROOT.is_dir() else ())
                      if (agr._work_meta(d) or {}).get("source") == str(sess.resolve())]

    def edit(ui, gamma=6.25):
        s1 = ui.images[1]["stem"]
        ui.annotations[s1]["print_overrides"]["gamma"] = gamma
        ui._auto_save(s1)
        return s1

    # looking only: no question, nothing written, the copy removed
    ui = UI(str(sess))
    asked = []
    ui._ask_unsaved_gt = lambda: asked.append(1) or "cancel"
    for _i in range(len(ui.images) - 1):
        ui._nav_image(+1)
    ui.root.close()
    check("looking around: closing asks nothing, the session unchanged, the "
          "working copy gone", asked == [] and not ui.alive and same() and not copies())

    # a crash leaves the working copy with your edits behind
    ui = UI(str(sess))
    s1 = edit(ui)
    crashed = Path(ui.session_dir)
    left = agr.WORK_ROOT / (crashed.name + "_crashed")
    shutil.copytree(crashed, left)
    agr._write_work_meta(left, dict(agr._work_meta(left), pid=0))   # a gone process
    ui._ask_unsaved_gt = lambda: "discard"
    ui.root.close()
    check("(set-up) a crashed window's copy with an edit", left.is_dir() and same())
    keep = UI.GT_RECOVER_CHOICE
    UI.GT_RECOVER_CHOICE = False
    try:
        ui = UI(str(sess))
    finally:
        UI.GT_RECOVER_CHOICE = keep
    check("…declined: discarded, the window shows the saved session",
          not left.exists() and not ui._gt_changed()
          and ui.annotations[s1]["print_overrides"].get("gamma") is None)
    ui.root.close()
    ui = UI(str(sess))
    edit(ui, 6.5)
    shutil.copytree(Path(ui.session_dir), left)
    agr._write_work_meta(left, dict(agr._work_meta(left), pid=0))
    ui._ask_unsaved_gt = lambda: "discard"
    ui.root.close()
    offered = []
    ask = UI._ask_recover
    UI._ask_recover = lambda self, old, frames: offered.append(frames) or True
    try:
        ui = UI(str(sess))
    finally:
        UI._ask_recover = ask
    check("…recovered: offered with the changed frame, its edit back as unsaved",
          offered == [[s1]] and not left.exists() and ui._gt_changed()
          and ui.annotations[s1]["print_overrides"].get("gamma") == 6.5, offered)
    ui._ask_unsaved_gt = lambda: "discard"
    ui.root.close()
    # a copy left without edits is just removed; a running window's is no leftover
    plain = agr.open_working_copy(sess)
    agr._write_work_meta(plain, dict(agr._work_meta(plain), pid=0))
    running = agr.open_working_copy(sess)          # this process: still running
    offered = []
    ask = UI._ask_recover
    UI._ask_recover = lambda self, old, frames: offered.append(frames) or True
    try:
        ui = UI(str(sess))
    finally:
        UI._ask_recover = ask
    check("a left copy without edits is removed silently; a running window's "
          "copy is left alone", offered == [] and not plain.exists()
          and running.is_dir())
    ui.root.close()
    agr.discard_working_copy(running)

    # Save as new from the close question
    ui = UI(str(sess))
    edit(ui, 6.75)
    ui._ask_unsaved_gt = lambda: "save"
    ui._gt_new_session_dialog = lambda *a: ("gt_ro_saved", ["crop", "film_base", "look"])
    o_i = QtWidgets.QMessageBox.information
    QtWidgets.QMessageBox.information = staticmethod(lambda *a, **k: None)
    try:
        ui.root.close()
    finally:
        QtWidgets.QMessageBox.information = o_i
    saved = roll / "gt_ro_saved"
    check("closing → Save as new: the new session holds the edit, the window "
          "closed, the opened session unchanged, no working copy left",
          not ui.alive and same() and not copies() and json.loads(
              (saved / f"{s1}_annotations.json").read_text())
          ["print_overrides"]["gamma"]["corrected"] == 6.75)

    # darktable's Apply From Folder on a saved session
    attrs = {k: UI.__dict__.get(k) for k in ("apply_mode", "CLOSE_DIALOG",
                                             "CLOSE_DIALOG_AUTOCONFIRM",
                                             "CLOSE_APPLY_DEFAULT")}
    UI.apply_mode = UI.CLOSE_DIALOG = UI.CLOSE_DIALOG_AUTOCONFIRM = True
    UI.CLOSE_APPLY_DEFAULT = True
    try:
        ui = UI(str(sess))
        edit(ui, 7.0)
        want = ui._corrected_params(ui.images[1])
        ui._ask_unsaved_gt = lambda: "discard"
        ui.root.close()
    finally:
        for k, v in attrs.items():
            if v is None:
                delattr(UI, k) if k in UI.__dict__ else None
            else:
                setattr(UI, k, v)
    import nega_model as nm
    res = (sess / "applied_results.txt").read_text() if (sess / "applied_results.txt").is_file() else ""
    line = next((l for l in res.splitlines() if f"|{s1}|" in l), "")
    hexp = line.split("params=")[1].split("|")[0] if "params=" in line else ""
    check("Apply From Folder: darktable gets your edit (applied_results.txt + "
          "close_choices.txt where its Lua reads them: the chosen folder)…",
          hexp and nm.decode_negadoctor_params(hexp)["gamma"] == want["gamma"] == 7.0
          and (sess / "close_choices.txt").is_file(), line[:120])
    (sess / "applied_results.txt").unlink(missing_ok=True)
    (sess / "close_choices.txt").unlink(missing_ok=True)
    check("…but the ground truth doesn't (discarded)", same() and not copies())

    # … and with Save as new on that close: the window then shows the new
    # session, but darktable's Lua still reads the folder it chose
    UI.apply_mode = UI.CLOSE_DIALOG = UI.CLOSE_DIALOG_AUTOCONFIRM = True
    UI.CLOSE_APPLY_DEFAULT = True
    o_i = QtWidgets.QMessageBox.information
    QtWidgets.QMessageBox.information = staticmethod(lambda *a, **k: None)
    try:
        ui = UI(str(sess))
        edit(ui, 7.25)
        ui._ask_unsaved_gt = lambda: "save"
        ui._gt_new_session_dialog = lambda *a: ("gt_ro_applied",
                                                ["crop", "film_base", "look"])
        ui.root.close()
    finally:
        QtWidgets.QMessageBox.information = o_i
        for k, v in attrs.items():
            if v is None:
                delattr(UI, k) if k in UI.__dict__ else None
            else:
                setattr(UI, k, v)
    applied = roll / "gt_ro_applied"
    check("Save as new while applying: the hand-off still lands in the chosen "
          "folder, not the new session",
          applied.is_dir() and (sess / "applied_results.txt").is_file()
          and (sess / "close_choices.txt").is_file()
          and not (applied / "applied_results.txt").exists()
          and not (applied / "close_choices.txt").exists())
    (sess / "applied_results.txt").unlink(missing_ok=True)
    (sess / "close_choices.txt").unlink(missing_ok=True)
    shutil.rmtree(applied, ignore_errors=True)
    shutil.rmtree(saved)
    shutil.rmtree(sess)


def test_debug_ui_orientation(tmp):
    """The window's orientation marking reaches the ground truth: your turn is
    saved as a marking + in the record of what the screen showed, darktable's
    own turn is the approved one for an untouched frame."""
    print("debug UI: orientation marking -> ground truth:")
    from PySide6 import QtWidgets
    import debug_ui
    from common import orientation as ori
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    rolls = Path(tmp) / "UR"
    roll = rolls / "2604-05-2"
    sess = roll / "gt_orient"
    shutil.copytree(roll / "gt_ui", sess)
    stems = sorted(p.name[:-len("_debug_nega.json")] for p in sess.glob("*_debug_nega.json"))
    _write_orientation_state(sess, [(stems[0], 1, 1), (stems[1], 1, 4),
                                    (stems[2], 1, 1)])
    sess_bytes = {p.name: p.read_bytes() for p in sess.iterdir()}
    saved = (agr.ROLLS_DIR, rqt.ROLLS_DIR)
    agr.ROLLS_DIR, rqt.ROLLS_DIR = rolls, rolls
    o_i, o_c = QtWidgets.QMessageBox.information, QtWidgets.QMessageBox.critical
    errors = []
    QtWidgets.QMessageBox.information = staticmethod(lambda *a, **k: None)
    QtWidgets.QMessageBox.critical = staticmethod(lambda *a, **k: errors.append(a[2]))
    ui = debug_ui.NegadoctorDebugUI(str(sess))
    new = roll / "gt_orient_new"
    try:
        by = {im["stem"]: im for im in ui.images}
        i0, i1 = by[stems[0]], by[stems[1]]
        check("darktable's turn is read from the session's state file",
              ui._auto_turn(i1) == ori.CW and ui._turn_of(i1) == ori.CW
              and ui._turn_of(i0) == ori.NONE)
        check("opened, nothing changed", not ui._gt_changed())
        ui._set_turn(i1, ori.CW)
        check("turning a frame to darktable's own turn is no marking",
              ui.annotations[stems[1]].get("orientation") is None and not ui._gt_changed())
        ui._set_turn(i0, ori.CW)
        ann0 = json.loads((Path(ui.session_dir) / f"{stems[0]}_annotations.json").read_text())
        check("your turn is saved: the marking + the record of the screen",
              ann0.get("orientation") == {"auto": ori.NONE, "corrected": ori.CW}
              and ann0["shown"].get("orientation") == ori.CW, ann0.get("orientation"))
        check("…and is an unsaved edit of the read-only session", ui._gt_changed())
        ui._gt_new_session_dialog = lambda r, o, rev: (
            new.name, ["crop", "film_base", "look", "orientation"])
        ok = ui._save_as_new_gt_session()
        got = rqt._load_gt_orientation(sorted(roll.rglob("*_annotations.json")))
        check("Save as new (orientation ticked): yours, darktable's, as exported",
              ok and not errors
              and {s: (g["turn"], g["marked"]) for s, g in got.items()}
              == {stems[0]: (ori.CW, True), stems[1]: (ori.CW, False),
                  stems[2]: (ori.NONE, False)}
              and all(g["session"] == new.name for g in got.values()), (got, errors))
        check("every frame's record says how it was shown",
              [json.loads((new / f"{s}_annotations.json").read_text())["shown"]
               .get("orientation") for s in stems] == [ori.CW, ori.CW, ori.NONE])
    finally:
        agr.ROLLS_DIR, rqt.ROLLS_DIR = saved
        QtWidgets.QMessageBox.information, QtWidgets.QMessageBox.critical = o_i, o_c
        ui.root.close()
    check("the opened session never changed",
          {p.name: p.read_bytes() for p in sess.iterdir()} == sess_bytes)
    shutil.rmtree(new, ignore_errors=True)
    shutil.rmtree(sess)


def test_debug_ui_orientation_suggestion(tmp):
    """The orientation model's suggestion (specs/11) is the frame's automatic
    turn when darktable shows none: shown, overridable, flagged when unsure,
    and — untouched — the approved turn of a saved session."""
    print("debug UI: the orientation model's suggestion:")
    from PySide6 import QtWidgets
    import debug_ui
    from common import orientation as ori
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    rolls = Path(tmp) / "UR"
    roll = rolls / "2604-05-2"
    sess = roll / "gt_sugg"
    shutil.copytree(roll / "gt_ui", sess)
    stems = sorted(p.name[:-len("_debug_nega.json")] for p in sess.glob("*_debug_nega.json"))
    # darktable turns only the third frame (clockwise)
    _write_orientation_state(sess, [(stems[0], 1, 1), (stems[1], 1, 1),
                                    (stems[2], 1, 4)])
    sugg = {stems[0]: {"quarters": 3, "turn": ori.CCW, "p": [0.02, 0.0, 0.0, 0.98],
                       "conf": 0.98, "flag": False, "model_ref": "m"},
            stems[1]: {"quarters": 3, "turn": ori.CCW, "p": [0.45, 0.0, 0.0, 0.55],
                       "conf": 0.55, "flag": True, "model_ref": "m"},
            stems[2]: {"quarters": 3, "turn": ori.CCW, "p": [0.0, 0.0, 0.0, 1.0],
                       "conf": 1.0, "flag": False, "model_ref": "m"}}
    for s, o in sugg.items():
        p = sess / f"{s}_debug_nega.json"
        p.write_text(json.dumps(dict(json.loads(p.read_text()), orientation_nn=o)))
    saved = (agr.ROLLS_DIR, rqt.ROLLS_DIR)
    agr.ROLLS_DIR, rqt.ROLLS_DIR = rolls, rolls
    o_i, o_c = QtWidgets.QMessageBox.information, QtWidgets.QMessageBox.critical
    errors = []
    QtWidgets.QMessageBox.information = staticmethod(lambda *a, **k: None)
    QtWidgets.QMessageBox.critical = staticmethod(lambda *a, **k: errors.append(a[2]))
    ui = debug_ui.NegadoctorDebugUI(str(sess))
    new = roll / "gt_sugg_new"
    try:
        by = {im["stem"]: im for im in ui.images}
        i0, i1, i2 = (by[s] for s in stems)
        check("the suggestion is the automatic turn where darktable shows none; "
              "darktable's own turn wins over it",
              (ui._turn_of(i0), ui._turn_of(i1), ui._turn_of(i2))
              == (ori.CCW, ori.CCW, ori.CW),
              (ui._turn_of(i0), ui._turn_of(i1), ui._turn_of(i2)))
        check("only the unsure suggestion is flagged (strip caption + mark)",
              [ui._orientation_unsure(i) for i in (i0, i1, i2)] == [False, True, False]
              and "⟳?" in ui.thumb_row_text(i1) and "⟳?" not in ui.thumb_row_text(i0)
              and ui.thumb_row_mark(i1) == "#ffaa44")
        ui.current_idx = ui.images.index(i0)
        ui._next_orientation_to_check()
        check("O jumps to it", ui.images[ui.current_idx] is i1, ui.current_idx)
        ui._set_turn(i0, ori.CCW)
        check("turning a frame to the suggestion is no marking",
              ui.annotations[stems[0]].get("orientation") is None and not ui._gt_changed())
        ui._set_turn(i1, ori.NONE)
        check("rejecting it is your marking (as exported), and the flag goes",
              ui.annotations[stems[1]].get("orientation") == ori.NONE
              and not ui._orientation_unsure(i1) and ui._turn_of(i1) == ori.NONE)
        ui._gt_new_session_dialog = lambda r, o, rev: (
            new.name, ["crop", "film_base", "look", "orientation"])
        ok = ui._save_as_new_gt_session()
        got = rqt._load_gt_orientation(sorted(roll.rglob("*_annotations.json")))
        check("Save as new: the untouched suggestion is approved, your rejection "
              "kept, darktable's turn kept",
              ok and not errors
              and {s: (g["turn"], g["marked"]) for s, g in got.items()}
              == {stems[0]: (ori.CCW, False), stems[1]: (ori.NONE, True),
                  stems[2]: (ori.CW, False)}, (got, errors))
    finally:
        agr.ROLLS_DIR, rqt.ROLLS_DIR = saved
        QtWidgets.QMessageBox.information, QtWidgets.QMessageBox.critical = o_i, o_c
        ui.root.close()
    shutil.rmtree(new, ignore_errors=True)
    shutil.rmtree(sess)


def test_debug_ui_banding_update(tmp):
    """2026-12-16, the user (roll 2208-1): "when I open GT for it, I see the new
    algo is not applied … I want to open that GT and apply todays banding fixes
    for it and save the new GT and then participate in calibration". A saved
    session of a film-scanner roll keeps the banding fix it was saved with; one
    older than today's says so, and Ground truth → Update scanner banding fix
    re-runs the analysis under the session's own preset (today's fix comes with
    it) keeping the approved picture as your overrides; Save as new keeps it,
    and the calibration loaders read the fix each frame was shown with."""
    print("debug UI: a GT session's scanner-banding fix brought up to date:")
    from PySide6 import QtWidgets
    import banding_pattern as bpat
    import debug_ui
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    roll = Path(tmp) / "UR" / "2604-05-2"
    sess = roll / "gt_banding"
    shutil.copytree(roll / "gt_ui", sess)
    # a film-scanner roll's session saved with an older fix (no version stamp)
    old_roll = {"bands": [], "frames": 3, "corrected": 0, "healed": [], "skipped": {}}
    for p in sess.glob("*_debug_nega.json"):
        d = json.loads(p.read_text())
        p.write_text(json.dumps(dict(d, banding_roll=old_roll)))
    # today's code re-derives one frame's approved look a little differently
    # from its saved record (2208-1: the main stripe's preview moved): the
    # record is what you approved
    anns = sorted(sess.glob("*_annotations.json"))
    a0 = json.loads(anns[0].read_text())
    check("(set-up) the session's frames carry their shown records",
          all("shown" in json.loads(p.read_text()) for p in anns))
    a0["shown"]["params"]["gamma"] += 0.25
    anns[0].write_text(json.dumps(a0))
    sess_bytes = {p.name: p.read_bytes() for p in sess.iterdir()}
    scan = Path(tmp) / "scans_banding" / "x.tif"
    scan.parent.mkdir(exist_ok=True)
    scan.write_bytes(b"not read")
    o_i = QtWidgets.QMessageBox.information
    QtWidgets.QMessageBox.information = staticmethod(lambda *a, **k: None)
    ui = debug_ui.NegadoctorDebugUI(str(sess))
    try:
        why = ui._banding_outdated()
        check("an older fix than today's is noticed", bool(why), why)
        ui._note_banding_outdated()
        check("…and the info text says how to update it",
              "Update scanner banding fix" in ui._get_info_text(),
              ui._get_info_text()[:160])
        calls = []
        ui._start_reanalysis = lambda *a, **k: calls.append((a, k))
        ui._scanner_sources = lambda: None
        ui._update_banding_fix(confirm=False)
        check("a camera roll: nothing to update",
              not calls and "camera scan" in ui._get_info_text())
        stems = [im["stem"] for im in ui.images]
        ui._scanner_sources = lambda: {s: str(scan) for s in stems[1:]}
        ui._update_banding_fix(confirm=False)
        check("a frame without its scanner file: refused (its fix would be lost)",
              not calls and stems[0] in ui._get_info_text(), ui._get_info_text()[:160])
        ui._scanner_sources = lambda: {s: str(scan) for s in stems}
        ui._confirm_update_banding = lambda label: False
        ui._update_banding_fix()
        check("…asked first: No = nothing runs", not calls)
        label = ui._current_preset_label
        ovr = ui._approved_base_override()
        ui._update_banding_fix(confirm=False)
        check("the update re-runs the session's OWN preset on the approved film base",
              len(calls) == 1 and calls[0][0] == (label,)
              and calls[0][1].get("base_override") == ovr
              and calls[0][1].get("intent") == "banding"
              and "banding" in calls[0][1].get("message", ""), calls)
        # a frame you edit in this window before the update: your edit counts
        s1 = stems[1]
        ui.annotations[s1]["print_overrides"]["black"] = (
            ui._shown_params_of([ui.images[1]], "t")[s1]["black"] + 0.02)
        ui._auto_save(s1)
        before = _picture(ui)
        want = {}
        for im in ui.images:
            s = im["stem"]
            rec = json.loads((sess / f"{s}_annotations.json").read_text())["shown"]
            want[s] = before[s][0] if s == s1 else rec["params"]
        # what that re-analysis gives: new auto values + today's fix
        new = _changed_analysis(ui.images, base_override=ovr)
        today = dict(old_roll, version=bpat.VERSION)
        for im in new:
            im["banding_roll"] = today
        ui._apply_reanalysis_result(new, label, intent="banding")
        after = _picture(ui)
        same = debug_ui.NegadoctorDebugUI._same_param
        check("the look you approved: the saved record on frames you haven't "
              "edited, your edit on the one you have",
              all(after[s][0].keys() == want[s].keys()
                  and all(same(after[s][0][k], want[s][k]) for k in want[s])
                  for s in want)
              and same(after[stems[0]][0]["gamma"], before[stems[0]][0]["gamma"] + 0.25),
              {s: (after[s][0]["gamma"], want[s]["gamma"]) for s in want})
        check("…crops and vignette unchanged",
              all(after[s][1:] == before[s][1:] for s in before))
        check("…the fix is today's now",
              ui._banding_outdated() is None
              and all(im["banding_roll"].get("version") == bpat.VERSION
                      for im in ui.images))
        check("…the info text says what happened",
              ui._get_info_text().startswith("Scanner-banding fix updated"),
              ui._get_info_text()[:160])
        check("…and it is an unsaved change (closing asks)", ui._gt_changed())
        ui._gt_new_session_dialog = lambda *a: ("gt_banding2",
                                                ["crop", "film_base", "look"])
        check("(Save as new)", ui._save_as_new_gt_session())
    finally:
        try:
            ui.root.close()
        finally:
            QtWidgets.QMessageBox.information = o_i
    new_sess = roll / "gt_banding2"
    check("the opened session never changed (read-only)",
          {p.name: p.read_bytes() for p in sess.iterdir()} == sess_bytes)
    check("the new session carries today's fix",
          all(json.loads(p.read_text())["banding_roll"].get("version") == bpat.VERSION
              for p in new_sess.glob("*_debug_nega.json")))
    # the calibration loaders: the fix each frame was SHOWN with, at your strength
    s0 = sorted(p.name[:-len("_debug_nega.json")]
                for p in new_sess.glob("*_debug_nega.json"))[0]
    check("rqt.session_banding: the stored fix + its version",
          rqt.session_banding(new_sess, s0) == {"bands": None, "version": bpat.VERSION})
    dbg = new_sess / f"{s0}_debug_nega.json"
    d = json.loads(dbg.read_text())
    d["banding"] = [{"pos": 1.0, "pattern": {"strength": 1.0, "corr": "x"}}]
    dbg.write_text(json.dumps(d))
    ann = json.loads((new_sess / f"{s0}_annotations.json").read_text())
    ann["banding_strength"] = 0.5
    got = rqt.session_banding(new_sess, s0, ann)
    check("…with your strength of the faint bands (as the debug UI shows them)",
          got["bands"][0]["pattern"]["strength"] == 0.5
          and d["banding"][0]["pattern"]["strength"] == 1.0, got)
    d.pop("banding_roll")
    dbg.write_text(json.dumps(d))
    check("…None on a camera roll (no banding_roll)",
          rqt.session_banding(new_sess, s0) is None)
    shutil.rmtree(new_sess)
    shutil.rmtree(sess)


def main():
    sys.stdout.reconfigure(errors="replace")
    import debug_ui
    with tempfile.TemporaryDirectory() as tmp:
        # working copies of the saved sessions the tests open stay in tmp, and a
        # window closed with unsaved edits discards them unless a test says else
        agr.WORK_ROOT = Path(tmp) / "work"
        debug_ui.NegadoctorDebugUI.GT_UNSAVED_CHOICE = "discard"
        debug_ui.NegadoctorDebugUI.GT_RECOVER_CHOICE = False
        test_working_copy(tmp)
        test_save(tmp)
        test_manager_gt_tab(tmp)
        test_legacy_then_saved(tmp)
        test_film_base_only(tmp)
        test_orientation_files(tmp)
        test_new_session_files(tmp)
        test_debug_ui_command(tmp)
        test_debug_ui_new_session(tmp)      # re-opens test_debug_ui_command's roll
        test_debug_ui_gt_frozen(tmp)        # …and copies its gt_ui session
        test_debug_ui_shown_record(tmp)     # …and again
        test_debug_ui_gone_model(tmp)       # …and again
        test_debug_ui_read_only(tmp)        # …and again
        test_debug_ui_orientation(tmp)      # …and again
        test_debug_ui_orientation_suggestion(tmp)   # …and again
        test_debug_ui_banding_update(tmp)   # …and again
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        sys.exit(1)
    print("ALL ADD-GT-ROLL TESTS PASSED")


if __name__ == "__main__":
    main()
