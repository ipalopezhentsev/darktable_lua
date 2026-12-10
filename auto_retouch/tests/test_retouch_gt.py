"""retouch_gt: the dust ground truth (the `shown` record), the outcome score and
the debug UI's Save as ground-truth roll…  Fixture-free (synthetic frames in a
temp folder; the real rolls folder is never touched).

  * the record: normalized, round-trips to the same spots;
  * the score (a test for the test): the ground truth against itself = 0; no
    brushes = every speck left; an equally good heal from another flat source
    ~ 0; a stray brush on a flat patch ~ 0, on detail = one false positive; the
    same scene at twice the size gives the same counts (resolution-free);
  * the loaders: the newest dust session wins, an untouched frame without a
    record is approved as detected, an edited one without a record is left out;
  * the debug UI: Save as ground-truth roll… refuses while detection runs, then
    writes the roll (JPEGs linked, manifest reviewed: dust) with each frame's
    record = what the screen shows (a false positive gone, a hand-added dust
    in), and calibration's loader reads exactly that back;
  * same_picture (which brushes of two sets heal to the same picture) and the
    debug UI's two ways a re-detect keeps a ground-truth frame's result: by the
    healed picture (default) or brush by brush, a switch re-matching unedited
    frames from the original approved set;
  * the healed preview (V): the canvas shows the frame healed with the brushes
    darktable gets on apply, re-healed after an edit (a false positive's speck
    comes back, a hand-added dust is healed), the original when off.

Run: uv run python auto_retouch/tests/test_retouch_gt.py
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

TESTS = Path(__file__).resolve().parent
PKG = TESTS.parent
REPO = PKG.parent
sys.path[:0] = [str(PKG), str(TESTS), str(REPO)]

import retouch_gt as rg                     # noqa: E402
from common import gt_store as gs          # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(name)


# ---------------------------------------------------------------- a scene

def scene(scale=1, seed=0):
    """A 600x400 (x scale) gray frame: soft shading + grain, a band of fine
    stripes (detail) and 4 bright specks on flat areas. Returns (gray float32,
    gt spots healing the specks, a flat point, a point on the stripes)."""
    w, h = 600 * scale, 400 * scale
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = 90 + 40 * xx / w + 20 * yy / h
    img += cv2.GaussianBlur(rng.normal(0, 3, (h, w)).astype(np.float32), (0, 0), 0.6 * scale)
    band = (yy > 280 * scale) & (yy < 360 * scale)
    img[band] += 35 * np.sign(np.sin(xx[band] / (2.0 * scale)))
    spots = []
    for cx, cy in ((100, 80), (250, 150), (400, 90), (520, 200)):
        cv2.circle(img, (cx * scale, cy * scale), 3 * scale, 240.0, -1)
        spots.append({"kind": "dot", "cx": float(cx * scale), "cy": float(cy * scale),
                      "brush_radius_px": 6.0 * scale, "src_cx": float((cx + 30) * scale),
                      "src_cy": float(cy * scale),
                      # the detector's own fields (the window's report reads them)
                      "radius_px": 3.0 * scale, "area": 28 * scale * scale,
                      "contrast": 120.0, "texture": 2.0, "excess_sat": 0.0})
    return img.astype(np.float32), spots, (330 * scale, 230 * scale), (300 * scale, 320 * scale)


def brush(pt, scale, src_dx=30):
    return {"kind": "dot", "cx": float(pt[0]), "cy": float(pt[1]),
            "brush_radius_px": 6.0 * scale, "src_cx": float(pt[0]),
            "src_cy": float(pt[1] - 60 * scale)}


# ---------------------------------------------------------------- tests

def test_record():
    print("the shown record")
    _g, spots, _f, _d = scene()
    spots.append({"kind": "stroke", "path": [[10.0, 20.0], [50.5, 40.25], [90.0, 30.0]],
                  "cx": 10.0, "cy": 20.0, "brush_radius_px": 3.5,
                  "src_cx": 10.0, "src_cy": 60.0})
    rec = rg.shown_record(spots, 600, 400)
    check("normalized: positions as frame fractions, radius as a short-side fraction",
          rec["size"] == [600, 400] and abs(rec["spots"][0]["x"] - 100 / 600) < 1e-7
          and abs(rec["spots"][0]["r"] - 6 / 400) < 1e-7)
    back = rg.spots_from_record(rec, 600, 400)
    worst = max(max(abs(a.get(k, 0) - b.get(k, 0)) for k in ("cx", "cy", "brush_radius_px",
                                                              "src_cx", "src_cy"))
                for a, b in zip(spots, back))
    worst = max(worst, float(np.abs(np.asarray(spots[-1]["path"]) - back[-1]["path"]).max()))
    check("round trip gives the same spots", worst < 1e-3, f"worst {worst:.2g} px")
    back2 = rg.spots_from_record(rec, 1200, 800)
    check("... and the same spots at twice the size",
          abs(back2[0]["cx"] - 200) < 1e-3 and abs(back2[0]["brush_radius_px"] - 12) < 1e-3)


def test_score():
    print("the outcome score (a test for the test)")
    for scale in (1, 2):
        gray, gt, flat, detail = scene(scale)
        truth = rg.FrameTruth(gray, gt)
        tag = f"x{scale}"
        same = rg.score_frame(truth, gt)
        check(f"{tag}: the ground truth against itself = 0", same["score"] == 0.0, same)
        none = rg.score_frame(truth, [])
        check(f"{tag}: no brushes = every speck left", none["n_missed"] == 4
              and none["left"] > 4 * (rg.VISIBLE_LEVEL - rg.TOLERANCE_LEVEL), none)
        alt = [dict(s, src_cx=s["cx"], src_cy=s["cy"] - 40 * scale) for s in gt]
        a = rg.score_frame(truth, alt)
        check(f"{tag}: an equally good heal from another flat source ~ 0",
              a["n_missed"] == 0 and a["n_fp"] == 0 and a["score"] < 0.1 * none["score"], a)
        f = rg.score_frame(truth, gt + [brush(flat, scale)])
        check(f"{tag}: a stray brush on a flat patch ~ 0", f["n_fp"] == 0
              and f["lost"] < rg.VISIBLE_LEVEL, f)
        d = rg.score_frame(truth, gt + [brush(detail, scale)])
        check(f"{tag}: a stray brush on detail = a false positive",
              d["n_fp"] == 1 and d["lost"] > rg.VISIBLE_LEVEL and d["n_missed"] == 0, d)
        part = rg.score_frame(truth, gt[1:])
        check(f"{tag}: one speck not healed = one missed", part["n_missed"] == 1
              and part["n_fp"] == 0, part)


def _write_frame(folder, stem, spots, w=600, h=400, ann=None):
    (folder / f"{stem}{rg.DBG}").write_text(json.dumps(
        {"stem": stem, "image_path": "", "width": w, "height": h,
         "detected": spots, "rejected": []}))
    if ann is not None:
        (folder / f"{stem}{rg.ANN}").write_text(json.dumps(ann))


def smooth_scene(scale=1):
    """scene() without the grain: a linear shading, the 4 specks, the stripes.
    A heal from any flat source restores the shading exactly here, so two
    different heals of one speck ARE the same picture."""
    w, h = 600 * scale, 400 * scale
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = 90 + 40 * xx / w + 20 * yy / h
    band = (yy > 280 * scale) & (yy < 360 * scale)
    img[band] += 35 * np.sign(np.sin(xx[band] / (2.0 * scale)))
    _g, gt, flat, detail = scene(scale)
    for s in gt:
        cv2.circle(img, (int(s["cx"]), int(s["cy"])), 3 * scale, 240.0, -1)
    return img.astype(np.float32), gt, flat, detail


def test_same_picture():
    print("same_picture: which brushes of two sets heal to the same picture")
    for scale in (1, 2):
        tag = f"x{scale}"
        gray, gt, flat, detail = smooth_scene(scale)
        everyone = set(range(len(gt)))
        check(f"{tag}: a set against itself: every brush", rg.same_picture(gray, gt, gt)
              == (everyone, everyone))
        alt = [dict(s, src_cx=s["cx"], src_cy=s["cy"] - 40 * scale) for s in gt]
        check(f"{tag}: every speck healed from another flat source: the same picture",
              rg.same_picture(gray, gt, alt) == (everyone, everyone),
              rg.same_picture(gray, gt, alt))
        a, b = rg.same_picture(gray, gt, gt[1:])
        check(f"{tag}: a speck left: its brush differs, the rest the same",
              a == everyone - {0} and b == {0, 1, 2}, (a, b))
        a, b = rg.same_picture(gray, gt, gt + [brush(detail, scale)])
        check(f"{tag}: a brush on detail differs, the specks the same",
              a == everyone and b == everyone, (a, b))
        noop = dict(brush(flat, scale), src_cx=float(flat[0]), src_cy=float(flat[1]))
        a, b = rg.same_picture(gray, gt, gt + [noop])
        check(f"{tag}: a brush that heals nothing: the same (nothing to compare)",
              a == everyone and b == everyone | {len(gt)}, (a, b))
        g2, gt2, _f, _d = scene(scale)
        check(f"{tag}: with grain, a set against itself: every brush",
              rg.same_picture(g2, gt2, gt2) == (everyone, everyone))


def test_loaders(tmp):
    print("the loaders")
    rolls = tmp / "rolls"
    roll = rolls / "2604-05-2"
    _g, gt, _f, _d = scene()
    old, new = roll / "gt_2099-01-01_0000", roll / "gt_2099-01-02_0000"
    for sess, n in ((old, 2), (new, 3)):
        sess.mkdir(parents=True)
        _write_frame(sess, "DSC_0001", gt[:n],
                     ann={"stem": "DSC_0001", "shown": rg.shown_record(gt[:n], 600, 400)})
        _write_frame(sess, "DSC_0002", gt, ann={"stem": "DSC_0002"})
        _write_frame(sess, "DSC_0003", gt, ann={"stem": "DSC_0003",
                                                "missed_dust": [{"cx": 5, "cy": 5}]})
        (sess / gs.MANIFEST).write_text(json.dumps({"reviewed": ["dust"]}))
    cv2.imwrite(str(roll / "DSC_0001.jpg"), np.zeros((400, 600), np.uint8))
    check("the roll is found", [d.name for d in rg.gt_rolls(rolls)] == ["2604-05-2"])
    fr = {f["stem"]: f for f in rg.gt_frames(roll)}
    check("the newest dust session wins", fr["DSC_0001"]["session"] == new.name
          and len(fr["DSC_0001"]["spots"]) == 3)
    check("an untouched frame without a record: approved as detected",
          not fr["DSC_0002"]["recorded"] and len(fr["DSC_0002"]["spots"]) == 4)
    check("an edited frame without a record is left out", "DSC_0003" not in fr)
    check("a missing export shows as image None",
          fr["DSC_0001"]["image"] is not None and fr["DSC_0002"]["image"] is None)


def test_debug_ui(tmp):
    print("debug UI: Save as ground-truth roll…")
    from PySide6 import QtWidgets
    import debug_ui
    sess = tmp / "darktable_autoretouch_x"
    sess.mkdir()
    gray, gt, _f, _d = scene()
    stems = ["DSC_0001", "DSC_0002"]
    for st in stems:
        cv2.imwrite(str(sess / f"{st}.jpg"), np.clip(gray, 0, 255).astype(np.uint8))
        _write_frame(sess, st, gt)
    (sess / "source_paths.txt").write_text(
        "".join(f"{st}|D:/Photo/Film/2026/2604-05-2/{st}.NEF\n" for st in stems))
    (sess / "transform_params.txt").write_text(
        "".join(f"{st}|flip=0|crop=0,0,1,1\n" for st in stems))
    rolls = tmp / "ui_rolls"
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    saved_rolls = rg.ROLLS_DIR
    rg.ROLLS_DIR = rolls
    shown, errors = [], []
    o_i, o_c = QtWidgets.QMessageBox.information, QtWidgets.QMessageBox.critical
    QtWidgets.QMessageBox.information = staticmethod(lambda *a, **k: shown.append(a[2]))
    QtWidgets.QMessageBox.critical = staticmethod(lambda *a, **k: errors.append(a[2]))
    ui = debug_ui.DustDebugUI(str(sess))
    asked = []
    ui._gt_roll_dialog = lambda guess: asked.append(guess) or ("2604-05-2", "gt_test")
    try:
        ui.images[1]["_detect_pending"] = True
        ui._save_as_gt_roll()
        check("refused while a frame is still being detected",
              shown and "detection is still running" in shown[-1]
              and not (rolls / "2604-05-2").exists(), shown[-1:])
        ui.images[1]["_detect_pending"] = False
        a0 = ui.annotations[stems[0]]
        a0["false_positives"].add(0)                      # not dust
        a0["missed_dust"].append({"cx": 330.0, "cy": 230.0, "brush_radius_px": 5.0,
                                  "src_cx": 330.0, "src_cy": 190.0})
        ui._auto_save(stems[0])
        on_disk = json.loads((sess / f"{stems[0]}{rg.ANN}").read_text())
        check("every annotation save records what the screen shows",
              len(on_disk.get("shown", {}).get("spots", [])) == 4)
        ui._save_as_gt_roll()
        out = rolls / "2604-05-2" / "gt_test"
        check("the dialog was offered the roll from source_paths.txt",
              asked == ["2604-05-2"], asked)
        check("no error box", not errors, errors)
        man = json.loads((out / gs.MANIFEST).read_text()) if out.is_dir() else {}
        check("the session: manifest reviewed dust, 1 edited frame",
              man.get("reviewed") == ["dust"] and man.get("edited") == 1, man)
        check("the JPEGs are in the roll folder",
              all((rolls / "2604-05-2" / f"{st}.jpg").is_file() for st in stems))
        fr = {f["stem"]: f for f in rg.gt_frames(rolls / "2604-05-2")}
        s0 = fr[stems[0]]["spots"]
        check("frame 1's ground truth = detections - the false positive + the hand dust",
              len(s0) == 4 and all(abs(s["cx"] - gt[0]["cx"]) > 1 for s in s0)
              and any(abs(s["cx"] - 330) < 1e-3 and abs(s["src_cy"] - 190) < 1e-3
                      for s in s0), [(round(s["cx"]), round(s["cy"])) for s in s0])
        check("frame 2 (untouched) = its detections, recorded",
              fr[stems[1]]["recorded"] and len(fr[stems[1]]["spots"]) == 4)
        ui._save_as_gt_roll()
        check("a second save under the same name is refused",
              errors and "exists already" in errors[-1], errors[-1:])
    finally:
        rg.ROLLS_DIR = saved_rolls
        QtWidgets.QMessageBox.information, QtWidgets.QMessageBox.critical = o_i, o_c
        ui.root.close()


ROLL = "2604-05-2"


def _stroke(path, r=4.5, src_dy=-50.0):
    """A detected thread (the detector's fields, so the window's report works)."""
    return {"kind": "stroke", "path": [[float(x), float(y)] for x, y in path],
            "cx": float(path[0][0]), "cy": float(path[0][1]),
            "brush_radius_px": r, "stroke_width_px": 2.0, "length_px": 60.0,
            "radius_px": 1.0, "src_cx": float(path[0][0]),
            "src_cy": float(path[0][1] + src_dy), "area": 40, "contrast": 60.0,
            "texture": 2.0, "excess_sat": 0.0}


def _saved_roll(tmp, rolls):
    """A saved ground-truth session <rolls>/ROLL/gt_base made the way the UI's
    save makes it: 2 frames (JPEGs hard-linked into the roll), frame 1 with a
    false positive, a radius edit, a thread-path edit and a hand-added dust,
    frame 2 untouched and TURNED (flip=6 in the roll's transform_params.txt).
    Returns (session folder, the detections)."""
    sess = tmp / "darktable_autoretouch_ro"
    sess.mkdir()
    gray, gt, _f, _d = scene()
    det = gt + [_stroke([[150, 300], [180, 310], [210, 305]])]
    stems = ["DSC_0001", "DSC_0002"]
    for st in stems:
        cv2.imwrite(str(sess / f"{st}.jpg"), np.clip(gray, 0, 255).astype(np.uint8))
        _write_frame(sess, st, det)
    (sess / "source_paths.txt").write_text(
        "".join(f"{st}|D:/Photo/Film/2026/{ROLL}/{st}.NEF\n" for st in stems))
    (sess / "transform_params.txt").write_text(
        "DSC_0001|flip=0|crop=0,0,1,1\nDSC_0002|flip=6|crop=0.1,0.1,0.9,0.9\n")
    edits = {"stem": "DSC_0001", "false_positives": [det[0]],
             "radius_overrides": [{"spot_idx": 1, "corrected_radius_px": 9.0}],
             "path_overrides": [{"spot_idx": 4,
                                 "path": [[150, 300], [182, 318], [210, 305]]}],
             "missed_dust": [{"cx": 330.0, "cy": 230.0, "brush_radius_px": 5.0,
                              "radius_px": 2.5, "src_cx": 330.0, "src_cy": 190.0}]}
    (sess / f"DSC_0001{rg.ANN}").write_text(json.dumps(edits))
    shown1 = ([dict(det[1], brush_radius_px=9.0), det[2], det[3],
               dict(det[4], path=edits["path_overrides"][0]["path"])]
              + [dict(edits["missed_dust"][0], kind="dot")])
    rg.STORE.save_gt_roll(sess, ROLL, "gt_base", reviewed=["dust"], rolls_dir=rolls,
                          shown={"DSC_0001": rg.shown_record(shown1, 600, 400),
                                 "DSC_0002": rg.shown_record(det, 600, 400)},
                          log=lambda *_a: None)
    return rolls / ROLL / "gt_base", det


def _files(folder):
    return {p.name: p.read_bytes() for p in Path(folder).iterdir() if p.is_file()}


def _keys(spots):
    import debug_ui
    return sorted(debug_ui.DustDebugUI._brush_key(s) for s in spots)


def _pump(app, until, timeout=20.0):
    import time
    t0 = time.time()
    while not until() and time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.01)
    return until()


def test_debug_ui_read_only(tmp):
    print("debug UI: a saved ground-truth session is read-only")
    from PySide6 import QtWidgets
    import debug_ui
    import detect_dust
    rolls, work_root = tmp / "ro_rolls", tmp / "ro_work"
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    saved = (rg.ROLLS_DIR, rg.WORK_ROOT)
    rg.ROLLS_DIR, rg.WORK_ROOT = rolls, work_root
    cls = debug_ui.DustDebugUI
    keep = {k: getattr(cls, k) for k in ("CLOSE_DIALOG", "CLOSE_DIALOG_AUTOCONFIRM",
                                         "CLOSE_APPLY_DEFAULT", "apply_mode",
                                         "GT_UNSAVED_CHOICE", "GT_RECOVER_CHOICE",
                                         "GT_NEW_SESSION_NAME")}
    o_i, o_c = QtWidgets.QMessageBox.information, QtWidgets.QMessageBox.critical
    errors = []
    QtWidgets.QMessageBox.information = staticmethod(lambda *a, **k: None)
    QtWidgets.QMessageBox.critical = staticmethod(lambda *a, **k: errors.append(a[2]))
    o_detect = detect_dust.detect
    uis = []

    def open_ui(path):
        ui = cls(str(path))
        uis.append(ui)
        return ui

    def close(ui, answer=None):
        asked = []
        ui._ask_unsaved_gt = lambda: asked.append(1) or answer
        ui._on_close()
        return asked
    try:
        base, det = _saved_roll(tmp, rolls)
        before = _files(base)

        # 1. view only: a working copy, nothing asked, nothing written
        ui = open_ui(base)
        check("the window edits a working copy in the temp folder",
              ui._gt_source == base.resolve() and Path(ui.session_dir).parent == work_root
              and (Path(ui.session_dir) / gs.WORK_META).is_file(), ui.session_dir)
        check("the title says read-only",
              "read-only" in ui.root.windowTitle() and ROLL in ui.root.windowTitle(),
              ui.root.windowTitle())
        check("the frames' JPEGs come from the roll folder",
              all(Path(im["image_path"]).parent == base.parent for im in ui.images))
        ui._load_image_by_idx(1)
        ui._load_image_by_idx(0)
        work = Path(ui.session_dir)
        asked = close(ui, "cancel")
        check("viewing + navigating, then closing: no question, closed",
              not asked and not ui.alive, asked)
        check("... the session unchanged and the working copy gone",
              _files(base) == before and not work.exists())

        # 2. an edit, then Discard
        ui = open_ui(base)
        ui.annotations["DSC_0002"]["false_positives"].add(2)
        ui._auto_save("DSC_0002")
        check("the saved session is not written by an edit", _files(base) == before)
        asked = close(ui, "cancel")
        check("an edit, closing: asked; Cancel keeps the window", asked and ui.alive)
        asked = close(ui, "discard")
        check("... Discard closes, the session unchanged",
              asked and not ui.alive and _files(base) == before)

        # 3. crash recovery: a dead window's copy holding an edit is offered back
        leftover = rg.STORE.open_working_copy(base, root=work_root)
        a = json.loads((leftover / f"DSC_0002{rg.ANN}").read_text())
        a["false_positives"] = [det[3]]
        (leftover / f"DSC_0002{rg.ANN}").write_text(json.dumps(a))
        meta = gs.work_meta(leftover)
        gs.write_work_meta(leftover, dict(meta, pid=2 ** 30 + 7))      # not running
        cls.GT_RECOVER_CHOICE = True
        ui = open_ui(base)
        cls.GT_RECOVER_CHOICE = None
        check("a crashed window's edits are recovered (and count as unsaved)",
              ui.annotations["DSC_0002"]["false_positives"] == {3} and ui._gt_changed()
              and not leftover.exists(), ui.annotations["DSC_0002"]["false_positives"])
        close(ui, "discard")

        # 4. 'Detect with:' re-detect keeps the approved picture — brush by
        #    brush here (the healed-picture mode: test_detect_with_modes)
        ui = open_ui(base)
        check("a saved session's 'Detect with:' starts at '(as saved)'",
              ui._preset_var.get() == debug_ui.SAVED_PRESET, ui._preset_var.get())
        ui._gt_match_var.set("brush")
        img = ui.images[0]
        approved = ui._final_spots_for_apply(img)
        x_new = dict(det[2], cx=470.0, cy=330.0, src_cx=470.0, src_cy=290.0)
        new = [dict(det[2]), dict(det[1]), dict(det[3], src_cx=det[3]["cx"] - 40.0),
               x_new]                       # det[0] and the thread not detected
        calls = []

        def fake_detect(path, *a, **k):
            calls.append(Path(path).stem)
            spots = copy_spots(new)
            for s in spots:         # the detector's own types: numpy features
                s["area"] = np.int32(s["area"])
                s["contrast"] = np.float32(s["contrast"])
            return spots, [], None, None
        detect_dust.detect = fake_detect
        ui._preset_var.set("(live default)")
        ui._redetect_current()
        ok = _pump(app, lambda: not ui._detecting and not ui._gt_approved)
        ann = ui.annotations["DSC_0001"]
        check("the re-detect landed", ok and img["detected"] == new)
        check("the frame shows exactly the approved brushes",
              _keys(ui._final_spots_for_apply(img)) == _keys(approved))
        check("... as: same spot kept, your radius + a source as overrides, the new "
              "detection a false positive, the hand dust + the thread as missed",
              ann["false_positives"] == {3} and ann["radius_overrides"] == {1: 9.0}
              and set(ann["source_overrides"]) == {2} and len(ann["missed_dust"]) == 1
              and len(ann["missed_strokes"]) == 1,
              {k: ann[k] for k in ("false_positives", "radius_overrides",
                                   "source_overrides")})
        on_disk = json.loads((Path(ui.session_dir) / f"DSC_0001{rg.DBG}").read_text())
        check("the working copy holds the new detections the marking indexes",
              len(on_disk["detected"]) == 4 and _files(base) == before)
        try:        # a false positive is the detector's spot dict, numpy values
            marked = json.loads((Path(ui.session_dir) / f"DSC_0001{rg.ANN}").read_text())
        except ValueError:          # json.dump died half way (2026-12-10)
            marked = {}
        fps = marked.get("false_positives") or []
        check("... and the marking (its false positive's numpy values as numbers)",
              len(fps) == 1 and fps[0].get("area") == x_new["area"]
              and (fps[0]["cx"], fps[0]["cy"]) == (470.0, 330.0), fps)

        # 4b. 'Detect with:' remembers: the saved detections, every detection
        #     made, and a frame reached after a switch is detected with it
        n0 = len(calls)
        ui._preset_var.set(debug_ui.SAVED_PRESET)
        ui._redetect_current()
        ok = _pump(app, lambda: not ui._detecting)
        check("'(as saved)' shows the saved detections again, no detection",
              ok and img["detected"] == det and len(calls) == n0
              and _keys(ui._final_spots_for_apply(img)) == _keys(approved))
        ui._preset_var.set("(live default)")
        ui._redetect_current()
        ok = _pump(app, lambda: not ui._detecting)
        check("back to a preset it detected with: from the cache, no detection",
              ok and img["detected"] == new and len(calls) == n0
              and _keys(ui._final_spots_for_apply(img)) == _keys(approved))
        img2 = ui.images[1]
        approved2 = ui._final_spots_for_apply(img2)
        ui._on_thumb_row_click(1)
        ok = _pump(app, lambda: img2.get("_detected_with") == "(live default)"
                   and not ui._detecting)
        check("a frame reached after the switch is detected with it (its picture "
              "kept)", ok and ui.current_idx == 1 and calls[n0:] == ["DSC_0002"]
              and img2["detected"] == new
              and _keys(ui._final_spots_for_apply(img2)) == _keys(approved2),
              calls[n0:])
        ui._on_thumb_row_click(0)
        _pump(app, lambda: False, timeout=0.5)
        check("... and going back detects nothing", calls[n0:] == ["DSC_0002"]
              and img["detected"] == new, calls[n0:])

        # 4c. a brush a hair off is the same brush (the June baseline's floor vs
        #     today's, 2026-12-10: "RADIUS CORRECTED: 5.0px (detected: 5.0px)";
        #     its threads' sources saved rounded); a mouse-wheel step (10%) or a
        #     source moved by half the radius is an edit
        r0 = float(det[2]["brush_radius_px"])
        probe = {"stem": "probe", "detected": [
            dict(det[2], brush_radius_px=r0 * 1.02, src_cx=det[2]["src_cx"] + 0.02 * r0),
            dict(det[3], brush_radius_px=r0 * 1.10),
            dict(det[1], src_cx=det[1]["src_cx"] + 0.5 * r0)]}
        appr = [dict(det[2], brush_radius_px=r0), dict(det[3], brush_radius_px=r0),
                dict(det[1])]
        pann, pn = ui._gt_keep_approved(probe, appr)
        check("radius 2% + source 2% of it off = the same brush (kept, no override); "
              "a 10% radius / a source half the radius away = your radius / source",
              pn["kept"] == 1 and pn["near"] == 1 and pn["overridden"] == 2
              and pann["radius_overrides"] == {1: r0}
              and pann["source_overrides"] == {2: (det[1]["src_cx"], det[1]["src_cy"])}
              and not pann["false_positives"] and not pann["missed_dust"],
              (pn, pann["radius_overrides"], pann["source_overrides"]))
        same_set = cls._same_brush_sets
        check("... and the brush-set check agrees",
              same_set(probe["detected"][:1], appr[:1])
              and not same_set(probe["detected"][1:2], appr[1:2])
              and not same_set(probe["detected"][2:], appr[2:])
              and not same_set(probe["detected"], appr[:1]))
        check("a radius correction never reads as the same number twice",
              debug_ui._two_sizes(5.0, 5.0081208) == ("5.00", "5.01")
              and debug_ui._two_sizes(9.0, 6.0) == ("9.0", "6.0"),
              (debug_ui._two_sizes(5.0, 5.0081208), debug_ui._two_sizes(9.0, 6.0)))

        # 5. Save as new: a new session, the old one unchanged
        cls.GT_NEW_SESSION_NAME = "gt_new"
        asked = close(ui, "save")
        cls.GT_NEW_SESSION_NAME = None
        new_sess = rolls / ROLL / "gt_new"
        man = json.loads((new_sess / gs.MANIFEST).read_text()) if new_sess.is_dir() else {}
        check("closing with edits → Save as new writes a new session",
              asked and not ui.alive and man.get("from") == f"{ROLL}/gt_base"
              and man.get("reviewed") == ["dust"], man)
        check("... the opened session unchanged", _files(base) == before)
        fr = {f["stem"]: f for f in rg.gt_frames(rolls / ROLL)}
        got = sorted((s["kind"], round(s["brush_radius_px"], 3),
                      round(s.get("cx", 0), 3), round(s.get("src_cy", 0), 3))
                     for s in fr["DSC_0001"]["spots"])
        want = sorted((s.get("kind", "dot"), round(s["brush_radius_px"], 3),
                       round(s.get("cx", s.get("path", [[0]])[0][0]), 3),
                       round(s.get("src_cy", 0), 3)) for s in approved)
        check("... and its ground truth for the re-detected frame = the approved "
              "picture", fr["DSC_0001"]["session"] == "gt_new" and got == want)
        check("no error box", not errors, errors)

        # 6. Apply From Folder on a saved session: the hand-off files go to the
        #    folder Lua reads, with the roll's transforms
        cls.CLOSE_DIALOG = cls.CLOSE_DIALOG_AUTOCONFIRM = True
        cls.CLOSE_APPLY_DEFAULT = cls.apply_mode = True
        ui = open_ui(base)
        tp = ui._folder_file("transform_params.txt")
        check("the roll folder's transform_params.txt is found",
              tp is not None and Path(tp).parent == base.parent, tp)
        close(ui, "cancel")
        res = base / "dust_results.txt"
        check("dust_results.txt + close_choices.txt land in the saved session",
              res.is_file() and (base / "close_choices.txt").is_file()
              and not ui.alive)
        t = detect_dust.parse_transform_params(tp)["DSC_0002"]
        turned = detect_dust.generate_xmp_data_for_spots(
            det, 600, 400, flip=t["flip"], crop=t["crop"])["brushes"][0]["mask_points"]
        flat = detect_dust.generate_xmp_data_for_spots(
            det, 600, 400)["brushes"][0]["mask_points"]
        txt = res.read_text() if res.is_file() else ""
        check("frame 2 is healed through its turn + crop (the roll's transforms)",
              t["flip"] == 6 and turned in txt and flat not in txt, t)
        for f in ("dust_results.txt", "close_choices.txt"):
            (base / f).unlink(missing_ok=True)
        check("... and the session files otherwise unchanged", _files(base) == before)
        ui = open_ui(base)                  # an edit kept by Save as new on close
        ui.annotations["DSC_0002"]["false_positives"].add(1)
        ui._auto_save("DSC_0002")
        cls.GT_NEW_SESSION_NAME = "gt_apply"
        close(ui, "save")
        cls.GT_NEW_SESSION_NAME = None
        applied = rolls / ROLL / "gt_apply"
        check("Save as new while applying: the hand-off still lands in the folder "
              "darktable chose, not the new session",
              applied.is_dir() and (base / "dust_results.txt").is_file()
              and not (applied / "dust_results.txt").exists()
              and not (applied / "close_choices.txt").exists())
        for f in ("dust_results.txt", "close_choices.txt"):
            (base / f).unlink(missing_ok=True)
        check("no working copy left behind",
              not work_root.exists() or not any(work_root.iterdir()))
    finally:
        detect_dust.detect = o_detect
        rg.ROLLS_DIR, rg.WORK_ROOT = saved
        for k, v in keep.items():
            setattr(cls, k, v)
        QtWidgets.QMessageBox.information, QtWidgets.QMessageBox.critical = o_i, o_c
        for ui in uis:
            if ui.alive:
                ui._ask_unsaved_gt = lambda: "discard"
                ui._on_close()


def test_detect_with_modes(tmp):
    print("debug UI: a re-detect keeps the approved result — by the healed "
          "picture or brush by brush")
    import copy
    from PySide6 import QtWidgets
    import debug_ui
    import detect_dust
    tmp = tmp / "modes"
    tmp.mkdir()
    rolls, work_root = tmp / "rolls", tmp / "work"
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    saved = (rg.ROLLS_DIR, rg.WORK_ROOT)
    rg.ROLLS_DIR, rg.WORK_ROOT = rolls, work_root
    cls = debug_ui.DustDebugUI
    o_i, o_c = QtWidgets.QMessageBox.information, QtWidgets.QMessageBox.critical
    QtWidgets.QMessageBox.information = staticmethod(lambda *a, **k: None)
    QtWidgets.QMessageBox.critical = staticmethod(lambda *a, **k: None)
    o_detect, o_same = detect_dust.detect, cls.__dict__["_same_picture_safe"]
    ui = None
    try:
        base, det = _saved_roll(tmp, rolls)
        ui = cls(str(base))
        # the base shows the first frame 150 ms after opening (it resets the
        # info panel): a re-detect before that would race it
        _pump(app, lambda: ui.pil_image is not None)
        img = ui.images[0]
        approved = ui._final_spots_for_apply(img)

        def at(s):          # an approved brush's index, by kind + centre
            return next(i for i, a in enumerate(approved)
                        if (a.get("kind"), a.get("cx"), a.get("cy"))
                        == (s.get("kind"), s.get("cx"), s.get("cy")))
        x_new = dict(det[2], cx=470.0, cy=330.0, src_cx=470.0, src_cy=290.0)
        new = [dict(det[2]), dict(det[1]), dict(det[3], src_cx=det[3]["cx"] - 40.0),
               x_new]
        detect_dust.detect = lambda path, *a, **k: (copy_spots(new), [], None, None)
        # the comparison's answer, injected (its maths: test_same_picture):
        # det[1] at its detected radius and det[3] from its new source heal
        # to the approved picture, the rest doesn't
        same_pic = ({at(det[1]), at(det[3])}, {1, 2})
        answer = {"v": same_pic}
        calls = []

        def fake_same(path, a, b):
            calls.append((Path(path).stem, _keys(a), len(b)))
            return copy.deepcopy(answer["v"])
        cls._same_picture_safe = staticmethod(fake_same)
        check("the default: by the healed picture", ui._gt_match_var.get() == "picture")
        ui._preset_var.set("(live default)")
        ui._redetect_current()
        ok = _pump(app, lambda: not ui._detecting and not ui._gt_approved)
        ann = ui.annotations["DSC_0001"]
        check("the comparison ran on the approved set vs the detection",
              ok and len(calls) == 1 and calls[0][0] == "DSC_0001"
              and calls[0][1] == _keys(approved) and calls[0][2] == 4, calls)
        check("... where the picture is the same the new brushes show as detected (no "
              "override); elsewhere brush by brush: the detection on detail a false "
              "positive, the hand dust + the edited thread kept as missed",
              ann["false_positives"] == {3} and not ann["radius_overrides"]
              and not ann["source_overrides"] and len(ann["missed_dust"]) == 1
              and len(ann["missed_strokes"]) == 1,
              {k: ann[k] for k in ("false_positives", "radius_overrides",
                                   "source_overrides")})
        expect = ([a for i, a in enumerate(approved) if i not in same_pic[0]]
                  + [new[1], new[2]])
        check("... the frame shows those brushes",
              _keys(ui._final_spots_for_apply(img)) == _keys(expect))
        info = ui._get_info_text()
        check("... and says how it compared",
              "compared by the healed picture" in info and "WARNING" not in info, info)
        ui._gt_match_var.set("brush")
        ui._on_gt_match_mode()
        ann = ui.annotations["DSC_0001"]
        check("switched to brush by brush: re-matched at once, your radius + the "
              "source as overrides, exactly the approved brushes",
              ann["false_positives"] == {3} and ann["radius_overrides"] == {1: 9.0}
              and set(ann["source_overrides"]) == {2} and len(calls) == 1
              and _keys(ui._final_spots_for_apply(img)) == _keys(approved),
              {k: ann[k] for k in ("false_positives", "radius_overrides",
                                   "source_overrides")})
        ui._gt_match_var.set("picture")
        ui._on_gt_match_mode()
        ok = _pump(app, lambda: not ui._gt_rematching)
        check("... and back: compared again from the ORIGINAL approved set",
              ok and len(calls) == 2 and calls[1][1] == _keys(approved)
              and not ui.annotations["DSC_0001"]["radius_overrides"]
              and _keys(ui._final_spots_for_apply(img)) == _keys(expect), calls[1:])
        check("an unedited frame's next re-detect starts from that approved set (no "
              "drift over switches)", _keys(ui._gt_capture(img)[0]) == _keys(approved))
        ui.annotations["DSC_0001"]["false_positives"].add(0)       # an edit
        ui._auto_save("DSC_0001")
        ui._gt_match_var.set("brush")
        ui._on_gt_match_mode()
        ann = ui.annotations["DSC_0001"]
        check("a frame edited since keeps its marks on a mode switch (said)",
              ann["false_positives"] == {0, 3} and not ann["radius_overrides"]
              and "edited since" in ui._get_info_text(), ui._get_info_text())
        check("... and its next re-detect starts from what it shows now",
              _keys(ui._gt_capture(img)[0]) == _keys(ui._final_spots_for_apply(img))
              != _keys(approved))
        # the comparison failing: brush by brush, said (frame 2, picture mode)
        ui._gt_match_var.set("picture")
        answer["v"] = "boom"
        img2 = ui.images[1]
        approved2 = ui._final_spots_for_apply(img2)
        ui._on_thumb_row_click(1)
        ok = _pump(app, lambda: img2.get("_detected_with") == "(live default)"
                   and not ui._detecting)
        info = ui._get_info_text()
        check("the comparison failing: matched brush by brush instead, said",
              ok and _keys(ui._final_spots_for_apply(img2)) == _keys(approved2)
              and "comparison failed: boom" in info, info)
    finally:
        detect_dust.detect = o_detect
        cls._same_picture_safe = o_same
        rg.ROLLS_DIR, rg.WORK_ROOT = saved
        QtWidgets.QMessageBox.information, QtWidgets.QMessageBox.critical = o_i, o_c
        if ui is not None and ui.alive:
            ui._ask_unsaved_gt = lambda: "discard"
            ui._on_close()


def copy_spots(spots):
    return json.loads(json.dumps(spots))


def test_gt_tab(tmp):
    print("calibration manager: the Ground truth tab")
    import run_calibration as rc
    rolls = tmp / "ro_rolls"          # test_debug_ui_read_only's roll
    saved = (rg.ROLLS_DIR, rc.ROLLS_DIR)
    rg.ROLLS_DIR = rc.ROLLS_DIR = rolls
    try:
        got = rc.ADAPTER.gt_rolls()
        r = got[0] if got else {}
        check("the roll + its sessions listed",
              r.get("id") == ROLL and [s["name"] for s in r.get("sessions", [])]
              == ["gt_apply", "gt_base", "gt_new"] and r.get("frames") == 2, r)
        check("its summary names the newest session",
              "from gt_new" in r.get("summary", ""), r.get("summary"))
        old = rc.ADAPTER.gt_session_info(str(rolls / ROLL / "gt_base"))
        new = rc.ADAPTER.gt_session_info(str(rolls / ROLL / "gt_new"))
        check("an older session says which one overrides it",
              "overridden by" in old and "gt_new" in old, old)
        check("the newest one: from, approved spots, its edits",
              f"from:            {ROLL}/gt_base" in new and "approved:" in new
              and "false positives" in new and "the roll's ground truth" in new, new)
        sig = rc.ADAPTER.gt_signature()
        (rolls / ROLL / "gt_later").mkdir()
        check("the signature moves when a session folder appears",
              sig != rc.ADAPTER.gt_signature())
        (rolls / ROLL / "gt_later").rmdir()
        argv = rc.ADAPTER.gt_edit_argv("S")
        check("Open in debug UI runs the dust debug UI on the session",
              argv[0].endswith("debug_ui.py") and argv[1] == "S", argv)
    finally:
        rg.ROLLS_DIR, rc.ROLLS_DIR = saved


def test_heal_preview(tmp):
    print("debug UI: the healed preview (V)")
    from PySide6 import QtCore, QtGui, QtWidgets
    import debug_ui
    sess = tmp / "darktable_autoretouch_heal"
    sess.mkdir()
    gray, gt, flat, _d = scene()
    stem = "DSC_0001"
    cv2.imwrite(str(sess / f"{stem}.jpg"), np.clip(gray, 0, 255).astype(np.uint8))
    _write_frame(sess, stem, gt)
    (sess / "transform_params.txt").write_text(f"{stem}|flip=0|crop=0,0,1,1\n")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    ui = debug_ui.DustDebugUI(str(sess))

    def view(x, y):
        return int(np.asarray(ui._view_pil().convert("L"))[y, x])

    def healed():
        return ui._heal_state() == "healed"
    try:
        check("the frame loads", _pump(app, lambda: ui.pil_image is not None))
        sp0, sp1 = (100, 80), (250, 150)
        orig0, orig1, orig_flat = view(*sp0), view(*sp1), view(*flat)
        check("off: the original frame, button says so",
              ui._heal_state() == "off" and ui._view_pil() is ui.pil_image
              and "Original" in ui.heal_btn.text() and orig0 > 200 and orig1 > 200,
              (orig0, orig1, ui.heal_btn.text()))
        ev = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_V,
                             QtCore.Qt.NoModifier, "v")
        check("V switches it on", ui._dispatch_key(ev) and ui.heal_preview_var.get())
        check("the frame is healed in the background",
              _pump(app, healed), ui._heal_state())
        check("every speck is healed to its surroundings",
              view(*sp0) < 140 and view(*sp1) < 140 and "Healed" in ui.heal_btn.text(),
              (view(*sp0), view(*sp1), ui.heal_btn.text()))
        check("nothing else changes", view(*flat) == orig_flat
              and int(np.asarray(ui._view_pil().convert("L"))[300, 20])
              == int(np.asarray(ui.pil_image.convert("L"))[300, 20]))
        first = ui._heal_view
        ui.annotations[stem]["false_positives"].add(0)       # not dust after all
        ui._redraw_markers()
        check("an edit re-heals with the new brush set",
              _pump(app, lambda: healed() and ui._heal_view is not first),
              ui._heal_state())
        check("the speck marked false positive is back, the others stay healed",
              view(*sp0) == orig0 and view(*sp1) < 140, (view(*sp0), view(*sp1)))
        ui.annotations[stem]["missed_dust"].append(
            {"cx": 100.0, "cy": 80.0, "brush_radius_px": 6.0,
             "src_cx": 100.0, "src_cy": 50.0})
        ui._redraw_markers()
        _pump(app, lambda: healed() and view(*sp0) < 140)
        check("a hand-added dust is healed too", view(*sp0) < 140, view(*sp0))
        ui._toggle_heal_preview()
        check("off again: the original", ui._heal_state() == "off"
              and ui._view_pil() is ui.pil_image and view(*sp0) == orig0)
    finally:
        ui.root.close()


def main():
    tmp = Path(tempfile.mkdtemp(prefix="retouch_gt_test_"))
    try:
        test_record()
        test_score()
        test_same_picture()
        test_loaders(tmp)
        test_debug_ui(tmp)
        test_debug_ui_read_only(tmp)
        test_detect_with_modes(tmp)
        test_gt_tab(tmp)
        test_heal_preview(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        sys.exit(1)
    print("ALL PASS")


if __name__ == "__main__":
    main()
