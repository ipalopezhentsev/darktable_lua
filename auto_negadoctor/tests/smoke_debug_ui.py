"""Smoke driver for the negadoctor debug UI.

Builds a throwaway session (3 frames from the first annotated roll under
tests/fixtures/rolls/, processed by the real pipeline) in %TEMP%, opens
NegadoctorDebugUI on it, exercises navigation /
selection / corrections / view toggles programmatically, then closes the
window (auto-saving annotations + debug_report.txt) and asserts the outputs.

Usage: uv run python auto_negadoctor/tests/smoke_debug_ui.py
       (or pass an existing session dir as the only argument)
"""

import atexit
import copy
import json
import math
import os
import queue
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
from PySide6 import QtCore
from PySide6.QtCore import Qt

TESTS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
FEATURE_DIR = TESTS_DIR.parent
sys.path.insert(0, str(FEATURE_DIR))
sys.path.insert(0, str(TESTS_DIR))

import auto_negadoctor as an
import debug_ui as dbg
import run_quality_tests as rqt


def _roll_is_bw(roll):
    """Whether a ground-truth roll is black & white (its stored session says)."""
    for f in roll["fixtures"]:
        dn = f.with_name(f.name.replace("_annotations.json", "_debug_nega.json"))
        if dn.is_file():
            return bool(json.loads(dn.read_text(encoding="utf-8")).get("bw"))
    return False


def build_session(bw=False):
    """Run the real pipeline on 3 test frames into a temp session dir.
    Uses the first annotated COLOUR roll's TIFF exports (real export format) —
    or, with bw=True, the first black & white one (None when there is none).
    A CAMERA roll: the steps expect one (no scanner banding, a holder around the
    frame); the scanner rolls (2208-1 since 2026-12-13) are tested by
    banding_toggle / banding_pattern_strength with a roll of their own."""
    rolls = [r for r in rqt.discover_rolls(gt=("crop", "look"))
             if _roll_is_bw(r) == bw and an.camera_scan(r["images"], r["exif"])]
    roll = rolls[0] if rolls else None
    if bw and roll is None:
        return None
    images = ([Path(p) for p in roll["images"][:3]] if roll
              else sorted((TESTS_DIR / "images").glob("*.jpg"))[:3])
    if not images:
        print("SMOKE SKIP: no test images")
        sys.exit(0)
    session = Path(tempfile.mkdtemp(prefix="nega_smoke_"))
    # also gone when the run dies on an exception / sys.exit (each is ~90 MB;
    # a killed run still leaves its folder behind)
    atexit.register(shutil.rmtree, session, ignore_errors=True)
    paths = []
    for img in images:
        dst = session / img.name
        shutil.copy(img, dst)
        paths.append(str(dst))
    exif = roll["exif"] if roll else {}
    frames, roll = an.process_roll(paths, exif)
    an.write_results(frames, roll, session)
    an.write_debug_sessions(frames, roll, session, wall_time_s=1.0)
    return session


def ev(x=0, y=0, shift=False, ctrl=False, delta=0, width=0, height=0):
    from common.debug_ui_base import CanvasEvent
    return CanvasEvent(x=x, y=y, shift=shift, ctrl=ctrl, delta=delta,
                       width=width, height=height)


class FakeKey:
    """Minimal QKeyEvent stand-in for driving _dispatch_key directly."""

    def __init__(self, ch, ctrl=False, vk=None):
        self._vk = ord(ch.upper()) if vk is None else vk
        self._ctrl = ctrl

    def modifiers(self):
        return Qt.ControlModifier if self._ctrl else Qt.NoModifier

    def nativeVirtualKey(self):
        return self._vk

    def key(self):
        return self._vk


# The orientation_state.txt the Lua side writes with the export: the first
# frame as darktable shows it = as exported, the second turned 90° clockwise in
# darktable (the user's FLIP_Y preset, then a turn), the third unknown.
SMOKE_TURNED = 4          # orientation.compose(1, orientation.CW)


def write_orientation_state(session):
    stems = sorted(p.name[:-len("_debug_nega.json")]
                   for p in Path(session).glob("*_debug_nega.json"))
    lines = [f"{stems[0]}|base=1|now=1"]
    if len(stems) > 1:
        lines.append(f"{stems[1]}|base=1|now={SMOKE_TURNED}")
    (Path(session) / "orientation_state.txt").write_text("\n".join(lines) + "\n")
    return stems


def main():
    session = Path(sys.argv[1]) if len(sys.argv) > 1 else build_session()
    cleanup = len(sys.argv) <= 1
    oriented = write_orientation_state(session) if cleanup else None

    from common.debug_ui_base import ensure_app
    qapp = ensure_app()
    # the colour pass closes its window before the B&W pass opens one: only
    # finish() ends the run
    qapp.setQuitOnLastWindowClosed(False)
    app = dbg.NegadoctorDebugUI(str(session))
    app.show()
    exit_code = [0]
    # Exercise the annotate+apply flow: on close the UI pops the finish dialog
    # (auto-confirmed here, apply on by default) and must write both
    # close_choices.txt and applied_results.txt (verified in verify_outputs).
    app.apply_mode = True
    app.CLOSE_DIALOG = True
    app.CLOSE_DIALOG_AUTOCONFIRM = True
    failures = []

    def step(name, fn):
        try:
            fn()
        except Exception:
            failures.append(f"{name}:\n{traceback.format_exc()}")

    def to_canvas(ix, iy):
        cx, cy = dbg.image_to_canvas(ix, iy, app.offset_x, app.offset_y, app.zoom)
        return int(cx), int(cy)

    def actions():
        # the roll opens on its FILM-BASE frame (★ in the strip); the toolbar's
        # ★ button / G jump back to it from any other frame
        def film_base_nav():
            fb = app._film_base_idx()
            assert fb is not None, "the session names no film-base frame"
            assert app.initial_image_index() == fb
            assert app.current_idx == fb, \
                f"opened on frame {app.current_idx}, the film base is on {fb}"
            assert app.thumb_row_text(app.images[fb]).startswith("★"), "no ★ in the strip"
            assert [bool(app.thumb_row_mark(d)) for d in app.images] == \
                [k == fb for k in range(len(app.images))], "★ mark on the wrong frames"
            assert "(this frame)" in app.film_base_btn.text(), app.film_base_btn.text()
            other = (fb + 1) % len(app.images)
            app._load_image_by_idx(other)
            assert app.film_base_btn.text().endswith("▸"), app.film_base_btn.text()
            app._go_to_film_base()
            assert app.current_idx == fb and app.selected_patch == "film_base", \
                (app.current_idx, app.selected_patch)
            assert "(this frame)" in app.film_base_btn.text(), app.film_base_btn.text()
            app._load_image_by_idx(other)
            assert app._dispatch_key(FakeKey("g")), "G is not bound"
            assert app.current_idx == fb, "G did not jump to the film-base frame"
            app._load_image_by_idx(0)
        step("film_base_nav", film_base_nav)
        step("nav_next", lambda: app._nav_image(+1))
        step("nav_prev", lambda: app._nav_image(-1))
        step("zoom_in", lambda: app._zoom_step(2.0))
        step("pan", lambda: app._pan_by(40, -20))
        step("fit", lambda: app._fit_to_window())
        step("hide_markers", lambda: app._toggle_hide_markers())
        step("show_markers", lambda: app._toggle_hide_markers())
        step("sort_det", lambda: app._sort_column("det"))
        step("sort_det2", lambda: app._sort_column("det"))

        img = app.images[app.current_idx]
        stem = img["stem"]

        # Select each patch kind via key handler
        for patch in dbg.PATCHES:
            step(f"select_{patch}", lambda p=patch: app._select_patch(p))

        # Click-select film base rect (if detected)
        det = app._detected_rect(img, "film_base")
        if det:
            cx, cy = to_canvas(det[0] + det[2] / 2, det[1] + det[3] / 2)
            step("click_base", lambda: (app._on_left_press(ev(cx, cy)),
                                        app._on_left_release(ev(cx, cy))))

        # Ctrl+Click relocates the film-base patch to image center
        def relocate():
            app._select_patch("film_base")
            ccx, ccy = to_canvas(img["width"] // 2, img["height"] // 2)
            app._on_left_press(ev(ccx, ccy, ctrl=True))
            app._on_left_release(ev(ccx, ccy, ctrl=True))
            assert "film_base" in app.annotations[stem]["patch_corrections"], \
                "no film-base correction recorded"
        step("ctrl_click_relocate", relocate)

        # Scroll-RESIZE the corrected patch (all sides, size persisted)
        def resize():
            before = list(app.annotations[stem]["patch_corrections"]["film_base"])
            app._on_mousewheel(ev(100, 100, delta=120))
            app._on_mousewheel(ev(100, 100, delta=120))
            after = app.annotations[stem]["patch_corrections"]["film_base"]
            assert after[2] == before[2] + 8 and after[3] == before[3] + 8, \
                f"scroll resize wrong: {before} -> {after}"
            app._on_mousewheel(ev(100, 100, delta=-120, shift=True))  # Shift
            after2 = app.annotations[stem]["patch_corrections"]["film_base"]
            assert after2[2] == after[2] - 20, f"shift resize wrong: {after2}"
            app._clear_correction()           # the next step seeds from detected
            assert "film_base" not in app.annotations[stem]["patch_corrections"]
        step("scroll_resize", resize)

        # The highlights patch was removed (2026-12-08): one left in an older
        # annotation file is ignored on load
        def old_highlights_patch_ignored():
            data = app.serialize_annotations(stem)
            data["patch_corrections"]["highlights"] = {"corrected": [0.4, 0.4, 0.05, 0.05]}
            data["patch_notes"]["highlights"] = "old"
            keep = copy.deepcopy(app.annotations[stem])
            app.deserialize_annotations(img, data)
            ann = app.annotations[stem]
            assert "highlights" not in ann["patch_corrections"], ann
            assert "highlights" not in ann["patch_notes"], ann
            app.annotations[stem] = keep
        step("old_highlights_patch_ignored", old_highlights_patch_ignored)

        # Resize a DETECTED patch (no prior correction): seeds one. The film
        # base grows on ALL sides (keeping its rectangle), not square-style.
        def resize_detected():
            det = app._detected_rect(img, "film_base")
            if det is None:
                return
            app._select_patch("film_base")
            app._on_mousewheel(ev(100, 100, delta=120))   # one step (=2 px) out
            corr = app.annotations[stem]["patch_corrections"].get("film_base")
            assert (corr and corr[0] == det[0] - 2 and corr[1] == det[1] - 2
                    and corr[2] == det[2] + 4 and corr[3] == det[3] + 4), \
                f"detected film-base resize (all sides) wrong: {corr} from {det}"
        step("resize_detected", resize_detected)

        # Draw a free RECTANGLE for the film base (rubber-band while film-base is
        # selected): the true unexposed strip is often thin/non-square, which the
        # old square-only patch could not capture.
        def draw_base_rect():
            app._select_patch("film_base")
            app.on_rubber_band(100, 200, 460, 260, False)
            corr = app.annotations[stem]["patch_corrections"]["film_base"]
            assert corr == [100, 200, 360, 60], \
                f"rubber-band film-base rect wrong: {corr}"
            assert corr[2] != corr[3], "film-base rect must not be forced square"
        step("draw_base_rect", draw_base_rect)

        # Drag a patch to move it (real press/drag/release event path). The
        # film-base patch has a correction by now; grabbing inside its rect and
        # dragging moves it (size unchanged), no movement would just select.
        def drag_patch():
            rect = app._effective_rect(img, "film_base")
            if not rect:
                return
            cxr, cyr = rect[0] + rect[2] // 2, rect[1] + rect[3] // 2
            px, py = to_canvas(cxr, cyr)
            app._on_left_press(ev(px, py))
            assert app._patch_drag and app._patch_drag["patch"] == "film_base", \
                "patch grab failed"
            tx, ty = to_canvas(cxr + 30, cyr + 20)
            app._on_left_drag(ev(tx, ty))
            app._on_left_release(ev(tx, ty))
            corr = app.annotations[stem]["patch_corrections"]["film_base"]
            assert abs(corr[0] - (rect[0] + 30)) <= 2 \
                and abs(corr[1] - (rect[1] + 20)) <= 2, \
                f"patch drag wrong: {corr} from {rect}"
            assert corr[2] == rect[2] and corr[3] == rect[3], \
                "patch size changed during move"
            assert app._patch_drag is None, "patch drag not cleared on release"
        step("drag_patch", drag_patch)

        # Live re-render from corrections
        def live_render():
            app._apply_live_render()
            assert app._live_rendered, "live render did not engage"
            params = app._corrected_params(img)
            assert params is not None and "wb_low" in params
        step("live_render", live_render)

        # Session carries the roll vignette field (may be None for tiny rolls)
        def vignette_in_session():
            assert "vignette" in img, "session missing vignette key"
        step("vignette_in_session", vignette_in_session)

        # Print-param overrides: select via key target, scroll to adjust
        def print_override():
            app._select_patch("gamma")
            applied = img["params"]["gamma"]
            app._on_mousewheel(ev(100, 100, delta=120))
            ov = app.annotations[stem]["print_overrides"].get("gamma")
            assert ov is not None and abs(ov - (applied + 0.05)) < 1e-9, \
                f"gamma step wrong: {ov} vs applied {applied}"
            app._on_mousewheel(ev(100, 100, delta=120, shift=True))   # big step
            ov2 = app.annotations[stem]["print_overrides"]["gamma"]
            assert abs(ov2 - (ov + 0.25)) < 1e-9, f"gamma big step wrong: {ov2}"
            params = app._corrected_params(img)
            assert abs(params["gamma"] - ov2) < 1e-9, "override not in params"
            # a second param that stays for the persistence check
            app._select_patch("black")
            app._on_mousewheel(ev(100, 100, delta=-120))
            assert "black" in app.annotations[stem]["print_overrides"]
        step("print_override", print_override)

        # The shadows wheel's invert flag tracks the EFFECTIVE offset sign: a
        # positive offset flips its image cast (offset_c = wb_high*offset*wb_low),
        # so editing offset across zero in the UI must re-orient the wheel.
        def offset_flips_shadows_wheel():
            sw = app.wheels["wb_shadows"]
            hw = app.wheels["wb_highlights"]
            ann = app.annotations[stem]
            ann["print_overrides"]["offset"] = 0.01      # positive
            app._sync_wheels()
            assert sw.invert and not hw.invert, \
                "positive offset must invert ONLY the shadows wheel"
            ann["print_overrides"]["offset"] = -0.01     # negative
            app._sync_wheels()
            assert not sw.invert and not hw.invert, \
                "negative offset must un-invert the shadows wheel"
            # the slider/scroll path must re-sync too (crossing zero)
            app._apply_print_value("offset", 0.01)
            assert sw.invert, "slider edit to positive offset did not flip wheel"
            # RESET (key C / the slider's reset button) back to an auto offset of
            # the other sign re-orients it too (user-reported 2026-12-07: a
            # negative bias override reset to a positive auto bias left the
            # wheel un-flipped — dragging to blue turned the shadows yellow)
            p = img["params"]
            auto_off = p["offset"]
            try:
                p["offset"] = 0.01                       # positive auto bias
                app._apply_print_value("offset", -0.01)  # negative override
                assert not sw.invert
                app._select_patch("offset")
                app._clear_correction()
                assert "offset" not in ann["print_overrides"]
                assert sw.invert, "reset to a positive bias did not flip wheel"
                # the live render re-orients from the offset it RENDERS (a crop /
                # film-base edit re-runs the NN, moving it without an offset
                # edit): plant the wrong orientation, render, compare
                app.compare_default = False
                app.view_negative = False
                rendered = (app._corrected_params(img) or p)["offset"]
                sw.set_invert(not rendered > 0.0)
                app._apply_live_render()
                assert sw.invert == (rendered > 0.0) and not hw.invert, \
                    "live render did not follow the rendered offset's sign"
            finally:
                p["offset"] = auto_off
                ann["print_overrides"].pop("offset", None)
                app.reset_selection()                    # closes the slider row
                app._populate_items_list()
            app._sync_wheels()
        step("offset_flips_shadows_wheel", offset_flips_shadows_wheel)

        # Inline print slider: darktable-unit display + the slider (under the
        # clicked item row) edits the override, with fine/coarse wheel steps.
        def print_sliders():
            # darktable display formatting (percent / EV / plain)
            assert app._fmt_print("black", 0.0755) == "+7.55%"
            assert app._fmt_print("soft_clip", 0.75) == "75.00%"
            assert app._fmt_print("gamma", 3.91) == "3.91"
            assert app._fmt_print("exposure", 2.0 ** 0.55) == "+0.55 EV"
            # param <-> display round-trips (incl. the EV log2/pow conversion)
            for name, val in (("black", 0.12), ("gamma", 4.2),
                              ("soft_clip", 0.6), ("exposure", 1.3)):
                disp = app._print_to_display(name, val)
                assert abs(app._print_from_display(name, disp) - val) < 1e-9, \
                    f"{name} display round-trip failed"
            # selecting a print param targets the inline slider (placement itself
            # is headless-dependent, so drive the handlers directly below)
            app._ensure_inline_slider()
            app._select_patch("exposure")
            app._inline_slider_name = "exposure"
            # slider drag (coarse): override = display value mapped EV -> linear
            app._on_inline_slider(0.5)
            ov = app.annotations[stem]["print_overrides"].get("exposure")
            assert ov is not None and abs(ov - 2.0 ** 0.5) < 1e-6, \
                f"slider drag override wrong: {ov}"
            assert abs(app._corrected_params(img)["exposure"] - ov) < 1e-9, \
                "slider override not in corrected params"
            # wheel = fine step; Shift+wheel = coarse step (the PRINT_STEP pair)
            before = app._effective_print_value("exposure")
            app._on_inline_slider_wheel(ev(delta=120))
            fine = app._effective_print_value("exposure")
            assert abs((fine - before) - dbg.PRINT_STEP["exposure"][0]) < 1e-6, \
                f"fine wheel step wrong: {before}->{fine}"
            app._on_inline_slider_wheel(ev(delta=120, shift=True))
            coarse = app._effective_print_value("exposure")
            assert abs((coarse - fine) - dbg.PRINT_STEP["exposure"][1]) < 1e-6, \
                f"coarse wheel step wrong: {fine}->{coarse}"
            # the slider EXPANDS its row (an inline gap) — it must not cover
            # the following rows
            tree = app.item_tree
            app._show_inline_slider("exposure")
            iid = app.selected_row_iid()
            assert tree._gap is not None and tree._gap[1] is app._inline_slider_frame, \
                "inline slider did not open a row gap"
            gap_h = tree.visualItemRect(tree._gap[0]).height()
            assert gap_h >= app._inline_slider_frame.sizeHint().height(), \
                f"row gap too short ({gap_h}px) — slider would cover rows"
            assert tree._gap[0].parent() is tree._rows[iid], \
                "row gap not under the selected row"
            # the slider's reset button == key C (enabled only while corrected)
            rb = app._inline_slider_reset
            assert rb.isEnabled(), "reset button disabled on a corrected param"
            saved = app.annotations[stem]["print_overrides"]["exposure"]
            rb.click()
            assert "exposure" not in app.annotations[stem]["print_overrides"], \
                "reset button did not clear the correction"
            assert app._inline_slider_name == "exposure" and not rb.isEnabled(), \
                "slider not kept open / reset not greyed after reset"
            app._apply_print_value("exposure", saved)     # restore for below
            assert rb.isEnabled(), "reset button not re-enabled by an edit"
            # selecting a non-print item hides the slider
            app._select_patch("film_base")
            assert app._inline_slider_name is None, \
                "inline slider not hidden off a print row"
            assert tree._gap is None, "row gap left open off a print row"
            # clear the override for later steps
            app._select_patch("exposure")
            app._clear_correction()
            assert "exposure" not in app.annotations[stem]["print_overrides"]
        step("print_sliders", print_sliders)

        # The wheel over the SELECTED print row itself (its name / value cells)
        # steps the param like the slider; over any other row the table scrolls.
        def row_wheel_steps_param():
            from PySide6 import QtGui, QtWidgets
            tree = app.item_tree
            try:
                app._select_patch("exposure")
                app._show_inline_slider("exposure")
                iid = app.selected_row_iid()
                assert tree.on_row_wheel is not None, "no row-wheel hook installed"
                before = app._effective_print_value("exposure")
                assert tree.on_row_wheel(iid, ev(delta=120)), \
                    "wheel over the selected print row not consumed"
                fine = app._effective_print_value("exposure")
                assert abs((fine - before) - dbg.PRINT_STEP["exposure"][0]) < 1e-6, \
                    f"row wheel fine step wrong: {before}->{fine}"
                assert not tree.on_row_wheel("print_gamma", ev(delta=120)), \
                    "wheel over an UNselected row must scroll, not edit"
                # a real wheel event over the row goes through ItemTable.wheelEvent
                qapp.processEvents()
                r = tree.visualItemRect(tree._rows[iid])
                assert r.isValid(), "selected row not visible"
                pos = QtCore.QPointF(r.center())
                we = QtGui.QWheelEvent(pos, QtCore.QPointF(tree.viewport().mapToGlobal(
                    r.center())), QtCore.QPoint(0, 0), QtCore.QPoint(0, -120),
                    Qt.NoButton, Qt.ShiftModifier, Qt.NoScrollPhase, False)
                QtWidgets.QApplication.sendEvent(tree.viewport(), we)
                coarse = app._effective_print_value("exposure")
                assert abs((fine - coarse) - dbg.PRINT_STEP["exposure"][1]) < 1e-6, \
                    f"Shift+wheel event over the row: {fine}->{coarse}"
                # ... and over the EXPANDED row's own param name / value readout
                # (labels ignore the wheel; it must reach the row, not scroll)
                for w in (app._inline_slider_label, app._inline_slider_value):
                    assert w.isVisible(), "expanded row label not shown"
                    c = w.rect().center()
                    prev = app._effective_print_value("exposure")
                    we = QtGui.QWheelEvent(
                        QtCore.QPointF(c), QtCore.QPointF(w.mapToGlobal(c)),
                        QtCore.QPoint(0, 0), QtCore.QPoint(0, 120),
                        Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
                    QtWidgets.QApplication.sendEvent(w, we)
                    now = app._effective_print_value("exposure")
                    assert abs((now - prev) - dbg.PRINT_STEP["exposure"][0]) < 1e-6, \
                        f"wheel over the expanded row's {w.text()!r}: {prev}->{now}"
            finally:
                app._select_patch("exposure")
                app._clear_correction()
                app._select_patch("film_base")
            assert "exposure" not in app.annotations[stem]["print_overrides"]
        step("row_wheel_steps_param", row_wheel_steps_param)

        # The window title names the roll: the raws' roll folder (source_paths)
        def roll_in_title():
            sp = Path(app.session_dir) / "source_paths.txt"
            had = sp.read_text() if sp.is_file() else None
            try:
                sp.write_text("".join(
                    f"{im['stem']}|D:/scans/2604-05-2/{im['stem']}.NEF\n"
                    for im in app.images))
                app._roll_title_cache = None
                app._update_title()
                title = app.root.windowTitle()
                assert "2604-05-2" in title and app.WINDOW_TITLE in title, title
            finally:
                if had is None:
                    sp.unlink()
                else:
                    sp.write_text(had)
                app._roll_title_cache = None
                app._update_title()
        step("roll_in_title", roll_in_title)

        # The slider row near the END of the table: with room to spare the table
        # (rows + the expanded slider row) needs no scrollbar; in a short window
        # it scrolls, and an edit's settle rebuild must KEEP the scroll position
        # (it used to jump to the top after one click, losing the slider).
        def slider_scroll_kept():
            stem = app.images[app.current_idx]["stem"]
            size0 = app.root.size()
            tree = app.item_tree
            bar = tree.verticalScrollBar()
            try:
                app.root.resize(1400, 1000)
                qapp.processEvents()
                app._select_patch("exposure")
                app._show_inline_slider("exposure")
                app._populate_items_list()
                qapp.processEvents()
                assert tree._gap is not None, "slider row not open"
                assert bar.maximum() == 0, \
                    f"table scrolls with room to spare (max {bar.maximum()})"
                # squeeze the table (a big footer minimum on this instance) so
                # it must scroll — the same fit path as a short window
                app.ITEM_FOOTER_MIN_H = sum(app.item_vpaned.sizes()) - 150
                app._populate_items_list()
                qapp.processEvents()
                assert bar.maximum() > 0, "expected a scrolling table when squeezed"
                bar.setValue(bar.maximum())
                v = bar.value()
                app._apply_print_value(
                    "exposure", app._effective_print_value("exposure") * 1.1)
                if app._print_settle_job is not None:
                    app.after_cancel(app._print_settle_job)
                app._print_settle()                  # the rebuild after an edit
                qapp.processEvents()
                assert abs(bar.value() - v) <= 1, \
                    f"edit rebuild scrolled the table: {v} -> {bar.value()}"
                assert tree._gap is not None and app._inline_slider_frame.isVisible(), \
                    "slider row lost after the rebuild"
            finally:
                app.__dict__.pop("ITEM_FOOTER_MIN_H", None)
                app._select_patch("exposure")
                app._clear_correction()
                assert "exposure" not in app.annotations[stem]["print_overrides"]
                app._select_patch("film_base")
                app.root.resize(size0)
                qapp.processEvents()
                app._refit_item_table()
        step("slider_scroll_kept", slider_scroll_kept)

        # Color wheels: dragging sets wb_low/wb_high directly (real event
        # path), the override lands in corrected params, C reverts to auto
        def wheel_override():
            name = "wb_shadows"
            wheel = app.wheels[name]
            # the algorithm's auto wb is pinned (fixed divergence reference)
            assert wheel._auto_pos is not None, "auto wb pin not placed"
            wheel._on_press(ev(int(wheel._cx + 15), int(wheel._cy - 10)))
            wheel._on_drag(ev(int(wheel._cx + 20), int(wheel._cy - 12)))
            ovr = app.annotations[stem]["wb_overrides"].get("shadows")
            assert ovr and len(ovr) == 3, f"wheel override not stored: {ovr}"
            assert abs(max(ovr) - 1.0) < 1e-9, f"wb_low not normalized: {ovr}"
            assert app.selected_patch == name, "wheel did not select itself"
            params = app._corrected_params(img)
            assert params is not None and \
                params["wb_low"] == [float(v) for v in ovr], \
                "wheel override not applied in corrected params"
            # highlights wheel, then C reverts to the auto-found value
            hi = "wb_highlights"
            hw = app.wheels[hi]
            hw._on_press(ev(int(hw._cx - 12), int(hw._cy - 8)))
            assert "highlights" in app.annotations[stem]["wb_overrides"]
            app._select_patch(hi)
            app._clear_correction()
            assert "highlights" not in app.annotations[stem]["wb_overrides"], \
                "C did not clear the highlights wheel override"
        step("wheel_override", wheel_override)

        # per-channel wb sliders: moving R/G/B sets that channel of wb_low/
        # wb_high directly (full 3-DOF incl. magnitude, unlike the normalized
        # wheel) so the render matches darktable's numbers exactly.
        def wb_sliders():
            name = "wb_shadows"
            # A USER drag fires the slider's callback directly, so simulate it by
            # invoking the callback — NOT via .set(), which is a programmatic sync
            # that must never register as an edit (see below + _fill_wb_sliders).
            app._on_wb_slider(name, 0, 0.94)
            app._on_wb_slider(name, 1, 0.88)
            app._on_wb_slider(name, 2, 0.73)
            ovr = app.annotations[stem]["wb_overrides"].get("shadows")
            assert ovr and [round(v, 4) for v in ovr] == [0.94, 0.88, 0.73], \
                f"slider wb not stored verbatim: {ovr}"
            assert abs(max(ovr) - 1.0) > 1e-6, \
                "slider wb must keep darktable magnitude (not normalized to 1)"
            params = app._corrected_params(img)
            assert params is not None and \
                [round(v, 4) for v in params["wb_low"]] == [0.94, 0.88, 0.73], \
                "slider wb override not applied verbatim in corrected params"
            # values are clamped to darktable's [0.25, 2.0] range
            app._on_wb_slider("wb_highlights", 0, 3.0)
            app._on_wb_slider("wb_highlights", 1, 0.1)
            hi = app.annotations[stem]["wb_overrides"]["highlights"]
            assert hi[0] == 2.0 and hi[1] == 0.25, f"wb not clamped: {hi}"
            # programmatic .set() during sync must NOT register as a user edit
            # (regression guard for the old async tk.Scale echo that planted a
            # spurious override = the displayed wb rounded to the 0.001 step).
            del app.annotations[stem]["wb_overrides"]["shadows"]
            app._sync_wb_sliders()
            qapp.processEvents()             # let any deferred echo fire
            assert "shadows" not in app.annotations[stem]["wb_overrides"], \
                "_sync_wb_sliders must not create an override via the callback"
            # re-establish a real shadows override (the persisted-output check
            # below expects one) via the genuine callback path
            app._on_wb_slider(name, 0, 0.94)
            app._on_wb_slider(name, 1, 0.88)
            app._on_wb_slider(name, 2, 0.73)
            assert "shadows" in app.annotations[stem]["wb_overrides"]
        step("wb_sliders", wb_sliders)

        # Wheels resize to fill the panel and keep the marker at the same wb
        def wheel_resize():
            wheel = app.wheels["wb_shadows"]
            wb_before = list(wheel._marker_wb)
            app._resize_wheels(ev(width=420, height=900))
            assert wheel.size > 150, f"wheel did not grow: {wheel.size}"
            exp = wheel._wb_pos(wb_before)     # where the marker should now sit
            assert abs(wheel._marker_pos[0] - exp[0]) < 1.0 and \
                abs(wheel._marker_pos[1] - exp[1]) < 1.0, \
                "marker not re-placed after resize"
        step("wheel_resize", wheel_resize)

        # X: compare corrected vs default render. The button shows the CURRENT
        # state (what's on screen), not the target it switches to.
        def compare_toggle():
            app._toggle_compare()
            assert app.compare_default
            assert app.compare_btn.text() == "Default", \
                "compare button must show the CURRENT state (Default)"
            app._apply_live_render()
            assert not app._live_rendered, "compare mode must show default"
            app._toggle_compare()
            assert app.compare_btn.text() == "Corrected", \
                "compare button must show the CURRENT state (Corrected)"
            app._apply_live_render()
            assert app._live_rendered, "corrected render did not return"
        step("compare_toggle", compare_toggle)

        # S / Z / D: snapshot the current look, edit, compare the frozen
        # snapshot render with the current one, then restore the snapshot
        # (discarding edits made since). The snapshot is kept for repeat use.
        def snapshot_restore():
            app._take_snapshot()
            snap = app._snapshot_for_current()
            assert snap and snap.get("params"), "snapshot not stored with params"
            had_gamma = "gamma" in snap["fields"]["print_overrides"]
            snap_gamma = snap["fields"]["print_overrides"].get("gamma")
            # edit gamma clearly away from the snapshot
            app.annotations[stem]["print_overrides"]["gamma"] = 9.9
            # D engages the frozen snapshot render (independent of the edit)
            app.compare_default = False
            app._toggle_snapshot_compare()
            assert app.compare_snapshot, "snapshot compare did not engage"
            app._apply_live_render()
            assert app._showing_snapshot, "snapshot render not shown in compare"
            # toggling off returns to the current render
            app._toggle_snapshot_compare()
            assert not app.compare_snapshot
            app._apply_live_render()
            assert not app._showing_snapshot, "did not return to current render"
            # Z restores the snapshotted look (the 9.9 edit is gone)
            app._restore_snapshot()
            restored = app.annotations[stem]["print_overrides"].get("gamma")
            assert restored == snap_gamma, \
                f"restore gamma wrong: {restored} vs snapshot {snap_gamma}"
            assert ("gamma" in app.annotations[stem]["print_overrides"]) == had_gamma, \
                "restore left the gamma override slot inconsistent"
            assert app._snapshot_for_current() is not None, \
                "restore dropped the snapshot (must be kept for repeat use)"
        step("snapshot_restore", snapshot_restore)

        # ] brighter / [ darker: raise/lower black, re-solve exposure to hold the
        # highlight level (the user's manual move). Must be reversible: brighter
        # then darker returns BOTH black and exposure to the originals.
        def brighten():
            saved = dict(app.annotations[stem]["print_overrides"])  # restore after
            base = app._corrected_params(img) or img.get("params")
            blk0, exp0 = float(base["black"]), float(base["exposure"])
            lin = app._neg_lin(img)
            content = app._brighten_content_pixels(img, lin)
            hi0 = app._high_pct(base, content)

            app._brighten(False)
            ov = app.annotations[stem]["print_overrides"]
            exp_blk = min(an.nm.BLACK_RANGE[1], blk0 + dbg.BRIGHTEN_BLACK_STEP)
            assert abs(ov["black"] - exp_blk) < 1e-9, \
                f"brighter black wrong: {ov['black']} vs {exp_blk}"
            assert ov.get("exposure", exp0) <= exp0 + 1e-9, \
                "brighter must not raise exposure (it holds highlights)"
            # the highlight level is preserved by the move
            final = app._corrected_params(img)
            assert abs(app._high_pct(final, content) - hi0) < 5e-3, \
                "brighter did not hold the highlight level"

            # darker reverses it: black AND exposure back to the originals
            app._brighten(True)
            ov = app.annotations[stem]["print_overrides"]
            assert abs(ov["black"] - blk0) < 1e-9, \
                f"darker did not restore black: {ov['black']} vs {blk0}"
            assert abs(ov.get("exposure", exp0) - exp0) < 2e-3, \
                f"darker did not restore exposure: {ov.get('exposure')} vs {exp0}"

            app.annotations[stem]["print_overrides"].clear()
            app.annotations[stem]["print_overrides"].update(saved)
        step("brighten", brighten)

        # C clears a print override
        def clear_print():
            app._select_patch("gamma")
            app._clear_correction()
            assert "gamma" not in app.annotations[stem]["print_overrides"]
        step("clear_print", clear_print)

        # Crop correction: select, rubber-band define, scroll grow, live render
        def crop_correction():
            app._select_patch(dbg.CROP_NAME)
            app.on_rubber_band(60, 60, img["width"] - 60, img["height"] - 60,
                               False)
            crop = app.annotations[stem]["crop_correction"]
            assert crop == [60, 60, img["width"] - 120, img["height"] - 120], \
                f"crop rect wrong: {crop}"
            app._on_mousewheel(ev(100, 100, delta=120))   # grow
            crop2 = app.annotations[stem]["crop_correction"]
            assert crop2[0] == 58 and crop2[2] == crop[2] + 4, \
                f"crop grow wrong: {crop2}"
            params = app._corrected_params(img)
            assert params is not None, "crop did not engage corrected params"
            assert "black" in params and "exposure" in params
        step("crop_correction", crop_correction)

        # Hide-rejected view + histogram respect the user crop
        def crop_views():
            app.mask_view = 1
            app._cycle_mask_view()            # -> 2 (hide rejected)
            assert app.mask_view == 2
            assert app._hist_data is not None
            app._cycle_mask_view()            # -> 0
        step("crop_views", crop_views)

        # C clears the crop
        def clear_crop():
            app._select_patch(dbg.CROP_NAME)
            app._clear_correction()
            assert not app.annotations[stem]["crop_correction"]
        step("clear_crop", clear_crop)

        # Dragging in the analysis-crop view (M) defines the crop even when
        # crop is NOT the selected item (the lost-annotation bug)
        def crop_in_mask_view():
            app._clear_selection()
            app.mask_view = 1
            app.on_rubber_band(80, 80, img["width"] - 80, img["height"] - 80,
                               False)
            assert app.annotations[stem]["crop_correction"] == \
                [80, 80, img["width"] - 160, img["height"] - 160], \
                "drag in mask view did not set crop"
            assert app.selected_patch == dbg.CROP_NAME
            app._clear_correction()
            app._clear_selection()
            # mask view persists across image navigation (decoration applied
            # to the new frame too)
            app._nav_image(+1)
            assert app.mask_view == 1, "mask view did not persist across nav"
            assert app.pil_image is not app._display_base_pil, \
                "mask decoration not applied after nav"
            app._nav_image(-1)
            app.mask_view = 0
            app._clear_selection()
        step("crop_in_mask_view", crop_in_mask_view)

        # Dragging an individual crop edge adjusts just that edge — driven
        # through the BASE press/drag/release handlers (the real event path;
        # calling the overrides directly masked a drag_start routing bug)
        def crop_edge_drag():
            app._select_patch(dbg.CROP_NAME)
            app.on_rubber_band(100, 100, 800, 500, False)
            rect = app.annotations[stem]["crop_correction"]
            assert rect == [100, 100, 700, 400]
            # grab the left edge with NOTHING selected (works in any mode)
            app._clear_selection()
            cx, cy = to_canvas(100, 300)
            mx, my = to_canvas(150, 300)
            app._on_left_press(ev(cx, cy))
            assert app._crop_drag_edge == "left", "edge grab failed"
            app._on_left_drag(ev(mx, my))
            app._on_left_release(ev(mx, my))
            rect2 = app.annotations[stem]["crop_correction"]
            assert abs(rect2[0] - 150) <= 2 and rect2[0] + rect2[2] == 800 \
                and rect2[1] == 100 and rect2[3] == 400, \
                f"edge drag wrong: {rect2}"
            assert app.selected_patch == dbg.CROP_NAME
            # press far from any edge is NOT consumed (rubber band still works)
            fx, fy = to_canvas(400, 300)
            assert not app.handle_press_override(ev(fx, fy))
            app._clear_correction()
            app._clear_selection()
        step("crop_edge_drag", crop_edge_drag)

        # M cycles: normal -> tinted analysis areas -> rejected hidden
        def mask_views():
            # mask is computed live from the detected crop border (no baked PNG)
            assert app._analysis_mask(img) is not None, "no live analysis mask"
            base = app._display_base_pil
            assert base is not None
            app._cycle_mask_view()           # tint
            assert app.mask_view == 1 and app.pil_image is not base
            app._cycle_mask_view()           # hide rejected
            assert app.mask_view == 2
            assert app._hist_data is not None, "no histogram in hide mode"
            app._cycle_mask_view()           # back to normal
            assert app.mask_view == 0
        step("mask_views", mask_views)

        # Histogram present and toggleable
        def histogram():
            assert app._hist_data is not None and len(app._hist_data) == 3
            app._toggle_histogram()
            assert not app.show_histogram
            app._toggle_histogram()
            assert app.show_histogram
        step("histogram", histogram)

        # Clipping indication: stats computed over the displayed image, the
        # on-image overlay toggles (default off) and re-decorates the frame
        def clipping():
            assert app.show_clipping is False, "clip overlay must default off"
            app._refresh_histogram()
            stats = app._clip_stats
            assert stats is not None and {"hi", "lo", "total"} <= set(stats), \
                f"clip stats not computed: {stats}"
            assert 0.0 <= stats["hi"] <= 100.0 and 0.0 <= stats["lo"] <= 100.0, \
                f"clip pct out of range: {stats}"
            base = app._display_base_pil
            app._toggle_clipping()
            assert app.show_clipping is True
            assert app.pil_image is not base, "clip overlay not applied to image"
            app._toggle_clipping()
            assert app.show_clipping is False
        step("clipping", clipping)

        # N: vignette correction on/off in the preview (reloads the negative)
        def vignette_toggle():
            before = app.vignette_on
            app._toggle_vignette()
            assert app.vignette_on != before, "vignette toggle did not flip"
            assert app._neg_cache_key is None, "neg cache not invalidated"
            app._toggle_vignette()
            assert app.vignette_on == before, "vignette toggle not reversible"
        step("vignette_toggle", vignette_toggle)

        # K: the scanner-banding fix (specs/12). A camera roll is never looked
        # at, so K says so and changes nothing; a scanner roll (injected here)
        # toggles the view, and the close hand-off writes banding_results.txt
        # (the main stripe's mask file next to the scanner file + PATTERN; a
        # frame without its scanner file NOPATTERN) — which the real close must
        # REMOVE again once no frame has a band.
        def banding_toggle():
            import banding as bd
            import banding_pattern as bpat
            assert app._banding_roll() is None, "a camera roll carries a banding summary"
            assert app._dispatch_key(FakeKey("k")), "K is not bound"
            assert app.banding_on and not app.banding_btn.isVisible()
            img0 = app.images[app.current_idx]
            ew, eh = img0["width"], img0["height"]
            axis = "x" if ew >= eh else "y"
            n, m = 2 * max(ew, eh), 2 * min(ew, eh)     # a scanner file 2x the export
            j0 = int(0.67 * n)
            gain = [0.97, 0.94, 0.93, 0.93, 0.93, 0.93, 0.94, 0.97]
            band = {"axis": axis, "n": n, "w": n if axis == "x" else m,
                    "h": m if axis == "x" else n, "pos": j0 + 3.5, "amp": 1.0,
                    "fit_residual": 0.0, "j0": j0, "gain": gain,
                    "ev": math.log2(min(gain)), "sign": 1, "fold": 0.33,
                    "export_mirrored": False}
            roll = {"bands": [{"fold": 0.33, "sign": 1, "support": len(app.images)}],
                    "frames": len(app.images), "corrected": 1, "healed": [],
                    "skipped": {}}
            for d in app.images:
                d["banding_roll"] = roll
            img0["banding"] = [band]
            scans = session / "scans"
            scans.mkdir(exist_ok=True)
            scan = scans / f"{img0['stem']}.tif"
            sp = session / "source_paths.txt"
            sp_before = sp.read_text(encoding="utf-8") if sp.exists() else None
            try:
                app._update_banding_btn()
                assert app.banding_btn.isVisible(), "no banding button on a scanner roll"
                assert "fixed" in app._banding_status(img0)[0], app._banding_status(img0)
                app._toggle_banding()
                assert not app.banding_on and app._neg_cache_key is None
                assert "NOT CORRECTED" in app._banding_status(img0)[0]
                app._toggle_banding()
                assert app.banding_on
                # no scanner file: no fix (never one whose mask file is missing)
                sp.write_text(f"{img0['stem']}|{scan}\n", encoding="utf-8")
                app._write_banding_results(app.images)
                lines = (session / bd.RESULTS_FILENAME).read_text().splitlines()
                assert lines == [f"NOPATTERN|{d['stem']}" for d in app.images], lines
                # with it: the frame's PATTERN, its mask file = the main stripe's
                scan.write_bytes(b"not read")
                app._write_banding_results(app.images)
                lines = (session / bd.RESULTS_FILENAME).read_text().splitlines()
                heads = [l.split("|")[0] for l in lines]
                assert heads.count("PATTERN") == 1 and \
                    heads.count("NOPATTERN") == len(app.images) - 1, heads
                pl = next(l for l in lines if l.startswith("PATTERN|"))
                assert pl.split("|")[1] == img0["stem"], pl
                pfm = dict(f.split("=", 1) for f in pl.split("|")[2:])["pfm"]
                want = bpat.design([band], str(scan))
                assert Path(pfm).parent == scans and \
                    Path(pfm).read_bytes() == want["data"], "not the stripe's mask file"
                assert not any(l.startswith(("BAND|", "FORM|", "NOBAND|")) for l in lines)
            finally:
                for d in app.images:
                    d.pop("banding_roll", None)
                    d.pop("banding", None)
                if sp_before is None:
                    sp.unlink(missing_ok=True)
                else:
                    sp.write_text(sp_before, encoding="utf-8")
                shutil.rmtree(scans, ignore_errors=True)
                app.banding_on = True
                app._neg_cache_key = None
                app._update_banding_btn()
        step("banding_toggle", banding_toggle)

        # The faint bands (banding_pattern.py): your strength per frame (toolbar
        # slider, 0..200%) lands in the annotations, reaches the preview (the
        # negative reloads) and the hand-off (PATTERN + a mask file next to the
        # scanner file; 0% = NOPATTERN); the analysis' own dicts never change.
        def banding_pattern_strength():
            import banding as bd
            import banding_pattern as bpat
            img0 = app.images[app.current_idx]
            stem = img0["stem"]
            ew, eh = img0["width"], img0["height"]
            axis = "x" if ew >= eh else "y"
            n, m = 2 * max(ew, eh), 2 * min(ew, eh)
            j0 = int(0.67 * n)
            gain = [0.97, 0.94, 0.93, 0.93, 0.93, 0.93, 0.94, 0.97]
            rng = np.random.default_rng(3)
            e = cv2.GaussianBlur(rng.normal(0, 1, (3, n)), (31, 1), 0)
            e = 0.004 * e / np.abs(e).max()
            pat = {"version": bpat.VERSION, "n": n, "corr": bpat.encode_corr(e),
                   "rms": [0.3, 0.3, 0.3], "mix": [[0.5, 0.5]] * 3, "unit": 1.0,
                   "strength": 1.0}
            band = {"axis": axis, "n": n, "w": n if axis == "x" else m,
                    "h": m if axis == "x" else n, "pos": j0 + 3.5, "amp": 1.0,
                    "fit_residual": 0.0, "j0": j0, "gain": gain,
                    "ev": math.log2(min(gain)), "sign": 1, "fold": 0.33,
                    "export_mirrored": False, "pattern": pat}
            roll = {"bands": [{"fold": 0.33, "sign": 1, "support": len(app.images)}],
                    "frames": len(app.images), "corrected": 1, "healed": [],
                    "skipped": {}, "pattern": {"corrected": 1,
                                               "template_rms": [0.3, 0.3, 0.3],
                                               "skipped": {}}}
            scans = session / "scans"
            scans.mkdir(exist_ok=True)
            scan = scans / f"{stem}.tif"
            scan.write_bytes(b"not read")
            sp = session / "source_paths.txt"
            sp_before = sp.read_text(encoding="utf-8") if sp.exists() else None
            sp.write_text(f"{stem}|{scan}\n", encoding="utf-8")
            for d in app.images:
                d["banding_roll"] = roll
            img0["banding"] = [band]
            ann_file = session / f"{stem}{app.ANNOTATION_SUFFIX}"
            try:
                app._update_banding_btn()
                assert app.pattern_box.isVisible() or not app.root.isVisible(), \
                    "no faint-band control on a frame with a pattern"
                assert app._pattern_strength(img0) == 1.0
                app._set_pattern_strength(1.5)
                assert app.annotations[stem]["banding_strength"] == 1.5
                assert img0["banding"][0]["pattern"]["strength"] == 1.0, \
                    "the analysis' band dict was changed"
                assert app._frame_bands(img0)[0]["pattern"]["strength"] == 1.5
                assert json.loads(ann_file.read_text())["banding_strength"] == 1.5, \
                    "the strength was not saved with the annotations"
                assert "faint bands 150%" in app._banding_status(img0)[0], \
                    app._banding_status(img0)
                assert app.pattern_val.text() == "150%"
                app._neg_lin(img0)
                assert app._neg_cache_key[3] == 1.5, app._neg_cache_key
                app._step_pattern_strength(1)
                assert app.annotations[stem]["banding_strength"] == 1.55
                app._write_banding_results(app.images)
                lines = (session / bd.RESULTS_FILENAME).read_text().splitlines()
                pl = [l for l in lines if l.startswith("PATTERN|")]
                assert len(pl) == 1 and pl[0].split("|")[1] == stem, pl
                pfm = dict(f.split("=", 1) for f in pl[0].split("|")[2:])["pfm"]
                assert Path(pfm).is_file() and Path(pfm).parent == scans, pfm
                want = bpat.design([band], str(scan), 1.55)
                assert Path(pfm).read_bytes() == want["data"], "mask file not at 155%"
                assert sum(l.startswith("NOPATTERN|") for l in lines) == len(app.images) - 1
                app._set_pattern_strength(0.0)
                app._write_banding_results(app.images)
                lines = (session / bd.RESULTS_FILENAME).read_text().splitlines()
                # 0% = no faint bands / offsets; the main stripe's fix stays
                pl = [l for l in lines if l.startswith("PATTERN|")]
                assert len(pl) == 1 and pl[0].split("|")[1] == stem, pl
                pfm0 = dict(f.split("=", 1) for f in pl[0].split("|")[2:])["pfm"]
                want0 = bpat.design([band], str(scan), 0.0)
                assert Path(pfm0).read_bytes() == want0["data"] != want["data"], \
                    "0% is not the main stripe alone"
                app._set_pattern_strength(1.0)
                assert app.annotations[stem]["banding_strength"] is None
                assert "banding_strength" not in json.loads(ann_file.read_text())
                # a saved strength loads back
                data = json.loads(ann_file.read_text())
                data["banding_strength"] = 0.7
                fresh = app.new_annotation_state(img0)
                app.annotations[stem] = fresh
                app.deserialize_annotations(img0, data)
                assert app.annotations[stem]["banding_strength"] == 0.7
            finally:
                app.annotations[stem]["banding_strength"] = None
                app._auto_save(stem)
                for d in app.images:
                    d.pop("banding_roll", None)
                    d.pop("banding", None)
                if sp_before is None:
                    sp.unlink(missing_ok=True)
                else:
                    sp.write_text(sp_before, encoding="utf-8")
                shutil.rmtree(scans, ignore_errors=True)
                app._neg_cache_key = None
                app._update_banding_btn()
        step("banding_pattern_strength", banding_pattern_strength)

        # R: cycle fitted(session) -> GT(annotation) -> live(preset) review
        # source. Not a review session here, so R is a no-op; then inject a
        # 3-source review payload and verify the cycle + the button text.
        def review_toggle():
            assert not app.review_mode, "should not start in review mode"
            app._toggle_review_source()
            assert app.review_source == "fitted", "R changed source off-review"
            img = app.images[app.current_idx]
            base = dict(img["params"])
            live = dict(base); live["gamma"] = base["gamma"] + 1.0
            gt = dict(base); gt["gamma"] = base["gamma"] - 0.5
            img["review_kind"] = "inversion"
            img["review"] = {
                "fitted": {"params": base, "params_hex": img["params_hex"]},
                "gt": {"params": gt,
                       "params_hex": an.nm.encode_negadoctor_params(gt)},
                "live": {"params": live,
                         "params_hex": an.nm.encode_negadoctor_params(live)}}
            app.review_mode = True
            app.review_kind = "inversion"
            app.review_source = "fitted"
            app._apply_review_source()
            app._update_review_btn()
            assert abs(img["params"]["gamma"] - base["gamma"]) < 1e-9
            assert app.review_btn.text() == "Src: FITTED"
            app._toggle_review_source()                       # fitted -> GT
            assert app.review_source == "gt"
            assert abs(img["params"]["gamma"] - gt["gamma"]) < 1e-9, \
                "R did not swap in the GT params"
            assert app.review_btn.text() == "Src: GT"
            # Preset dropdown is DISABLED on a non-live (unmovable) source.
            assert not app.preset_combo.isEnabled(), \
                "preset combo must be disabled when viewing GT"
            app._toggle_review_source()                       # GT -> live
            assert app.review_source == "live"
            assert abs(img["params"]["gamma"] - live["gamma"]) < 1e-9, \
                "R did not swap in the live params"
            assert app.review_btn.text() == "Src: live"
            # ...and re-enabled when 'live' (the only preset-driven source) shows.
            assert app.preset_combo.isEnabled(), \
                "preset combo must be enabled when viewing live"
            app._toggle_review_source()                       # live -> fitted (wrap)
            assert app.review_source == "fitted"
            assert not app.preset_combo.isEnabled(), \
                "preset combo must be disabled when viewing fitted"
            assert abs(img["params"]["gamma"] - base["gamma"]) < 1e-9, \
                "R did not wrap back to fitted"
            assert app.review_btn.text() == "Src: FITTED"
            img.pop("review", None)
            img.pop("review_kind", None)
            app.review_mode = False
            app._update_preset_combo_state()   # back to readonly (not reviewing)
            assert app.preset_combo.isEnabled()
        step("review_toggle", review_toggle)

        # Negative-space colour under the corrected film-base rect
        def corrected_rect_rgb():
            corr = app.annotations[stem]["patch_corrections"].get("film_base")
            if not corr:
                return
            rgb = app._neg_rgb_at(img, corr)
            assert rgb and len(rgb) == 3, "no negative-space RGB for corrected rect"
        step("corrected_rect_rgb", corrected_rect_rgb)

        # Global film-base override: take the roll-wide base from the current
        # frame; every other frame's Dmin is transferred via the exposure-factor
        # ratio, the snapshot persists in the source annotation, and clearing
        # reverts it.
        def global_base_override():
            src = app.images[app.current_idx]
            rgb = app._effective_film_base_rgb(src)
            fac = app._frame_factor(src)
            if not rgb or not fac:
                return   # frame without a usable base/EXIF — nothing to test
            # preview only here (no background re-analysis thread); the full
            # re-analysis is driven synchronously in global_base_reanalyze
            app._set_global_base_from_current(reanalyze=False)
            assert app._base_preview_active(), "stale analysis not flagged as preview"
            assert app.global_base_override and \
                app.global_base_override["source_stem"] == src["stem"], \
                "global base not set"
            assert app.annotations[src["stem"]]["global_base"], "snapshot not stored"
            other = next((im for im in app.images
                          if im["stem"] != src["stem"]), None)
            if other is not None and app._frame_factor(other):
                exp = an.dmin_for_frame(rgb, fac, app._frame_factor(other))
                dmin = app._global_base_dmin(other)
                assert dmin and all(abs(a - b) < 1e-9 for a, b in zip(dmin, exp)), \
                    f"transfer wrong: {dmin} vs {exp}"
                params = app._corrected_params(other)
                assert params is not None and \
                    all(abs(a - b) < 1e-9 for a, b in zip(params["Dmin"], exp)), \
                    "override Dmin not in corrected params"
            app._clear_global_base_override(reanalyze=False)
            assert app.global_base_override is None, "override not cleared"
            assert not app.annotations[src["stem"]]["global_base"], \
                "snapshot not cleared"
            assert not app._base_preview_active(), "preview still active after clear"
        step("global_base_override", global_base_override)

        # Note on the selected patch
        def note():
            app._select_patch("film_base")
            app.set_selected_note("smoke note")
            app._auto_save(stem)
            assert app.annotations[stem]["patch_notes"].get("film_base") == "smoke note"
        step("note", note)

        # Copy params (Ctrl+C) from this frame, paste (Ctrl+V) onto another.
        # The ANNOTATED value is what gets copied, not the auto one; pasting
        # lands as print/wb overrides on the target. Restores both frames so
        # later assertions see untouched state.
        def copy_paste_params():
            if len(app.images) < 2:
                return
            src_idx = app.current_idx
            src_stem = app.images[src_idx]["stem"]
            sann = app.annotations[src_stem]
            saved_p = dict(sann["print_overrides"])
            saved_w = {k: list(v) for k, v in sann["wb_overrides"].items()}
            sann["print_overrides"]["gamma"] = 4.321          # annotated value
            sann["wb_overrides"]["shadows"] = [1.0, 0.9, 0.8]
            saved_sc = sann.get("crop_correction")
            sann["crop_correction"] = [10, 10, 50, 40]       # a crop on the source
            app._copy_params()
            assert set(app.params_clipboard) == {"source_stem", "print", "wb"},                 f"the clipboard carries more than the look: {set(app.params_clipboard)}"
            clip = app.params_clipboard
            assert clip and clip["source_stem"] == src_stem, "clipboard not set"
            assert abs(clip["print"]["gamma"] - 4.321) < 1e-9, \
                "copy took the auto gamma, not the annotated value"
            assert clip["wb"]["shadows"] == [1.0, 0.9, 0.8], \
                "copy took the auto wb, not the annotated value"
            assert set(clip["print"]) == set(dbg.PRINT_PARAMS), \
                "not all print params captured"
            assert set(clip["wb"]) == set(dbg.WB_NAME_OVR.values()), \
                "not both wb wheels captured"
            tgt_idx = next(i for i in range(len(app.images)) if i != src_idx)
            app._nav_image(tgt_idx - src_idx)
            tgt = app.images[app.current_idx]
            tann = app.annotations[tgt["stem"]]
            saved_tp = dict(tann["print_overrides"])
            saved_tw = {k: list(v) for k, v in tann["wb_overrides"].items()}
            saved_tc = tann.get("crop_correction")
            tann["crop_correction"] = [20, 15, 60, 45]       # the target's own crop
            app._paste_params()
            assert tann["crop_correction"] == [20, 15, 60, 45],                 "paste touched the target's crop"
            assert abs(tann["print_overrides"]["gamma"] - 4.321) < 1e-9, \
                "paste did not set the gamma override on the target"
            assert tann["wb_overrides"]["shadows"] == [1.0, 0.9, 0.8], \
                "paste did not set the wb override on the target"
            params = app._corrected_params(tgt)
            assert params is not None and abs(params["gamma"] - 4.321) < 1e-9, \
                "pasted override not reflected in the target's corrected params"
            tann["print_overrides"].clear(); tann["print_overrides"].update(saved_tp)
            tann["wb_overrides"].clear(); tann["wb_overrides"].update(saved_tw)
            app._nav_image(src_idx - app.current_idx)
            sann["print_overrides"].clear(); sann["print_overrides"].update(saved_p)
            sann["wb_overrides"].clear(); sann["wb_overrides"].update(saved_w)
            sann["crop_correction"] = saved_sc
            tann["crop_correction"] = saved_tc
        step("copy_paste_params", copy_paste_params)

        # Adjust -> Reset look (this frame / ALL frames): every print + wheel
        # edit goes (as C on each), crop + film base + notes stay, and Z brings
        # the look back. Restores everything afterwards.
        def reset_look():
            if len(app.images) < 2:
                return
            stems = [im["stem"] for im in app.images[:2]]
            saved = {s: {k: copy.deepcopy(app.annotations[s].get(k))
                         for k in dbg.SNAPSHOT_FIELDS} for s in stems}
            saved_snaps = {s: app.snapshots.get(s) for s in stems}
            cur = app.images[app.current_idx]["stem"]
            other = next(s for s in stems if s != cur)
            for s in stems:
                a = app.annotations[s]
                a["print_overrides"]["gamma"] = 4.4
                a["print_overrides"]["black"] = 0.12
                a["wb_overrides"]["highlights"] = [1.2, 1.1, 1.0]
                a["patch_notes"]["gamma"] = "keep me"
            app.annotations[cur]["crop_correction"] = [12, 11, 60, 44]
            app._reset_look()
            a = app.annotations[cur]
            assert not a["print_overrides"] and not a["wb_overrides"], \
                "reset look left an edit on this frame"
            assert a["crop_correction"] == [12, 11, 60, 44], "reset look dropped the crop"
            assert a["patch_notes"].get("gamma") == "keep me", "reset look dropped a note"
            assert app.annotations[other]["print_overrides"], \
                "'this frame' reset touched another frame"
            on_disk = json.loads((Path(app.session_dir)
                                  / f"{cur}_annotations.json").read_text())
            assert not on_disk.get("print_overrides") and not on_disk.get("wb_overrides"), \
                "the reset was not saved"
            app._restore_snapshot()                     # Z: the look is back
            assert app.annotations[cur]["print_overrides"].get("gamma") == 4.4, \
                "Z did not bring the reset look back"
            asked = []
            app._confirm_reset_look = lambda n: asked.append(n) or False
            app._reset_look(all_frames=True)             # declined: nothing changes
            assert asked and all(app.annotations[s]["print_overrides"] for s in stems), \
                "a declined 'all frames' reset changed something"
            app._confirm_reset_look = lambda n: True
            app._reset_look(all_frames=True)
            assert all(not app.annotations[s]["print_overrides"]
                       and not app.annotations[s]["wb_overrides"] for s in stems), \
                "'all frames' reset left an edit"
            assert app.annotations[cur]["crop_correction"] == [12, 11, 60, 44], \
                "'all frames' reset dropped a crop"
            del app._confirm_reset_look
            for s in stems:
                for k, v in saved[s].items():
                    app.annotations[s][k] = v
                if saved_snaps[s] is None:
                    app.snapshots.pop(s, None)
                else:
                    app.snapshots[s] = saved_snaps[s]
                app._auto_save(s)
            app._sync_wheels()
            app._populate_items_list()
        step("reset_look", reset_look)

        # Ctrl+C must COPY (not clear) regardless of keyboard layout. The
        # physical-key dispatcher fires by key POSITION (keycode), so a non-Latin
        # layout — where <Control-c>'s keysym never matches — must still copy and
        # NOT fall through to the plain-c "clear correction". Drive _dispatch_key
        # directly with Ctrl held on the C/V key codes.
        def ctrl_layout_independent():
            if sys.platform != "win32":
                return
            assert ord("C") in app._phys_ctrl_keymap \
                and ord("V") in app._phys_ctrl_keymap, \
                "Ctrl+C/V not routed through the physical-key dispatcher"
            saved = dict(app.annotations[stem]["print_overrides"])
            saved_clip = app.params_clipboard
            app.canvas.focus_set()                 # not a text widget: shortcuts live
            app._select_patch("gamma")
            app.annotations[stem]["print_overrides"]["gamma"] = 4.2
            app.params_clipboard = None
            app._dispatch_key(FakeKey("C", ctrl=True))
            assert app.params_clipboard is not None, "Ctrl+C did not copy"
            assert "gamma" in app.annotations[stem]["print_overrides"], \
                "Ctrl+C fell through to clear correction (the layout bug)"
            # plain C (no Ctrl) still clears the selected correction
            app._dispatch_key(FakeKey("C"))
            assert "gamma" not in app.annotations[stem]["print_overrides"], \
                "plain C no longer clears the correction"
            app.annotations[stem]["print_overrides"].clear()
            app.annotations[stem]["print_overrides"].update(saved)
            app.params_clipboard = saved_clip
        step("ctrl_layout_independent", ctrl_layout_independent)

        # Color-wheel footer sizing: the wheels must grow to fill the footer
        # pane WITHOUT pushing the darktable-entry boxes off the bottom (the
        # chrome height is reserved live, not hardcoded). Drive a resize and
        # assert both wheels + chrome fit inside the pane.
        def wheel_resize():
            def fits(pane_h, what):
                sizes = [w.size for w in app.wheels.values()]
                assert all(s >= dbg.ColorWheel.MIN_SIZE for s in sizes), sizes
                # entries fit: 2 wheels + measured chrome stay within the pane
                chrome = app._footer_chrome_h()
                assert sum(sizes) + chrome <= pane_h + 2, \
                    f"wheels+chrome overflow ({what}): {sizes} + {chrome} > {pane_h}"
            qapp.processEvents()
            # a synthetic pane size: checked BEFORE the event loop runs, since
            # the wheels' new size can make Qt re-lay out the real pane, whose
            # own resize event then (correctly) refits them to ITS height
            app._resize_wheels(ev(width=app.scaled(360), height=app.scaled(560)))
            fits(app.scaled(560), "synthetic 560")
            qapp.processEvents()
            fits(app._wheel_wrap.parentWidget().height(), "real pane")
        step("wheel_resize", wheel_resize)

        # No pane reflow (user, 2026-12-12): a wide window / tall frame leaves
        # horizontal slack beside the height-fit image, but the right panel
        # keeps its width (the same for portrait and landscape frames).
        def pane_no_reflow():
            before = app.paned.sizes()[2]
            app.root.resize(2200, 760)
            qapp.processEvents()
            app._reflow_panes()
            qapp.processEvents()
            iw = app.paned.sizes()[2]
            assert abs(iw - before) <= 2, \
                f"item pane width changed {before} -> {iw}"
        step("pane_no_reflow", pane_no_reflow)

        # View toggles
        step("view_negative", lambda: app._toggle_view())
        step("view_inverted", lambda: app._toggle_view())

        # Clear the film-base correction
        def clear():
            app._select_patch("film_base")
            ccx, ccy = to_canvas(img["width"] // 3, img["height"] // 3)
            app._on_left_press(ev(ccx, ccy, ctrl=True))
            app._on_left_release(ev(ccx, ccy, ctrl=True))
            assert "film_base" in app.annotations[stem]["patch_corrections"]
            app._clear_correction()
            assert "film_base" not in app.annotations[stem]["patch_corrections"]
        step("clear_correction", clear)

        # Leaving a CORRECTED frame bakes the correction into its sidebar
        # thumbnail; clearing the correction reverts the thumbnail on the next
        # leave (the strip mirrors the edited look).
        def corrected_thumb_on_leave():
            leaving = app.current_idx
            other = leaving + 1 if leaving + 1 < len(app.images) else leaving - 1
            lstem = app.images[leaving]["stem"]
            saved_ann = copy.deepcopy(app.annotations[lstem])
            # clean baseline so the revert assertion is unambiguous
            app.annotations[lstem] = app.new_annotation_state(app.images[leaving])
            if hasattr(app, "_corrected_thumbs"):
                app._corrected_thumbs.discard(leaving)
            before = app.lb_photos[leaving]
            app.annotations[lstem]["print_overrides"]["gamma"] = 4.2
            app._nav_image(other - leaving)
            assert leaving in app._corrected_thumbs, \
                "leaving a corrected frame did not bake its thumbnail"
            assert app.lb_photos[leaving] is not None \
                and app.lb_photos[leaving] is not before, \
                "corrected thumbnail not applied to the strip"
            app._nav_image(leaving - app.current_idx)
            app.annotations[lstem]["print_overrides"].clear()
            app._nav_image(other - leaving)
            assert leaving not in app._corrected_thumbs, \
                "clearing corrections did not drop the frame from the baked set"
            app.annotations[lstem] = saved_ann
            app._nav_image(leaving - app.current_idx)
        step("corrected_thumb_on_leave", corrected_thumb_on_leave)

        # Run mode (Lua launches `debug_ui.py --run`): the UI analyzes the roll
        # ITSELF and STREAMS each finalized frame into the live view via
        # on_frame_done, with progress ticks. Exercise the streaming + the base
        # add_image() row append (reverting it so later steps see clean state).
        def run_mode_initial():
            seen, prog, thumbs = [], [], []
            def on_fr(fr, rl):
                d = an.frame_session_dict(fr, rl)
                if not d:
                    return
                seen.append(d)
                # the streamed thumbnail is rendered from the analysis buffer
                # (fr["_loaded"]) — no TIFF re-decode
                loaded = fr.get("_loaded")
                if loaded is not None:
                    thumbs.append(app._render_thumb_from_lin(loaded[1], fr["params"]))
            frames, roll = app._call_process_roll(
                None, lambda d, t: prog.append((d, t)), on_frame_done=on_fr)
            assert prog, "no progress ticks emitted"
            good = [s for s in seen if s]
            assert len(good) == len(app.images), \
                f"on_frame_done streamed {len(good)} != {len(app.images)} frames"
            assert good[0]["stem"] and "params" in good[0], "streamed dict malformed"
            assert len(thumbs) == len(app.images) and all(t is not None for t in thumbs), \
                "streamed thumbnails not rendered from the analysis buffer"
            # base.add_image appends a row; _apply_stream_thumb fills its bitmap
            # directly (no re-decode). Revert after, to keep later steps pristine.
            n0 = len(app.images)
            i = app.add_image(copy.deepcopy(app.images[0]), render_thumb=False)
            app._apply_stream_thumb(i, thumbs[0])
            assert app.lb_photos[i] is not None, "_apply_stream_thumb set no bitmap"
            assert len(app.images) == n0 + 1 and len(app.lb_rows) == n0 + 1 \
                and app.lb_list.count() == n0 + 1, "add_image did not add a row"
            app.images.pop()
            app.lb_list.takeItem(app.lb_list.row(app.lb_rows.pop()))
            app.lb_photos.pop()
        step("run_mode_initial", run_mode_initial)

        # The first-scan "Analyzing…" overlay is drawn ON the canvas (label +
        # progress bar), stays centered on resize, and tracks the %.
        def analyzing_overlay():
            app._show_canvas_message("Analyzing roll…")
            items = app.canvas.find_withtag("analyzing_msg")
            assert len(items) >= 4, "overlay missing (backdrop + label + bar + pct)"
            cw = app.canvas.width()
            texts = [i for i in items if app.canvas.type(i) == "text"]
            assert texts, "overlay has no text item"
            tx = app.canvas.coords(texts[0])[0]
            assert abs(tx - cw / 2) < 3, f"overlay text not centered: {tx} vs {cw/2}"
            app._set_analyzing_pct(40.0)
            assert abs(app._prog_target - 40.0) < 1e-9, "real target not stored"
            # the displayed value eases toward the target (monotonic, never past)
            app._animate_progress()
            assert 0.0 < app._analyzing_pct <= 40.0, \
                f"displayed pct should ease up toward target: {app._analyzing_pct}"
            app._on_canvas_configure(ev())     # simulated resize re-centers it
            assert app.canvas.find_withtag("analyzing_msg"), "overlay lost on resize"
            app._clear_canvas_message()
            assert app._prog_anim_job is None, "animator not cancelled on clear"
            assert not app.canvas.find_withtag("analyzing_msg"), "overlay not cleared"
            assert app._analyzing is False
        step("analyzing_overlay", analyzing_overlay)

        # Preset selector: re-run the WHOLE analysis under a named preset on the
        # fly. Drive the worker synchronously (no Tk thread) + _finish_reanalysis
        # to swap the img_dicts, then restore the pristine "(as exported)"
        # session. Exercises frame_session_dict reuse + the cache invalidation.
        def preset_reanalyze():
            assert "default" in [app.preset_combo.itemText(k) for k in range(app.preset_combo.count())], \
                "preset dropdown missing the bundled 'default'"
            # A plain export ("(as exported)") IS the preset that produced it
            # (start_preset, else $NEGA_PRESET/"default"); the cache is seeded
            # under that NAME so selecting it is an instant hit, not a re-run.
            import auto_negadoctor as _an
            exported_as = app.start_preset or _an.DEFAULT_PRESET
            assert exported_as in app._preset_cache, \
                "exported session not seeded into the cache under its preset name"
            cur = app.current_idx
            orig_gamma = app.images[cur]["params"]["gamma"]
            app._reanalysis_queue = queue.Queue()
            app._reanalysis_worker("default")
            # the worker emits ("progress", d, t) items then a final
            # ("result", result); drain to the result and check we saw progress.
            saw_progress = False
            result = None
            while result is None:
                item = app._reanalysis_queue.get_nowait()
                if item[0] == "progress":
                    saw_progress = True
                else:
                    result = item[1]
            assert saw_progress, "reanalysis emitted no progress updates"
            assert result["error"] is None and result["images"] \
                and len(result["images"]) == len(app.images), \
                f"reanalysis failed: {result['error']}"
            app._reanalyzing = True             # _finish re-enables the combobox
            app._finish_reanalysis(result)
            assert app._current_preset_label == "default", "preset label not set"
            assert app.pil_image is not None, "no render after preset swap"
            # _finish_reanalysis memoizes the result under its label.
            assert "default" in app._preset_cache, \
                "reanalysis result not memoized in _preset_cache"
            default_gamma = app.images[cur]["params"]["gamma"]
            # "(as exported)" restores the original session params exactly
            app.preset_var.set(app._PRESET_AS_EXPORTED)
            app._on_preset_selected()
            assert app._current_preset_label == app._PRESET_AS_EXPORTED
            assert abs(app.images[cur]["params"]["gamma"] - orig_gamma) < 1e-9, \
                "'(as exported)' did not restore the original params"
            # Switching BACK to "default" must serve from the cache: instant
            # (no _start_reanalysis, so _reanalyzing stays False) and identical.
            app.preset_var.set("default")
            app._on_preset_selected()
            assert app._current_preset_label == "default", "cache hit didn't swap label"
            assert app._reanalyzing is False, "cache hit wrongly kicked off a re-run"
            assert abs(app.images[cur]["params"]["gamma"] - default_gamma) < 1e-9, \
                "cached preset params differ from the re-run"
        step("preset_reanalyze", preset_reanalyze)

        # Preset PERSISTENCE: switching the active preset must re-write the
        # on-disk {stem}_debug_nega.json so a copied folder is self-contained GT
        # (the bug: switches updated only in-memory img_dicts, leaving the saved
        # params/constants on the start preset). Switch to a bundled preset, then
        # back to "(as exported)", asserting the disk tracks the screen each time.
        def preset_persist():
            import auto_negadoctor as _an
            listed = [app.preset_combo.itemText(k)
                      for k in range(app.preset_combo.count())]
            # any bundled preset other than the one on screen ("default" when
            # it isn't), so deleting an old preset never breaks this step
            others = [n for n in listed
                      if not n.startswith("(") and n != app._current_preset_label]
            assert others, f"no other bundled preset in the dropdown: {listed}"
            pname = "default" if "default" in others else others[0]
            cur = app.current_idx
            stem0 = app.images[cur]["stem"]
            sess_file = session / f"{stem0}_debug_nega.json"
            app._reanalysis_queue = queue.Queue()
            app._reanalysis_worker(pname)
            result = None
            while result is None:
                item = app._reanalysis_queue.get_nowait()
                if item[0] != "progress":
                    result = item[1]
            assert result["error"] is None, f"reanalysis failed: {result['error']}"
            app._reanalyzing = True
            app._finish_reanalysis(result)   # -> _apply_reanalysis_result -> persist
            assert app._current_preset_label == pname, "label not switched"
            disk = json.loads(sess_file.read_text())
            assert disk.get("preset") == pname, \
                f"on-disk session not stamped with the preset: {disk.get('preset')}"
            want = _an.frame_constants(_an._tuning.load(pname))
            assert (disk["constants"]["INVERSION_NN_MODEL"]
                    == want["INVERSION_NN_MODEL"]), \
                "on-disk constants block is not the active preset's"
            assert disk["params"]["D_max"] == app.images[cur]["params"]["D_max"], \
                "on-disk params out of sync with the on-screen (switched) params"
            assert (app.data["constants"]["INVERSION_NN_MODEL"]
                    == want["INVERSION_NN_MODEL"]), \
                "in-memory constants (report source) not refreshed on switch"
            # "(as exported)" re-bakes the ORIGINAL saved base (here: preset None,
            # the un-migrated start state).
            app.preset_var.set(app._PRESET_AS_EXPORTED)
            app._on_preset_selected()
            disk2 = json.loads(sess_file.read_text())
            assert disk2.get("preset") == app._exported_preset_name, \
                "'(as exported)' did not restore the saved preset name on disk"
        step("preset_persist", preset_persist)

        # Global film-base RE-ANALYSIS: set the override, run the whole roll
        # against it (worker driven synchronously), and check every frame's
        # analyzed Dmin is the exposure-transferred override, the preview is
        # off (params already carry it), the source frame is the GLOBAL winner,
        # the session on disk records it, and clearing reverts to the auto
        # analysis from the cache/export without a re-run.
        def global_base_reanalyze():
            usable = [k for k, im in enumerate(app.images)
                      if app._effective_film_base_rgb(im) and app._frame_factor(im)]
            if not usable or len(app.images) < 2:
                return
            # prefer a NON-winner source so the override really differs
            src_idx = next((k for k in usable if not (app.images[k].get("film_base")
                                                      or {}).get("is_global_winner")),
                           usable[0])
            app._load_image_by_idx(src_idx)
            src_stem = app.images[src_idx]["stem"]
            label_before = app._current_preset_label
            app._set_global_base_from_current(reanalyze=False)
            assert app._base_preview_active(), "override not pending re-analysis"
            ovr = app._override_for_analysis()
            app._reanalysis_queue = queue.Queue()
            app._reanalysis_worker(app._current_preset_label, ovr)
            result = None
            while result is None:
                item = app._reanalysis_queue.get_nowait()
                if item[0] != "progress":
                    result = item[1]
            assert result["error"] is None, f"base re-analysis failed: {result['error']}"
            app._reanalyzing = True
            app._finish_reanalysis(result)
            assert not app._base_preview_active(), "preview still on after re-analysis"
            for im in app.images:
                fac = app._frame_factor(im)
                if not fac or not im.get("params"):
                    continue
                exp = an.dmin_for_frame(ovr["winner_rgb"], ovr["winner_factor"], fac)
                assert all(abs(a - b) < 1e-9 for a, b in zip(im["params"]["Dmin"], exp)), \
                    f"{im['stem']}: analyzed Dmin {im['params']['Dmin']} != override {exp}"
                assert app._global_base_dmin(im) is None, \
                    f"{im['stem']}: Dmin preview applied on top of a matching analysis"
                fb = im["film_base"]
                assert fb.get("base_override") and fb.get("auto_base") is not None
                assert fb["is_global_winner"] == (im["stem"] == src_stem), \
                    "override source is not the GLOBAL winner"
            disk = json.loads((session / f"{src_stem}_debug_nega.json").read_text())
            assert disk["film_base"].get("base_override"), \
                "forced film base not persisted in the session"
            # Clear -> preview of the auto winner, then the auto analysis comes
            # back from the export/cache instantly (no background run).
            app._clear_global_base_override(reanalyze=False)
            assert app._base_preview_active(), "clear did not flag the auto revert"
            src = next(im for im in app.images if im["stem"] == src_stem)
            auto = src["film_base"]["auto_base"]
            other = next(im for im in app.images if app._frame_factor(im))
            exp = an.dmin_for_frame(auto["winner_rgb"], auto["winner_factor"],
                                    app._frame_factor(other))
            got = app._global_base_dmin(other)
            assert got and all(abs(a - b) < 1e-9 for a, b in zip(got, exp)), \
                "cleared-override preview is not the auto winner"
            app._reanalyze_for_base(explicit=True)
            assert app._reanalyzing is False, "auto revert should be a cache hit"
            assert not app._base_preview_active(), "auto analysis not restored"
            assert app._current_preset_label == label_before
            assert not (app.images[0].get("film_base") or {}).get("base_override")
        step("global_base_reanalyze", global_base_reanalyze)

        # a film-base correction that reaches the close (the report lists it)
        def keep_a_base_patch():
            app.annotations[stem]["patch_corrections"]["film_base"] = [10, 10, 40, 20]
            app._auto_save(stem)
        step("keep_a_base_patch", keep_a_base_patch)

        # Orientation: darktable's turn is shown, Ctrl+] / Ctrl+[ turn the frame
        # (the view, thumbnail, pipette and every rect go through the turn; the
        # annotations stay in the export's frame), the apply output carries the
        # flip + the crop in its frame. Left turned for the close (verified in
        # verify_applied_results / verify_outputs).
        def orientation():
            from common import orientation as ori
            if not oriented:
                return
            app._load_image_by_idx(0)
            assert app.images[0]["stem"] == oriented[0], "frames not in stem order"
            W, H = img["width"], img["height"]
            if len(app.images) > 1:
                other = app.images[1]
                assert app._auto_turn(other) == ori.CW, app._auto_turn(other)
                assert app.view_size(other) == (other["height"], other["width"])
            assert app._turn_of(img) == ori.NONE and app.view_size(img) == (W, H)
            assert app._dispatch_key(FakeKey("]", ctrl=True, vk=0xDD)), "Ctrl+] unbound"
            assert app.annotations[stem]["orientation"] == ori.CW
            assert app.view_size(img) == (H, W) and app._view_pil().size == (H, W)
            assert app._display_rgb_array().shape[:2] == (W, H), "pipette not turned"
            assert "TURNED" in app.canvas_status.text(), app.canvas_status.text()
            src = app.lb_thumb_src.get(0)
            if src is not None:
                assert app.present_thumb(0, src).size == src.size[::-1]
            assert app._dispatch_key(FakeKey("[", ctrl=True, vk=0xDB)), "Ctrl+[ unbound"
            assert app.annotations[stem]["orientation"] is None, "back = darktable's"
            app._turn_frame(2)
            app._reset_turn()
            assert app.annotations[stem]["orientation"] is None
            app._turn_frame(1)                     # leave it turned clockwise
            # a crop drawn on the TURNED view lands unturned: view (vx, vy) =
            # (H - y, x) for a clockwise turn
            app._select_patch(dbg.CROP_NAME)
            app.on_rubber_band(100, 50, 400, 700, False)
            want = [50, H - 400, 650, 300]
            assert app.annotations[stem]["crop_correction"] == want, \
                (app.annotations[stem]["crop_correction"], want)
            x0, y0, x1, y1 = app._rect_to_canvas(want)
            (ax, ay), (bx, by) = to_canvas(100, 50), to_canvas(400, 700)
            assert max(abs(x0 - ax), abs(y0 - ay), abs(x1 - bx), abs(y1 - by)) <= 1, \
                ((x0, y0, x1, y1), (ax, ay, bx, by))
            # grab the LEFT edge as seen (= the export's bottom edge) and drag it
            app._clear_selection()
            cx, cy = to_canvas(100, 375)
            mx, my = to_canvas(150, 375)
            app._on_left_press(ev(cx, cy))
            assert app._crop_drag_edge == "left", app._crop_drag_edge
            app._on_left_drag(ev(mx, my))
            app._on_left_release(ev(mx, my))
            got = app.annotations[stem]["crop_correction"]
            assert got[0] == 50 and got[2] == 650 and got[1] == H - 400 \
                and abs(got[3] - 250) <= 2, got
            # the apply output: this frame gets the flip of base + turn, the
            # crop in that flip's frame
            flip, turn = app._apply_flip(img)
            assert flip == (ori.compose(1, ori.CW), 1) and turn == ori.CW, (flip, turn)
            app._select_patch(dbg.CROP_NAME)
            app._clear_correction()
            app._clear_selection()
            saved = json.loads((session / f"{stem}_annotations.json").read_text())
            assert saved.get("orientation") == {"auto": 0, "corrected": ori.CW}, \
                saved.get("orientation")
            assert saved.get("shown", {}).get("orientation") == ori.CW, \
                saved.get("shown", {}).get("orientation")
        step("orientation", orientation)

        step("clear_selection", lambda: app._clear_selection())
        step("close", lambda: app._on_close())

        # Verify persisted outputs
        def verify_outputs():
            ann_path = session / f"{stem}_annotations.json"
            assert ann_path.exists(), "annotations json missing"
            data = json.loads(ann_path.read_text())
            assert data["patch_corrections"]["film_base"]["corrected"], "no corrected rect"
            assert "highlights" not in data["patch_corrections"], data["patch_corrections"]
            assert data["patch_notes"].get("film_base") == "smoke note"
            assert "black" in data["print_overrides"], "print override not saved"
            assert data["print_overrides"]["black"]["applied"] is not None
            assert "shadows" in data["wb_overrides"], "wb override not saved"
            assert data["wb_overrides"]["shadows"]["applied"] is not None
            assert data["wb_overrides"]["shadows"]["corrected"], "no chosen wb"
            report = session / "debug_report.txt"
            assert report.exists(), "debug_report.txt missing"
            txt = report.read_text(encoding="utf-8")
            assert "CORRECTED PATCHES" in txt
            assert "PRINT PARAM OVERRIDES" in txt
            assert "WB WHEEL OVERRIDES" in txt
        step("verify_outputs", verify_outputs)

        # Annotate+apply: applied_results.txt is written on close, one OK line
        # per frame with a 152-char param blob and a crop field (auto border
        # where no user crop), parseable the way the Lua side reads it.
        def verify_applied_results():
            ap = session / dbg.NegadoctorDebugUI.APPLIED_RESULTS_FILENAME
            assert ap.exists(), "applied_results.txt missing"
            lines = [l for l in ap.read_text().splitlines() if l.strip()]
            ok = [l for l in lines if l.startswith("OK|")]
            assert len(ok) == len(app.images), \
                f"expected {len(app.images)} OK lines, got {len(ok)}"
            by_stem = {d["stem"]: d for d in app.images}
            for line in ok:
                _, stem, rest = line.split("|", 2)
                fields = rest.split("|")
                pj, cj = fields[0], fields[1]
                extra = dict(f.split("=", 1) for f in fields[2:])
                assert pj.startswith("params=") and len(pj) - 7 == 152, \
                    f"bad params blob: {pj[:20]}"
                cval = cj.split("=", 1)[1]
                if oriented:
                    from common import orientation as ori
                    want = {oriented[0]: {"flip": str(ori.compose(1, ori.CW)),
                                          "flip_base": "1"}}
                    if len(oriented) > 1:     # darktable's own turn: kept
                        want[oriented[1]] = {"flip": str(SMOKE_TURNED),
                                             "flip_base": "1"}
                    assert extra == want.get(stem, {}), (stem, extra)
                    if cval != "none" and stem in want:
                        img_s = by_stem[stem]
                        exp = ori.map_positions(app._apply_flip(img_s)[1],
                                                app._crop_positions(img_s))
                        got = [float(v) for v in cval.split(",")]
                        assert max(abs(a - b) for a, b in zip(got, exp)) < 1e-5, \
                            (stem, got, exp)
                if cval != "none":
                    parts = [float(v) for v in cval.split(",")]
                    assert len(parts) == 4 and parts[2] > parts[0] \
                        and parts[3] > parts[1], f"bad crop: {cval}"
        step("verify_applied_results", verify_applied_results)

        # Close dialog: the decision file records apply/delete-temp for the Lua
        # side (here auto-confirmed => apply=1, delete_temp=0 by default).
        def verify_close_choices():
            cp = session / dbg.NegadoctorDebugUI.CLOSE_CHOICES_FILENAME
            assert cp.exists(), "close_choices.txt missing"
            txt = cp.read_text()
            assert "apply=1" in txt, f"expected apply=1, got: {txt!r}"
            assert "delete_temp=0" in txt, f"expected delete_temp=0, got: {txt!r}"
        step("verify_close_choices", verify_close_choices)

        # a camera roll: no banding hand-off (banding_toggle's file was removed)
        def verify_no_banding_results():
            import banding as bd
            assert not (session / bd.RESULTS_FILENAME).exists(), \
                "a stale banding_results.txt survived the close of a camera roll"
        step("verify_no_banding_results", verify_no_banding_results)

        QtCore.QTimer.singleShot(0, bw_phase)

    def finish():
        if failures:
            print("SMOKE FAILURES:")
            for f in failures:
                print(f)
            exit_code[0] = 1
        else:
            if cleanup:
                shutil.rmtree(session, ignore_errors=True)
            print("SMOKE OK")
        qapp.exit(exit_code[0])

    def bw_phase():
        """A black & white roll: no colour anywhere — one luma histogram curve +
        a luma pipette, no wheels, no wb / highlight-patch rows, wb overrides
        ignored, and a neutral render."""
        bw_session = build_session(bw=True) if cleanup else None
        if bw_session is None:
            print("SMOKE: no black & white ground-truth roll — B&W UI pass skipped")
            finish()
            return
        bw_app = dbg.NegadoctorDebugUI(str(bw_session))
        bw_app.show()

        def run():
            def check():
                img = bw_app.images[bw_app.current_idx]
                assert img.get("bw"), "expected a B&W session"
                assert bw_app._histogram_mono(), "histogram must be mono"
                bw_app._refresh_histogram()
                assert bw_app._hist_data is None or len(bw_app._hist_data) == 1, \
                    "one luma curve"
                assert bw_app._wheel_wrap.isHidden(), "wheels must be hidden"
                assert not bw_app._bw_footer_note.isHidden(), "B&W note missing"
                # no wheels: the item table takes their space (no empty footer
                # beside a scrolling table)
                qapp.processEvents()
                bw_app._refit_item_table()
                foot = bw_app.item_footer_height()
                assert foot is not None and foot < 120, f"B&W footer height {foot}"
                bottom = bw_app.item_vpaned.sizes()[1]
                assert bottom <= foot + 2, f"B&W footer keeps {bottom}px (needs {foot})"
                assert bw_app.item_tree.verticalScrollBar().maximum() == 0, \
                    "B&W item table scrolls beside an empty footer"
                names = [r["name"] for r in bw_app.item_rows()]
                assert "highlights" not in names, names
                assert not any(n in dbg.WB_NAMES for n in names), names
                ann = bw_app.annotations[img["stem"]]
                ann["wb_overrides"]["shadows"] = [1.0, 0.5, 0.5]
                p = bw_app._corrected_params(img) or img["params"]
                assert list(p["wb_low"]) == list(img["params"]["wb_low"]), \
                    "a wb override must not reach a B&W frame"
                del ann["wb_overrides"]["shadows"]
                bw_app._select_patch("wb_shadows")
                assert bw_app.selected_patch != "wb_shadows", "keys 2/3 on B&W"
                assert bw_app.item_panel_header_text().startswith("B&W"),                     bw_app.item_panel_header_text()
                arr = bw_app._display_rgb_array()
                m = arr.reshape(-1, 3).mean(axis=0)
                assert float(m.max() - m.min()) < 2.0, f"B&W render tinted: {m}"
            step("bw_ui", check)
            bw_app.CLOSE_DIALOG = False
            step("bw_close", lambda: bw_app._on_close())
            shutil.rmtree(bw_session, ignore_errors=True)
            finish()

        QtCore.QTimer.singleShot(2500, run)

    QtCore.QTimer.singleShot(2500, actions)
    qapp.exec()
    sys.exit(exit_code[0])


if __name__ == "__main__":
    main()
