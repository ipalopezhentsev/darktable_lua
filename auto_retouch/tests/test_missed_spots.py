"""Pure-function guards for the missed-dust / missed-stroke -> healable-spot
conversion used by the apply-from-folder flow (debug_ui apply_mode and the live
preview both go through these). Fixture-free, no Tk, no images — always runs.

Run: uv run python tests/test_missed_spots.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import detect_dust as d


def _ok(cond, msg):
    if not cond:
        print(f"  [FAIL] {msg}")
        raise SystemExit(1)
    print(f"  [PASS] {msg}")


def test_missed_dust_to_spot():
    dets = [{"brush_radius_px": 10.0}, {"brush_radius_px": 20.0},
            {"brush_radius_px": 30.0}]

    # legacy {cx,cy}-only -> sized from the detected MEDIAN, kind=dot
    s = d.missed_dust_to_spot({"cx": 100, "cy": 200}, dets, None)
    _ok(s["kind"] == "dot" and s["cx"] == 100 and s["cy"] == 200, "dot at click coords")
    _ok(abs(s["brush_radius_px"] - 20.0) < 1e-6, "radius = median of detected (20)")
    _ok("src_cx" not in s, "no source without buffers (XMP writer uses fixed offset)")

    # user-stored radius + source are HONORED
    s2 = d.missed_dust_to_spot(
        {"cx": 5, "cy": 6, "brush_radius_px": 42.0, "src_cx": 1, "src_cy": 2}, dets, None)
    _ok(abs(s2["brush_radius_px"] - 42.0) < 1e-6, "stored radius honored")
    _ok(s2["src_cx"] == 1.0 and s2["src_cy"] == 2.0, "stored source honored")

    # no detections + no buffers -> frame-relative floor (>= MIN_BRUSH_FRAC*min_dim)
    min_brush = d.MIN_BRUSH_FRAC * 4000
    s3 = d.missed_dust_to_spot({"cx": 0, "cy": 0}, [], None, min_dim=4000)
    _ok(s3["brush_radius_px"] >= min_brush, "fallback radius >= MIN_BRUSH_FRAC*min_dim")

    # radius is clamped to MIN_BRUSH_FRAC*min_dim even if a tiny value is stored
    s4 = d.missed_dust_to_spot({"cx": 0, "cy": 0, "brush_radius_px": 0.1}, dets, None, min_dim=4000)
    _ok(abs(s4["brush_radius_px"] - min_brush) < 1e-6, "tiny stored radius clamped to MIN_BRUSH_FRAC*min_dim")


def test_missed_stroke_to_spot():
    ms = {"path": [[10.0, 10.0], [100.0, 12.0], [200.0, 8.0]], "stroke_width_px": 6.0}
    sp = d.missed_stroke_to_spot(ms, min_dim=4000)
    _ok(sp is not None and sp["kind"] == "stroke", "stroke spot built")
    _ok(len(sp["path"]) == 3, "path carried through")
    _ok(sp["brush_radius_px"] >= d.DEFAULT_TUNING.STROKE_MIN_BORDER_FRAC * 4000,
        "stroke brush >= STROKE_MIN_BORDER_FRAC*min_dim")

    # too-short path -> None (nothing to heal)
    _ok(d.missed_stroke_to_spot({"path": [[1, 1]]}, 4000) is None, "1-point path -> None")
    _ok(d.missed_stroke_to_spot({"path": []}, 4000) is None, "empty path -> None")


def test_prepare_source_buffers_signature():
    _ok(callable(d.prepare_source_buffers), "prepare_source_buffers is callable")
    _ok(d.prepare_source_buffers("/no/such/file.jpg") is None,
        "prepare_source_buffers returns None on a missing image")


def _bare_ui():
    import importlib.util
    here = os.path.dirname(os.path.abspath(__file__))
    feature = os.path.dirname(here)
    sys.path.insert(0, os.path.dirname(feature))          # repo root -> common
    spec = importlib.util.spec_from_file_location(
        "dust_debug_ui", os.path.join(feature, "debug_ui.py"))
    dbg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dbg)
    ui = dbg.DustDebugUI.__new__(dbg.DustDebugUI)
    for name in ("_auto_save", "_redraw_markers", "_populate_items_list"):
        setattr(ui, name, lambda *a, **k: None)
    ui.info = []
    ui._set_info_text = ui.info.append
    return dbg, ui


def test_drawn_thread_width():
    """A hand-drawn thread's default width is a fraction of the short side (it
    was a fixed pixel width), and the wheel resizes a selected one (2026-12-11)."""
    import types
    dbg, ui = _bare_ui()
    widths = []
    for scale in (1, 2):
        ui.images = [{"stem": "x", "width": 3000 * scale, "height": 2000 * scale}]
        ui.current_idx = 0
        ui.annotations = {"x": {}}
        ui.thread_draw_mode = True
        ui.thread_draw_points = [[0.0, 0.0], [50.0 * scale, 50.0 * scale]]
        ui._finish_thread()
        widths.append(ui.annotations["x"]["missed_strokes"][0]["stroke_width_px"])
    _ok(abs(widths[0] - dbg.DEFAULT_MISSED_STROKE_WIDTH_FRAC * 2000) < 1e-9
        and abs(widths[1] - 2 * widths[0]) < 1e-9,
        "drawn width = DEFAULT_MISSED_STROKE_WIDTH_FRAC of the short side (2x frame = 2x)")

    ms = {"path": [[0.0, 0.0], [100.0, 0.0]], "stroke_width_px": 8.0,
          "brush_radius_px": 10.0, "src_cx": 5.0, "src_cy": 5.0}
    ui.images = [{"stem": "x", "width": 6000, "height": 4000}]
    ui.annotations = {"x": {"missed_strokes": [ms]}}
    ui.selected_missed, ui.selected_detected = set(), set()
    ui.selected_missed_stroke = 0
    up, down = types.SimpleNamespace(delta=120), types.SimpleNamespace(delta=-120)
    _ok(ui.on_scroll_override(up) is True, "the wheel over a selected thread is taken")
    _ok(abs(ms["brush_radius_px"] - 11.0) < 1e-9 and abs(ms["stroke_width_px"] - 8.8) < 1e-9,
        "wheel up: brush + width x1.1")
    ui.on_scroll_override(down)
    _ok(abs(ms["brush_radius_px"] - 10.0) < 1e-9, "wheel down: back")
    for _i in range(80):
        ui.on_scroll_override(down)
    floor = d.DEFAULT_TUNING.STROKE_MIN_BORDER_FRAC * 4000
    _ok(abs(ms["brush_radius_px"] - floor) < 1e-9,
        "not below the thread-brush minimum (STROKE_MIN_BORDER_FRAC of the short side)")
    _ok("% of the short side" in ui.info[-1] and "px" not in ui.info[-1],
        "its size is said as a share of the short side")
    sp = d.missed_stroke_to_spot(ms, 4000)
    _ok(sp["brush_radius_px"] == ms["brush_radius_px"],
        "what darktable gets = the resized brush")


def test_click_source_copy():
    """A click anywhere on a thread's dashed source copy picks its source, as a
    dot's source circle does — detected and hand-drawn threads (2026-12-11,
    user: "I can select a thread clicking only it, not on its healing brush
    copy"; only the copy's anchor square was hit). A drag from any point of a
    hand-drawn thread's copy moves the source BY the drag; a plain click only
    selects it; Ctrl+Click then places its start."""
    import types
    dbg, ui = _bare_ui()
    saves = []
    ui._auto_save = saves.append
    for name in ("_sync_item_list_selection", "_update_info_from_selection",
                 "_clear_selection", "_refresh_note_entry"):
        setattr(ui, name, lambda *a, **k: None)
    ui.remove_missed_btn = types.SimpleNamespace(setEnabled=lambda v: None)
    ui.show_rejected_var = types.SimpleNamespace(get=lambda: False)
    ui.images = [{"stem": "x", "width": 4000, "height": 3000, "detected": [
        {"kind": "stroke", "cx": 1200.0, "cy": 1000.0, "radius_px": 6.0,
         "brush_radius_px": 6.0, "path": [[1000.0, 1000.0], [1200.0, 1000.0],
                                          [1400.0, 1000.0]],
         "src_cx": 1000.0, "src_cy": 1300.0},
        {"cx": 2000.0, "cy": 2000.0, "radius_px": 5.0, "brush_radius_px": 5.0,
         "src_cx": 2000.0, "src_cy": 2100.0}]}]
    ms = {"path": [[3000.0, 500.0], [3300.0, 500.0]], "brush_radius_px": 6.0,
          "stroke_width_px": 8.0, "src_cx": 3000.0, "src_cy": 800.0}
    ui.annotations = {"x": {"missed_dust": [], "missed_strokes": [ms],
                            "false_positives": set()}}
    ui.current_idx, ui.zoom, ui.offset_x, ui.offset_y = 0, 1.0, 0.0, 0.0
    ui.boost_region_mode = ui.thread_draw_mode = ui._boost_drag_active = False
    ui.drag_start, ui.is_dragging, ui._src_grab = None, False, None
    for name in ("selected_source", "selected_keypoint", "selected_missed_stroke",
                 "selected_missed_source", "selected_missed_stroke_source",
                 "_missed_src_drag", "_missed_stroke_src_drag"):
        setattr(ui, name, None)
    ui.selected_detected, ui.selected_rejected, ui.selected_missed = set(), set(), set()

    # Detected thread: its copy runs 1000..1400 along y=1300, anchor at x=1000.
    _ok(ui._find_nearest_marker(1300, 1303) == ("source", 0),
        "a click mid-way along a detected thread's copy hits its source")
    _ok(ui._find_nearest_marker(1300, 1001) == ("detected", 0),
        "a click on the thread itself still hits the thread")
    _ok(ui._find_nearest_marker(2000, 2101) == ("source", 1),
        "a dot's source still hits")
    ui.on_click(1300, 1303)
    _ok(ui.selected_source == 0 and not ui.selected_detected,
        "clicking the copy selects the thread's source")

    # Hand-drawn thread: copy along y=800 from x=3000 to 3300.
    _ok(ui._find_nearest_marker(3200, 804) == ("missed_stroke_source", 0),
        "a click mid-way along a hand-drawn thread's copy hits its source")
    ev = lambda x, y: types.SimpleNamespace(x=x, y=y, ctrl=False)   # noqa: E731
    _ok(ui.handle_press_override(ev(3200, 800)) is True
        and ui.selected_missed_stroke_source == 0 and ui.selected_source is None,
        "a press on the copy claims it (selects + starts a drag)")
    ui.handle_release_override(ev(3201, 800))
    _ok((ms["src_cx"], ms["src_cy"]) == (3000.0, 800.0) and not saves
        and "selected" in ui.info[-1],
        "a plain click only selects (no move, no save)")
    ui.handle_press_override(ev(3200, 800))
    ui.handle_drag_override(ev(3250, 850))
    ui.handle_release_override(ev(3250, 850))
    _ok((ms["src_cx"], ms["src_cy"]) == (3050.0, 850.0) and saves == ["x"]
        and "moved" in ui.info[-1],
        "a drag from mid-copy moves the source by the drag, not its start to the cursor")
    ui.on_ctrl_click(2500, 2500)
    _ok((ms["src_cx"], ms["src_cy"]) == (2500.0, 2500.0),
        "Ctrl+Click with its source selected places the copy's start there")


if __name__ == "__main__":
    test_missed_dust_to_spot()
    test_missed_stroke_to_spot()
    test_prepare_source_buffers_signature()
    test_drawn_thread_width()
    test_click_source_copy()
    print("\nALL MISSED-SPOT CONVERSION TESTS PASSED")
