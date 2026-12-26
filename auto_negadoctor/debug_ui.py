"""
Debug UI for auto-negadoctor patch annotation.

Shows each frame ALREADY INVERTED (the Python-rendered negadoctor preview)
with the roll-wide film base (highlighted on the frame it comes from — the roll
opens there, ★ marks it in the strip, G jumps back). The user marks a wrong
film base by placing the correct position; corrections + notes go into
{stem}_annotations.json and debug_report.txt for algorithm tuning.

Built on the shared viewer base in common/debug_ui_base.py.

Usage:
    python debug_ui.py <session_dir>

Reads:  {session_dir}/{stem}_debug_nega.json   (per-frame session data;
        the inverted preview + analysis-crop mask are rendered LIVE from the
        source negative named in it — no baked image files)
Writes: {session_dir}/{stem}_annotations.json  (auto-saved per image)
        {session_dir}/debug_report.txt          (on window close)

Interaction (same idiom as the crop UI: select, then Ctrl+Click / scroll):
    Click patch rect / 1 key — select the film-base patch
    Ctrl+Click — place the selected patch's window at the clicked position
    Scroll (patch selected) — nudge corrected patch 1 px vertically (Shift = 10 px)
    C — clear the correction for the selected patch
    V — toggle inverted preview / original negative view
"""

import sys
import os
import contextlib
import copy
import json
import math
import queue
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))   # repo root -> common
sys.path.insert(0, str(Path(__file__).parent))           # feature dir

from common.debug_ui_base import (
    DebugUIBase, image_to_canvas, canvas_to_image, OverlayCanvas, FloatSlider,
    ToolbarRow, Var, label, widget_config, watch_resize, pil_to_qimage)

from PySide6 import QtWidgets
from PySide6.QtCore import Qt
import nega_model as nm
from common import orientation as ori


# The film base is the only on-image patch. The shadow patch went first (wb_low
# is region-based); the highlights patch (darktable's wb_high picker, a tool of
# the analytical inversion) was removed 2026-12-08 — the direct NN sets wb_high
# and the highlights WHEEL (WB_NAMES below) is its manual control. Such patches
# in older annotation files are ignored on load.
PATCHES = ("film_base",)
PATCH_KEYS = {"1": "film_base"}
# side of a film-base box placed by hand (frac of width): small enough to fit
# inside a thin rebate / divider strip (the removed analytical search's window)
FILM_BASE_PICK_WIN_FRAC = 0.016
PATCH_COLORS = {"film_base": "#ff9900"}
PATCH_SHORT = {"film_base": "base"}

# Print-page params (negadoctor "print properties" tab), adjustable in the
# UI with live preview: select with 4/5/6/7, scroll to adjust (Shift = big
# step), C clears the override.
# "D_max" (dynamic range) and "offset" (scan exposure bias) are darktable's
# FILM-properties params, but they're exposed here in the same adjustable/
# annotatable table as the print params: offset is the only lever for the shadows
# cast (offset_c = wb_high*offset*wb_low; its sign also drives the shadows wheel —
# see ColorWheel.invert), and D_max divides every
# downstream picker, so the user wants to hand-tune AND annotate both.
PRINT_PARAMS = ("D_max", "offset", "black", "gamma", "soft_clip", "exposure")
PRINT_KEYS = {"0": "D_max", "9": "offset", "4": "black", "5": "gamma",
              "6": "soft_clip", "7": "exposure"}
PRINT_LABEL = {"D_max": "D max (dynamic range)",
               "offset": "scan exposure bias",
               "black": "paper black (density correction)",
               "gamma": "paper grade (gamma)",
               "soft_clip": "paper gloss (specular highlights)",
               "exposure": "print exposure adjustment"}
PRINT_SHORT = {"D_max": "dmax", "offset": "bias", "black": "blk",
               "gamma": "gamma", "soft_clip": "gloss", "exposure": "pexp"}
PRINT_STEP = {"D_max": (0.01, 0.05), "offset": (0.005, 0.02),
              "black": (0.005, 0.02), "gamma": (0.05, 0.25),
              "soft_clip": (0.01, 0.05), "exposure": (0.01, 0.05)}
# How darktable's negadoctor sliders DISPLAY each param (mirrors negadoctor.c
# set_factor/set_format and its EV powf/log2 conversion):
#   scan exposure bias / paper black / paper gloss -> percent (factor 100, "%")
#   D max (dynamic range)     -> plain density number
#   paper grade (gamma)       -> plain number
#   print exposure adjustment -> EV (= log2 of the linear exposure multiplier)
# offset, black & exposure show a sign (their ranges cross zero). "ev" stores the
# param as a linear multiplier but shows/edits it in EV; others scale by "factor".
PRINT_DISPLAY = {
    "D_max":     {"factor": 1.0,   "suffix": "",    "sign": False, "ev": False},
    "offset":    {"factor": 100.0, "suffix": "%",   "sign": True,  "ev": False},
    "black":     {"factor": 100.0, "suffix": "%",   "sign": True,  "ev": False},
    "gamma":     {"factor": 1.0,   "suffix": "",    "sign": False, "ev": False},
    "soft_clip": {"factor": 100.0, "suffix": "%",   "sign": False, "ev": False},
    "exposure":  {"factor": 1.0,   "suffix": " EV", "sign": True,  "ev": True},
}
# Slider step (in DISPLAY units) for each print slider.
PRINT_SLIDER_RES = {"D_max": 0.01, "offset": 0.05, "black": 0.05, "gamma": 0.01,
                    "soft_clip": 0.1, "exposure": 0.01}

# "Brighter"/"darker" one-key combo (] / [): the user's repeated manual trick is
# to raise paper black (which lifts midtones but clips highlights) and then lower
# print exposure until the highlights stop clipping — net brighter midtones with
# the highlights still pinned just below clip. This does both in unison: nudge
# black by BRIGHTEN_BLACK_STEP (0.05 on the [-0.5, 0.5] black param, a "5%" move),
# then re-solve exposure to hold the highlights (the P99.9 render percentile) at
# the level they were at before the move. Pinning that level (rather than "lower
# exposure until clip is gone") keeps the op a deterministic function of black, so
# brighter-then-darker returns exactly to the original exposure (the highlight
# level is the operation's invariant), and dark scenes aren't over-brightened.
BRIGHTEN_BLACK_STEP = 0.05
# A display-render channel at/above this linear value is a blown highlight.
CLIP_OUT_THR = 0.999

# Shadows/highlights as color wheels (spec 02): two wheels drive wb_low /
# wb_high directly with live preview, an alternative to picking patches. The
# chosen value is stored as a direct abstract wb override (the exact value
# that lands in the XMP) — the clean ground truth for tuning the production
# wb finder. Selection names live in the same selected_patch union as the
# print params / crop.
WB_NAMES = ("wb_shadows", "wb_highlights")
WB_NAME_KIND = {"wb_shadows": "low", "wb_highlights": "high"}
# override-dict key and the params field each wheel reads/writes
WB_NAME_OVR = {"wb_shadows": "shadows", "wb_highlights": "highlights"}
WB_NAME_PARAM = {"wb_shadows": "wb_low", "wb_highlights": "wb_high"}
WB_NAME_LABEL = {"wb_shadows": "shadows wheel (wb_low)",
                 "wb_highlights": "highlights wheel (wb_high)"}
WB_NAME_SHORT = {"wb_shadows": "wb_lo", "wb_highlights": "wb_hi"}
# Per-channel manual wb sliders (one row each under a wheel)
WB_CH_LABELS = ("R", "G", "B")
WB_CH_COLORS = ("#ff8888", "#88dd88", "#88bbff")


# User crop correction: the true photo-content rectangle, drawn by the user
# with a rubber-band drag while "crop" (key 8) is selected. Everything
# outside is holder/rejected; the live re-render recomputes the picker
# percentiles, D_max, black/exposure and the print tune inside it.
CROP_NAME = "crop"
CROP_KEY = "8"

# A film-scanner roll's faint column pattern (banding_pattern.py, specs/12
# "Faint bands"): your strength of its correction per frame, 0 .. 200% (the
# toolbar slider; the wheel over it steps PATTERN_STRENGTH_STEP).
PATTERN_STRENGTH_MAX = 2.0
PATTERN_STRENGTH_STEP = 0.05

# Snapshot: the per-frame annotation fields captured by "Snapshot current
# settings" (S) and put back by "Restore to snapshot" (Z). These are the whole
# editable look — patch/print/wb corrections, crop and notes.
# global_base is deliberately excluded (it is a roll-wide mechanism with its own
# set/clear), but its CURRENT effect is already baked into the frozen snapshot
# params used for the compare render, so the compared image stays faithful.
SNAPSHOT_FIELDS = ("patch_corrections", "print_overrides", "wb_overrides",
                   "crop_correction", "patch_notes")

# Analysis-mask view (M key cycles): category codes from
# auto_negadoctor.build_analysis_mask and their RGBA tints. The analysis
# area is strictly the content-crop rectangle: code 2 = outside the crop.
MASK_TINTS = {2: (255, 60, 60, 110)}    # rejected (outside crop) - red
# Toolbar button label per mask-view state — the CURRENT view (not the next one M
# would cycle to), consistent with the other view-state buttons. mask_view 0 =
# normal, 1 = rejected area tinted, 2 = rejected area blanked. (No key hint — the
# menu carries the accelerator.)
MASK_BTN_LABELS = {0: "Normal view", 1: "Analysis crop", 2: "Hide rejected"}


# --- resolution-independent annotation coords --------------------------------
# Annotations are persisted as NORMALIZED fractions of the frame size so they
# stay valid regardless of the export resolution. The UI works in pixels
# internally (canvas / hit-testing); we convert only at the JSON boundary.
# A coord whose magnitude exceeds this is treated as a legacy pixel value.
_NORM_MAX = 1.5


def _norm_xywh(rect, w, h):
    """[x, y, rw, rh] pixels -> fractions of (w, h)."""
    x, y, rw, rh = rect
    return [x / w, y / h, rw / w, rh / h]


def _denorm_xywh(rect, w, h):
    """[x, y, rw, rh] fractions -> integer pixels. Legacy pixel rects (any
    coord > _NORM_MAX) are passed through rounded, so old session files load."""
    if max(abs(float(v)) for v in rect) > _NORM_MAX:
        return [int(round(float(v))) for v in rect]
    x, y, rw, rh = rect
    return [int(round(x * w)), int(round(y * h)),
            int(round(rw * w)), int(round(rh * h))]


def _norm_ltrb(border, w, h):
    """[left, top, right, bottom] margins in pixels -> fractions."""
    l, t, r, b = border
    return [l / w, t / h, r / w, b / h]


def _jsonable(v):
    """A params value as plain JSON types (numpy scalars / arrays -> float / int
    / list); floats keep full precision (json writes repr, which round-trips)."""
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_jsonable(x) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    return v


# --- color-wheel widget -------------------------------------------------------
# Cache the rendered hue/chroma disk per size (identical for both wheels — it
# is only a visual guide; the live image preview is the real feedback).
_WHEEL_DISK_CACHE = {}


def _render_wheel_disk(size):
    """RGBA PIL image of the hue/chroma disk for the given pixel size.

    The displayed color at a point is the cast that point's wb pushes toward
    (computed via the same projection as nm.wheel_to_wb, normalized so the
    max channel is full) — center = white (neutral), rim = saturated."""
    if size in _WHEEL_DISK_CACHE:
        return _WHEEL_DISK_CACHE[size]
    c = (size - 1) / 2.0
    maxr = size / 2.0 - 1.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    dx = xx - c
    dy = c - yy                                   # canvas y grows downward
    rr = np.hypot(dx, dy) / maxr
    ang = np.arctan2(dy, dx)
    mag = np.clip(rr, 0.0, 1.0) * nm.WHEEL_MAX_CHROMA
    px = np.cos(ang) * mag
    py = np.sin(ang) * mag
    # d_c = (2/3) * axis_c . (px, py)   (inverse zero-sum projection)
    axes = nm._WHEEL_AXES                          # (3, 2)
    d = (2.0 / 3.0) * (axes[:, 0][:, None, None] * px
                       + axes[:, 1][:, None, None] * py)   # (3, H, W)
    wb = np.exp(d)
    col = wb / wb.max(axis=0, keepdims=True)       # max channel -> 1.0
    rgb = (np.clip(col, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    rgb = np.transpose(rgb, (1, 2, 0))             # (H, W, 3)
    alpha = np.where(rr <= 1.0, 255, 0).astype(np.uint8)
    rgba = np.dstack([rgb, alpha])
    img = Image.fromarray(rgba, mode="RGBA")
    _WHEEL_DISK_CACHE[size] = img
    return img


class ColorWheel:
    """A resizable hue/chroma disk that edits one normalized wb vector.

    Dragging inside the disk maps the cursor (angle, radius) to a wb via
    nm.wheel_to_wb(kind) and fires on_change(wb). set_wb() moves the marker to
    an externally-set value (the auto-found wb on load, or a saved override);
    set_auto() places a fixed pin at the algorithm's wb. resize() re-renders
    the disk at a new pixel size (a bigger wheel = finer manual precision) and
    re-places the marker/pin from the remembered wb values."""

    MIN_SIZE = 150
    # Ctrl-drag multiplies cursor movement by this, so the same hand motion
    # makes a much smaller wb change (fine manual precision near neutral).
    FINE_FACTOR = 0.18

    def __init__(self, parent, kind, on_change, size=260, bg="#484848"):
        self.kind = kind                  # "low" or "high"
        self.on_change = on_change
        # When True the wheel angle is rotated 180deg relative to the wb vector,
        # so dragging toward a displayed hue always pushes the IMAGE toward that
        # hue. Needed for wb_low (shadows): it acts ONLY through
        # offset_c = wb_high*offset*wb_low, so a POSITIVE `offset` flips the sign
        # of its output cast (a magenta wb_low then greens the shadows). Set per
        # frame from the offset sign (see _sync_wheels). The STORED wb is always
        # the true negadoctor vector — only the UI mapping flips.
        self.invert = False
        self._marker_wb = [1.0, 1.0, 1.0]
        self._auto_wb = None
        self._anchor_cursor = None        # cursor pos when the drag was anchored
        self._anchor_marker = None        # marker pos when the drag was anchored
        self._anchor_fine = False         # fine state the anchor was taken under
        self.size = None
        self.canvas = OverlayCanvas(parent, bg=bg)
        self.canvas.set_cursor("crosshair")
        self.canvas.handlers["press1"] = self._on_press
        self.canvas.handlers["drag1"] = self._on_drag
        self._apply_size(size)

    def resize(self, size):
        """Re-render the disk at a new square pixel size."""
        size = max(self.MIN_SIZE, int(size))
        if size == self.size:
            return
        self._apply_size(size)

    def _apply_size(self, size):
        self.size = size
        self._cx = self._cy = (size - 1) / 2.0
        self._maxr = size / 2.0 - 1.0
        self.canvas.setFixedSize(size, size)
        self.canvas.delete("disk")
        # Render the disk at the screen's physical resolution (crisp on hi-DPI).
        dpr = self.canvas.devicePixelRatioF() or 1.0
        disk = pil_to_qimage(_render_wheel_disk(max(1, int(round(size * dpr)))))
        disk.setDevicePixelRatio(dpr)
        self._photo = disk
        self.canvas.create_image(0, 0, anchor="nw", image=self._photo,
                                 tags="disk")
        self.canvas.tag_lower("disk")
        self._marker_pos = self._wb_pos(self._marker_wb)
        self._auto_pos = self._wb_pos(self._auto_wb) if self._auto_wb else None
        self._draw_marker()
        self._draw_auto()

    # --- view ---
    def _wb_pos(self, wb):
        angle, radius = nm.wb_to_wheel(wb)
        if self.invert:
            angle += math.pi          # show the OUTPUT cast position, not the vector's
        r = radius * self._maxr
        return (self._cx + math.cos(angle) * r, self._cy - math.sin(angle) * r)

    def set_invert(self, flag):
        """Toggle the 180deg wheel<->wb rotation (offset-sign correction for the
        shadows wheel). Re-places the marker + auto pin so they keep showing the
        same wb in the new orientation."""
        flag = bool(flag)
        if flag == self.invert:
            return
        self.invert = flag
        self._marker_pos = self._wb_pos(self._marker_wb)
        self._auto_pos = self._wb_pos(self._auto_wb) if self._auto_wb else None
        self._draw_marker()
        self._draw_auto()

    def _draw_marker(self):
        self.canvas.delete("marker")
        x, y = self._marker_pos
        # ring + center dot, dark/light pair so it shows on any hue
        self.canvas.create_oval(x - 6, y - 6, x + 6, y + 6, outline="#000000",
                                width=3, tags="marker")
        self.canvas.create_oval(x - 6, y - 6, x + 6, y + 6, outline="#ffffff",
                                width=1, tags="marker")
        self.canvas.tag_raise("marker")    # keep the draggable marker on top

    def _draw_auto(self):
        self.canvas.delete("autopin")
        if self._auto_pos is None:
            return
        x, y = self._auto_pos
        # small fixed gold pin = the algorithm's auto-detected wb
        self.canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill="#ffd700",
                                outline="#000000", width=1, tags="autopin")
        self.canvas.tag_raise("marker")

    def set_wb(self, wb):
        """Move the draggable marker to reflect a wb vector (no callback)."""
        self._marker_wb = list(wb)
        self._marker_pos = self._wb_pos(wb)
        self._draw_marker()

    def set_auto(self, wb):
        """Place (or clear) the fixed pin at the algorithm's auto wb."""
        self._auto_wb = list(wb) if wb else None
        self._auto_pos = self._wb_pos(wb) if wb else None
        self._draw_auto()

    # --- input ---
    def _emit(self, ex, ey):
        dx = ex - self._cx
        dy = self._cy - ey
        radius = min(1.0, math.hypot(dx, dy) / self._maxr)
        angle = math.atan2(dy, dx)
        # clamp the marker to the rim so it never leaves the disk
        r = radius * self._maxr
        self._marker_pos = (self._cx + math.cos(angle) * r,
                            self._cy - math.sin(angle) * r)
        self._draw_marker()
        wb_angle = angle + math.pi if self.invert else angle
        wb = nm.wheel_to_wb(wb_angle, radius, self.kind)
        self._marker_wb = wb              # remember so resize keeps the spot
        self.on_change(wb)

    def _is_fine(self, event):
        return bool(event.ctrl)

    def _anchor(self, event):
        # Pin the cursor→marker mapping to the current positions: from here the
        # marker is anchor_marker + (cursor - anchor_cursor) * gain, an absolute
        # function of where the cursor is (not an accumulation of per-event
        # deltas), so fine mode tracks the cursor exactly like a plain drag —
        # just slower — with no incremental drift or rim dead-zone.
        self._anchor_cursor = (event.x, event.y)
        self._anchor_marker = self._marker_pos
        self._anchor_fine = self._is_fine(event)

    def _on_press(self, event):
        # A plain click jumps the marker to the cursor; a Ctrl-click instead
        # starts nudging from the marker's current spot (no jump), so fine
        # tweaks don't lose the existing value the moment the button goes down.
        if not self._is_fine(event):
            self._emit(event.x, event.y)
        self._anchor(event)

    def _on_drag(self, event):
        # Absolute-anchored: marker = anchor + (cursor - anchor) * gain. The
        # fine factor only scales the mapping (slower), it does NOT switch to a
        # relative/incremental model, so the slow mode behaves identically to
        # the plain mode in absolute terms. Re-anchor when Ctrl toggles
        # mid-drag so the gain change is seamless from the current spot.
        if self._anchor_cursor is None or self._is_fine(event) != self._anchor_fine:
            self._anchor(event)
        gain = self.FINE_FACTOR if self._is_fine(event) else 1.0
        ax, ay = self._anchor_cursor
        mx, my = self._anchor_marker
        self._emit(mx + (event.x - ax) * gain, my + (event.y - ay) * gain)


class NegadoctorDebugUI(DebugUIBase):
    WINDOW_TITLE = "Auto Negadoctor Debug UI"
    HAS_ITEM_PANEL_FOOTER = True   # color wheels live below the item table
    ITEM_PANEL_WIDTH = 360         # wider so the color wheels have room to grow
    # No reflow (user, 2026-12-12): a portrait frame must not widen the right
    # panel — it keeps the landscape width, so a zoomed-in image has the room.
    REFLOW_TO_IMAGE = False
    SHOW_BOTTOM_BUTTONS = False    # all actions are on the menu bar + toolbar

    # Annotate-and-apply flow (Lua AutoNegadoctor_Annotate_Apply): when set, the
    # UI writes applied_results.txt on close (the user's corrections applied over
    # the auto params, auto where none) so the Lua side can write the XMPs.
    apply_mode = False
    APPLIED_RESULTS_FILENAME = "applied_results.txt"
    # Run mode (Lua launches the UI with --run): the UI runs the WHOLE analysis
    # itself on startup, behind a progress popup, instead of loading a session
    # the caller pre-computed — so the window opens immediately and shows progress
    # while even the first inversion runs. start_preset comes from argv.
    run_mode = False
    start_preset = None
    # colour vs black-and-white film: "auto" (detect — grey bright pixels => B&W),
    # "on" (force B&W), "off" (force colour). From argv (--bw-mode); the Film-type
    # menu re-runs the analysis when the user overrides it.
    bw_mode = "auto"
    EMPTY_SESSION_MESSAGE = "No *_debug_nega.json files found in:"
    ITEM_PANEL_TITLE = "Patches:"
    CENTER_BUTTON_TEXT = "Center on patch"
    ITEM_COLS    = ("patch", "det", "fb", "corr", "nt")
    ITEM_HEADERS = {"patch": "patch", "det": "detected", "fb": "fb",
                    "corr": "corrected", "nt": "✎"}
    ITEM_WIDTHS  = {"patch": 44, "det": 64, "fb": 24, "corr": 64, "nt": 22}
    ITEM_ANCHORS = {"patch": "w", "fb": "center", "nt": "center"}
    # the two value columns absorb the panel's spare width so the table fills
    # it and the numbers (e.g. "57.44%, 3…") stop truncating
    ITEM_STRETCH = ("det", "corr")
    NOTE_COLUMN  = "nt"

    # ------------------------------------------------------------------
    # Session / annotation lifecycle
    # ------------------------------------------------------------------

    def __init__(self, session_dir):
        # stems whose last NN re-run failed (the session's model can't be loaded):
        # their screen is NOT the picture the session approved (_shown_params)
        self._repredict_failed = set()
        self._missing_model_refs = set()
        # inversion models a ground-truth session was made with that are gone:
        # the session moves onto darktable's active preset (_rebase_off_gone_models)
        self._gone_refs = set()
        self._rebase_note = None
        # the info text once "Update scanner banding fix" lands (_update_banding_fix)
        self._banding_note = None
        self._edits_at_open = {}           # _snapshot_edits
        # {stem: edit state}: frames whose saved `shown` record is kept (a GT
        # preset switch could not rebuild their picture exactly) — _record_kept
        self._keep_record = {}
        # A saved ground-truth session is READ-ONLY (2026-12-09, the user: closing
        # without "Save as new …" used to keep every edit IN the opened session —
        # they auto-saved into it — so the ground truth changed under the models
        # trained on it). The window edits a WORKING COPY in the temp folder
        # (add_gt_roll.open_working_copy); `_gt_source` is the saved session (its
        # roll's TIFFs + EXIF, the title, where Save as new writes next to), and
        # "Save as new ground-truth session…" is the only way to keep edits —
        # closing with unsaved ones asks (_on_close). Opened from the manager's
        # Ground truth tab or by darktable's Apply From Folder.
        self._gt_source = None
        self._gt_work = None
        self._gt_force_dirty = False
        if not self.run_mode and session_dir:
            agr = self._add_gt_roll()
            if agr.gt_session_roll(session_dir) is not None:
                self._gt_source = Path(session_dir).resolve()
                self._gt_work = self._open_gt_working_copy(self._gt_source)
                session_dir = str(self._gt_work)
        # the folder darktable's Lua chose (Apply From Folder): its hand-off
        # files go there even after a Save as new repoints the window
        self._gt_opened = self._gt_source
        # What a saved ground-truth session APPROVED (film_base / crop / look):
        # its picture never moves unless you change it yourself — a preset
        # switch keeps it as your overrides (see _gt_capture / _gt_materialize).
        self._gt_frozen = (self._gt_frozen_kinds(self._gt_source or session_dir)
                           if session_dir and not self.run_mode else frozenset())
        super().__init__(session_dir)
        self._snapshot_edits()
        # Run mode (Lua launches --run): the full UI is already built and shown
        # (empty); analyze the roll on a background thread and stream each frame
        # into the view as it finalizes, with the toolbar progress bar — the same
        # in-window feel as switching a preset, no separate modal popup.
        if self.run_mode and self.alive:
            self.after(150, self._start_initial_analysis)
        if self._gone_refs and self.alive:
            self.after(200, self._rebase_off_gone_models)
        elif self._gt_source is not None and self.alive:
            # a saved session with an older scanner-banding fix: say how to update
            # (the move off a gone model above re-analyses anyway — today's fix)
            self.after(400, self._note_banding_outdated)
        # Calibration review. If the session opened EMPTY (meta-only), build the
        # first roll IN-WINDOW now (same path as a roll switch) so the window
        # appears immediately instead of blocking before launch; prefetch of the
        # other rolls chains on automatically once it lands. If frames were already
        # loaded (legacy pre-built session), just seed the cache + prefetch.
        if getattr(self, "review_mode", False) and self.alive:
            if not self.images:
                self.after(150, self._start_review_first_roll)
            elif len(getattr(self, "_review_rolls", []) or []) > 1:
                self.after(1500, self._seed_roll_cache)

    def load_session(self, session_dir):
        import auto_negadoctor
        # Run mode starts EMPTY (ALLOW_EMPTY_SESSION) and populates progressively
        # in _start_initial_analysis; otherwise load the pre-built session.
        if self.run_mode:
            return [], {}
        images, constants = auto_negadoctor.load_debug_nega_dir(session_dir)
        # A `--review` session dir starts with ONLY review_meta.json (no frames):
        # the first roll is built in-window at startup, like a roll switch. Allow
        # the empty session so the window opens immediately.
        if not images and (Path(session_dir) / "review_meta.json").exists():
            self.ALLOW_EMPTY_SESSION = True
            return [], {}
        self._relocate_negatives(images, self._gt_source or session_dir)
        self._repair_missing_exif(images)
        # a B&W session stored before the per-frame neutralization printed each
        # frame's own scan tint (sepia on some) — neutralize it in memory
        n = auto_negadoctor.neutralize_bw_frames(images)
        if n:
            print(f"Black & white: neutralized {n} stored frame(s) from their own "
                  "pixels (per-frame Dmin + wb; your tone edits kept)")
        if self._gt_frozen and not getattr(self, "review_mode", False):
            # made with an inversion model deleted since: the session moves onto
            # darktable's active preset once the window is up
            self._gone_refs = set(self._gone_models(images))
        return images, constants

    def _gone_models(self, images=None):
        """{model ref: error} of the direct-NN models the frames were inverted
        with that can't be loaded any more (deleted / unreadable)."""
        import nn_direct as nd
        out, seen = {}, set()
        for img in self.images if images is None else images:
            inv = self._nn_inversion_of(img)
            ref = inv.get("model_ref") if inv else None
            if not ref or ref in seen:
                continue
            seen.add(ref)
            try:
                nd.get_model(ref)
            except Exception as e:        # noqa: BLE001 - any load failure
                out[ref] = e
        return out

    def _frame_model_gone(self, img_dict):
        inv = self._nn_inversion_of(img_dict)
        return bool(inv) and inv.get("model_ref") in self._gone_refs

    def _rebase_off_gone_models(self):
        """A ground-truth session made with an inversion model deleted since
        (user, 2026-12-09: "Why would I keep that old models? GTs are supposed to
        record EVERYTHING I SAW AND APPROVED"). Its frames can't re-run that model
        (a corrected crop / film base does, on screen), so the session moves onto
        darktable's ACTIVE preset exactly like a preset switch: the new analysis
        gives the AUTO values, and the approved picture — taken from each frame's
        saved `shown` record (_gt_capture) — is kept as your overrides. Only the
        window's working copy moves (a saved session is read-only): it moves
        again on every open until you Save as new. Calibration never needed the
        model: it reads the records."""
        gone = sorted(self._gone_refs)
        if not gone or not self.alive or self._reanalyzing or not self.images:
            return
        target = self._active_preset_name()
        ovr = self._override_for_analysis()
        if self._gt_frozen & {"film_base", "look"}:
            ovr = self._approved_base_override()
            if ovr is None:
                self._set_info_text(
                    f"This session's inversion model {', '.join(gone)} is gone, and "
                    "its stored settings don't say which film base you approved, so "
                    "it can't move onto another preset. Its saved records (what "
                    "calibration reads) are kept.")
                return
        self._rebase_note = (
            f"This session was made with inversion model {', '.join(gone)}, which "
            f"is gone, so this window runs it on darktable's preset '{target}'. The "
            "picture you approved is kept, from each frame's saved record. The "
            "saved session itself doesn't change: Save as new to keep it moved.")
        self.preset_var.set(target)
        self._start_reanalysis(
            target, base_override=ovr,
            message=f"Model {', '.join(gone)} is gone — moving this session onto "
                    f"'{target}' (your approved picture is kept)…")

    # -- a saved ground-truth session's scanner-banding fix, brought up to date --
    # (2026-12-16, the user, roll 2208-1: "when I open GT for it, I see the new
    # algo is not applied … I want to open that GT and apply todays banding
    # fixes for it and save the new GT and then participate in calibration".
    # A session keeps the fix it was saved with — its frames' `banding` — so a
    # newer fix (faint bands, offset columns) reaches it only by this update.)
    def _scanner_sources(self):
        """{stem: scanner file} (source_paths.txt next to the negatives) of a
        film-scanner roll, or None for a camera scan (its EXIF has shutter
        times; no banding analysis runs there)."""
        import auto_negadoctor as an
        paths = self._source_image_paths()
        if not paths:
            return None
        exif = an.parse_exif_params(self._find_exif_params(paths))
        if an.camera_scan(paths, exif):
            return None
        out = {}
        for d in sorted({str(Path(p).parent) for p in paths}):
            out.update(an.parse_source_paths(os.path.join(d, "source_paths.txt")))
        return out

    def _banding_outdated(self):
        """Why this saved ground-truth session's scanner-banding fix is not
        today's (a short text), or None: it is today's, the roll is a camera
        scan, or the window is no saved session. Today's = the
        banding_pattern.VERSION stamped into every frame's `banding_roll`
        (since 2026-12-16)."""
        if (self._gt_source is None or self.run_mode
                or getattr(self, "review_mode", False) or not self.images):
            return None
        import banding_pattern
        rolls = [im.get("banding_roll") for im in self.images]
        if not any(r is not None for r in rolls):
            if self._scanner_sources() is None:
                return None
            return "saved before the scanner-banding fix existed"
        if all(r is None or r.get("version") == banding_pattern.VERSION for r in rolls):
            return None
        if any(b and not b[0].get("pattern")
               for b in (im.get("banding") for im in self.images)):
            return "an older fix: the main stripe only, no faint bands / offset columns"
        return "an older version of the fix"

    def _note_banding_outdated(self):
        why = self._banding_outdated() if self.alive and not self._reanalyzing else None
        if why:
            self._set_info_text(
                f"This session's scanner-banding fix is {why}. Ground truth → "
                "Update scanner banding fix brings it to today's analysis: the "
                "picture you approved (film base, crops, look) is kept, only the "
                "bands go. Then Save as new to keep it (calibration reads the "
                "saved sessions).")

    def _confirm_update_banding(self, label):
        """Ask before the (minute-long) re-analysis. True = go."""
        r = QtWidgets.QMessageBox.question(
            self.root, "Update scanner banding fix",
            f"Re-run this session's analysis under preset '{label}' with today's "
            "scanner-banding fix?\n\nThe picture you approved (film base, crops, "
            "look) is kept as your overrides; only the bands go. The saved session "
            "doesn't change until you Save as new.")
        return r == QtWidgets.QMessageBox.StandardButton.Yes

    def _update_banding_fix(self, confirm=True):
        """Ground truth → Update scanner banding fix: re-runs the analysis under
        the session's own preset — today's scanner-banding fix comes with it
        (process_roll finds the scanner files through source_paths.txt next to
        the roll's TIFFs) — exactly like a preset switch in a saved session: the
        new analysis gives the AUTO values, and the picture you approved (film
        base, crops, look) is kept as your overrides (_gt_capture /
        _gt_materialize). Only the working copy changes (closing asks): Save as
        new keeps it, and calibration then trains on the corrected frames."""
        if self._reanalyzing or not self.images:
            return
        if self._gt_source is None:
            self._set_info_text("Updating the scanner-banding fix is for a saved "
                                "ground-truth session (a fresh run has today's).")
            return
        sources = self._scanner_sources()
        if sources is None:
            self._set_info_text("This roll is a camera scan: no scanner banding to "
                                "update.")
            return
        missing = [im["stem"] for im in self.images
                   if not (sources.get(im["stem"]) and Path(sources[im["stem"]]).is_file())]
        if missing:
            self._set_info_text(
                f"Can't update the scanner-banding fix: {len(missing)} frame(s) have "
                f"no scanner file ({', '.join(missing[:4])}"
                f"{' …' if len(missing) > 4 else ''}; source_paths.txt next to the "
                "roll's TIFFs names them). Their fix would be lost, so nothing ran.")
            return
        label = self._current_preset_label
        ovr = self._override_for_analysis()
        if self._gt_frozen & {"film_base", "look"}:
            ovr = self._approved_base_override()
            if ovr is None:
                self._set_info_text(
                    "Can't update the scanner-banding fix here: this ground-truth "
                    "session's stored settings don't say which film base you "
                    "approved, so the new analysis couldn't keep it.")
                return
        if confirm and not self._confirm_update_banding(label):
            return
        self._banding_note = (
            "Scanner-banding fix updated to today's analysis (the main stripe, the "
            "faint bands and the offset columns). Save as new to keep it.")
        self._start_reanalysis(
            label, base_override=ovr, intent="banding",
            message="Updating the scanner-banding fix to today's analysis (your "
                    "approved picture is kept)…")

    def _repair_missing_exif(self, images):
        """Self-heal a loaded base whose exif was lost (`missing_exif=True`) — e.g.
        a session persisted by the OLD code that read exif_params.txt only from the
        session dir, or one copied away from its roll. Re-derive each such frame's
        exif + exposure_factor from the roll's exif_params.txt (found next to the
        relocated negatives, `_find_exif_params`), so the loaded base — and what
        "(as exported)" / the preset cache restore from it — carries honest exif
        without needing a re-run. Frames with valid exif are untouched. NOTE: a
        wrong factor also skews that frame's Dmin; switch the preset (a real
        re-analysis) to fully recompute the params from the repaired exif."""
        if not images:
            return
        import auto_negadoctor as an
        if not any((d.get("exif") or {}).get("missing_exif") for d in images):
            return
        paths = [d.get("negative_path") for d in images
                 if d.get("negative_path") and Path(d["negative_path"]).exists()]
        exif_by_stem = an.parse_exif_params(self._find_exif_params(paths))
        if not exif_by_stem:
            return
        fixed = 0
        for d in images:
            if not (d.get("exif") or {}).get("missing_exif"):
                continue
            e = exif_by_stem.get(d.get("stem"))
            if not e:
                continue
            factor, missing = an.nm.exposure_factor(
                e.get("exposure_s"), e.get("iso"), e.get("aperture"))
            if missing:
                continue
            d["exif"] = {"exposure_s": e.get("exposure_s"),
                         "aperture": e.get("aperture"), "iso": e.get("iso"),
                         "exposure_factor": factor, "missing_exif": False}
            fixed += 1
        if fixed:
            print(f"Repaired missing exif on {fixed} frame(s) from "
                  f"{self._find_exif_params(paths)}")

    # The negative_path baked into {stem}_debug_nega.json points at the throwaway
    # %TEMP%/darktable_autonegadoctor_* export dir from the run that produced the
    # session — long gone when you later open a SAVED fixture/annotation folder
    # directly (calibration --review sidesteps this by re-exporting from the roll
    # folder, so its paths are live). The source TIFFs live with the roll, often a
    # level or two UP from the annotation subfolder (e.g.
    # rolls/2506-1/correct-inversion -> rolls/2506-1/DSC_*.tif, shared by sibling
    # crop/inversion fixtures). Re-point each frame to its {stem}.<ext> by
    # searching the session dir, then walking up a few parents.
    _NEG_EXTS = (".tif", ".tiff", ".jpg", ".jpeg")
    _NEG_SEARCH_PARENTS = 3

    def _relocate_negatives(self, images, session_dir):
        base = Path(session_dir)
        cache = {}

        def find(stem):
            if stem in cache:
                return cache[stem]
            d = base
            for _ in range(self._NEG_SEARCH_PARENTS + 1):
                for ext in self._NEG_EXTS:
                    cand = d / f"{stem}{ext}"
                    if cand.exists():
                        cache[stem] = str(cand)
                        return cache[stem]
                if d.parent == d:
                    break
                d = d.parent
            cache[stem] = None
            return None

        for img in images:
            stem = img.get("stem")
            if not stem:
                continue
            path = img.get("negative_path")
            if path and Path(path).exists():
                continue
            found = find(stem)
            if found:
                img["negative_path"] = found

    # ------------------------------------------------------------------
    # First-run analysis (run mode): analyze on a background thread and
    # add frames to the live UI as each one finalizes.
    # ------------------------------------------------------------------

    def _start_initial_analysis(self):
        """Begin the background analysis; frames stream in via _poll_initial."""
        self._reanalyzing = True
        self._init_wall_t0 = time.perf_counter()
        if hasattr(self, "preset_combo"):
            self.preset_combo.setEnabled(False)
        self._show_canvas_message("Analyzing roll…")
        self._init_q = queue.Queue()
        base_override = self._saved_base_override_on_disk()
        threading.Thread(target=self._initial_analysis_worker,
                         args=(base_override,), daemon=True).start()
        self.after(80, self._poll_initial_analysis)

    def _initial_analysis_worker(self, base_override=None):
        import auto_negadoctor as an
        q = self._init_q

        def progress(done, total):
            q.put(("progress", done, total))
            print(f"PROGRESS|{done}|{total}", flush=True)   # stream to the Lua side

        def on_frame(fr, roll):
            data = an.frame_session_dict(fr, roll)
            if data is None:
                return
            # Render this frame's thumbnail RIGHT HERE from the buffer the
            # analysis already decoded (fr["_loaded"]), instead of re-loading the
            # TIFF on a separate thread that the analysis pool would starve — so
            # the thumbnail shows up as soon as the frame finalizes, not in a
            # burst once analysis frees the CPU.
            thumb = None
            loaded = fr.get("_loaded")
            if loaded is not None:
                try:
                    thumb = self._render_thumb_from_lin(loaded[1], fr["params"])
                except Exception:
                    thumb = None
            q.put(("frame", data, thumb))

        try:
            frames, roll = self._call_process_roll(
                self.start_preset, progress, on_frame_done=on_frame,
                base_override=base_override)
            wall = time.perf_counter() - self._init_wall_t0
            an.write_results(frames, roll, self.session_dir)
            # Stamp the start preset's full constant block + name into the
            # session so a freshly-run roll is already self-contained (a later
            # preset switch re-stamps it via _persist_active_session).
            an.write_debug_sessions(frames, roll, self.session_dir, wall_time_s=wall,
                                    cfg=self._cfg_for_preset(self.start_preset),
                                    preset=self.start_preset)
            # canonical reload = the session dicts + the constants dict
            images, constants = an.load_debug_nega_dir(self.session_dir)
            q.put(("failed", {fr["stem"]: fr["error"] for fr in frames
                              if fr.get("error")}, len(frames)))
            q.put(("done", images, constants))
        except Exception as e:
            q.put(("error", e))

    def _poll_initial_analysis(self):
        try:
            while True:
                item = self._init_q.get_nowait()
                kind = item[0]
                if kind == "progress":
                    _, done, total = item
                    pct = (100.0 * done / total) if total else 0.0
                    self._set_analyzing_pct(pct)       # centered canvas overlay
                elif kind == "frame":
                    self._add_analyzed_frame(item[1], item[2])
                elif kind == "failed":
                    self._failed_frames, self._analysis_total = item[1], item[2]
                elif kind == "error":
                    self._finish_initial_analysis(error=item[1])
                    return
                else:                                  # ("done", images, constants)
                    self._finish_initial_analysis(images=item[1], constants=item[2])
                    return
        except queue.Empty:
            pass
        self.after(80, self._poll_initial_analysis)

    def _add_analyzed_frame(self, session_dict, thumb=None):
        """A frame finalized: show it (and load the first one into the canvas).
        `thumb` is a pre-rendered PIL from the analysis buffer; apply it directly
        (no background re-decode) when present, else fall back to a lazy render."""
        first = not self.images
        i = self.add_image(session_dict, render_thumb=(thumb is None))
        if thumb is not None:
            self._apply_stream_thumb(i, thumb)
        self._update_count_label()
        if first:
            self._clear_canvas_message()
            self._load_image_by_idx(0)
        elif (not self._user_moved and i != self.current_idx
              and session_dict.get("stem") == self._film_base_stem()):
            # the roll opens on its film-base frame: show it once it streams in
            # (unless you already moved on)
            self._load_image_by_idx(i)

    def _render_thumb_from_lin(self, lin, params):
        """Cheap thumbnail PIL from an already-decoded linear negative: downscale
        to thumbnail size, then invert. Avoids re-reading the TIFF. Runs on the
        analysis worker thread (during stage B2); the downscaled render is tiny."""
        import cv2
        h, w = lin.shape[:2]
        longest = max(h, w)
        if longest > self._THUMB_RENDER_MAX:
            s = self._THUMB_RENDER_MAX / longest
            lin = cv2.resize(lin, (max(1, round(w * s)), max(1, round(h * s))),
                             interpolation=cv2.INTER_AREA)
        return self._invert_pil(lin, params)

    def _finish_initial_analysis(self, images=None, constants=None, error=None):
        self._reanalyzing = False
        if hasattr(self, "preset_combo"):
            self.preset_combo.setEnabled(True)
        if error is not None or images is None:
            self._clear_canvas_message()
            msg = (error if error is not None
                   else "no frames could be analyzed (source negatives missing?)")
            QtWidgets.QMessageBox.critical(self.root, "Analysis failed", f"Could not analyze the roll:\n{msg}")
            return
        # Swap to the canonical session dicts (picks up the constants),
        # keeping the existing rows/order (same stems, same order).
        self.constants = constants or self.constants
        self.data["constants"] = self.constants
        if images and len(images) == len(self.images):
            self.images[:] = images
        elif images:                       # mismatch (shouldn't happen) — rebuild
            self.images[:] = images
        self._orig_images = copy.deepcopy(self.images)
        self._seed_preset_cache()
        # Now that the run finished, the saved-state baseline = the start preset's
        # constants/name (the init-time capture saw an empty session).
        self._capture_exported_baseline()
        rej = self._rejected_base_override(self.images)
        if rej:
            self._drop_rejected_base_override(rej)
        self._restore_global_base_override()
        if self.images:
            self._neg_cache_key = None
            self._load_image_by_idx(min(self.current_idx, len(self.images) - 1))
        # a film-base change made while the roll was still analyzing (or a saved
        # override the disk scan could not match) -> re-analyze against it now
        if getattr(self, "_base_reanalysis_pending", False) or self._base_preview_active():
            self._base_reanalysis_pending = False
            self.after_idle(self._reanalyze_for_base)
        self._report_failed_frames()
        if rej:
            cur = self._failed_frames_text()
            note = self._base_override_rejected_text(rej)
            self._set_info_text(note + ("\n\n" + cur if cur else ""))

    def _missing_failed_frames(self):
        """{stem: error} of the frames the latest analysis failed that the strip
        does not show (a frame that failed a RE-analysis keeps its older dict)."""
        shown = {d["stem"] for d in getattr(self, "images", None) or []}
        return {s: e for s, e in (self._failed_frames or {}).items()
                if s not in shown}

    def _failed_frames_text(self):
        """What the info panel says about frames that failed the analysis (grouped
        by reason, the per-frame numbers left out), or None when none is missing.
        With your film-base override active it says how to drop it: a film base
        far off the roll's makes the NN crop give up on every frame (roll
        2208-1, 2026-12-10: an override 0.24–0.55 D too dense failed 35 of 38)."""
        import re
        missing = self._missing_failed_frames()
        if not missing:
            return None
        groups = {}
        for stem, err in sorted(missing.items()):
            groups.setdefault(re.sub(r"\[[^\]]*\]", "[…]", str(err)), []).append(stem)
        total = self._analysis_total or (len(self.images) + len(missing))
        lines = [f"{len(missing)} of {total} frames failed the analysis and are "
                 "NOT shown:"]
        for why, stems in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            names = ", ".join(stems[:6]) + (f", … (+{len(stems) - 6})"
                                            if len(stems) > 6 else "")
            lines.append(f"  • {why} — {len(stems)}: {names}")
        ovr = self.global_base_override
        if ovr:
            src = ovr["source_stem"]
            gone = " (that frame failed too)" if src in missing else ""
            lines.append(
                f"The roll's film base is YOUR override from {src}{gone}. A film "
                "base far off the roll's breaks the crop of every frame: Adjust → "
                "Clear global film-base override re-analyzes the whole roll with "
                "the automatic film base, failed frames included.")
        else:
            lines.append("Switching the preset re-analyzes the whole roll, failed "
                         "frames included.")
        return "\n".join(lines)

    def _report_failed_frames(self):
        """Tell the user about frames the analysis failed (info panel + the
        status strip, which keeps saying it)."""
        text = self._failed_frames_text()
        if text:
            self._set_info_text(text)
        if getattr(self, "images", None):
            self._update_canvas_status()

    # The canvas progress-overlay machinery (_show_canvas_message /
    # _set_analyzing_pct / _animate_progress / _clear_canvas_message /
    # _draw_analyzing_overlay) + the _analyzing branch of _on_canvas_configure now
    # live in common/debug_ui_base.py (SHARED with the dust UI). Used here for the
    # initial process_roll run + preset switches.

    def _source_image_paths(self):
        """Source-negative paths for (re)analysis: in run mode the TIFFs (then
        JPEGs) in the session dir — the exported roll, INCLUDING frames an
        earlier analysis failed (they are not in self.images, and a re-analysis
        over the loaded frames alone could never bring them back, nor see the
        whole roll's film base / vignette / crop median); otherwise the loaded
        frames' paths (a saved session's frame set is the session's)."""
        imgs = getattr(self, "images", None)
        if imgs and not self.run_mode:
            return [d["negative_path"] for d in imgs
                    if d.get("negative_path") and Path(d["negative_path"]).exists()]
        d = Path(self.session_dir)
        for pat in ("*.tif", "*.tiff", "*.jpg", "*.jpeg"):
            hits = sorted(str(p) for p in d.glob(pat))
            if hits:
                return hits
        return []

    def _cfg_for_preset(self, preset_name):
        """The Tuning cfg for a preset label. None / "(as exported)" -> the
        live DEFAULT_TUNING (the un-switched export base)."""
        import auto_negadoctor as an
        if preset_name and preset_name != self._PRESET_AS_EXPORTED:
            return an._tuning.load(preset_name)
        return an.DEFAULT_TUNING

    def _find_exif_params(self, image_paths=None):
        """Locate exif_params.txt for a (re)analysis. It lives next to the source
        negatives — in run mode the session dir, but for a re-opened fixture
        folder it stays with the roll a level or two ABOVE the annotation
        subfolder (alongside the TIFFs, like the negatives `_relocate_negatives`
        walks up to find). Search the negatives' directory first, then the session
        dir, then a few parents; fall back to the session-dir path."""
        cands = []
        if image_paths:
            cands.append(Path(image_paths[0]).parent)
        d = Path(self._gt_source or self.session_dir)
        for _ in range(self._NEG_SEARCH_PARENTS + 1):
            cands.append(d)
            if d.parent == d:
                break
            d = d.parent
        for c in cands:
            p = c / "exif_params.txt"
            if p.exists():
                return str(p)
        return os.path.join(str(self.session_dir), "exif_params.txt")

    def _call_process_roll(self, preset_name, progress_cb, on_frame_done=None,
                           base_override=None):
        """Run auto_negadoctor.process_roll under `preset_name` (None / the
        '(as exported)' sentinel → DEFAULT_TUNING). Returns (frames, roll).
        `on_frame_done(fr, roll)` streams each finalized frame. `base_override`
        (see `_override_for_analysis`) forces the roll-wide film base. No Tk
        access — safe to call from a worker thread."""
        import auto_negadoctor as an
        cfg = self._cfg_for_preset(preset_name)
        image_paths = self._source_image_paths()
        if not image_paths:
            raise RuntimeError("no source negatives for this session")
        exif = an.parse_exif_params(self._find_exif_params(image_paths))
        return an.process_roll(image_paths, exif, progress_cb, cfg=cfg,
                               on_frame_done=on_frame_done,
                               bw_mode=getattr(self, "bw_mode", "auto"),
                               base_override=base_override)

    def _saved_base_override_on_disk(self):
        """A global film-base override saved in this session folder's annotation
        files (a re-opened / kept temp session), read straight from disk — the
        first analysis runs BEFORE the annotations are loaded into the UI, and
        must already honor it. None when no annotation carries one."""
        for p in sorted(Path(self.session_dir).glob(f"*{self.ANNOTATION_SUFFIX}")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                gb = data.get("global_base")
                if not gb:
                    continue
                stem = data.get("stem") or p.name[:-len(self.ANNOTATION_SUFFIX)]
                return {"source_stem": stem,
                        "winner_rgb": [float(v) for v in gb["winner_rgb"]],
                        "winner_factor": float(gb["winner_factor"])}
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return None

    def new_annotation_state(self, img_dict):
        return {
            "patch_corrections": {},   # {patch: [x, y, w, h] corrected rect}
            "print_overrides": {},     # {print param: corrected value}
            "wb_overrides": {},        # {"shadows"/"highlights": [r, g, b] wb}
            "crop_correction": None,   # [x, y, w, h] true photo-content rect
            "patch_notes": {},         # {patch / print param / wb / "crop": str}
            # set on the ONE frame chosen as the roll-wide film-base source:
            # {"winner_rgb": [r,g,b], "winner_factor": float}
            "global_base": None,
            # your turn of the frame: a darktable flip code RELATIVE TO THE
            # EXPORT (orientation.py); None = darktable's own (_auto_turn)
            "orientation": None,
            # a film-scanner roll's faint column pattern (banding_pattern.py):
            # your strength of its correction (0..2); None = the analysis' 1.0
            "banding_strength": None,
        }

    def serialize_annotations(self, stem):
        ann = self.annotations[stem]
        img_dict = next((d for d in self.images if d["stem"] == stem), None)
        params = (img_dict.get("params") or {}) if img_dict else {}
        # frame size for normalizing pixel rects -> resolution-independent fractions
        W = img_dict["width"] if img_dict else None
        H = img_dict["height"] if img_dict else None
        out_corr = {}
        for patch, rect in sorted(ann["patch_corrections"].items()):
            det = self._detected_rect(img_dict, patch) if img_dict else None
            out_corr[patch] = {
                "detected": _norm_xywh(det, W, H) if (det and W) else det,
                "corrected": _norm_xywh(rect, W, H) if W else [int(v) for v in rect],
            }
        out_over = {}
        for name, val in sorted(ann["print_overrides"].items()):
            out_over[name] = {
                "applied": params.get(name),
                "corrected": float(val),
            }
        # wb wheel overrides (direct abstract wb — the ground truth for tuning
        # the production wb finder); store applied alongside for comparison
        out_wb = {}
        for kind, wb in sorted(ann["wb_overrides"].items()):
            applied = params.get("wb_low" if kind == "shadows" else "wb_high")
            out_wb[kind] = {
                "applied": list(applied) if applied else None,
                "corrected": [float(v) for v in wb],
            }
        out = {
            "stem": stem,
            "patch_corrections": out_corr,
            "print_overrides": out_over,
            "wb_overrides": out_wb,
            "patch_notes": {p: n for p, n in sorted(ann["patch_notes"].items())},
        }
        if ann.get("crop_correction"):
            border = list(img_dict.get("border") or []) if img_dict else None
            out["crop_correction"] = {
                "auto_border": _norm_ltrb(border, W, H) if (border and W) else border,
                "corrected": _norm_xywh(ann["crop_correction"], W, H) if W
                             else [int(v) for v in ann["crop_correction"]],
            }
        if ann.get("global_base"):
            gb = ann["global_base"]
            out["global_base"] = {
                "winner_rgb": [float(v) for v in gb["winner_rgb"]],
                "winner_factor": float(gb["winner_factor"]),
            }
        if ann.get("orientation") is not None and img_dict is not None:
            out["orientation"] = {"auto": self._auto_turn(img_dict),
                                  "corrected": int(ann["orientation"])}
        if ann.get("banding_strength") is not None:
            out["banding_strength"] = round(float(ann["banding_strength"]), 4)
        # what the frame SHOWS (params, crop, vignette, film base, its turn) —
        # calibration trains on exactly this picture (see _shown_record)
        if img_dict is not None and not getattr(self, "review_mode", False):
            rec = self._shown_record(img_dict) or self._saved_shown(stem)
            if rec:        # a kept record: the turn is still today's
                out["shown"] = dict(rec, orientation=int(self._turn_of(img_dict)))
        return out

    def _saved_shown(self, stem):
        """The `shown` record already in the frame's annotation file (kept when
        the frame can't be shown as approved now — its model is gone), or None."""
        path = os.path.join(self.session_dir, f"{stem}{self.ANNOTATION_SUFFIX}")
        try:
            with open(path, encoding="utf-8") as fh:
                rec = json.load(fh).get("shown")
        except (OSError, ValueError, AttributeError):
            return None
        return rec if isinstance(rec, dict) else None

    def deserialize_annotations(self, img_dict, data):
        stem = img_dict["stem"]
        ann = self.annotations[stem]
        W, H = img_dict["width"], img_dict["height"]
        for patch, entry in data.get("patch_corrections", {}).items():
            if patch in PATCHES:
                try:
                    ann["patch_corrections"][patch] = _denorm_xywh(
                        entry["corrected"], W, H)
                except (KeyError, ValueError, TypeError):
                    pass
        for name, entry in data.get("print_overrides", {}).items():
            if name in PRINT_PARAMS:
                try:
                    ann["print_overrides"][name] = float(entry["corrected"])
                except (KeyError, ValueError, TypeError):
                    pass
        for kind, entry in data.get("wb_overrides", {}).items():
            if kind in ("shadows", "highlights"):
                try:
                    wb = [float(v) for v in entry["corrected"]]
                    if len(wb) == 3 and all(math.isfinite(v) for v in wb):
                        ann["wb_overrides"][kind] = wb
                except (KeyError, ValueError, TypeError):
                    pass
        crop = data.get("crop_correction")
        if crop:
            try:
                ann["crop_correction"] = _denorm_xywh(crop["corrected"], W, H)
            except (KeyError, ValueError, TypeError):
                pass
        ann["patch_notes"] = {p: str(n) for p, n in data.get("patch_notes", {}).items()
                              if (p in PATCHES or p in PRINT_PARAMS
                                  or p in WB_NAMES or p == CROP_NAME) and n}
        gb = data.get("global_base")
        if gb and isinstance(gb, dict):
            try:
                rgb = [float(v) for v in gb["winner_rgb"]]
                fac = float(gb["winner_factor"])
                if len(rgb) == 3 and all(math.isfinite(v) for v in rgb) and fac > 0:
                    ann["global_base"] = {"winner_rgb": rgb, "winner_factor": fac}
            except (KeyError, ValueError, TypeError):
                pass
        o = data.get("orientation")
        if isinstance(o, dict):
            try:
                code = int(o["corrected"])
                if 0 <= code < 8:
                    ann["orientation"] = code
            except (KeyError, ValueError, TypeError):
                pass
        k = data.get("banding_strength")
        if k is not None:
            try:
                k = float(k)
                if math.isfinite(k):
                    ann["banding_strength"] = min(PATTERN_STRENGTH_MAX, max(0.0, k))
            except (ValueError, TypeError):
                pass

    # ------------------------------------------------------------------
    # Patch geometry helpers
    # ------------------------------------------------------------------

    def _detected_rect(self, img_dict, patch):
        """Detected [x,y,w,h] of a patch on this frame, or None."""
        if patch == "film_base":
            fb = img_dict.get("film_base") or {}
            local = fb.get("local")
            if local:
                return list(local["rect"])
            # the NN film base searches no per-frame candidates: on the frame
            # the roll's base came from, show where (its rect)
            if fb.get("is_global_winner"):
                if fb.get("global_rect_on_winner"):
                    return list(fb["global_rect_on_winner"])
                # a saved override had no rect: use the NN winner's rect on
                # this frame when it IS the NN winner (or the auto_base rect)
                auto = fb.get("auto_base") or {}
                if auto.get("stem") == img_dict.get("stem") and auto.get("rect"):
                    return list(auto["rect"])
                nn = fb.get("nn") or {}
                if nn.get("winner_stem") == img_dict.get("stem") and nn.get("rect"):
                    return list(nn["rect"])
            return None
        p = (img_dict.get("patches") or {}).get(patch)
        if p and "rect" in p:
            return list(p["rect"])
        return None

    def _effective_rect(self, img_dict, patch):
        """Corrected rect if annotated, else detected (may be None)."""
        ann = self.annotations[img_dict["stem"]]
        corr = ann["patch_corrections"].get(patch)
        return list(corr) if corr else self._detected_rect(img_dict, patch)

    def _default_win(self, img_dict, patch):
        det = self._detected_rect(img_dict, patch)
        if det:
            return det[2]
        return max(int(img_dict["width"] * FILM_BASE_PICK_WIN_FRAC), 16)

    # ------------------------------------------------------------------
    # Negative-space color access (live wb feedback for corrections)
    # ------------------------------------------------------------------

    def _pattern_strength(self, img_dict):
        """Your strength of the frame's faint-band correction (0..2; 1.0 = the
        analysis' own), from the annotations."""
        ann = (getattr(self, "annotations", None) or {}).get(img_dict["stem"]) or {}
        v = ann.get("banding_strength")
        return 1.0 if v is None else float(v)

    def _frame_bands(self, img_dict):
        """The frame's scanner-banding fix (img_dict["banding"]) with YOUR
        strength of its faint pattern (a copy when it differs; the analysis'
        dicts are never changed)."""
        bands = img_dict.get("banding")
        if not bands or not bands[0].get("pattern"):
            return bands
        k = self._pattern_strength(img_dict)
        if k == float(bands[0]["pattern"].get("strength", 1.0)):
            return bands
        out = [dict(b) for b in bands]
        out[0]["pattern"] = dict(out[0]["pattern"], strength=k)
        return out

    def _neg_lin(self, img_dict):
        """Linearized negative of the current frame (cached). Uses the
        pipeline loader (full TIFF precision) WITH the roll's vignette
        correction applied (unless the user toggled it OFF with N), so patch RGB
        sampling and live re-renders stay consistent with the pipeline analysis.
        A scanner roll's banding fix likewise (unless toggled OFF with K). The
        cache key includes both toggles + the review source so a toggle
        reloads."""
        # A worker thread (close-time apply/report) installs its OWN loader so it
        # never touches the single-slot cache the GUI thread owns.
        loader = getattr(self._neg_tls, "loader", None)
        if loader is not None:
            return loader(img_dict)
        vig = img_dict.get("vignette") if getattr(self, "vignette_on", True) else None
        bands = self._frame_bands(img_dict) if getattr(self, "banding_on", True) else None
        key = (img_dict["stem"], bool(getattr(self, "vignette_on", True)),
               bool(getattr(self, "banding_on", True)),
               self._pattern_strength(img_dict),
               getattr(self, "review_source", None))
        if getattr(self, "_neg_cache_key", None) == key:
            return self._neg_cache
        path = img_dict.get("negative_path")
        lin = None
        if path and Path(path).exists():
            import auto_negadoctor
            try:
                lin = auto_negadoctor.load_frame(path, vig, bands)[1]
            except Exception:
                lin = None
        self._neg_cache_key = key
        self._neg_cache = lin
        return lin

    # per-thread override for _neg_lin (see _private_neg_loader)
    _neg_tls = threading.local()

    @contextlib.contextmanager
    def _private_neg_loader(self, vignette=None, banding=None):
        """Within this block, _neg_lin on the CURRENT thread loads negatives
        independently (one-frame memo per thread) instead of using the GUI
        thread's cache — so close-time work can run on worker threads, in
        parallel, without racing the GUI. `vignette` / `banding`: None = the
        view's choice (the N / K toggle); True = always corrected — the
        apply-back and the record of what a frame shows use that, as darktable
        applies both corrections whatever the view shows."""
        import auto_negadoctor
        vig_on = (bool(getattr(self, "vignette_on", True)) if vignette is None
                  else bool(vignette))
        band_on = (bool(getattr(self, "banding_on", True)) if banding is None
                   else bool(banding))
        memo = {}

        def load(img_dict):
            stem = img_dict["stem"]
            if stem not in memo:
                memo.clear()
                lin = None
                path = img_dict.get("negative_path")
                if path and Path(path).exists():
                    try:
                        lin = auto_negadoctor.load_frame(
                            path, img_dict.get("vignette") if vig_on else None,
                            self._frame_bands(img_dict) if band_on else None)[1]
                    except Exception:
                        lin = None
                memo[stem] = lin
            return memo[stem]

        prev = getattr(self._neg_tls, "loader", None)
        self._neg_tls.loader = load
        try:
            yield
        finally:
            self._neg_tls.loader = prev

    def close_work_context(self):
        """Base hook: the close worker thread must not use the GUI's cache. The
        vignette correction + the banding fix are ON there: what is applied to
        darktable (which applies both) must not depend on the N / K view
        toggles."""
        return self._private_neg_loader(vignette=True, banding=True)

    def _invert_pil(self, lin, params):
        """sRGB PIL inversion of a linear negative for the given params
        (fused render + sRGB + quantize in one parallel pass)."""
        return Image.fromarray(nm.render_negadoctor_srgb8(lin, params))

    def _load_display_pil(self, img_dict):
        """Live inversion from the source negative — there is no
        baked {stem}_inverted.jpg to fall back to."""
        lin = self._neg_lin(img_dict)
        params = img_dict.get("params")
        if lin is None or not params:
            raise FileNotFoundError(
                f"source negative unavailable for {img_dict.get('stem', '?')}")
        return self._invert_pil(lin, params)

    # render the negative downscaled to ~this many px on the long edge for
    # thumbnails: render_negadoctor is ~0.5s at full 2000px but trivial once
    # downscaled (the render, NOT the file read, is the thumbnail bottleneck),
    # and the result is shrunk to ~210px by the caller anyway.
    _THUMB_RENDER_MAX = 320

    def _load_thumb_pil(self, img_dict):
        """Background-thread thumbnail render. Loads the negative INDEPENDENTLY
        (does not touch the single-slot _neg_lin cache the main thread owns)
        and renders at thumbnail scale so it stays cheap."""
        import auto_negadoctor
        import cv2
        path = img_dict.get("negative_path")
        params = img_dict.get("params")
        if not path or not Path(path).exists() or not params:
            raise FileNotFoundError("no source negative")
        lin = auto_negadoctor.load_frame(path, img_dict.get("vignette"),
                                         self._frame_bands(img_dict))[1]
        h, w = lin.shape[:2]
        longest = max(h, w)
        if longest > self._THUMB_RENDER_MAX:
            s = self._THUMB_RENDER_MAX / longest
            lin = cv2.resize(lin, (max(1, round(w * s)), max(1, round(h * s))),
                             interpolation=cv2.INTER_AREA)
        return self._invert_pil(lin, params)

    def _on_leave_image(self, idx):
        """Navigating away from frame `idx`: re-render its sidebar thumbnail so
        it reflects the user's corrections (the plain auto thumbnail otherwise
        keeps showing the un-corrected inversion)."""
        self._user_moved = True
        self._bake_corrected_thumb(idx)

    def _bake_corrected_thumb(self, idx):
        """Re-render frame `idx`'s thumbnail from its CORRECTED params (Dmin /
        wb / print / crop overrides applied), so the strip mirrors the edited
        look. Runs on the MAIN thread, reusing the just-displayed frame's cached
        negative (still warm in _neg_lin) and rendering at thumbnail scale, so
        it's cheap and avoids racing the background thumbnail loader's cache.
        When a frame's corrections were cleared, revert it to the auto render."""
        if idx is None or idx < 0 or idx >= len(self.images):
            return
        baked = getattr(self, "_corrected_thumbs", None)
        if baked is None:
            baked = self._corrected_thumbs = set()
        img_dict = self.images[idx]
        params = self._corrected_params(img_dict)
        if params is None:
            if idx not in baked:
                return                       # plain auto thumbnail already right
            params = img_dict.get("params")   # corrections cleared: revert
            baked.discard(idx)
        else:
            baked.add(idx)
        lin = self._neg_lin(img_dict)
        if lin is None or not params:
            return
        import cv2
        h, w = lin.shape[:2]
        longest = max(h, w)
        if longest > self._THUMB_RENDER_MAX:
            s = self._THUMB_RENDER_MAX / longest
            lin = cv2.resize(lin, (max(1, round(w * s)), max(1, round(h * s))),
                             interpolation=cv2.INTER_AREA)
        self._apply_stream_thumb(idx, self._invert_pil(lin, params))

    def _neg_rgb_at(self, img_dict, rect):
        lin = self._neg_lin(img_dict)
        if lin is None or rect is None:
            return None
        x, y, w, h = [int(v) for v in rect]
        ih, iw = lin.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(iw, x + w), min(ih, y + h)
        if x1 <= x0 or y1 <= y0:
            return None
        return [float(v) for v in lin[y0:y1, x0:x1].reshape(-1, 3).mean(axis=0)]

    # ------------------------------------------------------------------
    # Live re-render from corrections
    # ------------------------------------------------------------------

    def _corrected_params(self, img_dict):
        """Negadoctor params recomputed from the user's corrections, or None
        when there are none. A corrected crop / film base re-runs the frame's
        direct NN inversion on them (`_nn_repredict`; a frame of an older session
        without one keeps its params); the wheel overrides set wb_low/wb_high
        directly; print overrides replace their values.
        """
        ann = self.annotations[img_dict["stem"]]
        corr = ann["patch_corrections"]
        overrides = ann["print_overrides"]
        # a black & white frame has no colour controls: its wb + Dmin chroma are
        # the analysis' per-frame neutralization; wb overrides (e.g. rebuilt from
        # an older applied XMP) are ignored, and a film-base pick moves only the
        # Dmin LEVEL (_bw_level) — a raw rect colour would re-tint it
        bw = self._is_bw(img_dict)
        wb_overrides = {} if bw else ann["wb_overrides"]
        crop = ann.get("crop_correction")
        p = img_dict.get("params")
        # roll-wide film-base PREVIEW: this frame's Dmin transferred from the
        # chosen base while the analysis has not yet been re-run against it
        # (None once the params already carry it, or with no override)
        gbase_dmin = self._global_base_dmin(img_dict)
        if (not corr and not overrides and not wb_overrides and not crop
                and gbase_dmin is None) or not p:
            return None
        out = {k: (list(v) if isinstance(v, list) else v) for k, v in p.items()}
        dmin = list(p["Dmin"])
        if gbase_dmin is not None:   # global-base PREVIEW (analysis is stale)
            dmin = (self._bw_level(p["Dmin"], gbase_dmin) if bw
                    else list(gbase_dmin))
            out["Dmin"] = dmin
        if "film_base" in corr:   # a per-frame rect correction WINS over global
            rgb = self._neg_rgb_at(img_dict, corr["film_base"])
            if rgb:
                dmin = [nm.clamp(v, nm.DMIN_RANGE) for v in
                        (self._bw_level(p["Dmin"], rgb) if bw else rgb)]
                out["Dmin"] = dmin
        # film_base_changed: Dmin actually moved off the analyzed one (global
        # preview and/or a per-frame film-base rect), so the direct NN re-runs on
        # it.
        # Compared by VALUE: after a re-analysis against the override, the source
        # frame's own film-base rect reproduces the analyzed Dmin exactly.
        film_base_changed = not self._same_rgb(dmin, p["Dmin"])

        crop_border = None
        # a frame the direct NN inverted re-runs THAT model on a corrected crop /
        # film base (a frame of an older session without one keeps its params)
        nn_inv = self._nn_inversion_of(img_dict)
        if crop:
            x, y, cw, ch = [int(v) for v in crop]
            W, H = img_dict["width"], img_dict["height"]
            crop_border = (max(x, 0), max(y, 0),
                           max(W - x - cw, 0), max(H - y - ch, 0))

        if nn_inv is not None and (crop_border is not None or film_base_changed):
            p_nn = self._nn_repredict(img_dict, nn_inv, out, dmin, crop_border)
            if p_nn is not None:
                for k in ("wb_low", "wb_high", "D_max", "offset", "black", "gamma",
                          "soft_clip", "exposure"):
                    out[k] = p_nn[k]

        # Wheel overrides set the abstract wb directly and WIN over any
        # patch-derived value. WB-only: black/exposure keep their values.
        if "shadows" in wb_overrides:
            out["wb_low"] = [float(v) for v in wb_overrides["shadows"]]
        if "highlights" in wb_overrides:
            out["wb_high"] = [float(v) for v in wb_overrides["highlights"]]

        for name, val in overrides.items():
            out[name] = nm.clamp(float(val), self._print_range(name))
        return out

    @staticmethod
    def _print_range(name):
        return {"D_max": nm.DMAX_RANGE, "offset": nm.OFFSET_RANGE,
                "black": nm.BLACK_RANGE, "gamma": nm.GAMMA_RANGE,
                "soft_clip": nm.SOFT_CLIP_RANGE,
                "exposure": nm.EXPOSURE_RANGE}[name]

    # --- darktable "print properties" display (percent / EV / plain) --------

    @staticmethod
    def _fmt_print(name, val):
        """A print param exactly as darktable's negadoctor print sliders show
        it: paper black/gloss as a percent, paper grade plain, print exposure
        as EV (log2 of the linear multiplier); signed where the range spans 0."""
        if val is None:
            return "—"
        cfg = PRINT_DISPLAY.get(name)
        if cfg is None:
            return f"{val:.3f}"
        disp = (math.log2(val) if cfg["ev"] and val > 0
                else val * cfg["factor"])
        s = f"{disp:+.2f}" if cfg["sign"] else f"{disp:.2f}"
        return f"{s}{cfg['suffix']}"

    @staticmethod
    def _print_to_display(name, val):
        """Param value -> darktable slider position (display units)."""
        cfg = PRINT_DISPLAY[name]
        return (math.log2(val) if cfg["ev"] and val > 0 else val * cfg["factor"])

    @staticmethod
    def _print_from_display(name, disp):
        """darktable slider position (display units) -> param value."""
        cfg = PRINT_DISPLAY[name]
        return (2.0 ** disp) if cfg["ev"] else disp / cfg["factor"]

    @classmethod
    def _print_display_range(cls, name):
        lo, hi = cls._print_range(name)
        return (cls._print_to_display(name, lo), cls._print_to_display(name, hi))

    # ------------------------------------------------------------------
    # Annotate-and-apply: emit the final per-frame decisions on close
    # ------------------------------------------------------------------

    def _crop_positions(self, img_dict):
        """Normalized [left, top, right, bottom] crop positions in [0,1] for the
        darktable crop module: the user's crop annotation when present, else the
        auto-detected content border. None when neither yields a valid box.
        In the EXPORT's frame (the frame's base orientation); write_apply_results
        maps them into the frame darktable will show (darktable's crop runs
        after its flip)."""
        W, H = img_dict["width"], img_dict["height"]
        if not W or not H:
            return None
        crop = self.annotations[img_dict["stem"]].get("crop_correction")
        if crop:
            x, y, w, h = (float(v) for v in crop)
            left, top, right, bottom = x / W, y / H, (x + w) / W, (y + h) / H
        else:
            border = img_dict.get("border")
            if not border:
                return None
            l, t, r, b = border
            left, top, right, bottom = l / W, t / H, (W - r) / W, (H - b) / H
        left, top = max(0.0, min(left, 1.0)), max(0.0, min(top, 1.0))
        right, bottom = max(0.0, min(right, 1.0)), max(0.0, min(bottom, 1.0))
        if right <= left or bottom <= top:
            return None
        return [left, top, right, bottom]

    def _apply_flip(self, img_dict):
        """((flip, flip_base), turn) for applying this frame to darktable:
        `flip` = the flip code it must carry to show what this window shows
        (darktable's own `now` while the window shows darktable's turn — no new
        entry — else the base composed with the turn shown: yours, or the
        orientation model's suggestion), `flip_base` = its base orientation
        at export (the Lua side turns + crops only while that is unchanged);
        `turn` = the frame darktable will show relative to the export (the crop
        is mapped by it). (None, darktable's turn) when the frame's orientation
        is not known (an older session) or the turn can't be expressed (an
        autodetect base whose EXIF can't be read) — darktable's is kept."""
        st = self._orient_states().get(img_dict["stem"])
        dt = self._dt_turn(img_dict)
        if not st or st.get("base") is None:
            return None, dt
        turn = self._turn_of(img_dict)
        if turn == dt:
            return (st["now"], st["base"]), dt
        code = ori.apply_code(st, turn)
        if code is None:
            return None, dt
        return (code, st["base"]), turn

    def write_apply_results(self):
        """Write applied_results.txt: one `OK|stem|params=<hex>|crop=L,T,R,B`
        line per frame, params being the user's corrections applied over
        the auto analysis (auto where the user added none). Crop is `none` when
        there is no usable box. When the frame's orientation is known, `|flip=
        <code>|flip_base=<code>` follow (_apply_flip) and the crop is in that
        flip's frame. Read back by the Lua apply step.

        Frames are re-derived IN PARALLEL (a corrected crop re-runs the print
        tune on the full negative), each worker with its own negative loader;
        progress goes to the close overlay."""
        from concurrent.futures import ThreadPoolExecutor, as_completed
        import auto_negadoctor as an
        todo = [img for img in self.images if img.get("params")]

        def one(img):
            with self._private_neg_loader(vignette=True, banding=True):
                return self._corrected_params(img) or img["params"]

        finals = {}
        total = len(todo)
        self.close_progress(0, total, f"Applying your edits (0/{total} frames)…")
        # nega_model's _POOL_PREFIX makes the per-pixel render run inline inside
        # these threads (frame-level parallelism, no nested pools).
        with ThreadPoolExecutor(max_workers=an._proc_workers(max(1, total)),
                                thread_name_prefix=nm._POOL_PREFIX) as ex:
            futs = {ex.submit(one, img): img["stem"] for img in todo}
            for k, fut in enumerate(as_completed(futs), 1):
                finals[futs[fut]] = fut.result()
                self.close_progress(k, total,
                                    f"Applying your edits ({k}/{total} frames)…")

        lines = []
        for img in todo:
            stem = img["stem"]
            final = finals[stem]
            try:
                params_hex = nm.encode_negadoctor_params(final)
            except Exception as e:   # pragma: no cover - defensive
                print(f"  {stem}: param encode failed ({e}); skipped")
                continue
            crop = self._crop_positions(img)
            flip, turn = self._apply_flip(img)
            if crop is not None and turn:
                crop = ori.map_positions(turn, crop)
            crop_str = ("none" if crop is None else
                        ",".join(f"{v:.6f}" for v in crop))
            line = f"OK|{stem}|params={params_hex}|crop={crop_str}"
            if flip is not None:
                line += f"|flip={flip[0]}|flip_base={flip[1]}"
            lines.append(line)
        path = Path(self.handoff_dir()) / self.APPLIED_RESULTS_FILENAME
        path.write_text("\n".join(lines) + ("\n" if lines else ""),
                        encoding="utf-8")
        print(f"Applied results written to: {path} ({len(lines)} frame(s))")
        self._write_banding_results(todo)

    def _source_paths(self):
        """{stem: the frame's source file} from the source_paths.txt of this
        session (or of the saved session's roll folder); {} when there is none."""
        import auto_negadoctor as an
        for d in (self.session_dir, getattr(self, "_gt_source", None)):
            if not d:
                continue
            for cand in (Path(d), Path(d).parent):
                if (cand / "source_paths.txt").is_file():
                    return an.parse_source_paths(str(cand / "source_paths.txt"))
        return {}

    def _banding_design(self, img, sources):
        """banding_pattern.design of the frame's whole banding fix (its main
        stripes + the faint bands and offset columns at your strength), its
        mask file written next to the scanner file — or None (no bands, no
        scanner file, or the file can't be written: darktable then gets no fix,
        never one whose mask is missing)."""
        import banding_pattern
        bands = img.get("banding")
        if not bands:
            return None
        src = sources.get(img["stem"])
        if not src or not os.path.isfile(src):
            print(f"  {img['stem']}: scanner banding not fixed — scanner file not "
                  f"found ({src or 'no source_paths.txt entry'})")
            return None
        try:
            des = banding_pattern.design(bands, src, self._pattern_strength(img))
            if des is not None:
                banding_pattern.write_pfm(des)
            return des
        except Exception as e:
            print(f"  {img['stem']}: scanner banding not fixed ({e})")
            return None

    def _write_banding_results(self, images):
        """banding_results.txt (specs/12) for the Lua apply: per frame of a
        scanner roll its whole banding fix — the main stripes, the faint bands
        and offset columns at your strength — as ONE mask file next to the
        scanner file + PATTERN (3 rasterfile + 3 exposure instances), or
        NOPATTERN (the Lua side then turns earlier ones of ours off; either way
        a frame's retired drawn instance goes off). Written only when the roll
        was looked at (a scanner roll); otherwise a stale file is removed, so
        darktable is never given another session's fix."""
        import banding
        import banding_pattern
        path = Path(self.handoff_dir()) / banding.RESULTS_FILENAME
        if not any(img.get("banding_roll") is not None for img in images):
            path.unlink(missing_ok=True)
            return
        sources = self._source_paths()
        lines, fixed = [], 0
        for img in images:
            des = self._banding_design(img, sources)
            fixed += des is not None
            lines += banding_pattern.results_lines(img["stem"], des)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Banding results written to: {path} ({fixed} of {len(images)} "
              f"frame(s) fixed)")

    def _on_close(self):
        # Flush the active preset into the session one last time before the base
        # writes the report (non-review). Only if the preset was actually switched
        # this session: switch-persist already keeps disk in sync, and gating on a
        # real switch means merely VIEWING a committed folder never rewrites it.
        if (self.images and getattr(self, "_session_switched", False)
                and not getattr(self, "review_mode", False)):
            self._persist_active_session(self._current_preset_label)
        # A saved ground-truth session is read-only: unsaved edits are kept only
        # by "Save as new …" — ask (Cancel returns to the window).
        if self._gt_work is not None and self.images:
            self._auto_save(self.images[self.current_idx]["stem"])
            if self._gt_changed():
                choice = self._ask_unsaved_gt()
                if choice == "cancel":
                    return
                if choice == "save" and not self._save_as_new_gt_session():
                    return
        # The base pops the close dialog (when CLOSE_DIALOG) and calls
        # write_apply_results() only if the user chose to apply.
        super()._on_close()
        if not self.alive and self._gt_work is not None:
            self._add_gt_roll().discard_working_copy(self._gt_work)

    def _schedule_live_render(self, delay_ms=250):
        """Debounced re-render: scroll-resizing / wheel dragging fire many
        events."""
        if self._live_job is not None:
            try:
                self.after_cancel(self._live_job)
            except Exception:
                pass
        self._live_job = self.after(delay_ms, self._apply_live_render)

    def _apply_live_render(self):
        self._live_job = None
        if self.view_negative:
            return
        img_dict = self.images[self.current_idx]
        # snapshot compare (D): show the frozen snapshot render, untouched by
        # later edits, so the user can A/B the stored look vs the current one.
        snap = self._snapshot_for_current()
        if self.compare_snapshot and snap and snap.get("params"):
            lin = self._neg_lin(img_dict)
            if lin is not None:
                self._live_rendered = False
                self._showing_snapshot = True
                self._set_display_image(self._invert_pil(lin, snap["params"]))
                return
        self._showing_snapshot = False
        # compare mode: show the algorithm's default render even when the
        # user has corrections (X toggles back and forth)
        params = None if self.compare_default else self._corrected_params(img_dict)
        corrected = params is not None
        if params is None:
            # No corrections: render the analysis params live so the
            # preview is ALWAYS a fresh algorithmic inversion.
            params = img_dict.get("params")
        if params and not self.compare_default and not self._is_bw(img_dict):
            # the shadows wheel follows the offset this render USES (the wheel
            # edits the corrected look, so not while X shows the default one)
            self._orient_shadows_wheel(params.get("offset"))
        lin = self._neg_lin(img_dict) if params else None
        if lin is None or not params:
            # nothing to render honestly (no source negative / no params) —
            # leave the current display untouched, no baked-file fallback.
            return
        # the badge ("RE-RENDERED FROM CORRECTIONS") is only meaningful when the
        # render came from user corrections, not the plain analysis preview.
        self._live_rendered = corrected
        self._set_display_image(self._invert_pil(lin, params))

    # ------------------------------------------------------------------
    # Selection state
    # ------------------------------------------------------------------

    # Combobox sentinel for "restore the params as they were exported" (the
    # original session, before any on-the-fly preset re-analysis).
    _PRESET_AS_EXPORTED = "(as exported)"

    # Calibration-review source cycle order (R steps through these): the session's
    # FITTED result -> the user's GT annotation -> the LIVE preset's result.
    REVIEW_CYCLE = ("fitted", "gt", "live")

    def init_selection_state(self):
        # Pristine copy of the loaded session img_dicts so "(as exported)" can
        # restore the original analysis after on-the-fly preset re-runs. These
        # are JSON-shaped dicts (params/borders/patches — no pixel buffers), so
        # the deep copy is cheap.
        self._orig_images = copy.deepcopy(self.images)
        # label the originally-run preset (so the dropdown shows what produced
        # the current look): an explicit --preset wins, else the `preset` name
        # baked into a re-opened session's debug_nega.json (provenance — "ensure
        # it really was what I chose"), else "(as exported)".
        loaded_preset = (self.images[0].get("preset")
                         if getattr(self, "images", None) else None)
        self._current_preset_label = (self.start_preset or loaded_preset
                                      or self._PRESET_AS_EXPORTED)
        # Per-preset analysis-result cache (label -> deep copy of the img_dict
        # list it produced). The analysis result is a pure function of (preset
        # file + source negatives), both fixed for the session, so switching
        # A->B->A need only RE-RUN process_roll once per distinct preset. User
        # annotations are applied on top at render time (_corrected_params), not
        # baked into these dicts, so serving a cached set doesn't freeze edits.
        # "(as exported)" is NOT cached here — it has its own _orig_images slot.
        # NOTE: a preset JSON edited on disk mid-session would be served stale
        # from here (presets are rarely hand-edited while the UI is open).
        self._preset_cache = {}
        self._seed_preset_cache()
        # Remember the saved-state constants + preset name so "(as exported)"
        # re-bakes the ORIGINAL look (run-mode re-captures after analysis).
        self._capture_exported_baseline()
        # Has the active preset changed this session? Gates the on-close re-bake
        # so merely VIEWING a folder (e.g. apply-from-folder) never rewrites it.
        self._session_switched = False
        self._reanalyzing = False
        self._reanalysis_queue = None
        self._analyzing = False        # first-scan canvas overlay active
        self._analyzing_pct = 0.0      # displayed (eased) progress
        self._prog_target = 0.0        # latest real progress
        self._prog_anim_job = None
        # selected_patch holds a patch name OR a print-param name
        self.selected_patch = None
        # User-chosen roll-wide film base: the local base of one frame,
        # transferred to every frame's Dmin via the exposure-factor ratio. None
        # = use the auto-detected winner. Persisted in the source frame's
        # annotation; restored below. Set via Adjust → "Set global film base".
        self.global_base_source = None      # stem of the chosen source frame
        self.global_base_override = None     # {source_stem, winner_rgb, winner_factor}
        # The working img_dicts record the base their analysis ran with
        # (film_base.base_override). While it differs from the ACTIVE override the
        # render shows a quick Dmin-swap PREVIEW and a full re-analysis against
        # the new base runs (_reanalyze_for_base). Set when a base change arrives
        # while another analysis is busy; consumed when that one finishes.
        self._base_reanalysis_pending = False
        # Frames the latest analysis could not analyze: {stem: error}, and how
        # many frames it ran on. A failed frame has no session dict, so it is
        # not in the strip — the status strip + info text say so
        # (_report_failed_frames), or 35 of 38 frames vanish without a word.
        self._failed_frames = {}
        self._analysis_total = 0
        # Params clipboard: copy the EFFECTIVE tunable look (print params + wb
        # wheels) of one frame and paste it onto another (Ctrl+C / Ctrl+V). Holds
        # the annotated value where the source frame had one, else the auto value
        # ({source_stem, print:{name:val}, wb:{shadows/highlights:[r,g,b]}}).
        # Session-scoped (not persisted); None until something is copied.
        self.params_clipboard = None
        # Per-frame look snapshots: {stem: {"fields": {...}, "params": {...}}}.
        # "fields" is a deep copy of the SNAPSHOT_FIELDS
        # annotation slots (the editable look, with annotated values already
        # taking precedence over auto); "params" is the EFFECTIVE negadoctor
        # params frozen at snapshot time so the compare render is exact and
        # independent of later edits. Session-scoped (like params_clipboard).
        self.snapshots = {}
        self.compare_snapshot = False   # show the frozen snapshot render (D)
        self._showing_snapshot = False  # last live render came from a snapshot
        self.view_negative = False
        self.compare_default = False
        self.mask_view = 0           # 0=normal, 1=tint areas, 2=hide rejected
        self.show_histogram = True
        self._hist_data = None
        self.show_clipping = False     # on-image red/blue clip overlay (L)
        self._user_moved = False       # the user left the opening frame (so a
                                       # streamed-in film-base frame won't steal focus)
        self._clip_stats = None        # {"hi": pct, "lo": pct, "total": n}
        self._display_base_pil = None
        self._amask_cache_stem = None
        self._amask_cache = None
        self._neg_cache_key = None
        self._neg_cache = None
        self.vignette_on = True        # N: apply the roll vignette correction
        self.banding_on = True         # K: apply the scanner-banding fix (specs/12)
        # Calibration review: frames carry review={fitted, gt?, live} payloads + a
        # review_kind. R cycles them into img_dict (reusing every render path),
        # FITTED -> GT -> live -> FITTED. PERSISTS across frames. "live" is the
        # currently-selected PRESET's result (precomputed under default.json, then
        # tracked by the preset dropdown — see _apply_reanalysis_result).
        _imgs = getattr(self, "images", None) or []
        # Calibration review is driven by review_meta.json (calibration session dir
        # + roll list), written by `--review`. It is present EVEN when no frames are
        # loaded yet — the first roll is built IN-WINDOW at startup (same path as a
        # roll switch), so the UI opens immediately instead of blocking on the build.
        # (Legacy pre-built sessions also carry per-frame `review` payloads.)
        self._review_session_dir = None
        self._review_rolls = []
        self._review_current_roll = None
        self._run_calib_mod = None
        meta = None
        try:
            meta = json.loads((Path(self.session_dir)
                               / "review_meta.json").read_text())
        except Exception:
            meta = None
        if meta:
            self._review_session_dir = meta.get("session_dir")
            self._review_rolls = list(meta.get("rolls") or [])
            self._review_current_roll = meta.get("current_roll")
        self.review_mode = (any(im.get("review") for im in _imgs)
                            or bool(meta and self._review_rolls))
        self.review_kind = next((im.get("review_kind") for im in _imgs
                                 if im.get("review")), None)
        self.review_source = "fitted"  # one of REVIEW_CYCLE
        self._review_default_preset = None
        if self.review_mode:
            # In review the dropdown selects which preset "live" reflects; the
            # precomputed live payload is default.json, so anchor the label there
            # (NOT "(as exported)", which is the fitted base, not live).
            import auto_negadoctor as an
            self._review_default_preset = getattr(an, "DEFAULT_PRESET", "default")
            self._current_preset_label = self._review_default_preset
            # _seed_preset_cache cached the EXPORTED (fitted) frames under the
            # default label; in review that label means the LIVE preset, so drop
            # the seed. To keep re-selecting "default" INSTANT (not a full re-run),
            # snapshot the precomputed default.json live per frame as live_default
            # and restore it from there in _on_preset_selected.
            self._preset_cache.clear()
            for im in _imgs:
                rev = im.get("review")
                if rev and rev.get("live") is not None and "live_default" not in rev:
                    rev["live_default"] = copy.deepcopy(rev["live"])
            self._apply_review_source()
            # roll_var always exists in review (the dropdown WIDGET is only built
            # for >1 roll), so install/switch code can set it without a guard.
            self.roll_var = Var(self._review_current_roll
                                or (self._review_rolls[0] if self._review_rolls else ""))
        self._live_job = None
        self._wheel_settle_job = None  # debounced heavy bookkeeping after a wheel drag
        self._print_settle_job = None  # debounced heavy bookkeeping after a print-slider drag
        self._live_rendered = False
        self._crop_drag_edge = None
        self._crop_drag_rect = None
        self._patch_drag = None        # in-progress patch move (press/drag/release)
        self._pointer_xy = None        # last canvas hover position (pixel readout)
        self._disp_arr = None          # cached ndarray of _display_base_pil
        self._disp_arr_id = None
        # restore a saved global film-base override (the source frame's
        # annotation carries the snapshot)
        self._restore_global_base_override()

    def _rejected_base_override(self, images):
        """The film-base override the last analysis ignored as impossible (a
        frame's film_base.base_override_rejected: a base darker than the roll's
        own pixels), or None."""
        for im in images or []:
            rej = (im.get("film_base") or {}).get("base_override_rejected")
            if rej:
                return rej
        return None

    def _base_override_rejected_text(self, rej):
        src = rej.get("source_stem") or "an earlier session"
        try:
            frac = float(rej.get("brighter_frac") or 0.0)
        except (TypeError, ValueError):
            frac = 0.0
        return (f"Saved global film-base override from {src} was ignored: "
                f"{frac:.0%} of the roll's pixels are brighter than it, which "
                "is impossible for a film base. The roll was analyzed with the "
                "automatic film base and the stale override was removed.")

    def _drop_rejected_base_override(self, rej):
        """Remove an impossible saved film-base override from the annotations
        (shown frames + the unshown frames' files), so it is not restored or
        persisted back to the durable sidecar and cannot break the next run."""
        for s, a in self.annotations.items():
            if a.get("global_base"):
                a["global_base"] = None
                self._auto_save(s)
        self._drop_unshown_global_bases()
        self.global_base_source = None
        self.global_base_override = None

    def _restore_global_base_override(self):
        """Activate a saved global film-base override from the per-frame
        annotations (re-run after progressive population, since init ran on the
        still-empty image list). An override whose source frame is not shown —
        that frame FAILED the analysis the override was used for — is read from
        its annotation file: the UI must hold the base the frames were analyzed
        with, or it silently re-analyzes them against the auto base while the
        override stays on disk and comes back on every run (roll 2208-1,
        2026-12-10: a bad override failed 35 of 38 frames, its source among
        them, and Clear could not reach it)."""
        for img in (getattr(self, "images", None) or []):
            gb = self.annotations[img["stem"]].get("global_base")
            if gb:
                self.global_base_source = img["stem"]
                self.global_base_override = {
                    "source_stem": img["stem"],
                    "winner_rgb": list(gb["winner_rgb"]),
                    "winner_factor": float(gb["winner_factor"])}
                return
        if self.run_mode and getattr(self, "images", None):
            ovr = self._saved_base_override_on_disk()
            if ovr and ovr["source_stem"] not in self.annotations:
                self.global_base_source = ovr["source_stem"]
                self.global_base_override = ovr

    def _drop_unshown_global_bases(self, keep=None):
        """Remove `global_base` from the annotation files of frames that are not
        shown (they have no annotation state to clear), except `keep`'s — so a
        Clear / a new Set also reaches an override whose source frame failed."""
        for p in sorted(Path(self.session_dir).glob(f"*{self.ANNOTATION_SUFFIX}")):
            stem = p.name[:-len(self.ANNOTATION_SUFFIX)]
            if stem in self.annotations or stem == keep:
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if not data.get("global_base"):
                    continue
                data.pop("global_base")
                p.write_text(json.dumps(data, indent=2), encoding="utf-8")
            except (OSError, ValueError):
                continue

    def reset_selection(self):
        self.selected_patch = None
        self._crop_drag_edge = None
        self._patch_drag = None
        self._hide_inline_slider()

    def reset_for_new_image(self):
        self.reset_selection()
        self.view_negative = False
        self.compare_default = False
        self.compare_snapshot = False
        self._showing_snapshot = False
        # mask_view intentionally PERSISTS across image switches: when
        # reviewing crops the user steps through the roll in that mode
        self._display_base_pil = None
        self._live_rendered = False
        if hasattr(self, "view_btn"):
            self._update_view_btn()
        if hasattr(self, "compare_btn"):
            self._update_compare_btn()
        if hasattr(self, "snap_cmp_btn"):
            self._update_snapshot_btn()

    def update_counts(self):
        self._update_count_label()
        # capture the freshly loaded image as the undecorated display base
        # and re-apply the persistent mask view to the new frame
        self._display_base_pil = self.pil_image
        if self.mask_view or self.show_clipping:
            self.pil_image = self._decorate(self._display_base_pil)
            self._redraw()
        self._refresh_histogram()
        self._sync_wheels()
        self._reposition_inline_slider()
        # re-apply the corrected render when entering a frame that has
        # corrections saved
        self._schedule_live_render()

    # ------------------------------------------------------------------
    # Layout / text hooks
    # ------------------------------------------------------------------

    def build_left_info(self, parent):
        # Keep the left panel minimal — only the image list. The per-image
        # status text (base status_label) is hidden; its detail is in the bottom
        # "Selected" panel, and the marker legend + shortcut reference live on
        # the Help menu.
        self.status_label.hide()

    # Marker legend, shown from Help → Marker legend… (was the always-on block
    # in the lower-left panel) — rendered with the same coloured symbols via
    # the base add_legend helper, in a small popup.
    _LEGEND_ENTRIES = [
        ("□", PATCH_COLORS["film_base"], "Film-base box (selected, key 1)"),
        ("◈", "#ffd700", "GLOBAL film base (its frame: ★ in the strip, G)"),
        ("┊", "#00ff88", "Corrected position"),
        ("▒", "#ff6060", "Rejected outside crop (M)"),
        ("□", "#44ee44", "User crop (true content)"),
        ("┊", "#999999", "Auto crop (crop selected)"),
        ("■", "#ff3030", "Clipped highlights (L)"),
        ("■", "#4080ff", "Clipped shadows (L)"),
    ]

    # _show_legend / _show_shortcuts (both non-modal popups) live in the base;
    # this class only supplies the _LEGEND_ENTRIES + _SHORTCUTS_TEXT content.

    # Full mouse/key reference, shown from Help → Shortcuts… (was the always-on
    # text block in the lower-left panel).
    _SHORTCUTS_TEXT = (
        "MOUSE\n"
        "  Scroll                zoom in / out\n"
        "  Scroll (patch sel'd)  resize patch (Shift = 10 px)\n"
        "  Middle drag           pan\n"
        "  Click                 select patch\n"
        "  Drag a patch          move the film-base box\n"
        "  Ctrl+Click            place selected patch\n"
        "  Ctrl+drag             zoom to rectangle\n"
        "  Drag a crop edge      adjust that edge (any mode)\n\n"
        "KEYS\n"
        "  Space / B   next / previous image\n"
        "  G           go to the film-base frame (★ in the strip)\n"
        "  1           film base patch\n"
        "              (film base sel'd: drag a RECTANGLE around the true\n"
        "               unexposed strip; scroll grows/shrinks, C clears)\n"
        "  4 / 5 / 6 / 7   paper black / gamma / gloss / print exposure\n"
        "  9           scan exposure bias (offset)\n"
        "  0           D max (dynamic range)\n"
        "              (drag the print-properties sliders, or scroll the\n"
        "               selected param; Shift = big step. Shown in darktable\n"
        "               units: % / gamma / EV)\n"
        "  8           crop: drag a rect around the true content\n"
        "              (scroll grows/shrinks, C clears)\n"
        "  ] / [       brighter / darker (raises/lowers paper black,\n"
        "              then re-solves exposure to hold the highlights)\n"
        "  Ctrl+] / Ctrl+[  turn the frame 90° clockwise / counter-clockwise\n"
        "              (darktable gets the turn on apply; Adjust →\n"
        "              Orientation → back to the automatic one undoes it).\n"
        "              Without a turn of yours a frame shows darktable's\n"
        "              turn, else the orientation model's suggestion\n"
        "  O           next frame whose suggested orientation the model\n"
        "              is unsure of (⟳? in the strip)\n"
        "  Ctrl+C / Ctrl+V  copy this frame's look (print params + wb wheels),\n"
        "              paste it onto another frame (annotated values\n"
        "              are copied where present, else the auto ones).\n"
        "              NO CROP, NO FILM BASE: the target frame keeps its\n"
        "              own crop and film base\n"
        "  C           clear the selected correction\n"
        "  Adjust → Reset look on this frame / ALL frames: clear every\n"
        "              print + wheel edit (as C on each); crop, film base\n"
        "              and notes stay; Z on a frame brings its look back\n"
        "  S / Z       snapshot current settings / restore to snapshot\n"
        "  D           compare snapshot render with the current one\n"
        "  V           inverted preview / raw negative\n"
        "  X           corrected render / algorithm default\n"
        "  N           vignette correction on / off\n"
        "  K           scanner banding fix on / off in the view (film-scanner\n"
        "              rolls: a stripe at the same place of every frame;\n"
        "              darktable gets the fix on apply either way)\n"
        "  R           review source: fitted / GT / live (review sessions)\n"
        "  M           cycle analysis-crop view (tint / hide rejected)\n"
        "  T           histogram on / off\n"
        "  L           on-image clip overlay (red=blown, blue=crushed)\n"
        "  P           display color management on / off (sRGB->monitor;\n"
        "              ON matches darktable's color-managed view)\n"
        "  H           hide / show markers\n"
        "  F           fit to window;  + / -  zoom;  arrows pan\n\n"
        "Corrections re-render the inversion live. The shadows/highlights\n"
        "color wheels set wb directly (start at the auto value; Ctrl-drag\n"
        "= fine tune)."
    )

    # ------------------------------------------------------------------
    # Menu bar + toolbar (mirror the keyboard shortcuts; the shortcuts
    # themselves stay bound in bind_feature_keys)
    # ------------------------------------------------------------------

    def extend_view_menu(self, view):
        # Toggle settings are CHECKABLE items named for the thing itself — the
        # checkmark shows the CURRENT state (checked = the alternate/on state),
        # not the action. The matching V/X/A/N/B/T/L keys and toolbar buttons
        # drive the SAME state; each _update_*_btn re-sets the menu var from the
        # real state, so the checkmark always matches (even when a toggle no-ops).
        self._mv_negative = Var(self.view_negative)
        self.menu_check(view, "Negative (raw, uninverted) view", self._mv_negative,
                        self._toggle_view, "V")
        self._mv_default = Var(self.compare_default)
        self.menu_check(view, "Algorithm default render (vs corrected)",
                        self._mv_default, self._toggle_compare, "X")
        view.addSeparator()
        self._mv_vignette = Var(self.vignette_on)
        self.menu_check(view, "Vignette correction", self._mv_vignette,
                        self._toggle_vignette, "N")
        self._mv_banding = Var(self.banding_on)
        self.menu_check(view, "Scanner banding fix (film-scanner rolls)",
                        self._mv_banding, self._toggle_banding, "K")
        view.addSeparator()
        # Three-state views are RADIO submenus — the bullet shows the current
        # state. The keys (M cycles the crop view, R cycles the review source)
        # still work; each radio item jumps straight to one state.
        self._mv_mask = Var(self.mask_view)
        mask_menu = self.menu_cascade(view, "Analysis-crop view  (M cycles)")
        for val, lbl in MASK_BTN_LABELS.items():
            self.menu_radio(mask_menu, lbl, self._mv_mask, val,
                            command=lambda v=val: self._set_mask_view(v))
        # The review-source switcher is meaningful only in a calibration-review
        # session (run_calibration.py --review); omit it entirely otherwise.
        if getattr(self, "review_mode", False):
            self._mv_review = Var(self.review_source)
            rev_menu = self.menu_cascade(view, "Calibration review source  (R cycles)")
            rev_labels = {"fitted": "Fitted (this session)",
                          "gt": "Ground truth (annotation)", "live": "Live (preset)"}
            for src in self.REVIEW_CYCLE:
                self.menu_radio(rev_menu, rev_labels.get(src, src), self._mv_review,
                                src, command=lambda s=src: self._set_review_source(s))
        view.addSeparator()
        self._mv_histogram = Var(self.show_histogram)
        self.menu_check(view, "RGB histogram", self._mv_histogram,
                        self._toggle_histogram, "T")
        self._mv_clipping = Var(self.show_clipping)
        self.menu_check(view, "Clip overlay", self._mv_clipping,
                        self._toggle_clipping, "L")

    def build_feature_menus(self, menubar):
        cmd = self.menu_command
        sel = self.menu_cascade(menubar, "Select")
        cmd(sel, "Film base patch", lambda: self._select_patch("film_base"), "1")
        sel.addSeparator()
        cmd(sel, "D max (dynamic range)", lambda: self._select_patch("D_max"), "0")
        cmd(sel, "Scan exposure bias", lambda: self._select_patch("offset"), "9")
        cmd(sel, "Paper black", lambda: self._select_patch("black"), "4")
        cmd(sel, "Paper grade (gamma)", lambda: self._select_patch("gamma"), "5")
        cmd(sel, "Paper gloss (soft clip)", lambda: self._select_patch("soft_clip"), "6")
        cmd(sel, "Print exposure", lambda: self._select_patch("exposure"), "7")
        sel.addSeparator()
        cmd(sel, "Crop (true content)", lambda: self._select_patch(CROP_NAME), "8")
        sel.addSeparator()
        cmd(sel, "Clear correction for selection", self._clear_correction, "C")
        cmd(sel, "Clear selection", self._clear_selection)

        adj = self.menu_cascade(menubar, "Adjust")
        cmd(adj, "Brighter (black ↑, hold highlights)", lambda: self._brighten(False), "]")
        cmd(adj, "Darker (black ↓, hold highlights)", lambda: self._brighten(True), "[")
        adj.addSeparator()
        orient = self.menu_cascade(adj, "Orientation")
        cmd(orient, "Turn 90° clockwise", lambda: self._turn_frame(1), "Ctrl+]")
        cmd(orient, "Turn 90° counter-clockwise", lambda: self._turn_frame(-1), "Ctrl+[")
        cmd(orient, "Turn 180°", lambda: self._turn_frame(2))
        cmd(orient, "Back to the automatic orientation (darktable's, else the "
                    "model's suggestion)", self._reset_turn)
        adj.addSeparator()
        cmd(adj, "Set global film base from this frame", self._set_global_base_from_current)
        cmd(adj, "Clear global film-base override", self._clear_global_base_override)
        cmd(adj, "Re-analyze roll with current film base",
            lambda: self._reanalyze_for_base(explicit=True))
        adj.addSeparator()
        # Film type override (colour vs black & white). Only meaningful when the
        # UI runs the analysis itself (run mode) — a change re-runs it. Auto = the
        # roll's bright pixels are grey => black & white (film_base_nn.film_type).
        if self.run_mode:
            self._bw_mode_var = Var(getattr(self, "bw_mode", "auto"))
            film = self.menu_cascade(adj, "Film type  (re-analyzes)")
            for text, mode in (("Auto (detect)", "auto"),
                               ("Black & white", "on"), ("Colour", "off")):
                self.menu_radio(film, text, self._bw_mode_var, mode,
                                command=lambda m=mode: self._set_bw_mode(m))
            adj.addSeparator()
        cmd(adj, "Copy look from this frame (print + wb — no crop)",
            self._copy_params, "Ctrl+C")
        cmd(adj, "Paste look onto this frame (keeps its crop)",
            self._paste_params, "Ctrl+V")
        cmd(adj, "Reset look on this frame (print + wheels, as C on each — "
            "keeps crop + film base)", lambda: self._reset_look())
        cmd(adj, "Reset look on ALL frames…", lambda: self._reset_look(all_frames=True))
        adj.addSeparator()
        cmd(adj, "Snapshot current settings", self._take_snapshot, "S")
        cmd(adj, "Restore to snapshot", self._restore_snapshot, "Z")
        cmd(adj, "Compare with snapshot", self._toggle_snapshot_compare, "D")
        adj.addSeparator()
        faint = self.menu_cascade(adj, "Faint scanner bands (film-scanner rolls)")
        cmd(faint, f"Stronger (+{PATTERN_STRENGTH_STEP:.0%})",
            lambda: self._step_pattern_strength(1))
        cmd(faint, f"Weaker (−{PATTERN_STRENGTH_STEP:.0%})",
            lambda: self._step_pattern_strength(-1))
        cmd(faint, "Back to 100% (the analysis' own)",
            lambda: self._set_pattern_strength(1.0))

        # Ground truth: only a session with fresh exports (the darktable action)
        # has the TIFFs + EXIF a ground-truth roll needs.
        if self.run_mode:
            gt = self.menu_cascade(menubar, "Ground truth")
            cmd(gt, "Save as ground-truth roll…", self._save_as_gt_roll)
        elif getattr(self, "_gt_source", None) is not None:
            # a saved ground-truth session (the manager's Ground truth tab, or
            # darktable's Apply From Folder): read-only, this keeps your edits
            gt = self.menu_cascade(menubar, "Ground truth")
            cmd(gt, "Save as new ground-truth session…", self._save_as_new_gt_session)
            cmd(gt, "Update scanner banding fix (film-scanner rolls)…",
                self._update_banding_fix)

    def extend_help_menu(self, helpm):
        self.menu_command(helpm, "Marker legend…", self._show_legend)
        self.menu_command(helpm, "Mouse & keyboard shortcuts…", self._show_shortcuts)

    def build_feature_toolbar(self, parent, row):
        """View-state buttons after the common nav/zoom/fit (base build_toolbar).
        The view toggles carry the state (text + colour) so the menu items can
        stay plain commands. A second row holds the live view-state status (what
        used to be drawn on top of the image)."""
        def btn(text, cmd, tip=None, **kw):
            b = self.toolbar_button(row, text, cmd, **kw)
            if tip:
                self.attach_tooltip(b, tip)   # static hover help (the label shows state)
            return b
        sep = lambda: self.toolbar_separator(row)

        sep()
        # Every toggle button shows the CURRENT state (not the target it switches
        # to), consistent with the vignette / histogram / clip / review
        # buttons — the _update_*_btn helpers below set the live text + colour. The
        # tooltip describes what the button DOES (the label can't, since it's the
        # state), with the keyboard shortcut in parentheses.
        self.view_btn = btn("Inverted", self._toggle_view,
                            tip="Switch the preview between the inverted positive "
                                "and the raw negative (V)")
        self.compare_btn = btn("Corrected", self._toggle_compare,
                               tip="Compare your corrected render against the "
                                   "algorithm's default render (X)")
        self.snap_cmp_btn = btn("Live", self._toggle_snapshot_compare,
                                tip="Compare the live render against a frozen "
                                    "snapshot of the look (D; take one with S)")
        self._update_view_btn()
        self._update_compare_btn()
        self._update_snapshot_btn()
        sep()
        self.vignette_btn = btn("Vignette ✓", self._toggle_vignette,
                                tip="Apply or remove the roll vignette correction "
                                    "in the preview, before/after (N)")
        self.banding_btn = btn("Banding fix ✓", self._toggle_banding,
                               tip="A film scanner's fixed stripes (same place in "
                                   "every frame): show the frame with or without "
                                   "their correction, before/after (K). darktable "
                                   "gets the fix on apply either way.")
        self._build_pattern_ctrl(row)
        self._update_banding_btn()
        self.review_btn = btn("Source —", self._toggle_review_source,
                              tip="Cycle the calibration-review source: fitted / "
                                  "GT / live (R; review sessions only)")
        self._update_review_btn()
        sep()
        self.mask_btn = btn(MASK_BTN_LABELS[0], self._cycle_mask_view,
                            tip="Cycle the analysis-crop view: normal / rejected "
                                "area tinted / rejected area hidden (M)")
        self.film_base_btn = btn("★ Film base", self._go_to_film_base,
                                 tip="Go to the frame the roll's film base comes "
                                     "from and select its box (G). The roll opens "
                                     "on that frame; ★ marks it in the strip.")
        self._update_film_base_btn()
        self.hist_btn = btn("Histogram ✓", self._toggle_histogram,
                            tip="Show or hide the RGB histogram panel (T)")
        self.clip_btn = btn("Clip", self._toggle_clipping,
                            tip="Toggle the on-image clipping overlay: red = blown "
                                "highlights, blue = crushed shadows (L)")
        # Preset selector: pick a tuning preset and re-run the whole analysis
        # on the fly (off the Tk thread), then refresh every frame's render.
        # RIGHT-aligned in its own frame so it (and the progress bar) stay
        # visible even when the left button row is crowded at the default width.
        # A MULTI-roll review session adds a 'Roll:' dropdown next to the preset
        # combo — two combos won't fit the (already crowded) button row at the
        # default width, so give them their OWN full-width row below the buttons.
        # Otherwise keep the preset combo right-aligned in the button row as before.
        if (getattr(self, "review_mode", False)
                and len(getattr(self, "_review_rolls", []) or []) > 1):
            pr_row = ToolbarRow()
            parent.layout().addWidget(pr_row)
        else:
            pr_row = row
        pr = QtWidgets.QWidget()
        prl = QtWidgets.QHBoxLayout(pr)
        prl.setContentsMargins(8, 0, 4, 0)
        prl.setSpacing(2)
        pr_row.add_right(pr)
        # Roll dropdown (LEFT of the preset combo) — no-op outside multi-roll review.
        self._build_roll_switcher(pr)
        prl.addWidget(label("Preset:", fg="#cccccc", font=("", 8)))
        self.preset_var = Var(self._current_preset_label)
        # In a review session the dropdown chooses which preset the "live" R-source
        # reflects. "(as exported)" maps to the precomputed live (= live_default,
        # the saved/baked base), so it's offered alongside the bundled presets and
        # is the safe fallback when a fitted preset is no longer bundled.
        names, info = self._preset_catalog()
        values = [self._PRESET_AS_EXPORTED] + names
        if self._current_preset_label not in values:   # a start --preset path/name
            values.append(self._current_preset_label)
        # A long preset name stays readable: the shared helper sizes the box to
        # the longest name (capped), widens the drop-down list past that cap, and
        # shows the full name as tooltip. NN models show their base preset (and
        # its state) in the entry text + a details tooltip; the var keeps the
        # plain label.
        self.preset_combo = self.make_readonly_combobox(
            pr, self.preset_var, values, on_select=self._on_preset_selected,
            display={k: t for k, (t, _tip, _ok) in info.items()},
            item_tips={k: tip for k, (_t, tip, _ok) in info.items()},
            disabled={k for k, (_t, _tip, ok) in info.items() if not ok})
        prl.addWidget(self.preset_combo)
        # In review mode the dropdown only drives 'live', so grey it out unless
        # 'live' is the source on screen (GT/fitted are unmovable).
        self._update_preset_combo_state()
        # No status text next to the dropdown — the dropdown already shows the
        # active preset, and analysis PROGRESS is the centered canvas overlay.

        # second row: live view-state status (moved off the image)
        self.canvas_status = label("", fg="#cccccc", font=("Courier", 9), bg="#2c2c2c")
        self.canvas_status.setContentsMargins(8, 2, 8, 2)
        parent.layout().addWidget(self.canvas_status)

    # ------------------------------------------------------------------
    # Calibration-review roll switcher: rebuild a DIFFERENT roll's
    # fitted/live/GT review in-window (no window restart) and reload it.
    # ------------------------------------------------------------------

    def _build_roll_switcher(self, parent):
        """A 'Roll:' dropdown (left of the preset combo) for a multi-roll review
        session; picking a roll rebuilds its review on a background thread. The
        WIDGET is built only for >1 roll, but `roll_var` always exists in review
        (see init_selection_state) so the install/switch code can set it freely."""
        if not (getattr(self, "review_mode", False)
                and len(getattr(self, "_review_rolls", []) or []) > 1):
            return
        lay = parent.layout()
        lay.addWidget(label("Roll:", fg="#cccccc", font=("", 8)))
        self.roll_combo = self.make_readonly_combobox(
            parent, self.roll_var, list(self._review_rolls),
            on_select=self._on_roll_selected)
        lay.addWidget(self.roll_combo)
        lay.addSpacing(6)
        self.attach_tooltip(self.roll_combo,
                            "Switch which roll of this calibration session you "
                            "review; rebuilds its fitted/live/GT analysis in-window")

    def _import_run_calibration(self):
        """Lazily import the feature's tests/run_calibration.py (where the review
        build lives) under a private module name, so the UI process can rebuild a
        roll without shelling out. Cached after the first switch."""
        if getattr(self, "_run_calib_mod", None) is not None:
            return self._run_calib_mod
        import importlib.util
        path = Path(__file__).resolve().parent / "tests" / "run_calibration.py"
        spec = importlib.util.spec_from_file_location("nega_run_calibration", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self._run_calib_mod = mod
        return mod

    # The roll switcher does NOT re-analyze on every pick. Each roll's review is
    # built (process_roll under the fitted constants + the live preset) at most
    # ONCE per session and kept in an in-memory cache; the rolls the user hasn't
    # opened yet are PREFETCHED on a background thread after the window settles, so
    # a switch is usually instant (the fitted/live params are already computed).
    # `_roll_cache[roll]` is (images, constants), or None for a roll with no images.

    def _start_review_first_roll(self):
        """Empty (meta-only) review startup: build the CURRENT roll in-window now,
        exactly like a roll switch — the window is already up, so the user sees the
        progress overlay instead of waiting on a terminal before launch. Prefetch of
        the other rolls chains on once this one lands (_poll_roll_build)."""
        if hasattr(self, "_roll_cache"):
            return
        self._roll_cache = {}
        self._roll_build_active = False
        self._roll_wait_target = self._review_current_roll
        if hasattr(self, "preset_combo"):
            self.preset_combo.setEnabled(False)
        if hasattr(self, "roll_combo"):
            self.roll_combo.setEnabled(False)
        self._show_canvas_message(f"Analyzing roll {self._review_current_roll}…")
        self._kick_prefetch()

    def _seed_roll_cache(self):
        """Seed the cache with the currently-loaded roll and start prefetching the
        rest in the background (called once, after the initial roll is shown)."""
        if hasattr(self, "_roll_cache"):
            return                                   # already seeded
        self._roll_cache = {}
        self._roll_build_active = False
        self._roll_wait_target = None     # the roll the user is waiting to see
        if self._review_current_roll:
            self._roll_cache[self._review_current_roll] = (
                copy.deepcopy(self.images), copy.deepcopy(self.constants))
        self._kick_prefetch()

    def _on_roll_selected(self, event=None):
        self.after_idle(self.canvas.focus_set)
        if not hasattr(self, "_roll_cache"):   # clicked before the prefetch seed
            self._seed_roll_cache()
        if self._roll_wait_target is not None:  # a switch is already in flight
            self.roll_var.set(self._roll_wait_target)
            return
        name = self.roll_var.get()
        if name == self._review_current_roll:
            return
        self._switch_to_roll(name)

    def _switch_to_roll(self, roll_id):
        """Show `roll_id`: instant from cache, else wait on the background builder
        (it prioritizes the roll the user is waiting for)."""
        entry = self._roll_cache.get(roll_id, "MISS")
        if isinstance(entry, tuple):                 # already built -> instant
            self._install_roll(roll_id)
            self._kick_prefetch()
            return
        if entry is None:                            # known to have no images
            self.roll_var.set(self._review_current_roll)
            QtWidgets.QMessageBox.critical(self.root, "Roll unavailable", f"Roll '{roll_id}' has no local source images.")
            return
        # Not built yet — wait for the builder (overlay up, combos disabled).
        self._roll_wait_target = roll_id
        self.roll_var.set(roll_id)
        if hasattr(self, "preset_combo"):
            self.preset_combo.setEnabled(False)
        self.roll_combo.setEnabled(False)
        self._show_canvas_message(f"Analyzing roll {roll_id}…")
        self._kick_prefetch()

    def _kick_prefetch(self):
        """Ensure the background builder is running; it builds the next uncached
        roll (the wait target first), caches it, and chains to the rest."""
        if not getattr(self, "_review_rolls", None):
            return
        if getattr(self, "_roll_build_active", False):
            return                                   # the running build chains on
        # Build the roll the user is waiting on first; else the next uncached one.
        wt = self._roll_wait_target
        nxt = wt if (wt is not None and wt not in self._roll_cache) else None
        if nxt is None:
            nxt = next((r for r in self._review_rolls
                        if r not in self._roll_cache), None)
        if nxt is None:
            return
        self._roll_build_active = True
        self._roll_build_q = queue.Queue()
        threading.Thread(target=self._roll_build_worker, args=(nxt,),
                         daemon=True).start()
        self.after(150, self._poll_roll_build)

    def _roll_build_worker(self, roll_id):
        def progress(pct):                           # real build progress -> overlay
            self._roll_build_q.put(("progress", roll_id, pct))
        try:
            images, constants = self._build_and_load_roll(roll_id, progress=progress)
            if images:
                self._roll_build_q.put(("done", roll_id, images, constants))
            else:
                self._roll_build_q.put(("skip", roll_id))
        except Exception as e:    # surfaced to the user on the Tk thread
            self._roll_build_q.put(("error", roll_id, e))

    def _poll_roll_build(self):
        # Drain everything queued; apply progress for the roll the user is waiting
        # on (prefetch builds also report, but their progress is ignored), and stop
        # at the first terminal (done/skip/error).
        terminal = None
        try:
            while True:
                item = self._roll_build_q.get_nowait()
                if item[0] == "progress":
                    if self._roll_wait_target == item[1]:
                        self._set_analyzing_pct(item[2])
                    continue
                terminal = item
                break
        except queue.Empty:
            pass
        if terminal is None:
            self.after(100, self._poll_roll_build)
            return
        item = terminal
        self._roll_build_active = False
        tag = item[0]
        if tag == "done":
            self._roll_cache[item[1]] = (item[2], item[3])
        elif tag == "skip":
            self._roll_cache[item[1]] = None
        else:                                        # ("error", roll_id, exc)
            self._roll_cache[item[1]] = None         # don't retry in a loop
            if self._roll_wait_target == item[1]:
                self._roll_wait_target = None
                self._clear_canvas_message()
                self._reenable_roll_combos()
                self.roll_var.set(self._review_current_roll)
                QtWidgets.QMessageBox.critical(self.root, "Roll build failed", f"Could not build roll '{item[1]}':\n{item[2]}")
        # If the user is waiting on a roll that just became ready, show it.
        wt = self._roll_wait_target
        if wt is not None:
            cached = self._roll_cache.get(wt, "MISS")
            if isinstance(cached, tuple):
                self._roll_wait_target = None
                self._install_roll(wt)
            elif cached is None:                     # the waited roll had no images
                self._roll_wait_target = None
                self._clear_canvas_message()
                self._reenable_roll_combos()
                self.roll_var.set(self._review_current_roll)
                QtWidgets.QMessageBox.critical(self.root, "Roll unavailable", f"Roll '{wt}' has no local source images.")
        self._kick_prefetch()                        # continue with the rest

    def _reenable_roll_combos(self):
        # Preset combo follows the review source (disabled unless 'live'); the
        # roll combo always re-enables.
        self._update_preset_combo_state()
        if hasattr(self, "roll_combo"):
            self.roll_combo.setEnabled(True)

    def _build_and_load_roll(self, roll_id, progress=None):
        """Build roll `roll_id`'s review into a throwaway dir and load it into
        memory (images carry absolute source-TIFF paths, so the dir can go right
        after). Returns (images, constants), or (None, None) if the roll has no
        images. Runs on a background thread — no Tk access."""
        import shutil
        import tempfile
        import auto_negadoctor as an
        tmp = Path(tempfile.mkdtemp(prefix="nega_rollbuild_"))
        try:
            rc = self._import_run_calibration()
            rid = rc.build_roll_review(self._review_session_dir, roll_id, str(tmp),
                                       progress=progress)
            if rid is None:
                return None, None
            images, constants = an.load_debug_nega_dir(str(tmp))
            self._relocate_negatives(images, str(tmp))
            return images, constants
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def _install_roll(self, roll_id):
        """Swap the whole image set to a cached roll (instant — no analysis),
        reusing the progressive add_image path + re-seating the review state."""
        entry = self._roll_cache.get(roll_id)
        if not isinstance(entry, tuple):
            return
        images, constants = entry
        self.constants = constants or self.constants
        self.data["constants"] = self.constants
        self.reset_images()
        # Defer thumbnails to ONE sequential loader (load_thumbnails_batched);
        # add_image(render_thumb=True) would spawn a decode thread PER frame and
        # the dozens of concurrent full-res inversions would freeze the main-thread
        # render for ~seconds (the cached-switch "freeze" the user saw).
        for data in copy.deepcopy(images):     # keep the cache entry pristine
            self.add_image(data, render_thumb=False)
        self._review_current_roll = roll_id
        self.roll_var.set(roll_id)
        self._update_title()                   # the title names the roll
        # Re-seat the review state for the new frames (mirror init_selection_state's
        # review branch): start on FITTED, snapshot each frame's live_default, drop
        # the per-preset cache (it held the previous roll), reset the preset label.
        self.review_kind = next((im.get("review_kind") for im in self.images
                                 if im.get("review")), self.review_kind)
        self.review_source = "fitted"
        self._preset_cache.clear()
        self._current_preset_label = self._review_default_preset
        if hasattr(self, "preset_var"):
            self.preset_var.set(self._current_preset_label)
        for im in self.images:
            rev = im.get("review")
            if rev and rev.get("live") is not None and "live_default" not in rev:
                rev["live_default"] = copy.deepcopy(rev["live"])
        self._apply_review_source()
        self._orig_images = copy.deepcopy(self.images)
        self._restore_global_base_override()
        # Stem-keyed caches belong to the old roll — drop them.
        self._neg_cache_key = None
        self._neg_cache = None
        self._amask_cache_stem = None
        self._amask_cache = None
        self._clear_canvas_message()
        self._reenable_roll_combos()
        if self.images:                       # open on the film-base frame
            self._load_image_by_idx(self.initial_image_index())
        self.load_thumbnails_batched()        # then fill thumbs in the background
        self._update_review_btn()
        self.canvas.focus_set()

    # ------------------------------------------------------------------
    # Preset selector: re-run the whole analysis under a different Tuning
    # preset and refresh every frame's live render (the honest output of
    # that preset — the same pipeline the production run uses).
    # ------------------------------------------------------------------

    def _preset_names(self):
        """The dropdown's entries in order: each tuning preset (presets/*.json,
        sorted)."""
        return self._preset_catalog()[0]

    def _preset_catalog(self):
        """(ordered labels, {label: (shown text, tooltip, selectable)}) for the
        preset dropdown. The labels stay the identifiers everything matches on
        (active.txt, the session's baked preset, the preset cache); the tooltip
        lists the stage preset each pipeline stage uses + upstream warnings."""
        import auto_negadoctor as an
        try:
            names = sorted(p.stem for p in Path(an._tuning.PRESETS_DIR).glob("*.json"))
        except Exception:
            names = []
        info = {}
        for n in names:
            tip = [f"Tuning preset presets/{n}.json"] + self._preset_stage_lines(n)
            info[n] = (n, "\n".join(tip), True)
        return names, info

    @staticmethod
    def _preset_stage_lines(name):
        """Tooltip lines: which stage preset each pipeline stage uses (staged
        presets, presets/stages/) + any upstream-mismatch warnings."""
        import auto_negadoctor as an
        try:
            _cfg, inf = an._tuning.load_with_info(name)
        except Exception as e:   # noqa: BLE001
            return [f"(can't read: {e})"]
        from common.calibration.schema import ref_label
        out = [f"  {s}: {ref_label(st)}" for s, st in inf["stages"].items()]
        return out + [f"⚠ {w}" for w in inf["warnings"]]

    def _defocus_preset_combo(self):
        """Move focus off the preset combo (back to the canvas) and clear its
        text-selection highlight, so it doesn't sit looking 'selected' and the
        keyboard shortcuts keep working."""
        self.canvas.focus_set()

    def _seed_preset_cache(self):
        """Record the currently-loaded images under the preset that PRODUCED
        them, so selecting that preset BY NAME is an instant cache hit instead
        of an identical re-run. The exported session was produced by
        `start_preset` if given, else `$NEGA_PRESET`/"default"
        (`an.DEFAULT_PRESET`) — so a plain export, labelled "(as exported)", is
        byte-identical to the bundled "default" preset, and selecting "default"
        must NOT re-run process_roll. (If $NEGA_PRESET=punchy the export is
        punchy, so we cache under "punchy" and selecting "default" correctly
        stays a real re-run.)"""
        if not self.images:
            return
        import auto_negadoctor as an
        # The loaded images were produced by --preset if given, else the `preset`
        # baked into a re-opened session (a migrated GT folder may be e.g.
        # "default_better_…", NOT default), else $NEGA_PRESET/"default".
        baked = self.images[0].get("preset") if self.images else None
        effective = (self.start_preset or baked
                     or getattr(an, "DEFAULT_PRESET", "default"))
        if effective and effective != self._PRESET_AS_EXPORTED:
            key = self._analysis_cache_key(effective, self._images_base(self.images))
            self._preset_cache[key] = copy.deepcopy(self.images)

    def _on_preset_selected(self, event=None):
        name = self.preset_var.get()
        # A readonly combobox, after a pick, keeps keyboard focus (swallowing the
        # canvas/root shortcut keys) AND shows its text with the selection
        # highlight. Drop the highlight now, and hand focus back to the canvas
        # once this event settles.
        self.after_idle(self._defocus_preset_combo)
        if self._reanalyzing:
            return
        if name == self._current_preset_label:
            return
        # Review: re-selecting the default preset (or "(as exported)", which means
        # the same precomputed/saved live base) restores the default.json live
        # instantly (no re-run) from the per-frame live_default snapshot — the
        # cache was cleared because the seed held the fitted export.
        if getattr(self, "review_mode", False) and name in (
                self._review_default_preset, self._PRESET_AS_EXPORTED):
            self._current_preset_label = name
            for img in self.images:
                rev = img.get("review")
                if rev and rev.get("live_default") is not None:
                    rev["live"] = copy.deepcopy(rev["live_default"])
            # GT is UNMOVABLE (fixed stored GT-folder settings + annotations); the
            # dropdown only drives 'live', so re-render ONLY when viewing live.
            if self.review_source == "live":
                self._apply_review_source()
                self._after_reanalysis(name)
            else:
                self._update_review_btn()
            return
        ovr = self._override_for_analysis()
        if self._gt_frozen & {"film_base", "look"}:
            # a ground-truth session: the new preset computes ON the approved
            # film base (pinned as your override when it lands, _gt_materialize)
            ovr = self._approved_base_override()
            if ovr is None:
                self.preset_var.set(self._current_preset_label)
                self._set_info_text(
                    "Can't switch the preset here: this ground-truth session's "
                    "stored settings don't say which film base you approved, so "
                    "the new analysis couldn't keep it.")
                return
        if name == self._PRESET_AS_EXPORTED:
            if self._current_preset_label == self._PRESET_AS_EXPORTED:
                return
            # the export itself, or its re-analysis against the active film base
            # when one was computed; else the export + the Dmin preview
            hit = self._lookup_analysis(name, ovr)
            self._apply_reanalysis_result(
                hit if hit is not None else copy.deepcopy(self._orig_images),
                self._PRESET_AS_EXPORTED)
            return
        cached = self._lookup_analysis(name, ovr)
        if cached is not None:                 # already analyzed this session
            self._apply_reanalysis_result(cached, name)
            return
        self._start_reanalysis(name, base_override=ovr)

    def _review_live_payload(self, kind, new_img):
        """Extract the kind-specific 'live' review payload from a freshly
        re-analysed frame dict (the shape _apply_review_source consumes)."""
        if kind == "inversion":
            if new_img.get("params") is None:
                return None
            return {"params": new_img["params"],
                    "params_hex": new_img.get("params_hex")}
        if kind == "crop":
            return ({"border": list(new_img["border"])}
                    if new_img.get("border") else None)
        if kind == "vignette":
            return {"vignette": new_img.get("vignette")}
        return None

    def _merge_frames(self, new_images):
        """The frames after a re-analysis: every frame it analyzed, plus each
        frame already shown that it did not (it errored this time; it keeps its
        previous dict — the roll never shrinks). Run mode: in the export's order
        (a run-mode re-analysis covers the whole export, so frames an earlier
        run failed come back, at their place). Otherwise the frames shown, in
        their order (a saved session's frame set is the session's)."""
        by = {d["stem"]: d for d in new_images}
        if not self.run_mode:
            return [by.get(d["stem"], d) for d in self.images]
        for d in self.images:
            by.setdefault(d["stem"], d)
        rank = {Path(p).stem: i for i, p in enumerate(self._source_image_paths())}
        return sorted(by.values(), key=lambda d: rank.get(d["stem"], len(rank)))

    def _install_images(self, images):
        """Make `images` the working frames. The same frames: swapped in place
        (the strip's rows stay). Otherwise — a re-analysis brought back frames
        an earlier one failed — the new frames get their annotation state (+ a
        saved annotation file), the strip is rebuilt in the new order (its
        thumbnails are re-rendered by _after_reanalysis) and the view stays on
        the same frame."""
        old = [d["stem"] for d in self.images]
        if [d["stem"] for d in images] == old:
            self.images[:] = images
            return
        cur = old[self.current_idx] if 0 <= self.current_idx < len(old) else None
        self.images[:] = images
        for d in images:
            if d["stem"] not in self.annotations:
                self.annotations[d["stem"]] = self.new_annotation_state(d)
                self._load_existing_annotations_for(d)
        self._img_generation += 1       # drop in-flight thumbnails of the old rows
        self.lb_list.clear()
        self.lb_rows, self.lb_photos, self.lb_thumb_src = [], [], {}
        for i, d in enumerate(images):
            self._make_thumb_row(i, d)
        self.current_idx = next((i for i, d in enumerate(images)
                                 if d["stem"] == cur), 0)
        self._update_count_label()

    def _apply_reanalysis_result(self, new_images, label, intent="preset"):
        """Install a preset re-analysis. NORMALLY replaces the working img_dicts.
        In a calibration-review session the working dicts carry the fitted/GT/live
        `review` payload and the dropdown is the authority ONLY for the 'live'
        source, so redirect each frame's new params into review['live'] and
        re-render only when live is on screen. GT is UNMOVABLE — the fixed stored
        GT-folder settings + annotations — and fitted stays frozen too.

        In a saved ground-truth session the picture it approved stays exactly as
        it is (_gt_capture / _gt_materialize): the new analysis becomes the AUTO
        values, and every approved value that differs from it becomes one of
        your overrides — X then shows the new preset's own look, and resetting
        an override falls back to it. `intent` "preset" = a preset switch (keeps
        film base, crops and look); "base" = you set / cleared the film base
        yourself (keeps the crops; the look follows the new base); "banding" =
        Update scanner banding fix (a preset switch whose look comes from the
        saved records of the frames you haven't edited, _gt_capture)."""
        # the automatic move off a deleted model (_rebase_off_gone_models) is no
        # edit of yours: what it gives is where the working copy starts. Anything
        # you changed before it landed stays unsaved.
        auto_move = bool(self._rebase_note) and self._gt_work is not None
        edited_before = False
        if auto_move and self.images:
            self._auto_save(self.images[self.current_idx]["stem"])
            edited_before = self._gt_changed()
        keep = (self._gt_capture(intent)
                if self._gt_frozen and not getattr(self, "review_mode", False)
                else None)
        self._current_preset_label = label
        if getattr(self, "review_mode", False):
            by_stem = {im["stem"]: im for im in new_images}
            for img in self.images:
                rev, new = img.get("review"), by_stem.get(img["stem"])
                if not rev or new is None:
                    continue
                payload = self._review_live_payload(img.get("review_kind"), new)
                if payload is not None:
                    rev["live"] = payload
            if self.review_source == "live":
                self._apply_review_source()
                self._after_reanalysis(label)
            else:
                self._update_review_btn()
            return
        self._install_images(self._merge_frames(new_images))
        # the frames now carry the new preset's model: nothing is gone any more
        self._gone_refs = set()
        self._repredict_failed.clear()
        note, touched = (self._gt_materialize(keep) if keep is not None
                         else (None, set()))
        if self._rebase_note:
            note = self._rebase_note + ("\n" + note if note else "")
            self._rebase_note = None
        if self._banding_note:
            note = self._banding_note + ("\n" + note if note else "")
            self._banding_note = None
        self._session_switched = True
        self._persist_active_session(label, also=touched)
        if auto_move:
            self._add_gt_roll().set_baseline(self._gt_work)
            self._gt_force_dirty = self._gt_force_dirty or edited_before
            self._snapshot_edits()
        self._after_reanalysis(label)
        if note:
            self._set_info_text(note)

    # -- a saved ground-truth session keeps the picture it approved --------------
    # (2026-12-08, user rules "untouched = approved" + "GT is immutable": a preset
    # switch used to re-bake every frame's stored settings, so every value never
    # edited — the film base, the crops, D_max / gamma / wb … — silently became the
    # new preset's output and the approved picture changed. Now the new preset
    # gives the AUTO values and what was approved is kept as your overrides.)
    # orientation (2026-12-10): a new preset's orientation model may suggest
    # other turns — the turns the session approved are kept as your markings
    _GT_KINDS = frozenset(("film_base", "crop", "look", "orientation"))

    @classmethod
    def _gt_frozen_kinds(cls, session_dir):
        """The kinds a saved ground-truth session reviewed (gt_session.json), so
        approved; every kind but the orientation for a legacy one without the
        manifest (its look renders from its stored settings; it never reviewed
        orientations). Empty for any other folder."""
        try:
            if cls._add_gt_roll().gt_session_roll(session_dir) is None:
                return frozenset()
            manifest = Path(session_dir) / "gt_session.json"
            if not manifest.is_file():
                return cls._GT_KINDS - {"orientation"}
            reviewed = json.loads(manifest.read_text()).get("reviewed") or ()
            return cls._GT_KINDS & frozenset(reviewed)
        except (OSError, ValueError):
            return frozenset()

    def _shown_border(self, img_dict):
        """The crop the picture shows, as a clamped (l, t, r, b) border in px:
        your crop rect when you drew one, else the analysis' border."""
        crop = self.annotations[img_dict["stem"]].get("crop_correction")
        if crop:
            x, y, cw, ch = [int(v) for v in crop]
            W, H = img_dict["width"], img_dict["height"]
            return (max(x, 0), max(y, 0), max(W - x - cw, 0), max(H - y - ch, 0))
        return tuple(int(v) for v in (img_dict.get("border") or (0, 0, 0, 0)))

    def _shown_params_of(self, images, text):
        """{stem: the params the picture shows} — your edits applied over the
        auto analysis — derived in parallel threads (a corrected crop / film base
        re-runs the frame's NN on the full negative; each thread has its own
        negative loader, as write_apply_results) behind the canvas progress
        overlay."""
        from concurrent.futures import ThreadPoolExecutor, as_completed
        import auto_negadoctor as an
        todo = [img for img in images if img.get("params")]
        if not todo:
            return {}

        def one(img):
            with self._private_neg_loader(vignette=True, banding=True):
                return self._corrected_params(img) or copy.deepcopy(img["params"])

        def work():
            out, total = {}, len(todo)
            with ThreadPoolExecutor(max_workers=an._proc_workers(total),
                                    thread_name_prefix=nm._POOL_PREFIX) as ex:
                futs = {ex.submit(one, img): img["stem"] for img in todo}
                for k, fut in enumerate(as_completed(futs), 1):
                    out[futs[fut]] = fut.result()
                    self.close_progress(k, total, f"{text} ({k}/{total} frames)…")
            return out

        return self._run_with_progress(f"{text}…", work)

    # -- the record of what each frame shows (2026-12-08) ------------------------
    # User: "GT I SHOW I APPROVED THE FRAME … WE SHOULD CALIBRATE TO EXACTLY WHAT I
    # SAW AND SAVED AS GT, THAT INCLUDES FILM BASE, CROP AND LOOK". The stored
    # settings + your overrides did not always add up to the screen: a corrected
    # crop / film base re-runs the NN, a B&W film-base pick re-levels Dmin, a B&W
    # frame ignores wheel overrides. So every save writes `shown` into the frame's
    # annotation file, and the calibration's ground-truth loaders read it first
    # (run_quality_tests: _load_gt_base / gt_params_for_frame, _gt_crops_detail,
    # _load_gt_film_base).
    def _edit_state(self, stem):
        """Your edits of a frame, comparable (to tell whether you changed it)."""
        ann = self.annotations[stem]
        return json.dumps({k: ann.get(k) for k in SNAPSHOT_FIELDS if k != "patch_notes"},
                          sort_keys=True, default=str)

    def _snapshot_edits(self):
        """Remember your edits of every frame as the saved session holds them
        (at open, after the automatic move off a gone model, after a Save as
        new): a frame still the same at a banding update shows what you
        approved only in its saved record (_gt_capture)."""
        self._edits_at_open = ({s: self._edit_state(s) for s in self.annotations}
                               if getattr(self, "_gt_source", None) is not None
                               and getattr(self, "annotations", None) else {})

    def _source_shown(self, stem):
        """The `shown` record of a frame in the SAVED session (not the working
        copy, where an auto-save writes what the screen shows now), or None."""
        if getattr(self, "_gt_source", None) is None:
            return None
        try:
            with open(self._gt_source / f"{stem}{self.ANNOTATION_SUFFIX}",
                      encoding="utf-8") as fh:
                rec = json.load(fh).get("shown")
        except (OSError, ValueError, AttributeError):
            return None
        return rec if isinstance(rec, dict) else None

    def _record_kept(self, stem):
        """True while the frame's saved `shown` record must stay as it is: a GT
        preset switch could not rebuild its approved picture exactly and you
        have not edited it since."""
        held = self._keep_record.get(stem)
        if held is None:
            return False
        if held != self._edit_state(stem):
            del self._keep_record[stem]        # your own edit: record the screen
            return False
        return True

    def _shown_params(self, img_dict):
        """The params this frame shows (your edits over the analysis), derived
        with the roll's vignette correction ON (darktable applies it whatever the
        N view toggle shows). A bulk precompute (_shown_precomputed) serves it
        when installed; else the GUI's negative cache when the view has the
        correction on; else the negative is loaded for it."""
        if self._record_kept(img_dict["stem"]):
            return None      # keep the saved record of the approved picture
        cache = getattr(self, "_shown_cache", None)
        if cache is not None and img_dict["stem"] in cache:
            if img_dict["stem"] in self._repredict_failed:
                return None
            return cache[img_dict["stem"]]
        if (getattr(self, "vignette_on", True) and getattr(self, "banding_on", True)
                and getattr(self._neg_tls, "loader", None) is None
                and threading.current_thread() is threading.main_thread()):
            p = self._corrected_params(img_dict)
        else:
            with self._private_neg_loader(vignette=True, banding=True):
                p = self._corrected_params(img_dict)
        if img_dict["stem"] in self._repredict_failed:
            return None      # not the approved picture: its model can't be loaded
        return p or copy.deepcopy(img_dict.get("params"))

    def _shown_film_base(self):
        """The roll's film base the frames show, in the shape (and with the
        arithmetic) of the film-base ground-truth loader (rqt._load_gt_film_base):
        your global film base — its colour ÷ its exposure factor, at your film-base
        rect on its frame, else the analysis' rect there — else the analysis'
        winner (its applied Dmin ÷ its exposure factor). None when the frames
        don't say."""
        by_stem = {im["stem"]: im for im in self.images}
        ovr = self.global_base_override
        if ovr and ovr.get("source_stem") in by_stem:
            img = by_stem[ovr["source_stem"]]
            W, H = img["width"], img["height"]
            fac = float(ovr["winner_factor"])
            corr = self.annotations[img["stem"]]["patch_corrections"].get("film_base")
            win = self._detected_rect(img, "film_base")
            rect = (_norm_xywh(corr, W, H) if corr
                    else _norm_xywh(win, W, H) if win else None)
            return {"source": "override", "stem": img["stem"], "rect": rect,
                    "rgb_norm": [float(v) / fac for v in ovr["winner_rgb"]]}
        for img in sorted(self.images, key=lambda im: im["stem"]):
            fb = img.get("film_base") or {}
            fac = (img.get("exif") or {}).get("exposure_factor")
            if not fb.get("is_global_winner") or not fac or not fb.get("applied_dmin"):
                continue
            win = self._detected_rect(img, "film_base")
            return {"source": "approved_auto", "stem": img["stem"],
                    "rect": (_norm_xywh(win, img["width"], img["height"])
                             if win else None),
                    "rgb_norm": [float(v) / fac for v in fb["applied_dmin"]]}
        return None

    def _shown_record(self, img_dict):
        """What this frame shows, for its annotation file: `params` (every
        negadoctor value of the picture, full precision), `crop` (normalized
        [x, y, w, h] as the crop ground-truth loader reads it) + `crop_source`
        (hand = your rect, auto = the analysis' border), the `vignette` its
        negative is corrected with, the roll's `film_base` (_shown_film_base),
        the `orientation` it is shown in (the turn relative to the export).
        None for a frame without params."""
        params = self._shown_params(img_dict)
        if not params:
            return None
        W, H = img_dict["width"], img_dict["height"]
        crop = self.annotations[img_dict["stem"]].get("crop_correction")
        if crop:
            rect, src = _norm_xywh(crop, W, H), "hand"
        else:
            left, top, right, bottom = (float(v) for v in
                                        (img_dict.get("border") or (0, 0, 0, 0)))
            rect = [left / W, top / H, (W - left - right) / W, (H - top - bottom) / H]
            src = "auto"
        rec = {"params": _jsonable(params), "crop": rect, "crop_source": src,
               "vignette": _jsonable(img_dict.get("vignette")),
               "orientation": int(self._turn_of(img_dict))}
        fb = self._shown_film_base()
        if fb:
            rec["film_base"] = _jsonable(fb)
        return rec

    @contextlib.contextmanager
    def _shown_precomputed(self, images, text="Recording what each frame shows"):
        """Within this block _shown_params serves `images` from one parallel
        pass (behind the progress overlay) — for saves of many frames at once."""
        prev = getattr(self, "_shown_cache", None)
        self._shown_cache = dict(prev or {}, **self._shown_params_of(images, text))
        try:
            yield
        finally:
            self._shown_cache = prev

    def _shown_records(self):
        """{stem: _shown_record} of every frame (one parallel pass)."""
        with self._shown_precomputed(self.images):
            return {img["stem"]: rec for img in self.images
                    if (rec := self._shown_record(img))}

    @staticmethod
    def _same_value(a, b, rel=1e-6):
        a, b = float(a), float(b)
        return abs(a - b) <= max(rel * max(abs(a), abs(b)), 1e-9)

    def _gt_capture(self, intent):
        """What a ground-truth session approved, as the picture shows it NOW —
        taken before a re-analysis replaces the frames (_gt_materialize keeps it
        afterwards). Per frame: the crop (crop approved); the vignette the frames
        are corrected with + every params value on screen, + a B&W frame's own
        neutralization (look approved; the params only on a preset switch — a film
        base you change yourself re-derives the look). Plus, on a preset switch with the film base or the look
        approved and no film base of yours set, the approved film base to pin as
        your override (`pin`), so the new preset computes on it.

        `intent` "banding" (Ground truth → Update scanner banding fix) is a
        preset switch whose look comes from the SAVED session's record on every
        frame you haven't edited in this window: today's code may re-derive a
        corrected crop's look a little differently from what you approved
        (2208-1, 2026-12-16: the main stripe's preview moved ~0.4 px with the
        export_scale fix, so 36 of 38 re-runs of the NN differed slightly)."""
        frozen = self._gt_frozen
        look = "look" in frozen
        switch = intent in ("preset", "banding")
        state = {"pin": None, "frames": {}}
        if (switch and frozen & {"film_base", "look"}
                and not self.global_base_override):
            state["pin"] = self._approved_base_override()
        shown = {}
        if look and switch:
            # where the screen can't show the approved picture any more (its
            # model is gone), or a frame keeps its saved record, the record IS it
            for img in self.images:
                s = img["stem"]
                rec = None
                if self._frame_model_gone(img) or self._record_kept(s):
                    rec = self._saved_shown(s)
                elif (intent == "banding" and s in self._edits_at_open
                      and self._edits_at_open[s] == self._edit_state(s)):
                    rec = self._source_shown(s)
                if rec and rec.get("params"):
                    shown[s] = copy.deepcopy(rec["params"])
            rest = [img for img in self.images if img["stem"] not in shown]
            if rest:
                shown.update(self._shown_params_of(rest, "Reading your approved look"))
        for img in self.images:
            st = {}
            if "crop" in frozen:
                st["border"] = self._shown_border(img)
            if "orientation" in frozen:
                st["turn"] = int(self._turn_of(img))
            if look:
                st["vignette"] = copy.deepcopy(
                    {k: img[k] for k in ("vignette", "vignette_info") if k in img})
            if img["stem"] in shown:
                st["params"] = shown[img["stem"]]
                if self._is_bw(img):
                    # a B&W frame's own neutralization (Dmin chroma + wb, fit over
                    # its auto crop) has no override: it is kept as it was
                    p = img["params"]
                    st["bw_neutral"] = copy.deepcopy(
                        {"params": {k: p[k] for k in ("Dmin", "wb_low", "wb_high")
                                    if k in p},
                         "record": img.get("bw_neutral")})
            state["frames"][img["stem"]] = st
        return state

    def _gt_materialize(self, state):
        """Keep a ground-truth session's approved picture on the new analysis now
        in self.images: the new values are the AUTO ones, and every approved
        value that differs from them becomes your override — the film base
        (`pin` -> your global film base), the crop (-> your crop rect), the print
        params + both wb wheels (-> your print / wheel overrides); an override
        the new auto value already equals is dropped. What has no override stays
        in the frames as approved: the vignette, and a B&W frame's neutralization
        (its Dmin chroma + wb; B&W shows no wheels). Changed annotations are
        saved by the caller (_persist_active_session, with what each frame now
        shows). Returns (the info text or None when nothing was kept, the stems
        whose annotations changed)."""
        frames, pin = state["frames"], state["pin"]
        touched = set()
        if pin and pin.get("source_stem") in self.annotations:
            src = pin["source_stem"]
            snap = {"winner_rgb": [float(v) for v in pin["winner_rgb"]],
                    "winner_factor": float(pin["winner_factor"])}
            for s, a in self.annotations.items():
                if s != src and a.get("global_base"):
                    a["global_base"] = None
                    touched.add(s)
            self.annotations[src]["global_base"] = snap
            self.global_base_source = src
            self.global_base_override = dict(snap, source_stem=src)
            touched.add(src)
        crops = turns = 0
        for img in self.images:
            st = frames.get(img["stem"]) or {}
            ann = self.annotations[img["stem"]]
            if "turn" in st:
                # the approved turn: a marking of yours only where the new
                # automatic turn (darktable's, else the new model's suggestion)
                # differs
                want = int(st["turn"])
                new = None if want == self._auto_turn(img) else want
                turns += new is not None
                if ann.get("orientation") != new:
                    ann["orientation"] = new
                    touched.add(img["stem"])
            if "vignette" in st:
                for k in ("vignette", "vignette_info"):
                    if k in st["vignette"]:
                        img[k] = copy.deepcopy(st["vignette"][k])
                    else:
                        img.pop(k, None)
            if "border" in st:
                want = tuple(st["border"])
                old = ann.get("crop_correction")
                if want == tuple(int(v) for v in (img.get("border") or (0, 0, 0, 0))):
                    new = None                        # the new auto crop IS it
                elif old and self._shown_border(img) == want:
                    new = old                         # your rect, as you drew it
                else:
                    W, H = img["width"], img["height"]
                    new = [want[0], want[1], W - want[0] - want[2],
                           H - want[1] - want[3]]
                crops += new is not None
                if new != old:
                    ann["crop_correction"] = new
                    touched.add(img["stem"])
        self._neg_cache_key = None
        need = [img for img in self.images if "params" in (frames.get(img["stem"]) or {})]
        kept = {}
        if need:
            before = {}
            for img in need:
                bwn = frames[img["stem"]].get("bw_neutral")
                if bwn and self._is_bw(img) and img.get("params"):
                    img["params"].update(copy.deepcopy(bwn["params"]))
                    img["params_hex"] = nm.encode_negadoctor_params(img["params"])
                    img["bw_neutral"] = copy.deepcopy(bwn["record"])
                ann = self.annotations[img["stem"]]
                before[img["stem"]] = (ann["print_overrides"], ann["wb_overrides"])
                ann["print_overrides"] = {}
                if not self._is_bw(img):   # a B&W frame ignores wb overrides
                    ann["wb_overrides"] = {}
            base = self._shown_params_of(need, "Keeping your approved look")
            for img in need:
                stem = img["stem"]
                ann, want, b = self.annotations[stem], frames[stem]["params"], base[stem]
                po = {n: float(want[n]) for n in PRINT_PARAMS
                      if n in want and n in b and not self._same_value(want[n], b[n])}
                wo = dict(ann["wb_overrides"])
                if not self._is_bw(img):
                    for name in WB_NAMES:
                        p = WB_NAME_PARAM[name]
                        if want.get(p) and not self._same_rgb(want[p], b.get(p)):
                            wo[WB_NAME_OVR[name]] = [float(v) for v in want[p]]
                ann["print_overrides"], ann["wb_overrides"] = po, wo
                if (po, wo) != before[stem]:
                    touched.add(stem)
                # what the picture now shows = b with those overrides on top
                final = dict(b)
                for n, v in po.items():
                    final[n] = nm.clamp(v, self._print_range(n))
                for key, wb in wo.items():
                    if not self._is_bw(img):
                        final["wb_low" if key == "shadows" else "wb_high"] = wb
                kept[stem] = [k for k in want if not self._same_param(want[k], final.get(k))]
        if not pin and not any(frames.values()):
            return None, touched
        n_over = sum(1 for s in kept if self.annotations[s]["print_overrides"]
                     or self.annotations[s]["wb_overrides"])
        off = {s: k for s, k in kept.items() if k}
        # a frame whose approved picture could not be rebuilt exactly keeps its
        # saved record of it — until you edit that frame yourself
        for s in off:
            self._keep_record[s] = self._edit_state(s)
        lines = ["Kept the picture this ground-truth session approved: the new "
                 "analysis gives the AUTO values (X shows them), and what you "
                 "approved is kept as your overrides where it differs "
                 "(reset an override to take the preset's value)."]
        if pin:
            lines.append(f"Film base: pinned as your global film base on "
                         f"{pin.get('source_stem')}.")
        if any("border" in (st or {}) for st in frames.values()):
            lines.append(f"Crops: {crops} frame(s) differ from the new auto crop.")
        if any("turn" in (st or {}) for st in frames.values()):
            lines.append(f"Orientation: {turns} frame(s) differ from the new "
                         "automatic turn (kept as your turns).")
        if need:
            lines.append(f"Look: {n_over} of {len(need)} frame(s) carry overrides.")
        if off:
            lines.append("NOT kept exactly on " + ", ".join(
                f"{s} ({'/'.join(k)})" for s, k in sorted(off.items())[:6])
                + (" …" if len(off) > 6 else "")
                + " — no override exists for that value. Their saved record "
                "of the approved picture is kept (calibration uses it) until you "
                "edit them.")
        return "\n".join(lines), touched

    @classmethod
    def _same_param(cls, a, b):
        if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
            return (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple))
                    and len(a) == len(b)
                    and all(cls._same_value(x, y) for x, y in zip(a, b)))
        if a is None or b is None or isinstance(a, str) or isinstance(b, str):
            return a == b
        return cls._same_value(a, b)

    def _approved_base_override(self):
        """The session's approved film base as a process_roll `base_override`, so
        a preset switch in a session that approved the film base (or the look)
        but not everything computes the rest ON that base: the active override,
        else the one the frames were analyzed with, else the stored auto winner.
        None when the stored frames don't say."""
        ovr = self._override_for_analysis()
        if ovr:
            return ovr
        fbs = [im.get("film_base") or {} for im in self.images]
        baked = next((fb["base_override"] for fb in fbs if fb.get("base_override")),
                     None)
        if baked:
            return dict(baked)
        for fb in fbs:
            nn = fb.get("nn") or {}
            stem = nn.get("winner_stem") or fb.get("global_winner_stem")
            if stem and nn.get("winner_rgb") and nn.get("winner_factor"):
                out = {"source_stem": stem,
                       "winner_rgb": [float(v) for v in nn["winner_rgb"]],
                       "winner_factor": float(nn["winner_factor"])}
                rect = nn.get("rect") or fb.get("global_rect_on_winner")
                if rect:
                    out["rect"] = [int(v) for v in rect]
                return out
        # a session older than the NN film base: its winner frame's applied Dmin
        # (what _load_gt_film_base approves for it too)
        for img in self.images:
            fb = img.get("film_base") or {}
            fac = self._frame_factor(img)
            if fb.get("is_global_winner") and fb.get("applied_dmin") and fac:
                out = {"source_stem": img["stem"],
                       "winner_rgb": [float(v) for v in fb["applied_dmin"][:3]],
                       "winner_factor": float(fac)}
                if fb.get("global_rect_on_winner"):
                    out["rect"] = [int(v) for v in fb["global_rect_on_winner"]]
                return out
        return None

    def _persist_active_session(self, label, also=()):
        """Bake the active preset's FULL state into the on-disk session so a
        copied folder is self-contained ground truth (and preset-deletion
        resilient — the render reads the baked params, never the named preset).

        Re-writes every {stem}_debug_nega.json from self.images with the active
        preset's constant block + its name, refreshes the in-memory constants
        (so the report + UI agree), and re-saves every EXISTING annotation file
        (+ those of the stems in `also`) — its `applied` baseline and its record
        of what the frame shows (`shown`, one parallel pass). Non-review only —
        in a review session the dropdown drives review['live'], not the base."""
        if getattr(self, "review_mode", False) or not self.images:
            return
        import auto_negadoctor as an
        named = bool(label) and label != self._PRESET_AS_EXPORTED
        preset_name = label if named else getattr(self, "_exported_preset_name", None)
        constants = None
        if named:
            try:
                constants = an.frame_constants(self._cfg_for_preset(label))
            except Exception as e:   # preset deleted/unreadable since baking
                print(f"WARN: preset '{label}' unreadable; baking saved "
                      f"constants instead: {e}")
        if constants is None:                   # "(as exported)" OR preset gone
            constants = dict(getattr(self, "_exported_constants", None)
                             or self.constants or {})
        try:
            an.write_session_dicts(self.images, self.session_dir,
                                   constants=constants, preset=preset_name)
        except Exception as e:
            print(f"WARN: could not persist session under '{label}': {e}")
            return
        self.constants = constants
        self.data["constants"] = constants
        # Refresh `applied` + `shown` in already-annotated frames against the new
        # base (don't create files for un-annotated frames — keeps the GT folder
        # clean; a saved GT session has one for every frame).
        also = set(also or ())
        save = [img for img in self.images
                if img["stem"] in also or os.path.exists(os.path.join(
                    self.session_dir, f"{img['stem']}{self.ANNOTATION_SUFFIX}"))]
        if save:
            with self._shown_precomputed(save):
                for img in save:
                    self._auto_save(img["stem"])

    # -- Ground truth → Save as ground-truth roll… (docs/adding_a_gt_roll.md) ----
    @staticmethod
    def _add_gt_roll():
        """tests/add_gt_roll.py (the ground-truth saving), imported on demand."""
        tests = str(Path(__file__).resolve().parent / "tests")
        if tests not in sys.path:
            sys.path.insert(0, tests)
        import add_gt_roll
        return add_gt_roll

    def _gt_roll_dialog(self, guess, fixed_roll=False, reviewed=None,
                        title="Save as ground-truth roll", intro_text=None):
        """Ask roll id / session folder / what was reviewed. Returns
        (roll_id, session_name, reviewed kinds) or None. `fixed_roll`: the roll
        id is shown, not asked; `reviewed`: the kinds ticked at first (default:
        all but the orientation)."""
        from PySide6 import QtWidgets
        agr = self._add_gt_roll()
        dlg = QtWidgets.QDialog(self.root)
        dlg.setWindowTitle(title)
        form = QtWidgets.QFormLayout(dlg)
        intro = QtWidgets.QLabel(intro_text or (
            "Copies this session's markings (+ the settings shown) and hard-links "
            "its TIFF exports + EXIF into the calibration fixtures. Then run the "
            "calibration manager's config retrain_chain.\n\n"
            "Tick what you REVIEWED in this session: for those, a frame you didn't "
            "touch counts as correct exactly as shown."))
        intro.setWordWrap(True)
        form.addRow(intro)
        roll_edit = QtWidgets.QLineEdit(guess or "")
        if fixed_roll:
            roll_edit.setReadOnly(True)
        form.addRow("roll id", roll_edit)
        sess_edit = QtWidgets.QLineEdit(agr.default_session_name())
        form.addRow("session folder", sess_edit)
        boxes = {}
        for kind, text in (("film_base", "film base"), ("crop", "crops"),
                           ("look", "look (wb + print)"),
                           ("orientation", "orientation (every frame upright)")):
            boxes[kind] = QtWidgets.QCheckBox(f"I reviewed the {text}")
            # orientation: only when you went through the frames' turns (Ctrl+]
            # / Ctrl+[) — ticked, every untouched frame counts as upright as shown
            boxes[kind].setChecked(kind in reviewed if reviewed is not None
                                   else kind != "orientation")
            form.addRow(boxes[kind])
        where = QtWidgets.QLabel()

        def _where():
            used = ["vignette"] + [u for k, u in (
                ("film_base", "film base"), ("crop", "crop"), ("look", "inversion"),
                ("orientation", "orientation"))
                if boxes[k].isChecked()]
            where.setText("→ tests/fixtures/rolls/<roll id>/ — used by the "
                          + ", ".join(used) + " calibrations")
        for b in boxes.values():
            b.toggled.connect(lambda _on: _where())
        _where()
        form.addRow(where)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok
                                        | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return None
        return (roll_edit.text().strip(), sess_edit.text().strip(),
                [k for k, b in boxes.items() if b.isChecked()])

    def _save_as_gt_roll(self):
        """Put this session's frames, EXIF and annotations into the calibration
        fixtures (tests/add_gt_roll.py) and show what the calibrations will get
        from the roll (tests/check_gt_rolls.py)."""
        from PySide6 import QtWidgets
        tests = str(Path(__file__).resolve().parent / "tests")
        if tests not in sys.path:
            sys.path.insert(0, tests)
        import add_gt_roll as agr
        if not self.images:
            return
        # the on-disk session must be what the screen shows (as on close)
        if getattr(self, "_session_switched", False):
            self._persist_active_session(self._current_preset_label)
        got = self._gt_roll_dialog(agr.guess_roll_id(self.session_dir))
        if not got:
            return
        roll_id, session_name, reviewed = got
        lines = []
        try:
            agr.save_gt_roll(self.session_dir, roll_id, session_name,
                                   reviewed=reviewed,
                                   stems=[im["stem"] for im in self.images],
                                   shown=self._shown_records(),
                                   log=lines.append)
            report = agr.check_text(roll_id)
        except Exception as e:   # noqa: BLE001
            QtWidgets.QMessageBox.critical(self.root, "Save as ground-truth roll",
                                           str(e))
            return
        QtWidgets.QMessageBox.information(
            self.root, "Save as ground-truth roll",
            "\n".join(lines) + "\n\n" + report + "\n\nNext: calibration manager → "
            "Configs → retrain_chain → Enqueue (docs/adding_a_gt_roll.md).")

    def _gt_new_session_dialog(self, roll_id, old_session, reviewed):
        """The "Save as new ground-truth session" dialog. Returns
        (session_name, reviewed kinds) or None."""
        got = self._gt_roll_dialog(
            roll_id, fixed_roll=True, reviewed=reviewed,
            title="Save as new ground-truth session",
            intro_text=(
                f"Saves what this window shows as a NEW session of roll {roll_id}. "
                f"{old_session} stays as it is (a saved session never changes); "
                "this window then shows the new one.\n\n"
                "Tick what you REVIEWED: for those, a frame you didn't touch counts "
                "as correct exactly as shown."))
        return (got[1], got[2]) if got else None

    def _save_as_new_gt_session(self):
        """Ground truth → Save as new ground-truth session… (a saved session,
        which is read-only): write what the window shows — its working copy — as
        a new session of the same roll; the window then shows the new session
        (read-only too, on a fresh working copy). The opened session is never
        written. Returns True when a session was saved."""
        from PySide6 import QtWidgets
        agr = self._add_gt_roll()
        title = "Save as new ground-truth session"
        if not self.images or self._gt_source is None:
            return False
        if getattr(self, "_reanalyzing", False):
            QtWidgets.QMessageBox.information(
                self.root, title, "Wait for the re-analysis to finish first.")
            return False
        roll_dir, old = agr.gt_session_roll(self._gt_source)
        # the working copy must be what the screen shows (as on close)
        if getattr(self, "_session_switched", False):
            self._persist_active_session(self._current_preset_label)
        self._auto_save(self.images[self.current_idx]["stem"])
        got = self._gt_new_session_dialog(roll_dir.name, old,
                                          agr.session_reviewed(self._gt_source))
        if not got:
            return False
        name, reviewed = got
        lines = []
        try:
            res = agr.save_gt_session_as(self.session_dir, name, reviewed=reviewed,
                                         stems=[im["stem"] for im in self.images],
                                         shown=self._shown_records(),
                                         log=lines.append, source=self._gt_source)
        except Exception as e:   # noqa: BLE001
            QtWidgets.QMessageBox.critical(self.root, title, str(e))
            return False
        new = Path(res["session"])
        lines.append(f"{old} is unchanged (a saved session never changes).")
        self._gt_repoint(new)
        lines.append(f"This window now shows {new.name}: further edits need "
                     "another Save as new.")
        try:
            report = agr.check_text(roll_dir.name)
        except Exception as e:   # noqa: BLE001
            report = f"(no roll summary: {e})"
        QtWidgets.QMessageBox.information(
            self.root, title,
            "\n".join(lines) + "\n\n" + report + "\n\nNext: calibration manager → "
            "Configs → retrain_chain → Enqueue (docs/adding_a_gt_roll.md).")
        return True

    # -- a saved ground-truth session is read-only: the working copy ------------
    # GT_UNSAVED_CHOICE / GT_RECOVER_CHOICE answer the two questions without a
    # dialog (tests): "save" / "discard" / "cancel", and True (recover) / False.
    GT_UNSAVED_CHOICE = None
    GT_RECOVER_CHOICE = None

    def _open_gt_working_copy(self, source):
        """A fresh working copy of saved session `source`, after dealing with
        the copies a crashed window left behind: one holding edits is offered
        back (newest first; the edits then count as unsaved), one without is
        removed. A copy of a window still running is left alone, and one that
        another window opening this session takes first is skipped."""
        agr = self._add_gt_roll()
        work = agr.open_working_copy(source)
        for old, changed in agr.leftover_copies(source):
            old = agr.claim_leftover(old)
            if old is None:         # another window opening this session took it
                continue
            if not changed:
                agr.discard_working_copy(old)
                continue
            if self._ask_recover(old, agr.changed_frames(old)):
                agr.recover_into(old, work)
                agr.discard_working_copy(old)
                break               # any older ones are offered next time
            agr.discard_working_copy(old)
        return work

    def _ask_recover(self, old, frames):
        """A window editing this session ended without closing (a crash) and
        left unsaved edits in `old`: recover them? True = yes."""
        if self.GT_RECOVER_CHOICE is not None:
            return bool(self.GT_RECOVER_CHOICE)
        from PySide6 import QtWidgets
        import datetime as _dt
        when = _dt.datetime.fromtimestamp(Path(old).stat().st_mtime)
        shown = ", ".join(frames[:8]) + (" …" if len(frames) > 8 else "")
        ans = QtWidgets.QMessageBox.question(
            None, "Unsaved ground-truth edits found",
            f"A window editing {self._gt_source.parent.name} · "
            f"{self._gt_source.name} ended without closing "
            f"({when:%Y-%m-%d %H:%M}) and left unsaved edits on "
            f"{len(frames)} frame(s): {shown}\n\n"
            "Recover them into this window? (No discards them. The saved session "
            "itself never changed.)",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.Yes)
        return ans == QtWidgets.QMessageBox.Yes

    def _gt_changed(self):
        """Is there anything to save? The working copy (as saved by now) differs
        from the session it started from."""
        if self._gt_work is None:
            return False
        return self._gt_force_dirty or self._add_gt_roll().work_changed(self._gt_work)

    def _gt_repoint(self, session):
        """Show saved session `session` (just saved): a fresh working copy of it,
        the old one removed."""
        agr = self._add_gt_roll()
        old = self._gt_work
        self._gt_source = Path(session).resolve()
        self._gt_work = agr.open_working_copy(self._gt_source)
        self.session_dir = self.export_dir = str(self._gt_work)
        agr.discard_working_copy(old)
        self._gt_force_dirty = False
        self._session_switched = False      # the new session holds the preset
        self._gt_frozen = self._gt_frozen_kinds(self._gt_source)   # what IT approved
        self._snapshot_edits()              # …and its records are what you saw now
        self._update_title()

    def _ask_unsaved_gt(self):
        """Closing with unsaved edits in a saved (read-only) session: "save" /
        "discard" / "cancel"."""
        if self.GT_UNSAVED_CHOICE is not None:
            return self.GT_UNSAVED_CHOICE
        from PySide6 import QtWidgets
        box = QtWidgets.QMessageBox(self.root)
        box.setWindowTitle("Unsaved ground-truth edits")
        box.setIcon(QtWidgets.QMessageBox.Warning)
        frames = self._add_gt_roll().changed_frames(self._gt_work)
        box.setText(
            f"{self._gt_source.name} is a saved ground-truth session: it never "
            "changes, so your edits in this window are not saved anywhere yet"
            + (f" ({len(frames)} frame(s) changed)." if frames else ".")
            + "\n\nSave them as a new ground-truth session, or discard them?")
        save = box.addButton("Save as new session…", QtWidgets.QMessageBox.AcceptRole)
        discard = box.addButton("Discard edits", QtWidgets.QMessageBox.DestructiveRole)
        box.addButton("Cancel", QtWidgets.QMessageBox.RejectRole)
        box.setDefaultButton(save)
        box.exec()
        clicked = box.clickedButton()
        return "save" if clicked is save else "discard" if clicked is discard \
            else "cancel"

    def handoff_dir(self):
        """darktable's hand-off files (applied_results.txt, close_choices.txt) go
        where its Lua reads them: the chosen folder itself — not the working
        copy, nor the session a Save as new made meanwhile (they are no ground
        truth; git ignores them under fixtures/)."""
        src = getattr(self, "_gt_opened", None)
        return str(src) if src is not None else self.session_dir

    def _capture_exported_baseline(self):
        """Remember the constants + preset name the baked "(as exported)" state
        was written with, so switching back to it re-bakes the ORIGINAL look
        (a migrated GT folder's "(as exported)" is its saved preset, NOT default)."""
        self._exported_constants = dict(self.constants or {})
        self._exported_preset_name = (
            (self.images[0].get("preset") if getattr(self, "images", None)
             else None)
            or getattr(self, "start_preset", None))

    def _set_bw_mode(self, mode):
        """Film-type override: re-run the analysis as colour/B&W/auto. The result
        depends on bw_mode, so drop the by-preset cache and re-analyze under the
        current preset (reuses the preset re-analysis plumbing — _call_process_roll
        reads self.bw_mode)."""
        if getattr(self, "_reanalyzing", False) or getattr(self, "_analyzing", False):
            self._bw_mode_var.set(self.bw_mode)   # busy: revert the radio
            return
        if mode == getattr(self, "bw_mode", "auto"):
            return
        if self._gt_frozen & {"film_base", "look"}:
            if getattr(self, "_bw_mode_var", None) is not None:
                self._bw_mode_var.set(self.bw_mode)    # revert the radio
            self._set_info_text(
                "This ground-truth session approved its film base / look for the "
                "film type it shows; switching colour ↔ B&W would re-derive them. "
                "Run AutoNegadoctor on the roll in darktable to redo it as the "
                "other film type.")
            return
        self.bw_mode = mode
        self._preset_cache = {}                    # cached results are per bw_mode
        self._start_reanalysis(self._current_preset_label)

    _ACTIVE_BASE = object()   # sentinel: "use the active film-base override"

    def _preset_loads(self, name):
        try:
            self._cfg_for_preset(name)
            return True
        except Exception:   # noqa: BLE001 — deleted / unreadable preset
            return False

    @staticmethod
    def _active_preset_name():
        """darktable's active preset (presets/active.txt), else "default"."""
        import auto_negadoctor as an
        try:
            name, _entry = an.read_active_preset()
        except ValueError:
            name = None
        return name or "default"

    def _preset_to_run(self, label):
        """The preset process_roll actually runs for a dropdown label. A named
        preset runs as itself. "(as exported)" re-runs the preset the export was
        baked with (a migrated GT folder's own preset) when it still loads, else
        DEFAULT_TUNING (e.g. an old session baked under a spec-07 "nn: NAME"
        label, gone since 2026-12-05)."""
        if label != self._PRESET_AS_EXPORTED:
            if self._gt_frozen and not self._preset_loads(label):
                # a ground-truth session's baked preset may be deleted by now; what
                # it approved stays as stored, so run darktable's active preset
                return self._active_preset_name()
            return label
        name = getattr(self, "_exported_preset_name", None)
        if name and name != self._PRESET_AS_EXPORTED:
            try:
                self._cfg_for_preset(name)
                return name
            except Exception:
                pass
        return label

    def _start_reanalysis(self, preset_name, base_override=_ACTIVE_BASE,
                          message=None, intent="preset"):
        """Kick off process_roll under `preset_name` (a dropdown label) on a
        background thread; the result + progress are marshalled back to the GUI
        thread via a queue (the worker must not touch widgets — same pattern as
        the thumbnail loader). Progress is shown by the centered canvas overlay,
        exactly like the first start (no bar next to the dropdown).
        `base_override` defaults to the ACTIVE global film-base override, so a
        preset / film-type switch keeps honoring the user's film base."""
        if base_override is self._ACTIVE_BASE:
            base_override = self._override_for_analysis()
        self._reanalyzing = True
        self.preset_combo.setEnabled(False)
        self._update_canvas_status()        # film-base preview note -> "re-analyzing…"
        self._show_canvas_message(message or f"Applying preset '{preset_name}'…")
        self._reanalysis_queue = queue.Queue()
        threading.Thread(target=self._reanalysis_worker,
                         args=(preset_name, base_override, intent),
                         daemon=True).start()
        self.after(100, self._poll_reanalysis)

    def _reanalysis_worker(self, preset_name, base_override=_ACTIVE_BASE,
                           intent="preset"):
        import auto_negadoctor as an
        q = self._reanalysis_queue
        if base_override is self._ACTIVE_BASE:
            base_override = self._override_for_analysis()

        def progress(done, total):
            q.put(("progress", done, total))

        result = {"preset": preset_name, "images": None, "error": None,
                  "base_override": base_override, "intent": intent}
        try:
            frames, roll = self._call_process_roll(
                self._preset_to_run(preset_name), progress,
                base_override=base_override)
            by_stem = {}
            for fr in frames:
                data = an.frame_session_dict(fr, roll)
                if data is not None:
                    by_stem[data["stem"]] = data
            if not by_stem:
                raise RuntimeError(
                    "no frames could be analyzed (source negatives missing?)")
            # Every frame this run analyzed (a run-mode re-analysis covers the
            # whole export, so frames an earlier run failed come back); the
            # frames already shown that errored this time keep their previous
            # dict at install (_merge_frames: the roll never shrinks).
            result["images"] = list(by_stem.values())
            result["failed"] = {fr["stem"]: fr["error"] for fr in frames
                                if fr.get("error")}
            result["total"] = len(frames)
        except Exception as e:   # surfaced to the user on the Tk thread
            result["error"] = e
        q.put(("result", result))

    def _poll_reanalysis(self):
        try:
            while True:
                item = self._reanalysis_queue.get_nowait()
                if item[0] == "progress":
                    _, done, total = item
                    self._set_analyzing_pct((100.0 * done / total)
                                            if total else 0.0)
                else:                       # ("result", result)
                    self._finish_reanalysis(item[1])
                    return
        except queue.Empty:
            pass
        self.after(100, self._poll_reanalysis)

    def _finish_reanalysis(self, result):
        self._reanalyzing = False
        self._update_preset_combo_state()   # readonly (review: only when live)
        self._clear_canvas_message()
        if result["error"] is not None or not result["images"]:
            QtWidgets.QMessageBox.critical(self.root, "Preset analysis failed", f"Could not apply preset '{result['preset']}':\n{result['error']}")
            self.preset_var.set(self._current_preset_label)
            self._base_reanalysis_pending = False   # don't loop on a failing run
            self._rebase_note = None
            self._banding_note = None
            return
        # Memoize so a later switch back to this preset (+ film base) is instant
        # (see _preset_cache note in init_selection_state).
        rej = self._rejected_base_override(result.get("images"))
        if rej:
            result["base_override"] = None
            self._drop_rejected_base_override(rej)
        ovr = result.get("base_override")
        self._preset_cache[self._analysis_cache_key(result["preset"], ovr)] = \
            copy.deepcopy(result["images"])
        if "failed" in result:
            self._failed_frames = result["failed"]
            self._analysis_total = result["total"]
        self._apply_reanalysis_result(result["images"], result["preset"],
                                      result.get("intent", "preset"))
        self._report_failed_frames()
        if rej:
            cur = self._failed_frames_text()
            note = self._base_override_rejected_text(rej)
            self._set_info_text(note + ("\n\n" + cur if cur else ""))
        # the film base changed again while this run was busy -> catch up
        if self._base_reanalysis_pending:
            self._base_reanalysis_pending = False
            self.after_idle(self._reanalyze_for_base)

    def _after_reanalysis(self, applied_label):
        """Swap-in done: every frame's params/border/vignette changed, so all
        stem-keyed caches are stale. Drop them, re-render the thumbnails, and
        reload the current frame through the normal path."""
        self._neg_cache_key = None
        self._neg_cache = None
        self._amask_cache_stem = None
        self._amask_cache = None
        self._refresh_thumbnails()
        self._load_image_by_idx(self.current_idx)
        self.canvas.focus_set()    # keep keyboard shortcuts alive post-switch

    def _refresh_thumbnails(self):
        """Re-render the thumbnail strip from the current img_dicts (the labels
        already exist; just re-run the background loader against self.images),
        and re-caption it (the film-base ★, the orientation model's ⟳? flags)."""
        self.refresh_thumb_captions()
        self.load_thumbnails_batched()

    def build_item_panel_footer(self, parent):
        """Two color wheels (shadows -> wb_low, highlights -> wb_high) below
        the item table's draggable sash. Each sets the abstract wb directly
        with live preview; the marker starts at the frame's auto-found wb and
        dragging stores a wb_override."""
        wrap = QtWidgets.QWidget()
        wl = QtWidgets.QVBoxLayout(wrap)
        wl.setContentsMargins(6, 2, 6, 4)
        wl.setSpacing(1)
        # Ignored policy: the wheels' fixed sizes must not pin the pane's minimum
        # height (the splitter could then never shrink it); _resize_wheels fits
        # them to whatever space the pane gets.
        wrap.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        parent.layout().addWidget(wrap, 1)
        self._wheel_wrap = wrap
        # a black & white roll has no colour controls: its wb is set from each
        # frame's own neutral axis (auto_negadoctor "Black & white film")
        self._bw_footer_note = label(
            "Black & white roll — no colour controls: each frame is neutralized "
            "from its own pixels.", fg="#a0a0a0", font=("", 8), wrap=True)
        self._bw_footer_note.setVisible(False)
        parent.layout().addWidget(self._bw_footer_note)
        wl.addWidget(label("Shadows / Highlights wheels  "
                           "(drag = set · Ctrl-drag = fine · ● gold = auto wb · "
                           "R/G/B sliders = exact darktable wb values)",
                           fg="#c0c0c0", font=("", 8, "bold"), wrap=True))
        self.wheels = {}
        self.wheel_readouts = {}
        self.wb_sliders = {}
        for name in WB_NAMES:
            kind = WB_NAME_KIND[name]
            wl.addWidget(label(WB_NAME_LABEL[name], fg="#cccccc", font=("", 8)))
            wheel = ColorWheel(wrap, kind,
                               on_change=lambda wb, n=name: self._on_wheel_change(n, wb),
                               size=180)
            wl.addWidget(wheel.canvas, 0, Qt.AlignHCenter)
            self.wheels[name] = wheel
            ro = label("", fg="#9fd0ff", font=("Courier", 8))
            wl.addWidget(ro)
            self.wheel_readouts[name] = ro
            self._build_wb_sliders(wrap, name)
        wl.addStretch(1)
        # grow the wheels to fill the pane (wider panel / taller pane = finer
        # manual precision), bounded so both wheels stay fully visible
        watch_resize(parent, self._resize_wheels)

    def _build_wb_sliders(self, parent, name):
        """Three per-channel sliders (R/G/B over WB_RANGE) under a wheel. They
        give the full 3-DOF darktable wb (overall magnitude included) that the
        wheel's 2-DOF chroma drag can't express; moving one updates the
        override, the wheel marker (chroma direction) and the live render."""
        grp = QtWidgets.QWidget()
        gl = QtWidgets.QVBoxLayout(grp)
        gl.setContentsMargins(0, 0, 0, 2)
        gl.setSpacing(0)
        sliders = []
        for ch in range(3):
            row = QtWidgets.QWidget()
            rl = QtWidgets.QHBoxLayout(row)
            rl.setContentsMargins(0, 0, 0, 0)
            rl.setSpacing(3)
            rl.addWidget(label(WB_CH_LABELS[ch], fg=WB_CH_COLORS[ch],
                               font=("Courier", 8, "bold")))
            # no value text (the readout label shows the full live r,g,b triple)
            # keeps the six sliders compact so the wheels stay large
            s = FloatSlider(nm.WB_RANGE[0], nm.WB_RANGE[1], 0.001,
                            command=lambda v, n=name, c=ch: self._on_wb_slider(n, c, v))
            s.setFixedHeight(14)
            rl.addWidget(s, 1)
            gl.addWidget(row)
            sliders.append(s)
        parent.layout().addWidget(grp)
        self.wb_sliders[name] = sliders

    def _resize_wheels(self, event):
        """Grow the two wheels to fill the footer pane, but always leave room
        for the chrome (title + per-wheel name/readout/slider rows) so the last
        slider can't be pushed off the bottom. The chrome height is MEASURED
        live (not a hardcoded guess)."""
        if getattr(self, "_resizing_wheels", False):
            return                             # guard against re-entry below
        wheels = getattr(self, "wheels", None)
        if not wheels:
            return
        self._resizing_wheels = True
        try:
            wlist = list(wheels.values())
            chrome = self._footer_chrome_h()
            per_h = (event.height - chrome) / 2.0
            size = int(min(event.width - 14, per_h))
            size = max(ColorWheel.MIN_SIZE, size)
            size -= size % 2                   # even sizes: less resize churn
            for wheel in wlist:
                wheel.resize(size)
        finally:
            self._resizing_wheels = False

    def _footer_chrome_h(self):
        """Height of the footer chrome (title + per-wheel name/readout/slider
        rows + spacing) — everything EXCEPT the two wheel canvases."""
        wheel_canvases = {w.canvas for w in self.wheels.values()}
        lay = self._wheel_wrap.layout()
        total = 0
        for i in range(lay.count()):
            w = lay.itemAt(i).widget()
            if w is None or w in wheel_canvases:
                continue
            total += w.sizeHint().height() + lay.spacing()
        m = lay.contentsMargins()
        # small margin for spacing around the wheels themselves
        return total + m.top() + m.bottom() + 2 * lay.spacing() + 12

    # --- inline print-param slider (expands the clicked item-table row) -------
    #
    # A single slider EXPANDS the selected print-param row in the item table
    # (ItemTable.open_row_gap: the rows below move down, none are covered); a
    # click anywhere on its groove jumps there (FloatSlider). Clicking a print
    # row (or pressing 4/5/6/7) shows it;
    # selecting anything else (or another frame) hides it. The slider edits in
    # darktable's display units (percent / plain gamma / EV). FINE/COARSE: drag
    # the handle = coarse (the wide range over a short track), scroll the slider
    # = fine step, Shift+scroll = coarse step (the PRINT_STEP fine/big pair).
    # Scrolling over the selected row itself (the param name) steps it too.

    PRINT_SLIDER_RENDER_DELAY_MS = 80
    PRINT_SLIDER_SETTLE_DELAY_MS = 200

    def _ensure_inline_slider(self):
        if getattr(self, "_inline_slider_frame", None) is not None:
            return
        f = QtWidgets.QFrame(self.item_tree.viewport())
        f.setStyleSheet("QFrame#inlineSlider { background-color: #2d2d2d;"
                        " border: 1px solid #7aa7d0; }")
        f.setObjectName("inlineSlider")
        fl = QtWidgets.QVBoxLayout(f)
        fl.setContentsMargins(3, 1, 3, 3)
        fl.setSpacing(0)
        top = QtWidgets.QWidget()
        tl = QtWidgets.QHBoxLayout(top)
        tl.setContentsMargins(4, 0, 4, 0)
        self._inline_slider_label = label("", fg="#cfe3f5", font=("", 8))
        tl.addWidget(self._inline_slider_label)
        tl.addStretch(1)
        self._inline_slider_value = label("", fg="#9fd0ff", font=("Courier", 8, "bold"))
        tl.addWidget(self._inline_slider_value)
        # same as key C: drop this param's correction (back to the auto value)
        rb = QtWidgets.QPushButton("reset")
        rb.setFocusPolicy(Qt.NoFocus)
        rb.setToolTip("Reset correction (C) — back to the auto value")
        rb.setStyleSheet(
            "QPushButton { background-color: #3c3c3c; color: #cfe3f5;"
            " border: 1px solid #5a5a5a; padding: 0px 6px; font-size: 8pt; }"
            "QPushButton:hover { background-color: #4a5f78; }"
            "QPushButton:disabled { color: #6a6a6a; border-color: #444444; }")
        rb.clicked.connect(self._clear_correction)
        tl.addSpacing(6)
        tl.addWidget(rb)
        self._inline_slider_reset = rb
        fl.addWidget(top)
        sc = FloatSlider(0.0, 1.0, 0.01, command=self._on_inline_slider,
                         on_wheel=self._on_inline_slider_wheel)
        sc.setFixedHeight(16)
        fl.addWidget(sc)
        f.hide()
        self._inline_slider = sc
        self._inline_slider_frame = f
        self._inline_slider_name = None
        self._inline_slider_sync = False
        # FloatSlider.set() never echoes into the callback (unlike tk.Scale's
        # async -command); kept for the defensive equality guard below.
        self._inline_slider_synced = None

    def _effective_print_value(self, name):
        img_dict = self.images[self.current_idx]
        ann = self.annotations[img_dict["stem"]]
        return ann["print_overrides"].get(name, (img_dict.get("params") or {}).get(name))

    def _show_inline_slider(self, name):
        """Expand the selected print-param row with the slider (the rows below
        move down — nothing is covered), configured for `name` and positioned
        at this frame's effective value."""
        self._ensure_inline_slider()
        iid = self.selected_row_iid()
        if not iid or not self.item_tree.exists(iid):
            self._hide_inline_slider()
            return
        val = self._effective_print_value(name)
        if val is None:
            self._hide_inline_slider()
            return
        lo, hi = self._print_display_range(name)
        newly_opened = name != self._inline_slider_name
        self._inline_slider_name = name
        self._inline_slider_sync = True
        try:
            self._inline_slider.configure_range(lo, hi, PRINT_SLIDER_RES[name])
            self._inline_slider.set(self._print_to_display(name, float(val)))
            # remember the quantized value the async -command echo will carry
            self._inline_slider_synced = round(float(self._inline_slider.get()), 9)
        finally:
            self._inline_slider_sync = False
        widget_config(self._inline_slider_label, text=PRINT_LABEL[name])
        widget_config(self._inline_slider_value, text=self._fmt_print(name, val))
        self._update_inline_reset(name)
        # scroll it into view only when it opens on a new param — a settle
        # rebuild of the same row must not yank the table around mid-edit
        self.item_tree.open_row_gap(iid, self._inline_slider_frame,
                                    ensure_visible=newly_opened)

    def _update_inline_reset(self, name):
        """Enable the slider's reset button only while `name` is corrected."""
        rb = getattr(self, "_inline_slider_reset", None)
        if rb is None or not self.images:
            return
        stem = self.images[self.current_idx]["stem"]
        rb.setEnabled(name in self.annotations[stem]["print_overrides"])

    def _hide_inline_slider(self):
        if getattr(self, "_inline_slider_frame", None) is not None:
            self._inline_slider_name = None
            self.item_tree.close_row_gap()
            self._inline_slider_frame.hide()

    def _reposition_inline_slider(self):
        """Show the slider under the selected print row, else hide it."""
        if getattr(self, "selected_patch", None) in PRINT_PARAMS:
            self._show_inline_slider(self.selected_patch)
        else:
            self._hide_inline_slider()

    def _apply_print_value(self, name, val):
        """Store a print override = clamped `val`, update the readout, and live-
        render (debounced). Shared by the slider drag and the fine/coarse wheel."""
        val = nm.clamp(float(val), self._print_range(name))
        stem = self.images[self.current_idx]["stem"]
        self.annotations[stem]["print_overrides"][name] = val
        self.selected_patch = name
        if getattr(self, "_inline_slider_value", None) is not None:
            widget_config(self._inline_slider_value, text=self._fmt_print(name, val))
            self._update_inline_reset(name)
        if name == "offset":
            # sign(offset) drives the shadows-wheel orientation — re-sync so the
            # wheel adapts when the slider crosses zero.
            self._sync_wheels()
        self._schedule_live_render(delay_ms=self.PRINT_SLIDER_RENDER_DELAY_MS)
        self._schedule_print_settle()
        return val

    def _on_inline_slider(self, v):
        """Slider drag callback (coarse): override = the slider's display value
        mapped back to the param. Ignored during a programmatic Scale.set."""
        if getattr(self, "_inline_slider_sync", False):
            return
        name = self._inline_slider_name
        if not name:
            return
        # Ignore the async echo of a programmatic .set() (see _inline_slider_synced):
        # it carries exactly the value we pushed, so it isn't a user drag.
        if round(float(v), 9) == getattr(self, "_inline_slider_synced", None):
            return
        self._apply_print_value(name, self._print_from_display(name, float(v)))

    def _on_inline_slider_wheel(self, event):
        """Scroll on the slider = fine step; Shift+scroll = coarse step."""
        name = getattr(self, "_inline_slider_name", None)
        if not name:
            return "break"
        big = bool(event.shift)                           # Shift -> coarse
        up = event.delta > 0
        step = PRINT_STEP[name][1 if big else 0]
        cur = self._effective_print_value(name)
        if cur is None:
            return "break"
        new = self._apply_print_value(name, float(cur) + (step if up else -step))
        self._inline_slider_sync = True
        try:
            self._inline_slider.set(self._print_to_display(name, new))
            self._inline_slider_synced = round(float(self._inline_slider.get()), 9)
        finally:
            self._inline_slider_sync = False
        return "break"

    def _on_item_row_wheel(self, iid, event):
        """ItemTable.on_row_wheel: a wheel over the selected print-param row (its
        name/value cells) steps it like the slider. Other rows scroll."""
        name = getattr(self, "_inline_slider_name", None)
        if not name or iid != f"print_{name}" or iid != self.selected_row_iid():
            return False
        self._on_inline_slider_wheel(event)
        return True

    def _schedule_print_settle(self):
        if self._print_settle_job is not None:
            try:
                self.after_cancel(self._print_settle_job)
            except Exception:
                pass
        self._print_settle_job = self.after(
            self.PRINT_SLIDER_SETTLE_DELAY_MS, self._print_settle)

    def _print_settle(self):
        """Heavy bookkeeping once a print-slider drag has come to rest."""
        self._print_settle_job = None
        stem = self.images[self.current_idx]["stem"]
        self._auto_save(stem)
        self._update_count_label()
        self._populate_items_list()        # also repositions the inline slider
        self._update_info_from_selection()

    def on_item_rows_rebuilt(self):
        # rows were deleted/reinserted; realign the slider only if one is already
        # shown (don't newly show/hide here — this runs inside the scroll/edit
        # handlers, and touching the tree mid-handler re-enters its events). The
        # base then restores the table's scroll position (same frame).
        if getattr(self, "_inline_slider_name", None) in PRINT_PARAMS:
            self._reposition_inline_slider()

    def item_tree_extra_height(self):
        # room for the inline print-param slider row (an expanded row, see
        # open_row_gap) is reserved whether it is open or not: expanding a row
        # then never needs a scrollbar, and the wheels below don't resize each
        # time a print row is selected
        self._ensure_inline_slider()
        return (super().item_tree_extra_height()
                + self._inline_slider_frame.sizeHint().height())

    def item_footer_height(self):
        """A black & white roll hides the colour wheels: the footer only holds
        its one note, so the item table gets the rest of the panel."""
        note = getattr(self, "_bw_footer_note", None)
        host = getattr(self, "item_footer_host", None)
        if note is None or host is None or note.isHidden():
            return None
        lay = host.layout()
        m = lay.contentsMargins()
        w = max(host.width() - m.left() - m.right(), 80)
        h = note.heightForWidth(w)
        if h <= 0:
            h = note.sizeHint().height()
        return h + m.top() + m.bottom() + 2 * lay.spacing() + 6

    def bind_feature_keys(self):
        for key, patch in PATCH_KEYS.items():
            self.bind_key(f"<Key-{key}>",
                          lambda e, patch=patch: self._select_patch(patch))
        for key, name in PRINT_KEYS.items():
            self.bind_key(f"<Key-{key}>",
                          lambda e, name=name: self._select_patch(name))
        self.bind_key(f"<Key-{CROP_KEY}>",
                      lambda e: self._select_patch(CROP_NAME))
        self.bind_key("<c>", lambda e: self._clear_correction())
        self.bind_key("<C>", lambda e: self._clear_correction())
        self.bind_key("<v>", lambda e: self._toggle_view())
        self.bind_key("<V>", lambda e: self._toggle_view())
        self.bind_key("<x>", lambda e: self._toggle_compare())
        self.bind_key("<X>", lambda e: self._toggle_compare())
        # snapshot the current look (S), restore it (Z), compare with it (D)
        self.bind_key("<s>", lambda e: self._take_snapshot())
        self.bind_key("<S>", lambda e: self._take_snapshot())
        self.bind_key("<z>", lambda e: self._restore_snapshot())
        self.bind_key("<Z>", lambda e: self._restore_snapshot())
        self.bind_key("<d>", lambda e: self._toggle_snapshot_compare())
        self.bind_key("<D>", lambda e: self._toggle_snapshot_compare())
        self.bind_key("<n>", lambda e: self._toggle_vignette())
        self.bind_key("<N>", lambda e: self._toggle_vignette())
        self.bind_key("<k>", lambda e: self._toggle_banding())
        self.bind_key("<K>", lambda e: self._toggle_banding())
        self.bind_key("<r>", lambda e: self._toggle_review_source())
        self.bind_key("<R>", lambda e: self._toggle_review_source())
        self.bind_key("<m>", lambda e: self._cycle_mask_view())
        self.bind_key("<M>", lambda e: self._cycle_mask_view())
        self.bind_key("<t>", lambda e: self._toggle_histogram())
        self.bind_key("<T>", lambda e: self._toggle_histogram())
        self.bind_key("<l>", lambda e: self._toggle_clipping())
        self.bind_key("<L>", lambda e: self._toggle_clipping())
        # G: back to the film-base frame (B is the base class's previous image)
        self.bind_key("<g>", lambda e: self._go_to_film_base())
        self.bind_key("<G>", lambda e: self._go_to_film_base())
        # O: the next frame whose suggested orientation the model is unsure of
        self.bind_key("<o>", lambda e: self._next_orientation_to_check())
        self.bind_key("<O>", lambda e: self._next_orientation_to_check())
        # P (display colour management) is bound by the base class.
        # ] brighter / [ darker: black + exposure in unison (see _brighten)
        self.bind_key("<bracketright>", lambda e: self._brighten(False))
        self.bind_key("<bracketleft>", lambda e: self._brighten(True))
        # darktable's own rotate shortcuts
        self.bind_key("<Control-bracketright>", lambda e: self._turn_frame(1))
        self.bind_key("<Control-bracketleft>", lambda e: self._turn_frame(-1))
        # Ctrl+C / Ctrl+V: copy the frame's params, paste onto another frame.
        # These modifier combos beat the plain <c> (clear) binding in Tk's
        # most-specific-wins dispatch, so Ctrl+C never also clears a correction.
        self.bind_key("<Control-c>", lambda e: self._copy_params())
        self.bind_key("<Control-C>", lambda e: self._copy_params())
        self.bind_key("<Control-v>", lambda e: self._paste_params())
        self.bind_key("<Control-V>", lambda e: self._paste_params())
        # The pipette hover readout (<Motion>/<Leave>) is bound by the base class.

    def image_status_text(self, img_dict):
        """Compact glanceable summary for the left panel. The full per-frame
        detail lives in the bottom 'Selected' panel (default_info_text) when
        nothing is selected, so this stays short."""
        p = img_dict.get("params") or {}
        exif = img_dict.get("exif") or {}
        fb = img_dict.get("film_base") or {}
        lines = [f"{img_dict['width']}×{img_dict['height']} px"]
        if exif.get("exposure_s"):
            lines.append(f"{exif['exposure_s']:.4g}s f/{exif.get('aperture') or 0:.3g} "
                         f"ISO{exif.get('iso') or 0:.0f}")
        if p:
            lines.append(f"Dmax{p['D_max']:.2f} blk{self._fmt_print('black', p.get('black'))} "
                         f"exp{self._fmt_print('exposure', p.get('exposure'))} "
                         f"g{self._fmt_print('gamma', p.get('gamma'))}")
        flags = []
        if self.global_base_override:
            flags.append("base*" if self.global_base_source == img_dict["stem"]
                         else "base→ovr")
        elif fb.get("is_global_winner"):
            flags.append("★base")
        flags.append("vig" if img_dict.get("vignette") else "no-vig")
        if flags:
            lines.append(" ".join(flags))
        return "\n".join(lines)

    def default_info_text(self):
        hint = ("Nothing selected — click the film-base patch or press 1, "
                "4/5/6/7 (black/gamma/gloss/exposure), 8 (crop).")
        imgs = getattr(self, "images", None)
        if not imgs:
            return hint
        img_dict = imgs[self.current_idx]
        p = img_dict.get("params") or {}
        exif = img_dict.get("exif") or {}
        fb = img_dict.get("film_base") or {}
        d = [f"Frame {img_dict['stem']}   {img_dict['width']}×{img_dict['height']} px"]
        if exif.get("exposure_s"):
            d.append(f"exif: {exif['exposure_s']:.4g}s f/{exif.get('aperture') or 0:.3g} "
                     f"ISO{exif.get('iso') or 0:.0f}   factor "
                     f"{exif.get('exposure_factor') or 0:.4g}")
        if self.global_base_override:
            src = self.global_base_override["source_stem"]
            d.append(f"global base OVERRIDE ← {src}"
                     + ("  (this frame)" if src == img_dict["stem"] else "")
                     + ("  — preview only, re-analysis pending"
                        if self._base_preview_active() else "  — roll re-analyzed"))
        elif fb.get("is_global_winner"):
            d.append("★ GLOBAL film-base winner (auto)")
        elif fb.get("global_winner_stem"):
            d.append(f"auto global base from {fb['global_winner_stem']}")
        nnb = fb.get("nn")
        if nnb and not self.global_base_override:
            # NN film base (specs/10): the roll's base colour is the model's
            ana = nnb.get("analytical") or {}
            if nnb.get("error") or nnb.get("skipped"):
                d.append(f"film base: analytical (NN {nnb.get('model', '?')} NOT "
                         f"used: {nnb.get('error') or nnb.get('skipped')})")
            else:
                d.append(f"film base: NN model {nnb.get('model', '?')}"
                         + (f"  (analytical was {ana.get('stem')}, "
                            f"{nnb.get('delta_vs_analytical_d', 0):.3f} D away)"
                            if ana else ""))
        if p:
            d.append(f"Dmax={p['D_max']:.2f}  "
                     f"black {self._fmt_print('black', p.get('black'))}  "
                     f"gamma {self._fmt_print('gamma', p.get('gamma'))}  "
                     f"gloss {self._fmt_print('soft_clip', p.get('soft_clip'))}  "
                     f"exp {self._fmt_print('exposure', p.get('exposure'))}")
        inv = img_dict.get("inversion_nn")
        if inv:
            # direct NN inversion (specs/09): the params above are the model's.
            # `params_analytical` / a skipped model only in sessions saved before
            # the analytical inversion was deleted (2026-12-05).
            pa = img_dict.get("params_analytical") or {}
            if inv.get("error") or inv.get("skipped"):
                d.append(f"inversion: analytical, older session (direct NN "
                         f"{inv.get('model', '?')} NOT used: "
                         f"{inv.get('error') or inv.get('skipped')})")
            else:
                d.append(f"inversion: direct NN model {inv.get('model', '?')}")
                if pa:
                    d.append(f"  analytical was: black "
                             f"{self._fmt_print('black', pa.get('black'))}  gamma "
                             f"{self._fmt_print('gamma', pa.get('gamma'))}  gloss "
                             f"{self._fmt_print('soft_clip', pa.get('soft_clip'))}"
                             f"  exp {self._fmt_print('exposure', pa.get('exposure'))}")
        v = img_dict.get("vignette")
        d.append(f"vignette: s={v['strength']:.2f} r={v['radius']:.2f} "
                 f"st={v['steepness']:.2f}" if v else "vignette: none")
        br = img_dict.get("banding_roll")
        if br is not None:
            # a film scanner's fixed stripes (specs/12): where the roll has them,
            # and this frame's measurement
            if not br.get("bands"):
                d.append("scanner banding: none found on this roll")
            else:
                d.append("scanner banding: " + ", ".join(
                    f"stripe at {b['fold']:.1%} of the long side (either end), in "
                    f"{b['support']}/{br.get('frames', '?')} frames"
                    for b in br["bands"])
                    + f"; fixed on {br.get('corrected', 0)} frame(s)")
            for b in img_dict.get("banding") or []:
                d.append(f"  this frame: centre {b['pos'] / b['n']:.2%} of the "
                         f"scan's {'width' if b['axis'] == 'x' else 'height'}, "
                         f"{abs(2.0 ** -float(b['ev']) - 1.0):.1%} at its peak "
                         f"(strength {b['amp']:.2f}× the roll's)")
            pr = br.get("pattern") or {}
            if br.get("bands") and pr:
                trms = pr.get("template_rms")
                d.append(f"faint bands: on {pr.get('corrected', 0)} frame(s)"
                         + (f", the roll's pattern {'/'.join(f'{v:.2f}' for v in trms)}% "
                            "RMS (R/G/B)" if trms else "")
                         + (f" — {pr['note']}" if pr.get("note") else ""))
                if pr.get("offsets"):
                    d.append("offset columns (an amount added to one sensor column): "
                             + ", ".join(f"{'RGB'[o['ch']]} at sensor {o['s']:+d} "
                                         f"({o['a'] * 100:+.2f}% of full scale)"
                                         for o in pr["offsets"]))
            pat = self._frame_pattern(img_dict)
            if pat is not None:
                mix = pat.get("mix") or []
                d.append(f"  this frame: {'/'.join(f'{v:.2f}' for v in pat['rms'])}% "
                         "RMS (R/G/B)"
                         + (f", mix near/roll {mix[1][0]:.2f}/{mix[1][1]:.2f} (G)"
                            if len(mix) > 1 else "")
                         + (f", {len(pat['offsets'])} offset column(s)"
                            if pat.get("offsets") else "")
                         + f"; your strength {self._pattern_strength(img_dict):.0%}")
            elif img_dict.get("banding"):
                why = (br.get("pattern") or {}).get("skipped", {}).get(img_dict["stem"])
                d.append("  faint bands: none on this frame" + (f" ({why})" if why else ""))
        t = img_dict.get("processing_time_s")
        if t is not None:
            d.append(f"processed in {t:.2f}s")
        if self.run_wall_time_s is not None:
            d.append(f"run total {self.run_wall_time_s:.1f}s")
        return hint + "\n\n" + "\n".join(d)

    # ------------------------------------------------------------------
    # Note hooks
    # ------------------------------------------------------------------

    def get_selected_note(self):
        if self.selected_patch is None:
            return None
        ann = self.annotations[self.images[self.current_idx]["stem"]]
        return ann["patch_notes"].get(self.selected_patch, "")

    def set_selected_note(self, text):
        if self.selected_patch is None:
            return
        ann = self.annotations[self.images[self.current_idx]["stem"]]
        if text:
            ann["patch_notes"][self.selected_patch] = text
        else:
            ann["patch_notes"].pop(self.selected_patch, None)

    def _update_count_label(self):
        # The correction counts live in the item-panel header ("Patches:");
        # refresh it live as corrections change (the old bottom-left count
        # label + button column was removed — everything is on the menu bar).
        if getattr(self, "item_list_header", None) is not None:
            widget_config(self.item_list_header, text=self.item_panel_header_text())

    # ------------------------------------------------------------------
    # View toggle (inverted preview <-> raw negative)
    # ------------------------------------------------------------------

    def _toggle_view(self):
        img_dict = self.images[self.current_idx]
        neg_path = img_dict.get("negative_path")
        if not self.view_negative and (not neg_path or not Path(neg_path).exists()):
            self._update_view_btn()      # snap the menu checkmark back (no-op)
            return
        self.view_negative = not self.view_negative
        if self.view_negative:
            # darktable float/16-bit TIFFs don't render via PIL directly;
            # show the linearized negative through the pipeline loader
            lin = self._neg_lin(img_dict)
            if lin is not None:
                # working-profile (linear Rec2020) -> display sRGB, same
                # colorout the inverted preview uses, so the negative view is
                # color-faithful to darktable too.
                arr = (nm.working_to_srgb(lin) * 255.0 + 0.5).astype(np.uint8)
                self._set_display_image(Image.fromarray(arr))
            else:
                self._set_display_image(Image.open(neg_path))
        else:
            self._live_rendered = False
            try:
                self._set_display_image(self._load_display_pil(img_dict))
            except Exception:
                pass
            self._schedule_live_render(delay_ms=10)
        self._update_view_btn()

    def _update_view_btn(self):
        # CURRENT state: which image is on screen now (not the target).
        label = "Negative" if self.view_negative else "Inverted"
        widget_config(self.view_btn, text=label,
                             fg="#ffff88" if self.view_negative else "white")
        self._set_menu_var("_mv_negative", self.view_negative)

    def _has_corrections(self):
        img_dict = self.images[self.current_idx]
        ann = self.annotations[img_dict["stem"]]
        # a global film base the analysis already ran with is part of the
        # baseline, not a correction; only a pending (preview) one counts
        return bool(ann["patch_corrections"] or ann["print_overrides"]
                    or ann["wb_overrides"] or ann.get("crop_correction")
                    or self._global_base_dmin(img_dict) is not None)

    # ------------------------------------------------------------------
    # Roll-wide film-base override (take the global base from one frame)
    # ------------------------------------------------------------------

    def _frame_factor(self, img_dict):
        """This frame's DSLR exposure factor (shutter·ISO/aperture²) from the
        session EXIF, or None when it is missing/degenerate."""
        try:
            f = float((img_dict.get("exif") or {}).get("exposure_factor"))
        except (TypeError, ValueError):
            return None
        return f if f > 0 else None

    def _effective_film_base_rgb(self, img_dict):
        """Negative-linear RGB of this frame's film base: the user's corrected
        rect if present, else the detected local candidate."""
        ann = self.annotations[img_dict["stem"]]
        corr = ann["patch_corrections"].get("film_base")
        if corr:
            rgb = self._neg_rgb_at(img_dict, corr)
            if rgb:
                return rgb
        local = (img_dict.get("film_base") or {}).get("local")
        if local and local.get("rgb_linear"):
            return list(local["rgb_linear"])
        det = self._detected_rect(img_dict, "film_base")   # the NN base's rect
        return self._neg_rgb_at(img_dict, det) if det else None

    @staticmethod
    def _same_rgb(a, b, rel=1e-6):
        """Two colour triples equal within a relative tolerance (JSON round
        trips are exact; this only absorbs float noise)."""
        if not a or not b or len(a) != len(b):
            return False
        return all(abs(float(x) - float(y)) <= rel * max(abs(float(x)), abs(float(y)), 1e-12)
                   for x, y in zip(a, b))

    @classmethod
    def _same_base(cls, a, b):
        """Two film-base overrides ({winner_rgb, winner_factor}) are the same
        base (None == None: both mean the auto winner)."""
        if not a or not b:
            return not a and not b
        fa, fb = float(a["winner_factor"]), float(b["winner_factor"])
        return (cls._same_rgb(a["winner_rgb"], b["winner_rgb"])
                and abs(fa - fb) <= 1e-6 * max(fa, fb))

    @staticmethod
    def _images_base(images):
        """The film-base override a list of img_dicts was ANALYZED with (None =
        the auto winner, incl. sessions predating the override re-analysis)."""
        for d in images or []:
            return (d.get("film_base") or {}).get("base_override")
        return None

    def _override_for_analysis(self):
        """The active override as process_roll's `base_override` (adds the
        source frame's effective film-base rect for the GLOBAL marker), or None."""
        ovr = self.global_base_override
        if not ovr:
            return None
        out = {"source_stem": ovr["source_stem"],
               "winner_rgb": list(ovr["winner_rgb"]),
               "winner_factor": float(ovr["winner_factor"])}
        src = next((d for d in self.images if d["stem"] == ovr["source_stem"]), None)
        rect = self._effective_rect(src, "film_base") if src else None
        if rect:
            out["rect"] = [int(v) for v in rect]
        return out

    def _global_base_dmin(self, img_dict):
        """PREVIEW Dmin for this frame while its analysis is stale w.r.t. the
        active film-base choice, else None.

        The img_dict's params were analyzed against `film_base.base_override`
        (None = the auto winner). If that IS the active choice the params already
        carry it — nothing to swap. Otherwise transfer the target base (the active
        override, or — when it was cleared — the auto winner the forced analysis
        recorded) onto this frame via the exposure-factor ratio, as a quick
        preview until the re-analysis lands."""
        fb = img_dict.get("film_base") or {}
        baked = fb.get("base_override")
        target = self.global_base_override
        if self._same_base(baked, target):
            return None
        if target is None:              # override cleared; analysis was forced
            auto = fb.get("auto_base") or {}
            if not auto.get("winner_rgb") or not auto.get("winner_factor"):
                return None
            target = auto
        factor = self._frame_factor(img_dict)
        if not factor:
            return None
        import auto_negadoctor as anp
        return anp.dmin_for_frame(target["winner_rgb"], target["winner_factor"], factor)

    def _base_preview_active(self):
        """True while the working analysis does not match the active film-base
        choice (the render shows the Dmin-swap preview; a re-analysis is due)."""
        imgs = getattr(self, "images", None)
        if not imgs or not hasattr(self, "global_base_override"):
            return False
        return not self._same_base(self._images_base(imgs), self.global_base_override)

    def _analysis_cache_key(self, label, base_override):
        """_preset_cache key: the plain label for the auto film base (the
        historical key), (label, source, rgb, factor) for a forced one."""
        if not base_override:
            return label
        return (label, base_override.get("source_stem"),
                tuple(round(float(v), 9) for v in base_override["winner_rgb"]),
                round(float(base_override["winner_factor"]), 9))

    def _lookup_analysis(self, label, base_override):
        """A deep copy of an already-computed analysis for (label, film base),
        or None: the pristine export for "(as exported)" when its base matches,
        else the per-(preset, base) cache."""
        if (label == self._PRESET_AS_EXPORTED
                and self._same_base(self._images_base(self._orig_images), base_override)):
            return copy.deepcopy(self._orig_images)
        hit = self._preset_cache.get(self._analysis_cache_key(label, base_override))
        return copy.deepcopy(hit) if hit is not None else None

    def _reanalyze_for_base(self, explicit=False):
        """Bring the working analysis in line with the active film-base choice:
        serve it from the cache when this (preset, base) was analyzed before,
        else re-run the WHOLE roll against it (process_roll base_override) on
        the background worker. Called after Set / Clear global film base, and
        from Adjust → "Re-analyze roll with current film base"."""
        if not getattr(self, "images", None):
            return
        if not self._base_preview_active():
            if explicit:
                self._set_info_text("The roll is already analyzed with the current "
                                    "film base — nothing to re-analyze.")
            return
        if getattr(self, "review_mode", False):
            self._set_info_text("Film-base re-analysis is not available in a "
                                "calibration review session — showing the Dmin "
                                "preview only.")
            return
        if getattr(self, "_reanalyzing", False) or getattr(self, "_analyzing", False):
            self._base_reanalysis_pending = True     # picked up when that finishes
            return
        if not self._source_image_paths():
            self._set_info_text("Can't re-analyze: the source negatives of this "
                                "session were not found — showing the Dmin preview "
                                "only (wb/black/exposure still reflect the old base).")
            return
        label = self._current_preset_label
        ovr = self._override_for_analysis()
        hit = self._lookup_analysis(label, ovr)
        if hit is not None:
            self._apply_reanalysis_result(hit, label, intent="base")
            return
        self._start_reanalysis(label, base_override=ovr, intent="base",
                               message="Re-analyzing roll with the "
                                       + ("chosen" if ovr else "auto") + " film base…")

    def _after_global_base_change(self, reanalyze=True):
        """Refresh after the roll-wide film-base choice changed: show the quick
        Dmin preview at once, then re-analyze the roll against the new base."""
        self._update_count_label()
        self._populate_items_list()
        self._redraw_markers()
        self._schedule_live_render(delay_ms=10)
        if reanalyze:
            self._reanalyze_for_base()

    def _set_global_base_from_current(self, reanalyze=True):
        """Adopt the CURRENT frame's film base as the roll-wide global base:
        every frame's Dmin is transferred from it (exposure-factor scaled), the
        same transfer dmin_for_frame does for the NN film base — then
        the whole roll is re-analyzed against it (`reanalyze`=False: preview
        only, for tests)."""
        img_dict = self.images[self.current_idx]
        stem = img_dict["stem"]
        rgb = self._effective_film_base_rgb(img_dict)
        factor = self._frame_factor(img_dict)
        if not rgb:
            self._set_info_text("No film base on this frame to use as the global "
                                "base (place/correct the film-base patch first).")
            return
        if not factor:
            self._set_info_text("This frame has no exposure factor (EXIF "
                                "missing), so its film base can't be transferred "
                                "across the roll.")
            return
        snap = {"winner_rgb": [float(v) for v in rgb], "winner_factor": float(factor)}
        for s, a in self.annotations.items():
            if s != stem and a.get("global_base"):
                a["global_base"] = None
                self._auto_save(s)
        self._drop_unshown_global_bases(keep=stem)
        self.annotations[stem]["global_base"] = snap
        self.global_base_source = stem
        self.global_base_override = dict(snap, source_stem=stem)
        self._auto_save(stem)
        self._set_info_text(
            f"Global film base set from {stem}  (D min {self._fmt_dmin_pct(rgb)}, "
            f"factor {factor:.4g}).\n"
            "Every frame's Dmin is transferred from this frame and the whole roll "
            "is re-analyzed against it (crop, wb, black/exposure, print tune). "
            "Adjust → Clear global film-base override reverts to the auto winner.")
        self._after_global_base_change(reanalyze)

    def _clear_global_base_override(self, reanalyze=True):
        if not (self.global_base_source or self.global_base_override):
            self._set_info_text("No global film-base override is set.")
            return
        for s, a in self.annotations.items():
            if a.get("global_base"):
                a["global_base"] = None
                self._auto_save(s)
        self._drop_unshown_global_bases()
        self.global_base_source = None
        self.global_base_override = None
        self._set_info_text("Global film-base override cleared — the roll reverts "
                            "to the auto-detected film-base winner.")
        self._after_global_base_change(reanalyze)

    # ------------------------------------------------------------------
    # Params clipboard (copy the look of one frame, paste onto another)
    # ------------------------------------------------------------------

    def _copy_params(self):
        """Capture the current frame's EFFECTIVE tunable params — the print page
        (PRINT_PARAMS) and the two wb wheels — into the session clipboard. For
        each param the source frame's ANNOTATED (corrected) value is taken when
        present, else the algorithm's auto value (so an annotated frame copies its
        hand-tuned look, not the auto one). The film base/Dmin and crop are
        deliberately NOT copied: Dmin is exposure-compensated per frame (use the
        global film-base override for that) and the crop is frame geometry."""
        img_dict = self.images[self.current_idx]
        prints, wb = {}, {}
        for name in PRINT_PARAMS:
            val = self._effective_print_value(name)
            if val is not None:
                prints[name] = float(val)
        for name in WB_NAMES:
            eff = self._effective_wb(img_dict, name)
            if eff:
                wb[WB_NAME_OVR[name]] = [float(v) for v in eff]
        if not prints and not wb:
            self._set_info_text("Nothing to copy — this frame has no params yet.")
            return
        self.params_clipboard = {"source_stem": img_dict["stem"],
                                 "print": prints, "wb": wb}
        self._set_info_text(
            f"Copied the look of {img_dict['stem']}: "
            f"{len(prints)} print + {len(wb)} wb params. NOT copied: crop, "
            "film base. Go to another frame and paste (Ctrl+V / Adjust → "
            "Paste look) — it keeps its own crop.")

    def _paste_params(self):
        """Apply the clipboard's params onto the current frame as print/wb
        overrides (the same annotation slots the sliders/wheels write), so they
        flow into the live re-render and applied_results. C clears a selected one,
        X compares with the algorithm default."""
        clip = getattr(self, "params_clipboard", None)
        if not clip:
            self._set_info_text("Nothing copied yet — select a frame and use "
                                "Copy look (Ctrl+C / Adjust menu) first.")
            return
        img_dict = self.images[self.current_idx]
        stem = img_dict["stem"]
        ann = self.annotations[stem]
        n_print = n_wb = 0
        for name, val in clip.get("print", {}).items():
            if name in PRINT_PARAMS:
                ann["print_overrides"][name] = nm.clamp(
                    float(val), self._print_range(name))
                n_print += 1
        for ovr_key, eff in clip.get("wb", {}).items():
            if ovr_key in WB_NAME_OVR.values() and eff and len(eff) == 3:
                ann["wb_overrides"][ovr_key] = [float(v) for v in eff]
                n_wb += 1
        if not n_print and not n_wb:
            self._set_info_text("Clipboard held no usable params.")
            return
        self._auto_save(stem)
        self._sync_wheels()
        self._update_count_label()
        self._populate_items_list()
        self._reposition_inline_slider()
        self._redraw_markers()
        self._schedule_live_render(delay_ms=10)
        src = clip.get("source_stem", "?")
        self._set_info_text(
            f"Pasted the look of {src} onto {stem}: {n_print} print + {n_wb} wb "
            "params. Crop and film base NOT touched — this frame keeps its "
            "own. C clears a selected param, X compares with the algorithm "
            "default.")

    def _confirm_reset_look(self, n):
        """Ask before resetting the look of many frames (a hook for the tests)."""
        ans = QtWidgets.QMessageBox.question(
            self.root, "Reset look on all frames",
            f"Remove your print-param and wheel edits on {n} frame(s)? Each "
            "then shows the preset's values.\n\nCrops, the film base and notes "
            "stay. Every reset frame is snapshotted first: Z on it brings its "
            "look back (this window only).")
        return ans == QtWidgets.QMessageBox.Yes

    def _reset_look(self, all_frames=False):
        """Adjust → Reset look: drop your print-param + both wheels' overrides —
        as C on each of them — on this frame or (after asking) on every frame,
        so the frame shows the preset's look. The crop, film-base edits and notes
        stay. Each reset frame is snapshotted first (its S slot), so Z brings
        its look back."""
        if not self.images:
            return
        imgs = list(self.images) if all_frames else [self.images[self.current_idx]]
        stems = [im["stem"] for im in imgs
                 if self.annotations[im["stem"]]["print_overrides"]
                 or self.annotations[im["stem"]]["wb_overrides"]]
        if not stems:
            self._set_info_text("No look edits to reset "
                                + ("on any frame." if all_frames else "on this frame."))
            return
        if all_frames and not self._confirm_reset_look(len(stems)):
            return
        by = {im["stem"]: im for im in self.images}
        if len(stems) > 1:
            before = self._shown_params_of([by[s] for s in stems],
                                           "Snapshotting your looks")
        else:
            img = by[stems[0]]
            before = {stems[0]: self._corrected_params(img) or img.get("params")}
        for s in stems:
            ann = self.annotations[s]
            self.snapshots[s] = {
                "fields": {k: copy.deepcopy(ann.get(k)) for k in SNAPSHOT_FIELDS},
                "params": copy.deepcopy(before.get(s))}
            ann["print_overrides"] = {}
            ann["wb_overrides"] = {}
        if len(stems) > 1:
            with self._shown_precomputed([by[s] for s in stems], "Saving"):
                for s in stems:
                    self._auto_save(s)
        else:
            self._auto_save(stems[0])
        cur = self.images[self.current_idx]["stem"]
        self.compare_snapshot = False
        self._showing_snapshot = False
        self._sync_wheels()
        self._update_snapshot_btn()
        self._update_count_label()
        self._populate_items_list()
        self._reposition_inline_slider()
        self._update_info_from_selection()
        self._redraw_markers()
        self._schedule_live_render(delay_ms=10)
        baked = getattr(self, "_corrected_thumbs", None) or set()
        for i, im in enumerate(self.images):      # the other frames' thumbnails
            if im["stem"] in stems and im["stem"] != cur:
                baked.discard(i)
                self._stream_thumb(i, im)
        where = (f"{len(stems)} frame(s)" if all_frames else cur)
        self._set_info_text(
            f"Reset the look of {where}: every print-param and wheel edit removed, "
            "so the preset's values show (X compares nothing now). Crop, film base "
            "and notes kept. Z on a frame brings its look back (its snapshot).")

    # ------------------------------------------------------------------
    # Color-wheel shadows/highlights
    # ------------------------------------------------------------------

    def _effective_wb(self, img_dict, name):
        """wb the wheel should show: saved override, else the auto-found
        params wb, else neutral."""
        ann = self.annotations[img_dict["stem"]]
        ovr = ann["wb_overrides"].get(WB_NAME_OVR[name])
        if ovr:
            return list(ovr)
        applied = (img_dict.get("params") or {}).get(WB_NAME_PARAM[name])
        return list(applied) if applied else [1.0, 1.0, 1.0]

    @staticmethod
    def _nn_inversion_of(img_dict):
        """The direct-NN record of a frame the model inverted (its model ref +
        the roll context, saved by the analysis since 2026-12-04), or None — a
        frame of an older session then keeps its params on a crop / film-base
        correction."""
        inv = img_dict.get("inversion_nn") or {}
        if (inv.get("model_ref") and inv.get("roll_ctx") is not None
                and not inv.get("skipped") and not inv.get("error")):
            return inv
        return None

    def _nn_repredict(self, img_dict, inv, out, dmin, crop_border):
        """The frame's direct-NN params for a corrected crop and/or Dmin (the
        model the analysis used, with the roll context it saved), or None."""
        lin = self._neg_lin(img_dict)
        if lin is None:
            return None
        import nn_direct as nd
        bw = self._is_bw(img_dict)
        border = (crop_border if crop_border is not None
                  else tuple(int(v) for v in img_dict["border"]))
        try:
            model = nd.get_model(inv["model_ref"])
            p, _info = model.predict_frame(
                np.asarray(lin, dtype=np.float32), border,
                [float(v) for v in dmin[:3]], np.asarray(inv["roll_ctx"], float),
                float(inv.get("exposure_ratio", 1.0)), bw=bw,
                film_stock=int(out.get("film_stock", 1)),
                bw_wb=(out["wb_low"], out["wb_high"]) if bw else None)
            self._repredict_failed.discard(img_dict["stem"])
            return p
        except Exception as e:
            self._repredict_failed.add(img_dict["stem"])
            self._warn_model_missing(inv.get("model_ref"), e)
            return None

    def _warn_model_missing(self, ref, err):
        """Say (once per model) that a frame's direct-NN model can't be loaded:
        a corrected crop / film base then shows the stored settings, NOT the
        picture you approved with that model."""
        if ref in self._missing_model_refs:
            return
        self._missing_model_refs.add(ref)
        if ref in self._gone_refs:
            # a ground-truth session: it moves onto darktable's active preset in
            # a moment, keeping the approved picture (_rebase_off_gone_models)
            print(f"Inversion model '{ref}' is gone: moving this ground-truth "
                  "session onto darktable's active preset.")
            return
        msg = (f"WARNING: this session's inversion model '{ref}' can't be loaded "
               f"({type(err).__name__}: {err}). Frames whose crop / film base you "
               "corrected re-run it on screen, so they now show the stored settings "
               "instead of the picture the session was made with. Their saved "
               "record of what was shown is kept. Pick a preset in the dropdown to "
               "move the session onto it.")
        print(msg)
        if threading.current_thread() is threading.main_thread():
            self.after_idle(self._set_info_text, msg)

    @staticmethod
    def _bw_level(analyzed, picked):
        """A black & white frame's Dmin moved to the LEVEL of `picked` (geometric
        mean) while keeping the analyzed per-channel neutralization (and a grey
        B&W-stock Dmin grey)."""
        a = np.log10(np.maximum(np.asarray(analyzed[:3], np.float64), nm.THR))
        b = np.log10(np.maximum(np.asarray(picked[:3], np.float64), nm.THR))
        return [float(v) for v in 10.0 ** (a + (b.mean() - a.mean()))]

    @staticmethod
    def _is_bw(img_dict):
        """A frame of a black & white roll (the analysis decided; session "bw")."""
        return bool((img_dict or {}).get("bw"))

    def _histogram_mono(self):
        """B&W frame: one luma curve + a luma pipette (debug_ui_base hook)."""
        if not self.images or not (0 <= self.current_idx < len(self.images)):
            return False
        return self._is_bw(self.images[self.current_idx])

    def _sync_wheels(self):
        """Position both wheel markers + readouts for the current frame (and
        hide the wheels on a black & white frame)."""
        if not getattr(self, "wheels", None):
            return
        img_dict = self.images[self.current_idx]
        bw = self._is_bw(img_dict)
        wrap = getattr(self, "_wheel_wrap", None)
        if wrap is not None and wrap.isHidden() != bw:   # isHidden: works pre-show
            wrap.setHidden(bw)
            self._bw_footer_note.setHidden(not bw)
            # B&W: the table takes the wheels' space (item_footer_height)
            self._refit_item_table()
        if bw:
            return
        params = img_dict.get("params") or {}
        # Use the EFFECTIVE offset (a print override wins): the user can edit
        # offset to either sign in the UI, and the wheel must track its sign.
        # (_apply_live_render re-orients from the offset it actually renders.)
        self._orient_shadows_wheel(self._effective_print_value("offset"))
        for name, wheel in self.wheels.items():
            wb = self._effective_wb(img_dict, name)
            wheel.set_wb(wb)
            wheel.set_auto(params.get(WB_NAME_PARAM[name]))   # fixed auto pin
            self._update_wheel_readout(name, wb)
            self._fill_wb_sliders(name, wb)

    def _orient_shadows_wheel(self, offset):
        """wb_low only acts via offset_c = wb_high*offset*wb_low, so a POSITIVE
        offset inverts the shadows wheel's image cast — flip the wheel mapping so
        dragging toward a hue still moves the shadows toward it. wb_high is
        unaffected (it also drives the main gain term), so highlights never flip.
        Called with the effective offset (_sync_wheels) AND with the offset the
        live render actually uses (_apply_live_render): a reset bias (C) or a
        crop / film-base edit that re-runs the NN moves the rendered offset
        without going through the offset controls, and a stale flag then turns
        the shadows the opposite way (user-reported 2026-12-07)."""
        for name, wheel in (getattr(self, "wheels", None) or {}).items():
            wheel.set_invert(WB_NAME_KIND[name] == "low"
                             and float(offset or 0.0) > 0.0)

    def _update_wheel_readout(self, name, wb=None):
        if not getattr(self, "wheel_readouts", None):
            return
        img_dict = self.images[self.current_idx]
        if wb is None:
            wb = self._effective_wb(img_dict, name)
        ann = self.annotations[img_dict["stem"]]
        tag = "OVR" if WB_NAME_OVR[name] in ann["wb_overrides"] else "auto"
        widget_config(self.wheel_readouts[name], 
            text=f"{tag} ({wb[0]:.4f}, {wb[1]:.4f}, {wb[2]:.4f})",
            fg="#9fff9f" if tag == "OVR" else "#9fd0ff")

    # --- per-channel wb sliders (exact 3-DOF darktable wb) ------------------

    def _fill_wb_sliders(self, name, wb):
        """Position a wheel's three R/G/B sliders to a wb. FloatSlider.set() does
        not fire the callback (no echo); _on_wb_slider's equality guard stays as
        a defensive check."""
        sliders = getattr(self, "wb_sliders", {}).get(name)
        if not sliders or not wb:
            return
        for ch, s in enumerate(sliders):
            s.set(round(float(wb[ch]), 3))

    def _sync_wb_sliders(self):
        if not getattr(self, "wb_sliders", None):
            return
        img_dict = self.images[self.current_idx]
        for name in self.wb_sliders:
            self._fill_wb_sliders(name, self._effective_wb(img_dict, name))

    def _on_wb_slider(self, name, ch, value):
        """One R/G/B slider moved: set that channel of wb_low/wb_high directly
        (full 3-DOF, clamped to darktable's [0.25, 2.0] range), move the wheel
        marker to the chroma direction and live-render. Heavy bookkeeping +
        slider re-sync are debounced via _wheel_settle."""
        img_dict = self.images[self.current_idx]
        cur = self._effective_wb(img_dict, name)
        # A callback that doesn't move the channel off its current effective wb
        # (rounded to the 0.001 slider step) is not a real edit — ignore it, so a
        # sync can never plant a spurious override = the displayed wb (the old
        # tk.Scale async-echo bug; FloatSlider no longer echoes, kept defensively).
        if round(float(value), 3) == round(float(cur[ch]), 3):
            return
        stem = img_dict["stem"]
        wb = [nm.clamp(float(v), nm.WB_RANGE) for v in cur]
        wb[ch] = nm.clamp(float(value), nm.WB_RANGE)
        self.annotations[stem]["wb_overrides"][WB_NAME_OVR[name]] = \
            [float(v) for v in wb]
        self.selected_patch = name
        self.wheels[name].set_wb(wb)            # marker -> chroma direction
        self._update_wheel_readout(name, wb)
        self._schedule_live_render(delay_ms=self.WHEEL_RENDER_DELAY_MS)
        self._schedule_wheel_settle()

    # Wheel-drag cadence: a debounced full-res render gives live feedback while
    # the marker moves; the heavy bookkeeping is debounced separately and only
    # runs once the drag comes to rest.
    WHEEL_RENDER_DELAY_MS = 90
    WHEEL_SETTLE_DELAY_MS = 220

    def _on_wheel_change(self, name, wb):
        img_dict = self.images[self.current_idx]
        stem = img_dict["stem"]
        self.annotations[stem]["wb_overrides"][WB_NAME_OVR[name]] = \
            [float(v) for v in wb]
        self.selected_patch = name
        # Per motion event do only the cheap work: the wheel readout the user is
        # watching + (debounced) the live render. The disk write, item table,
        # info panel and marker redraw are heavy and only need to run once the
        # drag SETTLES (running them every event made dragging stutter), so they
        # are debounced into _wheel_settle.
        self._update_wheel_readout(name, wb)
        self._schedule_live_render(delay_ms=self.WHEEL_RENDER_DELAY_MS)
        self._schedule_wheel_settle()

    def _schedule_wheel_settle(self):
        if self._wheel_settle_job is not None:
            try:
                self.after_cancel(self._wheel_settle_job)
            except Exception:
                pass
        self._wheel_settle_job = self.after(self.WHEEL_SETTLE_DELAY_MS,
                                                 self._wheel_settle)

    def _wheel_settle(self):
        """Heavy bookkeeping, run once a wheel drag has come to rest (debounced
        from _on_wheel_change). The image itself is rendered by the debounced
        live render."""
        self._wheel_settle_job = None
        stem = self.images[self.current_idx]["stem"]
        self._auto_save(stem)
        self._update_count_label()
        self._populate_items_list()
        self._update_info_from_selection()
        self._redraw_markers()
        self._sync_wb_sliders()

    # ------------------------------------------------------------------
    # Crop correction helpers
    # ------------------------------------------------------------------

    def _auto_content_rect(self, img_dict, border=None):
        """Content rect implied by the automatic border trim (or `border`)."""
        l, t, r, b = border or img_dict.get("border") or (0, 0, 0, 0)
        return [l, t, img_dict["width"] - l - r, img_dict["height"] - t - b]

    @staticmethod
    def _nn_crop_active(img_dict):
        """True when this frame's auto crop came from an NN crop model
        (specs/08_nn_crop.md): the session carries the model's info without an
        error / skip."""
        info = img_dict.get("crop_nn") or {}
        return bool(info.get("model")) and not (info.get("error")
                                                or info.get("skipped"))

    def _crop_rect(self, img_dict):
        return self.annotations[img_dict["stem"]].get("crop_correction")

    # Table coordinates are shown as resolution-independent fractions of the
    # frame (x and w over width, y and h over height) — the UI works in pixels
    # internally but never *displays* an export-resolution-tied number.
    def _fmt_rect(self, rect, img_dict):
        """Rect [x, y, w, h] in pixels -> 'x,y,w,h' as fractions of the frame."""
        if not rect:
            return ""
        w, h = img_dict["width"], img_dict["height"]
        x, y, rw, rh = rect
        return f"{x / w:.3f},{y / h:.3f},{rw / w:.3f},{rh / h:.3f}"

    def _fmt_pos(self, pt, img_dict):
        """Point [x, y, ...] in pixels -> 'x,y' as fractions of the frame."""
        if not pt:
            return "—"
        w, h = img_dict["width"], img_dict["height"]
        return f"{pt[0] / w:.3f},{pt[1] / h:.3f}"

    # ------------------------------------------------------------------
    # Analysis-area mask view (audit holder/border detection)
    # ------------------------------------------------------------------

    def _analysis_mask(self, img_dict):
        """Per-pixel analysis mask (uint8 codes) for the frame, or None.

        Computed LIVE from the detected content-crop border via the SAME
        auto_negadoctor.build_analysis_mask the pipeline uses, so the crop
        view always reflects the current algorithm — there is no baked
        {stem}_analysis_mask.png."""
        if self._amask_cache_stem == img_dict["stem"]:
            return self._amask_cache
        mask = None
        border = img_dict.get("border")
        w, h = img_dict.get("width"), img_dict.get("height")
        if border is not None and w and h:
            try:
                import auto_negadoctor
                mask = auto_negadoctor.build_analysis_mask(
                    (int(h), int(w)), border)
            except Exception:
                mask = None
        self._amask_cache_stem = img_dict["stem"]
        self._amask_cache = mask
        return mask

    # --- clipping indication ---------------------------------------------
    # Highlights blown = ANY channel at the 8-bit ceiling (255 -> linear >= 1.0,
    # lost detail + hue cast). Shadows crushed = ALL channels at the floor (0 ->
    # truly black); a single floored channel on a saturated dark colour is not a
    # crushed shadow (see the .all() vs .any() note in _decorate).
    # The on-image overlay (L, default off) paints those pixels a "wrong"
    # colour; the meter + histogram spikes always report the fractions.
    CLIP_HI_LEVEL = 255
    CLIP_LO_LEVEL = 0
    CLIP_HI_COLOR = (255, 0, 0)        # highlight clip -> red
    CLIP_LO_COLOR = (40, 90, 255)      # shadow clip   -> blue
    CLIP_METER_FULL_PCT = 2.0          # bar = full at this % clipped
    CLIP_BUDGET_PCT = 0.3              # threshold tick (= auto_negadoctor.CLIP_BUDGET)

    def _decorate(self, pil):
        """Apply the current mask view + clip overlay to a base image."""
        if pil is None:
            return pil
        if self.mask_view == 0 and not self.show_clipping:
            return pil
        arr = np.array(pil.convert("RGB"))
        # Clip masks come from the TRUE rendered values, captured before any
        # mask blanking turns rejected pixels black (which would otherwise read
        # as bogus shadow clipping).
        clip_hi = clip_lo = None
        if self.show_clipping:
            clip_hi = (arr >= self.CLIP_HI_LEVEL).any(axis=2)
            # Shadow clip = the pixel is TRULY black (ALL channels at the floor),
            # not just any one channel. A saturated dark colour (deep green
            # foliage in shade -> e.g. (3,18,0)) legitimately zeroes its weakest
            # channel while the dominant channel still carries tonal detail; an
            # .any() test there is a false "crushed shadow". Highlights stay
            # .any() — a single blown channel IS lost highlight detail + hue cast.
            clip_lo = (arr <= self.CLIP_LO_LEVEL).all(axis=2)
        if self.mask_view != 0:
            mask = self._analysis_mask(self.images[self.current_idx])
            if mask is not None and mask.shape[:2] != arr.shape[:2]:
                mask = None
            if self.mask_view == 1:
                if mask is not None:
                    for code, (r, g, b, a) in MASK_TINTS.items():
                        sel = mask == code
                        if sel.any():
                            f = a / 255.0
                            arr[sel] = (arr[sel] * (1 - f)
                                        + np.array([r, g, b], dtype=np.float32) * f
                                        ).astype(np.uint8)
            else:
                # show the frame WITHOUT the rejected area: the user's crop
                # correction is authoritative when present, else holder+border
                crop = self.annotations[self.images[self.current_idx]["stem"]] \
                    .get("crop_correction")
                keep = None
                if crop:
                    x, y, cw, ch = [int(v) for v in crop]
                    keep = np.zeros(arr.shape[:2], dtype=bool)
                    keep[y:y + ch, x:x + cw] = True
                elif mask is not None:
                    keep = ~((mask == 1) | (mask == 2))
                if keep is not None:
                    arr[~keep] = 0
                    if clip_hi is not None:
                        clip_hi &= keep
                        clip_lo &= keep
        if clip_hi is not None:
            arr[clip_hi] = self.CLIP_HI_COLOR
            arr[clip_lo] = self.CLIP_LO_COLOR
        return Image.fromarray(arr)

    def _set_display_image(self, pil):
        """Central setter: remembers the undecorated image and applies the
        current mask view before display."""
        self._display_base_pil = pil
        self.pil_image = self._decorate(pil)
        self._refresh_histogram()
        self._redraw()

    def _set_mask_view(self, val):
        """Jump the analysis-crop view to a specific state (0/1/2); used by both
        the M-key cycle and the View-menu radiobuttons."""
        self.mask_view = val % 3
        if self._display_base_pil is None:
            self._display_base_pil = self.pil_image
        self.pil_image = self._decorate(self._display_base_pil)
        self._update_mask_btn()
        self._refresh_histogram()
        self._redraw()

    def _cycle_mask_view(self):
        self._set_mask_view(self.mask_view + 1)

    def _update_mask_btn(self):
        widget_config(self.mask_btn, text=MASK_BTN_LABELS[self.mask_view],
                             fg="#ffff88" if self.mask_view else "white")
        self._set_menu_var("_mv_mask", self.mask_view)

    # ------------------------------------------------------------------
    # Histogram of the displayed (converted) image
    # ------------------------------------------------------------------

    # The histogram + pipette now live in the shared LEFT-PANEL section
    # (common/debug_ui_base.py), not on the canvas. This class only supplies the
    # two hooks: the UNDECORATED displayed pixels, and the content-restricted
    # pixel subset (which also sets self._clip_stats for the clip spikes + the
    # on-canvas clip meter).

    def _display_rgb_array(self):
        """The undecorated true-sRGB displayed image (no clip overlay / mask
        blanking) — what the pipette reads, turned like the canvas (the
        histogram reads _histogram_pixels, in the export's frame)."""
        arr = self._display_base_array()
        return None if arr is None else ori.turn_array(arr, self._cur_turn())

    def _histogram_pixels(self):
        """Pixels for the shared histogram. In hide-rejected mode restrict to the
        photo content (the inverted holder would otherwise fake a clipped-whites
        spike), and set self._clip_stats (drives the clip spikes + clip meter)."""
        self._clip_stats = None
        arr = self._display_base_array()
        if arr is None:
            return None
        pixels = arr.reshape(-1, 3)
        if self.mask_view == 2:
            crop = self.annotations[self.images[self.current_idx]["stem"]] \
                .get("crop_correction")
            if crop:
                x, y, cw, ch = [int(v) for v in crop]
                pixels = arr[y:y + ch, x:x + cw].reshape(-1, 3)
            else:
                mask = self._analysis_mask(self.images[self.current_idx])
                if mask is not None and mask.shape[:2] == arr.shape[:2]:
                    keep = ~((mask == 1) | (mask == 2))
                    pixels = arr[keep]
        if len(pixels) == 0:
            return None
        # clip fractions over the SAME pixel set the histogram covers (content
        # only in hide-rejected mode) — drives the meter + histogram spikes
        total = len(pixels)
        hi = int(np.count_nonzero((pixels >= self.CLIP_HI_LEVEL).any(axis=1)))
        # shadow clip = all channels at the floor (truly black); see _decorate
        lo = int(np.count_nonzero((pixels <= self.CLIP_LO_LEVEL).all(axis=1)))
        self._clip_stats = {"hi": hi / total * 100.0,
                            "lo": lo / total * 100.0, "total": total}
        return pixels

    # The clip meter lives in the LEFT panel, in its own section below the
    # shared histogram + pipette (moved off the canvas 2026-06-26). It's built
    # by extending the base's _build_histogram_panel and redrawn via the base's
    # _draw_histogram_extras hook (fires on every histogram refresh).

    CLIP_METER_PANEL_H = 42

    def _build_histogram_panel(self, parent):
        super()._build_histogram_panel(parent)
        self._build_clip_meter_panel(parent)

    def _build_clip_meter_panel(self, parent):
        sec = QtWidgets.QWidget()
        sl = QtWidgets.QVBoxLayout(sec)
        sl.setContentsMargins(0, 0, 0, 2)
        sl.setSpacing(2)
        parent.layout().addWidget(sec)
        self._clip_section = sec
        self.clip_meter_title = label("Clipping:", font=("", 9, "bold"))
        sl.addWidget(self.clip_meter_title)
        self.clip_meter_canvas = OverlayCanvas(bg="#1c1c1c",
                                               height=self.CLIP_METER_PANEL_H)
        self.clip_meter_canvas.handlers["resize"] = lambda e: self._draw_clip_meter()
        sl.addWidget(self.clip_meter_canvas)

    def _draw_histogram_extras(self):
        """Base hook (fires on every histogram refresh): redraw the clip meter."""
        self._draw_clip_meter()

    def _draw_clip_meter(self):
        """A VU-style clip-level meter in the left panel (below the histogram /
        pipette): one bar per direction (H = blown highlights, S = crushed
        shadows) filling to CLIP_METER_FULL_PCT, with a tick at the clip budget
        and the exact percentage. (L) additionally tints clipped pixels on the
        image."""
        c = getattr(self, "clip_meter_canvas", None)
        if c is None:
            return
        c.delete("all")
        if hasattr(self, "clip_meter_title"):
            widget_config(self.clip_meter_title, 
                text="Clipping  (L: ON)" if self.show_clipping else "Clipping  (L)",
                fg="#ff8888" if self.show_clipping else "white")
        stats = getattr(self, "_clip_stats", None)
        w = max(c.width(), 1)
        rh = self.scaled(13)
        pad = self.scaled(4)
        lab_w, pct_w = self.scaled(16), self.scaled(42)
        bx0, bx1 = lab_w, w - pct_w
        rows = (("H", "#ff3030", stats["hi"] if stats else None),
                ("S", "#4080ff", stats["lo"] if stats else None))
        for i, (lab, color, val) in enumerate(rows):
            ry = pad + i * (rh + pad)
            c.create_text(self.scaled(3), ry + rh / 2, anchor="w", text=lab,
                          fill="#cccccc", font=("Courier", 8))
            c.create_rectangle(bx0, ry, bx1, ry + rh, fill="#000000",
                               outline="#555555")
            if val is not None:
                frac = min(1.0, val / self.CLIP_METER_FULL_PCT)
                if frac > 0:
                    c.create_rectangle(bx0, ry, bx0 + (bx1 - bx0) * frac,
                                       ry + rh, fill=color, outline="")
                txt = f"{val:.2f}%"
            else:
                txt = "—"
            # budget tick (highlights only)
            if lab == "H":
                tx = bx0 + (bx1 - bx0) * min(1.0, self.CLIP_BUDGET_PCT
                                            / self.CLIP_METER_FULL_PCT)
                c.create_line(tx, ry - 1, tx, ry + rh + 1,
                              fill="#ffd700", width=1)
            over = val is not None and lab == "H" and val > self.CLIP_BUDGET_PCT
            c.create_text(bx1 + self.scaled(3), ry + rh / 2, anchor="w",
                          text=txt, fill="#ff6060" if over else "#cccccc",
                          font=("Courier", 8))

    def _display_base_array(self):
        """Cached HxWx3 uint8 ndarray of the undecorated displayed image (true
        sRGB = the export). Feeds the shared histogram + pipette (via the
        _display_rgb_array hook). Rebuilt only when the display base changes."""
        pil = getattr(self, "_display_base_pil", None)
        if pil is None:
            return None
        if self._disp_arr_id != id(pil):
            try:
                self._disp_arr = np.asarray(pil.convert("RGB"))
            except Exception:
                self._disp_arr = None
            self._disp_arr_id = id(pil)
        return self._disp_arr

    def _toggle_compare(self):
        """X: flip between the corrected render and the algorithm's default."""
        if not self._has_corrections():
            self._update_compare_btn()   # snap the menu checkmark back (no-op)
            return
        self.compare_default = not self.compare_default
        self._update_compare_btn()
        self._schedule_live_render(delay_ms=10)

    def _update_compare_btn(self):
        # CURRENT state: which render is on screen now (not the target).
        label = "Default" if self.compare_default else "Corrected"
        widget_config(self.compare_btn, text=label,
                                fg="#ffff88" if self.compare_default else "white")
        self._set_menu_var("_mv_default", self.compare_default)

    # ------------------------------------------------------------------
    # Snapshot / restore / compare (S / Z / D)
    # ------------------------------------------------------------------

    def _snapshot_for_current(self):
        """The stored snapshot for the current frame, or None."""
        imgs = getattr(self, "images", None)
        if not imgs:
            return None
        return getattr(self, "snapshots", {}).get(imgs[self.current_idx]["stem"])

    def _take_snapshot(self):
        """S: freeze the current frame's editable look. Captures the annotation
        fields (the annotated values that already win over auto) plus the
        EFFECTIVE params at this instant, so the look can be restored (Z) or
        A/B-compared (D) after further editing."""
        img_dict = self.images[self.current_idx]
        stem = img_dict["stem"]
        ann = self.annotations[stem]
        params = self._corrected_params(img_dict) or img_dict.get("params")
        self.snapshots[stem] = {
            "fields": {k: copy.deepcopy(ann.get(k)) for k in SNAPSHOT_FIELDS},
            "params": copy.deepcopy(params) if params else None,
        }
        # leaving compare mode (if it was on) so the user sees what they just
        # snapshotted, not the now-identical frozen copy
        self.compare_snapshot = False
        self._update_snapshot_btn()
        self._update_count_label()
        self._update_canvas_status()
        self._set_info_text(
            f"Snapshot saved for {stem} — the current look is stored.\n"
            "Edit freely, then Z restores it, or D compares the stored look "
            "with the current one. (Snapshots are session-scoped.)")

    def _restore_snapshot(self):
        """Z: put the snapshotted look back, discarding edits made since. The
        snapshot itself is kept, so you can snapshot → edit → restore → edit
        again repeatedly."""
        img_dict = self.images[self.current_idx]
        stem = img_dict["stem"]
        snap = self.snapshots.get(stem)
        if not snap:
            self._set_info_text("No snapshot for this frame yet — press S "
                                "(Adjust → Snapshot current settings) first.")
            return
        ann = self.annotations[stem]
        for k in SNAPSHOT_FIELDS:
            ann[k] = copy.deepcopy(snap["fields"].get(k))
        self.compare_snapshot = False     # we are now AT the snapshot
        self._showing_snapshot = False
        self._auto_save(stem)
        self._sync_wheels()
        self._update_snapshot_btn()
        self._update_count_label()
        self._populate_items_list()
        self._reposition_inline_slider()
        self._update_info_from_selection()
        self._redraw_markers()
        self._schedule_live_render(delay_ms=10)
        self._set_info_text(
            f"Restored {stem} to its snapshot — edits since the snapshot were "
            "discarded. (The snapshot is kept; press S to re-snapshot.)")

    def _toggle_snapshot_compare(self):
        """D: flip between the frozen snapshot render and the current render."""
        snap = self._snapshot_for_current()
        if not snap:
            self._set_info_text("No snapshot for this frame yet — press S "
                                "(Adjust → Snapshot current settings) first.")
            return
        if not snap.get("params"):
            self._set_info_text("This frame's snapshot has no render "
                                "(no params were available when it was taken).")
            return
        self.compare_default = False      # mutually exclusive with the X compare
        self._update_compare_btn()
        self.compare_snapshot = not self.compare_snapshot
        self._update_snapshot_btn()
        self._schedule_live_render(delay_ms=10)
        self._update_canvas_status()

    def _update_snapshot_btn(self):
        if not hasattr(self, "snap_cmp_btn"):
            return
        has = self._snapshot_for_current() is not None
        on = self.compare_snapshot and has
        # CURRENT state: showing the frozen snapshot, or the live render.
        label = "Snapshot" if on else "Live"
        widget_config(self.snap_cmp_btn, 
            text=label,
            fg="#ffff88" if on else ("white" if has else "#888888"))

    def _toggle_vignette(self):
        """N: apply / remove the roll's vignette correction in the preview so its
        effect is visible (before/after). Reloads the negative (the correction is
        baked into the linear buffer)."""
        self.vignette_on = not self.vignette_on
        self._neg_cache_key = None      # force reload with/without vignette
        self._update_vignette_btn()
        self._set_info_text("Vignette correction "
                            f"{'ON' if self.vignette_on else 'OFF'}.")
        self._schedule_live_render(delay_ms=10)

    def _update_vignette_btn(self):
        if not hasattr(self, "vignette_btn"):
            return
        on = self.vignette_on
        widget_config(self.vignette_btn,
            text="Vignette ✓" if on else "Vignette ✗",
            fg="white" if on else "#ffb060")
        self._set_menu_var("_mv_vignette", on)

    def _banding_roll(self):
        """The scanner-banding summary of the roll shown (a scanner roll's
        session carries it — `banding_roll`), or None (a camera roll, or a
        session from before 2026-12-11)."""
        for img in getattr(self, "images", None) or []:
            if img.get("banding_roll") is not None:
                return img["banding_roll"]
        return None

    def _toggle_banding(self):
        """K: show the frames with / without the scanner-banding fix (before/
        after). Reloads the negative (the fix is baked into the linear buffer).
        Only the view: the apply always writes the fix to darktable."""
        roll = self._banding_roll()
        if not roll or not roll.get("bands"):
            self._update_banding_btn()       # snap the menu checkmark back
            self._set_info_text("No scanner banding on this roll"
                                + (" (a camera scan: not looked for)."
                                   if roll is None else "."))
            return
        self.banding_on = not self.banding_on
        self._neg_cache_key = None
        self._update_banding_btn()
        self._set_info_text("Scanner banding fix "
                            f"{'ON' if self.banding_on else 'OFF'} in the view "
                            "(darktable gets it on apply either way).")
        self._schedule_live_render(delay_ms=10)
        self._update_canvas_status()

    def _update_banding_btn(self):
        if not hasattr(self, "banding_btn"):
            return
        roll = self._banding_roll()
        has = bool(roll and roll.get("bands"))
        on = self.banding_on and has
        self.banding_btn.setVisible(has)
        widget_config(self.banding_btn,
                      text="Banding fix ✓" if on else "Banding fix ✗",
                      fg="white" if on else "#ffb060")
        self._set_menu_var("_mv_banding", on)
        self._update_pattern_ctrl()

    # ---- the faint column pattern's strength (banding_pattern.py) ----------

    @staticmethod
    def _frame_pattern(img_dict):
        """The frame's faint-band pattern (banding_pattern.analyse_roll's dict,
        riding in its first band), or None."""
        bands = (img_dict or {}).get("banding") or []
        return bands[0].get("pattern") if bands else None

    def _build_pattern_ctrl(self, row):
        """Toolbar: 'Faint bands [slider] 100%' — your strength of the frame's
        faint-band correction, shown on frames that have one."""
        box = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(box)
        lay.setContentsMargins(4, 0, 4, 0)
        lay.setSpacing(4)
        lay.addWidget(label("Faint bands", fg="#cccccc"))
        sl = FloatSlider(0.0, PATTERN_STRENGTH_MAX, PATTERN_STRENGTH_STEP,
                         command=self._set_pattern_strength,
                         on_wheel=lambda e: self._step_pattern_strength(
                             1 if e.delta > 0 else -1))
        sl.setFixedWidth(110)
        sl.set(1.0)
        lay.addWidget(sl)
        val = label("100%", fg="white")
        val.setMinimumWidth(36)
        lay.addWidget(val)
        self.attach_tooltip(
            box, "The scanner's FAINT bands (the fine vertical stripes beside "
                 "the main one, same place on every frame) and its offset "
                 "columns (single sensor columns with an amount added, seen in "
                 "dark areas): how strongly this frame's correction applies — "
                 "0 = none (the main stripe stays fixed), 100% = as measured, up "
                 "to 200%. The wheel over the slider steps 5%. Stored with your "
                 "edits; darktable gets it on apply (Adjust → Faint scanner bands).")
        row.add_left(box)
        self.pattern_box, self.pattern_slider, self.pattern_val = box, sl, val

    def _update_pattern_ctrl(self):
        if not hasattr(self, "pattern_box"):
            return
        img = (self.images[self.current_idx]
               if getattr(self, "images", None)
               and 0 <= getattr(self, "current_idx", -1) < len(self.images) else None)
        has = img is not None and self._frame_pattern(img) is not None
        self.pattern_box.setVisible(bool(has))
        if not has:
            return
        k = self._pattern_strength(img)
        self.pattern_slider.set(k)
        self.pattern_slider.setEnabled(bool(self.banding_on))
        widget_config(self.pattern_val, text=f"{k:.0%}",
                      fg="white" if abs(k - 1.0) < 1e-9 else "#ffd27f")

    def _set_pattern_strength(self, k):
        """Your strength of the current frame's faint-band correction (0..2;
        1.0 = the analysis' own, stored as no edit)."""
        if not getattr(self, "images", None):
            return
        img = self.images[self.current_idx]
        if self._frame_pattern(img) is None:
            self._set_info_text("No faint scanner bands on this frame"
                                + ("" if self._banding_roll() else
                                   " (not a film-scanner roll)") + ".")
            self._update_pattern_ctrl()
            return
        step = PATTERN_STRENGTH_STEP
        k = round(min(PATTERN_STRENGTH_MAX, max(0.0, float(k))) / step) * step
        k = round(k, 4)
        ann = self.annotations[img["stem"]]
        new = None if abs(k - 1.0) < 1e-9 else k
        if new == ann.get("banding_strength"):
            self._update_pattern_ctrl()
            return
        ann["banding_strength"] = new
        self._update_pattern_ctrl()
        self._auto_save(img["stem"])
        # the thumbnail follows on leaving the frame (_bake_corrected_thumb)
        baked = getattr(self, "_corrected_thumbs", None)
        if baked is None:
            baked = self._corrected_thumbs = set()
        baked.add(self.current_idx)
        self._schedule_live_render(delay_ms=60)
        self._update_canvas_status()

    def _step_pattern_strength(self, direction):
        if not getattr(self, "images", None):
            return
        img = self.images[self.current_idx]
        self._set_pattern_strength(self._pattern_strength(img)
                                   + direction * PATTERN_STRENGTH_STEP)

    def _banding_status(self, img_dict):
        """(text, colour) for the status strip on a scanner roll with bands,
        else None."""
        roll = img_dict.get("banding_roll")
        if not roll or not roll.get("bands"):
            return None
        bands = img_dict.get("banding") or []
        if not bands:
            why = ("the scanner healed on this frame"
                   if img_dict["stem"] in (roll.get("healed") or [])
                   else (roll.get("skipped") or {}).get(img_dict["stem"])
                   or "not found on this frame")
            return (f"scanner banding: no fix here ({why})", "#aaaaaa")
        strength = max(abs(2.0 ** -float(b["ev"]) - 1.0) for b in bands)
        if not self.banding_on:
            return (f"SCANNER BANDING NOT CORRECTED in the view (K) — "
                    f"darktable gets the fix on apply", "#ffb060")
        faint = ""
        if self._frame_pattern(img_dict) is not None:
            k = self._pattern_strength(img_dict)
            faint = f" + faint bands {k:.0%}" if k > 0 else " (faint bands OFF)"
        if self._banding_outdated():
            return (f"scanner banding fixed ({len(bands)} stripe"
                    f"{'s' if len(bands) > 1 else ''}{faint}) with an OLDER fix than "
                    "today's — Ground truth → Update scanner banding fix", "#ffb060")
        return (f"scanner banding fixed ({len(bands)} stripe"
                f"{'s' if len(bands) > 1 else ''}, up to {strength:.1%}{faint}; "
                f"K: before)", "#88ccaa")

    def _frame_review_sources(self, img):
        """The review sources available for THIS frame, in cycle order. GT is
        present only when the frame carries an annotation (vignette / un-annotated
        frames have no GT), so the R cycle skips it where it doesn't exist."""
        rev = img.get("review") or {}
        return [s for s in self.REVIEW_CYCLE if rev.get(s) is not None]

    def _apply_review_source(self):
        """Swap each review frame's payload (params / border / vignette) to the
        active source (fitted / GT / live) IN PLACE, so every existing render path
        (inversion, crop mask, vignette load) uses it unchanged. A frame missing
        the active source (e.g. no GT) falls back to its fitted payload."""
        if not getattr(self, "review_mode", False):
            return
        for img in self.images:
            rev = img.get("review")
            if not rev:
                continue
            src = rev.get(self.review_source)
            if src is None:                 # no GT for this frame -> show fitted
                src = rev.get("fitted") or {}
            kind = img.get("review_kind")
            if kind == "inversion":
                if src.get("params") is not None:
                    img["params"] = src["params"]
                if src.get("params_hex") is not None:
                    img["params_hex"] = src["params_hex"]
            elif kind == "crop":
                if src.get("border") is not None:
                    img["border"] = list(src["border"])
            elif kind == "vignette":
                img["vignette"] = src.get("vignette")
        self._neg_cache_key = None      # vignette/params may have changed
        self._amask_cache_stem = None   # border may have changed

    def _toggle_review_source(self):
        """R: cycle the preview FITTED -> GT -> live -> FITTED. FITTED = this
        calibration session's result; GT = the user's annotation (the calibration
        target); live = the currently-selected preset's result (default.json by
        default, tracks the preset dropdown). Sources the current frame lacks (e.g.
        GT on an un-annotated frame) are skipped. Only meaningful while reviewing."""
        if not getattr(self, "review_mode", False):
            self._update_review_btn()    # snap the menu bullet back (no-op)
            self._set_info_text("Not reviewing a calibration session "
                                "(open one via run_calibration.py --review).")
            return
        # Cycle over the sources present on the CURRENT frame (so GT-less frames
        # toggle fitted<->live). Fall back to the full cycle if the frame has none.
        img = self.images[self.current_idx] if self.images else None
        order = (self._frame_review_sources(img) if img else None) \
            or list(self.REVIEW_CYCLE)
        cur = self.review_source if self.review_source in order else order[0]
        self._set_review_source(order[(order.index(cur) + 1) % len(order)])

    def _set_review_source(self, src):
        """Switch the calibration-review preview to a specific source; used by the
        R-key cycle and the View-menu radiobuttons."""
        if not getattr(self, "review_mode", False):
            self._update_review_btn()    # snap the menu bullet back (no-op)
            self._set_info_text("Not reviewing a calibration session "
                                "(open one via run_calibration.py --review).")
            return
        self.review_source = src
        self._apply_review_source()
        self._update_review_btn()
        self._update_preset_combo_state()
        self._sync_wheels()
        self._populate_items_list()
        self._update_info_from_selection()
        self._redraw_markers()
        self._schedule_live_render(delay_ms=10)

    _REVIEW_BTN_STYLE = {
        "fitted": ("Src: FITTED", "#9fd0ff"),
        "gt":     ("Src: GT",     "#9be29b"),
        "live":   ("Src: live",   "#ffd080"),
    }

    def _update_preset_combo_state(self):
        """Enable/disable the preset dropdown. In a calibration-review session it
        only drives the 'live' source (GT + fitted are unmovable), so disable it
        unless 'live' is the source on screen. Outside review it always re-runs
        the base analysis, so it stays enabled. No-op while a (re)analysis owns
        the combo state."""
        if not hasattr(self, "preset_combo") or getattr(self, "_reanalyzing", False):
            return
        live = (not getattr(self, "review_mode", False)
                or getattr(self, "review_source", "fitted") == "live")
        self.preset_combo.setEnabled(bool(live))

    def _update_review_btn(self):
        self._set_menu_var("_mv_review", self.review_source)
        if not hasattr(self, "review_btn"):
            return
        if not self.review_mode:
            widget_config(self.review_btn, text="Source —", fg="#888888")
            return
        text, fg = self._REVIEW_BTN_STYLE.get(self.review_source,
                                              self._REVIEW_BTN_STYLE["fitted"])
        widget_config(self.review_btn, text=text, fg=fg)

    # _toggle_histogram is the base's (it flips show_histogram, redraws the
    # left-panel histogram, and calls _update_hist_btn below for the toolbar btn).

    def _update_hist_btn(self):
        if not hasattr(self, "hist_btn"):
            return
        on = self.show_histogram
        widget_config(self.hist_btn, text="Histogram ✓" if on else "Histogram",
                             fg="white" if on else "#aaaaaa")
        self._set_menu_var("_mv_histogram", on)

    def _toggle_clipping(self):
        """L: toggle the on-image clip overlay (red highlights / blue shadows).
        The meter + histogram spikes report the fractions regardless."""
        self.show_clipping = not self.show_clipping
        if self._display_base_pil is not None:
            self.pil_image = self._decorate(self._display_base_pil)
        self._update_clip_btn()
        self._draw_clip_meter()          # refresh the L:ON title state
        self._redraw()

    def _update_clip_btn(self):
        if not hasattr(self, "clip_btn"):
            return
        on = self.show_clipping
        widget_config(self.clip_btn, text="Clip ✓" if on else "Clip",
                             fg="#ff6666" if on else "white")
        self._set_menu_var("_mv_clipping", on)

    # ------------------------------------------------------------------
    # The film-base frame: the roll's ONE film base comes from one frame (the
    # NN film base's winner, or the frame the user set it from). The roll opens
    # on it, ★ marks it in the strip, and G / the toolbar's ★ button jump back.
    # ------------------------------------------------------------------

    def _film_base_stem(self):
        """Stem of the frame the roll's film base comes from: the user's override
        source, else the analysis's global winner; None when unknown."""
        ovr = getattr(self, "global_base_override", None)
        if ovr and ovr.get("source_stem"):
            return ovr["source_stem"]
        for d in getattr(self, "images", None) or []:
            stem = (d.get("film_base") or {}).get("global_winner_stem")
            if stem:
                return stem
        return None

    def _film_base_idx(self):
        stem = self._film_base_stem()
        return next((i for i, d in enumerate(self.images) if d["stem"] == stem),
                    None)

    # --- window title: names the roll being edited ---------------------------

    def _window_base_title(self):
        roll = self._roll_title()
        return f"{roll} — {self.WINDOW_TITLE}" if roll else self.WINDOW_TITLE

    def _roll_title(self):
        """The roll this window edits, for the title: the review's current roll;
        a ground-truth session (fixtures/rolls/<roll>/<session>/) as
        "<roll> · <session>"; else the roll folder the raws sit in
        (add_gt_roll.guess_roll_id over source_paths.txt). None = unknown."""
        if getattr(self, "review_mode", False):
            return getattr(self, "_review_current_roll", None)
        # a saved ground-truth session: the window edits a working copy of it
        sd = getattr(self, "_gt_source", None) or getattr(self, "session_dir", None)
        if not sd:
            return None
        cached = getattr(self, "_roll_title_cache", None)
        if cached is not None and cached[0] == sd:
            return cached[1]
        title = None
        try:
            agr = self._add_gt_roll()
            got = agr.gt_session_roll(sd)          # a saved ground-truth session
            if got is not None:
                title = f"{got[0].name} · {got[1]}"
                if getattr(self, "_gt_work", None) is not None:
                    title += " (read-only: Save as new to keep edits)"
            else:
                try:
                    rel = Path(sd).resolve().relative_to(agr.ROLLS_DIR.resolve()).parts
                    title = rel[0] if rel else None   # a roll folder itself
                except ValueError:
                    title = agr.guess_roll_id(sd)
        except Exception:   # noqa: BLE001 — a title must never break the UI
            title = None
        self._roll_title_cache = (sd, title)
        return title

    def initial_image_index(self):
        i = self._film_base_idx()
        return 0 if i is None else i

    def thumb_row_text(self, img_dict):
        text = (f"★ {img_dict['stem']}  film base"
                if img_dict["stem"] == self._film_base_stem() else img_dict["stem"])
        if self._orientation_unsure(img_dict):
            text += "  ⟳? turn"            # the model is unsure of its suggestion
        return text

    def thumb_row_mark(self, img_dict):
        if img_dict["stem"] == self._film_base_stem():
            return "#ffd700"
        return "#ffaa44" if self._orientation_unsure(img_dict) else None

    def extend_navigate_menu(self, nav):
        nav.addSeparator()
        self.menu_command(nav, "Film-base frame", self._go_to_film_base, "G")
        self.menu_command(nav, "Next orientation to check (model unsure)",
                          self._next_orientation_to_check, "O")

    def _go_to_film_base(self):
        """Jump to the film-base frame and select its film-base box."""
        i = self._film_base_idx()
        if i is None:
            stem = self._film_base_stem()
            self._set_info_text(
                f"The film base comes from {stem}, which failed the analysis and "
                "is not shown." if stem else
                "No film-base frame: the roll has no film base yet.")
            return
        if i != self.current_idx:
            self._on_thumb_row_click(i)
        self._select_patch("film_base")

    def _update_film_base_btn(self):
        """The toolbar's ★ button: names the film-base frame, gold while you are
        elsewhere (one click back), dim on it. Keeps the strip's ★ in step."""
        self.refresh_thumb_captions()
        if not hasattr(self, "film_base_btn"):
            return
        stem = self._film_base_stem()
        here = bool(self.images) and self.images[self.current_idx]["stem"] == stem
        if stem is None:
            text, fg = "★ Film base", "#888888"
        elif here:
            text, fg = f"★ Film base: {stem} (this frame)", "#bfa340"
        else:
            text, fg = f"★ Film base: {stem}  ▸", "#ffd700"
        widget_config(self.film_base_btn, text=text, fg=fg)

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Orientation: the frame shown turned (darktable's flip, or your turn)
    # ------------------------------------------------------------------
    # Everything of a frame — its pixels, rects, masks, annotations — stays in
    # the EXPORT's frame (the analysis export is always taken at the frame's base
    # orientation, see orientation.py); only the canvas, the pipette and the
    # thumbnail show it turned. The base UI asks view_size / view_image /
    # present_thumb, and canvas <-> image conversions here go through the turn.

    def _orient_states(self):
        """{stem: orientation.frame_state} of this session's frames, from the
        orientation_state.txt next to its debug files (Lua writes it with the
        export; a saved ground-truth session keeps its own copy). {} when there
        is none (an older session): every frame then shows as exported."""
        st = getattr(self, "_orient_cache", None)
        if st is None:
            import auto_negadoctor as an
            dirs = [d for d in (self.session_dir, getattr(self, "_gt_source", None)) if d]
            path = ori.find_state_file(*dirs, parents=0)
            src = {}
            for d in dirs:
                for cand in (Path(d), Path(d).parent):
                    if (cand / "source_paths.txt").is_file():
                        src = an.parse_source_paths(str(cand / "source_paths.txt"))
                        break
                if src:
                    break
            st = self._orient_cache = ori.load_states(path, src) if path else {}
        return st

    def _dt_turn(self, img_dict):
        """What darktable shows relative to the export (0 = as exported)."""
        return (self._orient_states().get(img_dict["stem"]) or {}).get("auto", ori.NONE)

    @staticmethod
    def _model_suggestion(img_dict):
        """The orientation model's suggestion for the frame (the analysis'
        `orientation_nn`: quarters / turn / p / conf / flag / model_ref), or None
        (no model in the preset, an older session, or its prediction failed)."""
        o = img_dict.get("orientation_nn")
        if not isinstance(o, dict) or o.get("error") or not isinstance(o.get("turn"), int):
            return None
        return o

    def _auto_turn(self, img_dict):
        """The turn the frame shows without a marking of yours: darktable's when
        it turns the frame (a previous apply, or your own turn in darktable),
        else the orientation model's suggestion, else as exported."""
        dt = self._dt_turn(img_dict)
        if dt != ori.NONE:
            return dt
        sug = self._model_suggestion(img_dict)
        return int(sug["turn"]) if sug else ori.NONE

    def _suggestion_shown(self, img_dict):
        """The model's suggestion when it is what the frame shows (no marking of
        yours, darktable doesn't turn it), else None."""
        if (self.annotations.get(img_dict["stem"]) or {}).get("orientation") is not None:
            return None
        if self._dt_turn(img_dict) != ori.NONE:
            return None
        return self._model_suggestion(img_dict)

    def _orientation_unsure(self, img_dict):
        """True when the frame shows the model's suggestion and the model is
        unsure of it (less sure than its flag threshold): check it."""
        sug = self._suggestion_shown(img_dict)
        return bool(sug and sug.get("flag"))

    def _turn_of(self, img_dict):
        """The turn this window shows: yours, else darktable's, else the model's
        suggestion (_auto_turn)."""
        o = (self.annotations.get(img_dict["stem"]) or {}).get("orientation")
        return self._auto_turn(img_dict) if o is None else o

    def _cur_turn(self):
        if not self.images or not (0 <= self.current_idx < len(self.images)):
            return ori.NONE
        return self._turn_of(self.images[self.current_idx])

    def view_size(self, img_dict):
        return ori.out_size(self._turn_of(img_dict), img_dict["width"],
                            img_dict["height"])

    def view_image(self, pil):
        return ori.turn_pil(pil, self._cur_turn())

    def _view_key(self):
        return self._cur_turn()

    def present_thumb(self, i, pil):
        if 0 <= i < len(self.images):
            return ori.turn_pil(pil, self._turn_of(self.images[i]))
        return pil

    def _turn_dims(self, img_dict=None):
        img_dict = img_dict or self.images[self.current_idx]
        return self._turn_of(img_dict), img_dict["width"], img_dict["height"]

    def _c2i(self, cx, cy):
        """Canvas point -> export-frame image point."""
        t, W, H = self._turn_dims()
        vx, vy = canvas_to_image(cx, cy, self.offset_x, self.offset_y, self.zoom)
        return ori.unmap_point(t, vx, vy, W, H)

    def _view_rect(self, rect):
        """An export-frame [x, y, w, h] rect in the view's frame."""
        t, W, H = self._turn_dims()
        return [int(round(v)) for v in ori.map_rect(t, list(rect), W, H)]

    def _unview_rect(self, vrect):
        """A view-frame [x, y, w, h] rect back in the export's frame."""
        t, W, H = self._turn_dims()
        vw, vh = ori.out_size(t, W, H)
        return [int(round(v)) for v in ori.map_rect(ori.inverse(t), list(vrect), vw, vh)]

    def _rect_to_canvas(self, rect):
        """Canvas (x0, y0, x1, y1), x0 <= x1 and y0 <= y1, of an export-frame
        [x, y, w, h] rect as it shows."""
        t, W, H = self._turn_dims()
        x, y, w, h = ori.map_rect(t, list(rect), W, H)
        x0, y0 = image_to_canvas(x, y, self.offset_x, self.offset_y, self.zoom)
        x1, y1 = image_to_canvas(x + w, y + h, self.offset_x, self.offset_y, self.zoom)
        return x0, y0, x1, y1

    def _turn_frame(self, quarters):
        """Turn the current frame `quarters` × 90° clockwise (negative:
        counter-clockwise) — your orientation marking (Ctrl+] / Ctrl+[)."""
        if not self.images or self._analysis_busy_for_turn():
            return
        img = self.images[self.current_idx]
        self._set_turn(img, ori.turned(self._turn_of(img), quarters))

    def _reset_turn(self):
        """Adjust → Orientation → back to the automatic orientation (darktable's
        turn, else the model's suggestion): drop your turn."""
        if self.images and not self._analysis_busy_for_turn():
            self._set_turn(self.images[self.current_idx], None)

    def _next_orientation_to_check(self):
        """Navigate → Next orientation to check (O): the next frame (after this
        one, wrapping) that shows the model's suggestion while the model is
        unsure of it."""
        n = len(self.images)
        for k in range(1, n + 1):
            i = (self.current_idx + k) % n
            if self._orientation_unsure(self.images[i]):
                if i != self.current_idx:
                    self._on_thumb_row_click(i)
                self._set_info_text(self._orientation_note(self.images[i]))
                return
        self._set_info_text("No orientation to check: the model is sure of every "
                            "suggestion it shows (or there is no orientation model "
                            "in this preset).")

    def _orientation_note(self, img_dict):
        sug = self._model_suggestion(img_dict) or {}
        p = sug.get("p") or []
        alts = sorted(((float(v), q) for q, v in enumerate(p)), reverse=True)
        alt = ", ".join(f"{ori.describe(ori.QUARTERS[q])} {v:.0%}" for v, q in alts if v >= 0.02)
        return (f"{img_dict['stem']}: the orientation model suggests "
                f"{ori.describe(int(sug.get('turn', ori.NONE)))} but is unsure "
                f"({alt}). Ctrl+] / Ctrl+[ turns it; leave it if it is upright.")

    def _analysis_busy_for_turn(self):
        return bool(getattr(self, "_analyzing", False))

    def _set_turn(self, img_dict, code):
        """Mark the frame's orientation (None or the automatic turn — darktable's,
        else the model's suggestion — = no marking) and show it: the view
        re-fits, the thumbnail turns, the annotation is saved."""
        if code is not None and code == self._auto_turn(img_dict):
            code = None
        ann = self.annotations[img_dict["stem"]]
        if ann.get("orientation") == code:
            return
        ann["orientation"] = code
        self._crop_drag_edge = None
        self._patch_drag = None
        self._auto_save(img_dict["stem"])
        idx = self.images.index(img_dict)
        self.refresh_thumb_views([idx])
        self.refresh_thumb_captions()          # the "turn?" flag follows the marking
        if idx == self.current_idx:
            self._fit_to_window()
            self._refresh_histogram()
            if self.REFLOW_TO_IMAGE:
                self.after(60, self._reflow_panes)
        self._update_count_label()

    def overlay_tags(self):
        return ("patches", "corrections", "labels", "badges")

    def _draw_rect(self, rect, color, tags, width=2, dash=None, label=None):
        x0, y0, x1, y1 = self._rect_to_canvas(rect)
        kwargs = {"outline": color, "width": width, "tags": tags}
        if dash:
            kwargs["dash"] = dash
        self.canvas.create_rectangle(x0, y0, x1, y1, **kwargs)
        if label:
            self.canvas.create_text(x0, max(y0 - 8, 8), text=label, fill=color,
                                    anchor="w", font=("Courier", 9, "bold"),
                                    tags="labels")

    def draw_overlays(self):
        img_dict = self.images[self.current_idx]
        ann = self.annotations[img_dict["stem"]]
        fb = img_dict.get("film_base") or {}

        for patch in PATCHES:
            det = self._detected_rect(img_dict, patch)
            sel = (self.selected_patch == patch)
            # The film-base patch box shows while it's selected (editing is never
            # blind); the roll's GLOBAL base box below always shows on its frame.
            if patch == "film_base" and not sel:
                continue
            color = "#ffff00" if sel else PATCH_COLORS[patch]
            if det:
                self._draw_rect(det, color, "patches", width=3 if sel else 2,
                                label=PATCH_SHORT[patch])
            corr = ann["patch_corrections"].get(patch)
            if corr:
                self._draw_rect(corr, "#00ff88", "corrections", width=2,
                                dash=(6, 4), label=f"{PATCH_SHORT[patch]}→")

        # User crop correction (true content area)
        crop = ann.get("crop_correction")
        if crop:
            sel = self.selected_patch == CROP_NAME
            self._draw_rect(crop, "#ffff00" if sel else "#44ee44", "patches",
                            width=3 if sel else 2, label="crop")
        if self.selected_patch == CROP_NAME:
            nn_crop = self._nn_crop_active(img_dict)
            self._draw_rect(self._auto_content_rect(img_dict), "#999999",
                            "patches", width=1, dash=(4, 4),
                            label="auto (NN)" if nn_crop else "auto")

        # Global film base marker (gold box where the roll's base came from).
        # The cross-frame text badges all moved to the status bar (see
        # _update_canvas_status) so they no longer sit on top of the image.
        # (global_rect_on_winner = the rect the global base came from: the NN
        # base's rect on its winner frame, or a forced override's source rect,
        # which may be the user's corrected film-base patch.)
        r = None
        if fb.get("is_global_winner"):
            r = fb.get("global_rect_on_winner") or (fb.get("local") or {}).get("rect")
        if r:
            grown = [r[0] - 4, r[1] - 4, r[2] + 8, r[3] + 8]
            self._draw_rect(grown, "#ffd700", "patches", width=2, label="GLOBAL")

        # The histogram + pipette + clip meter all live in the left panel now.
        self._update_canvas_status()

    def _redraw(self):
        # keep the off-image status strip fresh on every redraw, including when
        # markers are hidden (then draw_overlays does not run)
        super()._redraw()
        self._update_canvas_status()

    def _update_canvas_status(self):
        """Compose the live view-state line shown in the toolbar status strip
        (render mode, global-base, analysis-crop view) — these
        used to be drawn on top of the image."""
        if not hasattr(self, "canvas_status"):
            return
        self._update_film_base_btn()
        self._update_banding_btn()
        img_dict = self.images[self.current_idx]
        ann = self.annotations[img_dict["stem"]]
        fb = img_dict.get("film_base") or {}
        parts = []   # (text, color)

        missing = self._missing_failed_frames()
        if missing:
            total = self._analysis_total or (len(self.images) + len(missing))
            why = str(next(iter(sorted(missing.items())))[1]).split("[")[0].strip()
            ovr_src = (self.global_base_override or {}).get("source_stem")
            parts.append((f"⚠ {len(missing)} of {total} frames FAILED, not shown "
                          f"({why})"
                          + (f" — with your film-base override from {ovr_src}: "
                             "Adjust → Clear global film-base override retries"
                             if ovr_src else ""), "#ff6666"))

        if self.view_negative:
            parts.append(("NEGATIVE VIEW", "#88ccff"))
        elif self.compare_snapshot and self._showing_snapshot:
            parts.append(("SNAPSHOT RENDER (D: current)", "#ffb0e0"))
        elif self.compare_default and self._has_corrections():
            parts.append(("DEFAULT RENDER (X: corrected)", "#ffcc00"))
        elif self._live_rendered:
            parts.append(("RE-RENDERED FROM CORRECTIONS (X: default)", "#00ff88"))

        ovr = self.global_base_override
        if ovr and ovr["source_stem"] == img_dict["stem"]:
            parts.append(("GLOBAL BASE SOURCE (this frame)", "#ffd700"))
        elif ovr:
            parts.append((f"global base ← {ovr['source_stem']} (override)", "#ffd700"))
        elif fb.get("is_global_winner"):
            parts.append(("★ global film-base winner"
                          + (" (NN)" if (fb.get("nn") or {}).get("rgb_norm") else ""),
                          "#ffd700"))
        elif fb.get("global_winner_stem"):
            parts.append((f"global base from {fb['global_winner_stem']}"
                          + (" (NN)" if (fb.get("nn") or {}).get("rgb_norm") else ""),
                          "#ffd700"))
        if self._base_preview_active():
            parts.append(("film-base PREVIEW (Dmin only) — "
                          + ("re-analyzing…" if getattr(self, "_reanalyzing", False)
                             else "Adjust → Re-analyze roll"), "#ff9944"))

        turn, auto = self._turn_of(img_dict), self._auto_turn(img_dict)
        sug = self._suggestion_shown(img_dict)
        no_info = (" — not applied to darktable: no orientation info"
                   if turn != self._dt_turn(img_dict)
                   and self._apply_flip(img_dict)[0] is None else "")
        if ann.get("orientation") is not None:
            whose = ("darktable's" if self._dt_turn(img_dict) != ori.NONE
                     else "suggested" if self._model_suggestion(img_dict)
                     else "darktable's")
            parts.append((f"TURNED: {ori.describe(turn)} (yours; {whose}: "
                          f"{ori.describe(auto)}){no_info}", "#66ddff"))
        elif sug is not None:
            conf = float(sug.get("conf") or 0.0)
            if sug.get("flag"):
                parts.append((f"CHECK ORIENTATION: model suggests "
                              f"{ori.describe(turn)}, unsure ({conf:.0%}) — "
                              f"Ctrl+] / Ctrl+[ to turn{no_info}", "#ffaa44"))
            elif turn:
                parts.append((f"{ori.describe(turn)} (model's suggestion, "
                              f"{conf:.0%}){no_info}", "#88ccaa"))
        elif turn:
            parts.append((f"{ori.describe(turn)} (darktable's orientation)", "#88aacc"))

        band = self._banding_status(img_dict)
        if band is not None:
            parts.append(band)

        if self.mask_view == 1:
            parts.append(("ANALYSIS CROP: red = rejected (drag to correct)",
                          "#ff8888"))
        elif self.mask_view == 2:
            parts.append(("REJECTED AREA HIDDEN (drag to correct the crop)",
                          "#ff8888"))

        text = "    ·    ".join(p[0] for p in parts) if parts else "—"
        fg = parts[0][1] if len(parts) == 1 else "#dddddd"
        widget_config(self.canvas_status, text=text, fg=fg)

    # ------------------------------------------------------------------
    # Interaction hooks
    # ------------------------------------------------------------------

    def _find_nearest_patch(self, canvas_x, canvas_y, max_dist=18.0):
        """Nearest patch (by effective rect center) within max_dist canvas px
        of the rect (inside counts as 0)."""
        img_dict = self.images[self.current_idx]
        best, best_dist = None, max_dist
        for patch in PATCHES:
            rect = self._effective_rect(img_dict, patch)
            if not rect:
                continue
            x0, y0, x1, y1 = self._rect_to_canvas(rect)
            dx = max(x0 - canvas_x, 0, canvas_x - x1)
            dy = max(y0 - canvas_y, 0, canvas_y - y1)
            d = (dx * dx + dy * dy) ** 0.5
            if d < best_dist:
                best, best_dist = patch, d
        return best

    def _patch_at(self, canvas_x, canvas_y, pad=2):
        """Patch whose effective rect contains the cursor (smallest on overlap),
        or None. Used to start a drag-move of that patch."""
        img_dict = self.images[self.current_idx]
        best, best_area = None, float("inf")
        for patch in PATCHES:
            rect = self._effective_rect(img_dict, patch)
            if not rect:
                continue
            x0, y0, x1, y1 = self._rect_to_canvas(rect)
            if x0 - pad <= canvas_x <= x1 + pad and y0 - pad <= canvas_y <= y1 + pad:
                area = max(1.0, (x1 - x0) * (y1 - y0))
                if area < best_area:
                    best, best_area = patch, area
        return best

    def _select_patch(self, patch):
        if patch in WB_NAMES and self.images \
                and self._is_bw(self.images[self.current_idx]):
            return                 # B&W: no colour controls to select
        self.selected_patch = patch
        self._update_info_from_selection()
        self._redraw_markers()
        self._reposition_inline_slider()

    def on_click(self, canvas_x, canvas_y):
        patch = self._find_nearest_patch(canvas_x, canvas_y)
        if patch is None:
            self._clear_selection()
            self._sync_item_list_selection()
            return
        self._select_patch(patch)

    def on_ctrl_click(self, canvas_x, canvas_y):
        """Place the selected (or nearest) patch window at the click point."""
        patch = self.selected_patch if self.selected_patch in PATCHES else None
        patch = patch or self._find_nearest_patch(
            canvas_x, canvas_y, max_dist=float("inf")) or "film_base"
        img_dict = self.images[self.current_idx]
        stem = img_dict["stem"]
        ix, iy = self._c2i(canvas_x, canvas_y)
        win = self._default_win(img_dict, patch)
        x = int(round(ix - win / 2))
        y = int(round(iy - win / 2))
        x = max(0, min(img_dict["width"] - win, x))
        y = max(0, min(img_dict["height"] - win, y))
        self.annotations[stem]["patch_corrections"][patch] = [x, y, win, win]
        self.selected_patch = patch
        self._auto_save(stem)
        self._redraw_markers()
        self._update_count_label()
        self._populate_items_list()
        self._update_info_from_selection()
        self._schedule_live_render()

    def on_scroll_override(self, event):
        """When a patch is selected, scroll RESIZES its window (center kept,
        scroll up = grow, Shift = 10px steps). Works for detected patches too:
        the first scroll seeds a correction from the detected rect, so the
        adjusted size lands in the annotations and the regression data."""
        if self.selected_patch is None:
            return False
        # wheels are edited by dragging the wheel widget, not by scrolling the
        # image — let the canvas zoom normally when one is selected
        if self.selected_patch in WB_NAMES:
            return False
        delta = 1 if event.delta > 0 else -1

        if self.selected_patch in PRINT_PARAMS:
            return self._adjust_print_param(self.selected_patch, delta,
                                            bool(event.shift))
        step = 10 if event.shift else 2

        img_dict = self.images[self.current_idx]
        stem = img_dict["stem"]

        if self.selected_patch == CROP_NAME:
            # scroll grows/shrinks the crop rect on all sides
            rect = self._crop_rect(img_dict) or self._auto_content_rect(img_dict)
            x, y, cw, ch = [int(v) for v in rect]
            d = delta * step
            x, y = x - d, y - d
            cw, ch = cw + 2 * d, ch + 2 * d
            x = max(0, x)
            y = max(0, y)
            cw = max(40, min(img_dict["width"] - x, cw))
            ch = max(40, min(img_dict["height"] - y, ch))
            self.annotations[stem]["crop_correction"] = [x, y, cw, ch]
            self._auto_save(stem)
            self._redraw_markers()
            self._update_count_label()
            self._populate_items_list()
            self._update_info_from_selection()
            self._schedule_live_render()
            return True

        rect = self._effective_rect(img_dict, self.selected_patch)
        if rect is None:
            return True   # nothing placed yet: Ctrl+Click first
        x, y, w, h = [int(v) for v in rect]

        # the film base (the only patch): grow/shrink ALL sides, keeping the
        # (possibly non-square) rectangle the user drew
        d = delta * step
        x, y = x - d, y - d
        w, h = w + 2 * d, h + 2 * d
        x = max(0, x)
        y = max(0, y)
        w = max(6, min(img_dict["width"] - x, w))
        h = max(6, min(img_dict["height"] - y, h))
        self.annotations[stem]["patch_corrections"]["film_base"] = [x, y, w, h]
        self._auto_save(stem)
        self._redraw_markers()
        self._update_count_label()
        self._populate_items_list()
        self._update_info_from_selection()
        self._schedule_live_render()
        return True

    def _adjust_print_param(self, name, delta, big):
        """Scroll on a selected print param: adjust its override with live
        preview. The first adjustment seeds the override from the applied
        value."""
        img_dict = self.images[self.current_idx]
        stem = img_dict["stem"]
        params = img_dict.get("params") or {}
        ann = self.annotations[stem]
        cur = ann["print_overrides"].get(name, params.get(name))
        if cur is None:
            return True
        step = PRINT_STEP[name][1 if big else 0]
        new_val = nm.clamp(float(cur) + delta * step, self._print_range(name))
        ann["print_overrides"][name] = new_val
        self._auto_save(stem)
        self._update_count_label()
        self._populate_items_list()        # repositions the inline slider
        if name == "offset":
            # sign(offset) drives the shadows-wheel orientation — re-sync so the
            # wheel adapts when the user edits offset across zero.
            self._sync_wheels()
        self._update_info_from_selection()
        self._schedule_live_render()
        return True

    # --- "brighter" / "darker" (black + exposure in unison) ----------------

    def _brighten_content_pixels(self, img_dict, lin):
        """Subsampled (N,3) float64 content pixels for the clip solve — the
        user's crop rect when present (the authoritative content area), else the
        auto border trim. Stride = auto_negadoctor.PRINT_TUNE_SUBSAMPLE_FRAC (the
        clip-check stride the trainers score with)."""
        import auto_negadoctor as anp
        h, w = lin.shape[:2]
        crop = self.annotations[img_dict["stem"]].get("crop_correction")
        if crop:
            x, y, cw, ch = [int(v) for v in crop]
            l, t = max(x, 0), max(y, 0)
            r, b = max(w - x - cw, 0), max(h - y - ch, 0)
        else:
            l, t, r, b = img_dict.get("border") or (0, 0, 0, 0)
        s = max(1, int(round(w * anp.PRINT_TUNE_SUBSAMPLE_FRAC)))
        region = np.asarray(lin[t:h - b:s, l:w - r:s], dtype=np.float64)
        if region.size == 0:
            region = np.asarray(lin, dtype=np.float64)
        return region.reshape(-1, 3)

    @staticmethod
    def _clip_fraction(params, content):
        out = nm.render_negadoctor(content, params)
        return float(np.mean((out >= CLIP_OUT_THR).any(axis=1)))

    @staticmethod
    def _high_pct(params, content):
        """The rendered highlight level: P99.9 of the per-pixel mean over the
        content (auto_negadoctor.HIGHLIGHT_PCT)."""
        import auto_negadoctor as anp
        out = nm.render_negadoctor(content, params)
        return float(np.percentile(out.mean(axis=1), anp.HIGHLIGHT_PCT))

    def _exposure_for_high_pct(self, params, content, target):
        """Exposure (in nm.EXPOSURE_RANGE) whose rendered high percentile equals
        `target`. The high percentile is monotonic increasing in exposure, so
        bisect; clamps to the range ends when target is unreachable."""
        lo, hi = nm.EXPOSURE_RANGE
        work = dict(params)

        def hp(e):
            work["exposure"] = e
            return self._high_pct(work, content)

        if hp(lo) >= target:
            return lo
        if hp(hi) <= target:
            return hi
        for _ in range(32):
            mid = 0.5 * (lo + hi)
            if hp(mid) < target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def _brighten(self, darker=False):
        """] / [: raise (or lower) paper black to lift (drop) midtones, then
        re-solve print exposure to hold the highlights at the level they were at
        before the move — the user's manual brighten move done in one keystroke.
        Holding the highlight level (P99.9) makes the result a function of black
        alone, so brighter-then-darker is exactly reversible. Stored as black +
        exposure print overrides, so X compares with default and C clears."""
        import auto_negadoctor as anp
        img_dict = self.images[self.current_idx]
        stem = img_dict["stem"]
        base = self._corrected_params(img_dict) or img_dict.get("params")
        lin = self._neg_lin(img_dict)
        if not base or lin is None:
            self._set_info_text("Brighter/darker needs the source negative and "
                                "params (none available for this frame).")
            return
        cur_black = float(base["black"])
        cur_exp = float(base["exposure"])
        step = -BRIGHTEN_BLACK_STEP if darker else BRIGHTEN_BLACK_STEP
        new_black = nm.clamp(cur_black + step, nm.BLACK_RANGE)
        if new_black == cur_black:
            edge = "minimum" if darker else "maximum"
            self._set_info_text(f"Paper black already at its {edge} "
                                f"({self._fmt_print('black', cur_black)}) — can't go "
                                f"{'darker' if darker else 'brighter'}.")
            return
        content = self._brighten_content_pixels(img_dict, lin)
        # the highlight level to preserve, measured BEFORE the black change
        target = self._high_pct(base, content)
        work = dict(base)
        work["black"] = new_black
        new_exp = self._exposure_for_high_pct(work, content, target)

        ann = self.annotations[stem]
        ann["print_overrides"]["black"] = new_black
        if abs(new_exp - cur_exp) > 1e-9:
            ann["print_overrides"]["exposure"] = new_exp
        self._auto_save(stem)
        self._update_count_label()
        self._populate_items_list()        # repositions the inline slider
        self._redraw_markers()
        self._schedule_live_render()

        work["exposure"] = new_exp
        clip = self._clip_fraction(work, content)
        self._set_info_text(
            f"{'Darker' if darker else 'Brighter'}: paper black "
            f"{self._fmt_print('black', cur_black)} → "
            f"{self._fmt_print('black', new_black)},  print exposure "
            f"{self._fmt_print('exposure', cur_exp)} → "
            f"{self._fmt_print('exposure', new_exp)}\n"
            f"  highlights held at P{anp.HIGHLIGHT_PCT:g}≈{target:.3f}, hard-clip "
            f"{clip * 100:.2f}% (budget {anp.CLIP_BUDGET * 100:.1f}%).  "
            f"Press ] / [ again to go further; select blk/pexp + C to clear.")

    # --- crop edge dragging (modal tool via the press/drag/release hooks) ---

    CROP_EDGE_GRAB_PX = 10   # canvas px tolerance for grabbing a crop edge

    def _crop_edge_at(self, canvas_x, canvas_y):
        """Edge name of the effective crop rect near the cursor, or None."""
        # No frame on screen (e.g. every frame errored, so the session is empty)
        # — nothing to grab. Guards a click on the blank canvas from an IndexError.
        if not self.images or not (0 <= self.current_idx < len(self.images)):
            return None
        img_dict = self.images[self.current_idx]
        rect = self._crop_rect(img_dict) or self._auto_content_rect(img_dict)
        # the edge as SEEN (top/left/… of the turned view)
        x0, y0, x1, y1 = self._rect_to_canvas(rect)
        tol = self.CROP_EDGE_GRAB_PX
        within_y = y0 - tol <= canvas_y <= y1 + tol
        within_x = x0 - tol <= canvas_x <= x1 + tol
        candidates = []
        if within_y:
            candidates += [("left", abs(canvas_x - x0)),
                           ("right", abs(canvas_x - x1))]
        if within_x:
            candidates += [("top", abs(canvas_y - y0)),
                           ("bottom", abs(canvas_y - y1))]
        candidates = [(e, d) for e, d in candidates if d <= tol]
        if not candidates:
            return None
        return min(candidates, key=lambda c: c[1])[0]

    def handle_press_override(self, event):
        """Grab a crop edge OR a patch rectangle to drag it.

        Crop-edge grab works in ANY mode (precise proximity to the rect edge,
        so it doesn't collide with patch clicks). A NON-Ctrl press INSIDE the
        film-base patch starts moving it (Ctrl
        stays reserved for Ctrl+Click place / Ctrl+drag zoom-to-rect). Dragging
        a detected patch records a correction at the moved spot; a press with no
        movement is treated as a plain select (on release)."""
        if not self.images or not (0 <= self.current_idx < len(self.images)):
            return False   # empty session (all frames errored): nothing to grab
        edge = self._crop_edge_at(event.x, event.y)
        if edge is not None:
            img_dict = self.images[self.current_idx]
            self._crop_drag_edge = edge
            # dragged in the VIEW's frame (the edge you see), stored unturned
            self._crop_drag_rect = self._view_rect(
                self._crop_rect(img_dict) or self._auto_content_rect(img_dict))
            self.selected_patch = CROP_NAME
            # the base class only routes B1-Motion to handle_drag_override when
            # drag_start is set, and it skips setting it for consumed presses
            self.drag_start = (event.x, event.y)
            return True
        if not event.ctrl:
            patch = self._patch_at(event.x, event.y)
            if patch is not None:
                img_dict = self.images[self.current_idx]
                rect = self._effective_rect(img_dict, patch)
                ix, iy = self._c2i(event.x, event.y)
                self.selected_patch = patch
                self._patch_drag = {"patch": patch, "ox": ix - rect[0],
                                    "oy": iy - rect[1], "w": int(rect[2]),
                                    "h": int(rect[3]), "moved": False}
                self.drag_start = (event.x, event.y)
                self._update_info_from_selection()
                self._redraw_markers()
                return True
        return False

    def handle_drag_override(self, event):
        pd = getattr(self, "_patch_drag", None)
        if pd:
            img_dict = self.images[self.current_idx]
            stem = img_dict["stem"]
            ix, iy = self._c2i(event.x, event.y)
            w, h = pd["w"], pd["h"]
            nx = max(0, min(img_dict["width"] - w, int(round(ix - pd["ox"]))))
            ny = max(0, min(img_dict["height"] - h, int(round(iy - pd["oy"]))))
            self.annotations[stem]["patch_corrections"][pd["patch"]] = [nx, ny, w, h]
            pd["moved"] = True
            self._redraw_markers()
            return True
        if not getattr(self, "_crop_drag_edge", None):
            return False
        img_dict = self.images[self.current_idx]
        stem = img_dict["stem"]
        # all in the VIEW's frame (the turned picture): the grabbed edge is the
        # one you see; the rect is stored back in the export's frame
        ix, iy = canvas_to_image(event.x, event.y,
                                 self.offset_x, self.offset_y, self.zoom)
        vw, vh = self.view_size(img_dict)
        x, y, cw, ch = self._crop_drag_rect
        x2, y2 = x + cw, y + ch
        min_sz = 40
        edge = self._crop_drag_edge
        if edge == "left":
            x = int(round(max(0, min(ix, x2 - min_sz))))
        elif edge == "right":
            x2 = int(round(min(vw, max(ix, x + min_sz))))
        elif edge == "top":
            y = int(round(max(0, min(iy, y2 - min_sz))))
        else:
            y2 = int(round(min(vh, max(iy, y + min_sz))))
        self._crop_drag_rect = [x, y, x2 - x, y2 - y]
        self.annotations[stem]["crop_correction"] = self._unview_rect(
            self._crop_drag_rect)
        self._redraw_markers()
        return True

    def handle_release_override(self, event):
        pd = getattr(self, "_patch_drag", None)
        if pd:
            self._patch_drag = None
            self.drag_start = None
            self.is_dragging = False
            if pd["moved"]:
                stem = self.images[self.current_idx]["stem"]
                self._auto_save(stem)
                self._update_count_label()
                self._populate_items_list()
                self._update_info_from_selection()
                self._schedule_live_render()
            else:
                # no movement: behaves like a plain click that selects the patch
                self._update_info_from_selection()
                self._sync_item_list_selection()
            return True
        if not getattr(self, "_crop_drag_edge", None):
            return False
        self._crop_drag_edge = None
        self.drag_start = None
        self.is_dragging = False
        stem = self.images[self.current_idx]["stem"]
        self._auto_save(stem)
        self._update_count_label()
        self._populate_items_list()
        self._update_info_from_selection()
        self._schedule_live_render()
        return True

    def on_rubber_band(self, ix1, iy1, ix2, iy2, additive):
        """A rubber-band drag defines a rectangle. When the FILM-BASE patch is
        selected (key 1) it draws the film-base SAMPLE rect — an arbitrary
        rectangle, not a square — so the user can mark the true unexposed strip
        (the algorithm's window/square can't follow a thin rebate or divider).
        Otherwise it defines the photo-content crop rect when "crop" is selected
        or the analysis-crop view (M) is active (a drag there used to be silently
        discarded unless crop was also selected)."""
        img_dict = self.images[self.current_idx]
        stem = img_dict["stem"]
        # the base hands over VIEW coordinates (the turned picture): back to
        # the export's frame
        t, W, H = self._turn_dims(img_dict)
        ix1, iy1 = ori.unmap_point(t, ix1, iy1, W, H)
        ix2, iy2 = ori.unmap_point(t, ix2, iy2, W, H)
        x0 = max(0, int(round(min(ix1, ix2))))
        y0 = max(0, int(round(min(iy1, iy2))))
        x1 = min(img_dict["width"], int(round(max(ix1, ix2))))
        y1 = min(img_dict["height"], int(round(max(iy1, iy2))))

        if self.selected_patch == "film_base":
            if x1 - x0 < 6 or y1 - y0 < 6:   # base strips are thin; small floor
                return
            self.annotations[stem]["patch_corrections"]["film_base"] = \
                [x0, y0, x1 - x0, y1 - y0]
            self._auto_save(stem)
            self._redraw_markers()
            self._update_count_label()
            self._populate_items_list()
            self._update_info_from_selection()
            self._schedule_live_render()
            return

        if self.selected_patch != CROP_NAME and self.mask_view == 0:
            return
        self.selected_patch = CROP_NAME
        if x1 - x0 < 40 or y1 - y0 < 40:
            return
        self.annotations[stem]["crop_correction"] = [x0, y0, x1 - x0, y1 - y0]
        self._auto_save(stem)
        self._redraw_markers()
        self._update_count_label()
        self._populate_items_list()
        self._update_info_from_selection()
        self._schedule_live_render()

    def _clear_correction(self):
        if self.selected_patch is None:
            return
        stem = self.images[self.current_idx]["stem"]
        ann = self.annotations[stem]
        if self.selected_patch == CROP_NAME:
            if ann.get("crop_correction"):
                ann["crop_correction"] = None
                self._auto_save(stem)
                self._redraw_markers()
                self._update_count_label()
                self._populate_items_list()
                self._schedule_live_render()
            self._update_info_from_selection()
            return
        if self.selected_patch in WB_NAMES:
            name = self.selected_patch
            if WB_NAME_OVR[name] in ann["wb_overrides"]:
                del ann["wb_overrides"][WB_NAME_OVR[name]]
                self._auto_save(stem)
                # snap the wheel marker back to the auto-found wb
                if getattr(self, "wheels", None):
                    wb = self._effective_wb(self.images[self.current_idx], name)
                    self.wheels[name].set_wb(wb)
                    self._update_wheel_readout(name, wb)
                    self._fill_wb_sliders(name, wb)
                self._update_count_label()
                self._populate_items_list()
                self._schedule_live_render()
            self._update_info_from_selection()
            return
        store = (ann["print_overrides"] if self.selected_patch in PRINT_PARAMS
                 else ann["patch_corrections"])
        if self.selected_patch in store:
            del store[self.selected_patch]
            self._auto_save(stem)
            if self.selected_patch == "offset":
                # back to the auto offset, possibly of the other sign: re-orient
                # the shadows wheel now, like every other offset edit does
                self._sync_wheels()
            self._redraw_markers()
            self._update_count_label()
            self._populate_items_list()      # repositions/updates inline slider
            self._schedule_live_render()
        self._update_info_from_selection()

    # ------------------------------------------------------------------
    # Info panel
    # ------------------------------------------------------------------

    def _fmt_rgb(self, rgb):
        if not rgb:
            return "n/a"
        return "(" + ", ".join(f"{v:.4f}" for v in rgb) + ")"

    def _fmt_dmin_pct(self, rgb):
        """Film base exactly as darktable's negadoctor 'D min' sliders: each
        channel clamped to the param range and shown as a percent (the module
        uses factor 100 + a '%' suffix on D min red/green/blue component)."""
        if not rgb:
            return "n/a"
        dmin = (nm.clamp(float(v), nm.DMIN_RANGE) for v in rgb)
        return ", ".join(f"{v * 100:.2f}%" for v in dmin)

    def _update_info_from_selection(self):
        if self.selected_patch is None:
            self._set_info_text(self.default_info_text())
            self._sync_item_list_selection()
            return
        img_dict = self.images[self.current_idx]
        ann = self.annotations[img_dict["stem"]]
        patch = self.selected_patch

        if patch == CROP_NAME:
            auto_rect = self._auto_content_rect(img_dict)
            crop = ann.get("crop_correction")
            lines = ["Crop: true photo-content area (audits holder detection)",
                     f"  auto (border trim), x,y,w,h as frac of frame: "
                     f"{self._fmt_rect(auto_rect, img_dict)}"]
            info = img_dict.get("crop_nn") or {}
            if self._nn_crop_active(img_dict):
                spread = info.get("spread_p10_p90") or []
                lines.append(f"  auto = NN crop model {info.get('model')}")
                if spread:
                    lines.append("  NN uncertainty (p10-p90 width, frac) L/T/R/B: "
                                 + " / ".join(f"{v:.3f}" for v in spread))
                special = [f"{n}: {src}" for n, src in
                           zip("LTRB", info.get("source") or []) if src != "nn"]
                if special:
                    lines.append("  edges: " + "; ".join(special))
                if info.get("fallback"):
                    lines.append(f"  {info['fallback']}")
            elif info:
                lines.append(f"  NN crop model {info.get('model')} NOT used: "
                             f"{info.get('error') or info.get('skipped')}")
            if crop:
                lines.append(f"  CORRECTED: {self._fmt_rect(crop, img_dict)}")
                lines.append("  Re-render recomputes percentiles, D_max, "
                             "black/exposure and the print tune inside it.")
                lines.append("  Drag an EDGE to adjust it, drag elsewhere to "
                             "redefine, scroll grows/shrinks, C clears.")
            else:
                lines.append("  Drag a rectangle around the actual photo "
                             "content, or grab an edge of the")
                lines.append("  auto rect; everything outside is treated as "
                             "holder/rejected.")
            self._set_info_text("\n".join(lines))
            self._sync_item_list_selection()
            return

        if patch in PRINT_PARAMS:
            params = img_dict.get("params") or {}
            applied = params.get(patch)
            override = ann["print_overrides"].get(patch)
            lo, hi = self._print_range(patch)
            rng = f"[{self._fmt_print(patch, lo)}, {self._fmt_print(patch, hi)}]"
            lines = [f"Print param: {PRINT_LABEL[patch]}",
                     f"  applied: {self._fmt_print(patch, applied)}   range {rng}"
                     if applied is not None else "  applied: n/a"]
            if override is not None:
                lines.append(f"  OVERRIDE: {self._fmt_print(patch, override)}  "
                             f"(was {self._fmt_print(patch, applied)})")
                lines.append("  Drag the slider or scroll (Shift=big step), "
                             "C clears, X compares with default.")
            else:
                lines.append("  Drag the slider or scroll to adjust with live "
                             "preview (Shift=big step).")
            self._set_info_text("\n".join(lines))
            self._sync_item_list_selection()
            return

        if patch in WB_NAMES:
            params = img_dict.get("params") or {}
            applied = params.get(WB_NAME_PARAM[patch])
            override = ann["wb_overrides"].get(WB_NAME_OVR[patch])
            lines = [f"Color wheel: {WB_NAME_LABEL[patch]}",
                     f"  auto (algorithm): {self._fmt_rgb(applied)}"]
            if override is not None:
                lines.append(f"  CHOSEN (wheel): {self._fmt_rgb(override)}")
                lines.append("  Drag the wheel to adjust (live preview), "
                             "C reverts to the auto value,")
                lines.append("  X compares with the default render.")
            else:
                lines.append("  Drag the wheel to set wb directly with live "
                             "preview (starts at the auto value).")
            self._set_info_text("\n".join(lines))
            self._sync_item_list_selection()
            return

        det = self._detected_rect(img_dict, patch)
        lines = [f"Patch: {patch.upper()}"]

        det_rgb = ((img_dict.get("film_base") or {}).get("local") or {}).get("rgb_linear")
        eff = self._effective_film_base_rgb(img_dict)
        if eff:
            lines.append(f"  D min (negadoctor): {self._fmt_dmin_pct(eff)}")

        # the film base is shown as darktable's D min (percent)
        def val(rgb):
            return f"D min {self._fmt_dmin_pct(rgb)}"

        if det:
            lines.append(f"  detected rect (x,y,w,h frac): "
                         f"{self._fmt_rect(det, img_dict)}  {val(det_rgb)}")
        else:
            lines.append("  not detected on this frame")

        corr = ann["patch_corrections"].get(patch)
        if corr:
            corr_rgb = self._neg_rgb_at(img_dict, corr)
            lines.append(f"  CORRECTED rect: {self._fmt_rect(corr, img_dict)}"
                         f"  {val(corr_rgb)}")
            lines.append("  Drag to move, scroll resizes, Ctrl+Click re-places, C clears.")
        else:
            lines.append("  Drag the patch to move it, or Ctrl+Click at the correct spot;")
            lines.append("  scroll then resizes it (a move/resize seeds the correction).")
        self._set_info_text("\n".join(lines))
        self._sync_item_list_selection()

    # ------------------------------------------------------------------
    # Item table hooks
    # ------------------------------------------------------------------

    def configure_item_tags(self, tree):
        tree.tag_configure("det",      foreground="#cccccc")
        tree.tag_configure("corr",     foreground="#00ddcc")
        tree.tag_configure("fallback", foreground="#ff8888")
        # the mouse wheel over the SELECTED print-param row steps it like the
        # slider below it (fine; Shift = coarse) — not only over the slider
        tree.on_row_wheel = self._on_item_row_wheel

    def item_panel_header_text(self):
        img = self.images[self.current_idx]
        ann = self.annotations[img["stem"]]
        crop = ", crop✓" if ann.get("crop_correction") else ""
        crop += ", turned✓" if ann.get("orientation") is not None else ""
        snap = ", snap✓" if self._snapshot_for_current() else ""
        if self._is_bw(img):       # B&W: only the film base + print + crop
            base = "1" if "film_base" in ann["patch_corrections"] else "0"
            return (f"B&W · {base}/1 base, "
                    f"{len(ann['print_overrides'])}/{len(PRINT_PARAMS)} print"
                    f"{crop}{snap}")
        base = "1" if "film_base" in ann["patch_corrections"] else "0"
        return (f"{base}/1 base, "
                f"{len(ann['wb_overrides'])}/2 wb, "
                f"{len(ann['print_overrides'])}/{len(PRINT_PARAMS)} print{crop}{snap}")

    def item_rows(self):
        img_dict = self.images[self.current_idx]
        ann = self.annotations[img_dict["stem"]]
        params = img_dict.get("params") or {}

        rows = []
        bw = self._is_bw(img_dict)
        for k, patch in enumerate(PATCHES):
            det = self._detected_rect(img_dict, patch)
            corr = ann["patch_corrections"].get(patch)
            has_note = bool(ann["patch_notes"].get(patch))
            # the film base as darktable's negadoctor D min (percent) — the value
            # the user compares against darktable, not the patch position (which
            # still lives in the info panel)
            base_rgb = ((img_dict.get("film_base") or {}).get("local")
                        or {}).get("rgb_linear")
            det_str = (self._fmt_dmin_pct(base_rgb) if base_rgb
                       else self._fmt_pos(det, img_dict))
            corr_str = (self._fmt_dmin_pct(self._neg_rgb_at(img_dict, corr))
                        if corr else "")
            tag = "corr" if corr else ("fallback" if not det else "det")
            rows.append({
                "iid": f"patch_{patch}",
                "values": (PATCH_SHORT[patch], det_str, "", corr_str,
                           "✎" if has_note else ""),
                "tag": tag,
                "name": patch,
                "sort": {"patch": k,
                         "det": det[0] if det else -1,
                         "fb": 0,
                         "corr": corr[0] if corr else -1,
                         "nt": 1 if has_note else 0},
            })
        for k, name in enumerate(PRINT_PARAMS):
            applied = params.get(name)
            override = ann["print_overrides"].get(name)
            has_note = bool(ann["patch_notes"].get(name))
            rows.append({
                "iid": f"print_{name}",
                "values": (PRINT_SHORT[name],
                           self._fmt_print(name, applied),
                           "",
                           self._fmt_print(name, override) if override is not None
                           else "",
                           "✎" if has_note else ""),
                "tag": "corr" if override is not None else "det",
                "name": name,
                "sort": {"patch": len(PATCHES) + k,
                         "det": applied if applied is not None else -1,
                         "fb": 0,
                         "corr": override if override is not None else -1,
                         "nt": 1 if has_note else 0},
            })
        for k, name in enumerate(() if bw else WB_NAMES):
            applied = params.get(WB_NAME_PARAM[name])
            override = ann["wb_overrides"].get(WB_NAME_OVR[name])
            has_note = bool(ann["patch_notes"].get(name))
            fmt = lambda v: f"{v[0]:.4f},{v[1]:.4f},{v[2]:.4f}"
            rows.append({
                "iid": name,
                "values": (WB_NAME_SHORT[name],
                           fmt(applied) if applied else "—", "",
                           fmt(override) if override else "",
                           "✎" if has_note else ""),
                "tag": "corr" if override else "det",
                "name": name,
                "sort": {"patch": len(PATCHES) + len(PRINT_PARAMS) + k,
                         "det": applied[0] if applied else -1,
                         "fb": 0,
                         "corr": override[0] if override else -1,
                         "nt": 1 if has_note else 0},
            })
        auto_rect = self._auto_content_rect(img_dict)
        crop = ann.get("crop_correction")
        has_note = bool(ann["patch_notes"].get(CROP_NAME))
        rows.append({
            "iid": "crop",
            "values": ("crop", self._fmt_rect(auto_rect, img_dict), "",
                       self._fmt_rect(crop, img_dict) if crop else "",
                       "✎" if has_note else ""),
            "tag": "corr" if crop else "det",
            "name": CROP_NAME,
            "sort": {"patch": len(PATCHES) + len(PRINT_PARAMS) + len(WB_NAMES),
                     "det": auto_rect[0], "fb": 0,
                     "corr": crop[0] if crop else -1,
                     "nt": 1 if has_note else 0},
        })
        return rows

    def is_row_currently_selected(self, row):
        return row["name"] == self.selected_patch

    def on_item_row_selected(self, row):
        self._select_patch(row["name"])

    def selected_row_iid(self):
        if self.selected_patch == CROP_NAME:
            return "crop"
        if self.selected_patch in WB_NAMES:
            return self.selected_patch
        if self.selected_patch in PRINT_PARAMS:
            return f"print_{self.selected_patch}"
        if self.selected_patch is not None:
            return f"patch_{self.selected_patch}"
        return None

    def selection_center(self):
        if self.selected_patch is None:
            return None
        img_dict = self.images[self.current_idx]
        if self.selected_patch == CROP_NAME:
            rect = self._crop_rect(img_dict) or self._auto_content_rect(img_dict)
        else:
            rect = self._effective_rect(img_dict, self.selected_patch)
        if not rect:
            return None
        return (rect[0] + rect[2] / 2, rect[1] + rect[3] / 2)

    # ------------------------------------------------------------------
    # Report generation
    # ------------------------------------------------------------------

    def report_title(self):
        return "AUTO NEGADOCTOR DEBUG REPORT"

    def report_constants_lines(self):
        constants = self.data.get("constants", {})
        lines = ["Detection constants at time of run:"]
        for key in sorted(constants):
            lines.append(f"  {key} = {constants[key]}")
        return lines

    def report_body_lines(self):
        lines = []
        corrected_by_patch = {p: 0 for p in PATCHES}
        overridden_by_param = {p: 0 for p in PRINT_PARAMS}
        wb_override_count = {n: 0 for n in WB_NAMES}
        crop_count = 0
        images_with_corrections = 0

        for img_dict in self.images:
            stem = img_dict["stem"]
            ann = self.annotations[stem]
            p = img_dict.get("params") or {}
            fb = img_dict.get("film_base") or {}
            corrections = ann["patch_corrections"]
            overrides = ann["print_overrides"]
            wb_overrides = ann["wb_overrides"]
            notes = ann["patch_notes"]

            lines.append("=" * 48)
            head = f"IMAGE: {stem}  ({img_dict['width']} x {img_dict['height']} px)"
            if fb.get("is_global_winner"):
                head += ("  [GLOBAL BASE SOURCE — user override]"
                         if fb.get("base_override") else "  [GLOBAL BASE WINNER]")
            lines.append(head)
            if p:
                lines.append(f"  D min={self._fmt_dmin_pct(p['Dmin'])}"
                             f"  D_max={p['D_max']:.3f}  offset={p['offset']:.3f}")
                lines.append(f"  wb_low=({p['wb_low'][0]:.4f},{p['wb_low'][1]:.4f},{p['wb_low'][2]:.4f})"
                             f"  wb_high=({p['wb_high'][0]:.4f},{p['wb_high'][1]:.4f},{p['wb_high'][2]:.4f})")
                lines.append(f"  paper black={self._fmt_print('black', p['black'])}"
                             f"  paper grade(gamma)={self._fmt_print('gamma', p['gamma'])}"
                             f"  paper gloss={self._fmt_print('soft_clip', p['soft_clip'])}"
                             f"  print exposure={self._fmt_print('exposure', p['exposure'])}")

            crop = ann.get("crop_correction")
            if (not corrections and not overrides and not wb_overrides
                    and not crop and not notes):
                lines.append("  No corrections — accepted.")
                lines.append("")
                continue

            if corrections or overrides or wb_overrides or crop:
                images_with_corrections += 1

            if crop:
                crop_count += 1
                auto_rect = self._auto_content_rect(img_dict)
                lines.append("")
                lines.append(f"  CROP CORRECTION (true content area, x,y,w,h "
                             f"as frac of frame): {self._fmt_rect(crop, img_dict)}")
                lines.append(f"    auto border-trim rect was: "
                             f"{self._fmt_rect(auto_rect, img_dict)}")

            if corrections:
                lines.append("")
                lines.append("  CORRECTED PATCHES (detected was wrong):")
                for patch in PATCHES:
                    if patch not in corrections:
                        continue
                    corrected_by_patch[patch] += 1
                    det = self._detected_rect(img_dict, patch)
                    corr = corrections[patch]
                    corr_rgb = self._neg_rgb_at(img_dict, corr)
                    line = (f"    {patch:<10} detected="
                            f"{self._fmt_rect(det, img_dict) if det else 'none'}"
                            f"  ->  corrected={self._fmt_rect(corr, img_dict)} (x,y,w,h frac)")
                    if corr_rgb:
                        line += (f"  D min {self._fmt_dmin_pct(corr_rgb)}"
                                 if patch == "film_base"
                                 else f"  neg RGB ({', '.join(f'{v:.4f}' for v in corr_rgb)})")
                    lines.append(line)
                    if det and (corr[2], corr[3]) != (det[2], det[3]):
                        W, H = img_dict["width"], img_dict["height"]
                        lines.append(f"      size changed {det[2]/W:.3f}x{det[3]/H:.3f}"
                                     f" -> {corr[2]/W:.3f}x{corr[3]/H:.3f} (frac)")

            if overrides:
                lines.append("")
                lines.append("  PRINT PARAM OVERRIDES (applied -> corrected):")
                for name in PRINT_PARAMS:
                    if name not in overrides:
                        continue
                    overridden_by_param[name] += 1
                    applied = p.get(name)
                    val = overrides[name]
                    if applied is not None:
                        lines.append(f"    {PRINT_LABEL[name]:<38} "
                                     f"{self._fmt_print(name, applied)} -> "
                                     f"{self._fmt_print(name, val)}")
                    else:
                        lines.append(f"    {PRINT_LABEL[name]:<38} -> "
                                     f"{self._fmt_print(name, val)}")

            if wb_overrides:
                lines.append("")
                lines.append("  WB WHEEL OVERRIDES (auto -> chosen) — tuning "
                             "ground truth:")
                for name in WB_NAMES:
                    key = WB_NAME_OVR[name]
                    if key not in wb_overrides:
                        continue
                    wb_override_count[name] += 1
                    chosen = wb_overrides[key]
                    applied = p.get(WB_NAME_PARAM[name])
                    line = (f"    {key:<10} chosen "
                            f"({', '.join(f'{v:.3f}' for v in chosen)})")
                    if applied:
                        line += (f"  vs auto "
                                 f"({', '.join(f'{v:.3f}' for v in applied)})")
                    lines.append(line)

            if notes:
                lines.append("")
                lines.append("  USER NOTES:")
                for key in PATCHES + PRINT_PARAMS + WB_NAMES + (CROP_NAME,):
                    if key in notes:
                        lines.append(f"    {key:<10} {notes[key]}")
            lines.append("")

        lines.append("=" * 48)
        lines.append("SUMMARY")
        lines.append(f"  Total corrected patches: {sum(corrected_by_patch.values())}")
        for patch in PATCHES:
            lines.append(f"    {patch:<10} {corrected_by_patch[patch]}")
        lines.append(f"  Total print overrides: {sum(overridden_by_param.values())}")
        for name in PRINT_PARAMS:
            lines.append(f"    {name:<10} {overridden_by_param[name]}")
        lines.append(f"  Total wb wheel overrides: {sum(wb_override_count.values())}")
        for name in WB_NAMES:
            lines.append(f"    {WB_NAME_OVR[name]:<10} {wb_override_count[name]}")
        lines.append(f"  Crop corrections: {crop_count}")
        lines.append(f"  Images with corrections: {images_with_corrections} / "
                     f"{len(self.images)}")
        lines.append("")
        return lines


# Alias for generic smoke drivers
DebugUI = NegadoctorDebugUI


def main():
    # Flags passed by auto_negadoctor.py. run_main reads argv[1] as the session
    # dir, so consume every flag (and --preset's value) out of argv first.
    #   --apply    : write applied_results.txt on close (annotate-apply flow)
    #   --run      : the UI runs the analysis itself on startup (progress popup)
    #   --preset N : run the first analysis under preset N (name or path)
    if "--apply" in sys.argv:
        NegadoctorDebugUI.apply_mode = True
        # apply-capable session => the close dialog decides apply / delete-temp.
        NegadoctorDebugUI.CLOSE_DIALOG = True
    if "--run" in sys.argv:
        NegadoctorDebugUI.run_mode = True
        NegadoctorDebugUI.ALLOW_EMPTY_SESSION = True   # populate progressively
    if "--choose-dir" in sys.argv:
        # pop a native folder picker (apply-from-folder flow); the session dir
        # is then the user's chosen ground-truth folder, not a positional arg.
        NegadoctorDebugUI.choose_dir = True
        # A saved ground-truth folder must never be deleted: grey out the
        # delete-temp checkbox (apply stays checked by default).
        NegadoctorDebugUI.CLOSE_DELETE_TEMP_ENABLED = False
    argv, skip = [], False
    for i, a in enumerate(sys.argv):
        if skip:
            skip = False
            continue
        if a == "--preset":
            NegadoctorDebugUI.start_preset = (sys.argv[i + 1]
                                              if i + 1 < len(sys.argv) else None)
            skip = True
        elif a.startswith("--preset="):
            NegadoctorDebugUI.start_preset = a.split("=", 1)[1]
        elif a == "--bw-mode":
            NegadoctorDebugUI.bw_mode = (sys.argv[i + 1]
                                         if i + 1 < len(sys.argv) else "auto")
            skip = True
        elif a.startswith("--bw-mode="):
            NegadoctorDebugUI.bw_mode = a.split("=", 1)[1]
        elif a in ("--apply", "--run", "--choose-dir"):
            continue
        else:
            argv.append(a)
    sys.argv = argv
    NegadoctorDebugUI.run_main(
        usage="Usage: debug_ui.py <session_dir> "
              "[--run] [--apply] [--choose-dir] "
              "[--preset NAME] [--bw-mode auto|on|off]")


if __name__ == "__main__":
    main()
