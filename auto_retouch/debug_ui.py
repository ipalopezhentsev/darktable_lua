"""
Debug UI for dust detection annotation.

Lets the user review detected spots and rejected candidates on each exported
image, mark false positives, and add missed dust points. Produces a
debug_report.txt readable by Claude Code for algorithm tuning.

Built on the shared viewer base in common/debug_ui_base.py; this file holds
everything dust-specific (marker rendering, hit-testing, annotation schema,
thread-draw mode, report content).

Usage:
    python debug_ui.py <export_dir>

Reads:  {export_dir}/{stem}_debug_spots.json  (per-image detection data)
Writes: {export_dir}/{stem}_annotations.json   (auto-saved per image)
        {export_dir}/debug_report.txt           (on window close)
"""

import sys
import math
import os
import copy
import json
import queue
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))   # repo root -> common
sys.path.insert(0, str(Path(__file__).parent))           # feature dir -> detect_dust

from common.debug_ui_base import (
    DebugUIBase, canvas_to_image, image_to_canvas, _point_to_path_dist,
    Var, ToolbarRow, label, set_fg, qfont)

from PySide6 import QtWidgets
from PySide6.QtCore import Qt


# Default full width of a hand-drawn missed thread, as a fraction of the
# frame's short side (was a fixed 8 px until 2026-12-11 — converted at the
# fixtures' ~3780 short side, so today's look is unchanged; a fixed pixel
# width drew relatively thinner threads on bigger exports). Scroll over a
# selected thread resizes it (_adjust_missed_stroke_width).
DEFAULT_MISSED_STROKE_WIDTH_FRAC = 0.0021


def _source_copy(path, src):
    """A thread's healing-source copy: its path moved by (source anchor −
    path[0]). darktable clones the whole stroke from one anchor, path[0]'s
    source, so this is the band the heal copies from — drawn dashed, and a
    click anywhere on it picks the source (as a dot's source circle does)."""
    dx = float(src[0]) - float(path[0][0])
    dy = float(src[1]) - float(path[0][1])
    return [[float(px) + dx, float(py) + dy] for px, py in path]


# Region "sensitivity boost" (Boost-region tool): the detection constants relaxed
# toward MORE detections when the user drags a rectangle over dust the detector
# missed. LOWER-is-more-sensitive gates are DIVIDED by the boost factor; caps that
# gate on a MAXIMUM are MULTIPLIED. Applied to a COPY of the effective cfg for ONE
# region re-detect only — never persisted to the frame's params.
#
# DELIBERATELY NOT relaxed: the detection THRESHOLD (NOISE_THRESHOLD_MULTIPLIER /
# MIN_ABSOLUTE_THRESHOLD) that decides the binary seeding both dots and strokes.
# Lowering it floods the binary — components merge into noise, so a thread STOPS
# being an elongated component and dots fragment; ×10 then found FEWER than ×3
# (non-monotonic, confusing). Dust a human can see almost always CROSSES the
# threshold already and was dropped by a precision GATE, so relaxing the gates
# (below) is the right lever: it makes the yield rise MONOTONICALLY with × for both
# dots and strokes. (Genuinely sub-threshold dust stays hand-add via Ctrl+click.)
#
# Dust-DOT acceptance gates (min-gates divided by ×).
BOOST_RELAX_DIV = (
    "MIN_SPOT_AREA_FRAC", "MIN_CONTRAST_TEXTURE_RATIO",
    "LARGE_SPOT_MIN_CONTRAST", "MIN_BRIGHTNESS_FRAC_SMALL",
    "MIN_BRIGHTNESS_FRAC_LARGE", "ML_POSTFILTER_THRESHOLD",
)
BOOST_RELAX_MUL = (
    "MAX_LOCAL_TEXTURE_SMALL", "MAX_LOCAL_TEXTURE_LARGE",
    "MAX_NEARBY_ACCEPTED", "MAX_SPOTS",
)
# Thread / scratch (stroke) detection has its OWN gates, independent of the dust-dot
# ones — so a boost must relax them too or a missed thread can never surface no
# matter the ×. Same convention: min-gates divided, max-caps multiplied.
BOOST_STROKE_DIV = (
    "STROKE_MIN_LENGTH_FRAC", "STROKE_MIN_ELONGATION", "STROKE_MIN_WIDTH_FRAC",
    "STROKE_MIN_BRIGHTNESS_FRAC", "STROKE_RIDGE_MIN_CONTRAST",
    "STROKE_MIN_RIDGE_DROP", "STROKE_MIN_CRISPNESS",
)
BOOST_STROKE_MUL = (
    "STROKE_MAX_WIDTH_FRAC", "STROKE_MAX_FILL_RATIO", "STROKE_MAX_BAND_TEXTURE",
    "STROKE_MAX_CONTEXT_TEXTURE", "STROKE_MAX_EXCESS_SAT", "STROKE_MAX_SIDE_ASYMMETRY",
)
# Ceilings after multiplying: MAX_SPOTS ≤ darktable's 300 mask forms; a fill ratio
# is a fraction of a bbox, so keep it below 1 (×boost would otherwise pass 1.0 and
# make every blob a "stroke"). Floors after dividing: keep the elongation gate a
# real LINE test (a near-round blob is not a thread) even at a high ×.
BOOST_CAP = {"MAX_SPOTS": 300, "STROKE_MAX_FILL_RATIO": 0.95}
BOOST_FLOOR = {"STROKE_MIN_ELONGATION": 1.8}

# Auto-boost: when the × field is empty / "auto", the region is re-detected at
# these ESCALATING levels and the search stops at the FIRST level that yields a new
# spot — the minimal boost that reveals something (fewest false positives). The user
# drew the rectangle because they can SEE dust there, so "find *something*" is the
# right contract. Geometric so a handful of ~1s region detects spans a wide range
# (up to ×256 for very faint dust — the sweep stops as soon as anything appears).
# 'Detect with:' entry of a session opened with saved detections: shows them
# again (no detection) — what the window showed when it opened
SAVED_PRESET = "(as saved)"

# A re-detect matched to a saved ground-truth frame's approved picture brush
# by brush (_gt_keep_approved: the whole frame in the Brushes mode — Ground
# truth → Re-detect keeps the approved result by —, in the default Healed
# picture mode the regions whose healed picture differs, retouch_gt.
# same_picture): two brushes of one kind whose radii differ by at most
# this fraction of the larger one, and whose centre / thread path / healing
# source lie within this fraction of that radius, are the SAME brush — the new
# detection stays as detected, no override. Why (2026-12-10):
# roll 2512-2601-1's June baseline floored brushes at a fixed size (before
# the resolution-free conversion), today's floor is MIN_BRUSH_FRAC (0.132%) of
# the short side — on its frames −2.0%..+0.3% of the radius (≤ 0.003% of the
# short side: nothing a heal shows), so every re-detect turned up to 308
# floor dots blue "RADIUS CORRECTED: 5.0px (detected: 5.0px)". A mouse-wheel
# resize step is 10%, so a real edit is never this small. (DSC_0024 /
# DSC_0036, much smaller crops, differ by −29%: a real change, still shown.)
# The positions: its threads' sources were saved rounded (≤ 0.001% of the
# short side off today's); a real source drag moves it far more.
GT_SAME_BRUSH_REL = 0.03


def _two_sizes(a, b):
    """Two sizes as text with the fewest decimals (1..3) that tell them apart —
    a correction must never read '5.0 (detected: 5.0)'."""
    for d in (1, 2, 3):
        sa, sb = f"{a:.{d}f}", f"{b:.{d}f}"
        if sa != sb:
            break
    return sa, sb

BOOST_AUTO_LEVELS = (2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0,
                     48.0, 64.0, 96.0, 128.0, 192.0, 256.0)


def _coerce_param(name, value):
    """Coerce a param-override value to its tuning type (mirrors schema._coerce):
    bool / int / tuple-of-floats / str / float, keyed by the tuning field-type
    sets."""
    import tuning
    if name in tuning.STR_FIELDS:       # e.g. DOT_NN_MODEL ("" = none)
        return str(value).strip()
    if name in tuning.BOOL_FIELDS:
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)
    if name in tuning.INT_FIELDS:
        return int(round(float(value)))
    if name in tuning.TUPLE_FIELDS:
        if isinstance(value, str):
            parts = [p for p in value.replace(",", " ").split() if p]
        else:
            parts = list(value)
        return tuple(float(p) for p in parts)
    return float(value)


def _params_json_safe(overrides):
    """Make a param_overrides dict JSON-serializable (tuples -> lists)."""
    out = {}
    for k, v in overrides.items():
        out[k] = list(v) if isinstance(v, tuple) else v
    return out


class DustDebugUI(DebugUIBase):
    WINDOW_TITLE = "Dust Detection Debug UI"
    EMPTY_SESSION_MESSAGE = "No *_debug_spots.json files found in:"
    ITEM_PANEL_TITLE = "Spots:"
    CENTER_BUTTON_TEXT = "Center on spot"
    ITEM_COLS    = ("idx", "cx", "cy", "r", "ctr", "tex", "fp", "nt")
    ITEM_HEADERS = {"idx": "#",   "cx": "cx",  "cy": "cy",
                    "r":   "r",   "ctr": "ctr", "tex": "tex", "fp": "FP",
                    "nt": "✎"}
    ITEM_WIDTHS  = {"idx": 30, "cx": 46, "cy": 46,
                    "r":  30, "ctr": 40, "tex": 36, "fp": 24, "nt": 22}
    ITEM_ANCHORS = {"fp": "center", "nt": "center"}
    NOTE_COLUMN  = "nt"
    SHOW_BOTTOM_BUTTONS = False     # actions live on the menu bar + toolbar
    # Wider right panel by default so the detection-params table (Param/Value/Base
    # + scrollbar) fits without dragging the splitter (base default 230 is too
    # narrow and _reflow_panes uses it as the floor).
    ITEM_PANEL_WIDTH = 360

    # Apply-from-folder (--apply): on close, write dust_results.txt from the FINAL
    # spot set per frame (detected − false_positives + missed_dust + missed_strokes)
    # so the Lua side can heal the user's annotated set into the XMPs.
    apply_mode = False

    # Edit-existing-retouch / import-GT (--import-gt): seed each frame's existing
    # film-dust retouch (decoded from its source XMP) as missed_dust/missed_strokes
    # annotations over the fresh detection, and on close report which frames the
    # user actually changed (import_changed.txt) so Lua only re-writes those.
    import_gt = False

    # ------------------------------------------------------------------
    # Session / annotation lifecycle
    # ------------------------------------------------------------------

    def load_session(self, session_dir):
        import detect_dust
        self._session_dir = session_dir
        # Import-GT: write seed {stem}_annotations.json (+ import_baseline.json)
        # BEFORE the run-mode detection streams in — _poll_bg_detect then loads
        # them via _load_existing_annotations_for as each frame finalizes.
        # Baseline for the "did the user actually edit?" check is NOT the decoded
        # import — it's the INITIAL committed set (fresh detection + seeded imports),
        # captured per frame in _poll_bg_detect after detection lands. Otherwise a
        # frame where detection merely ADDS spots (which the user didn't touch)
        # would be flagged changed and get re-applied on a no-op close.
        # That rule is only for frames darktable ALREADY retouches: a frame with
        # no film-dust retouch in darktable (_import_unretouched) is written on
        # apply even untouched — everything on screen is new to darktable, and
        # untouched = approved (import_retouch.needs_apply).
        self._import_baseline = {}
        self._import_unretouched = set()
        if self.import_gt:
            try:
                import import_retouch
                seeded = import_retouch.seed_import_annotations(session_dir)
                print(f"Import-GT: seeded {len(seeded)} frame(s) from existing retouch")
                self._import_unretouched = import_retouch.unretouched_stems(session_dir)
                print(f"Import-GT: {len(self._import_unretouched)} frame(s) have no "
                      f"film-dust retouch in darktable yet")
            except Exception as e:   # pragma: no cover - defensive
                print(f"Import-GT seeding failed: {e}")
        images, constants = detect_dust.load_debug_spots_dir(session_dir)
        self._run_mode = False
        # A `--review` session dir starts with ONLY review_meta.json (no frames):
        # the first roll is built in-window at startup, like a roll switch. Allow
        # the empty session so the window opens immediately (don't treat as run mode).
        if not images and (Path(session_dir) / "review_meta.json").exists():
            self.ALLOW_EMPTY_SESSION = True
            self.sensor_mode = False
            return [], constants
        if not images:
            # No precomputed debug_spots.json — the export dir / roll folder has
            # only JPGs. Build minimal img_dicts and let the UI RUN DETECTION ITSELF
            # (background pool, streaming + progress overlay) so the window opens
            # immediately instead of after the whole batch. Drives the darktable
            # Debug action, the preset combo, and `run_calibration.py --review`.
            images = self._images_from_dir(session_dir)
            self._run_mode = bool(images)
        # Resolve each frame's source JPG when the stored image_path is dead (a
        # saved ground-truth folder: the temp path is gone and the roll's JPGs
        # live in the session dir or one level up at the roll root). Keeps display,
        # re-detect and missed-dust source recommendation working from a folder.
        sd = Path(session_dir)
        # a working copy of a saved session (temp folder): the JPEGs are in the
        # saved session's roll folder
        src = getattr(self, "_gt_source", None)
        dirs = [sd, sd.parent] + ([src, src.parent] if src is not None else [])
        for img in images:
            p = img.get("image_path")
            if p and os.path.isfile(p):
                continue
            stem = img.get("stem")
            for cand in (dd / f"{stem}{ext}" for dd in dirs for ext in (".jpg", ".jpeg")):
                if cand.is_file():
                    img["image_path"] = str(cand)
                    break
        # Sensor-dust sessions reuse this UI wholesale (sensor spots are dot
        # spots in the same dict format); only title and report wording differ.
        self.sensor_mode = bool(images and images[0].get("mode") == "sensor")
        # the detections the session was saved with: 'Detect with: (as saved)'
        # shows them again without detecting
        if not self._run_mode:
            for img in images:
                img["_detected_with"] = SAVED_PRESET
                img["_saved_detection"] = copy.deepcopy(
                    (img.get("detected") or [], img.get("rejected") or []))
        return images, constants

    def _window_base_title(self):
        # Sensor-dust sessions reuse this UI wholesale; only the title + report
        # wording differ. The mode prefix (Calib. review / Correction) is added
        # on top by the base. A saved ground-truth session names its roll.
        if getattr(self, "sensor_mode", False):
            return "Sensor Dust Debug UI"
        src = getattr(self, "_gt_source", None)
        if src is not None:
            return (f"{src.parent.name} · {src.name} (read-only: Save as new to keep "
                    f"edits) — {self.WINDOW_TITLE}")
        return self.WINDOW_TITLE

    def _folder_file(self, name):
        """A roll-level file (transform_params.txt, source_paths.txt) of this
        window's folder: the session folder's own, else — for a saved
        ground-truth session, whose working copy holds only the frames' files —
        the saved session's, then its roll folder's. None when there is none."""
        dirs = [Path(getattr(self, "_session_dir", None) or self.session_dir)]
        src = getattr(self, "_gt_source", None)
        if src is not None:
            dirs += [src, src.parent]
        return next((str(d / name) for d in dirs if (d / name).is_file()), None)

    def handoff_dir(self):
        """darktable's hand-off files (dust_results.txt, close_choices.txt,
        import_changed.txt) go where its Lua reads them: the chosen folder
        itself — not the working copy, nor the session a Save as new made
        meanwhile (no ground truth; git ignores them under fixtures/)."""
        src = getattr(self, "_gt_opened", None)
        return str(src) if src is not None else self.session_dir

    # ------------------------------------------------------------------
    # Apply-from-folder: final spot set + dust_results.txt on close
    # ------------------------------------------------------------------

    def _final_spots_for_apply(self, img_dict):
        """The healing spot set to APPLY for this frame: detected spots minus
        false_positives (with the user's radius / source / path overrides) PLUS
        hand-added missed_dust and missed_strokes turned into healable spots."""
        import detect_dust
        stem = img_dict["stem"]
        ann = self.annotations.get(stem) or {}
        detected = img_dict.get("detected") or []
        fp = ann.get("false_positives") or set()
        radius_ov = ann.get("radius_overrides") or {}
        source_ov = ann.get("source_overrides") or {}
        path_ov = ann.get("path_overrides") or {}

        spots = []
        for i, s in enumerate(detected):
            if i in fp:
                continue
            sp = dict(s)
            if i in radius_ov:
                sp["brush_radius_px"] = float(radius_ov[i])
            if i in source_ov:
                sp["src_cx"], sp["src_cy"] = float(source_ov[i][0]), float(source_ov[i][1])
            if sp.get("kind") == "stroke" and i in path_ov:
                sp["path"] = [[float(p[0]), float(p[1])] for p in path_ov[i]]
            spots.append(sp)

        # the source buffers (a full-frame pass) only for a hand-added dust that
        # still needs its radius or healing source found — a seeded one has both
        min_dim = min(img_dict.get("width") or 0, img_dict.get("height") or 0)
        buffers = None
        for md in ann.get("missed_dust") or []:
            if buffers is None and (md.get("brush_radius_px") is None
                                    or md.get("src_cx") is None or md.get("src_cy") is None):
                buffers = self._source_buffers_for(img_dict)
            spots.append(detect_dust.missed_dust_to_spot(md, detected, buffers,
                                                         min_dim=min_dim or None))

        for ms in ann.get("missed_strokes") or []:
            sp = detect_dust.missed_stroke_to_spot(ms, min_dim)
            if sp:
                spots.append(sp)
        return spots

    def write_apply_results(self):
        """Write dust_results.txt for the Lua apply step: the FINAL spot set per
        frame healed via generate_xmp_data_for_spots (using the folder's
        transform_params.txt for flip/crop/ashift). Mirrors write_dust_results'
        results tuple shape."""
        import detect_dust
        # where Lua reads the results; the transforms come from the roll folder
        # when the folder is a saved ground-truth session (its session folder
        # holds no transform_params.txt — every frame would heal as unflipped /
        # uncropped)
        session_dir = self.handoff_dir()
        tp = self._folder_file("transform_params.txt")
        if tp is None:
            print("WARNING: no transform_params.txt — healing every frame as "
                  "neither turned nor cropped")
        transforms = detect_dust.parse_transform_params(tp) if tp else {}
        results = []
        changed = []          # import-GT: stems Lua must (re)write (needs_apply)
        baseline = getattr(self, "_import_baseline", None) or {}
        unretouched = getattr(self, "_import_unretouched", None) or set()
        for img_dict in self.images:
            stem = img_dict["stem"]
            w, h = img_dict.get("width"), img_dict.get("height")
            spots = self._final_spots_for_apply(img_dict)
            xmp_data = None
            if spots and w and h:
                t = transforms.get(stem, {"flip": 0, "crop": (0.0, 0.0, 1.0, 1.0),
                                          "ashift": None})
                xmp_data = detect_dust.generate_xmp_data_for_spots(
                    spots, w, h, flip=t["flip"], crop=t["crop"],
                    ashift_params=t.get("ashift"))
            results.append((stem, spots, img_dict.get("rejected") or [],
                            (w, h), None, xmp_data))
            if self.import_gt:
                import import_retouch
                min_dim = min(w or 0, h or 0)
                if import_retouch.needs_apply(baseline.get(stem), spots, min_dim,
                                              stem not in unretouched):
                    changed.append(stem)
        results.sort(key=lambda r: r[0])
        path = detect_dust.write_dust_results(results, session_dir)
        print(f"Apply results written to: {path} "
              f"({sum(1 for r in results if r[1])} frame(s) with spots)")
        if self.import_gt:
            # Lua re-writes (disable prior dust instances + add new) ONLY these.
            with open(os.path.join(session_dir, "import_changed.txt"), "w") as f:
                for stem in sorted(changed):
                    f.write(stem + "\n")
            print(f"Import-GT: {len(changed)} frame(s) to write into darktable "
                  f"(edited, or new to darktable)")

    def _on_close(self):
        # A saved ground-truth session is read-only: unsaved edits are kept only
        # by "Save as new …" — ask (Cancel returns to the window). The base then
        # pops the close dialog (when CLOSE_DIALOG) and calls
        # write_apply_results() only if the user chose apply.
        if self._gt_work is not None and self.images:
            self._auto_save(self.images[self.current_idx]["stem"])
            if self._gt_changed():
                choice = self._ask_unsaved_gt()
                if choice == "cancel":
                    return
                if choice == "save" and not self._save_as_new_gt_session():
                    return
        super()._on_close()
        if not self.alive and self._gt_work is not None:
            from common import gt_store as gs
            gs.discard_working_copy(self._gt_work)

    def _images_from_dir(self, session_dir):
        """Minimal img_dicts from a directory of JPGs (no debug_spots.json). Each is
        flagged `_detect_pending` so detection runs lazily when the frame is shown."""
        from PIL import Image
        out = []
        d = Path(session_dir)
        for p in sorted(d.glob("*.jpg")) + sorted(d.glob("*.jpeg")):
            try:
                with Image.open(p) as im:
                    w, h = im.size
            except Exception:
                continue
            out.append({"stem": p.stem, "image_path": str(p),
                        "width": int(w), "height": int(h),
                        "detected": [], "rejected": [], "_detect_pending": True})
        return out

    def new_annotation_state(self, img_dict):
        return {
            "false_positives": set(),
            "missed_dust": [],
            "source_overrides": {},   # {spot_idx: (src_cx, src_cy)}
            "radius_overrides": {},   # {spot_idx: corrected_radius_px}
            "path_overrides": {},     # {spot_idx: [[x,y],...]} edited stroke centerlines
            "missed_strokes": [],     # [{"path":[[x,y],...], "stroke_width_px":w}] hand-drawn threads
            "spot_notes": {},         # {spot_idx: str} user text notes on detected spots
            "source_mismatches": [],  # list from quality test diff sessions
            "radius_mismatches": [],  # list from quality test diff sessions
            "param_overrides": {},    # {TUNING_NAME: value} per-frame detection-param edits
        }

    def serialize_annotations(self, stem):
        ann = self.annotations[stem]
        img_dict = next((d for d in self.images if d["stem"] == stem), None)
        detected = img_dict.get("detected") or [] if img_dict else []

        fp_list = []
        for idx in sorted(ann["false_positives"]):
            if idx < len(detected):
                fp_list.append(detected[idx])

        # Serialize source_overrides as list of {spot_idx, src_cx, src_cy}
        src_overrides_list = [
            {"spot_idx": k, "src_cx": float(v[0]), "src_cy": float(v[1])}
            for k, v in sorted(ann.get("source_overrides", {}).items())
        ]

        # Serialize radius_overrides as list of {spot_idx, corrected_radius_px}
        radius_overrides_list = [
            {"spot_idx": k, "corrected_radius_px": float(v)}
            for k, v in sorted(ann.get("radius_overrides", {}).items())
        ]

        # Serialize path_overrides (edited stroke centerlines) as list of {spot_idx, path}
        path_overrides_list = [
            {"spot_idx": k, "path": [[float(p[0]), float(p[1])] for p in v]}
            for k, v in sorted(ann.get("path_overrides", {}).items())
        ]

        # Serialize spot_notes as list of {spot_idx, cx, cy, note} — coords
        # included so the notes stay interpretable without the session JSON
        spot_notes_list = []
        for k, v in sorted(ann.get("spot_notes", {}).items()):
            entry = {"spot_idx": k, "note": v}
            if k < len(detected):
                entry["cx"] = detected[k]["cx"]
                entry["cy"] = detected[k]["cy"]
            spot_notes_list.append(entry)

        out = {
            "stem": stem,
            "false_positives": fp_list,
            "missed_dust": ann["missed_dust"],
            "missed_strokes": ann.get("missed_strokes", []),
            "source_overrides": src_overrides_list,
            "radius_overrides": radius_overrides_list,
            "path_overrides": path_overrides_list,
            "spot_notes": spot_notes_list,
            "source_mismatches": ann.get("source_mismatches", []),
            "radius_mismatches": ann.get("radius_mismatches", []),
            "param_overrides": _params_json_safe(ann.get("param_overrides", {})),
        }
        # what the screen shows = the brushes darktable gets on apply: the
        # ground truth calibration scores against (retouch_gt)
        rec = self._shown_record(img_dict) if img_dict else None
        if rec is not None:
            out["shown"] = rec
        return out

    def _shown_record(self, img_dict):
        """retouch_gt.shown_record of the frame's final spot set, or None while
        its detection is pending (or it has no size)."""
        if img_dict.get("_detect_pending") or not img_dict.get("width") \
                or not img_dict.get("height") or img_dict["stem"] not in self.annotations:
            return None
        import retouch_gt
        return retouch_gt.shown_record(self._final_spots_for_apply(img_dict),
                                       img_dict["width"], img_dict["height"])

    def _shown_records(self):
        """{stem: shown record} of every frame (the GT save writes them)."""
        out = {}
        for img in self.images:
            if img["stem"] not in self.annotations:
                self.annotations[img["stem"]] = self.new_annotation_state(img)
            rec = self._shown_record(img)
            if rec is not None:
                out[img["stem"]] = rec
        return out

    def deserialize_annotations(self, img_dict, data):
        stem = img_dict["stem"]
        detected = img_dict.get("detected") or []
        # Rebuild false_positives as set of indices by matching cx/cy
        fp_indices = set()
        for fp in data.get("false_positives", []):
            for i, spot in enumerate(detected):
                if abs(spot["cx"] - fp["cx"]) < 0.5 and abs(spot["cy"] - fp["cy"]) < 0.5:
                    fp_indices.add(i)
                    break
        self.annotations[stem]["false_positives"] = fp_indices
        self.annotations[stem]["missed_dust"] = data.get("missed_dust", [])
        self.annotations[stem]["missed_strokes"] = data.get("missed_strokes", [])
        # Restore source overrides: list of {spot_idx, src_cx, src_cy}
        src_overrides = {}
        for entry in data.get("source_overrides", []):
            try:
                src_overrides[int(entry["spot_idx"])] = (
                    float(entry["src_cx"]), float(entry["src_cy"]))
            except (KeyError, ValueError, TypeError):
                pass
        self.annotations[stem]["source_overrides"] = src_overrides
        # Restore radius overrides: list of {spot_idx, corrected_radius_px}
        radius_overrides = {}
        for entry in data.get("radius_overrides", []):
            try:
                radius_overrides[int(entry["spot_idx"])] = float(entry["corrected_radius_px"])
            except (KeyError, ValueError, TypeError):
                pass
        self.annotations[stem]["radius_overrides"] = radius_overrides
        # Restore stroke path overrides: list of {spot_idx, path}
        path_overrides = {}
        for entry in data.get("path_overrides", []):
            try:
                path_overrides[int(entry["spot_idx"])] = [
                    [float(p[0]), float(p[1])] for p in entry["path"]]
            except (KeyError, ValueError, TypeError):
                pass
        self.annotations[stem]["path_overrides"] = path_overrides
        # Restore spot notes: list of {spot_idx, note}
        spot_notes = {}
        for entry in data.get("spot_notes", []):
            try:
                spot_notes[int(entry["spot_idx"])] = str(entry["note"])
            except (KeyError, ValueError, TypeError):
                pass
        self.annotations[stem]["spot_notes"] = spot_notes
        # Load source/radius mismatches from quality test diff sessions
        self.annotations[stem]["source_mismatches"] = data.get("source_mismatches", [])
        self.annotations[stem]["radius_mismatches"] = data.get("radius_mismatches", [])
        # Per-frame detection-param overrides (coerced to their tuning types).
        overrides = {}
        for name, val in (data.get("param_overrides") or {}).items():
            try:
                overrides[name] = _coerce_param(name, val)
            except (ValueError, TypeError):
                pass
        self.annotations[stem]["param_overrides"] = overrides

    # ------------------------------------------------------------------
    # Selection state
    # ------------------------------------------------------------------

    # Calibration-review source cycle order (R steps through these): the session's
    # FITTED detection -> the user's GT annotation -> the LIVE preset's detection.
    REVIEW_CYCLE = ("fitted", "gt", "live")

    def init_selection_state(self):
        self.selected_detected = set()   # set of int (detected spot indices)
        self.selected_rejected = set()   # set of int (rejected candidate indices)
        self.selected_missed = set()     # set of int (indices into missed_dust list)
        self.selected_source = None      # int or None: spot index whose source is selected
        self.selected_keypoint = None    # (spot_idx, kp_idx) or None: selected stroke key point
        self.selected_missed_stroke = None  # int or None: index into missed_strokes
        self.selected_missed_source = None  # int or None: missed-dust index whose source is selected
        self._missed_src_drag = None        # int or None: missed-dust whose source is being dragged
        self.selected_missed_stroke_source = None  # int or None: missed-thread whose source is selected
        self._missed_stroke_src_drag = None        # int or None: missed-thread source being dragged
        self._src_grab = None   # (anchor − press point) of the source being dragged
        # Lazily-computed {stem: (img_lab, L_f32, local_std, w, h)} for recommending
        # a healing source for a hand-added missed dust (prepare_source_buffers).
        self._missed_buffers = {}
        # {stem: set(spot_idx)} — detected spots whose source_override was set by
        # AUTO-recompute (radius change), not by a manual move. Lets a later radius
        # change re-recompute the source while still leaving a hand-placed source
        # untouched. In-memory only: a source loaded from disk counts as manual.
        self._auto_source = {}

        # Visibility toggles — now View-menu checkbuttons (were left-panel
        # checkboxes). Created here (before the UI is built) so the menu can bind
        # to them.
        self.show_rejected_var = Var(False)
        # Show/hide the two object GROUPS: algo-detected spots vs the ones loaded
        # from an existing edit (imported/hand-added missed dust + threads). Both
        # on by default; toggled from the View menu + toolbar (no keyboard shortcut
        # so nothing already bound is clobbered).
        self.show_detected_var = Var(True)
        self.show_missed_var = Var(True)
        # Healed preview (V): the canvas shows the frame healed with exactly the
        # brushes darktable gets on apply (heal_render, darktable's heal) instead
        # of the original — re-healed in the background after every change.
        self.heal_preview_var = Var(False)
        self._heal_view = None       # (stem, brush key, PIL) the last healed frame
        self._heal_base = None       # (stem, id(pil), uint8 RGB array) its pixels
        self._heal_wanted = None     # (stem, brush key, spots) to heal next
        self._heal_running = None    # (stem, brush key) on the worker now
        self._heal_job = None
        self._heal_error = None
        self._heal_q = queue.Queue()

        # Thread-draw mode: click to place centerline points for a missed thread
        self.thread_draw_mode = False
        self.thread_draw_points = []     # list of [x,y] image coords (in-progress)

        # Boost-region mode: drag a rectangle over dust the detector missed and
        # re-detect THERE with raised sensitivity (see _boost_detect_region).
        # `_boost_drag_active` marks the in-progress rectangle drag WE own, so a
        # Ctrl+drag zoom (which stays with the base) isn't mistaken for it.
        self.boost_region_mode = False
        self._boost_drag_active = False
        # Which flavour of the armed tool: False = manual (× field), True = AUTO
        # (escalate until the region yields something). Set by whichever button /
        # menu item armed it, so auto is one click — no need to type "auto".
        self._boost_auto = False

        # Calibration review (run_calibration.py --review): each frame carries a
        # review={"fitted":{detected,rejected}, "gt"?:{…}, "live":{…}} payload + a
        # review_kind. R CYCLES the active source in place — instant, all were
        # precomputed — exactly like auto_negadoctor. PERSISTS across frames.
        # GT = the user's annotation (corrected output); live = the currently-
        # selected preset's detection (default.json default, tracks the dropdown).
        imgs = getattr(self, "images", None) or []
        # Calibration review is driven by review_meta.json (calibration session dir
        # + roll list), present EVEN with no frames loaded — the first roll is built
        # IN-WINDOW at startup (same path as a roll switch), so the UI opens at once
        # instead of blocking on the build. (Legacy pre-built sessions also carry
        # per-frame `review` payloads.)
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
        self.review_mode = (any(im.get("review") for im in imgs)
                            or bool(meta and self._review_rolls))
        self.review_source = "fitted"    # one of REVIEW_CYCLE
        # Which preset the "live" R-source reflects (the 'Detect with:' dropdown);
        # default.json is the precomputed default. Per-frame live is recomputed
        # lazily under this preset on navigation (detection is full-res + slow).
        self._review_live_preset = "(live default)"
        if self.review_mode:
            # Snapshot the precomputed (default.json) live so the '(live default)'
            # dropdown entry can restore it after a preset redetect overwrites it.
            for im in imgs:
                rev = im.get("review")
                if rev and rev.get("live") is not None and "live_default" not in rev:
                    rev["live_default"] = copy.deepcopy(rev["live"])
                    rev["live_preset"] = "(live default)"
            self._apply_review_source()
            # roll_var always exists in review (the dropdown WIDGET is only built
            # for >1 roll), so install/switch code can set it without a guard.
            self.roll_var = Var(self._review_current_roll
                                or (self._review_rolls[0] if self._review_rolls else ""))

    def reset_selection(self):
        self.selected_detected = set()
        self.selected_rejected = set()
        self.selected_missed = set()
        self.selected_source = None
        self.selected_keypoint = None
        self.selected_missed_stroke = None
        self.selected_missed_source = None
        self.selected_missed_stroke_source = None
        self.remove_missed_btn.setEnabled(False)

    def __init__(self, session_dir):
        # A saved ground-truth session is READ-ONLY (as auto_negadoctor's, since
        # 2026-12-09: edits auto-saved into the opened session would change the
        # ground truth under the calibrations run on it). The window edits a
        # WORKING COPY in the temp folder (retouch_gt.STORE.open_working_copy);
        # `_gt_source` is the saved session (its roll's JPEGs + transform params,
        # the title, where Save as new writes next to), and "Save as new
        # ground-truth session…" is the only way to keep edits — closing with
        # unsaved ones asks (_on_close). Opened from the calibration manager's
        # Ground truth tab or by darktable's Apply From Folder.
        self._gt_source = None
        self._gt_work = None
        # {frame index: the spot set the frame showed} while a 'Detect with:'
        # re-detect of a ground-truth frame runs — _gt_keep_approved keeps it
        self._gt_approved = {}
        # how a re-detect of a saved ground-truth frame keeps its approved
        # result (_gt_keep_approved): "picture" = by what the brushes heal to
        # (retouch_gt.same_picture: the score's regions + tolerance), "brush" =
        # brush by brush (GT_SAME_BRUSH_REL). Ground truth → Re-detect keeps
        # the approved result by …
        self._gt_match_var = Var("picture")
        # {stem: {"captured": (approved, notes), "mode", "sig": the marking it
        # installed}}: the next re-detect keeps the SAME approved set while the
        # frame is unedited (no drift over several switches), a mode switch
        # redoes the match (_reapply_gt_match)
        self._gt_installed = {}
        self._gt_rematching = False
        # {_detect_key: (spots, rejected)}: every detection this window made, so
        # switching back to a preset (or revisiting a frame) needs no detection
        self._detect_cache = {}
        if session_dir:
            import retouch_gt
            if retouch_gt.STORE.gt_session_roll(session_dir, retouch_gt.ROLLS_DIR):
                self._gt_source = Path(session_dir).resolve()
                self._gt_work = self._open_gt_working_copy(self._gt_source)
                session_dir = str(self._gt_work)
        # the folder darktable's Lua chose (Apply From Folder): its hand-off
        # files go there even after a Save as new repoints the window
        self._gt_opened = self._gt_source
        super().__init__(session_dir)
        # Give the (expandable) params table the majority of the right panel: keep
        # the spots tree at a compact ~8-row baseline and stop it from claiming the
        # extra vertical space, so the params table grows into it instead.
        if hasattr(self, "item_tree"):
            rh = self.item_tree.fontMetrics().height() + 5
            self.item_tree.setFixedHeight(self.item_tree.header().sizeHint().height()
                                          + 8 * rh + 6)
            self.item_table_parent.layout().setStretchFactor(self.item_tree, 0)
        # Run mode (the Lua Debug action / --review launch the UI on a JPG-only dir):
        # the window is already up; detect the whole roll on a background pool and
        # stream each frame's spots in as it finishes, with the shared progress
        # overlay — the same UI-first feel as auto_negadoctor.
        if getattr(self, "_run_mode", False) and self.alive:
            self.after(200, self._start_background_detect)
        # Calibration review. If opened EMPTY (meta-only), build the first roll
        # IN-WINDOW now (same path as a roll switch) so the window appears at once
        # instead of blocking before launch; prefetch of the others chains on once
        # it lands. If frames were pre-built (legacy), seed the cache + prefetch.
        if getattr(self, "review_mode", False) and self.alive:
            if not self.images:
                self.after(200, self._start_review_first_roll)
            elif len(getattr(self, "_review_rolls", []) or []) > 1:
                self.after(1500, self._seed_roll_cache)

    def reset_for_new_image(self):
        self.thread_draw_mode = False
        self.thread_draw_points = []
        self.boost_region_mode = False
        self._boost_drag_active = False
        self._boost_auto = False
        if hasattr(self, "boost_region_btn"):
            self._update_boost_btn()
        self.reset_selection()
        # A pending frame only exists in run mode (set by _images_from_dir); the
        # background pass — already running, or scheduled right after __init__ —
        # detects every frame, so just show the overlay here until this one lands
        # (_poll_bg_detect reveals it). Do NOT kick a separate single detect, or the
        # frame would be detected twice (once here, once by the pool).
        img = self.images[self.current_idx] if self.images else None
        if img and img.get("_detect_pending"):
            tail = (f"  ({self._bg_done}/{self._bg_total})"
                    if getattr(self, "_bg_total", 0) else "")
            self._show_canvas_message(f"Detecting {img['stem']} …{tail}")
            if getattr(self, "_bg_total", 0):
                self._set_analyzing_pct(100.0 * self._bg_done / self._bg_total)
        elif getattr(self, "_analyzing", False):
            self._clear_canvas_message()
        # In a review session, refresh this frame's 'live' under the selected
        # preset (lazy — detection is full-res + slow) when 'live' is on screen.
        if getattr(self, "review_mode", False):
            self.after_idle(self._ensure_live_for_current)
        else:
            self.after_idle(self._ensure_preset_for_current)
        # Show THIS frame's param overrides in the params table.
        if hasattr(self, "params_tree"):
            self._populate_params_table()

    # ------------------------------------------------------------------
    # Run-mode background detection (detect the whole roll, streaming)
    # ------------------------------------------------------------------

    def _ml_model_path(self):
        return os.environ.get("RETOUCH_ML_MODEL") or None

    def _start_background_detect(self):
        """Detect every frame on a small background pool, streaming each result into
        the view as it lands (progress via the shared canvas overlay)."""
        if not self.images or getattr(self, "_bg_active", False):
            return
        import detect_dust
        self._bg_active = True
        self._bg_done = 0
        self._bg_total = len(self.images)
        # full-res detection has no sub-frame progress, so with few frames the
        # per-frame "done" target jumps coarsely (1 frame: 0 -> 100) and the bar
        # just sat at the animator's creep cap (~target+12 → 12% / 29%) until the
        # burst finished. Credit the IN-FLIGHT frames too (a pool worker is busy on
        # them) so the target climbs as detection proceeds. Bounded by the pool.
        self._bg_workers = max(1, int(os.environ.get("RETOUCH_UI_WORKERS", "3")))
        self._bg_q = queue.Queue()
        cfg = (self._cfg_for_selection() if hasattr(self, "_preset_var")
               else detect_dust.DEFAULT_TUNING)
        ml = self._ml_model_path()
        self._bg_with = (self._preset_var.get() if hasattr(self, "_preset_var")
                         else "(live default)", cfg, ml)
        self._update_detect_progress()
        if self.images[self.current_idx].get("_detect_pending"):
            self._show_canvas_message(f"Detecting roll…  (0/{self._bg_total})")
        items = [(i, d.get("image_path")) for i, d in enumerate(self.images)]

        def worker():
            from concurrent.futures import ThreadPoolExecutor, as_completed
            # full-res detection is memory-heavy — a small pool (override via
            # RETOUCH_UI_WORKERS) streams results without OOM. detect() releases the
            # GIL in cv2/numpy, so threads give real parallelism.
            n = self._bg_workers

            def one(it):
                i, p = it
                if not p:
                    return (i, None, None, "no image path")
                try:
                    spots, rej, err, _l = detect_dust.detect(
                        p, collect_rejects=True, ml_model_path=ml, cfg=cfg)
                    return (i, spots or [], rej or [], err)
                except Exception as ex:   # noqa: BLE001
                    return (i, None, None, str(ex))

            with ThreadPoolExecutor(max_workers=n) as ex:
                for fut in as_completed([ex.submit(one, it) for it in items]):
                    self._bg_q.put(fut.result())
            self._bg_q.put(None)   # sentinel

        threading.Thread(target=worker, daemon=True).start()
        self.after(120, self._poll_bg_detect)

    def _poll_bg_detect(self):
        try:
            while True:
                item = self._bg_q.get_nowait()
                if item is None:
                    self._bg_active = False
                    self._update_detect_progress(done=True)
                    # Persist {stem}_debug_spots.json so this session reloads
                    # instantly next time (no re-detection) — apply-from-folder
                    # relies on it; the UI-first streaming flow had dropped it.
                    self._persist_debug_spots()
                    if not self.images[self.current_idx].get("_detect_pending"):
                        self._clear_canvas_message()
                    return
                i, spots, rej, err = item
                if spots is not None and 0 <= i < len(self.images):
                    img = self.images[i]
                    label, cfg_bg, ml_bg = self._bg_with
                    self._detect_cache[self._detect_key(img, cfg_bg, ml_bg)] = \
                        copy.deepcopy((spots, rej or []))
                    img["detected"] = spots
                    img["rejected"] = rej or []
                    img["_detect_pending"] = False
                    img["_detected_with"] = label
                    # Re-seed this frame's annotations now that its detected spots
                    # exist: a clean state, then re-load any saved
                    # {stem}_annotations.json so FPs / overrides (stored by coords /
                    # index) re-match against the fresh detection. Fresh Debug flow
                    # has no file → stays empty; a re-opened / apply-from-folder
                    # session RESTORES the user's annotations instead of wiping them.
                    self.annotations[img["stem"]] = self.new_annotation_state(img)
                    self._load_existing_annotations_for(img)
                    if getattr(self, "import_gt", False):
                        # Snapshot the INITIAL committed set (detection + seeded
                        # imports, no user edits yet) so on close a frame that
                        # already carries retouch is re-applied only if the user
                        # changed it (a frame with none is always written —
                        # import_retouch.needs_apply).
                        try:
                            self._import_baseline[img["stem"]] = \
                                self._final_spots_for_apply(img)
                        except Exception:   # pragma: no cover - defensive
                            pass
                self._bg_done += 1
                self._update_detect_progress()
                if i == self.current_idx:
                    # reveal the current frame's spots as they land
                    self._clear_canvas_message()
                    self.reset_selection()
                    self._populate_items_list()
                    self._redraw()
                    self.update_counts()
        except queue.Empty:
            pass
        if getattr(self, "_bg_active", False):
            self.after(120, self._poll_bg_detect)

    def _persist_debug_spots(self):
        """Write {stem}_debug_spots.json for every detected frame so a saved
        session reloads WITHOUT re-detecting (restores the persistence the
        UI-first streaming flow dropped — apply-from-folder reads it). Only runs
        on the run-mode completion path, so a folder that already had debug_spots
        (e.g. a committed fixture being reviewed) is never re-detected and never
        overwritten."""
        try:
            import detect_dust
            session_dir = getattr(self, "_session_dir", None) or self.session_dir
            results, paths = [], {}
            for img in self.images:
                if img.get("_detect_pending"):
                    continue
                stem = img["stem"]
                results.append((stem, img.get("detected") or [],
                                img.get("rejected") or [],
                                (img.get("width"), img.get("height")), None, None))
                if img.get("image_path"):
                    paths[stem] = img["image_path"]
            if results:
                detect_dust.write_debug_spots_json(
                    results, paths, session_dir,
                    mode="sensor" if getattr(self, "sensor_mode", False) else None)
        except Exception as e:   # pragma: no cover - defensive
            print(f"Could not persist debug spots: {e}")

    def _update_detect_progress(self, done=False):
        if hasattr(self, "_detect_status"):
            self._detect_status.setText("" if done else f"detecting {self._bg_done}/{self._bg_total}…")
        if getattr(self, "_analyzing", False):
            total = max(1, self._bg_total)
            if done:
                frac = 1.0
            else:
                # done frames + half-credit for the frames currently in flight on
                # the pool, so a single long detect still visibly advances (and the
                # target stays monotonic as done overtakes in-flight).
                inflight = min(getattr(self, "_bg_workers", 1),
                               total - self._bg_done)
                frac = (self._bg_done + 0.5 * inflight) / total
            self._set_analyzing_pct(100.0 * frac)

    # ------------------------------------------------------------------
    # Preset dropdown + on-demand re-detection (calibration preview / --review)
    # ------------------------------------------------------------------

    def build_feature_toolbar(self, parent, row):
        """Feature toolbar after the common nav/zoom/fit (base build_toolbar):
        the FP/Missed counts (left) and, right-aligned, the calibration-review
        fitted/live toggle + the 'Detect with:' preset combo. Selecting a preset
        re-runs detection on the CURRENT frame under that preset's Tuning
        (background thread) and swaps its spots — the same in-UI preview
        auto_negadoctor's preset combo gives. A `(fitted — review)` entry appears
        when launched by `run_calibration.py --review` (the fitted preset arrives
        via RETOUCH_REVIEW_PRESET)."""
        self.toolbar_separator(row)
        # Group show/hide toggles (buttons show the CURRENT state, not the target).
        self.detected_toggle_btn = self.toolbar_button(
            row, "", self._toggle_show_detected)
        self.attach_tooltip(self.detected_toggle_btn,
                            "Show/hide algorithm-detected spots")
        self.missed_toggle_btn = self.toolbar_button(
            row, "", self._toggle_show_missed)
        self.attach_tooltip(self.missed_toggle_btn,
                            "Show/hide spots loaded from an existing edit (imported / missed)")
        self.rejected_toggle_btn = self.toolbar_button(
            row, "", self._toggle_show_rejected)
        self.attach_tooltip(self.rejected_toggle_btn,
                            "Show/hide rejected candidates (select one to see why the "
                            "detector dropped it)")
        self._update_group_toggle_btns()
        self.heal_btn = self.toolbar_button(row, "", self._toggle_heal_preview)
        self.attach_tooltip(
            self.heal_btn,
            "Healed preview (V): show the frame healed with the brushes darktable "
            "gets on apply (detected − false positives + your edits + missed dust "
            "and threads), re-healed after every change. darktable's heal, run on "
            "this export (darktable heals the negative): close, not bit-exact. "
            "H hides the markers.")
        self._update_heal_btn()
        self.toolbar_separator(row)
        # Annotation counts (was the label atop the old bottom button column).
        self.count_label = self.toolbar_label(row, "FP: 0 | Missed: 0", fg="#dddddd")
        self.toolbar_separator(row)
        # Boost-region tool: drag a rectangle over dust the detector missed and
        # re-detect it there with raised sensitivity (× the boost entry). Ctrl+drag
        # still zooms — this is a separate modal tool (toggle it on first).
        self.boost_region_btn = self.toolbar_button(
            row, "⊕ Boost region", lambda: self._toggle_boost_region(auto=False))
        self.attach_tooltip(
            self.boost_region_btn,
            "Drag a rectangle over dust the detector missed; re-detect THERE at the "
            "× sensitivity and add the new spots (G). Ctrl+drag still zooms.")
        self.boost_auto_btn = self.toolbar_button(
            row, "⚡ Auto", lambda: self._toggle_boost_region(auto=True))
        self.attach_tooltip(
            self.boost_auto_btn,
            "Auto-boost: drag a rectangle where you SEE dust; it escalates the "
            "sensitivity until the region yields something (minimal boost). "
            "Ignores the × field.")
        # "× [2.0]" as ONE toolbar item so a wrapping toolbar never splits them.
        self._boost_var = Var("2.0")
        boost_box = QtWidgets.QWidget()
        bl = QtWidgets.QHBoxLayout(boost_box)
        bl.setContentsMargins(4, 0, 4, 0)
        bl.setSpacing(2)
        bl.addWidget(label("×", fg="#dddddd"))
        boost_entry = QtWidgets.QLineEdit(self._boost_var.get())
        boost_entry.setFixedWidth(42)
        boost_entry.setStyleSheet("QLineEdit { background-color: #363636; color: #dddddd;"
                                  " border: none; padding: 1px 3px; }")
        boost_entry.textChanged.connect(self._boost_var.set)
        bl.addWidget(boost_entry)
        row.add_left(boost_box)
        self.attach_tooltip(
            boost_entry,
            "Sensitivity multiplier for ⊕ Boost region (≥1, any value). Higher finds "
            "more missed dust but risks more false positives. To let it pick the "
            "strength for you, use the ⚡ Auto button instead.")
        self._update_boost_btn()

        # Right-aligned: review toggle + preset combo (matches negadoctor).
        self._review_preset = self._load_review_preset_env()
        saved = (not getattr(self, "review_mode", False) and bool(self.images)
                 and all("_saved_detection" in im for im in self.images))
        choices = (([SAVED_PRESET] if saved else []) + ["(live default)"]
                   + self._preset_names())
        if self._review_preset is not None:
            choices.append("(fitted — review)")
        start = "(fitted — review)" if self._review_preset is not None else choices[0]
        self._preset_var = Var(start)
        if getattr(self, "review_mode", False):
            self.review_btn = self.toolbar_button(
                row, "Src: FITTED", self._toggle_review_source, side="right")
            self.attach_tooltip(
                self.review_btn,
                "Cycle the calibration-review source: fitted / GT / live (R)")
            self._update_review_btn()
        # Shared helper: a long preset name stays readable (box sized to the
        # longest name + capped, drop-down list widened past the cap, full-name
        # tooltip).
        combo = self.make_readonly_combobox(
            row, self._preset_var, choices,
            on_select=self._on_preset_combo_changed)
        row.add_right(combo)
        self._preset_combo = combo
        # In review the combo only drives 'live', so grey it out unless 'live' is
        # the source on screen (GT/fitted are unmovable).
        self._update_preset_combo_state()
        self.toolbar_label(row, "Detect with:", side="right", fg="#dddddd")
        self._detect_status = self.toolbar_label(row, "", side="right", fg="#dddddd")
        # Multi-roll review: a roll dropdown rebuilds the chosen roll's
        # fitted/live/GT review in-window. The button row is already crowded, so
        # give the dropdown its OWN row below it.
        self._build_roll_switcher(parent, row)

    # ------------------------------------------------------------------
    # Group show/hide (algo-detected vs loaded-from-existing)
    # ------------------------------------------------------------------

    def _update_group_toggle_btns(self):
        """Reflect the current visibility state on the toolbar buttons (the label
        shows what IS shown, not the toggle target — a ✓/✗ + name)."""
        if hasattr(self, "detected_toggle_btn"):
            on = self.show_detected_var.get()
            self.detected_toggle_btn.setText("✓ Detected" if on else "✗ Detected")
            set_fg(self.detected_toggle_btn, "white" if on else "#9a9a9a")
        if hasattr(self, "missed_toggle_btn"):
            on = self.show_missed_var.get()
            self.missed_toggle_btn.setText("✓ Loaded" if on else "✗ Loaded")
            set_fg(self.missed_toggle_btn, "white" if on else "#9a9a9a")
        if hasattr(self, "rejected_toggle_btn"):
            on = self.show_rejected_var.get()
            # orange when on, matching the rejected-candidate marker colour.
            self.rejected_toggle_btn.setText("✓ Rejected" if on else "✗ Rejected")
            set_fg(self.rejected_toggle_btn, "#ff8800" if on else "#9a9a9a")

    def _on_group_toggle(self):
        """A group visibility var changed (menu checkbutton): sync buttons + redraw."""
        self._update_group_toggle_btns()
        self._redraw_markers()

    def _toggle_show_detected(self):
        self.show_detected_var.set(not self.show_detected_var.get())
        self._on_group_toggle()

    def _toggle_show_missed(self):
        self.show_missed_var.set(not self.show_missed_var.get())
        self._on_group_toggle()

    def _toggle_show_rejected(self):
        self.show_rejected_var.set(not self.show_rejected_var.get())
        self._on_rejected_toggle()

    def _on_rejected_toggle(self):
        """Rejected visibility changed (toolbar button or View-menu checkbutton):
        sync the toolbar button label + redraw the markers."""
        self._update_group_toggle_btns()
        self._redraw_markers()

    # ------------------------------------------------------------------
    # Healed preview (V): the frame as the brushes heal it
    # ------------------------------------------------------------------

    def _toggle_heal_preview(self):
        self.heal_preview_var.set(not self.heal_preview_var.get())
        self._on_heal_preview_toggle()

    def _on_heal_preview_toggle(self):
        """The preview was switched (V, toolbar, View menu)."""
        self._update_heal_btn()
        self._redraw()

    def _heal_state(self, cur=False):
        """'off' / 'healed' (the canvas shows the current brushes healed) /
        'healing' (a heal is pending or running; the last one may show) /
        'error'. cur = _heal_target() when the caller has it."""
        if not self.heal_preview_var.get():
            return "off"
        if self._heal_error:
            return "error"
        if cur is False:
            cur = self._heal_target()
        hv = self._heal_view
        if cur is not None and hv is not None and hv[:2] == cur[:2]:
            return "healed"
        return "healing"

    def _update_heal_btn(self, cur=False):
        if not hasattr(self, "heal_btn"):
            return
        text, fg = {"off": ("○ Original", "#9a9a9a"),
                    "healed": ("◐ Healed", "#7cfc7c"),
                    "healing": ("◐ Healing…", "#ffd27f"),
                    "error": ("◐ Heal failed", "#ff6666")}[self._heal_state(cur)]
        self.heal_btn.setText(text)
        set_fg(self.heal_btn, fg)

    def _heal_target(self):
        """(stem, brush key, spots) the current frame heals with — what
        darktable gets on apply — or None (no frame, detection pending)."""
        if not self.images or self.pil_image is None:
            return None
        img = self.images[self.current_idx]
        if img.get("_detect_pending"):
            return None
        spots = self._final_spots_for_apply(img)
        return img["stem"], tuple(self._brush_key(s) for s in spots), spots

    def _heal_sync(self):
        """On every marker redraw: when the preview is on and the healed frame
        isn't of the current brushes, heal again (debounced; a drag ends first)."""
        if not self.heal_preview_var.get():
            return
        cur = self._heal_target()
        hv = self._heal_view
        if cur is None or (hv is not None and hv[:2] == cur[:2]) \
                or self._heal_running == cur[:2]:
            self._heal_wanted = None          # back to what shows / is healing
            if self._heal_job is not None:
                self.after_cancel(self._heal_job)
                self._heal_job = None
            self._update_heal_btn(cur)
            return
        self._heal_wanted = cur
        if self._heal_job is not None:
            self.after_cancel(self._heal_job)
        self._heal_job = self.after(150, self._start_heal)
        self._update_heal_btn(cur)

    def _start_heal(self):
        self._heal_job = None
        want, self._heal_wanted = self._heal_wanted, None
        if want is None or self._heal_running is not None:
            self._heal_wanted = self._heal_wanted or want   # after the running one
            return
        stem, key, spots = want
        if not self.images or self.images[self.current_idx]["stem"] != stem:
            return
        pil = self.pil_image
        base = self._heal_base
        if base is None or base[0] != stem or base[1] != id(pil):
            import numpy as np
            base = (stem, id(pil), np.asarray(pil.convert("RGB")))
            self._heal_base = base
        src = base[2]
        spots = copy.deepcopy(spots)
        self._heal_running = (stem, key)
        q = self._heal_q

        def work():
            try:
                import numpy as np
                from PIL import Image
                import heal_render as hr
                out = src.copy()
                f = src.astype(np.float32)
                h, w = f.shape[:2]
                for s in spots:            # in order, as darktable does
                    win = hr.heal_one(f, s, w, h)
                    if win is None:
                        continue
                    x0, y0, m = win
                    mh, mw = m.shape
                    region = out[y0:y0 + mh, x0:x0 + mw]
                    region[m] = np.clip(f[y0:y0 + mh, x0:x0 + mw][m] + 0.5,
                                        0, 255).astype(np.uint8)
                q.put((stem, key, Image.fromarray(out)))
            except Exception as e:   # noqa: BLE001
                q.put((stem, key, e))

        threading.Thread(target=work, daemon=True).start()
        self.after(40, self._poll_heal)

    def _poll_heal(self):
        try:
            stem, key, res = self._heal_q.get_nowait()
        except queue.Empty:
            self.after(40, self._poll_heal)
            return
        self._heal_running = None
        if isinstance(res, Exception):
            self._heal_error = str(res)
            print(f"Healed preview failed on {stem}: {res}")
            self._update_heal_btn()
            return
        self._heal_error = None
        self._heal_view = (stem, key, res)
        if self._heal_wanted is not None and self._heal_job is None:
            self._heal_job = self.after(1, self._start_heal)   # changed meanwhile
        if (self.heal_preview_var.get() and self.images
                and self.images[self.current_idx]["stem"] == stem):
            self._redraw()           # → _redraw_markers → _heal_sync
        else:
            self._update_heal_btn()

    def view_image(self, pil):
        """The canvas bitmap: the healed frame while the preview is on (the last
        heal of THIS frame while a newer one runs), else the original."""
        hv = self._heal_view
        if (self.heal_preview_var.get() and hv is not None and self.images
                and hv[0] == self.images[self.current_idx]["stem"]):
            return hv[2]
        return pil

    def _view_key(self):
        hv = self._heal_view
        return (self.heal_preview_var.get(), id(hv[2]) if hv is not None else None)

    def _redraw_markers(self):
        super()._redraw_markers()
        self._heal_sync()

    # ------------------------------------------------------------------
    # Detection-params table (per-frame overrides + on-demand re-detect)
    # ------------------------------------------------------------------

    def _current_stem(self):
        return self.images[self.current_idx]["stem"] if self.images else None

    def _param_overrides(self):
        """The current frame's {NAME: value} override dict (created on demand)."""
        stem = self._current_stem()
        if stem is None:
            return {}
        ann = self.annotations.setdefault(stem, self.new_annotation_state(
            self.images[self.current_idx]))
        return ann.setdefault("param_overrides", {})

    def _effective_cfg(self):
        """Base preset (the 'Detect with:' selection) with the current frame's
        per-frame param overrides layered on top."""
        base = self._cfg_for_selection()
        ov = self._param_overrides()
        if not ov:
            return base
        coerced = {}
        for name, val in ov.items():
            try:
                coerced[name] = _coerce_param(name, val)
            except (ValueError, TypeError):
                pass
        try:
            return base._replace(**coerced)
        except (ValueError, TypeError):
            return base

    @staticmethod
    def _param_value_str(name, val):
        import tuning
        if name in tuning.STR_FIELDS:
            return str(val)
        if name in tuning.BOOL_FIELDS:
            return "True" if val else "False"
        if name in tuning.TUPLE_FIELDS:
            return ", ".join(f"{float(x):g}" for x in val)
        if name in tuning.INT_FIELDS:
            return str(int(val))
        return f"{float(val):g}"

    def build_item_panel_top(self, parent):
        """Detection-params table above the spots table: every tuning constant
        (grouped kind -> sub-stage), the current value + base value, a name filter,
        and Re-detect / Reset buttons. Editing a value stores a per-frame override
        (saved in the annotations); Re-detect re-runs detection under the effective
        cfg (base preset + overrides)."""
        sec = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(sec)
        lay.setContentsMargins(0, 4, 0, 2)
        lay.setSpacing(2)
        parent.layout().addWidget(sec, 1)

        header = ToolbarRow(bg="#484848")
        header.add_left(label("Detection params", font=("", 10, "bold")))
        self.toolbar_button(header, "Re-detect", self._redetect_current, side="right")
        self.toolbar_button(header, "Reset", self._reset_params, side="right")
        lay.addWidget(header)

        filt = QtWidgets.QWidget()
        fl = QtWidgets.QHBoxLayout(filt)
        fl.setContentsMargins(2, 0, 2, 0)
        fl.addWidget(label("filter:", fg="#c0c0c0", font=("", 8)))
        self._param_filter = QtWidgets.QLineEdit()
        self._param_filter.setStyleSheet("QLineEdit { background-color: #363636;"
                                         " color: #dddddd; border: none; }")
        self._param_filter.textChanged.connect(lambda _t: self._populate_params_table())
        fl.addWidget(self._param_filter, 1)
        lay.addWidget(filt)

        tree = QtWidgets.QTreeWidget()
        tree.setColumnCount(3)
        tree.setHeaderLabels(["Param", "Value", "Base"])
        tree.setFont(qfont(("Courier", 8)))
        tree.setUniformRowHeights(True)
        tree.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        hdr = tree.header()
        hdr.setStretchLastSection(False)
        hdr.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        hdr.setSectionResizeMode(1, QtWidgets.QHeaderView.Interactive)
        hdr.setSectionResizeMode(2, QtWidgets.QHeaderView.Interactive)
        tree.setColumnWidth(1, 70)
        tree.setColumnWidth(2, 60)
        tree.setStyleSheet(self.item_tree_stylesheet())
        tree.itemDoubleClicked.connect(self._on_param_double_click)
        tree.itemChanged.connect(self._on_param_item_changed)
        lay.addWidget(tree, 1)
        self.params_tree = tree
        self._params_items = {}
        self._params_populating = False

        self._populate_params_table()

    @staticmethod
    def item_tree_stylesheet():
        return ("QTreeWidget { background-color: #363636; color: #cccccc; }"
                "QTreeWidget::item:selected { background-color: #3a5a8f; color: white; }"
                "QHeaderView::section { background-color: #484848; color: #c0c0c0;"
                " border: 1px solid #5a5a5a; padding: 1px 3px; }")

    def _populate_params_table(self):
        import tuning
        from PySide6 import QtGui
        tree = getattr(self, "params_tree", None)
        if tree is None:
            return
        needle = (self._param_filter.text() or "").strip().lower()
        # Preserve each group's expand/collapse state across the rebuild — an edit
        # (or nav / re-detect) must NOT re-expand groups the user collapsed. While
        # a filter is active, force groups open so matches stay visible.
        prev_open = {iid: it.isExpanded() for iid, it in self._params_items.items()
                     if iid.startswith("g::")}

        def _open(iid):
            return True if needle else prev_open.get(iid, True)

        self._params_populating = True
        try:
            tree.clear()
            self._params_items = {}
            base = self._cfg_for_selection()
            ov = self._param_overrides()
            group_fg = QtGui.QBrush(QtGui.QColor("#9fd0ff"))
            changed_fg = QtGui.QBrush(QtGui.QColor("#ffd24a"))
            right = int(Qt.AlignRight | Qt.AlignVCenter)
            for kind, substages in tuning.GROUPS.items():
                kind_iid = f"g::{kind}"
                kind_item = None
                for sub, names in substages.items():
                    sub_iid = f"g::{kind}::{sub}"
                    sub_item = None
                    for name in names:
                        if needle and needle not in name.lower():
                            continue
                        if kind_item is None:
                            kind_item = QtWidgets.QTreeWidgetItem(tree, [kind])
                            kind_item.setForeground(0, group_fg)
                            self._params_items[kind_iid] = kind_item
                        if sub_item is None:
                            sub_item = QtWidgets.QTreeWidgetItem(kind_item, [sub])
                            sub_item.setForeground(0, group_fg)
                            self._params_items[sub_iid] = sub_item
                        base_val = getattr(base, name)
                        eff_val = ov[name] if name in ov else base_val
                        leaf = QtWidgets.QTreeWidgetItem(
                            sub_item, [name, self._param_value_str(name, eff_val),
                                       self._param_value_str(name, base_val)])
                        leaf.setData(0, Qt.UserRole, name)
                        leaf.setTextAlignment(1, right)
                        leaf.setTextAlignment(2, right)
                        if name in ov:
                            for col in range(3):
                                leaf.setForeground(col, changed_fg)
                        # Hover tooltip: the param's description from tuning.py.
                        f = tuning.FIELDS.get(name)
                        doc = (getattr(f, "doc", "") or "").strip() if f else ""
                        tip = f"{name}\n{doc}" if doc else name
                        for col in range(3):
                            leaf.setToolTip(col, tip)
                        self._params_items[f"p::{name}"] = leaf
            for iid, it in self._params_items.items():
                if iid.startswith("g::"):
                    it.setExpanded(_open(iid))
        finally:
            self._params_populating = False

    def _on_param_double_click(self, item, column):
        import tuning
        name = item.data(0, Qt.UserRole)
        if not name:
            return
        base_val = getattr(self._cfg_for_selection(), name)
        ov = self._param_overrides()
        cur = ov.get(name, base_val)
        # Bool params toggle in place; others open an inline editor on the value cell.
        if name in tuning.BOOL_FIELDS:
            self._commit_param(name, not bool(cur))
            return
        if column != 1:   # only the Value column is editable
            return
        self._params_populating = True
        item.setFlags(item.flags() | Qt.ItemIsEditable)
        item.setText(1, self._param_value_str(name, cur))
        self._params_populating = False
        self.params_tree.editItem(item, 1)

    def _on_param_item_changed(self, item, column):
        """Inline edit committed (Enter / focus-out): parse + store the override.
        Esc cancels in Qt itself (no itemChanged)."""
        if self._params_populating or column != 1:
            return
        name = item.data(0, Qt.UserRole)
        if not name:
            return
        text = item.text(1)
        try:
            value = _coerce_param(name, text)
        except (ValueError, TypeError):
            value = None   # keep the old value on a bad parse
        # Defer: rebuilding the tree from inside its own itemChanged is unsafe.
        if value is None:
            self.after_idle(self._populate_params_table)
        else:
            self.after_idle(self._commit_param, name, value)

    def _commit_param(self, name, value):
        """Store (or clear, if back to base) a per-frame param override + persist."""
        stem = self._current_stem()
        if stem is None:
            return
        base_val = getattr(self._cfg_for_selection(), name)
        ov = self._param_overrides()
        if self._param_value_str(name, value) == self._param_value_str(name, base_val):
            ov.pop(name, None)          # equals base -> not an override
        else:
            ov[name] = value
        self._auto_save(stem)
        self._populate_params_table()

    def _reset_params(self):
        stem = self._current_stem()
        if stem is None:
            return
        self.annotations[stem]["param_overrides"] = {}
        self._auto_save(stem)
        self._populate_params_table()

    # ------------------------------------------------------------------
    # Calibration-review roll switcher: show a DIFFERENT roll's fitted/live/GT
    # review in-window. Each roll's review is built (detection under the fitted
    # constants + the live preset) at most ONCE per session and kept in an
    # in-memory cache; the rolls the user hasn't opened are PREFETCHED on a
    # background thread after the window settles, so a switch is usually instant.
    # `_roll_cache[roll]` is (images, constants), or None for a roll with no images.
    # ------------------------------------------------------------------

    def _build_roll_switcher(self, parent, row):
        """A 'Roll:' dropdown for a multi-roll review session, on its own toolbar
        row (the button row has no spare width)."""
        if not (getattr(self, "review_mode", False)
                and len(getattr(self, "_review_rolls", []) or []) > 1):
            return
        rr = ToolbarRow()
        parent.layout().addWidget(rr)
        self.roll_combo = self.make_readonly_combobox(
            rr, self.roll_var, list(self._review_rolls),
            on_select=self._on_roll_selected)
        rr.add_right(self.roll_combo)
        self.toolbar_label(rr, "Roll:", side="right", fg="#dddddd")
        self.attach_tooltip(self.roll_combo,
                            "Switch which roll of this calibration session you "
                            "review; built once then cached / prefetched")

    def _import_run_calibration(self):
        """Lazily import the feature's tests/run_calibration.py (where the review
        build lives) under a private module name. Cached after the first switch."""
        if getattr(self, "_run_calib_mod", None) is not None:
            return self._run_calib_mod
        import importlib.util
        path = Path(__file__).resolve().parent / "tests" / "run_calibration.py"
        spec = importlib.util.spec_from_file_location("retouch_run_calibration", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self._run_calib_mod = mod
        return mod

    def _start_review_first_roll(self):
        """Empty (meta-only) review startup: build the CURRENT roll in-window now,
        exactly like a roll switch — the window is already up, so the user sees the
        progress overlay instead of waiting before launch. Prefetch of the others
        chains on once this one lands (_poll_roll_build)."""
        if hasattr(self, "_roll_cache"):
            return
        self._roll_cache = {}
        self._roll_build_active = False
        self._roll_wait_target = self._review_current_roll
        if hasattr(self, "roll_combo"):
            self.roll_combo.setEnabled(False)
        self._show_canvas_message(f"Detecting roll {self._review_current_roll} …")
        self._kick_prefetch()

    def _seed_roll_cache(self):
        """Seed the cache with the currently-loaded roll and start prefetching the
        rest in the background (called once, after the initial roll is shown)."""
        if hasattr(self, "_roll_cache"):
            return                                   # already seeded
        self._roll_cache = {}
        self._roll_build_active = False
        self._roll_wait_target = None
        if self._review_current_roll:
            self._roll_cache[self._review_current_roll] = (
                copy.deepcopy(self.images), copy.deepcopy(self.constants))
        self._kick_prefetch()

    def _on_roll_selected(self):
        self.after_idle(self.canvas.focus_set)
        if not hasattr(self, "_roll_cache"):     # clicked before the prefetch seed
            self._seed_roll_cache()
        if self._roll_wait_target is not None:   # a switch is already in flight
            self.roll_var.set(self._roll_wait_target)
            return
        name = self.roll_var.get()
        if name == self._review_current_roll:
            return
        self._switch_to_roll(name)

    def _switch_to_roll(self, roll_id):
        entry = self._roll_cache.get(roll_id, "MISS")
        if isinstance(entry, tuple):                 # already built -> instant
            self._install_roll(roll_id)
            self._kick_prefetch()
            return
        if entry is None:                            # known to have no images
            self.roll_var.set(self._review_current_roll)
            QtWidgets.QMessageBox.critical(self.root, "Roll unavailable",
                                           f"Roll '{roll_id}' has no images.")
            return
        self._roll_wait_target = roll_id
        self.roll_var.set(roll_id)
        self.roll_combo.setEnabled(False)
        self._show_canvas_message(f"Detecting roll {roll_id} …")
        self._kick_prefetch()

    def _kick_prefetch(self):
        if not getattr(self, "_review_rolls", None):
            return
        if getattr(self, "_roll_build_active", False):
            return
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
        except Exception as e:
            self._roll_build_q.put(("error", roll_id, e))

    def _poll_roll_build(self):
        # Drain everything queued; apply progress for the roll the user is waiting
        # on (prefetch builds also report, ignored), stop at the first terminal.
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
        else:                                        # ("skip"/"error", roll_id[, e])
            self._roll_cache[item[1]] = None
        wt = self._roll_wait_target
        if wt is not None:
            cached = self._roll_cache.get(wt, "MISS")
            if isinstance(cached, tuple):
                self._roll_wait_target = None
                self._install_roll(wt)
            elif cached is None:
                self._roll_wait_target = None
                self._set_analyzing_pct(100.0)
                self._clear_canvas_message()
                if hasattr(self, "roll_combo"):
                    self.roll_combo.setEnabled(True)
                self.roll_var.set(self._review_current_roll)
                QtWidgets.QMessageBox.critical(
                    self.root, "Roll switch failed", f"Could not build roll '{wt}'.")
        self._kick_prefetch()

    def _build_and_load_roll(self, roll_id, progress=None):
        """Build roll `roll_id`'s review into a throwaway dir and load it into
        memory (frames carry absolute source-JPG paths, so the dir can go right
        after). Returns (images, constants), or (None, None) if no images. Runs on
        a background thread — no GUI access."""
        import shutil
        import tempfile
        import detect_dust
        tmp = Path(tempfile.mkdtemp(prefix="retouch_rollbuild_"))
        try:
            rc = self._import_run_calibration()
            rid = rc.build_roll_review(self._review_session_dir, roll_id, str(tmp),
                                       progress=progress)
            if rid is None:
                return None, None
            images, constants = detect_dust.load_debug_spots_dir(str(tmp))
            return images, constants
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def _install_roll(self, roll_id):
        """Swap the whole image set to a cached roll (instant — no detection),
        reusing the progressive add_image path + re-seating the review state."""
        entry = self._roll_cache.get(roll_id)
        if not isinstance(entry, tuple):
            return
        images, constants = entry
        self.constants = constants or self.constants
        self.data["constants"] = self.constants
        self.reset_images()
        # Defer thumbnails to ONE sequential loader (load_thumbnails_batched);
        # add_image(render_thumb=True) would spawn a full-res decode thread PER
        # frame and freeze the main-thread render for ~seconds (the cached-switch
        # "freeze" the user saw).
        for data in copy.deepcopy(images):     # keep the cache entry pristine
            self.add_image(data, render_thumb=False)
        self._review_current_roll = roll_id
        self.roll_var.set(roll_id)
        # Re-seat the review state for the new frames (mirror init_selection_state).
        self.review_source = "fitted"
        self._review_live_preset = "(live default)"
        if hasattr(self, "_preset_var") and self._review_preset is None:
            self._preset_var.set("(live default)")
        for im in self.images:
            rev = im.get("review")
            if rev and rev.get("live") is not None and "live_default" not in rev:
                rev["live_default"] = copy.deepcopy(rev["live"])
                rev["live_preset"] = "(live default)"
        self._apply_review_source()
        self._update_preset_combo_state()   # roll switch resets to fitted -> disable
        self._set_analyzing_pct(100.0)
        self._clear_canvas_message()
        if hasattr(self, "roll_combo"):
            self.roll_combo.setEnabled(True)
        if self.images:
            self._load_image_by_idx(0)        # render frame 0 (fast, uncontested)
        self.load_thumbnails_batched()        # then fill thumbs in the background
        self._update_review_btn()
        self.update_counts()
        self.canvas.focus_set()

    # ------------------------------------------------------------------
    # Menu hooks (the base builds the generic View / Navigate / Help bar)
    # ------------------------------------------------------------------

    def extend_view_menu(self, view):
        # Toggle settings are CHECKABLE items named for the thing itself (not
        # "Show X") — the checkmark IS the current state.
        # The two object GROUPS (algo-detected vs loaded-from-existing).
        self.menu_check(view, "Detected spots (algo)", self.show_detected_var,
                        self._on_group_toggle)
        self.menu_check(view, "Loaded spots (imported / missed)", self.show_missed_var,
                        self._on_group_toggle)
        view.addSeparator()
        self.menu_check(view, "Rejected candidates", self.show_rejected_var,
                        self._on_rejected_toggle)
        view.addSeparator()
        self.menu_check(view, "Healed preview (the brushes applied)",
                        self.heal_preview_var, self._on_heal_preview_toggle, "V")
        # The calibration-review source switcher is a RADIO submenu (the bullet
        # shows the current source) and is present ONLY in a --review session
        # (run_calibration.py --review).
        if getattr(self, "review_mode", False):
            view.addSeparator()
            self._mv_review = Var(self.review_source)
            rev_menu = self.menu_cascade(view, "Calibration review source  (R cycles)")
            rev_labels = {"fitted": "Fitted (this session)",
                          "gt": "Ground truth (annotation)", "live": "Live (preset)"}
            for src in self.REVIEW_CYCLE:
                self.menu_radio(rev_menu, rev_labels.get(src, src), self._mv_review,
                                src, command=lambda s=src: self._set_review_source(s))

    def extend_help_menu(self, helpm):
        # _show_legend / _show_shortcuts (both non-modal popups) live in the base.
        self.menu_command(helpm, "Marker legend…", self._show_legend)
        self.menu_command(helpm, "Mouse & keyboard shortcuts…", self._show_shortcuts)

    _SHORTCUTS_TEXT = (
        "MOUSE\n"
        "  Scroll                zoom in / out\n"
        "  Scroll (1 spot sel'd) adjust radius correction (a missed\n"
        "                        dust / thread: resize it)\n"
        "  Middle drag           pan\n"
        "  Click                 select marker\n"
        "  Drag                  multi-select\n"
        "  Shift+click / drag    add to selection\n"
        "  Ctrl+click            add missed dust\n"
        "  Ctrl+drag             zoom to rectangle\n\n"
        "KEYS\n"
        "  Space / B   next / previous image\n"
        "  R           rejected → missed\n"
        "              (review session: cycle fitted / GT / live)\n"
        "  T           draw missed thread (click pts or drag freehand,\n"
        "              Enter=done, Esc=cancel; select it + scroll = width)\n"
        "  G           boost region: drag a rect over missed dust, re-detect it\n"
        "              there at raised sensitivity (× in toolbar); Esc=exit\n"
        "              (⚡ Auto button = escalate × until it finds something)\n"
        "  M           mark false positive\n"
        "  C           clear FP mark\n"
        "  Del         remove hand-added dust / thread, or a spot a boost\n"
        "              added (a detected spot: mark it FP)\n"
        "  Note box    comment on the selected object (saves as you type)\n"
        "  V           healed preview on / off: the frame healed with the\n"
        "              brushes darktable gets on apply (H hides the markers)\n"
        "  H           hide / show all markers\n"
        "  P           display color management on / off (sRGB->monitor)\n"
        "  + / -       zoom ×2 / ÷2     Arrows pan (Shift = fast)\n"
        "  F           fit to window"
    )

    # ------------------------------------------------------------------
    # Calibration review: fitted vs live detection (R)
    # ------------------------------------------------------------------

    def _on_r_key(self):
        """R: in a calibration-review session flip fitted/live; otherwise the
        normal 'rejected → missed' annotation action."""
        if getattr(self, "review_mode", False):
            self._toggle_review_source()
        else:
            self._mark_rejected_as_missed()

    def _frame_review_sources(self, img):
        """The review sources available for THIS frame, in cycle order. GT is
        present only when the frame carries an annotation, so the R cycle skips it
        where it doesn't exist."""
        rev = (img or {}).get("review") or {}
        return [s for s in self.REVIEW_CYCLE if rev.get(s) is not None]

    def _apply_review_source(self):
        """Swap every review frame's detected/rejected lists to the active source
        (fitted / GT / live) IN PLACE, so all render/hit-test paths use it
        unchanged. A frame missing the active source (e.g. no GT) falls back to
        its fitted payload."""
        if not getattr(self, "review_mode", False):
            return
        for img in self.images:
            rev = img.get("review")
            if not rev:
                continue
            src = rev.get(self.review_source)
            if src is None:                 # no GT for this frame -> show fitted
                src = rev.get("fitted") or {}
            if src.get("detected") is not None:
                img["detected"] = src["detected"]
            if src.get("rejected") is not None:
                img["rejected"] = src["rejected"]

    def _toggle_review_source(self):
        """R: cycle the preview FITTED -> GT -> live -> FITTED. FITTED = this
        calibration session's detection; GT = the user's annotation (the corrected
        output); live = the currently-selected preset's detection (default.json by
        default, tracks the 'Detect with:' dropdown). Sources the current frame
        lacks (e.g. GT on an un-annotated frame) are skipped. Review sessions only."""
        if not getattr(self, "review_mode", False):
            self._update_review_btn()    # snap the menu bullet back (no-op)
            self._set_info_text("Not reviewing a calibration session "
                                "(open one via run_calibration.py --review).")
            return
        img = self.images[self.current_idx] if self.images else None
        order = self._frame_review_sources(img) or list(self.REVIEW_CYCLE)
        cur = self.review_source if self.review_source in order else order[0]
        self._set_review_source(order[(order.index(cur) + 1) % len(order)])

    def _set_review_source(self, src):
        """Switch the review preview to a specific source (fitted / GT / live);
        used by both the R-key cycle and the View-menu radiobuttons."""
        if not getattr(self, "review_mode", False):
            self._update_review_btn()    # snap the menu bullet back (no-op)
            self._set_info_text("Not reviewing a calibration session "
                                "(open one via run_calibration.py --review).")
            return
        self.review_source = src
        # The detected lists differ between sources, so spot indices change —
        # rebuild the (empty) annotation state for every frame and refresh.
        self._refresh_review_display()
        self._ensure_live_for_current()   # live under a non-default preset is lazy

    _REVIEW_BTN_STYLE = {
        "fitted": ("Src: FITTED", "#9fd0ff"),
        "gt":     ("Src: GT",     "#9be29b"),
        "live":   ("Src: live",   "#ffd080"),
    }

    def _update_preset_combo_state(self):
        """Enable/disable the 'Detect with:' combo. In a calibration-review session
        it only drives the 'live' source (GT + fitted are unmovable), so disable it
        unless 'live' is the source on screen. Outside review it's the ad-hoc
        per-frame redetect, so it stays enabled."""
        if not hasattr(self, "_preset_combo"):
            return
        live = (not getattr(self, "review_mode", False)
                or getattr(self, "review_source", "fitted") == "live")
        self._preset_combo.setEnabled(bool(live))

    def _update_review_btn(self):
        self._set_menu_var("_mv_review", self.review_source)
        if not hasattr(self, "review_btn"):
            return
        if not getattr(self, "review_mode", False):
            self.review_btn.setText("Source —")
            set_fg(self.review_btn, "#888888")
            self.review_btn.setEnabled(False)
            return
        text, fg = self._REVIEW_BTN_STYLE.get(self.review_source,
                                              self._REVIEW_BTN_STYLE["fitted"])
        self.review_btn.setText(text)
        set_fg(self.review_btn, fg)
        self.review_btn.setEnabled(True)

    def _preset_names(self):
        import tuning
        d = getattr(tuning, "PRESETS_DIR", None)
        if not d or not os.path.isdir(d):
            return []
        return sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json"))

    def _load_review_preset_env(self):
        raw = os.environ.get("RETOUCH_REVIEW_PRESET")
        if not raw:
            return None
        try:
            import tuning
            return tuning.from_mapping(json.loads(raw), source="<review env>")
        except Exception:
            return None

    def _cfg_for_selection(self):
        import detect_dust
        import tuning
        # The item panel (params table) is built before the toolbar's preset combo,
        # so fall back to the default preset until the combo exists.
        if not hasattr(self, "_preset_var"):
            return detect_dust.DEFAULT_TUNING
        sel = self._preset_var.get()
        if sel in ("(live default)", SAVED_PRESET):
            return detect_dust.DEFAULT_TUNING
        if sel == "(fitted — review)" and self._review_preset is not None:
            return self._review_preset
        try:
            return tuning.load(sel)
        except Exception:
            return detect_dust.DEFAULT_TUNING

    def _on_preset_combo_changed(self):
        """'Detect with:' combo changed. In a review session the combo chooses
        which preset the 'live' R-source reflects; otherwise it's the ad-hoc
        redetect of the current frame."""
        if getattr(self, "review_mode", False):
            self._on_review_preset_changed()
        else:
            self._redetect_current()

    def _on_review_preset_changed(self):
        """Review mode: the combo selects which preset 'live' reflects. Switching
        it implies the user wants to SEE live. '(live default)' restores the
        precomputed default.json live for every frame; any other preset redetects
        the CURRENT frame under it (other frames refresh lazily on navigation)."""
        self._review_live_preset = self._preset_var.get()
        self.review_source = "live"
        if self._review_live_preset == "(live default)":
            for img in self.images:
                rev = img.get("review")
                if rev and rev.get("live_default") is not None:
                    rev["live"] = copy.deepcopy(rev["live_default"])
                    rev["live_preset"] = "(live default)"
            self._refresh_review_display()
        else:
            self._update_review_btn()
            self._redetect_current()      # _poll_detect stores into review['live']

    def _refresh_review_display(self):
        """Re-apply the active review source to every frame and rebuild the
        (index-dependent) annotation state + redraw — the shared tail used by the
        R cycle and the live-preset restore."""
        self._apply_review_source()
        for img in self.images:
            self.annotations[img["stem"]] = self.new_annotation_state(img)
        self.reset_selection()
        self._update_review_btn()
        self._update_preset_combo_state()   # combo enabled only when live shows
        self._populate_items_list()
        self._redraw()
        self.update_counts()

    def _ensure_live_for_current(self):
        """Lazily redetect the current frame's 'live' under the selected preset if
        it's stale (a non-default preset and not yet computed for this frame).
        Called when 'live' becomes/stays the shown source."""
        if not getattr(self, "review_mode", False) or not self.images:
            return
        if self.review_source != "live":
            return
        if self._review_live_preset == "(live default)":
            return
        rev = self.images[self.current_idx].get("review")
        if not rev:
            return
        if rev.get("live_preset") == self._review_live_preset:
            return       # already current for this preset
        self._redetect_current()

    def _redetect_current(self):
        """Detect the current frame under the selected preset on a background thread
        (detection is full-res + slow), then swap its spots + refresh on the UI thread."""
        if not self.images or not hasattr(self, "_preset_var"):
            return
        if getattr(self, "_bg_active", False):
            return   # a full-roll background pass owns detection right now
        img = self.images[self.current_idx]
        path = img.get("image_path")
        if not path or not os.path.isfile(path):
            return
        cfg = self._effective_cfg()   # base preset + this frame's param overrides
        ml = self._ml_model_path()
        idx = self.current_idx
        label = self._preset_var.get()
        if not hasattr(self, "_detect_q"):
            self._detect_q = queue.Queue()
        if getattr(self, "_detecting", False):
            return   # one at a time; the frame on screen catches up when it lands
        if label == SAVED_PRESET and not self._param_overrides():
            if "_saved_detection" not in img:
                return
            key, got = None, img["_saved_detection"]
        else:            # (as saved) + this frame's param edits: the default + them
            key = self._detect_key(img, cfg, ml)
            got = self._detect_cache.get(key)
        if self._gt_work is not None and not getattr(self, "review_mode", False):
            # a saved ground-truth frame keeps the result it shows: the new
            # detections become the auto column, the differences your marks
            # (_gt_keep_approved, when the detection lands)
            self._gt_approved[idx] = self._gt_capture(img)
        match_mode = self._gt_match_var.get() if idx in self._gt_approved else None
        approved_spots = (copy.deepcopy(self._gt_approved[idx][0])
                          if match_mode == "picture" else None)

        def match(spots):
            """(mode, same) for _install_gt_approved; the picture mode compares
            here, off the GUI thread (a heal of both sets, ~1 s full-res)."""
            if match_mode is None:
                return None
            if match_mode == "picture":
                return "picture", self._same_picture_safe(path, approved_spots, spots)
            return "brush", None
        self._detecting = True
        if got is not None:
            # detected with these exact values before (or the saved detections):
            # no detection — the same landing as a fresh one
            spots, rej = copy.deepcopy(got)
            if match_mode != "picture":
                self._detect_q.put((idx, spots, rej, None, label, None, match(spots)))
                self.after(0, self._poll_detect)
                return
            self._show_canvas_message(
                f"Comparing {img['stem']} with its approved picture …")
            threading.Thread(target=lambda: self._detect_q.put(
                (idx, spots, rej, None, label, None, match(spots))), daemon=True).start()
            self.after(150, self._poll_detect)
            return
        # SHARED canvas progress overlay (common/debug_ui_base.py) — same machinery
        # negadoctor uses for process_roll / preset switches. Detection has no
        # sub-progress, so _poll_detect heartbeats the bar while it runs.
        self._show_canvas_message(f"Detecting {img['stem']} …")
        if hasattr(self, "_detect_status"):
            self._detect_status.setText(f"detecting {img['stem']}…")

        def work():
            import detect_dust
            try:
                spots, rej, err, _ls = detect_dust.detect(
                    path, collect_rejects=True, ml_model_path=ml, cfg=cfg)
                m = None if err else match(spots or [])
                self._detect_q.put((idx, spots or [], rej or [], err, label,
                                    None if err else key, m))
            except Exception as ex:   # noqa: BLE001
                self._detect_q.put((idx, None, None, str(ex), label, None, None))

        threading.Thread(target=work, daemon=True).start()
        self.after(150, self._poll_detect)

    def _poll_detect(self):
        try:
            idx, spots, rej, err, label, key, match = self._detect_q.get_nowait()
        except queue.Empty:
            # Indeterminate heartbeat: nudge the overlay bar forward while the
            # (single-image, ~tens-of-seconds) detection runs, so it doesn't stall.
            self._set_analyzing_pct(min(85.0, getattr(self, "_prog_target", 0.0) + 1.0))
            self.after(150, self._poll_detect)
            return
        self._detecting = False
        self._set_analyzing_pct(100.0)
        self._clear_canvas_message()
        approved = self._gt_approved.pop(idx, None)   # also when detection failed
        if spots is None and 0 <= idx < len(self.images):
            self.images[idx]["_detect_error_with"] = label    # no automatic retry
        if spots is not None and key is not None:
            self._detect_cache[key] = copy.deepcopy((spots, rej or []))
        if spots is not None and 0 <= idx < len(self.images):
            img = self.images[idx]
            if getattr(self, "review_mode", False):
                # In review the redetect feeds the 'live' R-source, NOT the base
                # frame: store under review['live'] (tagged with the preset) and
                # only swap into the frame when 'live' is what's on screen.
                rev = img.get("review")
                if rev is not None:
                    rev["live"] = {"detected": spots, "rejected": rej or []}
                    rev["live_preset"] = self._review_live_preset
                if rev is not None and self.review_source == "live":
                    img["detected"] = spots
                    img["rejected"] = rej or []
                    if idx == self.current_idx:
                        self.annotations[img["stem"]] = \
                            self.new_annotation_state(img)   # indices changed
                        self.reset_selection()
                        self._populate_items_list()
                        self._redraw()
                        self.update_counts()
            else:
                img["detected"] = spots
                img["rejected"] = rej or []
                img["_detect_pending"] = False
                img["_detected_with"] = label
                img.pop("_detect_error_with", None)
                note = None
                if approved is not None:
                    mode, same = match or ("brush", None)
                    note = self._install_gt_approved(img, approved, mode, same)
                else:
                    # Reset annotation state (detected indices changed) then RELOAD
                    # the saved {stem}_annotations.json — same as _poll_bg_detect —
                    # so a preset re-detect keeps the user's missed_dust / missed_
                    # threads / FPs (coord-matched) instead of silently dropping the
                    # imported/hand-added ground truth. Also when the user moved
                    # on meanwhile: the frame's markings must index the new spots.
                    self.annotations[img["stem"]] = self.new_annotation_state(img)
                    self._load_existing_annotations_for(img)
                    self._frame_spots_changed(img)
                if idx == self.current_idx:
                    self.reset_selection()
                    self._populate_items_list()
                    self._redraw()
                    self.update_counts()
                    if hasattr(self, "params_tree"):
                        self._populate_params_table()
                    if note:
                        self._set_info_text(note)
        if hasattr(self, "_detect_status"):
            self._detect_status.setText(("" if not err else f"error: {err}"))
        # the user may have moved to another frame meanwhile
        self.after_idle(self._ensure_preset_for_current)
        # … or switched how a ground-truth frame keeps its result
        self.after_idle(self._reapply_gt_match)

    def _detect_key(self, img, cfg, ml):
        """What a frame's detection depends on: the export, every value of the
        effective preset, the RF post-filter's model + the NN dust model's files
        (the same values give the same detection — the cache's key)."""
        import detect_dust
        import tuning
        rf = ml or detect_dust._DEFAULT_ML_MODEL_PATH
        try:
            rf_sig = os.stat(rf).st_mtime_ns
        except OSError:
            rf_sig = None
        nn = None
        if getattr(cfg, "DOT_NN_MODEL", ""):
            try:
                import dust_nn
                d = dust_nn.resolve_model_dir(cfg.DOT_NN_MODEL)
                nn = (str(d.resolve()), (d / dust_nn.META_FILE).stat().st_mtime_ns,
                      (d / dust_nn.WEIGHTS_FILE).stat().st_mtime_ns)
            except (OSError, ValueError):
                nn = "?"
        p = img.get("image_path")
        try:
            p_sig = os.stat(p).st_mtime_ns if p else None
        except OSError:
            p_sig = None
        return (p, p_sig, json.dumps(tuning.to_mapping(cfg), sort_keys=True, default=str),
                rf, rf_sig, nn)

    def _ensure_preset_for_current(self):
        """The frame on screen shows detections made with the 'Detect with:'
        selection: one reached after a switch (only the frame on screen is
        detected on the switch) is detected now — or taken from the cache when
        these values detected it before. Not in a review (its own 'live' logic)."""
        if (getattr(self, "review_mode", False) or not self.images
                or not hasattr(self, "_preset_var")):
            return
        if getattr(self, "_bg_active", False) or getattr(self, "_detecting", False):
            return
        img = self.images[self.current_idx]
        label = self._preset_var.get()
        if img.get("_detect_pending") or img.get("_detected_with", label) == label:
            return
        if img.get("_detect_error_with") == label:
            return
        self._redetect_current()

    # ------------------------------------------------------------------
    # Boost region: re-detect a user-drawn rectangle at raised sensitivity
    # (find genuine dust the precision-tuned params missed, just there)
    # ------------------------------------------------------------------

    def _boost_factor(self):
        """The current boost multiplier from the toolbar entry (1 = no boost, higher
        = more sensitive). Floored at 1 (a value < 1 would only TIGHTEN); no upper
        cap — the user can type any strength."""
        try:
            v = float(self._boost_var.get())
        except (ValueError, AttributeError):
            v = 2.0
        return max(1.0, v)

    def _boost_is_auto(self):
        """True when the × field asks for AUTO escalation: empty, the word 'auto',
        or anything not parseable as a number (so 'anything not a number = figure it
        out')."""
        v = ((self._boost_var.get() if hasattr(self, "_boost_var") else "")
             or "").strip().lower()
        if v in ("", "auto"):
            return True
        try:
            float(v)
            return False
        except ValueError:
            return True

    @staticmethod
    def _spot_rep_point(spot):
        """Representative (x, y) of a spot for region-membership / dedup: the dot
        centre, or a stroke's mid path point. None when unavailable."""
        if spot.get("kind") == "stroke":
            path = spot.get("path") or []
            if not path:
                return None
            mid = path[len(path) // 2]
            return float(mid[0]), float(mid[1])
        cx, cy = spot.get("cx"), spot.get("cy")
        if cx is None or cy is None:
            return None
        return float(cx), float(cy)

    # Rejected-candidate reason code -> the tuning.py constant(s) that gate it, so a
    # rejected spot's reason maps onto the right-panel "Detection params" table.
    # "shape" / "dark_bg" are refined further by the detail string (see below).
    _REJECT_PARAMS = {
        "contrast":  "NOISE_THRESHOLD_MULTIPLIER / MIN_ABSOLUTE_THRESHOLD (threshold)",
        "large_dim": "LARGE_SPOT_AREA_THRESHOLD_FRAC + LARGE_SPOT_MIN_CONTRAST",
        "dim":       "MIN_BRIGHTNESS_FRAC_SMALL / MIN_BRIGHTNESS_FRAC_LARGE",
        "edge":      "MAX_BG_GRADIENT_RATIO",
        "embedded":  "MIN_SURROUND_BG_RATIO",
        "texture":   "MAX_LOCAL_TEXTURE_SMALL / MAX_LOCAL_TEXTURE_LARGE",
        "ratio":     "MIN_CONTRAST_TEXTURE_RATIO",
        "context":   "MAX_CONTEXT_TEXTURE",
        "votes":     "MIN_DUST_VOTES (SOFT_CONTEXT/TEXTURE/RATIO_VOTE_THRESHOLD)",
        "color":     "MAX_EXCESS_SATURATION",
        "sat_high":  "MAX_SPOT_SATURATION / EMULSION_EXCESS_SAT_THRESHOLD",
        "too_small": "MIN_SPOT_AREA_FRAC",
        "too_large": "MAX_SPOT_AREA_FRAC",
        "isolation": "MAX_NEARBY_ACCEPTED (ISOLATION_RADIUS_FRAC)",
        # the NN dust model (dust_nn) judged it: p below its threshold
        "nn":        "DOT_NN_MIN_P (0 = the model's own threshold; model DOT_NN_MODEL)",
    }
    _REJECT_SHAPE_PARAMS = {
        "aspect":      "MIN_ASPECT_RATIO",
        "compactness": "MIN_COMPACTNESS",
        "solidity":    "MIN_SOLIDITY",
        "circularity": "MIN_CIRCULARITY",
        "circle_fill": "DOT_MIN_CIRCLE_FILL",
    }

    def _reject_params_for(self, reason, detail):
        """The tuning.py constant name(s) behind a rejected candidate's reason, so
        the user can find + relax it in the params panel. '' when unknown."""
        detail = detail or ""
        if reason == "shape":
            for key, name in self._REJECT_SHAPE_PARAMS.items():
                if detail.startswith(key):
                    return name
            return " / ".join(self._REJECT_SHAPE_PARAMS.values())
        if reason == "dark_bg":
            return ("MAX_DARK_BG_TEXTURE (MIN_LOCAL_BG_FRACTION)"
                    if detail.startswith("bg=")
                    else "MIN_LOCAL_BG_FRACTION (derived dark-bg contrast floor)")
        return self._REJECT_PARAMS.get(reason, "")

    def _detected_param_hint(self, spot):
        """Compact map of a detected spot's shown metrics to the tuning.py constants
        that govern them, so the user can find the controlling param in the right
        panel (the accepted-spot analogue of the rejected-reason → param hint)."""
        if spot.get("kind") == "stroke":
            return ("governing params: length↔STROKE_MIN_LENGTH_FRAC · "
                    "width↔STROKE_MAX_WIDTH_FRAC · elong↔STROKE_MIN_ELONGATION · "
                    "texture↔STROKE_MAX_BAND_TEXTURE/STROKE_MAX_CONTEXT_TEXTURE · "
                    "crispness↔STROKE_MIN_CRISPNESS · excess_sat↔STROKE_MAX_EXCESS_SAT")
        if spot.get("nn_p") is not None:
            return (f"governing params: the dust model (DOT_NN_MODEL) gave p="
                    f"{float(spot['nn_p']):.2f} ≥ its threshold (DOT_NN_MIN_P; 0 = "
                    "the model's own); it weighs the cascade's verdict, so the dot "
                    "gates still feed it · brush↔ENC_RADIUS_SCALE")
        return ("governing params: area↔MIN_SPOT_AREA_FRAC/MAX_SPOT_AREA_FRAC · "
                "contrast↔NOISE_THRESHOLD_MULTIPLIER (LARGE_SPOT_MIN_CONTRAST) · "
                "texture↔MAX_LOCAL_TEXTURE_SMALL/LARGE · "
                "ratio↔MIN_CONTRAST_TEXTURE_RATIO · excess_sat↔MAX_EXCESS_SATURATION")

    def _boost_note_for(self, spot, img_dict):
        """The multi-line '⚡ BOOSTED ×N …' info block for a boosted spot (dot OR
        stroke), including the relaxed-gate attribution. '' when not boosted. Shared
        by the detailed-selection info and the stroke-node click message so a boosted
        thread shows its boost info too."""
        if not spot.get("boosted"):
            return ""
        note = (f"\n  ⚡ BOOSTED ×{spot.get('boost_factor', 0):.1f} — region "
                f"re-detect (not vanilla params); Del removes it")
        base_cfg = self._effective_cfg()
        min_dim = min(img_dict.get("width") or 0, img_dict.get("height") or 0)
        helped = self._boost_responsible_params(spot, base_cfg, min_dim)
        if helped:
            note += "\n     relaxed gates that let it in: " + "; ".join(helped)
        elif spot.get("kind") == "stroke":
            note += ("\n     (deciding relaxation not individually recorded — likely "
                     "STROKE_MIN_BRIGHTNESS_FRAC / STROKE_MIN_RIDGE_DROP)")
        else:
            note += ("\n     (deciding relaxation not individually recorded — likely "
                     "ML_POSTFILTER_THRESHOLD / MIN_BRIGHTNESS_FRAC_SMALL·LARGE / "
                     "isolation MAX_NEARBY_ACCEPTED)")
        return note

    def _boost_responsible_params(self, spot, base_cfg, min_dim):
        """Best-effort list of the relaxed gates a BOOSTED spot clears ONLY because
        of the boost — i.e. gates it would FAIL at the base (un-boosted) cfg, judged
        from the spot's stored features. Empty when the deciding relaxation isn't one
        whose feature is recorded on the spot (e.g. the ML filter / brightness floor /
        isolation), so the caller says so rather than implying nothing helped."""
        out = []
        area = float(spot.get("area") or 0)
        contrast = float(spot.get("contrast") or 0)
        texture = float(spot.get("texture") or 0)
        m2 = float(min_dim) * float(min_dim)
        # Each entry names the tuning.py constant that was relaxed, so it maps
        # straight onto the right-panel "Detection params" table.
        if spot.get("kind") == "stroke":
            length = float(spot.get("length_px") or 0)
            width = float(spot.get("stroke_width_px")
                          or (float(spot.get("radius_px") or 0) * 2))
            elong = length / width if width > 1e-6 else 0.0
            crisp = spot.get("crispness")
            ctx = float(spot.get("context_texture") or 0)
            exsat = float(spot.get("excess_sat") or 0)
            if width > 0 and elong < base_cfg.STROKE_MIN_ELONGATION:
                out.append(f"elongation {elong:.1f} "
                           f"(STROKE_MIN_ELONGATION, base ≥{base_cfg.STROKE_MIN_ELONGATION:g})")
            # *_FRAC gates: report in the panel's FRACTION unit (of min_dim), with px
            # in [brackets] for intuition, so the base value matches the params table.
            len_frac = length / min_dim if min_dim else 0.0
            if length and len_frac < base_cfg.STROKE_MIN_LENGTH_FRAC:
                out.append(f"length {len_frac:.4g} [{length:.0f}px] "
                           f"(STROKE_MIN_LENGTH_FRAC, base ≥{base_cfg.STROKE_MIN_LENGTH_FRAC:g})")
            w_frac = width / min_dim if min_dim else 0.0
            if w_frac > base_cfg.STROKE_MAX_WIDTH_FRAC:
                out.append(f"width {w_frac:.4g} [{width:.0f}px] "
                           f"(STROKE_MAX_WIDTH_FRAC, base ≤{base_cfg.STROKE_MAX_WIDTH_FRAC:g})")
            if crisp is not None and float(crisp) < base_cfg.STROKE_MIN_CRISPNESS:
                out.append(f"crispness {float(crisp):.2f} "
                           f"(STROKE_MIN_CRISPNESS, base ≥{base_cfg.STROKE_MIN_CRISPNESS:g})")
            if texture > base_cfg.STROKE_MAX_BAND_TEXTURE:
                out.append(f"band texture {texture:.1f} "
                           f"(STROKE_MAX_BAND_TEXTURE, base ≤{base_cfg.STROKE_MAX_BAND_TEXTURE:g})")
            if ctx > base_cfg.STROKE_MAX_CONTEXT_TEXTURE:
                out.append(f"context texture {ctx:.1f} "
                           f"(STROKE_MAX_CONTEXT_TEXTURE, base ≤{base_cfg.STROKE_MAX_CONTEXT_TEXTURE:g})")
            if exsat > base_cfg.STROKE_MAX_EXCESS_SAT:
                out.append(f"excess sat {exsat:.1f} "
                           f"(STROKE_MAX_EXCESS_SAT, base ≤{base_cfg.STROKE_MAX_EXCESS_SAT:g})")
        elif spot.get("nn_p") is not None:
            thr = self._nn_dot_threshold(base_cfg)
            if thr is not None and float(spot["nn_p"]) < thr:
                out.append(f"dust model p {float(spot['nn_p']):.2f} "
                           f"(DOT_NN_MIN_P, base ≥{thr:.2f})")
        else:
            ratio = contrast / max(texture, 0.1)
            if ratio < base_cfg.MIN_CONTRAST_TEXTURE_RATIO:
                out.append(f"contrast/texture {ratio:.1f} "
                           f"(MIN_CONTRAST_TEXTURE_RATIO, base ≥{base_cfg.MIN_CONTRAST_TEXTURE_RATIO:g})")
            area_frac = area / m2 if m2 else 0.0
            if area and area_frac < base_cfg.MIN_SPOT_AREA_FRAC:
                out.append(f"area {area_frac:.3g} [{int(area)}px²] "
                           f"(MIN_SPOT_AREA_FRAC, base ≥{base_cfg.MIN_SPOT_AREA_FRAC:g})")
            large_thr = base_cfg.LARGE_SPOT_AREA_THRESHOLD_FRAC * m2
            if area > large_thr and contrast < base_cfg.LARGE_SPOT_MIN_CONTRAST:
                out.append(f"large-spot contrast {contrast:.0f} "
                           f"(LARGE_SPOT_MIN_CONTRAST, base ≥{base_cfg.LARGE_SPOT_MIN_CONTRAST:g})")
            tier_area = base_cfg.TEXTURE_TIER_AREA_FRAC * m2
            small = area <= tier_area
            cap = (base_cfg.MAX_LOCAL_TEXTURE_SMALL if small
                   else base_cfg.MAX_LOCAL_TEXTURE_LARGE)
            if texture > cap:
                name = "MAX_LOCAL_TEXTURE_SMALL" if small else "MAX_LOCAL_TEXTURE_LARGE"
                out.append(f"texture {texture:.1f} ({name}, base ≤{cap:g})")
        return out

    @staticmethod
    def _nn_dot_threshold(cfg):
        """The p from which cfg's NN dust model accepts a dot (DOT_NN_MIN_P, or
        the model's own threshold), or None when cfg uses the gate cascade / the
        model can't load."""
        if not getattr(cfg, "DOT_NN_MODEL", ""):
            return None
        if getattr(cfg, "DOT_NN_MIN_P", 0.0) > 0:
            return float(cfg.DOT_NN_MIN_P)
        try:
            import dust_nn
            return float(dust_nn.get_model(cfg.DOT_NN_MODEL).threshold)
        except (OSError, ValueError, KeyError):
            return None

    def _boosted_cfg(self, base, boost):
        """A COPY of `base` (a tuning.Tuning) with the dust-sensitivity constants
        relaxed by `boost` (see BOOST_RELAX_* module constants). Values are coerced
        back to their tuning types. boost <= 1 returns `base` unchanged."""
        if boost <= 1.0:
            return base
        changes = {}
        # NB: the detection threshold is deliberately left at base (see the
        # BOOST_* header) — only acceptance gates are relaxed, so yield rises
        # monotonically with × instead of flooding.
        for name in BOOST_RELAX_DIV + BOOST_STROKE_DIV:
            if hasattr(base, name):
                val = getattr(base, name) / boost
                floor = BOOST_FLOOR.get(name)
                if floor is not None:
                    val = max(val, floor)
                changes[name] = _coerce_param(name, val)
        for name in BOOST_RELAX_MUL + BOOST_STROKE_MUL:
            if hasattr(base, name):
                val = getattr(base, name) * boost
                cap = BOOST_CAP.get(name)
                if cap is not None:
                    val = min(val, cap)
                changes[name] = _coerce_param(name, val)
        # an NN dust model decides the dots on top of those gates (it sees
        # their verdict): its acceptance probability is divided by × too
        thr = self._nn_dot_threshold(base)
        if thr is not None:
            changes["DOT_NN_MIN_P"] = max(thr / boost, 1e-4)
        try:
            return base._replace(**changes)
        except (ValueError, TypeError):
            return base

    def _toggle_boost_region(self, auto=False):
        """Arm / disarm the boost-region tool. `auto` picks the flavour: manual
        (⊕ button / G key — uses the × field) or AUTO (⚡ button — escalates until
        the region yields something). Clicking the SAME flavour again disarms;
        clicking the OTHER flavour switches while staying armed."""
        if self.boost_region_mode and self._boost_auto == auto:
            self.boost_region_mode = False      # same button again -> off
        else:
            self.boost_region_mode = True
            self._boost_auto = auto
        self._boost_drag_active = False
        self.canvas.delete("rubberband")
        if self.boost_region_mode:
            # Mutually exclusive with thread-draw.
            self.thread_draw_mode = False
            self.thread_draw_points = []
            self._clear_selection()
            strength = ("AUTO (escalates until it finds something)"
                        if self._boost_auto or self._boost_is_auto()
                        else f"×{self._boost_factor():g}")
            self._set_info_text(
                f"BOOST REGION MODE ON  [{strength}]\n"
                "  Drag a rectangle over dust the detector missed — it re-detects\n"
                "  THERE with raised sensitivity and adds the new spots (teal).\n"
                "  ⚡ Auto escalates automatically; ⊕ uses the × field.\n"
                "  Ctrl+drag still zooms.  G / Esc = exit.")
        else:
            self._set_info_text("Boost region mode off.")
        self._update_boost_btn()
        self._redraw_markers()

    def _update_boost_btn(self):
        """Reflect the armed/disarmed state on the two toolbar buttons (only the
        active flavour lights up)."""
        man_on = self.boost_region_mode and not self._boost_auto
        auto_on = self.boost_region_mode and self._boost_auto
        if hasattr(self, "boost_region_btn"):
            self.boost_region_btn.setText("◉ Boosting…" if man_on else "⊕ Boost region")
            set_fg(self.boost_region_btn, "#ffd24a" if man_on else "white")
        if hasattr(self, "boost_auto_btn"):
            self.boost_auto_btn.setText("◉ Auto…" if auto_on else "⚡ Auto")
            set_fg(self.boost_auto_btn, "#ffd24a" if auto_on else "white")

    def _boost_detect_region(self, ix1, iy1, ix2, iy2):
        """Re-detect ONLY the [ix1,iy1]-[ix2,iy2] rectangle at raised sensitivity on
        a background thread, then merge the NEW spots into the frame. Detection runs
        on a CROP (rectangle + context margin) via detect_dust.detect_region, so the
        cost scales with the rectangle — not the whole frame — which is what makes a
        boosted (reject-heavy) pass affordable. The crop stays faithful to a full
        detect: frame-fraction thresholds anchor to the FULL min_dim and the noise /
        brightness references are measured on the FULL frame (the detector still
        knows the region is a sub-part of the image, not 100% of it)."""
        if not self.images:
            return
        if getattr(self, "_bg_active", False) or getattr(self, "_detecting", False):
            self._set_info_text("Detection is busy — try the region again in a moment.")
            return
        img = self.images[self.current_idx]
        path = img.get("image_path")
        if not path or not os.path.isfile(path):
            self._set_info_text("No source image available for this frame.")
            return
        iw = float(img.get("width") or 0)
        ih = float(img.get("height") or 0)
        rx1 = max(0.0, min(iw, min(ix1, ix2)))
        rx2 = max(0.0, min(iw, max(ix1, ix2)))
        ry1 = max(0.0, min(ih, min(iy1, iy2)))
        ry2 = max(0.0, min(ih, max(iy1, iy2)))
        if (rx2 - rx1) < 2 or (ry2 - ry1) < 2:
            return
        # AUTO when the ⚡ tool armed it, or the × field asks for it (blank / "auto").
        auto = getattr(self, "_boost_auto", False) or self._boost_is_auto()
        base_eff = self._effective_cfg()
        ml = self._ml_model_path()
        idx = self.current_idx
        roi = (rx1, ry1, rx2, ry2)
        levels = list(BOOST_AUTO_LEVELS) if auto else [self._boost_factor()]

        # Snapshot the spots already on screen so the AUTO sweep can tell whether a
        # level produced anything NEW in the rectangle (dedup vs existing).
        existing_pts = []
        for e in (img.get("detected") or []):
            p = self._spot_rep_point(e)
            if p is not None:
                existing_pts.append((p[0], p[1], float(e.get("brush_radius_px") or 0)))

        def has_new(spots):
            for s in spots:
                p = self._spot_rep_point(s)
                if p is None:
                    continue
                px, py = p
                if not (rx1 <= px <= rx2 and ry1 <= py <= ry2):
                    continue
                r = float(s.get("brush_radius_px") or 0)
                if not any(math.hypot(px - ex, py - ey) <= max(3.0, 0.6 * (r + er))
                           for ex, ey, er in existing_pts):
                    return True
            return False

        self._detecting = True
        if not hasattr(self, "_boost_q"):
            self._boost_q = queue.Queue()
        self._boost_pending = (idx, roi, auto)
        if auto:
            self._show_canvas_message("Auto-boost: searching region …")
            status = "auto-boost…"
        else:
            self._show_canvas_message(f"Boost-detecting region (×{levels[0]:g}) …")
            status = f"boost ×{levels[0]:g}…"
        if hasattr(self, "_detect_status"):
            self._detect_status.setText(status)

        def work():
            import detect_dust
            try:
                last, used = [], levels[0]
                for lvl in levels:
                    cfg_l = self._boosted_cfg(base_eff, lvl)
                    spots, _rej, err, _ls = detect_dust.detect_region(
                        path, roi, ml_model_path=ml, cfg=cfg_l)
                    if err:
                        self._boost_q.put((idx, None, err, lvl))
                        return
                    spots = spots or []
                    last, used = spots, lvl
                    # AUTO: stop at the FIRST level that reveals something new (the
                    # minimal boost → fewest FPs). Single level: just take it.
                    if not auto or has_new(spots):
                        self._boost_q.put((idx, spots, None, lvl))
                        return
                self._boost_q.put((idx, last, None, used))   # auto: nothing new
            except Exception as ex:   # noqa: BLE001
                self._boost_q.put((idx, None, str(ex), None))

        threading.Thread(target=work, daemon=True).start()
        self.after(150, self._poll_boost_detect)

    def _poll_boost_detect(self):
        try:
            idx, spots, err, level = self._boost_q.get_nowait()
        except queue.Empty:
            self._set_analyzing_pct(min(85.0, getattr(self, "_prog_target", 0.0) + 1.0))
            self.after(150, self._poll_boost_detect)
            return
        self._detecting = False
        self._set_analyzing_pct(100.0)
        self._clear_canvas_message()
        if hasattr(self, "_detect_status"):
            self._detect_status.setText(("" if not err else f"error: {err}"))
        pend = getattr(self, "_boost_pending", None)
        self._boost_pending = None
        if spots is None or pend is None or idx != pend[0] or idx >= len(self.images):
            return
        _i, (rx1, ry1, rx2, ry2), auto = pend
        boost = float(level) if level else 1.0
        added = self._merge_boost_spots(idx, spots, rx1, ry1, rx2, ry2, boost)
        if added:
            # the new spots are detections the folder must keep (a saved
            # session's working copy, a darktable temp session)
            self._frame_spots_changed(self.images[idx])
            self._auto_save(self.images[idx]["stem"])
        if idx == self.current_idx:
            self.reset_selection()
            self._populate_items_list()
            self._redraw()
            self.update_counts()
        lead = f"Auto-boost stopped at ×{boost:g}" if auto else f"Boost ×{boost:g}"
        if added:
            self._set_info_text(
                f"{lead}: added {added} new spot(s) in the region.\n"
                f"  Marked BOOSTED (teal). Select a wrong one + Del removes it;\n"
                f"  scroll a selected spot to fix its radius.")
        elif auto:
            top = f"{BOOST_AUTO_LEVELS[-1]:g}"
            self._set_info_text(
                f"Auto-boost: nothing new up to ×{top} in that region.\n"
                f"  It may not be bright dust the detector can seed — add it by\n"
                f"  hand (Ctrl+click for a dot, T to draw a thread).")
        else:
            self._set_info_text(
                f"{lead}: no new dust found in that region.\n"
                f"  Raise × (or leave it blank / 'auto' to auto-escalate), then drag.")

    def _merge_boost_spots(self, idx, spots, rx1, ry1, rx2, ry2, boost):
        """Append the boosted detection's NEW in-region spots to img['detected'],
        tagged boosted (so they render distinctly and carry a note in the info
        panel). Skips any spot that coincides with one already present. Returns the
        number added."""
        img = self.images[idx]
        existing = list(img.get("detected") or [])

        placed = []   # (x, y, brush_radius_px) of everything already on screen
        for e in existing:
            p = self._spot_rep_point(e)
            if p is not None:
                placed.append((p[0], p[1], float(e.get("brush_radius_px") or 0)))

        added = 0
        for s in spots:
            p = self._spot_rep_point(s)
            if p is None:
                continue
            px, py = p
            if not (rx1 <= px <= rx2 and ry1 <= py <= ry2):
                continue
            r = float(s.get("brush_radius_px") or 0)
            if any(math.hypot(px - ex, py - ey) <= max(3.0, 0.6 * (r + er))
                   for ex, ey, er in placed):
                continue
            sp = dict(s)
            sp["boosted"] = True
            sp["boost_factor"] = float(boost)
            existing.append(sp)
            placed.append((px, py, r))
            added += 1
        if added:
            img["detected"] = existing
        return added

    # ------------------------------------------------------------------
    # Layout / text hooks
    # ------------------------------------------------------------------

    def build_left_info(self, parent):
        # Keep the left panel minimal — only the image list. The per-frame status
        # (dims / detected / rejected) lives in the bottom "Selected" box via
        # default_info_text; the visibility toggles are View-menu checkbuttons;
        # the legend + shortcuts are Help-menu popups — all like auto_negadoctor.
        self.status_label.hide()

    # Marker legend + the full mouse/key reference live on the Help menu (popups),
    # NOT in the left panel — same as auto_negadoctor.
    _LEGEND_ENTRIES = [
        ("●", "#00cc44", "Detected spot"),
        ("●", "#20d0ff", "Detected spot (boosted region re-detect)"),
        ("●", "#ff44cc", "Radius mismatch vs baseline"),
        ("✕", "#ff3333", "False positive"),
        ("●", "#ff8800", "Rejected candidate"),
        ("✚", "#00ffff", "Missed dust (added)"),
        ("╱", "#00ffff", "Missed thread (drawn)"),
        ("□", "#00cc44", "Heal source (- - line)"),
        ("○", "#00cc44", "Source brush (dashed)"),
        ("□", "#ff4444", "Baseline source (mismatch)"),
        ("○", "#ff9900", "Baseline radius (dashed, zoom in)"),
        ("○", "#00ddff", "Corrected radius (annotated)"),
    ]

    def build_feature_menus(self, menubar):
        """The 'Annotate' cascade — the edit actions that used to be the
        lower-left button column (SHOW_BOTTOM_BUTTONS is False, like
        auto_negadoctor). 'Remove (hand-added / boosted)' is enabled only when
        something removable is selected (_removable_selected;
        self.remove_missed_btn is that menu QAction)."""
        ann = self.menu_cascade(menubar, "Annotate")
        self.menu_command(ann, "Rejected → Missed", self._mark_rejected_as_missed, "R")
        self.menu_command(ann, "Mark false positive", self._mark_fp, "M")
        self.menu_command(ann, "Clear FP mark", self._clear_fp, "C")
        self.remove_missed_btn = self.menu_command(
            ann, "Remove (hand-added / boosted)", self._remove_missed, "Del",
            enabled=False)
        ann.addSeparator()
        self.menu_command(ann, "Draw missed thread", self._toggle_thread_draw, "T")
        self.menu_command(ann, "Boost region (find missed dust)",
                          lambda: self._toggle_boost_region(auto=False), "G")
        self.menu_command(ann, "Auto-boost region (escalate to find something)",
                          lambda: self._toggle_boost_region(auto=True))
        ann.addSeparator()
        self.menu_command(ann, "Clear selection", self._clear_selection)
        gt = self.menu_cascade(menubar, "Ground truth")
        self.menu_command(gt, "Save as ground-truth roll…", self._save_as_gt_roll,
                          enabled=self._gt_source is None)
        # a saved session is read-only: this is the only way to keep edits
        self.menu_command(gt, "Save as new ground-truth session…",
                          self._save_as_new_gt_session,
                          enabled=self._gt_source is not None)
        gt.addSeparator()
        how = self.menu_cascade(gt, "Re-detect keeps the approved result by")
        self.menu_radio(how, "Healed picture (what the brushes heal to)",
                        self._gt_match_var, "picture", self._on_gt_match_mode)
        self.menu_radio(how, "Brushes (each brush as it was)",
                        self._gt_match_var, "brush", self._on_gt_match_mode)

    # -- Ground truth → Save as ground-truth roll… (retouch_gt, common/gt_store) --
    def _gt_roll_dialog(self, guess):
        """Ask the roll id + session folder. Returns (roll_id, session_name) or
        None."""
        from PySide6 import QtWidgets
        from common import gt_store as gs
        dlg = QtWidgets.QDialog(self.root)
        dlg.setWindowTitle("Save as ground-truth roll")
        form = QtWidgets.QFormLayout(dlg)
        intro = QtWidgets.QLabel(
            "Copies this session's detections + markings and hard-links its JPEG "
            "exports into the calibration fixtures — the dust calibration's ground "
            "truth.\n\nYou reviewed the dust: a frame you didn't touch counts as "
            "correct exactly as shown, and each frame's ground truth is the brushes "
            "it shows now (what darktable gets on apply).")
        intro.setWordWrap(True)
        form.addRow(intro)
        roll_edit = QtWidgets.QLineEdit(guess or "")
        form.addRow("roll id", roll_edit)
        sess_edit = QtWidgets.QLineEdit(gs.default_session_name())
        form.addRow("session folder", sess_edit)
        form.addRow(QtWidgets.QLabel("→ auto_retouch/tests/fixtures/rolls/<roll id>/"))
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok
                                        | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return None
        return roll_edit.text().strip(), sess_edit.text().strip()

    def _gt_save_refusal(self):
        """Why this window can't be saved as a ground-truth roll, or None."""
        import retouch_gt
        if not self.images:
            return "there are no frames"
        if getattr(self, "review_mode", False):
            return "a calibration review session isn't ground truth"
        if getattr(self, "sensor_mode", False):
            return "a sensor-dust session isn't film-dust ground truth"
        if (self._gt_source is not None
                or retouch_gt.STORE.gt_session_roll(self.session_dir, retouch_gt.ROLLS_DIR)):
            return ("this window shows a saved ground-truth session — use Ground "
                    "truth → Save as new ground-truth session… to keep edits")
        pending = [im["stem"] for im in self.images if im.get("_detect_pending")]
        if pending:
            return (f"detection is still running ({len(pending)} frame(s) to go) — "
                    "save once every frame shows its spots")
        return None

    def _save_as_gt_roll(self):
        """Put this session's frames + detections + markings into the
        calibration fixtures (retouch_gt.STORE.save_gt_roll), each frame's
        marking carrying the spots the screen shows."""
        from PySide6 import QtWidgets
        import retouch_gt
        from common import gt_store as gs
        title = "Save as ground-truth roll"
        why = self._gt_save_refusal()
        if why:
            QtWidgets.QMessageBox.information(self.root, title, f"Can't save: {why}.")
            return
        # the folder must hold what the screen shows: the detections the
        # markings index into, and every frame's marking
        self._persist_debug_spots()
        for img in self.images:
            if img["stem"] not in self.annotations:
                self.annotations[img["stem"]] = self.new_annotation_state(img)
            self._auto_save(img["stem"])
        got = self._gt_roll_dialog(gs.guess_roll_id(self.session_dir))
        if not got:
            return
        roll_id, session_name = got
        lines = []
        try:
            retouch_gt.STORE.save_gt_roll(
                self.session_dir, roll_id, session_name, reviewed=["dust"],
                stems=[im["stem"] for im in self.images],
                rolls_dir=retouch_gt.ROLLS_DIR, shown=self._shown_records(),
                log=lines.append)
            report = retouch_gt.check_text()
        except Exception as e:   # noqa: BLE001
            QtWidgets.QMessageBox.critical(self.root, title, str(e))
            return
        QtWidgets.QMessageBox.information(self.root, title,
                                          "\n".join(lines) + "\n\n" + report)

    # -- a saved ground-truth session is read-only: Save as new -----------------
    # GT_UNSAVED_CHOICE / GT_RECOVER_CHOICE / GT_NEW_SESSION_NAME answer the
    # questions without a dialog (tests): "save" / "discard" / "cancel", True
    # (recover) / False, and the new session's folder name.
    GT_UNSAVED_CHOICE = None
    GT_RECOVER_CHOICE = None
    GT_NEW_SESSION_NAME = None

    def _gt_new_session_dialog(self, roll_id, old_session):
        """Ask the new session's folder name. Returns it, or None."""
        if self.GT_NEW_SESSION_NAME is not None:
            return self.GT_NEW_SESSION_NAME
        from PySide6 import QtWidgets
        from common import gt_store as gs
        dlg = QtWidgets.QDialog(self.root)
        dlg.setWindowTitle("Save as new ground-truth session")
        form = QtWidgets.QFormLayout(dlg)
        intro = QtWidgets.QLabel(
            f"Saves what this window shows as a NEW session of roll {roll_id}. "
            f"{old_session} stays as it is (a saved session never changes); this "
            "window then shows the new one.\n\nYou reviewed the dust: a frame you "
            "didn't touch counts as correct exactly as shown.")
        intro.setWordWrap(True)
        form.addRow(intro)
        sess_edit = QtWidgets.QLineEdit(gs.default_session_name())
        form.addRow("session folder", sess_edit)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok
                                        | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return None
        return sess_edit.text().strip() or None

    def _save_as_new_gt_session(self):
        """Ground truth → Save as new ground-truth session… (a saved session,
        which is read-only): write what the window shows — its working copy — as
        a new session of the same roll (retouch_gt.STORE.save_gt_session_as);
        the window then shows the new session (read-only too, on a fresh working
        copy). The opened session is never written. Returns True when saved."""
        from PySide6 import QtWidgets
        import retouch_gt
        title = "Save as new ground-truth session"
        if not self.images or self._gt_source is None:
            return False
        busy = [im["stem"] for im in self.images if im.get("_detect_pending")]
        if (busy or getattr(self, "_detecting", False) or self._gt_approved
                or self._gt_rematching):
            QtWidgets.QMessageBox.information(
                self.root, title, "Wait for the detection to finish first.")
            return False
        roll_dir, old = retouch_gt.STORE.gt_session_roll(self._gt_source,
                                                         retouch_gt.ROLLS_DIR)
        # the working copy must be what the screen shows: every frame's marking
        # (+ its shown record) next to the detections it indexes into
        shown = self._shown_records()
        for img in self.images:
            self._auto_save(img["stem"])
        name = self._gt_new_session_dialog(roll_dir.name, old)
        if not name:
            return False
        lines = []
        try:
            res = retouch_gt.STORE.save_gt_session_as(
                self.session_dir, name, reviewed=["dust"],
                stems=[im["stem"] for im in self.images], shown=shown,
                log=lines.append, source=self._gt_source,
                rolls_dir=retouch_gt.ROLLS_DIR)
        except Exception as e:   # noqa: BLE001
            QtWidgets.QMessageBox.critical(self.root, title, str(e))
            return False
        new = Path(res["session"])
        lines.append(f"{old} is unchanged (a saved session never changes).")
        self._gt_repoint(new)
        lines.append(f"This window now shows {new.name}: further edits need "
                     "another Save as new.")
        if self.GT_NEW_SESSION_NAME is None:      # no dialog in tests
            QtWidgets.QMessageBox.information(
                self.root, title, "\n".join(lines) + "\n\n" + "\n".join(
                    retouch_gt.roll_check_lines(roll_dir)))
        else:
            print("\n".join(lines))
        return True

    def _open_gt_working_copy(self, source):
        """A fresh working copy of saved session `source`, after dealing with
        the copies a crashed window left behind: one holding edits is offered
        back (newest first; the edits then count as unsaved), one without is
        removed. A copy of a window still running is left alone, and one that
        another window opening this session takes first is skipped."""
        import retouch_gt
        from common import gt_store as gs
        store, root = retouch_gt.STORE, retouch_gt.WORK_ROOT
        work = store.open_working_copy(source, root=root, rolls_dir=retouch_gt.ROLLS_DIR)
        for old, changed in store.leftover_copies(source, root=root):
            old = gs.claim_leftover(old)
            if old is None:         # another window opening this session took it
                continue
            if not changed:
                gs.discard_working_copy(old)
                continue
            if self._ask_recover(source, old, store.changed_frames(old)):
                store.recover_into(old, work)
                gs.discard_working_copy(old)
                break               # any older ones are offered next time
            gs.discard_working_copy(old)
        return work

    def _ask_recover(self, source, old, frames):
        """A window editing this session ended without closing (a crash) and
        left unsaved edits in `old`: recover them? True = yes."""
        if self.GT_RECOVER_CHOICE is not None:
            return bool(self.GT_RECOVER_CHOICE)
        from PySide6 import QtWidgets
        import datetime as _dt
        when = _dt.datetime.fromtimestamp(Path(old).stat().st_mtime)
        names = ", ".join(frames[:8]) + (" …" if len(frames) > 8 else "")
        ans = QtWidgets.QMessageBox.question(
            None, "Unsaved ground-truth edits found",
            f"A window editing {source.parent.name} · {source.name} ended without "
            f"closing ({when:%Y-%m-%d %H:%M}) and left unsaved edits on "
            f"{len(frames)} frame(s): {names}\n\n"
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
        import retouch_gt
        return retouch_gt.STORE.work_changed(self._gt_work)

    def _gt_repoint(self, session):
        """Show saved session `session` (just saved): a fresh working copy of it,
        the old one removed."""
        import retouch_gt
        from common import gt_store as gs
        old = self._gt_work
        self._gt_source = Path(session).resolve()
        self._gt_work = retouch_gt.STORE.open_working_copy(
            self._gt_source, root=retouch_gt.WORK_ROOT, rolls_dir=retouch_gt.ROLLS_DIR)
        self.session_dir = self.export_dir = self._session_dir = str(self._gt_work)
        gs.discard_working_copy(old)
        self._gt_installed = {}      # what was just saved is the approved result
        self._update_title()

    def _ask_unsaved_gt(self):
        """Closing with unsaved edits in a saved (read-only) session: "save" /
        "discard" / "cancel"."""
        if self.GT_UNSAVED_CHOICE is not None:
            return self.GT_UNSAVED_CHOICE
        from PySide6 import QtWidgets
        import retouch_gt
        box = QtWidgets.QMessageBox(self.root)
        box.setWindowTitle("Unsaved ground-truth edits")
        box.setIcon(QtWidgets.QMessageBox.Warning)
        frames = retouch_gt.STORE.changed_frames(self._gt_work)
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

    # -- a preset switch keeps the picture a ground-truth frame approved --------
    @staticmethod
    def _brush_key(s):
        """What a brush heals: kind, radius, position (a dot's centre / a
        stroke's path), healing source. Two spots with the same key heal the
        same pixels the same way."""
        kind = "stroke" if s.get("kind") == "stroke" else "dot"
        where = (tuple((float(x), float(y)) for x, y in s.get("path") or [])
                 if kind == "stroke" else (float(s["cx"]), float(s["cy"])))
        src = ((float(s["src_cx"]), float(s["src_cy"]))
               if s.get("src_cx") is not None and s.get("src_cy") is not None else None)
        return kind, float(s["brush_radius_px"]), where, src

    @staticmethod
    def _same_radius(ra, rb, rel=GT_SAME_BRUSH_REL):
        """Radii of the same brush (within `rel` of the larger)."""
        return abs(ra - rb) <= rel * max(abs(ra), abs(rb))

    @staticmethod
    def _near_point(pa, pb, tol):
        """Two positions (or two 'none's) within `tol`."""
        if pa is None or pb is None:
            return pa is None and pb is None
        return math.hypot(pa[0] - pb[0], pa[1] - pb[1]) <= tol

    @classmethod
    def _near_place(cls, ka, kb, tol):
        """A dot's centre / a thread's path points within `tol`."""
        if ka[0] == "stroke":
            return (len(ka[2]) == len(kb[2])
                    and all(cls._near_point(p, q, tol) for p, q in zip(ka[2], kb[2])))
        return cls._near_point(ka[2], kb[2], tol)

    @classmethod
    def _same_brush(cls, ka, kb, rel=GT_SAME_BRUSH_REL):
        """Two _brush_keys heal the same (`rel`, default GT_SAME_BRUSH_REL; 0 =
        exactly): one kind, radii within it, place + source within it of the
        radius."""
        if ka[0] != kb[0] or not cls._same_radius(ka[1], kb[1], rel):
            return False
        tol = rel * max(abs(ka[1]), abs(kb[1]))
        return cls._near_place(ka, kb, tol) and cls._near_point(ka[3], kb[3], tol)

    @classmethod
    def _same_brush_sets(cls, a_spots, b_spots, rel=GT_SAME_BRUSH_REL):
        """Both spot lists heal with the same brushes (_same_brush with `rel`,
        one to one; the order doesn't count)."""
        left = sorted(map(cls._brush_key, b_spots))
        rest = []
        for k in sorted(map(cls._brush_key, a_spots)):
            if k in left:
                left.remove(k)
            else:
                rest.append(k)
        for k in rest:
            i = next((i for i, m in enumerate(left) if cls._same_brush(k, m, rel)), None)
            if i is None:
                return False
            left.pop(i)
        return not left

    def _gt_keep_approved(self, img, approved, same=None):
        """The annotation state that makes the frame's NEW detections show the
        result it showed before (`approved` — the saved session's spot set,
        with any edit made in this window).

        PICTURE mode (`same` = retouch_gt.same_picture's (approved indices,
        detection indices)): where the new detection heals to the same picture
        (the score's regions + tolerance) its brushes are shown as detected and
        the approved ones there need nothing (counts['picture'] /
        ['picture_det']); everywhere else brush by brush (a real difference
        there — e.g. a moved source — must not turn a radius a hair off into a
        blue 'corrected' marker too).
        BRUSH mode (`same` None): brush by brush everywhere.
        Brush by brush, a hair off (GT_SAME_BRUSH_REL) counts as the same brush
        (counts['near']).

        Brush by brush: a detection that IS an approved brush stays as
        detected; the same spot (kind + centre) healed another way gets your
        radius / source / thread-path override; an approved brush no detection
        reproduces becomes missed dust / a missed thread; every other detection
        is marked false positive. Returns (state, counts)."""
        det = img.get("detected") or []
        ann = self.new_annotation_state(img)
        counts = {"picture": 0, "picture_det": 0, "kept": 0, "near": 0,
                  "overridden": 0, "fp": 0, "missed": 0}
        rel, used = GT_SAME_BRUSH_REL, set()
        if same is not None:
            same_a, same_b = same
            used = set(same_b)
            counts["picture"], counts["picture_det"] = len(same_a), len(same_b)
            approved = [a for i, a in enumerate(approved) if i not in same_a]
        free = {}
        for j, d in enumerate(det):
            if j not in used:
                free.setdefault(self._brush_key(d), []).append(j)
        near = []
        for a in approved:
            js = free.get(self._brush_key(a))
            if js:
                used.add(js.pop(0))
                counts["kept"] += 1
            else:
                near.append(a)
        pending = [] if rel > 0 else near
        for a in (near if rel > 0 else []):   # the same brush, a hair off
            ka = self._brush_key(a)
            j = next((j for j, d in enumerate(det) if j not in used
                      and self._same_brush(ka, self._brush_key(d), rel)), None)
            if j is None:
                pending.append(a)
            else:
                used.add(j)
                counts["kept"] += 1
                counts["near"] += 1
        for a in pending:
            ka = self._brush_key(a)
            j = next((j for j, d in enumerate(det) if j not in used
                      and self._brush_key(d)[0] == ka[0]
                      and a.get("cx") is not None and d.get("cx") is not None
                      and (float(a["cx"]), float(a["cy"])) == (float(d["cx"]),
                                                               float(d["cy"]))
                      and (ka[3] is not None or self._brush_key(d)[3] is None)), None)
            if j is None:
                if ka[0] == "stroke":
                    ms = {"path": [[float(x), float(y)] for x, y in a["path"]],
                          "stroke_width_px": float(a.get("stroke_width_px")
                                                   or a["brush_radius_px"]),
                          "brush_radius_px": float(a["brush_radius_px"])}
                    if ka[3] is not None:
                        ms["src_cx"], ms["src_cy"] = ka[3]
                    ann["missed_strokes"].append(ms)
                else:
                    md = {"cx": float(a["cx"]), "cy": float(a["cy"]),
                          "brush_radius_px": float(a["brush_radius_px"])}
                    if a.get("radius_px") is not None:
                        md["radius_px"] = float(a["radius_px"])
                    if ka[3] is not None:
                        md["src_cx"], md["src_cy"] = ka[3]
                    ann["missed_dust"].append(md)
                counts["missed"] += 1
                continue
            used.add(j)
            kd = self._brush_key(det[j])
            tol = rel * max(abs(ka[1]), abs(kd[1]))
            if not self._same_radius(ka[1], kd[1], rel):
                ann["radius_overrides"][j] = ka[1]
            if not self._near_point(ka[3], kd[3], tol):
                ann["source_overrides"][j] = ka[3]
            if ka[0] == "stroke" and not self._near_place(ka, kd, tol):
                ann["path_overrides"][j] = [[x, y] for x, y in ka[2]]
            counts["overridden"] += 1
        ann["false_positives"] = set(range(len(det))) - used
        counts["fp"] = len(ann["false_positives"])
        return ann, counts

    def _install_gt_approved(self, img, captured, mode="brush", same=None):
        """After a 'Detect with:' re-detect of a saved ground-truth frame: keep
        its result (_gt_keep_approved), check the frame now shows the brushes
        that takes (their order may differ — it only matters where two
        overlap), write its detections + marking into the working copy.
        `captured` = (approved spot set, [(cx, cy, note)] of the noted spots);
        `mode` = "picture" with `same` = retouch_gt.same_picture's answer (an
        error text when it failed: then brush by brush, said in the note) or
        "brush". Recorded in _gt_installed (the next re-detect / a mode switch
        start from the same approved set). Returns the info-panel note."""
        stem = img["stem"]
        approved, notes = captured
        failed = same if isinstance(same, str) else None
        pic = mode == "picture" and same is not None and failed is None
        old = self.annotations.get(stem) or {}
        ann, n = self._gt_keep_approved(img, approved, same if pic else None)
        # what isn't part of the picture stays: the frame's detection-param
        # edits, and each note on a spot detected at the same place again
        ann["param_overrides"] = dict(old.get("param_overrides") or {})
        det = img.get("detected") or []
        lost_notes = 0
        for cx, cy, text in notes:
            j = next((j for j, d in enumerate(det) if d.get("cx") is not None
                      and (float(d["cx"]), float(d["cy"])) == (cx, cy)), None)
            if j is None:
                lost_notes += 1
            else:
                ann["spot_notes"][j] = text
        self.annotations[stem] = ann
        # the self-check (a logic error = a wrong, missing or extra brush) allows
        # GT_SAME_BRUSH_REL in both modes: an approved dot no detection
        # reproduces is shown as missed dust, which missed_dust_to_spot lifts to
        # today's smallest brush (MIN_BRUSH_FRAC of the short side — darktable
        # heals nothing smaller) — the June floor sat 0.1% below it on
        # 2512-2601-1's DSC_0002: the same picture, darktable gets the same
        shown = self._final_spots_for_apply(img)
        if pic:
            same_a, same_b = same
            expect = ([a for i, a in enumerate(approved) if i not in same_a]
                      + [d for j, d in enumerate(det) if j in same_b])
            ok = self._same_brush_sets(shown, expect)
        else:
            ok = self._same_brush_sets(shown, approved)
        self._frame_spots_changed(img)
        self._auto_save(stem)
        self._gt_installed[stem] = {"captured": captured, "mode": mode,
                                    "sig": self._ann_sig(stem)}
        head = (f"Detected {stem} again with "
                f"'{img.get('_detected_with') or self._preset_var.get()}'. A saved "
                "ground-truth frame keeps the result it showed")
        tail = (f"{n['overridden']} with your radius / source / path,\n  "
                f"{n['fp']} new detection(s) marked false positive, {n['missed']} "
                "approved brush(es) the preset doesn't find kept as missed.")
        near = (f" ({n['near']} a hair off — within {GT_SAME_BRUSH_REL:.0%} of the "
                "radius: the same brush)" if n["near"] else "")
        if pic:
            note = (head + " — compared by the healed picture:\n"
                    f"  where the new detection heals to the same picture "
                    f"({n['picture']} approved brush(es)) its {n['picture_det']} "
                    f"brush(es) are shown as detected;\n  elsewhere {n['kept']} "
                    "detected as they were" + near + ", " + tail)
        else:
            note = (head + " — compared brush by brush:\n"
                    f"  {n['kept']} brush(es) detected as they were" + near + ", "
                    + tail)
            if failed:
                note += f"\n  (the healed-picture comparison failed: {failed})"
        if lost_notes:
            note += (f"\n  {lost_notes} note(s) were on spots this preset doesn't "
                     "detect at the same place — dropped.")
        if not ok:
            note += ("\n  WARNING: the frame does NOT show exactly the approved "
                     "brushes now — check it before saving.")
            print(f"WARNING: {stem}: the approved spot set could not be rebuilt "
                  "exactly after the re-detect")
        return note

    def _ann_sig(self, stem):
        """A frame's marking as text: has it been edited since? (_gt_installed)"""
        return json.dumps(self.serialize_annotations(stem), sort_keys=True, default=str)

    def _gt_capture(self, img):
        """(approved spot set, [(cx, cy, note)]) a re-detect of a saved
        ground-truth frame must keep: the set the last re-detect kept while you
        haven't edited the frame since — else each switch would take the
        previous match (picture mode: other brushes, the same picture) as the
        approved one and drift —, otherwise what the frame shows now."""
        rec = self._gt_installed.get(img["stem"])
        if rec is not None and rec["sig"] == self._ann_sig(img["stem"]):
            return copy.deepcopy(rec["captured"])
        det = img.get("detected") or []
        notes = [(float(det[i]["cx"]), float(det[i]["cy"]), text) for i, text in
                 ((self.annotations.get(img["stem"]) or {}).get("spot_notes")
                  or {}).items() if i < len(det) and det[i].get("cx") is not None]
        return copy.deepcopy(self._final_spots_for_apply(img)), notes

    @staticmethod
    def _same_picture_safe(path, approved, spots):
        """retouch_gt.same_picture on the frame's export (any thread), or the
        error text when it fails."""
        try:
            import retouch_gt
            return retouch_gt.same_picture(retouch_gt.load_gray(path), approved, spots)
        except Exception as ex:   # noqa: BLE001
            print(f"WARNING: the healed-picture comparison failed: {ex}")
            return str(ex) or type(ex).__name__

    def _on_gt_match_mode(self):
        """Ground truth → Re-detect keeps the approved result by …"""
        self._reapply_gt_match(announce=True)

    def _reapply_gt_match(self, announce=False):
        """Redo the match of every re-detected ground-truth frame matched under
        the other mode and not edited since (_gt_installed). A frame edited
        since keeps its marks: the mode applies to its next re-detect. Waits
        for a running detection (_poll_detect calls again)."""
        if (getattr(self, "_detecting", False) or getattr(self, "_bg_active", False)
                or self._gt_rematching or not self.alive):
            return
        mode = self._gt_match_var.get()
        todo, edited = [], 0
        for i, im in enumerate(self.images):
            rec = self._gt_installed.get(im["stem"])
            if rec is None or rec["mode"] == mode:
                continue
            if rec["sig"] == self._ann_sig(im["stem"]):
                todo.append(i)
            else:
                edited += 1
        if not todo:
            if announce and edited:
                self._set_info_text(self._rematch_summary(mode, 0, edited))
            return
        if mode == "brush":
            self._finish_rematch([(i, None) for i in todo], mode, edited)
            return
        self._gt_rematching = True
        jobs = [(i, self.images[i].get("image_path"),
                 copy.deepcopy(self._gt_installed[self.images[i]["stem"]]["captured"][0]),
                 copy.deepcopy(self.images[i].get("detected") or [])) for i in todo]
        self._show_canvas_message(
            f"Comparing healed pictures ({len(jobs)} frame(s)) …")
        q = queue.Queue()
        threading.Thread(target=lambda: q.put(
            [(i, self._same_picture_safe(p, a, d)) for i, p, a, d in jobs]),
            daemon=True).start()
        self.after(150, self._poll_rematch, q, edited)

    def _poll_rematch(self, q, edited):
        try:
            results = q.get_nowait()
        except queue.Empty:
            self.after(150, self._poll_rematch, q, edited)
            return
        self._gt_rematching = False
        self._clear_canvas_message()
        if self._gt_match_var.get() != "picture":     # switched back meanwhile
            self.after_idle(self._reapply_gt_match)
            return
        self._finish_rematch(results, "picture", edited)

    def _finish_rematch(self, results, mode, edited):
        """Install each (frame index, same) under `mode` — skipping a frame
        edited meanwhile — and refresh the frame on screen."""
        note, done = None, 0
        for i, same in results:
            img = self.images[i]
            rec = self._gt_installed.get(img["stem"])
            if rec is None or rec["sig"] != self._ann_sig(img["stem"]):
                edited += 1
                continue
            n = self._install_gt_approved(img, rec["captured"], mode, same)
            done += 1
            if i == self.current_idx:
                note = n
        self.reset_selection()
        self._populate_items_list()
        self._redraw()
        self.update_counts()
        summary = self._rematch_summary(mode, done, edited)
        self._set_info_text(f"{note}\n\n{summary}" if note else summary)

    @staticmethod
    def _rematch_summary(mode, done, edited):
        how = "by the healed picture" if mode == "picture" else "brush by brush"
        text = f"Matched {done} re-detected ground-truth frame(s) again, {how}."
        if edited:
            text += (f" {edited} frame(s) you edited since their re-detect keep "
                     "their marks (the mode applies to their next re-detect).")
        return text

    def _frame_spots_changed(self, img):
        """A frame's detections changed in this window (a 'Detect with:' re-detect,
        a boost): write them to its {stem}_debug_spots.json, so the folder's
        markings (which index into them) and its detections agree — in a saved
        session's working copy (Save as new writes it) and a darktable temp
        session. Other folders keep the files they had."""
        if getattr(self, "review_mode", False) or img.get("_detect_pending"):
            return
        if self._gt_work is None and not getattr(self, "_run_mode", False):
            return
        import detect_dust
        p = Path(getattr(self, "_session_dir", None) or self.session_dir) \
            / f"{img['stem']}_debug_spots.json"
        try:
            data = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
        except ValueError:
            data = {}
        if not isinstance(data, dict) or not data:
            data = {"stem": img["stem"], "image_path": img.get("image_path") or "",
                    "width": int(img.get("width") or 0),
                    "height": int(img.get("height") or 0)}
        data["detected"] = img.get("detected") or []
        data["rejected"] = img.get("rejected") or []
        with open(p, "w") as f:
            json.dump(data, f, indent=2, cls=detect_dust.NumpyEncoder)

    def bind_feature_keys(self):
        self.bind_key("<m>", lambda e: self._mark_fp())
        self.bind_key("<M>", lambda e: self._mark_fp())
        self.bind_key("<c>", lambda e: self._clear_fp())
        self.bind_key("<C>", lambda e: self._clear_fp())
        self.bind_key("<Delete>", lambda e: self._remove_missed())
        self.bind_key("<BackSpace>", lambda e: self._remove_missed())
        self.bind_key("<r>", lambda e: self._on_r_key())
        self.bind_key("<R>", lambda e: self._on_r_key())
        self.bind_key("<t>", lambda e: self._toggle_thread_draw())
        self.bind_key("<T>", lambda e: self._toggle_thread_draw())
        self.bind_key("<g>", lambda e: self._toggle_boost_region())
        self.bind_key("<G>", lambda e: self._toggle_boost_region())
        self.bind_key("<v>", lambda e: self._toggle_heal_preview())
        self.bind_key("<V>", lambda e: self._toggle_heal_preview())
        self.bind_key("<Return>", lambda e: self._finish_thread())
        self.bind_key("<Escape>", lambda e: self._on_escape())

    def image_status_text(self, img_dict):
        detected = img_dict.get("detected") or []
        rejected_list = img_dict.get("rejected") or []
        t = img_dict.get("processing_time_s")
        time_str = f"\nprocessed in {t:.1f}s" if t is not None else ""
        if self.run_wall_time_s is not None:
            time_str += f"\nrun total {self.run_wall_time_s:.1f}s"
        return (f"{img_dict['width']} × {img_dict['height']} px\n"
                f"{len(detected)} detected\n{len(rejected_list)} rejected candidates"
                f"{time_str}")

    def default_info_text(self):
        # The per-frame status (dims / detected / rejected / timings) now lives
        # here in the bottom "Selected" box (the left status label is hidden).
        head = ""
        if self.images:
            head = self.image_status_text(self.images[self.current_idx]) + "\n\n"
        return (head + "No marker selected.\n"
                "Click a marker or Ctrl+Click to add missed dust.")

    def _nothing_selected(self):
        return (not self.selected_detected and not self.selected_rejected
                and not self.selected_missed and self.selected_source is None
                and self.selected_keypoint is None
                and self.selected_missed_stroke is None)

    def update_counts(self):
        self._update_count_label()
        # Detection can land after the box was first filled (run-mode streaming),
        # so refresh the per-frame status while nothing is selected.
        if self._nothing_selected():
            self._set_info_text(self.default_info_text())

    # ------------------------------------------------------------------
    # Note hooks (free-text user annotation per object)
    # ------------------------------------------------------------------

    def get_selected_note(self):
        ann = self.annotations[self.images[self.current_idx]["stem"]]
        if len(self.selected_detected) == 1:
            idx = next(iter(self.selected_detected))
            return ann["spot_notes"].get(idx, "")
        if len(self.selected_missed) == 1:
            idx = next(iter(self.selected_missed))
            if idx < len(ann["missed_dust"]):
                return ann["missed_dust"][idx].get("note", "")
        if self.selected_missed_stroke is not None:
            ms_list = ann.get("missed_strokes", [])
            if self.selected_missed_stroke < len(ms_list):
                return ms_list[self.selected_missed_stroke].get("note", "")
        return None

    def set_selected_note(self, text):
        ann = self.annotations[self.images[self.current_idx]["stem"]]
        if len(self.selected_detected) == 1:
            idx = next(iter(self.selected_detected))
            if text:
                ann["spot_notes"][idx] = text
            else:
                ann["spot_notes"].pop(idx, None)
        elif len(self.selected_missed) == 1:
            idx = next(iter(self.selected_missed))
            if idx < len(ann["missed_dust"]):
                if text:
                    ann["missed_dust"][idx]["note"] = text
                else:
                    ann["missed_dust"][idx].pop("note", None)
        elif self.selected_missed_stroke is not None:
            ms_list = ann.get("missed_strokes", [])
            if self.selected_missed_stroke < len(ms_list):
                if text:
                    ms_list[self.selected_missed_stroke]["note"] = text
                else:
                    ms_list[self.selected_missed_stroke].pop("note", None)

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def overlay_tags(self):
        return ("detected", "rejected", "fp", "missed", "source", "sel")

    def _get_source(self, stem, spot_idx, spot):
        """Return (src_cx, src_cy) for a spot — user override first, then auto-detected."""
        overrides = self.annotations[stem].get("source_overrides", {})
        if spot_idx in overrides:
            return overrides[spot_idx]
        src_cx = spot.get("src_cx")
        src_cy = spot.get("src_cy")
        if src_cx is not None and src_cy is not None:
            return (src_cx, src_cy)
        return None

    def _source_buffers_for(self, img_dict):
        """Cached (img_lab, L_f32, local_std, w, h) for the current frame's source
        image, used to recommend a healing source for a hand-added missed dust.
        None when the source JPG can't be loaded (e.g. not present in the folder)."""
        stem = img_dict["stem"]
        if stem in self._missed_buffers:
            return self._missed_buffers[stem]
        path = img_dict.get("image_path")
        buffers = None
        if path and os.path.exists(path):
            try:
                import detect_dust
                buffers = detect_dust.prepare_source_buffers(path)
            except Exception:
                buffers = None
        self._missed_buffers[stem] = buffers
        return buffers

    def _seed_missed_dust(self, img_dict, md):
        """Fill a missed-dust entry's heal radius + recommended source IN PLACE
        (idempotent: keeps any value already set). Makes the hand-added dust a
        first-class healable spot — the user then scroll-resizes / drags the
        source. Uses the shared detect_dust.missed_dust_to_spot so the UI preview
        and the apply writer agree."""
        import detect_dust
        if md.get("brush_radius_px") is not None and md.get("src_cx") is not None:
            return md
        detected = img_dict.get("detected") or []
        buffers = self._source_buffers_for(img_dict)
        spot = detect_dust.missed_dust_to_spot(md, detected, buffers)
        md["brush_radius_px"] = spot["brush_radius_px"]
        md["radius_px"] = spot["radius_px"]
        if "src_cx" in spot:
            md.setdefault("src_cx", spot["src_cx"])
            md.setdefault("src_cy", spot["src_cy"])
        return md

    def _seed_missed_stroke(self, img_dict, ms):
        """Fill a hand-drawn / imported missed-thread's heal radius + recommended
        healing source IN PLACE (idempotent). Mirrors _seed_missed_dust so a
        thread is a first-class healable spot with a visible, draggable source
        (darktable heals a brush stroke by cloning it from a single source anchor)."""
        import detect_dust
        path = ms.get("path") or []
        if len(path) < 2:
            return ms
        min_dim = min(img_dict.get("width") or 0, img_dict.get("height") or 0)
        spot = detect_dust.missed_stroke_to_spot(ms, min_dim)
        if spot is None:
            return ms
        ms.setdefault("brush_radius_px", spot["brush_radius_px"])
        if ms.get("src_cx") is not None and ms.get("src_cy") is not None:
            return ms
        # darktable heals a brush by translating the whole stroke so path[0] maps
        # to the stored source anchor (mask_src). So the anchor we store is P0's
        # source; pick it so the BAND (whole stroke) lands on the clean area
        # find_healing_source picks for the stroke centre:
        #   anchor S = P0 + (clean_source_at_mid − mid)  →  band midpoint lands on clean.
        p0x, p0y = float(path[0][0]), float(path[0][1])
        mx, my = float(path[len(path) // 2][0]), float(path[len(path) // 2][1])
        brush_radius_px = float(ms.get("brush_radius_px") or spot["brush_radius_px"])
        radius_px = max(1.0, float(ms.get("stroke_width_px") or brush_radius_px) / 2.0)
        buffers = self._source_buffers_for(img_dict)
        src = (None, None)
        if buffers is not None:
            img_lab, L_f32, local_std, w, h = buffers
            src = detect_dust.find_healing_source(
                mx, my, radius_px, brush_radius_px,
                img_lab, L_f32, local_std, img_dict.get("detected") or [], w, h)
        if src and src[0] is not None:
            ms["src_cx"] = p0x + (float(src[0]) - mx)
            ms["src_cy"] = p0y + (float(src[1]) - my)
        else:
            dim = min_dim or 1000
            ms["src_cx"] = p0x + detect_dust.HEAL_SOURCE_OFFSET_X * dim
            ms["src_cy"] = p0y + detect_dust.HEAL_SOURCE_OFFSET_Y * dim
        return ms

    def _swept_disc_centers(self, path, step):
        """Sample points at ~`step` px spacing along a polyline (image coords).

        A darktable brush stroke heals a BAND — the union of discs of radius
        brush_radius_px swept along the spline — so drawing outline discs at these
        samples shows the real healed shape (not just the endpoints), which is what
        lets the user check the source band doesn't overlap the healed thread."""
        pts = [(float(p[0]), float(p[1])) for p in path]
        if len(pts) < 2:
            return pts
        cum = [0.0]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            cum.append(cum[-1] + math.hypot(x1 - x0, y1 - y0))
        total = cum[-1]
        if total <= 0:
            return [pts[0]]
        step = max(float(step), total / 150.0, 1.0)   # cap the disc count
        n = int(total // step)
        samples, j = [], 0
        for k in range(n + 1):
            s = min(k * step, total)
            while j < len(cum) - 2 and cum[j + 1] < s:
                j += 1
            seg = cum[j + 1] - cum[j]
            t = 0.0 if seg <= 1e-9 else (s - cum[j]) / seg
            samples.append((pts[j][0] + t * (pts[j + 1][0] - pts[j][0]),
                            pts[j][1] + t * (pts[j + 1][1] - pts[j][1])))
        samples.append(pts[-1])
        return samples

    def _get_path(self, stem, spot_idx, spot):
        """Return the stroke centerline key points (list of [x,y]) for a stroke spot —
        user path override first, then the detected path. None for non-stroke spots."""
        if spot.get("kind") != "stroke":
            return None
        overrides = self.annotations[stem].get("path_overrides", {})
        if spot_idx in overrides:
            return overrides[spot_idx]
        return spot.get("path")

    def _draw_stroke_marker(self, stem, ann, i, spot):
        """Render a stroke spot: brush-width coverage band, bright centerline through the
        key points (with draggable handles), and the translated healing-source polyline."""
        path = self._get_path(stem, i, spot)
        if not path or len(path) < 1:
            return
        is_fp = i in ann["false_positives"]
        is_sel = i in self.selected_detected
        is_src_sel = (self.selected_source == i)
        sel_kp = getattr(self, "selected_keypoint", None)

        pts_canvas = [image_to_canvas(px, py, self.offset_x, self.offset_y, self.zoom)
                      for px, py in path]
        flat = [c for pt in pts_canvas for c in pt]

        color = "#ffff00" if is_sel else "#00cc44"
        # Brush coverage band (dim, thick) = what darktable will heal.
        if len(pts_canvas) >= 2:
            band_w = max(2, int(round(spot.get("brush_radius_px", 4) * 2 * self.zoom)))
            self.canvas.create_line(*flat, fill="#225522", width=band_w,
                                    capstyle="round", joinstyle="round", tags="detected")
            # Bright centerline.
            self.canvas.create_line(*flat, fill=color, width=2, tags="detected")
        # Key-point handles.
        for k, (hx, hy) in enumerate(pts_canvas):
            hr = 5 if (sel_kp == (i, k)) else 4
            hcolor = "#ff00ff" if (sel_kp == (i, k)) else color
            self.canvas.create_rectangle(hx - hr, hy - hr, hx + hr, hy + hr,
                                         outline=hcolor, width=2, tags="detected")
        # FP X mark at the midpoint.
        if is_fp:
            mx, my = pts_canvas[len(pts_canvas) // 2]
            r2 = 8
            self.canvas.create_line(mx - r2, my - r2, mx + r2, my + r2,
                                    fill="#ff3333", width=2, tags="fp")
            self.canvas.create_line(mx + r2, my - r2, mx - r2, my + r2,
                                    fill="#ff3333", width=2, tags="fp")
        # Source: the whole path moved onto the anchor (_source_copy — the
        # same copy a click selects).
        src = self._get_source(stem, i, spot)
        if src is not None and len(path) >= 1:
            src_canvas = [image_to_canvas(px, py,
                                          self.offset_x, self.offset_y, self.zoom)
                          for px, py in _source_copy(path, src)]
            src_color = "#ffff00" if (is_sel or is_src_sel) else "#00cc44"
            if len(src_canvas) >= 2:
                sflat = [c for pt in src_canvas for c in pt]
                self.canvas.create_line(*sflat, fill=src_color, width=1, dash=(4, 3),
                                        tags="source")
            # Square marker at the source anchor (first node).
            sx, sy = src_canvas[0]
            sq = max(3, int(2 * self.zoom))
            self.canvas.create_rectangle(sx - sq, sy - sq, sx + sq, sy + sq,
                                         outline=src_color,
                                         width=2 if is_src_sel else 1, tags="source")

    def draw_overlays(self):
        img_dict = self.images[self.current_idx]
        stem = img_dict["stem"]
        ann = self.annotations[stem]
        radius_mismatch_by_idx = {m["spot_idx"]: m for m in ann.get("radius_mismatches", [])}
        radius_overrides = ann.get("radius_overrides", {})

        # Rejected candidates (orange, shown only when toggled). A grainy frame can
        # produce thousands of rejects, so cull to the visible canvas — otherwise
        # every pan/zoom would redraw all of them.
        if self.show_rejected_var.get():
            cw = self.canvas.width()
            ch = self.canvas.height()
            for i, r in enumerate(img_dict.get("rejected") or []):
                cx, cy = image_to_canvas(r["cx"], r["cy"],
                                         self.offset_x, self.offset_y, self.zoom)
                if cx < -10 or cy < -10 or cx > cw + 10 or cy > ch + 10:
                    continue
                rad = max(4, 3 * self.zoom)
                color = "#ff8800" if i not in self.selected_rejected else "#ffcc44"
                width = 1 if i not in self.selected_rejected else 2
                self.canvas.create_oval(cx - rad, cy - rad, cx + rad, cy + rad,
                                        outline=color, width=width, tags="rejected")

        # Detected spots (algo group — hidden when "Detected" is toggled off)
        detected_iter = (enumerate(img_dict.get("detected") or [])
                         if self.show_detected_var.get() else ())
        for i, spot in detected_iter:
            # --- Stroke (thread/scratch): polyline through key points ---
            if spot.get("kind") == "stroke":
                self._draw_stroke_marker(stem, ann, i, spot)
                continue

            cx, cy = image_to_canvas(spot["cx"], spot["cy"],
                                     self.offset_x, self.offset_y, self.zoom)
            rad = max(5, spot["brush_radius_px"] * self.zoom)
            is_fp = i in ann["false_positives"]
            is_sel = i in self.selected_detected
            is_src_sel = (self.selected_source == i)
            rm = radius_mismatch_by_idx.get(i)
            # Boosted spots (found by a raised-sensitivity region re-detect) are
            # teal, so they read as detections but visibly not from vanilla params.
            default_color = "#20d0ff" if spot.get("boosted") else "#00cc44"
            color = default_color
            lw = 2
            if is_sel:
                color = "#ffff00"
                lw = 3
            elif rm is not None:
                color = "#ff44cc"  # magenta: radius differs from baseline
                lw = 2
            self.canvas.create_oval(cx - rad, cy - rad, cx + rad, cy + rad,
                                    outline=color, width=lw, tags="detected")
            # Baseline radius circle (dashed orange) — drawn at true pixel size (no min clamp)
            # so the size difference is always visible when zoomed in
            if rm is not None:
                baseline_rad = rm["baseline_brush_radius_px"] * self.zoom
                if baseline_rad >= 2:
                    self.canvas.create_oval(cx - baseline_rad, cy - baseline_rad,
                                            cx + baseline_rad, cy + baseline_rad,
                                            outline="#ff9900", width=1, dash=(4, 3),
                                            tags="detected")
            # User radius correction circle (dashed cyan)
            if i in radius_overrides:
                corr_rad = max(3, radius_overrides[i] * self.zoom)
                self.canvas.create_oval(cx - corr_rad, cy - corr_rad,
                                        cx + corr_rad, cy + corr_rad,
                                        outline="#00ddff", width=2, dash=(5, 3),
                                        tags="detected")
            # FP X mark
            if is_fp:
                r2 = max(5, spot["brush_radius_px"] * self.zoom)
                self.canvas.create_line(cx - r2, cy - r2, cx + r2, cy + r2,
                                        fill="#ff3333", width=2, tags="fp")
                self.canvas.create_line(cx + r2, cy - r2, cx - r2, cy + r2,
                                        fill="#ff3333", width=2, tags="fp")
            # Source marker: dashed line from spot to source, small square at source
            src = self._get_source(stem, i, spot)
            if src is not None:
                src_cx, src_cy = src
                sx, sy = image_to_canvas(src_cx, src_cy,
                                         self.offset_x, self.offset_y, self.zoom)
                src_color = "#ffff00" if (is_sel or is_src_sel) else default_color
                sq = max(3, int(2 * self.zoom))
                self.canvas.create_line(cx, cy, sx, sy,
                                        fill=src_color, width=1, dash=(4, 3),
                                        tags="source")
                self.canvas.create_rectangle(sx - sq, sy - sq, sx + sq, sy + sq,
                                             outline=src_color,
                                             width=2 if is_src_sel else 1,
                                             tags="source")
                # Source brush circle = the patch that gets cloned (same radius as
                # the spot brush). Always drawn (dashed), uniform with the missed-dust
                # source patch, so the cloned area's shape is visible for every spot.
                src_br = radius_overrides.get(i, spot["brush_radius_px"])
                src_brad = max(5, src_br * self.zoom)
                self.canvas.create_oval(sx - src_brad, sy - src_brad,
                                        sx + src_brad, sy + src_brad,
                                        outline=src_color,
                                        width=2 if is_src_sel else 1, dash=(4, 3),
                                        tags="source")

                # If source mismatch exists, also draw baseline source in red
                for mismatch in ann.get("source_mismatches", []):
                    if mismatch.get("spot_idx") == i:
                        baseline_src_cx = mismatch.get("baseline_src_cx")
                        baseline_src_cy = mismatch.get("baseline_src_cy")
                        if baseline_src_cx is not None and baseline_src_cy is not None:
                            bsx, bsy = image_to_canvas(baseline_src_cx, baseline_src_cy,
                                                       self.offset_x, self.offset_y, self.zoom)
                            # Draw baseline source in red with dashed line
                            self.canvas.create_line(cx, cy, bsx, bsy,
                                                   fill="#ff4444", width=1, dash=(2, 4),
                                                   tags="source")
                            self.canvas.create_rectangle(bsx - sq, bsy - sq, bsx + sq, bsy + sq,
                                                         outline="#ff4444", width=1,
                                                         tags="source")
                            # Draw line connecting baseline and new source
                            self.canvas.create_line(bsx, bsy, sx, sy,
                                                   fill="#ff8800", width=1, dash=(1, 2),
                                                   tags="source")
                        break

        # Missed dust markers (cyan +), now first-class healable spots: a heal-radius
        # circle + a dashed line to the (recommended / dragged) healing source.
        # Part of the "loaded from existing" group — hidden when toggled off.
        missed_dust_iter = (enumerate(ann["missed_dust"])
                            if self.show_missed_var.get() else ())
        for i, md in missed_dust_iter:
            cx, cy = image_to_canvas(md["cx"], md["cy"],
                                     self.offset_x, self.offset_y, self.zoom)
            r = 10
            is_msel = i in self.selected_missed
            color = "#00ffff" if not is_msel else "#ffffff"
            lw = 2 if not is_msel else 3
            self.canvas.create_line(cx - r, cy, cx + r, cy,
                                    fill=color, width=lw, tags="missed")
            self.canvas.create_line(cx, cy - r, cx, cy + r,
                                    fill=color, width=lw, tags="missed")
            # Heal brush circle (when this missed dust has a radius)
            brad = md.get("brush_radius_px")
            if brad:
                crad = max(5, brad * self.zoom)
                self.canvas.create_oval(cx - crad, cy - crad, cx + crad, cy + crad,
                                        outline=color, width=lw, tags="missed")
            # Healing source: dashed line + square (selectable, Ctrl+drag to move)
            scx, scy = md.get("src_cx"), md.get("src_cy")
            if scx is not None and scy is not None:
                sx, sy = image_to_canvas(scx, scy,
                                         self.offset_x, self.offset_y, self.zoom)
                is_msrc_sel = (self.selected_missed_source == i)
                src_color = "#ffff00" if (is_msel or is_msrc_sel) else "#00cc44"
                sq = max(3, int(2 * self.zoom))
                self.canvas.create_line(cx, cy, sx, sy,
                                        fill=src_color, width=1, dash=(4, 3),
                                        tags="source")
                self.canvas.create_rectangle(sx - sq, sy - sq, sx + sq, sy + sq,
                                             outline=src_color,
                                             width=2 if is_msrc_sel else 1,
                                             tags="source")
                # Source heal circle — same radius as the missed dust (so it tracks
                # scroll-resizing of the dust); dashed to read as the SOURCE brush.
                if brad:
                    sbr = max(5, brad * self.zoom)
                    self.canvas.create_oval(sx - sbr, sy - sbr, sx + sbr, sy + sbr,
                                            outline=src_color,
                                            width=lw if is_msrc_sel else 1,
                                            dash=(4, 3), tags="source")

        # Missed threads (hand-drawn): centerline + node handles, PLUS the real
        # healed band (discs of brush_radius_px swept along the path) and the
        # healing-source band (that same band translated onto the source anchor),
        # so the user can see the true shapes and check they don't overlap.
        # Part of the "loaded from existing" group — hidden when toggled off.
        missed_stroke_iter = (enumerate(ann.get("missed_strokes", []))
                              if self.show_missed_var.get() else ())
        for i, ms in missed_stroke_iter:
            path = ms.get("path") or []
            if not path:
                continue
            self._seed_missed_stroke(img_dict, ms)
            brad = float(ms.get("brush_radius_px") or 0.0)
            crad = max(3.0, brad * self.zoom)
            sel = (self.selected_missed_stroke == i)
            color = "#ffffff" if sel else "#00ffff"

            # Real healed shape: swept-disc outlines along the centerline.
            centers = self._swept_disc_centers(path, max(brad, 1.0)) if brad > 0 else []
            for (px, py) in centers:
                dcx, dcy = image_to_canvas(px, py, self.offset_x, self.offset_y, self.zoom)
                self.canvas.create_oval(dcx - crad, dcy - crad, dcx + crad, dcy + crad,
                                        outline=color, width=1, tags="missed")

            canv = [image_to_canvas(px, py, self.offset_x, self.offset_y, self.zoom)
                    for px, py in path]
            if len(canv) >= 2:
                flat = [c for pt in canv for c in pt]
                self.canvas.create_line(*flat, fill=color, width=3 if sel else 2,
                                        capstyle="round", joinstyle="round", tags="missed")
            for (hx, hy) in canv:
                self.canvas.create_rectangle(hx - 4, hy - 4, hx + 4, hy + 4,
                                             outline=color, width=2, tags="missed")

            # Healing source: darktable clones the whole stroke from a single
            # source anchor. Draw the source band = the healed band translated onto
            # the anchor (real shape, so overlap is checkable), a dashed connector,
            # and a small square drag handle at the anchor.
            scx, scy = ms.get("src_cx"), ms.get("src_cy")
            if scx is not None and scy is not None:
                # The source anchor is path[0]'s source (darktable's brush reference),
                # so the source band = the thread translated by (anchor − path[0]).
                p0x, p0y = float(path[0][0]), float(path[0][1])
                dx, dy = float(scx) - p0x, float(scy) - p0y
                mcx, mcy = image_to_canvas(p0x, p0y, self.offset_x, self.offset_y, self.zoom)
                sx, sy = image_to_canvas(scx, scy, self.offset_x, self.offset_y, self.zoom)
                is_ssrc_sel = (self.selected_missed_stroke_source == i)
                src_color = "#ffff00" if (sel or is_ssrc_sel) else "#00cc44"
                for (px, py) in centers:
                    dcx, dcy = image_to_canvas(px + dx, py + dy,
                                               self.offset_x, self.offset_y, self.zoom)
                    self.canvas.create_oval(dcx - crad, dcy - crad, dcx + crad, dcy + crad,
                                            outline=src_color, width=1, dash=(3, 2),
                                            tags="source")
                scanv = [image_to_canvas(px + dx, py + dy,
                                         self.offset_x, self.offset_y, self.zoom)
                         for px, py in path]
                if len(scanv) >= 2:
                    flat = [c for pt in scanv for c in pt]
                    self.canvas.create_line(*flat, fill=src_color, width=1,
                                            capstyle="round", joinstyle="round",
                                            tags="source")
                self.canvas.create_line(mcx, mcy, sx, sy, fill=src_color, width=1,
                                        dash=(4, 3), tags="source")
                sq = max(3, int(2 * self.zoom))
                self.canvas.create_rectangle(sx - sq, sy - sq, sx + sq, sy + sq,
                                             outline=src_color,
                                             width=2 if is_ssrc_sel else 1, tags="source")

        # In-progress thread being drawn (yellow, dashed)
        if self.thread_draw_mode and self.thread_draw_points:
            canv = [image_to_canvas(px, py, self.offset_x, self.offset_y, self.zoom)
                    for px, py in self.thread_draw_points]
            if len(canv) >= 2:
                flat = [c for pt in canv for c in pt]
                self.canvas.create_line(*flat, fill="#ffff00", width=2, dash=(5, 3),
                                        tags="missed")
            for (hx, hy) in canv:
                self.canvas.create_oval(hx - 4, hy - 4, hx + 4, hy + 4,
                                        outline="#ffff00", width=2, tags="missed")

    # ------------------------------------------------------------------
    # Interaction hooks
    # ------------------------------------------------------------------

    def on_scroll_override(self, event):
        # When exactly one detected spot is selected, scroll adjusts its radius correction
        if len(self.selected_detected) == 1:
            self._adjust_radius_correction(event)
            return True
        # When exactly one missed dust is selected, scroll resizes its heal radius
        if len(self.selected_missed) == 1:
            self._adjust_missed_radius(event)
            return True
        # … a selected hand-drawn missed thread: its heal brush
        if self.selected_missed_stroke is not None:
            self._adjust_missed_stroke_width(event)
            return True
        return False

    def _adjust_missed_stroke_width(self, event):
        """Scroll wheel: widen / narrow a hand-drawn missed thread's heal brush
        (10% a step, like a dot; its drawn width scales along), not below the
        thread-brush minimum (STROKE_MIN_BORDER_FRAC of the short side)."""
        idx = self.selected_missed_stroke
        img_dict = self.images[self.current_idx]
        stem = img_dict["stem"]
        ms_list = self.annotations[stem].get("missed_strokes", [])
        if idx is None or idx >= len(ms_list):
            return
        ms = ms_list[idx]
        self._seed_missed_stroke(img_dict, ms)   # ensure it has a radius to scale
        if ms.get("brush_radius_px") is None:
            return
        import detect_dust
        min_dim = min(img_dict.get("width") or 0, img_dict.get("height") or 0)
        floor = (detect_dust.DEFAULT_TUNING.STROKE_MIN_BORDER_FRAC * min_dim
                 if min_dim else 1.0)
        old = float(ms["brush_radius_px"])
        new = max(floor, old * (1.1 if event.delta > 0 else 1 / 1.1))
        ms["brush_radius_px"] = new
        if ms.get("stroke_width_px") and old > 0:
            ms["stroke_width_px"] = float(ms["stroke_width_px"]) * new / old
        self._auto_save(stem)
        self._redraw_markers()
        size = f"{100.0 * new / min_dim:.3f}% of the short side" if min_dim else ""
        self._set_info_text(
            f"Missed thread #{idx} selected — heal brush {size}.\n"
            f"  Scroll = resize, Del = remove, drag its dashed source copy to move it.")

    def _adjust_missed_radius(self, event):
        """Scroll wheel: grow/shrink a hand-added missed dust's heal brush radius."""
        delta = 1 if event.delta > 0 else -1
        idx = next(iter(self.selected_missed))
        img_dict = self.images[self.current_idx]
        stem = img_dict["stem"]
        md_list = self.annotations[stem]["missed_dust"]
        if idx >= len(md_list):
            return
        md = md_list[idx]
        self._seed_missed_dust(img_dict, md)   # ensure it has a radius to scale from
        factor = 1.1 if delta > 0 else (1 / 1.1)
        import detect_dust
        min_dim = min(img_dict.get("width") or 0, img_dict.get("height") or 0)
        min_brush = detect_dust.MIN_BRUSH_FRAC * min_dim if min_dim else 2.0
        md["brush_radius_px"] = max(min_brush, md["brush_radius_px"] * factor)
        md["radius_px"] = max(1.0, md["brush_radius_px"] /
                              max(detect_dust.DEFAULT_TUNING.ENC_RADIUS_SCALE, 1e-6))
        self._auto_save(stem)
        self._redraw_markers()
        self._update_info_from_selection()

    def _adjust_radius_correction(self, event):
        """Scroll wheel: grow/shrink the radius correction for the selected detected spot."""
        delta = 1 if event.delta > 0 else -1

        idx = next(iter(self.selected_detected))
        img_dict = self.images[self.current_idx]
        stem = img_dict["stem"]
        spots = img_dict.get("detected") or []
        if idx >= len(spots):
            return
        spot = spots[idx]
        ann = self.annotations[stem]
        # Start from existing override or original detected radius
        current_r = ann["radius_overrides"].get(idx, spot["brush_radius_px"])
        factor = 1.1 if delta > 0 else (1 / 1.1)
        new_r = max(1.0, current_r * factor)
        ann["radius_overrides"][idx] = new_r
        # The healing source's non-overlap distance scales with the brush radius, so
        # a bigger brush needs a fresh source (mirrors the auto-detect done when a
        # missed dust is added). Recompute UNLESS the user hand-placed the source.
        self._recompute_source_for_radius(img_dict, idx, spot, new_r)
        self._auto_save(stem)
        self._redraw_markers()
        self._update_info_from_selection()

    def _recompute_source_for_radius(self, img_dict, idx, spot, new_brush_radius_px):
        """Re-derive a detected spot's healing source for a changed brush radius via
        find_healing_source, storing it into source_overrides. No-op when the user
        has hand-placed the source (a source_override not marked auto) or the frame's
        source buffers can't be loaded (e.g. dots-only session with no JPG)."""
        import detect_dust
        # find_healing_source is for dot-like spots; a stroke heals its whole band
        # from a translated anchor, so leave its source alone.
        if spot.get("kind") == "stroke" or spot.get("cx") is None:
            return
        stem = img_dict["stem"]
        ann = self.annotations[stem]
        source_ov = ann.setdefault("source_overrides", {})
        auto = self._auto_source.setdefault(stem, set())
        if idx in source_ov and idx not in auto:
            return  # respect a hand-placed source
        buffers = self._source_buffers_for(img_dict)
        if buffers is None:
            return
        img_lab, L_f32, local_std, w, h = buffers
        base_brush = float(spot.get("brush_radius_px") or new_brush_radius_px)
        scale = new_brush_radius_px / base_brush if base_brush else 1.0
        radius_px = max(1.0, float(spot.get("radius_px") or new_brush_radius_px) * scale)
        detected = img_dict.get("detected") or []
        src = detect_dust.find_healing_source(
            spot["cx"], spot["cy"], radius_px, new_brush_radius_px,
            img_lab, L_f32, local_std, detected, w, h)
        if src is not None:
            source_ov[idx] = (float(src[0]), float(src[1]))
            auto.add(idx)

    def _thread_add_point(self, canvas_x, canvas_y):
        """Append a centerline point (from canvas coords) to the in-progress thread."""
        ix, iy = canvas_to_image(canvas_x, canvas_y,
                                 self.offset_x, self.offset_y, self.zoom)
        img_dict = self.images[self.current_idx]
        iw, ih = img_dict["width"], img_dict["height"]
        ix = max(0, min(iw, ix))
        iy = max(0, min(ih, iy))
        self.thread_draw_points.append([float(ix), float(iy)])
        self._set_info_text(
            f"THREAD DRAW: {len(self.thread_draw_points)} point(s).\n"
            f"  Click to add, or drag to draw freehand.\n"
            f"  Enter = finish,  Esc / T = cancel.")
        self._redraw_markers()

    def _hit_radius(self):
        """Click tolerance in image units: 12 screen units, at least 8 image ones."""
        return max(8.0, 12.0 / self.zoom)

    def _missed_source_dist(self, md, ix, iy):
        """Distance from (ix, iy) to a missed dust's healing source when the
        point is ON it (its source circle, or the click tolerance), else None."""
        if md.get("src_cx") is None or md.get("src_cy") is None:
            return None
        d = math.hypot(md["src_cx"] - ix, md["src_cy"] - iy)
        brad = float(md.get("brush_radius_px") or 0.0)
        return d if d < max(self._hit_radius(), brad) else None

    def _missed_stroke_source_dist(self, ms, ix, iy):
        """Distance from (ix, iy) to a missed thread's healing-source COPY (the
        path moved onto the anchor) when the point is on it (its brush band, or
        the click tolerance), else None."""
        path = ms.get("path") or []
        if not path or ms.get("src_cx") is None or ms.get("src_cy") is None:
            return None
        d = _point_to_path_dist(ix, iy, _source_copy(path, (ms["src_cx"], ms["src_cy"])))
        brad = float(ms.get("brush_radius_px") or 0.0)
        return d if d < max(self._hit_radius(), brad) else None

    def _grab_offset(self, canvas_x, canvas_y, anchor):
        """(anchor − press point) in image units: a source dragged from any point
        of it moves by the drag, it doesn't jump its anchor to the cursor."""
        ix, iy = canvas_to_image(canvas_x, canvas_y,
                                 self.offset_x, self.offset_y, self.zoom)
        return (float(anchor[0]) - ix, float(anchor[1]) - iy)

    def _dragged_anchor(self, event):
        """Where a dragged source's anchor goes: the cursor + the grab offset,
        kept inside the frame."""
        img_dict = self.images[self.current_idx]
        ix, iy = canvas_to_image(event.x, event.y,
                                 self.offset_x, self.offset_y, self.zoom)
        gx, gy = self._src_grab or (0.0, 0.0)
        ix = max(0.0, min(float(img_dict["width"]), ix + gx))
        iy = max(0.0, min(float(img_dict["height"]), iy + gy))
        return float(ix), float(iy)

    def handle_press_override(self, event):
        # Boost-region mode: a PLAIN drag defines the rectangle. A Ctrl+drag is
        # NOT claimed, so it falls through to the base's zoom-to-rectangle — the
        # zoom gesture keeps working even while this tool is armed.
        if self.boost_region_mode and not event.ctrl:
            self._boost_drag_active = True
            self.drag_start = (event.x, event.y)
            self.is_dragging = False
            return True
        # Thread-draw mode: every mouse-down drops a centerline point (immune to
        # accidental drag). Hold and drag to draw freehand (see handle_drag_override).
        if self.thread_draw_mode:
            self._thread_add_point(event.x, event.y)
            self.drag_start = (event.x, event.y)  # last freehand sample point
            self.is_dragging = False
            return True
        # Grab a missed-dust / missed-thread healing source to DRAG it (claim
        # the gesture so the base doesn't rubber-band / zoom-to-rectangle) when
        # it is the nearest marker — a thread's anywhere along its copy. Works
        # with or without Ctrl; a press without movement just selects it (on
        # release). A drag moves the source BY the drag (grab offset).
        nearest = self._find_nearest_marker(event.x, event.y)
        if nearest is None or nearest[0] not in ("missed_source", "missed_stroke_source"):
            return False
        kind, idx = nearest
        stem = self.images[self.current_idx]["stem"]
        ann = self.annotations[stem]
        item = (ann["missed_dust"] if kind == "missed_source"
                else ann["missed_strokes"])[idx]
        self._src_grab = self._grab_offset(event.x, event.y,
                                           (item["src_cx"], item["src_cy"]))
        self.selected_missed = set()
        self.selected_detected = set()
        self.selected_rejected = set()
        self.selected_source = None
        self.selected_keypoint = None
        self.selected_missed_stroke = None
        if kind == "missed_source":
            self._missed_src_drag = idx
            self.selected_missed_source = idx
            self.selected_missed_stroke_source = None
        else:
            self._missed_stroke_src_drag = idx
            self.selected_missed_stroke_source = idx
            self.selected_missed_source = None
        self.remove_missed_btn.setEnabled(False)
        self.drag_start = (event.x, event.y)
        self.is_dragging = False
        self._redraw_markers()
        self._sync_item_list_selection()   # highlight the parent missed row
        return True

    def handle_drag_override(self, event):
        # Boost-region rectangle: draw the rubber band (distinct amber dash).
        if self._boost_drag_active and self.drag_start is not None:
            dx = event.x - self.drag_start[0]
            dy = event.y - self.drag_start[1]
            if abs(dx) > 5 or abs(dy) > 5:
                self.is_dragging = True
            self.canvas.delete("rubberband")
            x0, y0 = self.drag_start
            self.canvas.create_rectangle(x0, y0, event.x, event.y,
                                         outline="#ffd24a", width=2, dash=(3, 3),
                                         tags="rubberband")
            return True
        # Thread-draw mode: freehand — sample a new point when moved enough.
        if self.thread_draw_mode:
            if self.drag_start is None:
                return True
            dx = event.x - self.drag_start[0]
            dy = event.y - self.drag_start[1]
            if (dx * dx + dy * dy) >= 64:  # ~8px on canvas
                self._thread_add_point(event.x, event.y)
                self.drag_start = (event.x, event.y)
            return True
        # Dragging a missed-dust / missed-thread healing source: move it live,
        # by the drag (the grab offset keeps the point under the cursor). A
        # press that hasn't moved past the click tolerance stays a click.
        for attr, key in (("_missed_src_drag", "missed_dust"),
                          ("_missed_stroke_src_drag", "missed_strokes")):
            idx = getattr(self, attr)
            if idx is None:
                continue
            if not self.is_dragging and self.drag_start is not None:
                if (abs(event.x - self.drag_start[0]) <= 3
                        and abs(event.y - self.drag_start[1]) <= 3):
                    return True
            stem = self.images[self.current_idx]["stem"]
            items = self.annotations[stem].get(key, [])
            if idx < len(items):
                items[idx]["src_cx"], items[idx]["src_cy"] = self._dragged_anchor(event)
                self.is_dragging = True
                self._redraw_markers()
            return True
        return False

    def handle_release_override(self, event):
        # Boost-region rectangle released: kick a region re-detect (if it was an
        # actual drag, not a stray click). Mode stays ARMED so several regions can
        # be boosted in a row; G / Esc exits.
        if self._boost_drag_active:
            self._boost_drag_active = False
            self.canvas.delete("rubberband")
            start = self.drag_start
            dragged = self.is_dragging
            self.drag_start = None
            self.is_dragging = False
            if start is not None and dragged:
                ix1, iy1 = canvas_to_image(start[0], start[1],
                                           self.offset_x, self.offset_y, self.zoom)
                ix2, iy2 = canvas_to_image(event.x, event.y,
                                           self.offset_x, self.offset_y, self.zoom)
                self._boost_detect_region(ix1, iy1, ix2, iy2)
            return True
        # Thread-draw mode: points were already placed on press/drag; nothing to do.
        if self.thread_draw_mode:
            self.drag_start = None
            self.is_dragging = False
            return True
        # Finish a missed-dust / missed-thread source press: a drag persists the
        # move, a plain click just selected it.
        for attr, what in (("_missed_src_drag", "missed dust"),
                           ("_missed_stroke_src_drag", "missed thread")):
            idx = getattr(self, attr)
            if idx is None:
                continue
            stem = self.images[self.current_idx]["stem"]
            moved = self.is_dragging
            setattr(self, attr, None)
            self._src_grab = None
            self.drag_start = None
            self.is_dragging = False
            if moved:
                self._auto_save(stem)
            self._redraw_markers()
            self._set_info_text(
                f"Healing source for {what} #{idx} {'moved' if moved else 'selected'}.\n"
                f"  Drag it (from any point of it) to move it; Ctrl+Click places it.")
            return True
        return False

    def on_rubber_band(self, ix1, iy1, ix2, iy2, additive):
        img_dict = self.images[self.current_idx]
        stem = img_dict["stem"]
        new_sel = set()
        for i, spot in enumerate(img_dict.get("detected") or []):
            if ix1 <= spot["cx"] <= ix2 and iy1 <= spot["cy"] <= iy2:
                new_sel.add(i)
        new_missed = set()
        for i, md in enumerate(self.annotations[stem]["missed_dust"]):
            if ix1 <= md["cx"] <= ix2 and iy1 <= md["cy"] <= iy2:
                new_missed.add(i)
        new_rejected = set()
        if self.show_rejected_var.get():
            for i, r in enumerate(img_dict.get("rejected") or []):
                if ix1 <= r["cx"] <= ix2 and iy1 <= r["cy"] <= iy2:
                    new_rejected.add(i)
        if additive:
            # Shift+drag: add to existing selection
            self.selected_detected |= new_sel
            self.selected_missed |= new_missed
            self.selected_rejected |= new_rejected
        else:
            self.selected_detected = new_sel
            self.selected_missed = new_missed
            self.selected_rejected = new_rejected
        self.remove_missed_btn.setEnabled(self._removable_selected())
        self._update_info_from_selection()
        self._redraw_markers()

    def on_ctrl_click(self, canvas_x, canvas_y):
        """Ctrl+Click: reposition selected source, or add a missed dust marker."""
        ix, iy = canvas_to_image(canvas_x, canvas_y,
                                 self.offset_x, self.offset_y, self.zoom)
        img_dict = self.images[self.current_idx]
        iw, ih = img_dict["width"], img_dict["height"]
        ix = max(0, min(iw, ix))
        iy = max(0, min(ih, iy))
        stem = img_dict["stem"]

        # If a stroke key point is selected, move it (persist a full path override).
        if self.selected_keypoint is not None:
            spot_idx, kp_idx = self.selected_keypoint
            spots = img_dict.get("detected") or []
            if spot_idx < len(spots) and spots[spot_idx].get("kind") == "stroke":
                overrides = self.annotations[stem].setdefault("path_overrides", {})
                # Start from current effective path (existing override or detected path).
                cur = overrides.get(spot_idx) or [list(p) for p in spots[spot_idx]["path"]]
                cur = [list(p) for p in cur]
                if kp_idx < len(cur):
                    cur[kp_idx] = [float(ix), float(iy)]
                    overrides[spot_idx] = cur
                    self._auto_save(stem)
                    self._redraw_markers()
                    self._set_info_text(
                        f"Stroke #{spot_idx} node {kp_idx} moved to ({ix:.0f}, {iy:.0f}).\n"
                        f"Ctrl+Click to move it again, or click another node.")
            return

        # If a source is selected, reposition it
        if self.selected_source is not None:
            self.annotations[stem].setdefault("source_overrides", {})[self.selected_source] = (
                float(ix), float(iy))
            # Hand-placed: exempt from future radius-driven source recompute.
            self._auto_source.get(stem, set()).discard(self.selected_source)
            self._auto_save(stem)
            self._redraw_markers()
            self._set_info_text(
                f"Source for Spot #{self.selected_source} moved to ({ix:.0f}, {iy:.0f})\n"
                f"Ctrl+Click again to reposition further.")
            return

        # If a MISSED-dust source is selected, move that missed dust's heal source.
        if self.selected_missed_source is not None:
            md_list = self.annotations[stem]["missed_dust"]
            if self.selected_missed_source < len(md_list):
                md = md_list[self.selected_missed_source]
                md["src_cx"] = float(ix)
                md["src_cy"] = float(iy)
                self._auto_save(stem)
                self._redraw_markers()
                self._set_info_text(
                    f"Healing source for missed dust #{self.selected_missed_source} "
                    f"moved to ({ix:.0f}, {iy:.0f})\n  Ctrl+Click again to reposition.")
            return

        # A MISSED-thread source is selected: its anchor (path[0]'s source) goes
        # to the click, as a detected thread's does.
        if self.selected_missed_stroke_source is not None:
            ms_list = self.annotations[stem].get("missed_strokes", [])
            if self.selected_missed_stroke_source < len(ms_list):
                ms = ms_list[self.selected_missed_stroke_source]
                ms["src_cx"] = float(ix)
                ms["src_cy"] = float(iy)
                self._auto_save(stem)
                self._redraw_markers()
                self._set_info_text(
                    f"Healing source for missed thread "
                    f"#{self.selected_missed_stroke_source} moved (its start to the "
                    f"click)\n  Ctrl+Click again to reposition, or drag it.")
            return

        # If near existing marker, treat as normal click instead
        nearest = self._find_nearest_marker(canvas_x, canvas_y)
        if nearest is not None:
            self.on_click(canvas_x, canvas_y)
            return

        md = {"cx": ix, "cy": iy}
        self._seed_missed_dust(img_dict, md)   # heal radius + recommended source
        self.annotations[stem]["missed_dust"].append(md)
        new_idx = len(self.annotations[stem]["missed_dust"]) - 1
        self.selected_detected = set()
        self.selected_rejected = set()
        self.selected_missed = {new_idx}
        self.selected_source = None
        self.selected_missed_source = None
        self.remove_missed_btn.setEnabled(True)
        self._auto_save(stem)
        self._redraw_markers()
        self._update_count_label()
        self._populate_items_list()
        self._sync_item_list_selection()
        self._set_info_text(
            f"Added missed dust at ({ix:.0f}, {iy:.0f})\n"
            f"  Scroll = resize; drag its green source to move the healing source.")

    def on_shift_click(self, canvas_x, canvas_y):
        """Shift+click: toggle nearest detected or missed spot in/out of selection."""
        nearest = self._find_nearest_marker(canvas_x, canvas_y)
        if nearest is None:
            return  # Shift+click on empty area: keep existing selection
        kind, idx = nearest
        if kind == "detected":
            if idx in self.selected_detected:
                self.selected_detected.discard(idx)
            else:
                self.selected_detected.add(idx)
            self.remove_missed_btn.setEnabled(self._removable_selected())
            self._update_info_from_selection()
            self._redraw_markers()
        elif kind == "missed":
            if idx in self.selected_missed:
                self.selected_missed.discard(idx)
            else:
                self.selected_missed.add(idx)
            self.remove_missed_btn.setEnabled(self._removable_selected())
            self._update_info_from_selection()
            self._redraw_markers()
        elif kind == "rejected":
            if idx in self.selected_rejected:
                self.selected_rejected.discard(idx)
            else:
                self.selected_rejected.add(idx)
            self._update_info_from_selection()
            self._redraw_markers()

    def on_click(self, canvas_x, canvas_y):
        """Select nearest marker on single click."""
        # A stroke key-point handle takes priority so individual nodes are selectable.
        kp = self._find_keypoint(canvas_x, canvas_y)
        if kp is not None:
            self.selected_detected = {kp[0]}
            self.selected_rejected = set()
            self.selected_missed = set()
            self.selected_source = None
            self.selected_missed_source = None
            self.selected_keypoint = kp
            self.remove_missed_btn.setEnabled(self._removable_selected())
            self._update_info_from_selection()
            img_dict = self.images[self.current_idx]
            spots = img_dict.get("detected") or []
            spot = spots[kp[0]] if kp[0] < len(spots) else {}
            self._set_info_text(
                f"Stroke #{kp[0]} node {kp[1]} selected.\n"
                f"Ctrl+Click to move this node. Click the dashed source copy, then "
                f"Ctrl+Click to move the healing source."
                + self._boost_note_for(spot, img_dict))
            self._redraw_markers()
            return

        nearest = self._find_nearest_marker(canvas_x, canvas_y)
        if nearest is None:
            self._clear_selection()
            return

        kind, idx = nearest
        self.selected_detected = set()
        self.selected_rejected = set()
        self.selected_missed = set()
        self.selected_source = None
        self.selected_missed_source = None
        self.selected_missed_stroke_source = None
        self.selected_keypoint = None
        self.selected_missed_stroke = None

        if kind == "detected":
            self.selected_detected = {idx}
            self.remove_missed_btn.setEnabled(self._removable_selected())
        elif kind == "source":
            self.selected_source = idx
            self.remove_missed_btn.setEnabled(False)
        elif kind in ("missed_source", "missed_stroke_source"):
            if kind == "missed_source":
                self.selected_missed_source = idx
            else:
                self.selected_missed_stroke_source = idx
            self.remove_missed_btn.setEnabled(False)
            what = "missed dust" if kind == "missed_source" else "missed thread"
            self._set_info_text(
                f"Healing source for {what} #{idx} selected.\n"
                f"  Drag it (from any point of it) to move it; Ctrl+Click places it.")
            self._sync_item_list_selection()
            self._redraw_markers()
            return
        elif kind == "rejected":
            self.selected_rejected = {idx}
            self.remove_missed_btn.setEnabled(False)
        elif kind == "missed":
            self.selected_missed = {idx}
            self.remove_missed_btn.setEnabled(True)
        elif kind == "missed_stroke":
            self.selected_missed_stroke = idx
            self.remove_missed_btn.setEnabled(True)
            self._set_info_text(
                f"Missed thread #{idx} selected.\n  Scroll = resize, Del = remove it.")
            self._refresh_note_entry()
            # This branch sets its own info text (not _update_info_from_selection),
            # so sync the table row highlight explicitly — otherwise a canvas-click
            # on a thread selects it on the canvas but not in the item table.
            self._sync_item_list_selection()
            self._redraw_markers()
            return

        self._update_info_from_selection()
        self._redraw_markers()

    def _find_nearest_marker(self, canvas_x, canvas_y):
        """Return (kind, idx) of nearest marker within hit radius, or None."""
        ix, iy = canvas_to_image(canvas_x, canvas_y,
                                 self.offset_x, self.offset_y, self.zoom)
        hit_r = self._hit_radius()

        img_dict = self.images[self.current_idx]
        stem = img_dict["stem"]
        ann = self.annotations[stem]

        best = None
        best_dist = float("inf")

        # Missed dust (highest priority)
        for i, md in enumerate(ann["missed_dust"]):
            d = math.hypot(md["cx"] - ix, md["cy"] - iy)
            if d < hit_r and d < best_dist:
                best = ("missed", i)
                best_dist = d

        # Missed threads (hand-drawn): distance to the polyline
        for i, ms in enumerate(ann.get("missed_strokes", [])):
            path = ms.get("path") or []
            if not path:
                continue
            d = _point_to_path_dist(ix, iy, path)
            if d < hit_r and d < best_dist:
                best = ("missed_stroke", i)
                best_dist = d

        # Detected spots
        for i, spot in enumerate(img_dict.get("detected") or []):
            if spot.get("kind") == "stroke":
                # Distance to the (possibly user-edited) centerline polyline.
                path = self._get_path(stem, i, spot)
                if path:
                    d = _point_to_path_dist(ix, iy, path)
                    r_check = max(hit_r, spot.get("radius_px", 0))
                    if d < r_check and d < best_dist:
                        best = ("detected", i)
                        best_dist = d
                continue
            r_check = max(hit_r, spot["radius_px"])
            d = math.hypot(spot["cx"] - ix, spot["cy"] - iy)
            if d < r_check and d < best_dist:
                best = ("detected", i)
                best_dist = d

        # Source markers (check before rejected so they're easy to click). A
        # click anywhere on the drawn source picks it: a dot's source circle, a
        # thread's whole dashed copy (2026-12-11, user: "I can select a thread
        # clicking only it, not on its healing brush copy. unlike simple spots"
        # — only the copy's anchor square was hit-tested).
        radius_overrides = ann.get("radius_overrides", {})
        for i, spot in enumerate(img_dict.get("detected") or []):
            src = self._get_source(stem, i, spot)
            if src is None:
                continue
            brad = float(radius_overrides.get(i, spot.get("brush_radius_px")) or 0.0)
            if spot.get("kind") == "stroke":
                path = self._get_path(stem, i, spot)
                if not path:
                    continue
                d = _point_to_path_dist(ix, iy, _source_copy(path, src))
            else:
                d = math.hypot(src[0] - ix, src[1] - iy)
            if d < max(hit_r, brad) and d < best_dist:
                best = ("source", i)
                best_dist = d

        # Missed-dust / missed-thread heal sources (selected by a click, moved
        # by a drag — handle_press_override claims the press when one of these
        # is the nearest marker)
        for i, md in enumerate(ann["missed_dust"]):
            d = self._missed_source_dist(md, ix, iy)
            if d is not None and d < best_dist:
                best = ("missed_source", i)
                best_dist = d
        for i, ms in enumerate(ann.get("missed_strokes", [])):
            d = self._missed_stroke_source_dist(ms, ix, iy)
            if d is not None and d < best_dist:
                best = ("missed_stroke_source", i)
                best_dist = d

        # Rejected (only when visible)
        if self.show_rejected_var.get():
            for i, r in enumerate(img_dict.get("rejected") or []):
                d = math.hypot(r["cx"] - ix, r["cy"] - iy)
                if d < hit_r and d < best_dist:
                    best = ("rejected", i)
                    best_dist = d

        return best

    def _find_keypoint(self, canvas_x, canvas_y):
        """Return (spot_idx, kp_idx) of the nearest stroke key-point handle within hit
        radius, or None. Used to select/move individual stroke nodes."""
        ix, iy = canvas_to_image(canvas_x, canvas_y,
                                 self.offset_x, self.offset_y, self.zoom)
        hit_r = max(8.0, 12.0 / self.zoom)
        img_dict = self.images[self.current_idx]
        stem = img_dict["stem"]
        best = None
        best_dist = hit_r
        for i, spot in enumerate(img_dict.get("detected") or []):
            if spot.get("kind") != "stroke":
                continue
            path = self._get_path(stem, i, spot)
            if not path:
                continue
            for k, (px, py) in enumerate(path):
                d = math.hypot(px - ix, py - iy)
                if d < best_dist:
                    best = (i, k)
                    best_dist = d
        return best

    # ------------------------------------------------------------------
    # Thread-draw mode
    # ------------------------------------------------------------------

    def _toggle_thread_draw(self):
        """Toggle thread-draw mode (T key): click to place centerline points."""
        self.thread_draw_mode = not self.thread_draw_mode
        self.thread_draw_points = []
        if self.thread_draw_mode:
            self._clear_selection()
            self._set_info_text(
                "THREAD DRAW MODE ON\n"
                "  Click along the missing thread to place points.\n"
                "  Enter = finish (needs >=2 points),  Esc / T = cancel.")
        else:
            self._set_info_text("Thread draw mode off.")
        self._redraw_markers()

    def _finish_thread(self):
        """Commit the in-progress thread as a missed-thread annotation (Enter)."""
        if not self.thread_draw_mode:
            return
        stem = self.images[self.current_idx]["stem"]
        if len(self.thread_draw_points) >= 2:
            img_dict = self.images[self.current_idx]
            min_dim = min(img_dict.get("width") or 0, img_dict.get("height") or 0)
            self.annotations[stem].setdefault("missed_strokes", []).append({
                "path": [[float(x), float(y)] for x, y in self.thread_draw_points],
                "stroke_width_px": float(DEFAULT_MISSED_STROKE_WIDTH_FRAC * min_dim),
            })
            self._auto_save(stem)
            self._set_info_text(
                f"Added missed thread ({len(self.thread_draw_points)} points).\n"
                f"Click it: scroll = resize, Del = remove. Press T to draw another.")
        else:
            self._set_info_text("Thread needs at least 2 points — discarded.")
        self.thread_draw_mode = False
        self.thread_draw_points = []
        self._redraw_markers()
        self._populate_items_list()

    def _cancel_thread(self):
        """Cancel the in-progress thread (Esc)."""
        if self.thread_draw_mode:
            self.thread_draw_mode = False
            self.thread_draw_points = []
            self._set_info_text("Thread draw cancelled.")
            self._redraw_markers()

    def _on_escape(self):
        """Esc dispatcher: exit whichever modal tool is armed (boost region first,
        then cancel an in-progress thread draw)."""
        if self.boost_region_mode:
            # Force-disarm regardless of flavour (don't route through the toggle,
            # which would switch manual<->auto instead of turning off).
            self.boost_region_mode = False
            self._boost_drag_active = False
            self.canvas.delete("rubberband")
            self._set_info_text("Boost region mode off.")
            self._update_boost_btn()
            self._redraw_markers()
            return
        self._cancel_thread()

    # ------------------------------------------------------------------
    # Info panel
    # ------------------------------------------------------------------

    def _update_info_from_selection(self):
        img_dict = self.images[self.current_idx]
        stem = img_dict["stem"]
        ann = self.annotations[stem]
        radius_mismatch_by_idx = {m["spot_idx"]: m for m in ann.get("radius_mismatches", [])}

        lines = []
        if self.selected_source is not None:
            i = self.selected_source
            spots = img_dict.get("detected") or []
            if i < len(spots):
                s = spots[i]
                src = self._get_source(stem, i, s)
                overrides = ann.get("source_overrides", {})
                src_kind = "user set" if i in overrides else "auto-detected"
                src_str = f"({src[0]:.0f}, {src[1]:.0f})" if src else "none"
                thread = s.get("kind") == "stroke"
                lines.append(
                    f"Source for {'Thread' if thread else 'Spot'} #{i}: "
                    f"{src_kind}  src={src_str}\n"
                    f"  {'Thread' if thread else 'Spot'} at: "
                    f"({s['cx']:.0f}, {s['cy']:.0f})\n"
                    + ("  Ctrl+Click places the copy's start (its square).\n"
                       if thread else "  Ctrl+Click anywhere to reposition.\n")
                    + f"  Click elsewhere to deselect."
                    + self._boost_note_for(s, img_dict))
        elif self.selected_detected:
            for i in sorted(self.selected_detected):
                spots = img_dict.get("detected") or []
                if i < len(spots):
                    s = spots[i]
                    is_fp = i in ann["false_positives"]
                    status = "FALSE POSITIVE (marked)" if is_fp else "accepted"
                    src = self._get_source(stem, i, s)
                    src_str = (f"\n  src=({src[0]:.0f}, {src[1]:.0f})" if src else "")
                    rm = radius_mismatch_by_idx.get(i)
                    rm_str = (
                        f"\n  RADIUS DIFF: baseline={rm['baseline_brush_radius_px']:.1f}px"
                        f"  new={rm['new_brush_radius_px']:.1f}px"
                        f"  diff={rm['radius_diff']:+.1f}px"
                        if rm else "")
                    radius_overrides = ann.get("radius_overrides", {})
                    if i in radius_overrides:
                        corr_s, det_s = _two_sizes(float(radius_overrides[i]),
                                                   float(s["brush_radius_px"]))
                        rc_str = (f"\n  RADIUS CORRECTED: {corr_s}px"
                                  f"  (detected: {det_s}px)"
                                  f"  scroll to adjust")
                    else:
                        rc_str = "\n  Scroll to annotate correct radius"
                    rn = s.get("radius_norm")
                    bn_str = f"  radius_norm={rn:.5f}" if rn is not None else ""
                    nf = s.get("n_frames")
                    bn_str += f"  n_frames={nf}" if nf is not None else ""
                    nnp = s.get("nn_p")
                    bn_str += f"  dust model p={nnp:.2f}" if nnp is not None else ""
                    boost_str = self._boost_note_for(s, img_dict)
                    # Only annotate governing params for a SINGLE selection (keeps a
                    # multi-select list compact).
                    hint = (f"\n  {self._detected_param_hint(s)}"
                            if len(self.selected_detected) == 1 else "")
                    lines.append(
                        f"Detected #{i}: cx={s['cx']:.0f} cy={s['cy']:.0f}  "
                        f"enc_r={s['radius_px']:.1f}px{bn_str}  area={s['area']}\n"
                        f"  contrast={s['contrast']:.1f}  texture={s['texture']:.1f}  "
                        f"excess_sat={s['excess_sat']:.1f}  status={status}"
                        f"{src_str}{rm_str}{rc_str}{boost_str}{hint}")
            if len(self.selected_detected) > 1:
                lines = [f"{len(self.selected_detected)} spots selected"] + lines[:3]
        elif self.selected_rejected:
            rejected_list = img_dict.get("rejected") or []
            rej_lines = []
            for i in sorted(self.selected_rejected):
                if i < len(rejected_list):
                    r = rejected_list[i]
                    param = self._reject_params_for(r.get("reason"), r.get("detail"))
                    param_str = f"\n  param(s): {param}" if param else ""
                    rej_lines.append(
                        f"Rejected #{i}: cx={r['cx']:.0f} cy={r['cy']:.0f}  "
                        f"area={r['area']}  contrast={r['contrast']:.1f}\n"
                        f"  reason={r['reason']}  detail={r['detail']}{param_str}")
            if len(self.selected_rejected) > 1:
                lines.append(f"{len(self.selected_rejected)} rejected candidates selected")
            lines.extend(rej_lines[:3])
            if len(rej_lines) > 3:
                lines.append(f"  ... and {len(rej_lines) - 3} more")
        elif self.selected_missed:
            md = ann["missed_dust"]
            missed_lines = []
            for i in sorted(self.selected_missed):
                if i < len(md):
                    m = md[i]
                    missed_lines.append(f"Missed dust #{i}: cx={m['cx']:.0f} cy={m['cy']:.0f}")
            if len(self.selected_missed) > 1:
                lines.append(f"{len(self.selected_missed)} missed dust selected")
            lines.extend(missed_lines)
        else:
            lines.append("No marker selected.\nClick a marker or Ctrl+Click to add missed dust.")

        self._set_info_text("\n".join(lines))
        self._update_count_label()
        self._sync_item_list_selection()

    def _update_count_label(self):
        img_dict = self.images[self.current_idx]
        stem = img_dict["stem"]
        ann = self.annotations[stem]
        fp = len(ann["false_positives"])
        missed = len(ann["missed_dust"])
        self.count_label.setText(f"FP: {fp} | Missed: {missed}")

    # ------------------------------------------------------------------
    # Annotation actions
    # ------------------------------------------------------------------

    def _mark_rejected_as_missed(self):
        """Add all selected rejected candidates to missed_dust list."""
        if not self.selected_rejected:
            return
        img_dict = self.images[self.current_idx]
        stem = img_dict["stem"]
        rejected_list = img_dict.get("rejected") or []
        md_list = self.annotations[stem]["missed_dust"]
        added = 0
        for idx in sorted(self.selected_rejected):
            if idx < len(rejected_list):
                r = rejected_list[idx]
                md_list.append({"cx": r["cx"], "cy": r["cy"]})
                added += 1
        self.selected_rejected = set()
        self._auto_save(stem)
        self._redraw_markers()
        self._update_count_label()
        self._populate_items_list()
        self._set_info_text(f"Added {added} rejected candidate(s) as missed dust.")

    def _mark_fp(self):
        if not self.selected_detected:
            return
        stem = self.images[self.current_idx]["stem"]
        self.annotations[stem]["false_positives"] |= self.selected_detected
        self._auto_save(stem)
        self._redraw_markers()
        self._populate_items_list()
        self._update_info_from_selection()

    def _clear_fp(self):
        if not self.selected_detected:
            return
        stem = self.images[self.current_idx]["stem"]
        self.annotations[stem]["false_positives"] -= self.selected_detected
        self._auto_save(stem)
        self._redraw_markers()
        self._populate_items_list()
        self._update_info_from_selection()

    def _removable_selected(self):
        """Something Del removes is selected: a hand-added missed dust / thread,
        or a detection a boost added (a plain detection is marked false
        positive instead — M)."""
        if self.selected_missed or self.selected_missed_stroke is not None:
            return True
        det = (self.images[self.current_idx].get("detected") or []) if self.images else []
        return any(i < len(det) and det[i].get("boosted") for i in self.selected_detected)

    def _remove_detected(self, img, drop):
        """Remove detections `drop` (indices) from a frame, re-indexing every
        marking that indexes them (false positives, radius / source / path
        overrides, notes, the mismatch lists, the auto-placed sources), then
        write the detections (_frame_spots_changed) + the marking."""
        stem = img["stem"]
        det = img.get("detected") or []
        drop = set(drop)
        keep = [i for i in range(len(det)) if i not in drop]
        remap = {old: new for new, old in enumerate(keep)}
        img["detected"] = [det[i] for i in keep]
        ann = self.annotations[stem]
        ann["false_positives"] = {remap[i] for i in ann.get("false_positives") or ()
                                  if i in remap}
        for key in ("source_overrides", "radius_overrides", "path_overrides",
                    "spot_notes"):
            ann[key] = {remap[i]: v for i, v in (ann.get(key) or {}).items()
                        if i in remap}
        for key in ("source_mismatches", "radius_mismatches"):
            ann[key] = [dict(m, spot_idx=remap[m["spot_idx"]])
                        for m in ann.get(key) or [] if m.get("spot_idx") in remap]
        if stem in self._auto_source:
            self._auto_source[stem] = {remap[i] for i in self._auto_source[stem]
                                       if i in remap}
        self._frame_spots_changed(img)
        self._auto_save(stem)

    def _remove_missed(self):
        """Del: remove the selected hand-added items (a missed thread / missed
        dust) and the selected detections a BOOST added (2026-12-11, user: "I
        cannot delete things found by auto boosting" — Del only knew hand-added
        items). A plain detection is marked false positive (M) instead."""
        stem = self.images[self.current_idx]["stem"]
        # Remove a selected hand-drawn missed thread first.
        if self.selected_missed_stroke is not None:
            ms_list = self.annotations[stem].get("missed_strokes", [])
            if self.selected_missed_stroke < len(ms_list):
                del ms_list[self.selected_missed_stroke]
            self.selected_missed_stroke = None
            self.remove_missed_btn.setEnabled(False)
            self._auto_save(stem)
            self._redraw_markers()
            self._set_info_text("Missed thread removed.")
            return
        img = self.images[self.current_idx]
        det = img.get("detected") or []
        boosted = sorted(i for i in self.selected_detected
                         if i < len(det) and det[i].get("boosted"))
        if not self.selected_missed and not boosted:
            if self.selected_detected:
                self._set_info_text(
                    "A detected spot isn't removed: mark it false positive (M).\n"
                    "  Del removes hand-added dust / threads and spots a boost added.")
            return
        done = []
        if self.selected_missed:
            md_list = self.annotations[stem]["missed_dust"]
            n = 0
            for idx in sorted(self.selected_missed, reverse=True):
                if idx < len(md_list):
                    del md_list[idx]
                    n += 1
            done.append(f"{n} missed dust marker(s)")
        if boosted:
            self._remove_detected(img, boosted)
            done.append(f"{len(boosted)} boosted spot(s)")
        self.selected_missed = set()
        self.selected_detected = set()
        self.selected_keypoint = None     # indices into the old detections
        self.selected_source = None
        self.remove_missed_btn.setEnabled(False)
        self._auto_save(stem)
        self._redraw_markers()
        self._update_count_label()
        self._populate_items_list()
        self._set_info_text("Removed " + " and ".join(done) + ".")

    # ------------------------------------------------------------------
    # Item table hooks
    # ------------------------------------------------------------------

    def configure_item_tags(self, tree):
        tree.tag_configure("det",     foreground="#cccccc")
        tree.tag_configure("fp",      foreground="#ff8888")
        tree.tag_configure("missed",  foreground="#00ddcc")
        tree.tag_configure("boosted", foreground="#20d0ff")

    def item_panel_header_text(self):
        img_dict = self.images[self.current_idx]
        ann = self.annotations[img_dict["stem"]]
        detected = img_dict.get("detected") or []
        missed = ann["missed_dust"]
        missed_strokes = ann.get("missed_strokes", [])
        stroke_suffix = f", {len(missed_strokes)} thread(s)" if missed_strokes else ""
        return f"{len(detected)} detected, {len(missed)} missed{stroke_suffix}"

    def item_rows(self):
        img_dict = self.images[self.current_idx]
        stem = img_dict["stem"]
        ann = self.annotations[stem]
        detected = img_dict.get("detected") or []
        missed = ann["missed_dust"]
        missed_strokes = ann.get("missed_strokes", [])

        spot_notes = ann.get("spot_notes", {})
        rows = []
        for i, spot in enumerate(detected):
            is_fp = i in ann["false_positives"]
            has_note = i in spot_notes
            rows.append({
                "iid": f"det_{i}",
                "values": (i,
                           int(spot["cx"]),
                           int(spot["cy"]),
                           int(spot["brush_radius_px"]),
                           f"{spot['contrast']:.1f}",
                           f"{spot['texture']:.1f}",
                           "●" if is_fp else "",
                           "✎" if has_note else ""),
                "tag": ("fp" if is_fp
                        else "boosted" if spot.get("boosted") else "det"),
                "kind": "detected", "idx": i,
                "sort": {"idx": i,
                         "cx":  spot["cx"],            "cy":  spot["cy"],
                         "r":   spot["brush_radius_px"],
                         "ctr": spot["contrast"],      "tex": spot["texture"],
                         "fp":  1 if is_fp else 0,
                         "nt":  1 if has_note else 0},
            })

        for i, md in enumerate(missed):
            has_note = bool(md.get("note"))
            rows.append({
                "iid": f"missed_{i}",
                "values": (f"m{i}", int(md["cx"]), int(md["cy"]), "", "", "", "",
                           "✎" if has_note else ""),
                "tag": "missed",
                "kind": "missed", "idx": i,
                "sort": {"idx": 100000 + i,
                         "cx":  md["cx"],  "cy":  md["cy"],
                         "r": -1, "ctr": -1, "tex": -1, "fp": 0,
                         "nt": 1 if has_note else 0},
            })

        for i, ms in enumerate(missed_strokes):
            path = ms.get("path", [])
            if not path:
                continue
            mid = path[len(path) // 2]
            cx, cy = mid[0], mid[1]
            has_note = bool(ms.get("note"))
            rows.append({
                "iid": f"mstroke_{i}",
                "values": (f"t{i}", int(cx), int(cy), "", "", "", "",
                           "✎" if has_note else ""),
                "tag": "missed",
                "kind": "missed_stroke", "idx": i,
                "sort": {"idx": 200000 + i,
                         "cx": cx, "cy": cy,
                         "r": -1, "ctr": -1, "tex": -1, "fp": 0,
                         "nt": 1 if has_note else 0},
            })
        return rows

    def is_row_currently_selected(self, row):
        # A row counts as selected either when its marker OR its healing source
        # is the current selection (clicking a source highlights the parent item).
        if row["kind"] == "detected" and (row["idx"] in self.selected_detected
                                          or self.selected_source == row["idx"]):
            return True
        if row["kind"] == "missed" and (row["idx"] in self.selected_missed
                                        or self.selected_missed_source == row["idx"]):
            return True
        if row["kind"] == "missed_stroke" and (
                row["idx"] == self.selected_missed_stroke
                or self.selected_missed_stroke_source == row["idx"]):
            return True
        return False

    def on_item_row_selected(self, row):
        self.selected_detected = set()
        self.selected_rejected = set()
        self.selected_missed = set()
        self.selected_missed_stroke = None
        self.selected_source = None
        self.selected_missed_source = None
        self.selected_missed_stroke_source = None

        if row["kind"] == "detected":
            self.selected_detected = {row["idx"]}
            self.remove_missed_btn.setEnabled(self._removable_selected())
        elif row["kind"] == "missed":
            self.selected_missed = {row["idx"]}
            self.remove_missed_btn.setEnabled(True)
        elif row["kind"] == "missed_stroke":
            self.selected_missed_stroke = row["idx"]
            self.remove_missed_btn.setEnabled(True)

        self._update_info_from_selection()
        self._redraw_markers()

    def selected_row_iid(self):
        # A selected healing source maps to its PARENT item's row, so clicking a
        # source scrolls/highlights the corresponding entry in the table.
        if self.selected_detected:
            return f"det_{next(iter(self.selected_detected))}"
        if self.selected_source is not None:
            return f"det_{self.selected_source}"
        if self.selected_missed:
            return f"missed_{next(iter(self.selected_missed))}"
        if self.selected_missed_source is not None:
            return f"missed_{self.selected_missed_source}"
        if self.selected_missed_stroke is not None:
            return f"mstroke_{self.selected_missed_stroke}"
        if self.selected_missed_stroke_source is not None:
            return f"mstroke_{self.selected_missed_stroke_source}"
        return None

    def selection_center(self):
        img_dict = self.images[self.current_idx]
        stem = img_dict["stem"]
        if self.selected_detected:
            idx = next(iter(self.selected_detected))
            spots = img_dict.get("detected") or []
            if idx < len(spots):
                return (spots[idx]["cx"], spots[idx]["cy"])
        elif self.selected_missed:
            idx = next(iter(self.selected_missed))
            md = self.annotations[stem]["missed_dust"]
            if idx < len(md):
                return (md[idx]["cx"], md[idx]["cy"])
        elif self.selected_missed_stroke is not None:
            ms_list = self.annotations[stem].get("missed_strokes", [])
            idx = self.selected_missed_stroke
            if idx < len(ms_list):
                path = ms_list[idx].get("path", [])
                if path:
                    mid = path[len(path) // 2]
                    return (mid[0], mid[1])
        return None

    # ------------------------------------------------------------------
    # Report generation
    # ------------------------------------------------------------------

    def report_title(self):
        if self.sensor_mode:
            return "SENSOR DUST DETECTION DEBUG REPORT"
        return "DUST DETECTION DEBUG REPORT"

    def report_constants_lines(self):
        constants = self.data.get("constants", {})
        lines = ["Detection constants at time of run:"]
        if self.sensor_mode:
            for key in ["SENSOR_SIGMA_INNER_FRAC", "SENSOR_SIGMA_OUTER_FRAC",
                        "SENSOR_DOG_MIN_CONTRAST", "SENSOR_MIN_RADIUS_FRAC",
                        "SENSOR_MAX_BLOB_RADIUS_FRAC", "SENSOR_CLUSTER_RADIUS_NORM",
                        "SENSOR_DUST_MIN_FRAMES", "SENSOR_BRUSH_SCALE",
                        "SENSOR_MAX_CANDIDATE_TEXTURE",
                        "SENSOR_MAX_CANDIDATES_FOR_CONSENSUS",
                        "SENSOR_MAX_CORRECTION_TEXTURE", "SENSOR_MAX_SOURCE_TEXTURE",
                        "MAX_FORMS", "MIN_BRUSH_FRAC"]:
                if key in constants:
                    lines.append(f"  {key} = {constants[key]}")
            return lines
        # Key constants
        for key in ["NOISE_THRESHOLD_MULTIPLIER", "MIN_ABSOLUTE_THRESHOLD",
                    "MIN_SPOT_AREA_FRAC", "MAX_SPOT_AREA_FRAC", "MIN_ASPECT_RATIO",
                    "MIN_COMPACTNESS", "MIN_SOLIDITY", "MIN_CIRCULARITY",
                    "MAX_LOCAL_TEXTURE_SMALL", "MAX_LOCAL_TEXTURE_LARGE",
                    "MIN_CONTRAST_TEXTURE_RATIO", "MAX_BG_GRADIENT_RATIO",
                    "MAX_EXCESS_SATURATION", "MAX_CONTEXT_TEXTURE",
                    "LARGE_SPOT_AREA_THRESHOLD_FRAC", "LARGE_SPOT_MIN_CONTRAST",
                    "ISOLATION_RADIUS_FRAC", "MAX_NEARBY_ACCEPTED",
                    "SOFT_CONTEXT_VOTE_THRESHOLD", "SOFT_TEXTURE_VOTE_THRESHOLD",
                    "SOFT_RATIO_VOTE_THRESHOLD", "MIN_DUST_VOTES",
                    "REJECT_LOG_CONTRAST_MIN",
                    "MIN_BRUSH_FRAC", "BRUSH_HARDNESS"]:
            if key in constants:
                lines.append(f"  {key} = {constants[key]}")
        return lines

    def report_body_lines(self):
        lines = []
        total_fp = 0
        total_missed = 0
        total_src_repositions = 0
        images_with_annotations = 0

        for img_dict in self.images:
            stem = img_dict["stem"]
            ann = self.annotations[stem]
            detected = img_dict.get("detected") or []
            rejected_list = img_dict.get("rejected") or []
            fp_indices = ann["false_positives"]
            missed_list = ann["missed_dust"]
            src_overrides = ann.get("source_overrides", {})

            radius_overrides = ann.get("radius_overrides", {})
            spot_notes = ann.get("spot_notes", {})
            missed_notes = [(i, m) for i, m in enumerate(missed_list) if m.get("note")]
            stroke_notes = [(i, ms) for i, ms in enumerate(ann.get("missed_strokes", []))
                            if ms.get("note")]
            has_notes = bool(spot_notes or missed_notes or stroke_notes)
            total_fp += len(fp_indices)
            total_missed += len(missed_list)
            total_src_repositions += len(src_overrides)
            has_annotations = bool(fp_indices or missed_list or src_overrides
                                   or radius_overrides or has_notes)
            if has_annotations:
                images_with_annotations += 1

            lines.append("=" * 48)
            lines.append(f"IMAGE: {stem}  ({img_dict['width']} x {img_dict['height']} px)")
            lines.append(f"  Detected: {len(detected)} | "
                         f"Rejected shown: {len(rejected_list)} | "
                         f"FP marked: {len(fp_indices)} | "
                         f"Missed added: {len(missed_list)}")

            if not has_annotations:
                lines.append("  No user annotations.")
                lines.append("")
                continue

            # False positives
            lines.append("")
            if fp_indices:
                lines.append("  FALSE POSITIVES (detected, should be ignored):")
                for i in sorted(fp_indices):
                    if i < len(detected):
                        s = detected[i]
                        lines.append(
                            f"    cx={s['cx']:.1f}  cy={s['cy']:.1f}  "
                            f"enc_r={s['radius_px']:.1f}px  area={s['area']}  "
                            f"contrast={s['contrast']:.1f}  texture={s['texture']:.1f}  "
                            f"excess_sat={s['excess_sat']:.1f}")
            else:
                lines.append("  FALSE POSITIVES: none")

            # Missed dust
            lines.append("")
            if missed_list:
                lines.append("  MISSED DUST (not detected, should have been):")
                for m in missed_list:
                    lines.append(f"    cx={m['cx']:.0f}  cy={m['cy']:.0f}")
            else:
                lines.append("  MISSED DUST: none")

            # Source repositions
            src_overrides = ann.get("source_overrides", {})
            if src_overrides:
                lines.append("")
                lines.append("  SOURCE REPOSITIONS (user-adjusted heal sources):")
                for spot_idx in sorted(src_overrides.keys()):
                    src_cx, src_cy = src_overrides[spot_idx]
                    lines.append(f"    Spot #{spot_idx}: src=({src_cx:.0f}, {src_cy:.0f})")

            # Radius corrections
            if radius_overrides:
                lines.append("")
                lines.append("  RADIUS CORRECTIONS (user-annotated correct brush radius):")
                for spot_idx in sorted(radius_overrides.keys()):
                    corr_r = radius_overrides[spot_idx]
                    if spot_idx < len(detected):
                        corr_str, orig_str = _two_sizes(
                            float(corr_r), float(detected[spot_idx]["brush_radius_px"]))
                    else:
                        corr_str, orig_str = f"{corr_r:.1f}", "?"
                    lines.append(
                        f"    Spot #{spot_idx}: corrected={corr_str}px  detected={orig_str}px")

            # User notes (free-text comments on objects)
            if has_notes:
                lines.append("")
                lines.append("  USER NOTES (free-text comments on objects):")
                for i in sorted(spot_notes):
                    if i < len(detected):
                        s = detected[i]
                        lines.append(f"    Detected #{i} (cx={s['cx']:.0f}, "
                                     f"cy={s['cy']:.0f}): {spot_notes[i]}")
                    else:
                        lines.append(f"    Detected #{i}: {spot_notes[i]}")
                for i, m in missed_notes:
                    lines.append(f"    Missed dust #{i} (cx={m['cx']:.0f}, "
                                 f"cy={m['cy']:.0f}): {m['note']}")
                for i, ms in stroke_notes:
                    path = ms.get("path", [])
                    mid = path[len(path) // 2] if path else (0, 0)
                    lines.append(f"    Missed thread #{i} (mid cx={mid[0]:.0f}, "
                                 f"cy={mid[1]:.0f}): {ms['note']}")

            # Rejected candidates (for context)
            if rejected_list:
                lines.append("")
                lines.append(f"  REJECTED CANDIDATES ({len(rejected_list)} total, for context):")
                for r in rejected_list[:50]:
                    lines.append(
                        f"    cx={r['cx']:.0f}  cy={r['cy']:.0f}  "
                        f"area={r['area']}  contrast={r['contrast']:.1f}  "
                        f"reason={r['reason']}  detail={r['detail']}")
                if len(rejected_list) > 50:
                    lines.append(f"    ... and {len(rejected_list) - 50} more")

            lines.append("")

        lines.append("=" * 48)
        lines.append("SUMMARY")
        lines.append(f"  Total false positives across all images: {total_fp}")
        lines.append(f"  Total missed dust across all images: {total_missed}")
        lines.append(f"  Total source repositions across all images: {total_src_repositions}")
        lines.append(f"  Images with annotations: {images_with_annotations} / {len(self.images)}")
        lines.append("")
        return lines


# Backwards-compatible alias (external callers may refer to DebugUI)
DebugUI = DustDebugUI


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    # Flags (consumed before run_main, which reads argv[1] as the session dir):
    #   --apply       : write dust_results.txt on close (apply-from-folder flow)
    #   --choose-dir  : pop a native folder picker instead of a positional dir
    if "--apply" in sys.argv:
        DustDebugUI.apply_mode = True
        # apply-capable session => the close dialog decides apply / delete-temp.
        DustDebugUI.CLOSE_DIALOG = True
    if "--choose-dir" in sys.argv:
        DustDebugUI.choose_dir = True
        # A saved ground-truth folder must never be deleted: grey out delete-temp.
        DustDebugUI.CLOSE_DELETE_TEMP_ENABLED = False
    if "--import-gt" in sys.argv:
        DustDebugUI.import_gt = True
        DustDebugUI.apply_mode = True   # import-GT always writes on close
        DustDebugUI.CLOSE_DIALOG = True
    sys.argv = [a for a in sys.argv if a not in ("--apply", "--choose-dir", "--import-gt")]
    DustDebugUI.run_main(
        usage="Usage: debug_ui.py <export_dir> [--apply] [--choose-dir] [--import-gt]")


if __name__ == "__main__":
    main()
