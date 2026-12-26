"""Auto-negadoctor: derive darktable negadoctor params for a roll of
DSLR-scanned color negative frames.

Called by auto_negadoctor.lua on linear-Rec2020 exports of the uninverted
negatives (negadoctor absent / disabled in the history). The export width is
set Lua-side and analysis is resolution-independent (size-dependent constants
are fractions of the frame dimension):

    python auto_negadoctor.py [--debug-ui] img1.tif ...

Input formats:
  - 16-bit TIFF in linear Rec2020 (what the Lua side exports; REQUIRED for
    accurate film-base color: orange film base is out of sRGB gamut, an
    sRGB export clips its R channel)
  - 8-bit sRGB JPEG/PNG fallback (tests, manual runs): linearized + matrixed
    to Rec2020; the film-base R channel is typically clipped there, so Dmin
    is recovered only approximately

Pipeline (single pass, no darktable round-trip):
  0. roll-wide vignette (analytical: the per-pixel envelope of all frames)
  1. per frame: linearize export -> approx module-input linear RGB; its
     brightest pixels feed the NN film base (film_base_nn) and the film-type
     (colour / B&W) detection
  2. roll-wide: the NN film base picks the base colour from every frame's
     colours (exposure-normalized via EXIF, shutter*iso/N^2); it reaches every
     frame as Dmin rescaled by that frame's exposure factor. The NN crop
     (crop_nn) crops the roll. (The analytical film-base search + content crop
     were removed 2026-12-04: a preset without those models fails the roll.)
  3. per frame: the direct NN inversion (nn_direct) sets every negadoctor
     param from the negative inside the crop + Dmin (B&W: each frame
     neutralized from its own pixels, the model's B&W prior). (The analytical
     inversion was removed 2026-12-05: a preset without a direct model — or a
     B&W roll whose model has no B&W prior — fails the roll.)
  4. emit negadoctor_results.txt (params as ready 152-char hex blob) and,
     for --debug-ui, per-frame {stem}_debug_nega.json sessions (the UI renders
     the inverted preview + mask live from these — no baked images), then
     launch debug_ui.py

Results file format:
  OK|stem|params=<hex>
  DETAIL|stem|Dmin=..|D_max=..|...   (human/log only, Lua ignores)
  ERR|stem|message
"""

import json
import math
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

# darktable TIFFs carry vendor EXIF tags libtiff doesn't know; without this
# every imread floods the log with cv::TIFF_Warning lines
try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# the repo root, for the code shared with auto_retouch (common/) — after this
# folder, so `import auto_negadoctor` keeps finding this module
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import nega_model as nm
import banding as _banding
import banding_pattern as _banding_pattern
from common import orientation as ori
import tuning as _tuning

# --- batch parallelism -------------------------------------------------------
# The per-frame stages (frame pixels for the film base, crop profiles, the B&W
# neutral fit, the NN inversion) are independent and CPU/IO-bound, so they run
# frame-parallel.
# Worker threads are NAMED with nega_model's pool prefix, which makes the
# per-pixel render parallelism (render_negadoctor / linear_to_srgb) run INLINE
# inside them — coarse frame-level parallelism instead of nested oversubscription.
# Override the width with NEGA_PROC_WORKERS.
_PROC_WORKERS_ENV = int(os.environ.get("NEGA_PROC_WORKERS", "0"))
# Cache each frame's decoded (enc_f, lin) on its dict so the stages (A/B1/B2)
# share ONE TIFF decode instead of re-reading it per stage.
# process_roll strips it before the dicts are serialized. Disable with
# NEGA_FRAME_CACHE=0 to trade the speedup for a much smaller peak RSS (the cache
# holds every frame's float buffers resident from stage A until the run ends).
_FRAME_CACHE = os.environ.get("NEGA_FRAME_CACHE", "1") != "0"


# Set on a thread (via `serial_frames()`) when the caller is ALREADY a parallel
# worker — e.g. a calibration trial thread (cmaes/random/spsa). Then the per-frame
# stages must NOT spawn their own pool on top: P trial threads each starting an
# 8-wide pool = P*8 threads thrashing the memory bus (the per-frame work is
# bandwidth-bound, knee ~8). The runner's own eval_frames already serializes the
# per-frame loop this way; this extends the SAME guard to process_roll /
# estimate_vignette, which the inversion/vignette FULL evaluators call per trial.
_serial_local = threading.local()


@contextmanager
def serial_frames():
    """Force the per-frame stages onto a SINGLE worker for the duration, so a
    caller that is itself a parallel-trial thread doesn't spawn a nested pool and
    oversubscribe the memory bus. No-op for nested use (already serial)."""
    prev = getattr(_serial_local, "on", False)
    _serial_local.on = True
    try:
        yield
    finally:
        _serial_local.on = prev


def _proc_workers(n):
    if getattr(_serial_local, "on", False):
        return 1
    if _PROC_WORKERS_ENV > 0:
        return max(1, min(_PROC_WORKERS_ENV, n))
    # The per-frame stages are MEMORY-BANDWIDTH bound (each streams several
    # full-frame float64 buffers), so throughput plateaus around 8 threads and
    # MORE workers just thrash the memory bus — measured knee on a 20-core box:
    # 8w≈20s, 16w≈24s (worse), 20w≈19s. Cap at the knee; override with
    # NEGA_PROC_WORKERS if your machine has more memory bandwidth.
    #ILYA: 8 is good for large jobs, despite CPU is used more actively with 20,
    #in reality the process takes longer, seems really due to memory bandwidth
    return max(1, min((os.cpu_count() or 1), 8, n))


def _get_loaded(fr):
    """(enc_f, lin) for a frame — loaded once and reused across stages (all of
    which call load_frame with the same vignette + scanner-banding fix: the fix
    is known only after stage A, which then corrects the cached buffer itself —
    scanner_banding), unless NEGA_FRAME_CACHE=0."""
    cached = fr.get("_loaded")
    if cached is not None:
        return cached
    loaded = load_frame(fr["path"], fr.get("vignette"), fr.get("banding"))
    if _FRAME_CACHE:
        fr["_loaded"] = loaded
    return loaded


class _Progress:
    """Thread-safe running progress: each tick advances the shared counter and
    reports the new total (out-of-order ticks are fine for the Lua bar)."""

    def __init__(self, cb, total):
        self._cb, self._total = cb, total
        self._done, self._lock = 0, threading.Lock()

    def tick(self, n=1):
        if not self._cb:
            return
        with self._lock:
            self._done += n
            d = self._done
        self._cb(d, self._total)


def _map_frames(fn, items, workers, on_done=None, on_result=None):
    """Apply fn to each item, order-preserving. Runs in a named thread pool
    when workers > 1 (so nested pixel-render runs inline); else inline. fn must
    be self-contained — it may mutate its OWN item but not shared state.

    on_done(): fired once per completed item (no arg) — progress counter.
    on_result(item): fired with each finished item, in order — lets a caller
    stream results as they finalize (e.g. the debug UI's progressive display).
    Both fire on the collecting (caller's) thread, not the worker threads."""
    results = [None] * len(items)
    if workers <= 1 or len(items) <= 1:
        for i, it in enumerate(items):
            results[i] = fn(it)
            if on_done:
                on_done()
            if on_result:
                on_result(results[i])
        return results
    # NOTE: not a `with` block on purpose — the executor's __exit__ does
    # shutdown(wait=True), which on Ctrl-C blocks until every already-submitted
    # task finishes (the whole roll). On any interrupt/error we instead drop the
    # queued tasks (cancel_futures) and return immediately so KeyboardInterrupt
    # propagates promptly to the runner's top-level handler.
    ex = ThreadPoolExecutor(max_workers=workers,
                            thread_name_prefix=nm._POOL_PREFIX)
    try:
        futures = [ex.submit(fn, it) for it in items]
        for i, fut in enumerate(futures):
            results[i] = fut.result()
            if on_done:
                on_done()
            if on_result:
                on_result(results[i])
    except BaseException:
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    ex.shutdown(wait=True)
    return results


# Per-frame wall-cost weights for the progress bar, so it advances ~uniformly in
# TIME across the very differently-priced stages instead of jumping (equal count
# per stage made it race through the cheap stages and crawl/leap on the others).
# Measured 2026-12-05 = wall seconds per frame x 10 of each stage's _map_frames
# plus the serial work before it (the NN film base's roll prediction counts to
# the crop), preset chain_05Dec2026, 37 frames, 8 workers, warm file cache:
# colour roll 2511-12-1 (16.9 s) 0.093 / 0.105 / 0.247 / 0.000 / 0.006, B&W roll
# 2209-3 (16.0 s) 0.093 / 0.102 / 0.226 / 0.002 / 0.005. Only the ratios matter;
# re-measure if a stage's cost shifts. Frames stream in during B2, i.e. near the
# end of the bar — that is where they really finalize.
_PROG_W_VIG = 0.9    # stage 0: decode every TIFF (read + colour-manage)
_PROG_W_A = 1.0      # stage A: the NN film base's frame pixels on the cached decode
_PROG_W_CROP = 2.4   # stage B1a: the NN crop's edge profiles (+ the film base before)
_PROG_W_B1 = 0.02    # stage B1b: Dmin + the B&W neutral fit
_PROG_W_B2 = 0.06    # stage B2: the direct NN inversion
# + B2's orientation suggestion when the preset names a model (measured
# 2026-12-10, nn_orient_10Dec2026, 37 frames, 8 workers: +0.01 s/frame on B&W
# roll 1905-1, +0.04 on colour roll 2406-07-1 — the MobileNet pass per frame)
_PROG_W_ORIENT = 0.25
_PROG_W_TOTAL = _PROG_W_VIG + _PROG_W_A + _PROG_W_CROP + _PROG_W_B1 + _PROG_W_B2
_PROG_W_PREFIX = _PROG_W_VIG + _PROG_W_A   # standalone process_roll_prefix

# --- resolution independence -------------------------------------------------
# Every size-dependent constant below is a RATIO of the frame dimension (a
# *_FRAC), turned into pixels at use sites with `int(round(w * FRAC))` (and a
# `max(1, …)` floor where a count of zero would be degenerate). There is no
# reference resolution: detection geometry scales directly with the export,
# whatever its width. Never introduce a raw pixel count tied to the export
# size — express it as a fraction of the dimension.

# --- TUNING CONSTANTS now live in tuning.py + presets/*.json -----------------
# The fittable taste/quality knobs (border trim, crop, film-base/patch search,
# percentiles, white balance, print tune, vignette) were moved OUT of this file:
# their VALUES are in presets/<name>.json and their full per-field RATIONALE is
# in tuning.py's FIELDS schema (JSON can't hold comments). They are loaded into
# the immutable DEFAULT_TUNING below and mirrored back into module globals (so
# the calibration registry's getattr/setattr utilities keep working), then read
# by the analysis functions via an explicit `cfg` argument. Adopting calibration
# results is now "drop in a new preset", not editing this file.
#
# Only NON-tunable correctness facts stay here as plain constants — a different
# value would be a BUG (corrupt sidecar / wrong clip detection), not a different
# look, so there is no objective to fit them against:
CLIP_SRGB_THR = 0.97               # stored-encoding value above this counts as clipped
PRINT_TUNE_SUBSAMPLE_FRAC = 0.003  # the clip check renders every Nth pixel; stride
                                   # = frac of width (keeps sample count ~constant)
                                   # (named after the removed print tune it served)
# The hard-clip budget: the fraction of rendered pixels (any channel >= 0.999)
# allowed to clip — the direct trainer's loss + verdict and the debug UI's clip
# meter use it. (Was the analytical print tune's PRINT_CLIP_BUDGET, 0.003 in
# every preset, until 2026-12-05.)
CLIP_BUDGET = 0.003
# The highlight percentile the debug UI's brighter / darker op holds (P99.9 of
# the rendered luma).
HIGHLIGHT_PCT = 99.9

# --- black & white film support ----------------------------------------------
# A B&W negative has a NEUTRAL grey film base, not the strongly-orange colour-
# negative mask. The DSLR always scans as RGB (the film is B&W, the sensor is
# colour), so a B&W roll can NOT be told apart by channel count — it's identified
# by its bright pixels being grey (film_base_nn.film_type). bw_mode is a runtime
# MODE, not a taste knob, so it is threaded alongside cfg rather than living in
# the Tuning schema/presets:
#   "auto" (default) — detect the film type from the roll's bright pixels (orange
#           on colour film, grey on B&W; colour when it can't tell).
#   "on"  — force B&W.
#   "off" — force colour.
# For B&W the pixel math is unchanged (a grey negative just inverts
# monochromatically); the NN film base runs in its B&W mode, the crop needs a MONO
# model, every frame is neutralized from its own pixels and the film stock is
# adaptive (see auto_negadoctor/CLAUDE.md "Black & white film").
BW_MODES = ("auto", "on", "off")
BW_FIT_STRIDE_FRAC = 0.003         # B&W neutral fit: pixel stride, frac of width

# darktable lens-module params template (modversion 10, 356 bytes), taken
# from the user's manually tuned roll: lensfun method, Nikon D750 + AF-S
# Micro Nikkor 60mm f/2.8G ED. encode_lens_params() / lens_params_hex() patch
# the manual vignette fields and clear the lensfun VIGNETTING modify-flag so the
# manual correction (fitted to our TOTAL estimate) is the sole vignette
# handler while lensfun keeps distortion/TCA. The camera/lens IDENTITY in it
# (camera, lens, focal, aperture, focus distance, crop factor) is NOT used as-is
# on apply: the Lua side overwrites those fields per image from that image's own
# EXIF, the way darktable's lens module fills its defaults (2026-11-30, after a
# roll shot with a Sigma 50mm got the 60mm Nikkor's corrections). Only the
# method / flags / fine-tune fields of this template are rig-independent.
LENS_TEMPLATE_HEX = (
    "0100000007000000000000000000803f0000803f0000704200009041bbe2403e010000004e696b6f6e204437353000000000"
    "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "00000000000000000000000000004e696b6f6e2041462d53204d6963726f204e696b6b6f722036306d6d20662f322e384720"
    "4544000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000803f"
    "0000803f0000803f0000803f0000803f0000803f0000803f000000000000803f010000008941403ff0a7c63d0000003f0000"
    "000000000000"
)
LENS_MODFLAG_VIGNETTING = 1 << 1   # dt_iop_lens_modify_flag_t
LENS_V_OFFSET = 336                # v_strength/v_radius/v_steepness floats
LENS_MODFLAGS_OFFSET = 4

# Fallback manual-vignette params applied when the roll-wide estimate fails
# (envelope not vignette-like, or fitted strength below VIG_MIN_STRENGTH) on a
# CAMERA scan. The rig's lens + holder always vignettes some, so a missing fit
# means the roll was too dark/textured to recover the envelope, NOT that there is
# no falloff - applying nothing then leaves the corners over-bright. These are the
# centre-brightest reference roll's fitted values (2512-2601-1), the most
# representative known-good correction for this rig. A roll WITHOUT a shutter time
# in its EXIF was not shot by a camera (a film scanner's TIFFs, 2026-12-11) and
# gets no fallback: the rig's falloff is not its falloff (vignette_fallback).
DEFAULT_VIGNETTE = {"strength": 0.525, "radius": 0.05, "steepness": 0.375}

# Frames whose size is within this fraction (per dimension) of the roll's most
# common size are pooled into one vignette envelope, resampled onto its grid. A
# camera export has ONE size, but a film scanner crops each frame itself (roll
# 2208-1, PrimeFilm XEs: 17 sizes from 1999x1334 to 1999x1360), so an exact-size
# match pooled 1 frame of 38 and the fit failed ("too few frames"). A structural
# choice, not a tuning constant: every GT roll has a single size (nothing to fit).
VIG_SHAPE_TOL = 0.02

RESULTS_FILENAME = "negadoctor_results.txt"


# ---------------------------------------------------------------------------
# Tuning configuration object (dependency injection of the fittable constants)
# ---------------------------------------------------------------------------
# The schema + per-field docs live in tuning.py; the VALUES live in a preset
# JSON (presets/<name>.json). DEFAULT_TUNING is the active preset, selected by
# --preset / $NEGA_PRESET (default "default"). The analysis functions read it
# from an explicit `cfg` argument; production / darktable calls omit cfg and get
# DEFAULT_TUNING. The calibration runner builds a per-trial Tuning with
# `cfg._replace(NAME=val)` and threads it down — nothing mutates shared module
# state, so independent trials (random_search) run in parallel THREADS.
Tuning = _tuning.Tuning
_TUNABLE_NAMES = tuple(_tuning.FIELDS)   # back-compat for the registry/tests
DEFAULT_PRESET = os.environ.get("NEGA_PRESET", "default")
DEFAULT_TUNING = _tuning.load(DEFAULT_PRESET)
# Mirror the loaded values back onto module globals so the calibration
# registry's getattr/setattr utilities (current/snapshot/restore/apply) and any
# legacy bare reference still resolve. The source holds NO hardcoded values now.
globals().update(DEFAULT_TUNING._asdict())

# What DARKTABLE runs use: presets/active.txt, read by main() on every run (so
# switching it needs no darktable restart — Python starts fresh each time). Only
# main() reads it: DEFAULT_PRESET above stays "default"/$NEGA_PRESET, so the
# calibration runner + tests are never moved by a darktable-side choice.
ACTIVE_PRESET_FILE = Path(_tuning.PRESETS_DIR) / "active.txt"


def read_active_preset(path=None):
    """The entry of presets/active.txt: its first line that is not blank or a
    `#` comment — a preset name (presets/NAME.json) or a .json path, as the debug
    UI's preset dropdown shows it.

    Returns (preset, entry); (None, None) when the file is missing or holds no
    entry (= the bundled "default"). Raises ValueError on an "nn: NAME" entry:
    the spec-07 NN inversion models it named were removed 2026-12-05."""
    path = Path(path) if path else ACTIVE_PRESET_FILE
    if not path.is_file():
        return None, None
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        entry = raw.strip()
        if not entry or entry.startswith("#"):
            continue
        if entry.lower().startswith("nn:"):
            raise ValueError(f"{entry!r}: NN inversion models (\"nn: NAME\", spec 07) "
                             "were removed 2026-12-05 — name a preset instead")
        return entry, entry
    return None, None


# ---------------------------------------------------------------------------
# EXIF
# ---------------------------------------------------------------------------

def parse_exif_params(params_file):
    """Parse exif_params.txt written by the Lua side.

    Line format: filename|exposure=0.010000|aperture=5.600000|iso=100.000000
    [|focal=50.000000|camera=NIKON D750|lens=Sigma Macro 50mm F2.8 EX DG]
    (the trailing focal/camera/lens fields since 2026-11-30 — provenance only:
    which rig shot the roll; older files lack them).
    Returns {stem: {"exposure_s", "aperture", "iso", "focal_mm" (float|None),
    "camera", "lens" (str|None)}}.
    """
    out = {}
    if not os.path.exists(params_file):
        return out
    with open(params_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("|")
            entry = {}
            for p in parts[1:]:
                if "=" in p:
                    k, v = p.split("=", 1)
                    if k in ("camera", "lens"):
                        entry[k] = v.strip() or None
                        continue
                    try:
                        entry[k] = float(v)
                    except ValueError:
                        pass
            out[parts[0]] = {
                "exposure_s": entry.get("exposure"),
                "aperture": entry.get("aperture"),
                "iso": entry.get("iso"),
                "focal_mm": entry.get("focal"),
                "camera": entry.get("camera"),
                "lens": entry.get("lens"),
            }
    return out


def parse_source_paths(src_file):
    """Parse source_paths.txt written by the Lua side (stem|/full/source/path).

    Returns {stem: source_path}. Used to locate each frame's DURABLE annotation
    sidecar (kept next to the original raw), keyed by the full source path so
    same-named stems from different rolls (every roll has a DSC_0013) never
    collide.
    """
    out = {}
    if not os.path.exists(src_file):
        return out
    with open(src_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or "|" not in line:
                continue
            stem, path = line.split("|", 1)
            out[stem.strip()] = path.strip()
    return out


def parse_applied_state(state_file):
    """Parse applied_state.txt written by the Lua side for frames that already
    carry an applied inversion (continuous edit). Line format:
    `stem|negadoctor=<hex>|crop=<hex>` (crop optional). Returns
    {stem: {"negadoctor": hex|None, "crop": hex|None}}.
    """
    out = {}
    if not os.path.exists(state_file):
        return out
    with open(state_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or "|" not in line:
                continue
            parts = line.split("|")
            entry = {}
            for p in parts[1:]:
                if "=" in p:
                    k, v = p.split("=", 1)
                    entry[k] = v.strip()
            out[parts[0].strip()] = {
                "negadoctor": entry.get("negadoctor") or None,
                "crop": entry.get("crop") or None,
            }
    return out


# Suffix for the durable per-frame annotation sidecar kept NEXT TO the source
# raw (alongside its .xmp), so the annotate-apply "continuous edit" flow reloads
# the user's previous corrections across runs — each run uses a fresh temp
# session dir, so the in-session {stem}_annotations.json alone would be lost.
DURABLE_ANN_SUFFIX = ".negadoctor_annotations.json"


def _durable_ann_path(source_file, stem):
    return Path(source_file).parent / (stem + DURABLE_ANN_SUFFIX)


def _annotation_from_applied(nega_hex, crop_hex=None, turn=ori.NONE):
    """Reconstruct a debug-UI annotation dict from the already-APPLIED XMP
    params, so a continuous-edit re-run starts from the current darktable look
    even when no saved annotation sidecar survives (the XMP is the real source
    of truth). Only the user-tunable levers are reconstructed: the wb wheels
    (wb_low/wb_high), the print params (D_max/offset/black/gamma/soft_clip/
    exposure) and the crop. The film-base Dmin is left to the fresh auto
    re-derivation — it's reliably reproduced for the roll, and an annotation
    can't carry a Dmin vector (only a patch rect we can't invert it back to).
    `turn` = what darktable shows relative to the export (the frame's auto
    turn): darktable's crop positions are in the turned frame, annotations in
    the export's, so the crop is mapped back by its inverse. The orientation
    itself needs no annotation — the UI shows darktable's turn by default."""
    p = nm.decode_negadoctor_params(nega_hex)
    over = {name: {"corrected": float(p[name])}
            for name in ("D_max", "offset", "black", "gamma", "soft_clip", "exposure")}
    ann = {
        "print_overrides": over,
        "wb_overrides": {
            "shadows": {"corrected": [float(v) for v in p["wb_low"]]},
            "highlights": {"corrected": [float(v) for v in p["wb_high"]]},
        },
    }
    if crop_hex:
        try:
            l, t, r, b = struct.unpack("<4f", bytes.fromhex(crop_hex)[:16])
            if turn:
                l, t, r, b = ori.map_positions(ori.inverse(turn), [l, t, r, b])
            # crop_correction.corrected is a NORMALIZED [x, y, w, h] rect
            ann["crop_correction"] = {
                "corrected": [l, t, max(0.0, r - l), max(0.0, b - t)]}
        except (struct.error, ValueError):
            pass
    return ann


# Field stamped into the durable sidecar: the negadoctor params hex the frame's
# XMP carries for this saved edit ("" = no active negadoctor). The sidecar is
# only trusted while the XMP still matches — the XMP is the source of truth, so
# a Remove (or a darkroom tweak of negadoctor) since the save invalidates it.
DURABLE_XMP_STATE_KEY = "xmp_negadoctor"


def _xmp_nega_hex(applied_state, stem):
    """The frame's active negadoctor params hex per applied_state ("" = none)."""
    return ((applied_state.get(stem) or {}).get("negadoctor") or "").lower()


# Field stamped into the durable sidecar next to DURABLE_XMP_STATE_KEY: the
# frame's flip state {"base", "now"} (raw darktable codes, orientation_state.txt)
# its XMP carries for this saved edit. The sidecar's rects are in the export's
# frame = the BASE orientation, so a changed base makes them stale (the whole
# sidecar is then ignored); a changed `now` = a turn made in darktable since,
# which wins over the sidecar's orientation marking (that alone is dropped).
DURABLE_FLIP_KEY = "xmp_flip"


def _orientation_states(session_dir, stem_to_src):
    """{stem: orientation.frame_state} from the session's orientation_state.txt
    ({} when Lua didn't write one — an older plugin)."""
    return ori.load_states(Path(session_dir) / ori.STATE_FILE, stem_to_src)


def _durable_matches_xmp(data, xmp_hex):
    """True when a durable sidecar's stamped XMP state equals the current one.
    A legacy sidecar (no stamp) is trusted only while the frame is still
    inverted — after a Remove it would resurrect the removed edit."""
    recorded = data.get(DURABLE_XMP_STATE_KEY)
    if recorded is None:
        return bool(xmp_hex)
    return str(recorded).lower() == xmp_hex


def seed_session_annotations(stem_to_src, applied_state, session_dir,
                             orient=None):
    """Seed the debug session's {stem}_annotations.json for continuous edit.
    Precedence per frame: the durable sidecar next to the source raw (richest —
    carries patches/notes) if it still matches the XMP's negadoctor state and
    base orientation (DURABLE_FLIP_KEY), else reconstruct from the
    already-applied XMP params (`applied_state`), else nothing (fresh
    auto-detection). Any annotation file already in session_dir (a REUSED
    export folder holds the previous session's) is dropped first, so it can
    never outlive the darktable state it was made for. `orient` = the frames'
    orientation states (default: the session's orientation_state.txt)."""
    if orient is None:
        orient = _orientation_states(session_dir, stem_to_src)
    n_durable = n_xmp = n_stale = 0
    for stem in set(stem_to_src) | set(applied_state):
        dest = Path(session_dir) / f"{stem}_annotations.json"
        try:
            dest.unlink(missing_ok=True)
        except OSError as e:
            print(f"  Warning: could not clear old session annotations for {stem}: {e}")
        xmp_hex = _xmp_nega_hex(applied_state, stem)
        src = stem_to_src.get(stem)
        durable = _durable_ann_path(src, stem) if src else None
        if durable and durable.exists():
            try:
                with open(durable, "r", encoding="utf-8") as f:
                    data = json.load(f)
                flip_ok, keep_turn = _durable_matches_flip(data, orient.get(stem))
                if _durable_matches_xmp(data, xmp_hex) and flip_ok:
                    if not keep_turn:
                        data.pop("orientation", None)
                    with open(dest, "w", encoding="utf-8") as f:
                        json.dump(data, f, indent=2)
                    n_durable += 1
                    continue
                n_stale += 1
            except (OSError, ValueError) as e:
                print(f"  Warning: could not load saved annotations for {stem}: {e}")
        st = applied_state.get(stem)
        if st and st.get("negadoctor"):
            try:
                ann = _annotation_from_applied(
                    st["negadoctor"], st.get("crop"),
                    (orient.get(stem) or {}).get("auto", ori.NONE))
                ann["stem"] = stem
                with open(dest, "w") as f:
                    json.dump(ann, f, indent=2)
                n_xmp += 1
            except Exception as e:
                print(f"  Warning: could not reconstruct annotations for {stem}: {e}")
    if n_durable or n_xmp or n_stale:
        print(f"Continuous edit: seeded {n_durable} frame(s) from saved "
              f"annotations, {n_xmp} from the applied XMP; ignored {n_stale} "
              f"saved edit(s) no longer matching darktable (e.g. after Remove)")
    return n_durable, n_xmp


def _durable_matches_flip(data, state):
    """(usable, keep_orientation) of a durable sidecar vs the frame's current
    orientation state: unusable when its recorded BASE differs (its rects are
    in another frame); its orientation marking is dropped when darktable's
    `now` changed since (a turn made in darktable wins). A sidecar without the
    stamp, or a frame without a state, is taken as it is."""
    rec = data.get(DURABLE_FLIP_KEY)
    if not isinstance(rec, dict) or not state or state.get("base") is None:
        return True, True
    if rec.get("base") != state["base"]:
        return False, False
    return True, rec.get("now") == state.get("now")


def _close_applied_flips(session_dir):
    """{stem: flip code} the Lua apply step is about to write (the `flip=`
    fields of applied_results.txt, only when the close dialog chose apply)."""
    choices = Path(session_dir) / "close_choices.txt"
    try:
        if "apply=1" not in choices.read_text(encoding="utf-8").split():
            return {}
        lines = (Path(session_dir) / "applied_results.txt").read_text(
            encoding="utf-8").splitlines()
    except OSError:
        return {}
    out = {}
    for line in lines:
        parts = line.strip().split("|")
        if len(parts) < 2 or parts[0] != "OK":
            continue
        kv = dict(p.split("=", 1) for p in parts[2:] if "=" in p)
        try:
            out[parts[1]] = int(kv["flip"])
        except (KeyError, ValueError):
            continue
    return out


def _close_applied_params(session_dir):
    """{stem: params hex} the Lua apply step is about to write into the XMPs —
    the UI's applied_results.txt, but only when the close dialog chose apply.
    Mirrors the Lua parse_applied_results acceptance (152-char hex)."""
    choices = Path(session_dir) / "close_choices.txt"
    try:
        if "apply=1" not in choices.read_text(encoding="utf-8").split():
            return {}
        lines = (Path(session_dir) / "applied_results.txt").read_text(
            encoding="utf-8").splitlines()
    except OSError:
        return {}
    out = {}
    for line in lines:
        parts = line.strip().split("|")
        if len(parts) >= 3 and parts[0] == "OK" and parts[2].startswith("params="):
            hx = parts[2][len("params="):]
            if len(hx) == 152:
                out[parts[1]] = hx.lower()
    return out


def persist_durable_annotations(stem_to_src, session_dir, applied_state=None,
                                orient=None):
    """Copy the debug UI's {stem}_annotations.json from session_dir back to the
    durable sidecar next to each source raw, so the NEXT annotate-apply run
    starts from these corrections. Each copy is stamped with the negadoctor
    state its XMP will carry once Lua finishes (the applied params when the
    user chose apply, else the state at session start), and with its flip
    state (DURABLE_FLIP_KEY: the base, and the `now` the apply leaves), so the
    next seed can tell whether darktable still reflects this edit."""
    applied_state = applied_state or {}
    if orient is None:
        orient = _orientation_states(session_dir, stem_to_src)
    will_apply = _close_applied_params(session_dir)
    will_flip = _close_applied_flips(session_dir)
    saved = 0
    for stem, src in stem_to_src.items():
        produced = Path(session_dir) / f"{stem}_annotations.json"
        if not produced.exists():
            continue
        try:
            with open(produced, "r", encoding="utf-8") as f:
                data = json.load(f)
            data[DURABLE_XMP_STATE_KEY] = will_apply.get(
                stem, _xmp_nega_hex(applied_state, stem))
            st = orient.get(stem)
            if st and st.get("base") is not None:
                data[DURABLE_FLIP_KEY] = {"base": st["base"],
                                          "now": will_flip.get(stem, st["now"])}
            with open(_durable_ann_path(src, stem), "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            saved += 1
        except (OSError, ValueError) as e:
            print(f"  Warning: could not save annotations for {stem}: {e}")
    if saved:
        print(f"Continuous edit: saved annotations for {saved} frame(s)")
    return saved


def read_exif_fallback(jpeg_path):
    """Read shutter/aperture/ISO from the JPEG itself (darktable exports keep
    EXIF). Used when exif_params.txt is absent (tests, manual runs)."""
    try:
        from PIL import Image
        with Image.open(jpeg_path) as im:
            exif = im.getexif()
            sub = exif.get_ifd(0x8769) if exif else {}
        def fval(tag):
            v = sub.get(tag)
            if v is None:
                return None
            try:
                return float(v)
            except (TypeError, ValueError):
                return None
        return {
            "exposure_s": fval(33434),   # ExposureTime
            "aperture": fval(33437),     # FNumber
            "iso": fval(34855),          # ISOSpeedRatings
        }
    except Exception:
        return {"exposure_s": None, "aperture": None, "iso": None}


# ---------------------------------------------------------------------------
# Lens-module params blob (gz04 + zlib, modversion 10)
# ---------------------------------------------------------------------------

def _dt_gz_encode(raw_bytes):
    """darktable's compressed-params encoding: 'gz' + 2-digit ratio + b64."""
    import zlib, base64
    compressed = zlib.compress(raw_bytes)
    ratio = min(len(raw_bytes) // max(len(compressed), 1) + 1, 99)
    return f"gz{ratio:02d}" + base64.b64encode(compressed).decode("ascii")


def _dt_gz_decode(blob):
    import zlib, base64
    return zlib.decompress(base64.b64decode(blob[4:]))


def _lens_params_raw(vig):
    """Lens-module params bytes for the roll: template patched with the fitted
    manual vignette and the lensfun VIGNETTING flag cleared (the manual
    correction fitted to our TOTAL estimate is the sole vignette handler)."""
    import struct as _struct
    raw = bytearray(bytes.fromhex(LENS_TEMPLATE_HEX))
    flags = _struct.unpack_from("<i", raw, LENS_MODFLAGS_OFFSET)[0]
    _struct.pack_into("<i", raw, LENS_MODFLAGS_OFFSET,
                      flags & ~LENS_MODFLAG_VIGNETTING)
    _struct.pack_into("<3f", raw, LENS_V_OFFSET,
                      float(vig["strength"]), float(vig["radius"]),
                      float(vig["steepness"]))
    return bytes(raw)


def encode_lens_params(vig):
    """_lens_params_raw as a darktable gz blob (still carries the TEMPLATE's
    camera/lens — the fallback Lua applies only when it can't patch per image)."""
    return _dt_gz_encode(_lens_params_raw(vig))


def lens_params_hex(vig):
    """_lens_params_raw as PLAIN hex (darktable reads plain-hex params too). The
    Lua apply step patches each image's own EXIF camera/lens/focal/aperture/
    focus distance/crop into it — Lua can't inflate a gz blob."""
    return _lens_params_raw(vig).hex()


def decode_lens_vignette(blob):
    """(strength, radius, steepness) from a lens-module params blob."""
    import struct as _struct
    raw = _dt_gz_decode(blob)
    return _struct.unpack_from("<3f", raw, LENS_V_OFFSET)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def detect_dark_border(lin, cfg=DEFAULT_TUNING):
    """Detect film-holder remains: near-black margins at the frame edges.

    lin: (H,W,3) linear RGB. Returns (left, top, right, bottom) margins in px
    (already padded), each capped at BORDER_MAX_FRAC of the dimension.
    """
    luma = lin.mean(axis=2)
    h, w = luma.shape
    border_pad = max(1, int(round(w * cfg.BORDER_PAD_FRAC)))
    col_mean = luma.mean(axis=0)
    row_mean = luma.mean(axis=1)

    def scan(profile, limit):
        n = 0
        for v in profile[:limit]:
            if v >= cfg.BORDER_DARK_THR:
                break
            n += 1
        return min(n + border_pad, limit) if n > 0 else 0

    max_w = int(w * cfg.BORDER_MAX_FRAC)
    max_h = int(h * cfg.BORDER_MAX_FRAC)
    return (
        scan(col_mean, max_w),
        scan(row_mean, max_h),
        scan(col_mean[::-1], max_w),
        scan(row_mean[::-1], max_h),
    )


def crop_model_for(cfg, bw):
    """(model, why) — the NN crop model that crops a roll: CROP_NN_MODEL, or for a
    B&W roll CROP_NN_MODEL_BW (else CROP_NN_MODEL), and on B&W only a MONO one
    (crop_nn: it reads frames in grey; a colour model reads a grey base as rebate
    everywhere). model None = no model applies, and `why` says so: the roll then
    has no crop (the analytical crop was removed 2026-12-04). A named model that
    can't load RAISES (main() stops on it first)."""
    name = (cfg.CROP_NN_MODEL_BW or cfg.CROP_NN_MODEL) if bw else cfg.CROP_NN_MODEL
    if not name:
        return None, ("the preset's crop stage names no crop model "
                      "(CROP_NN_MODEL" + ("_BW, a mono model for B&W rolls)" if bw
                                          else ")"))
    import crop_nn
    model = crop_nn.get_model(name)
    if bw and not model.mono:
        return None, (f"B&W roll: the preset's crop model {name!r} is a colour "
                      f"model — B&W rolls need a MONO one (CROP_NN_MODEL_BW)")
    return model, None


def content_crop(lin, dmin, cfg=DEFAULT_TUNING, bw=False):
    """ONE frame's content crop, as a roll of one (process_roll crops the whole
    roll at once, with the roll guards — crop_nn.decide_roll). Returns (border,
    extra): border = (left, top, right, bottom) px; extra = {"crop_nn": info} for
    the session files (the model's margins / per-edge spread / sources). Raises
    ValueError when no crop model applies (crop_model_for)."""
    model, why = crop_model_for(cfg, bw)
    if model is None:
        raise ValueError(why)
    border, info = model.predict(lin, dmin)
    return tuple(int(v) for v in border), {"crop_nn": info}


# ---------------------------------------------------------------------------
# Film base (the NN film base picks it: film_base_nn / _nn_film_base below)
# ---------------------------------------------------------------------------

def dmin_for_frame(winner_rgb, winner_factor, frame_factor):
    """Transfer the global film base to a frame with a different DSLR
    exposure: linear sensor response scales values by the factor ratio."""
    scale = frame_factor / winner_factor
    return [nm.clamp(c * scale, nm.DMIN_RANGE) for c in winner_rgb]


def _normalize_wb(wb, kind):
    """Restore the darktable picker normalization: max(wb_low)=1 / min(wb_high)=1."""
    m = max(wb) if kind == "shadows" else min(wb)
    return [nm.clamp(v / max(m, nm.THR), nm.WB_RANGE) for v in wb]


# ---------------------------------------------------------------------------
# Roll processing
# ---------------------------------------------------------------------------

def _vig_decode_frame(path, exif_by_stem, cfg=DEFAULT_TUNING):
    """The trial-INVARIANT half of a vignette frame: decode the TIFF and derive
    the full-res exposure-normalised luma, the clip mask, and the holder border.
    None of these depend on any VIG_* constant, so a caller can compute this ONCE
    (vignette_frame_cache) and re-fold the envelope for many trials without
    touching disk. Returns a cache dict or None."""
    try:
        enc_f, lin = load_frame(path)
    except Exception:
        return None
    h, w = lin.shape[:2]
    stem = Path(path).stem
    exif = exif_by_stem.get(stem) or read_exif_fallback(path)
    factor, _missing = nm.exposure_factor(
        exif.get("exposure_s"), exif.get("iso"), exif.get("aperture"))
    l, t, r, b = detect_dark_border(lin, cfg)
    luma = lin.mean(axis=2) / max(factor, 1e-12)
    # 8/16-bit inputs: pre-flag clipped pixels (float exports have enc_f.max()==0)
    clip = (enc_f >= CLIP_SRGB_THR).any(axis=2) if enc_f.max() > 0 else None
    return {"shape": (h, w), "luma": luma, "clip": clip, "border": (l, t, r, b)}


def _vig_frame_envelope(c, cfg=DEFAULT_TUNING):
    """The trial-VARIANT half: from a decoded-frame cache, apply the inset +
    downsample (the VIG_INSET_FRAC / VIG_DOWNSAMPLE_FRAC constants, read at call
    time) and return ((h, w), downsampled valid-luma map). Bit-identical to the
    old inline _vig_frame."""
    if c is None:
        return None
    h, w = c["shape"]
    valid = np.zeros((h, w), dtype=bool)
    vig_inset = max(1, int(round(w * cfg.VIG_INSET_FRAC)))
    vig_ds = max(1, int(round(w * cfg.VIG_DOWNSAMPLE_FRAC)))
    l, t, r, b = c["border"]
    y0, y1 = t + vig_inset, h - b - vig_inset
    x0, x1 = l + vig_inset, w - r - vig_inset
    if y1 <= y0 or x1 <= x0:
        return None
    valid[y0:y1, x0:x1] = True
    if c["clip"] is not None:   # exclude clipped pixels (8/16-bit inputs)
        valid &= ~c["clip"]
    lum = np.where(valid, c["luma"], -np.inf)
    return (h, w), lum[::vig_ds, ::vig_ds]


def vignette_frame_cache(image_paths, exif_by_stem, cfg=DEFAULT_TUNING,
                         on_done=None):
    """Decode each frame's trial-invariant buffers (full-res luma, clip mask,
    border) ONCE so vignette_envelope can be re-folded cheaply per trial without
    re-reading the TIFFs — the calibration runner's vignette FULL path uses this
    to avoid re-decoding every frame on every optimizer evaluation. Heavy (decode
    + border + luma) and memory-hungry (a float64 luma + bool clip per frame, in
    RAM); frame-parallel. Returns a list aligned with image_paths (None per
    undecodable frame). (cfg only feeds detect_dark_border's BORDER_* here.)
    on_done(): fired per decoded frame, for progress reporting."""
    paths = list(image_paths)
    return _map_frames(lambda p: _vig_decode_frame(p, exif_by_stem, cfg), paths,
                       _proc_workers(len(paths)), on_done=on_done)


def _vig_near_shape(a, b, tol=VIG_SHAPE_TOL):
    """Two (h, w) frame sizes within `tol` of b per dimension (VIG_SHAPE_TOL)."""
    return abs(a[0] - b[0]) <= tol * b[0] and abs(a[1] - b[1]) <= tol * b[1]


def _resample_nearest(a, shape):
    """`a` resampled onto `shape` by nearest neighbour in normalized coordinates
    (keeps the -inf "no data" marks of a vignette map as they are)."""
    h2, w2 = shape
    h1, w1 = a.shape
    ri = np.minimum(((np.arange(h2) + 0.5) * h1 / h2).astype(int), h1 - 1)
    ci = np.minimum(((np.arange(w2) + 0.5) * w1 / w2).astype(int), w1 - 1)
    return a[np.ix_(ri, ci)]


def vignette_envelope(image_paths, exif_by_stem, frame_cache=None,
                      cfg=DEFAULT_TUNING, on_done=None):
    """The roll-wide radial vignette ENVELOPE — the heavy TIFF accumulation part
    of the estimate, split out so callers can capture it ONCE and then re-fit
    cheaply (the calibration runner does this for the VIG profile-fit constants).
    Returns {"r": [bin radii], "e": [envelope per bin], "used": n} on success, or
    {"r": None, "e": None, "used": n, "reason": str} when there's too little data.
    Affected by the VIG_* accumulation constants (downsample/inset/bins/percentile/
    min-samples). Pools the frames of (near) the roll's most common size
    (VIG_SHAPE_TOL); a camera roll has one size, so its frames fold as they are.

    Pass `frame_cache` (from vignette_frame_cache) to skip the TIFF decode and
    re-fold from the cached per-frame buffers — same result, no disk I/O. When
    omitted, the frames are decoded here (frame-parallel)."""
    # The np.maximum envelope fold is serial but cheap and stays in input order
    # (first frame sets the shape). The heavy decode is either supplied via
    # frame_cache or done here in parallel.
    if frame_cache is None:
        frame_cache = vignette_frame_cache(image_paths, exif_by_stem, cfg,
                                           on_done=on_done)
    # Re-fold each cached frame to its downsampled valid-luma map in parallel
    # (independent per frame; order preserved so the serial np.maximum fold below
    # is unchanged). This is the per-trial work in the runner's vignette FULL path.
    per_frame = _map_frames(lambda c: _vig_frame_envelope(c, cfg),
                            list(frame_cache), _proc_workers(len(frame_cache)))
    items = [it for it in per_frame if it is not None]
    # the roll's size = the one most frames are near (ties: the earliest);
    # a near-size frame is resampled onto its grid, any other size left out
    # (e.g. a scanner's portrait frames). One size = every frame as it is.
    shapes = [s for s, _ds in items]
    shape = (max(dict.fromkeys(shapes),
                 key=lambda s: sum(_vig_near_shape(t, s) for t in shapes))
             if shapes else None)
    grid = next((ds.shape for s, ds in items if s == shape), None)
    acc = None
    used = 0
    for (h, w), ds in items:
        if (h, w) != shape:
            if not _vig_near_shape((h, w), shape):
                continue
            ds = _resample_nearest(ds, grid)
        acc = ds if acc is None else np.maximum(acc, ds)
        used += 1
    if acc is None or used < 2:
        return {"r": None, "e": None, "used": used, "reason": "too few frames"}

    h, w = shape
    hh, ww = acc.shape
    # same downsample stride used to build acc above (shape is shared across
    # all accumulated frames, so this matches the per-frame vig_ds)
    vig_ds = max(1, int(round(w * cfg.VIG_DOWNSAMPLE_FRAC)))
    yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float64) * vig_ds
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    rad = np.hypot(xx - cx, yy - cy) / np.hypot(cx, cy)
    finite = np.isfinite(acc)

    r_centers, envs = [], []
    for k in range(cfg.VIG_BINS):
        sel = finite & (rad >= k / cfg.VIG_BINS) & (rad < (k + 1) / cfg.VIG_BINS)
        if sel.sum() < cfg.VIG_MIN_BIN_SAMPLES:
            continue
        env = float(np.percentile(acc[sel], cfg.VIG_PROFILE_PCT))
        if env <= 0:
            continue
        r_centers.append((k + 0.5) / cfg.VIG_BINS)
        envs.append(env)
    if len(r_centers) < 6:
        return {"r": None, "e": None, "used": used,
                "reason": "too few radial bins"}

    return {"r": r_centers, "e": envs, "used": used, "reason": None}


def estimate_vignette(image_paths, exif_by_stem, frame_cache=None,
                      cfg=DEFAULT_TUNING, on_done=None):
    """Roll-wide vignette estimate (see the VIG_* constants block): capture the
    radial envelope from the TIFFs, then fit it.

    Pass `frame_cache` (from vignette_frame_cache) to re-use already-decoded
    frame buffers instead of re-reading the TIFFs. `cfg` injects the fittable
    VIG_* / BORDER_* constants (DEFAULT_TUNING = the module globals).

    Returns (params dict {strength, radius, steepness} or None,
             info dict {residual, corner_falloff, bins, frames})."""
    env = vignette_envelope(image_paths, exif_by_stem, frame_cache=frame_cache,
                            cfg=cfg, on_done=on_done)
    if env["r"] is None:
        return None, {"frames": env["used"], "reason": env["reason"]}
    return fit_vignette_profile(env["r"], env["e"], env["used"], cfg)


def camera_scan(image_paths, exif_by_stem):
    """True when some frame's EXIF carries a shutter time: the roll was shot by a
    camera (the DSLR rig DEFAULT_VIGNETTE belongs to). A film scanner's TIFFs have
    none (roll 2208-1, PrimeFilm XEs: exposure 0, no lens)."""
    for p in image_paths:
        exif = exif_by_stem.get(Path(p).stem) or read_exif_fallback(p) or {}
        try:
            if float(exif.get("exposure_s") or 0.0) > 0.0:
                return True
        except (TypeError, ValueError):
            continue
    return False


def vignette_fallback(vig_info, camera):
    """The roll's vignette when estimate_vignette found none (failed, or
    negligible) -> (params or None, info, log line). A camera scan gets the rig's
    DEFAULT_VIGNETTE (its lens + holder always vignette: a missing fit means
    unreadable data, not no falloff). Anything else gets NO correction: the rig's
    falloff is not that device's, and a film scanner's envelope is flat (roll
    2208-1: within 1% out to r=0.86, fit 'negligible') — the default darkened its
    pictures' corners ~30% and made the NN crop trim 11 of 38 frames 5–13%."""
    reason = (vig_info or {}).get("reason", "?")
    if camera:
        vig = dict(DEFAULT_VIGNETTE)
        return vig, dict(vig_info or {}, default=True, fit_reason=reason), (
            f"Vignette: fit failed ({reason}); applying default "
            f"strength={vig['strength']:.3f} radius={vig['radius']:.3f} "
            f"steepness={vig['steepness']:.3f}")
    return None, dict(vig_info or {}, default=False, fit_reason=reason,
                      no_camera=True), (
        f"Vignette: {reason}; no correction — no shutter time in the EXIF (not "
        "a camera scan, e.g. a film scanner), so the camera rig's default "
        "vignette does not apply")


def fit_vignette_profile(r_centers, envs, used=None, cfg=DEFAULT_TUNING):
    """Turn a radial envelope profile into lens-module vignette params.

    Pure (no image data) so it is unit-testable on captured roll profiles:
    `r_centers` are bin-centre radii in [0,1], `envs` the per-bin envelope
    brightness. Returns (params dict or None, info dict) exactly as
    estimate_vignette does. Split out 2026-06-13 so the central-dip
    regression (roll 2511-12-1) can be tested without the 1.2GB TIFFs."""
    # reference = envelope of the CENTER bins (the global max pixel is an
    # outlier and would shift the whole curve)
    center_envs = [e for r, e in zip(r_centers, envs)
                   if r < cfg.VIG_PEAK_CENTER_FRAC]
    env_ref = max(center_envs) if center_envs else envs[0]
    targets_all = [max(env_ref / e, 1.0) for e in envs]

    # the true correction profile is monotone non-decreasing in r; a falling
    # tail means the base ceiling broke there (corner bright leak surviving
    # the inset) — cut it and let the model extrapolate the corner. The cut
    # applies only OUTWARD from the envelope peak: the brightest ring is not
    # always the dead centre (a slightly dimmed/noisy core, as on some rolls,
    # makes the innermost bins read target>1 falling to 1 at the peak), and
    # those leading bins are the flat centre plateau — not a corner leak. So
    # keep everything up to the peak and run the monotone/tail cut from it.
    peak_i = int(np.argmin(targets_all))   # min target == max envelope (peak)
    r_keep = list(r_centers[:peak_i + 1])
    t_keep = list(targets_all[:peak_i + 1])
    cm = targets_all[peak_i]
    for r, t in zip(r_centers[peak_i + 1:], targets_all[peak_i + 1:]):
        if t < cm * cfg.VIG_TAIL_CUT_REL:
            break
        # a sudden JUMP is holder/shadow intruding into the outer ring, not
        # lens falloff (which is smooth) — cut it too, or it drags the fit to
        # its range limits and over-brightens every edge
        if t > t_keep[-1] * cfg.VIG_TAIL_JUMP_MAX:
            break
        cm = max(cm, t)
        r_keep.append(r)
        t_keep.append(t)
    r_centers, targets = r_keep, t_keep
    if len(r_centers) < 6:
        return None, {"frames": used, "reason": "profile not vignette-like"}

    params, resid = nm.fit_vignette(r_centers, targets)
    corner_mult = float(nm.vignette_spline(1.0, **params))
    info = {"frames": used, "bins": len(r_centers),
            "residual": round(resid, 4),
            "corner_falloff": round(1.0 - 1.0 / corner_mult, 4),
            "profile": [[round(r, 3), round(t, 4)]
                        for r, t in zip(r_centers, targets)]}
    if params["strength"] < cfg.VIG_MIN_STRENGTH:
        return None, dict(info, reason="vignette negligible")
    return params, info


_VIG_FIELD_CACHE = {}
_VIG_FIELD_LOCK = threading.Lock()


def _vignette_field_cached(h, w, vig):
    key = (h, w, vig["strength"], vig["radius"], vig["steepness"])
    # locked so the frame-parallel stages compute the (identical) field once
    # instead of every worker racing to build the same big array
    with _VIG_FIELD_LOCK:
        field = _VIG_FIELD_CACHE.get(key)
        if field is None:
            field = nm.vignette_field(h, w, vig).astype(np.float32)
            _VIG_FIELD_CACHE[key] = field
    return field


# ---------------------------------------------------------------------------
# Export color management
# ---------------------------------------------------------------------------
# The Lua export's `icctype=LIN_REC2020` override can SILENTLY FAIL, leaving
# darktable to embed an sRGB profile (sRGB primaries, D50 white, gamma TRC).
# negadoctor (default_colorspace == IOP_CS_RGB) consumes the WORKING profile
# (linear Rec2020 D65) BEFORE colorout, so analysing the sRGB export as-if-linear
# is wrong on ALL THREE axes — primaries, white point AND tone (the gamma lifts
# the shadows, which fabricated the tiny D_max and the over-bright exposure that
# blew the inversion out in darktable). We read the TIFF's EMBEDDED ICC and
# convert every pixel into linear Rec2020 D65 = negadoctor's actual input. A
# genuine linear-Rec2020 export round-trips to ~identity, so this stays correct
# once the export override is fixed too. (Verified: the reference roll's film
# base decodes to darktable's own picker value within ~2%.)

# Rec2020 (D65) <-> XYZ
_M_REC2020_TO_XYZ = np.array([[0.6369580, 0.1446169, 0.1688810],
                              [0.2627002, 0.6779981, 0.0593017],
                              [0.0000000, 0.0280727, 1.0609851]], dtype=np.float64)
_M_XYZ_TO_REC2020 = np.linalg.inv(_M_REC2020_TO_XYZ)


def _read_icc_from_tiff(path):
    """Embedded ICC profile bytes (TIFF tag 34675), or None — no extra deps."""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return None
    bo = "<" if data[:2] == b"II" else ">" if data[:2] == b"MM" else None
    if bo is None:
        return None
    try:
        ifd = struct.unpack(bo + "I", data[4:8])[0]
        while ifd:
            n = struct.unpack(bo + "H", data[ifd:ifd + 2])[0]
            for i in range(n):
                e = ifd + 2 + i * 12
                tag, _typ, cnt = struct.unpack(bo + "HHI", data[e:e + 8])
                if tag == 34675:
                    off = (e + 8 if cnt <= 4
                           else struct.unpack(bo + "I", data[e + 8:e + 12])[0])
                    return data[off:off + cnt]
            ifd = struct.unpack(bo + "I",
                                data[ifd + 2 + n * 12:ifd + 2 + n * 12 + 4])[0]
    except (struct.error, IndexError):
        return None
    return None


def _icc_tag_table(icc):
    n = struct.unpack(">I", icc[128:132])[0]
    tags = {}
    for i in range(n):
        o = 132 + i * 12
        sig = icc[o:o + 4].decode("ascii", "ignore")
        a, sz = struct.unpack(">II", icc[o + 4:o + 12])
        tags[sig] = icc[a:a + sz]
    return tags


def _icc_xyz(d):
    return np.array([v / 65536.0 for v in struct.unpack(">3i", d[8:20])],
                    dtype=np.float64)


def _icc_mat3(d):
    return np.array([v / 65536.0 for v in struct.unpack(">9i", d[8:44])],
                    dtype=np.float64).reshape(3, 3)


def _icc_trc_is_linear(d):
    """True when a TRC tag encodes the identity (linear) response."""
    typ = d[:4]
    if typ == b"curv":
        cnt = struct.unpack(">I", d[8:12])[0]
        if cnt == 0:
            return True
        if cnt == 1:
            return abs(struct.unpack(">H", d[12:14])[0] / 256.0 - 1.0) < 1e-3
        pts = np.frombuffer(d[12:12 + 2 * cnt], dtype=">u2").astype(np.float64)
        return float(np.abs(pts - np.linspace(0, 65535, cnt)).max()) < 64.0
    if typ == b"para":
        return (struct.unpack(">H", d[8:10])[0] == 0
                and abs(struct.unpack(">i", d[12:16])[0] / 65536.0 - 1.0) < 1e-3)
    return False


def _srgb_eotf(x):
    a = np.abs(x)
    return np.sign(x) * np.where(a <= 0.04045, a / 12.92,
                                 ((a + 0.055) / 1.055) ** 2.4)


def lin_rec2020_from_export(rgb, icc):
    """Encoded export RGB -> linear Rec2020 D65 via the embedded matrix ICC.
    Non-linear TRC -> sRGB EOTF decode (the broken-export case); the
    device->XYZ(D50) matrix and chromatic-adaptation tag (chad, D65->D50) un-adapt
    to D65, then map into Rec2020. Best effort: returns the input unchanged (i.e.
    treated as already-linear-Rec2020) on any parse failure."""
    try:
        t = _icc_tag_table(icc)
        lin = rgb if _icc_trc_is_linear(t["rTRC"]) else _srgb_eotf(rgb)
        m_dev = np.column_stack([_icc_xyz(t["rXYZ"]), _icc_xyz(t["gXYZ"]),
                                 _icc_xyz(t["bXYZ"])])              # dev->XYZ(D50)
        chad = _icc_mat3(t["chad"]) if "chad" in t else np.eye(3)   # D65->D50
        flat = lin.reshape(-1, 3).astype(np.float64)
        xyz_d65 = (flat @ m_dev.T) @ np.linalg.inv(chad).T
        return (xyz_d65 @ _M_XYZ_TO_REC2020.T).reshape(rgb.shape).astype(np.float32)
    except Exception as e:   # pragma: no cover - defensive
        print(f"WARNING: could not color-manage export via embedded ICC ({e}); "
              f"treating it as linear Rec2020")
        return rgb.astype(np.float32)


def load_frame(path, vignette=None, banding=None):
    """Load an export -> (enc_f float32 RGB [0,1], lin float32 linear Rec2020).

    vignette: roll-wide correction params; when given, lin is multiplied by
    the darktable manual-vignette correction field (corners brightened) so
    ALL downstream analysis sees vignette-corrected data. enc_f (clipping
    detection on stored values) stays uncorrected.

    banding: the frame's scanner bands (a session's / frame's "banding" list,
    banding.analyse_roll + "export_mirrored"); when given, lin is multiplied
    by their correction too — what darktable's exposure instance of ours does
    before negadoctor (banding.apply_lin).

    enc_f holds the stored-encoding values (for clipping detection):
      - .tif/.tiff: the Lua export. We color-manage it to linear Rec2020 D65
        (= negadoctor's IOP_CS_RGB working space) via the EMBEDDED ICC profile —
        the icctype override can fail and leave an sRGB profile, which must be
        decoded, not treated as linear. See lin_rec2020_from_export.
      - 8-bit sRGB JPEG/PNG: linearize + sRGB->Rec2020 matrix (fallback;
        film-base R is typically gamut-clipped there)
    """
    def finish(enc_f, lin):
        if vignette and vignette.get("strength", 0.0) > 0.0:
            field = _vignette_field_cached(lin.shape[0], lin.shape[1], vignette)
            lin = lin * field[:, :, None]
        if banding:
            lin = _banding.apply_lin(lin, banding)
        return enc_f, lin

    ext = Path(path).suffix.lower()
    if ext in (".tif", ".tiff"):
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise RuntimeError(f"cannot read image: {path}")
        if raw.ndim == 3 and raw.shape[2] >= 3:
            raw = raw[:, :, :3]
        rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        icc = _read_icc_from_tiff(path)   # cv2 strips metadata; read it raw
        if rgb.dtype in (np.float32, np.float64):
            # 32-bit float TIFF (the Lua export). Color-manage via the embedded
            # profile to negadoctor's working space; nothing clips so clip
            # detection is disabled (enc_f = zeros).
            enc = rgb.astype(np.float32)
            lin = (lin_rec2020_from_export(enc, icc) if icc is not None else enc)
            lin = np.maximum(lin, 0.0)
            return finish(np.zeros_like(lin), lin)
        # 16-bit integer TIFF clamps the pipeline at 1.0 — keep clip detection on
        # the stored (encoded) values; color-manage the analysis copy.
        scale = 65535.0 if rgb.dtype == np.uint16 else 255.0
        enc = rgb.astype(np.float32) / scale
        lin = (lin_rec2020_from_export(enc, icc) if icc is not None else enc.copy())
        return finish(enc, np.maximum(lin, 0.0))
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"cannot read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    enc_f = rgb.astype(np.float32) / 255.0
    lin = nm.linearize_export(rgb).astype(np.float32)
    return finish(enc_f, lin)


def process_roll_prefix(image_paths, exif_by_stem, progress=None,
                        cfg=DEFAULT_TUNING, _prog=None, bw_mode="auto"):
    """The trial-INVARIANT prefix of process_roll: stage 0 (roll-wide vignette)
    + stage A (per-frame exif, dims, decoded buffers, the brightest pixels) + the
    film type + the GLOBAL film base (the NN film base, FILM_BASE_NN_MODEL). None
    of it depends on the wb / picker / patch / print constants, so a calibration
    fitting ONLY those can compute this ONCE and feed it back via
    `process_roll(prep=...)` instead of recomputing it (and reprinting the
    vignette / global-base lines) on every trial. It DOES depend on the vignette
    (`VIG_*` / `BORDER_*`) constants and the film-base model, so a fit that
    touches those must rebuild it per trial.

    bw_mode ("auto"/"on"/"off", see the BW_MODES block): "auto" detects the film
    type from the frames' bright pixels (film_base_nn.film_type: orange on
    colour film, grey on B&W; colour when it can't tell); "on" / "off" force it.
    The resolved decision is returned as `bw`.

    Returns a dict consumed by process_roll; `winner_stem` is None when there is
    no film base (no model, or the model failed: `base_nn["error"]`)."""
    n = len(image_paths)
    paths = list(image_paths)
    workers = _proc_workers(n)
    prog = _prog if _prog is not None else _Progress(progress, _PROG_W_PREFIX * n)
    if bw_mode not in BW_MODES:
        bw_mode = "auto"
    bw_active = (bw_mode == "on")
    # a camera scan (some frame's EXIF has a shutter time) vs anything else (a
    # film scanner): decides the vignette fallback and whether scanner banding
    # is looked for
    camera = camera_scan(image_paths, exif_by_stem)

    # ---- Stage 0: roll-wide vignette estimation (uncorrected frames) ----
    # ticks per decoded frame (weighted) so the bar doesn't sit then jump
    vig, vig_info = estimate_vignette(image_paths, exif_by_stem, cfg=cfg,
                                      on_done=lambda: prog.tick(_PROG_W_VIG))
    if vig:
        print(f"Vignette estimate: strength={vig['strength']:.3f} "
              f"radius={vig['radius']:.3f} steepness={vig['steepness']:.3f} "
              f"(corner falloff {vig_info['corner_falloff']:.1%}, "
              f"fit residual {vig_info['residual']}) — darktable lens module "
              f"manual vignette values")
    else:
        # No usable fit: a camera scan falls back to the rig's default
        # correction rather than leaving the corners uncorrected (over-bright in
        # the inversion); anything else (a film scanner) gets none.
        vig, vig_info, line = vignette_fallback(vig_info, camera)
        print(line)

    # the preset's film_base stage names the NN model (specs/10) that picks the
    # roll's base colour from every frame's pixels — colour or black & white. The
    # same per-frame pixels decide the film type in "auto" mode
    # (film_base_nn.film_type), so they are taken whenever either needs them.
    # Without a model there is no film base (the roll fails in process_roll
    # unless the user set one — the analytical search was removed 2026-12-04).
    nn_base_wanted = bool(cfg.FILM_BASE_NN_MODEL)
    want_pixels = nn_base_wanted or bw_mode == "auto"
    if want_pixels:
        import film_base_nn as _fbn

    # ---- Stage A: per-frame decode + the NN film base's input (frame-parallel) ----
    def stage_a(path):
        stem = Path(path).stem
        fr = {"stem": stem, "path": str(path), "error": None, "vignette": vig}
        t0 = time.perf_counter()
        try:
            enc_f, lin = _get_loaded(fr)
            h, w = lin.shape[:2]
            fr["width"], fr["height"] = int(w), int(h)
            # float TIFFs disable clip detection (enc_f all zeros); a 16-bit
            # TIFF here means the Lua bpp=32 change isn't active and the
            # pipeline was clamped at 1.0 (clips the film base's R channel)
            fr["source_16bit_tiff"] = (Path(path).suffix.lower() in (".tif", ".tiff")
                                       and bool(enc_f.max() > 0))
            exif = exif_by_stem.get(stem) or read_exif_fallback(path)
            factor, missing = nm.exposure_factor(
                exif.get("exposure_s"), exif.get("iso"), exif.get("aperture"))
            fr["exif"] = {
                "exposure_s": exif.get("exposure_s"),
                "aperture": exif.get("aperture"),
                "iso": exif.get("iso"),
                "exposure_factor": factor,
                "missing_exif": missing,
                # rig provenance (which lens shot the roll); None on old exports
                "camera": exif.get("camera"),
                "lens": exif.get("lens"),
                "focal_mm": exif.get("focal_mm"),
            }
            fr["exposure_factor"] = factor
            if want_pixels:
                # the NN film base's + the film-type detection's input (specs/10):
                # this frame's brightest pixels at a canonical resolution,
                # exposure-normalized — on the FULL UNCROPPED frame: the base is
                # typically the unexposed rebate / the divider strip between two
                # frames, OUTSIDE the content crop (stage B1)
                fr["_fbn"] = _fbn.frame_pixels(lin, factor)
            if not camera:
                # a film scanner's fixed stripes: this export's candidates
                # (the roll decides after stage A — scanner_banding)
                fr["_band_profile"] = _banding.frame_profile(lin)
            # picker percentiles need the frame's Dmin (content masking) and
            # are computed in stage B1 once the global base is known
        except Exception as e:
            fr["error"] = str(e)
        fr["time_a"] = time.perf_counter() - t0
        return fr

    frames = _map_frames(stage_a, paths, workers,
                         on_done=lambda: prog.tick(_PROG_W_A))
    # Scanner banding (specs/12): found on the exports, measured on the scanner
    # files, and corrected from here on (the crop and the inversion see the
    # negative darktable will invert: our exposure instance runs before
    # negadoctor). The film base above used the uncorrected pixels — the
    # stripes are ~0.5% of a frame.
    band_roll = scanner_banding(frames) if not camera else None

    # ---- Global film base ----
    good = [f for f in frames if not f["error"]]
    n16 = sum(1 for f in good if f.get("source_16bit_tiff"))
    if n16:
        print(f"WARNING: {n16} frame(s) are 16-bit TIFF - the pipeline was "
              f"clamped at 1.0 and the film base's R channel is clipped. "
              f"Reload auto_negadoctor.lua in darktable so exports use "
              f"32-bit float TIFF.")
    winner_stem = winner_rgb = winner_factor = winner_rect = None

    # AUTO film type: the roll's bright pixels are orange on colour film (its mask
    # tints everything) and grey on B&W (film_base_nn.film_type — no model
    # involved). When the detection cannot run (too few pixels) the roll counts
    # as colour. "on" / "off" force the type.
    cells, film_type = None, None
    if bw_mode == "auto" and good:
        fps = [f["_fbn"] for f in good if f.get("_fbn") is not None]
        try:
            cells = _fbn.roll_cells(fps)
            is_bw, film_type = _fbn.film_type(cells)
        except Exception as e:          # e.g. too few pixels: colour, below
            is_bw, film_type = None, {"error": str(e)}
        if is_bw is None:
            # too few pixels to tell: colour (the NN base reports its own failure
            # on so few pixels)
            is_bw = False
            film_type["fallback"] = "colour assumed"
        film_type["bw"] = bool(is_bw)
        print(f"Film type: {'black & white' if is_bw else 'colour'} ({film_type})")
        if is_bw:
            bw_active = True

    base_nn = None
    if nn_base_wanted:
        base_good, base_cells, ignored = good, cells, []
        if good and not bw_active:
            # A neutral reference frame on a COLOUR roll (a lightfield /
            # light-box shot through the empty scanner: no orange film mask)
            # cannot be the film base: drop it from the film-base prediction
            # and rebuild the cells over the film frames only (roll 2103-1).
            with_pix = [f for f in good if f.get("_fbn") is not None]
            skip = _fbn.non_film_frame_mask([f["_fbn"] for f in with_pix])
            if skip.any():
                ignored = [f["stem"] for f, s in zip(with_pix, skip) if s]
                print(f"Film base: ignoring {len(ignored)} non-film frame(s) "
                      f"without the colour film's orange mask: "
                      f"{', '.join(ignored)}")
                base_good = [f for f, s in zip(with_pix, skip) if not s]
                base_cells = None
        base_nn = _nn_film_base(cfg, base_good, bw_active, base_cells,
                                ignored=ignored)
        if "rgb_norm" in base_nn:
            winner_stem = base_nn["winner_stem"]
            winner_rgb = list(base_nn["winner_rgb"])
            winner_factor = base_nn["winner_factor"]
            winner_rect = base_nn.get("rect")
    for f in frames:
        f.pop("_fbn", None)
    if winner_stem is not None:
        how = f"NN model {base_nn['model']}" + (", B&W" if bw_active else "")
        print(f"Global film base ({how}): "
              f"{winner_stem} rect={winner_rect} "
              f"rgb={['%.4f' % v for v in winner_rgb]} factor={winner_factor:.5g}")
    return {"vig": vig, "vig_info": vig_info, "frames": frames,
            "winner_stem": winner_stem, "winner_rgb": winner_rgb,
            "winner_factor": winner_factor, "winner_rect": winner_rect,
            "bw": bw_active, "base_nn": base_nn, "film_type": film_type,
            "banding": band_roll}


# The scanner files' part of the banding analysis (reading every frame's source
# again, ~3 s a roll) depends only on the exports' candidates and the files, so
# a re-analysis of the same roll (a preset / film-base switch in the debug UI)
# reuses it. Keyed by every candidate + each source's path, size and mtime.
_BANDING_CACHE = {}
_BANDING_CACHE_LOCK = threading.Lock()
_BANDING_CACHE_MAX = 4


def _file_sig(path):
    try:
        st = os.stat(path)
        return (str(path), st.st_size, st.st_mtime_ns)
    except OSError:
        return (str(path), None, None)


def banding_signature(image_paths, exif_by_stem):
    """What the scanner-banding fix of these exports depends on besides the
    exports themselves — for a calibration dataset's cache key (its frames are
    decoded with the fix, as production's crop + inversion see them): "" on a
    camera scan (no banding analysis runs there, so those caches stay valid),
    else the fix's version (banding_pattern.VERSION) + each scanner file's
    path, size and mtime (source_paths.txt next to the exports)."""
    paths = [str(p) for p in image_paths]
    if not paths or camera_scan(paths, exif_by_stem or {}):
        return ""
    stem_to_src = {}
    for d in sorted({str(Path(p).parent) for p in paths}):
        stem_to_src.update(parse_source_paths(os.path.join(d, "source_paths.txt")))
    files = sorted((Path(p).stem, _file_sig(stem_to_src[Path(p).stem]))
                   for p in paths if Path(p).stem in stem_to_src)
    return f"banding v{_banding_pattern.VERSION}|{files!r}"


def scanner_banding(frames, workers=None):
    """A film scanner's fixed stripes on this roll (banding.py, specs/12):
    takes each frame's `_band_profile` (stage A), lets the roll decide where the
    bands are, measures each frame's band on its scanner file (source_paths.txt
    next to the exports) and, for the frames that need a correction, sets
    fr["banding"] (the band dicts + "export_mirrored": whether the export runs
    the band's normal the other way — its base orientation, orientation_state.txt,
    else where the export shows it) and corrects the cached decode. The frames
    with a main stripe also get the roll's FAINT column pattern
    (banding_pattern.py), as band[0]["pattern"]. Returns the roll's summary
    {"bands", "frames", "corrected", "healed", "skipped", "pattern"} (bands
    [] = none found), or None when no frame could be profiled."""
    good = [f for f in frames if not f["error"]]
    profiles = {f["stem"]: f.get("_band_profile") for f in good}
    for f in frames:
        f.pop("_band_profile", None)
    if not any(profiles.values()):
        return None
    dirs = sorted({str(Path(f["path"]).parent) for f in good})
    stem_to_src = {}
    for d in dirs:
        stem_to_src.update(parse_source_paths(os.path.join(d, "source_paths.txt")))
    sources, missing = {}, {}
    for s in profiles:
        p = stem_to_src.get(s)
        if p and os.path.isfile(p):
            sources[s] = p
        else:
            missing[s] = (f"scanner file not found: {p}" if p
                          else "no scanner file (source_paths.txt)")
    key = repr((sorted((s, None if p is None else
                        [(round(u, 6), round(a, 6)) for u, a in p["peaks"]])
                       for s, p in profiles.items()),
                sorted((s, _file_sig(p)) for s, p in sources.items()),
                _banding_pattern.VERSION))
    with _BANDING_CACHE_LOCK:
        hit = _BANDING_CACHE.get(key)
    if hit is None:
        nw = workers or _proc_workers(len(sources) or 1)
        per, info = _banding.analyse_roll(profiles, sources, workers=nw)
        # the roll's faint column pattern, anchored on each frame's main stripe
        # (banding_pattern.py, specs/12 "Faint bands")
        pat, pinfo = ({}, {"note": "no main stripe"}) if not per else \
            _banding_pattern.analyse_roll(per, sources, order=sorted(profiles),
                                          workers=nw)
        with _BANDING_CACHE_LOCK:
            while len(_BANDING_CACHE) >= _BANDING_CACHE_MAX:
                _BANDING_CACHE.pop(next(iter(_BANDING_CACHE)))
            _BANDING_CACHE[key] = (per, info, pat, pinfo)
    else:
        per, info, pat, pinfo = hit
        print(f"Scanner banding: {len(info['bands'])} band(s), corrected on "
              f"{info['corrected']} frame(s), faint pattern on "
              f"{pinfo.get('corrected', 0)} (scanner files unchanged since the "
              "last analysis)")
    per = json.loads(json.dumps(per))           # private copies (export_mirrored)
    for stem, p in pat.items():                 # the pattern rides in the first band
        if per.get(stem):
            per[stem][0]["pattern"] = dict(p)
    state_file = ori.find_state_file(*dirs)    # None: no orientation recorded
    states = ori.load_states(state_file, stem_to_src) if state_file else {}
    for f in good:
        bands = per.get(f["stem"])
        if not bands:
            continue
        base_code = (states.get(f["stem"]) or {}).get("base_code")
        peaks = (profiles.get(f["stem"]) or {}).get("peaks") or []
        for b in bands:
            near = [u for u, _a in peaks
                    if abs(_banding._fold(u) - b["fold"]) <= _banding.CONSENSUS_TOL_FRAC]
            b["export_mirrored"] = _banding.export_mirrored(
                b, export_u=near[0] if near else None, base_code=base_code)
            b["rows_mirrored"] = _banding.rows_mirrored(b, base_code)
        f["banding"] = bands
        if f.get("_loaded") is not None:
            enc, lin = f["_loaded"]
            f["_loaded"] = (enc, _banding.apply_lin(lin, bands))
    healed = sorted({s for b in info["bands"] for s, m in b["frames"].items()
                     if m["need"] < _banding.MIN_GAIN})
    skipped = dict(info["skipped"])
    if info["bands"]:
        skipped.update({s: why for s, why in missing.items() if s in skipped})
    return {"bands": [{k: v for k, v in b.items() if k != "frames"}
                      for b in info["bands"]],
            # which version of the fix this is: a ground-truth session saved
            # with another one offers the update (debug UI)
            "version": _banding_pattern.VERSION,
            "frames": info["frames"], "corrected": info["corrected"],
            "healed": healed, "skipped": skipped,
            "pattern": {"corrected": int(pinfo.get("corrected", 0)),
                        "template_rms": pinfo.get("template_rms"),
                        "offsets": list(pinfo.get("offsets") or []),
                        "skipped": dict(pinfo.get("skipped") or {}),
                        **({"note": pinfo["note"]} if pinfo.get("note") else {})}}


def _nn_film_base(cfg, frames, bw, cells=None, ignored=None):
    """The NN film base (specs/10) for the prefix: the model's roll-wide base +
    provenance. Runs on colour AND black & white rolls (bw: see
    film_base_nn.predict_cells). `cells` = the roll_cells() of exactly these
    frames' pixels when the film-type detection already built them. `ignored` =
    stems of non-film frames left out (neutral lightfield reference shots on a
    colour roll); recorded in the provenance when present. Returns a dict with
    `error` (the roll then fails) or with rgb_norm / winner_stem / winner_rgb /
    winner_factor / rect."""
    import film_base_nn as _fbn
    name = cfg.FILM_BASE_NN_MODEL
    use = [f for f in frames if f.get("_fbn") is not None]
    if not use:
        return {"model": name, "error": "no frame pixels"}
    try:
        model = _fbn.get_model(name)
        res = model.predict_roll([f["_fbn"] for f in use], [f["stem"] for f in use],
                                 [f["exposure_factor"] for f in use], bw=bw,
                                 cells=cells)
    except Exception as e:      # reported: process_roll fails the roll with it
        print(f"WARNING: NN film base model {name!r} failed ({e}); the roll has "
              "no film base")
        return {"model": name, "error": str(e)}
    # a rect on the winner frame holding the predicted colour (display, and the
    # rect a later GT session re-measures as 'the approved base')
    win = use[res["winner_index"]]
    fp = win["_fbn"]
    mask = _fbn.base_mask(fp, res["rgb_norm"])
    rect = None
    found = _fbn.largest_mask_rect(mask) if mask.any() else None
    if found is not None:
        (cx, cy, cw_, chh), _a = found
        sx, sy = win["width"] / fp["canon"][1], win["height"] / fp["canon"][0]
        rect = [int(round(cx * sx)), int(round(cy * sy)),
                max(int(round(cw_ * sx)), 1), max(int(round(chh * sy)), 1)]
    out = dict(res, rect=rect, bw=bool(bw))
    if ignored:
        out["ignored_frames"] = list(ignored)
    out.pop("winner_index", None)
    return out


def _valid_base_override(base_override):
    """Normalized copy of a user film-base override, or None when it is absent /
    malformed. Shape: {"winner_rgb": [r,g,b], "winner_factor": float > 0,
    "source_stem": str?, "rect": [x,y,w,h]?}."""
    if not base_override:
        return None
    try:
        rgb = [float(v) for v in base_override["winner_rgb"]]
        fac = float(base_override["winner_factor"])
    except (KeyError, TypeError, ValueError):
        return None
    if len(rgb) != 3 or not all(math.isfinite(v) and v > 0 for v in rgb) \
            or not (math.isfinite(fac) and fac > 0):
        return None
    out = {"winner_rgb": rgb, "winner_factor": fac,
           "source_stem": base_override.get("source_stem")}
    rect = base_override.get("rect")
    if rect is not None and len(rect) == 4:
        out["rect"] = [int(v) for v in rect]
    return out


# A film base is the unexposed, lightest part of the negative: no real film
# pixel can be CLEARER than it (scene detail only makes film denser). A saved
# override (continuous edit seeds it from the durable sidecar) can go stale —
# e.g. set from an old model's dark patch — and then the NN crop reads every
# edge against an impossible base and gives up on the roll (roll 2208-1,
# 2026-12-10; roll 2205-07-1, 2026-12-25: 36 of 40 frames failed). So measure
# the fraction of the roll's pixels brighter than the override (on a
# downscaled copy, with a small tolerance for noise/vignette/clipping); a
# real base leaves only a small minority of bright pixels (a valid override
# ~0-1% on a real roll; up to ~13% on a synthetic roll with a large base
# patch), while the stale override in those rolls was below 9–89% of every
# frame (median 65%). Threshold 20% accepts the valid cases and rejects the
# impossible override by a wide margin.
BASE_OVERRIDE_BRIGHTER_TOL = 1.05
BASE_OVERRIDE_MAX_BRIGHTER_FRAC = 0.20


def base_override_brighter_frac(frames, override, workers=None):
    """Median over the roll's good frames of the fraction of pixels that are
    brighter than `override`'s base (any channel > that frame's Dmin ×
    BASE_OVERRIDE_BRIGHTER_TOL). None when no frame can be read. The frames
    must carry `_loaded` (decoded, vignette-corrected lin)."""
    rgb = override["winner_rgb"]
    fac = override["winner_factor"]
    good = [fr for fr in frames
            if not fr.get("error") and fr.get("_loaded") is not None]
    if not good:
        return None

    def one(fr):
        try:
            _enc, lin = _get_loaded(fr)
            h, w = lin.shape[:2]
            longest = max(h, w)
            if longest > 800:
                s = 800.0 / longest
                small = cv2.resize(
                    np.ascontiguousarray(lin, dtype=np.float32),
                    (max(1, int(round(w * s))), max(1, int(round(h * s)))),
                    interpolation=cv2.INTER_AREA)
            else:
                small = lin
            dmin = dmin_for_frame(rgb, fac, fr.get("exposure_factor") or 1.0)
            thr = np.asarray(dmin, dtype=np.float32) * BASE_OVERRIDE_BRIGHTER_TOL
            return float(np.mean(np.any(small > thr, axis=2)))
        except Exception:
            return None

    vals = [v for v in _map_frames(one, good, workers or _proc_workers(len(good)))
            if v is not None]
    if not vals:
        return None
    return float(np.median(vals))


def inversion_model_for(cfg, bw):
    """(the direct NN model that inverts this roll, None) or (None, why not):
    the preset's INVERSION_NN_MODEL — on a black & white roll only when the
    model carries a B&W prior (`prior_bw`, fitted on B&W ground truth). The
    analytical inversion was removed 2026-12-05, so there is nothing else.
    Raises when the named model can't load."""
    if not cfg.INVERSION_NN_MODEL:
        return None, ("the preset's inversion stage names no direct NN model "
                      "(INVERSION_NN_MODEL) — the analytical inversion was removed "
                      "2026-12-05")
    import nn_direct as _nd
    model = _nd.get_model(cfg.INVERSION_NN_MODEL)
    if bw and model.prior_bw is None:
        return None, (f"black & white roll: direct NN model {model.name} has no "
                      "B&W prior (prior_bw, fitted on B&W ground truth — calibration "
                      "method bw_prior) — choose a preset whose inversion model has one")
    return model, None


def orientation_model_for(cfg):
    """The NN orientation model the preset names (ORIENTATION_NN_MODEL), or None
    when it names none (then no frame gets a suggestion). Raises when the named
    model — or the backbone it was trained on — can't load."""
    name = getattr(cfg, "ORIENTATION_NN_MODEL", "")
    if not name:
        return None
    import orientation_nn as _on
    return _on.get_model(name)


def process_roll(image_paths, exif_by_stem, progress=None,
                 cfg=DEFAULT_TUNING, prep=None,
                 on_frame_done=None, bw_mode="auto",
                 base_override=None, inversion=True):
    """Run the full analysis. Returns (per-frame result dicts, roll dict) — roll
    is None when the whole roll failed (every frame then carries the error).

    base_override: OPTIONAL user-chosen roll-wide film base (the debug UI's
    Adjust → "Set global film base from this frame"): {"winner_rgb": [r,g,b]
    (vignette-corrected negative-linear base colour), "winner_factor": the
    source frame's exposure factor, "source_stem"?, "rect"?}. When given it
    REPLACES the NN film base for everything downstream — every frame's Dmin
    (exposure-transferred), the content crop, the inversion — so the whole roll
    is analyzed against it. The NN film base still runs when the preset names one
    (its winner is kept as `roll["auto_base"]` for display / reverting); without
    a model the override is the roll's only film base. None (default) = the NN
    film base.

    inversion: False stops after the crop + each frame's Dmin (B&W: + its
    neutralizing wb and the roll's film stock) — no params, no direct model
    needed, nothing streamed. The direct trainer's dataset uses it to read B&W
    rolls whatever model the base preset names.

    bw_mode ("auto"/"on"/"off", see the BW_MODES block): selects colour vs black-
    and-white handling. Resolved in the prefix (auto = the bright pixels' colour);
    a B&W roll is cropped by a MONO crop model, each frame is neutralized from its
    own pixels, the roll's film stock is decided (nm.bw_film_stock) and the direct
    model inverts it with its B&W prior. `roll["bw"]` records the decision.

    on_frame_done(fr, roll): optional, fired (on the caller's thread) as each
    frame's params finalize in stage B2 — for streaming the result to a
    progressive UI. `roll` is complete by then.

    cfg: the Tuning object (the preset: vignette constants + the NN models of the
    film_base / crop / inversion / orientation stages; with an orientation
    model each frame also gets `orientation_nn`, the model's upright-turn
    suggestion, in B2). The calibration runner passes a
    per-trial cfg so independent trials can run in parallel threads.

    prep: a precomputed `process_roll_prefix(...)` result. When given, stage 0
    (vignette) + stage A (decode, film base) are NOT recomputed — only stage B1/B2 run,
    on shallow copies of the prefix frames (so the shared prefix is not mutated;
    the heavy decoded buffers are shared by reference and stay resident for the
    next call)."""
    n = len(image_paths)
    workers = _proc_workers(n)

    # Stage 0 (vignette) + stage A (film base) + the global film base form the
    # roll-INVARIANT prefix (see process_roll_prefix). A fresh run builds it
    # inline; a caller analysing the same roll several times computes it ONCE and
    # feeds it back via `prep=`.
    reuse = prep is not None
    # progress total = the weighted phases actually run (cost-weighted so the bar
    # is ~uniform in time); on reuse only the crop + B1 + B2 run.
    w_b2 = _PROG_W_B2 + (_PROG_W_ORIENT if cfg.ORIENTATION_NN_MODEL else 0.0)
    total_w = ((_PROG_W_CROP + _PROG_W_B1) if reuse else
               (_PROG_W_TOTAL - _PROG_W_B2)) + w_b2
    prog = _Progress(progress, total_w * n)
    if not reuse:
        prep = process_roll_prefix(image_paths, exif_by_stem, cfg=cfg, _prog=prog,
                                   bw_mode=bw_mode)

    bw = bool(prep.get("bw", False))
    vig, vig_info = prep["vig"], prep["vig_info"]
    winner_stem = prep["winner_stem"]
    winner_rgb, winner_factor = prep["winner_rgb"], prep["winner_factor"]
    winner_rect = prep["winner_rect"]
    # On REUSE, stage B1/B2 must not mutate the shared prefix dicts — work on
    # shallow copies (the `_loaded` buffers are shared by reference, read-only).
    frames = [dict(fr) for fr in prep["frames"]] if reuse else prep["frames"]

    # User film-base override: replaces the auto winner for stage B onwards.
    # The auto winner is kept (auto_base) so the UI can show / revert to it.
    override = _valid_base_override(base_override)
    rejected_override = None
    auto_base = None
    if override is not None:
        # A film base can't be darker than the roll's own pixels: a stale
        # override (seeded from an old sidecar) would make the NN crop fail
        # every frame. Ignore an impossible one and use the auto base.
        br = base_override_brighter_frac(frames, override, workers)
        if br is not None and br > BASE_OVERRIDE_MAX_BRIGHTER_FRAC:
            rejected_override = {
                "source_stem": override.get("source_stem"),
                "winner_rgb": list(override["winner_rgb"]),
                "winner_factor": override["winner_factor"],
                "brighter_frac": round(float(br), 4),
            }
            print(f"WARNING: ignoring the film-base override from "
                  f"{override.get('source_stem')} rgb="
                  f"{['%.4f' % v for v in override['winner_rgb']]}: "
                  f"{br:.0%} of the roll's pixels are brighter than it "
                  "(impossible for a film base) -- using the automatic base")
            override = None
    if override is not None:
        auto_base = {"stem": winner_stem,
                     "winner_rgb": list(winner_rgb) if winner_rgb else None,
                     "winner_factor": winner_factor, "rect": winner_rect}
        auto_winner_stem, auto_winner_rect = winner_stem, winner_rect
        src = override.get("source_stem")
        winner_rgb, winner_factor = override["winner_rgb"], override["winner_factor"]
        winner_stem = src or winner_stem or "(override)"
        winner_rect = override.get("rect")
        # A saved override carries no rect; when it came from the frame the NN
        # also picked as winner, its detected rect is still the base's rect.
        if winner_rect is None and (not src or src == auto_winner_stem):
            winner_rect = auto_winner_rect
        print(f"Global film base OVERRIDDEN by the user: source={src} "
              f"rgb={['%.4f' % v for v in winner_rgb]} factor={winner_factor:.5g} "
              f"(auto winner was {auto_base['stem']})")

    # the NN models this roll uses (crop / direct inversion): loaded up front. A
    # roll without a film base, a crop model or an inversion model that applies
    # fails, and so does one whose named model can't load (the analytical film
    # base / crop were removed 2026-12-04, the analytical inversion 2026-12-05).
    fail = None
    if winner_stem is None:
        bn = prep.get("base_nn") or {}
        fail = (f"NN film base {bn.get('model')!r} failed: {bn['error']}"
                if bn.get("error") else
                "the preset's film_base stage names no film-base model "
                "(FILM_BASE_NN_MODEL) and no film base was set by hand")
    crop_model = direct = orient = None
    if fail is None:
        try:
            crop_model, why = crop_model_for(cfg, bw)
            if crop_model is None:
                fail = why
            elif inversion:
                direct, why = inversion_model_for(cfg, bw)
                if direct is None:
                    fail = why
                else:
                    orient = orientation_model_for(cfg)
        except Exception as e:
            fail = f"NN model can't load: {e}"
    if fail is not None:
        for fr in frames:
            if not fr["error"]:
                fr["error"] = fail
        for fr in frames:
            fr.pop("_loaded", None)
        return frames, None

    # ---- Stage B1a: the NN content crop (frame-parallel inputs, then per roll) ----
    def stage_crop(fr):
        if fr["error"]:
            return fr
        t0 = time.perf_counter()
        try:
            _enc, lin = _get_loaded(fr)
            dmin = dmin_for_frame(winner_rgb, winner_factor, fr["exposure_factor"])
            fr["_dmin_base"] = dmin
            # Crop detection runs on VIGNETTE-CORRECTED data (`lin`), consistent
            # with the film base it references (sampled on corrected data too).
            fr["_crop_item"] = crop_model.prepare(lin, dmin)
        except Exception as e:
            fr["error"] = str(e)
        fr["time_crop"] = time.perf_counter() - t0
        return fr

    frames = _map_frames(stage_crop, frames, workers,
                         on_done=lambda: prog.tick(_PROG_W_CROP))
    # the NN crop of the whole roll: margins, the wide-rebate check and the roll
    # guards (crop_nn.decide_roll — serial and cheap)
    pend = [fr for fr in frames if not fr["error"] and "_crop_item" in fr]
    if pend:
        for fr, (border, info) in zip(pend, crop_model.decide_roll(
                [fr["_crop_item"] for fr in pend])):
            fr.pop("_crop_item", None)
            fr["crop_nn"] = info
            if border is None:
                fr["error"] = f"NN crop: {info.get('error')}"
            else:
                fr["border"] = tuple(int(v) for v in border)

    # ---- Stage B1b: per-frame Dmin (+ the B&W neutralization) ----
    def stage_b1(fr):
        if fr["error"]:
            return fr
        t0 = time.perf_counter()
        try:
            dmin = fr.pop("_dmin_base")
            # the content crop (stage B1a) is THE analysis area from here on.
            # B&W: each frame is neutralized from its OWN pixels (its scan tint
            # varies frame to frame — nm.bw_neutral_fit): the per-channel offsets
            # go into this frame's Dmin, the slopes into its wb (normalized like
            # darktable's pickers). The film stock is decided per roll after B1
            # (nm.bw_film_stock). From here on `dmin` is the Dmin written.
            fr["film_stock"] = 1
            if bw:
                _enc_f, lin = _get_loaded(fr)
                h_, w_ = lin.shape[:2]
                l_, t_, r_, b_ = (int(v) for v in fr["border"])
                st = max(1, int(round(w_ * BW_FIT_STRIDE_FRAC)))
                a_fit, k_fit = nm.bw_neutral_fit(
                    lin[t_:h_ - b_:st, l_:w_ - r_:st].reshape(-1, 3), dmin)
                dmin, bw_low, bw_high = nm.bw_neutralize(dmin, a_fit, k_fit)
                fr["wb_low"] = _normalize_wb(list(bw_low), "shadows")
                fr["wb_high"] = _normalize_wb(list(bw_high), "highlights")
                fr["bw_neutral"] = {"offset_d": [round(float(v), 5) for v in a_fit],
                                    "slope": [round(float(v), 5) for v in k_fit]}
            fr["dmin"] = dmin
        except Exception as e:
            fr["error"] = str(e)
        fr["time_b"] = time.perf_counter() - t0
        return fr

    frames = _map_frames(stage_b1, frames, workers,
                         on_done=lambda: prog.tick(_PROG_W_B1))
    for fr in frames:
        fr.pop("_dmin_base", None)

    # ---- B&W: the roll's film stock (every frame neutral enough for darktable's
    # one-Dmin B&W stock, or the colour stock for all) ----
    if bw:
        okf = [fr for fr in frames if not fr["error"]]
        if okf:
            stock, dmins = nm.bw_film_stock([fr["dmin"] for fr in okf])
            for fr, d in zip(okf, dmins):
                fr["film_stock"], fr["dmin"] = stock, d

    roll = {
        "winner_stem": winner_stem,
        "winner_rect": winner_rect,
        "winner_rgb": list(winner_rgb),
        "winner_factor": winner_factor,
        "vignette": vig,
        "vignette_info": vig_info,
        "bw": bw,
        "film_type": prep.get("film_type"),
    }
    if prep.get("base_nn"):
        roll["base_nn"] = prep["base_nn"]
    if prep.get("banding") is not None:
        # a scanner roll's banding summary (the frames carry their own bands)
        roll["banding"] = prep["banding"]
    if override is not None:
        roll["base_override"] = {"source_stem": override.get("source_stem"),
                                 "winner_rgb": list(winner_rgb),
                                 "winner_factor": winner_factor}
        roll["auto_base"] = auto_base
    if rejected_override is not None:
        roll["base_override_rejected"] = rejected_override

    if not inversion:
        for fr in frames:
            fr.pop("_loaded", None)
        return frames, roll

    # ---- The DIRECT NN inversion (specs/09_nn_inversion_direct.md): the preset's
    # inversion model sets every param from the negative inside the crop + Dmin
    # (+ the roll context: the roll's density summaries — known here, before any
    # frame finalizes, so B2 can still stream frames one by one). A B&W roll runs
    # the model's B&W mode (its B&W prior; the frame's neutralizing wb).
    import nn_direct as _nd

    def _dsum(fr):
        if fr["error"]:
            return None
        try:
            return _nd.density_summary(_get_loaded(fr)[1], fr["border"], fr["dmin"])
        except Exception:
            return None
    direct_ctx = _nd.roll_context(
        [s for s in _map_frames(_dsum, frames, workers) if s is not None])

    def stage_b2(fr):
        if fr["error"]:
            return fr
        try:
            ef = fr.get("exposure_factor") or 0.0
            ratio = (ef / winner_factor) if (winner_factor and ef > 0) else 1.0
            p, info = direct.predict_frame(
                _get_loaded(fr)[1], fr["border"], fr["dmin"], direct_ctx,
                ratio, bw=bw, film_stock=fr.get("film_stock", 1),
                bw_wb=(fr["wb_low"], fr["wb_high"]) if bw else None)
            # what the debug UI needs to re-run the model on a corrected crop /
            # film base: the preset's model ref + the roll context
            info.update(model_ref=cfg.INVERSION_NN_MODEL,
                        roll_ctx=[float(v) for v in direct_ctx],
                        exposure_ratio=float(ratio))
            fr["params"] = p
            fr["inversion_nn"] = info
        except Exception as e:
            fr["error"] = f"direct NN inversion: {e}"
            return fr
        fr["params_hex"] = nm.encode_negadoctor_params(fr["params"])
        if orient is not None:
            # the model's upright-turn SUGGESTION for the frame (relative to the
            # export); only a suggestion, so a failure here doesn't fail the frame
            try:
                o = orient.predict_frame(_get_loaded(fr)[1], fr["params"],
                                         fr["border"])
                o["model_ref"] = cfg.ORIENTATION_NN_MODEL
            except Exception as e:
                o = {"model_ref": cfg.ORIENTATION_NN_MODEL, "error": str(e)}
            fr["orientation_nn"] = o
        return fr

    # roll is complete before B2 (it carries no B2 output) — stream each finalized
    # frame to on_frame_done with the full roll context, and tick progress for B2
    # too (so the bar tracks the frames that finalize + stream out here).
    stream = ((lambda fr: on_frame_done(fr, roll)) if on_frame_done else None)
    frames = _map_frames(stage_b2, frames, workers,
                         on_done=lambda: prog.tick(w_b2),
                         on_result=stream)

    # release the per-frame decode cache (large float buffers, not serializable)
    for fr in frames:
        fr.pop("_loaded", None)

    return frames, roll


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------

def fmt3(v):
    return ",".join(f"{x:.6f}" for x in v)


def write_results(frames, roll, output_dir):
    """Write negadoctor_results.txt (`OK|stem|params=<hex>` per frame — what the
    Lua side writes into the XMPs; `DETAIL|` lines are for humans)."""
    path = os.path.join(str(output_dir), RESULTS_FILENAME)
    with open(path, "w", encoding="utf-8") as f:
        if roll and roll.get("vignette"):
            v = roll["vignette"]
            info = roll.get("vignette_info") or {}
            f.write(
                f"VIGNETTE|strength={v['strength']:.4f}"
                f"|radius={v['radius']:.4f}|steepness={v['steepness']:.4f}"
                f"|corner_falloff={info.get('corner_falloff', 0):.4f}"
                # params_hex BEFORE params: older Lua anchors params= at line end
                f"|params_hex={lens_params_hex(v)}"
                f"|params={encode_lens_params(v)}\n")
        for fr in frames:
            if fr["error"]:
                f.write(f"ERR|{fr['stem']}|{fr['error']}\n")
                continue
            p = fr["params"]
            f.write(f"OK|{fr['stem']}|params={fr['params_hex']}\n")
            base_rect = ((roll.get("winner_rect") if roll else None)
                         or [-1, -1, 0, 0])
            f.write(
                f"DETAIL|{fr['stem']}"
                f"|Dmin={fmt3(p['Dmin'])}|D_max={p['D_max']:.4f}"
                f"|offset={p['offset']:.4f}"
                f"|wb_low={fmt3(p['wb_low'])}|wb_high={fmt3(p['wb_high'])}"
                f"|black={p['black']:.4f}|exposure={p['exposure']:.4f}"
                f"|base_winner={roll['winner_stem'] if roll else '?'}"
                f"|base_rect={','.join(str(v) for v in base_rect)}\n"
            )
    print(f"\nResults written to: {path}")
    return path


# Analysis-mask category codes (built live by the debug UI, 8-bit):
MASK_USED = 0      # inside the content crop: used for ALL analysis
MASK_BORDER = 2    # outside the content crop: disregarded entirely
# (codes 1/3 were per-pixel holder/base masks in earlier versions; the
# analysis is now strictly "everything inside the crop rectangle")


def build_analysis_mask(shape_hw, border):
    """Per-pixel map of the analysis area for the debug UI: the content-crop
    rectangle is used in full, everything outside is rejected."""
    h, w = shape_hw
    mask = np.full((h, w), MASK_USED, dtype=np.uint8)
    l, t, r, b = border
    if t: mask[:t, :] = MASK_BORDER
    if b: mask[h - b:, :] = MASK_BORDER
    if l: mask[:, :l] = MASK_BORDER
    if r: mask[:, w - r:] = MASK_BORDER
    return mask


def frame_session_dict(fr, roll, wall_time_s=None):
    """Build the per-frame debug-session dict (the value written as
    {stem}_debug_nega.json, minus the run-wide `constants`).

    Shared by write_debug_sessions (which writes it to JSON) and the debug UI's
    on-the-fly preset re-analysis (which rebuilds img_dicts in memory from a
    fresh process_roll under a different Tuning). Returns None for an errored
    frame (skipped, exactly like write_debug_sessions does)."""
    if fr["error"]:
        return None
    is_winner = bool(roll and fr["stem"] == roll["winner_stem"])
    data = {
        "stem": fr["stem"],
        "negative_path": fr["path"],
        "bw": bool(roll and roll.get("bw")),
        "film_type": roll.get("film_type") if roll else None,
        "bw_neutral": fr.get("bw_neutral"),
        "width": fr["width"],
        "height": fr["height"],
        "exif": fr["exif"],
        "border": list(fr["border"]),
        "film_base": {
            "applied_dmin": fr["params"]["Dmin"],
            "is_global_winner": is_winner,
            "global_winner_stem": roll["winner_stem"] if roll else None,
            "global_rect_on_winner": roll["winner_rect"] if roll else None,
        },
        # no detected patches: the highlight patch is a manual debug-UI tool
        # (the analytical neutral-patch search went with the analytical
        # inversion, 2026-12-05)
        "patches": {},
        "source_16bit_tiff": fr.get("source_16bit_tiff", False),
        "vignette": (roll or {}).get("vignette"),
        "vignette_info": (roll or {}).get("vignette_info"),
        "params": fr["params"],
        "params_hex": fr["params_hex"],
        "processing_time_s": round(fr.get("time_a", 0) + fr.get("time_crop", 0)
                                   + fr.get("time_b", 0), 2),
    }
    if wall_time_s is not None:
        data["run_wall_time_s"] = round(float(wall_time_s), 2)
    # User film-base override this analysis ran with (+ the auto winner it
    # replaced) — the debug UI compares it against the ACTIVE override to know
    # whether these params already reflect it. Absent on a plain auto run.
    if roll and roll.get("base_override"):
        data["film_base"]["base_override"] = dict(roll["base_override"])
        data["film_base"]["auto_base"] = dict(roll.get("auto_base") or {})
    if roll and roll.get("base_override_rejected"):
        data["film_base"]["base_override_rejected"] = dict(
            roll["base_override_rejected"])
    # NN film base provenance (specs/10): the model + its colour (or why it failed)
    if roll and roll.get("base_nn"):
        data["film_base"]["nn"] = roll["base_nn"]
    # Direct NN inversion provenance (specs/09): the model that set the params
    # above + what re-running it on a corrected crop / film base needs
    if fr.get("inversion_nn") is not None:
        data["inversion_nn"] = fr["inversion_nn"]
    # NN crop provenance (specs/08): the model's margins / spread / per-edge
    # sources (border above = the applied crop)
    if fr.get("crop_nn") is not None:
        data["crop_nn"] = fr["crop_nn"]
    # NN orientation (specs/11): the model's upright-turn SUGGESTION, relative
    # to the export — {quarters, turn, p, conf, flag, model_ref} or {error}
    if fr.get("orientation_nn") is not None:
        data["orientation_nn"] = fr["orientation_nn"]
    # Scanner banding (specs/12): the roll was looked at (a scanner roll) —
    # its summary — and this frame's bands, when it gets a correction (the
    # debug UI's preview applies them; on apply they become our exposure
    # instance + drawn mask in darktable)
    if roll and roll.get("banding") is not None:
        data["banding_roll"] = roll["banding"]
    if fr.get("banding"):
        data["banding"] = fr["banding"]
    # calibration review payloads (live vs fitted), if the caller attached
    # them — the debug UI's R toggle swaps between them.
    if fr.get("review") is not None:
        data["review"] = fr["review"]
        data["review_kind"] = fr.get("review_kind")
    return data


def frame_constants(cfg=None):
    """The `constants` block written into each {stem}_debug_nega.json: every
    uppercase module constant (int/float/tuple, tuples -> lists).

    With `cfg` given, the fittable `Tuning` fields reflect THAT cfg (the active
    preset) instead of the live module globals, WITHOUT mutating globals — so a
    preset switch in the debug UI can bake its own preset's constants into the
    session even though the analysis reads the preset via `cfg` (DI), never
    through the globals."""
    constants = {k: v for k, v in globals().items()
                 if k.isupper() and isinstance(v, (int, float, tuple))}
    if cfg is not None:
        constants.update(cfg._asdict())
    return {k: (list(v) if isinstance(v, tuple) else v)
            for k, v in constants.items()}


def write_debug_sessions(frames, roll, output_dir, wall_time_s=None,
                         cfg=None, preset=None):
    """Write {stem}_debug_nega.json per frame.

    NO baked preview/mask images are emitted. The debug UI renders the
    inversion and the analysis-crop mask LIVE from the source negative
    (`negative_path`) plus these params/border, so what it shows is always
    the honest output of the current algorithm, never a stale cached file.

    `cfg`/`preset` stamp the active preset's full constant block + its name into
    each file (the session's render is then self-contained / preset-deletion
    resilient; `preset` is provenance only)."""
    constants = frame_constants(cfg)
    out_dir = Path(output_dir)

    for fr in frames:
        data = frame_session_dict(fr, roll, wall_time_s=wall_time_s)
        if data is None:
            continue
        data["constants"] = constants
        data["preset"] = preset
        with open(out_dir / f"{fr['stem']}_debug_nega.json", "w") as f:
            json.dump(data, f, indent=2)

    print(f"Debug sessions written to: {out_dir}")


def write_session_dicts(session_dicts, output_dir, constants=None, preset=None):
    """Re-write {stem}_debug_nega.json from already-built per-frame session dicts
    (the debug UI's `self.images`, produced by `frame_session_dict` during a
    preset switch), stamping the active preset's `constants` block + `preset`
    name (the caller builds `constants` via `frame_constants(cfg)` for a named
    preset, or reuses the originally-loaded block for "(as exported)").

    Keeps the on-disk session in sync with the on-screen preset so a copied
    folder is self-contained ground truth. The dicts ARE the on-disk content
    minus `constants`/`preset`, so this round-trips cleanly; private (`_`) and
    `constants` keys are dropped defensively."""
    constants = constants or {}
    out_dir = Path(output_dir)
    for data in session_dicts:
        if not data or not data.get("stem"):
            continue
        out = {k: v for k, v in data.items()
               if k != "constants" and not k.startswith("_")}
        out["constants"] = constants
        out["preset"] = preset
        with open(out_dir / f"{data['stem']}_debug_nega.json", "w") as f:
            json.dump(out, f, indent=2)
    print(f"Debug sessions re-written to: {out_dir}")


def bw_neutral_params(params, lin, border):
    """`params` of a black & white frame made to print it neutral grey from its
    own pixels (nm.bw_neutral_fit over `border` of `lin`, against the Dmin
    darktable divides by): per-channel Dmin + wb in darktable's normalization,
    film_stock 1 (exact for any tint; a roll can still take the B&W stock via
    nm.bw_film_stock). Every other param — the tone — is kept. -> (params, a, k)."""
    d0 = nm.effective_dmin(params)
    h, w = lin.shape[:2]
    l, t, r, b = (int(v) for v in border)
    st = max(1, int(round(w * BW_FIT_STRIDE_FRAC)))
    a, k = nm.bw_neutral_fit(lin[t:h - b:st, l:w - r:st].reshape(-1, 3), d0)
    d, wl, wh = nm.bw_neutralize(d0, a, k)
    out = dict(params)
    out["Dmin"] = list(d) + list(params["Dmin"][3:])
    out["wb_low"] = _normalize_wb(wl, "shadows") + list(params["wb_low"][3:])
    out["wb_high"] = _normalize_wb(wh, "highlights") + list(params["wb_high"][3:])
    out["film_stock"] = 1
    return out, a, k


def neutralize_bw_frames(images):
    """Bring black & white session frames stored BEFORE the per-frame
    neutralization (2026-12-03; no "bw_neutral" record) up to it, IN MEMORY: their
    params carry the roll-wide Dmin + neutral wb, which printed each frame's own
    scan tint (sepia on some frames of roll 2306-07-1). Each such frame gets its
    per-channel Dmin + wb from its own pixels (nm.bw_neutral_fit over its stored
    crop, against the Dmin darktable divided by) and the roll its film stock —
    the analysis' rule. The Dmin LEVEL and every other param (the user's tone
    edits) stay. Frames whose negative can't be loaded are left as stored.
    `images` = session dicts with live `negative_path`s. Returns the number of
    frames changed."""
    todo = [im for im in images
            if im.get("bw") and im.get("params") and im.get("bw_neutral") is None
            and im.get("border") and im.get("negative_path")
            and Path(im["negative_path"]).exists()]
    if not todo:
        return 0

    def one(im):
        try:
            lin = load_frame(im["negative_path"], im.get("vignette"),
                             im.get("banding"))[1]
        except Exception:
            return None
        p, a, k = bw_neutral_params(im["params"], lin, im["border"])
        return im, p, a, k

    res = [x for x in _map_frames(one, todo, _proc_workers(len(todo))) if x]
    if not res:
        return 0
    stock, dmins = nm.bw_film_stock([x[1]["Dmin"][:3] for x in res])
    for (im, p, a, k), d in zip(res, dmins):
        p["Dmin"] = list(d) + list(p["Dmin"][3:])
        p["film_stock"] = stock
        im["params"] = p
        if "params_hex" in im:
            im["params_hex"] = nm.encode_negadoctor_params(p)
        fb = im.get("film_base")
        if isinstance(fb, dict) and "applied_dmin" in fb:
            fb["applied_dmin"] = list(d)
        im["bw_neutral"] = {"offset_d": [round(float(v), 5) for v in a],
                            "slope": [round(float(v), 5) for v in k],
                            "migrated": True}
    return len(res)


def load_debug_nega_dir(directory):
    """Load all {stem}_debug_nega.json from a directory.

    Returns (images_list, constants_dict) — the shared debug-UI base contract.
    """
    directory = Path(directory)
    files = sorted(directory.glob("*_debug_nega.json"))
    if not files:
        return [], {}
    images, constants = [], {}
    for f in files:
        with open(f) as fh:
            data = json.load(fh)
        if not constants:
            constants = data.get("constants", {})
        images.append({k: v for k, v in data.items() if k != "constants"})
    return images, constants


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 2:
        print("Usage: auto_negadoctor.py [--debug-ui] <image> [image2 ...]")
        sys.exit(1)

    debug_ui = "--debug-ui" in sys.argv
    # Annotate-and-apply: open the debug UI and BLOCK until it closes, so the
    # caller can read the applied_results.txt the UI writes from the user's
    # corrections. Implies --debug-ui.
    annotate_apply = "--annotate-apply" in sys.argv
    if annotate_apply:
        debug_ui = True

    # --preset NAME|PATH (or --preset=...) overrides $NEGA_PRESET / the default.
    # Its value is consumed here so it isn't mistaken for an image path.
    # --bw-mode auto|on|off (or --bw-mode=...): colour vs black-and-white film.
    # Default "auto" — the pipeline detects B&W (grey bright pixels, not orange).
    preset = None
    bw_mode = "auto"
    args, skip = [], False
    argv1 = sys.argv[1:]
    for i, a in enumerate(argv1):
        if skip:
            skip = False
            continue
        if a == "--preset":
            preset = argv1[i + 1] if i + 1 < len(argv1) else None
            skip = True
        elif a.startswith("--preset="):
            preset = a.split("=", 1)[1]
        elif a == "--bw-mode":
            bw_mode = argv1[i + 1] if i + 1 < len(argv1) else "auto"
            skip = True
        elif a.startswith("--bw-mode="):
            bw_mode = a.split("=", 1)[1]
        elif a in ("--model",) or a.startswith("--model="):
            print("Error: --model (spec-07 NN inversion models) was removed "
                  "2026-12-05 — choose a preset with --preset")
            sys.exit(1)
        else:
            args.append(a)
    if bw_mode not in BW_MODES:
        print(f"Error: bad --bw-mode {bw_mode!r} (expected one of {BW_MODES})")
        sys.exit(1)
    # Nothing chosen on the command line or in the environment -> the darktable
    # default, presets/active.txt (precedence: --preset > $NEGA_PRESET >
    # active.txt > the bundled "default").
    source = ""
    if preset is None and not os.environ.get("NEGA_PRESET"):
        try:
            preset, entry = read_active_preset()
        except (OSError, ValueError) as e:
            print(f"Error: bad {ACTIVE_PRESET_FILE}: {e}")
            sys.exit(1)
        if entry:
            source = f" (from {ACTIVE_PRESET_FILE})"
            print(f"Active preset: {entry}{source}")
    global DEFAULT_TUNING
    if preset:
        try:
            DEFAULT_TUNING = _tuning.load(preset)
            globals().update(DEFAULT_TUNING._asdict())
            print(f"Tuning preset: {_tuning.preset_path(preset)}")
        except (OSError, ValueError) as e:
            print(f"Error: bad preset {preset!r}{source}: {e}")
            sys.exit(1)
    gone = [f for f in ("FILM_BASE_NN_MODEL", "CROP_NN_MODEL", "INVERSION_NN_MODEL")
            if not (getattr(DEFAULT_TUNING, f)
                    or (f == "CROP_NN_MODEL" and DEFAULT_TUNING.CROP_NN_MODEL_BW))]
    if gone:
        # the analytical film base / crop (2026-12-04) and inversion (2026-12-05)
        # were removed: a preset without these models can't analyse a roll
        print(f"Error: the preset{source} names no {' / '.join(gone)} - the film "
              f"base, the crop and the inversion need NN models since the "
              f"analytical ones were removed (2026-12-04 / 2026-12-05). Choose a "
              f"preset that has them ({ACTIVE_PRESET_FILE}).")
        sys.exit(1)
    if DEFAULT_TUNING.FILM_BASE_NN_MODEL:
        # the preset's film_base stage is an NN model (specs/10): fail fast when
        # it is gone or stale
        import film_base_nn
        try:
            bm = film_base_nn.get_model(DEFAULT_TUNING.FILM_BASE_NN_MODEL)
            print(f"Film base: NN model {bm.name} ({bm.path})")
        except (OSError, ValueError, KeyError) as e:
            print(f"Error: the preset's film_base stage uses NN film-base model "
                  f"{DEFAULT_TUNING.FILM_BASE_NN_MODEL!r}, which can't be loaded: {e}")
            sys.exit(1)
    if DEFAULT_TUNING.CROP_NN_MODEL:
        # the preset's crop stage uses a trained crop model: fail fast when it is
        # gone or stale
        import crop_nn
        try:
            cm = crop_nn.get_model(DEFAULT_TUNING.CROP_NN_MODEL)
            print(f"Content crop: NN model {cm.name} ({cm.path})")
        except (OSError, ValueError) as e:
            print(f"Error: the preset's crop stage uses NN crop model "
                  f"{DEFAULT_TUNING.CROP_NN_MODEL!r}, which can't be loaded: {e}")
            sys.exit(1)
    if DEFAULT_TUNING.CROP_NN_MODEL_BW:
        # the crop model for black & white rolls: same rule, and it must be mono
        import crop_nn
        try:
            cm = crop_nn.get_model(DEFAULT_TUNING.CROP_NN_MODEL_BW)
            if not cm.mono:
                raise ValueError("not a mono model (crop_nn mono=1) — a colour "
                                 "crop model can't crop B&W rolls")
            print(f"Content crop (B&W rolls): NN model {cm.name} ({cm.path})")
        except (OSError, ValueError) as e:
            print(f"Error: the preset's crop stage uses B&W crop model "
                  f"{DEFAULT_TUNING.CROP_NN_MODEL_BW!r}, which can't be used: {e}")
            sys.exit(1)
    if DEFAULT_TUNING.INVERSION_NN_MODEL:
        # the preset's inversion stage is a direct NN model (specs/09): same rule
        # (a B&W roll also needs its B&W prior — process_roll says so per roll)
        import nn_direct
        try:
            im = nn_direct.get_model(DEFAULT_TUNING.INVERSION_NN_MODEL)
            print(f"Inversion: direct NN model {im.name} ({im.path})"
                  + ("" if im.prior_bw is not None else
                     " — no B&W prior: black & white rolls will fail"))
        except (OSError, ValueError, KeyError) as e:
            print(f"Error: the preset's inversion stage uses direct NN model "
                  f"{DEFAULT_TUNING.INVERSION_NN_MODEL!r}, which can't be loaded: {e}")
            sys.exit(1)
    if DEFAULT_TUNING.ORIENTATION_NN_MODEL:
        # the orientation stage (specs/11) only suggests turns, but a preset
        # naming a model that is gone / stale is still a broken preset
        try:
            om = orientation_model_for(DEFAULT_TUNING)
            print(f"Orientation: NN model {om.name} ({om.path})")
        except (OSError, ValueError, KeyError) as e:
            print(f"Error: the preset's orientation stage uses NN orientation model "
                  f"{DEFAULT_TUNING.ORIENTATION_NN_MODEL!r}, which can't be loaded: {e}")
            sys.exit(1)
    image_paths = [a for a in args if not a.startswith("--")]
    for p in image_paths:
        if not os.path.exists(p):
            print(f"Error: File not found - {p}")
            sys.exit(1)

    output_dir = Path(image_paths[0]).parent
    exif_by_stem = parse_exif_params(os.path.join(str(output_dir), "exif_params.txt"))

    print("Auto Negadoctor - roll analysis")
    print("=" * 60)
    print(f"Processing {len(image_paths)} frame(s); exif entries: {len(exif_by_stem)}")

    # ---- Debug-UI modes: the UI runs the analysis ITSELF ----
    # So the window opens IMMEDIATELY and shows a progress bar while even the
    # first inversion runs (instead of darktable sitting on a blank wait until
    # process_roll finishes here). main() only launches it (passing --run +
    # flags); the UI writes negadoctor_results.txt (the vignette the Lua apply
    # step reads), the debug sessions, and — in apply mode — applied_results.txt
    # on close. For the blocking annotate-apply flow we seed annotations first
    # (independent of the analysis) and collect the durable annotations after.
    if debug_ui:
        debug_ui_script = Path(__file__).parent / "debug_ui.py"
        ui_cmd = [sys.executable, str(debug_ui_script), str(output_dir), "--run"]
        if preset:
            ui_cmd += ["--preset", preset]
        if bw_mode != "auto":
            ui_cmd += ["--bw-mode", bw_mode]
        if annotate_apply:
            ui_cmd.append("--apply")
            # Continuous edit: seed the session so a re-edit continues from the
            # current look instead of fresh auto-detection. Prefer the durable
            # sidecar next to each source raw; fall back to reconstructing from
            # the already-applied XMP params (applied_state.txt) — the XMP is the
            # real source of truth and survives even if no sidecar/temp does.
            stem_to_src = parse_source_paths(
                os.path.join(str(output_dir), "source_paths.txt"))
            applied_state = parse_applied_state(
                os.path.join(str(output_dir), "applied_state.txt"))
            seed_session_annotations(stem_to_src, applied_state, output_dir)
            print(f"Launching debug UI (apply mode), waiting for it to close: "
                  f"{debug_ui_script}", flush=True)
            subprocess.run(ui_cmd)
            # Save the corrections durably for the next continuous-edit run.
            persist_durable_annotations(stem_to_src, output_dir, applied_state)
            print("APPLIED_RESULTS_READY", flush=True)
        else:
            print(f"Launching debug UI: {debug_ui_script}", flush=True)
            subprocess.Popen(ui_cmd)
        return

    # ---- Non-UI (InPlace) modes: run the analysis here and write results ----
    def progress(done, total):
        print(f"PROGRESS|{done}|{total}", flush=True)

    wall_t0 = time.perf_counter()
    frames, roll = process_roll(image_paths, exif_by_stem, progress,
                                cfg=DEFAULT_TUNING, bw_mode=bw_mode)
    wall_time = time.perf_counter() - wall_t0

    ok = sum(1 for f in frames if not f["error"])
    err = len(frames) - ok
    print("=" * 60)
    print(f"Processing complete: {ok} succeeded, {err} failed; "
          f"wall time {wall_time:.1f}s")
    for fr in frames:
        if fr["error"]:
            print(f"  ERR {fr['stem']}: {fr['error']}")

    write_results(frames, roll, output_dir)

    if err > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
