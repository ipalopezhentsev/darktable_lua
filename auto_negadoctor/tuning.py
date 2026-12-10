"""Tuning configuration — the SCHEMA + documentation for every fittable
constant, with the VALUES held externally in `presets/*.json`.

Why split this way: a preset is just a flat ``name -> value`` JSON map, so
adopting calibration-fitted values is "drop in a new preset file", never editing
Python. But JSON can't carry comments, and the per-field RATIONALE (often
paragraphs distilled from tuning sessions) is the valuable part — so it lives
HERE, in `FIELDS`, the canonical commented schema the JSON is validated against
and parsed into. The result is an immutable `Tuning` namedtuple whose docstring
is built from these docs, so the loaded object stays "equally well-commented".

Runtime selection (auto_negadoctor.py): `--preset NAME|PATH` or `NEGA_PRESET`,
defaulting to the bundled `default` preset. `load()` reads + validates a preset;
`dump()` writes one (used by the calibration runner to emit a fitted preset).

Structural/format constants (XMP byte offsets, the lens/negadoctor blob
templates, CLIP_SRGB_THR, RESULTS_FILENAME) are NOT here — they are correctness
facts, not taste knobs (a "different" value means a corrupt sidecar, not a
different look), so they stay as plain constants in auto_negadoctor.py.
"""
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.calibration.schema import TuningSchema, _F  # noqa: E402


# Order matches the historical _TUNABLE_NAMES so Tuning._fields is unchanged.
# Grouped by the pipeline stage that reads each constant.
FIELDS = collections.OrderedDict([
    # --- film-holder border trim (the vignette envelope's valid region) --------
    ("BORDER_DARK_THR", _F("linear luminance below this = holder plastic")),
    ("BORDER_MAX_FRAC", _F(
        "never trim more than this per edge (frac of dim). In the crop stage until "
        "2026-12-04 (the analytical crop's cap too); its only user now is the "
        "vignette's holder mask.", default=0.08)),
    ("BORDER_PAD_FRAC", _F("safety pad after the detected border (frac of width)")),

    # --- NN crop stage (specs/08_nn_crop.md) ----------------------------------
    ("CROP_NN_MODEL", _F(
        "NN crop: the trained crop model — a model folder name under "
        "presets/stages/crop/ (or a model / calibration-session path). A per-edge "
        "1-D network learned from the hand-drawn crops (calibration kind crop_nn), "
        "decided per roll with its own wide-rebate check + roll guard; not "
        "fittable. \"\" = no crop model: a roll then FAILS (the analytical crop "
        "was removed 2026-12-04). B&W rolls use CROP_NN_MODEL_BW — or this model "
        "when it is a MONO one (it reads frames in grey). Added 2026-11-30.",
        kind="str", default="")),
    ("CROP_NN_MODEL_BW", _F(
        "NN crop for BLACK & WHITE rolls: a MONO crop model (crop_nn trained with "
        "mono=1 — it reads frames in grey, so a B&W roll is in its input "
        "distribution), named like CROP_NN_MODEL. \"\" = CROP_NN_MODEL when that is "
        "a mono model, else no crop for B&W (the roll fails). A colour model is "
        "never run on B&W (it reads a grey base as rebate everywhere). Not "
        "fittable. Added 2026-12-02.",
        kind="str", default="")),

    # --- film base (specs/10_nn_film_base.md) ------------------------------
    ("FILM_BASE_NN_MODEL", _F(
        "NN film base: the trained model that picks the roll's film base — a "
        "model folder name under presets/stages/film_base/ (or a model / "
        "calibration-session path). It predicts the base COLOUR from the colours "
        "of all frames, colour or black & white (calibration kind film_base_nn, "
        "specs/10_nn_film_base.md); not fittable. '' = no model: a roll then "
        "FAILS unless the user set its film base (the analytical search was "
        "removed 2026-12-04). Added 2026-12-01.", kind="str", default="")),

    # --- NN inversion, direct (specs/09_nn_inversion_direct.md) ---------------
    ("INVERSION_NN_MODEL", _F(
        "Direct NN inversion: the trained model that sets every frame's "
        "negadoctor params — a model folder name under presets/stages/inversion/ "
        "(or a model / calibration-session path). It reads only the negative "
        "inside the content crop + Dmin (vignette / film base / crop stages) "
        "(calibration kind inversion_nn_direct); not fittable. A black & white "
        "roll needs a model with a B&W prior (prior_bw). \"\" = no model: a roll "
        "then FAILS (the analytical inversion was removed 2026-12-05). Added "
        "2026-11-30.",
        kind="str", default="")),

    # --- NN orientation (specs/11_nn_orientation.md) --------------------------
    ("ORIENTATION_NN_MODEL", _F(
        "NN orientation: the trained model that SUGGESTS each frame's upright "
        "turn — a model folder name under presets/stages/orientation/ (or a model "
        "/ calibration-session path). It looks at the inverted picture inside "
        "the crop (calibration kind orientation_nn); the debug UI shows its "
        "suggestion, under your marking and under a turn darktable already "
        "shows. Not fittable. \"\" = no model: no suggestion (frames stay as "
        "exported). Added 2026-12-10.", kind="str", default="")),

    # --- roll-wide vignette estimation ---------------------------------------
    # Lens + backlight vignetting darkens negative corners -> after inversion
    # corners come out brighter and skew level analysis. Physics: nothing ON
    # film is lighter than base, so the per-pixel MAX over exposure-normalized
    # frames approaches V(x,y)*const — the spatial envelope IS the vignette
    # field. Fitted in darktable's lens-module manual-vignette space.
    ("VIG_DOWNSAMPLE_FRAC", _F("accumulate the envelope on a /N grid; stride = frac of width (constant grid size vs resolution)")),
    ("VIG_INSET_FRAC", _F("extra inset past the dark-border trim (frac of width)")),
    ("VIG_BINS", _F("radial bins for the envelope profile", kind="int")),
    ("VIG_PROFILE_PCT", _F("per-bin envelope percentile")),
    ("VIG_MIN_BIN_SAMPLES", _F("bins with fewer samples are skipped", kind="int")),
    ("VIG_MIN_STRENGTH", _F("below this the roll counts as vignette-free")),
    ("VIG_PEAK_CENTER_FRAC", _F("bins below this radius are the centre plateau; the reference envelope is their max (the peak ring isn't always dead centre)")),
    ("VIG_TAIL_CUT_REL", _F("outward from the envelope peak, cut the falling corner-leak tail once a bin drops below this fraction of the running max")),
    ("VIG_TAIL_JUMP_MAX", _F(
        "outward from the envelope peak, also cut the tail at a bin whose "
        "correction target JUMPS by more than this factor over the previous kept "
        "bin: holder/shadow intruding into the outermost ring, not lens falloff "
        "(a real vignette is smooth — the 4 reference rolls never step more than "
        "1.11x per bin; roll 2410-2503-1's last bin stepped 4.08x and dragged the "
        "fit to its range limits, residual 1.14, over-brightening the edges).",
        default=1.5)),
])

# The generic machinery (coerce / flatten / load / dump / the Tuning namedtuple)
# lives in common/calibration/schema.py; this module owns only the FIELDS docs +
# the GROUPS layout above. The module-level names below are kept for back-compat.
PRESETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "presets")

# Nested layout a preset JSON is written in: top level = the five STAGES in
# PIPELINE order (vignette -> film_base -> crop -> inversion: each stage runs on
# the previous one's output, and is calibrated in that order; then orientation,
# which runs last but is INDEPENDENT of them), each split into sub-stages. Purely cosmetic grouping — load() flattens it back
# to the flat field set (and still accepts an old flat preset, or an older nested
# one with film_base under inversion). BORDER_* live under vignette
# (detect_dark_border's holder mask — their only use since the analytical crop
# went, 2026-12-04; BORDER_MAX_FRAC was under crop until then: MOVED below).
GROUPS = collections.OrderedDict([
    ("vignette", collections.OrderedDict([
        # detect_dark_border's holder mask: bounds the envelope's valid region.
        ("holder_mask", ["BORDER_DARK_THR", "BORDER_PAD_FRAC", "BORDER_MAX_FRAC"]),
        ("envelope", ["VIG_DOWNSAMPLE_FRAC", "VIG_INSET_FRAC", "VIG_BINS",
                      "VIG_PROFILE_PCT", "VIG_MIN_BIN_SAMPLES"]),
        ("profile", ["VIG_MIN_STRENGTH", "VIG_PEAK_CENTER_FRAC", "VIG_TAIL_CUT_REL",
                     "VIG_TAIL_JUMP_MAX"]),
    ])),
    # roll-wide Dmin, measured on vignette-corrected frames; the crop needs it
    ("film_base", collections.OrderedDict([
        ("nn", ["FILM_BASE_NN_MODEL"]),
    ])),
    ("crop", collections.OrderedDict([
        ("nn", ["CROP_NN_MODEL", "CROP_NN_MODEL_BW"]),
    ])),
    ("inversion", collections.OrderedDict([
        ("nn", ["INVERSION_NN_MODEL"]),
    ])),
    # the upright turn of the inverted picture (2026-12-10). INDEPENDENT: it
    # runs last, but learns from the pictures you APPROVED, whatever stages made
    # them — a retrained film base / crop / inversion never makes it stale.
    ("orientation", collections.OrderedDict([
        ("nn", ["ORIENTATION_NN_MODEL"]),
    ])),
])

# Build the shared schema from this feature's FIELDS + GROUPS (validates that
# GROUPS partitions FIELDS exactly) and expose its API at module level so existing
# callers (`tuning.load`, `tuning.Tuning`, `tuning.dump`, …) are unchanged.
# PIPELINE: each stage runs on the output of the ones before it, so a staged
# preset warns when a stage sits on another upstream than it was calibrated on
# (except an INDEPENDENT stage, which has no upstream).
PIPELINE = list(GROUPS)
INDEPENDENT = ("orientation",)

# The analytical film-base search + content crop were REMOVED on 2026-12-04, the
# analytical inversion on 2026-12-05 (the NN stages replaced them): their
# constants are retired — older presets, NN models' frozen base copies and
# recorded sessions still holding them load with them dropped
# (common/calibration/schema.py "RETIRED FIELDS").
RETIRED = (
    # film-base rectangle search
    "BASE_GB_TOL", "BASE_MIN_LUMA", "BASE_MIN_RG_RATIO", "BASE_UNIFORMITY_MAX",
    "BASE_WIN_FRAC", "CLIP_FRAC_MAX", "BASE_SCAN_STRIDE_FRAC",
    "BASE_MASK_SOLID_FRAC", "BASE_REL_DENSITY_TOL", "BASE_AREA_MIN_FRAC",
    # analytical content crop
    "HOLDER_LUMA_THR", "CROP_JUNK_LINE_FRAC", "CROP_LEAK_MARGIN_D",
    "CROP_REBATE_MARGIN_D", "CROP_REBATE_LINE_FRAC", "CROP_REBATE_TERM_FRAC",
    "CROP_REBATE_MAX_FRAC", "CROP_REBATE_HUE_TOL", "CROP_REBATE_WIDE_MAX_D",
    "CROP_REBATE_WIDE_LINE_FRAC", "CROP_REBATE_BAND_HUE_TOL",
    "CROP_REBATE_WIDE_FRAC", "CROP_PAD_FRAC", "CROP_SHADOW_REL",
    "CROP_SHADOW_MAX_FRAC", "CROP_SHADOW_CORE_FRAC", "CROP_GAP_TOL_FRAC",
    # analytical inversion (2026-12-05): neutral-patch search, pickers / levels,
    # white balance, print tune
    "MIN_PATCH_DENSITY", "PATCH_CHROMA_FLOOR", "PATCH_CHROMA_MAX",
    "PATCH_LUMA_FLOOR", "PATCH_STRIDE_DIV", "PATCH_UNIFORMITY_MAX",
    "PATCH_WIN_FRAC", "HIGHLIGHT_CLIP_FRAC_MAX", "SHADOW_MIN_LUMA", "MIN_WIN_FRAC",
    "P_LOW", "P_HIGH", "DMAX_DEFAULT", "OFFSET_DEFAULT", "HIGHLIGHT_BAND_PCT",
    "WB_LOW_DESAT", "WB_HIGH_DESAT", "WB_LOW_BAND_PCT", "WB_HIGH_BAND_PCT",
    "WB_LOW_PRIOR", "WB_HIGH_PRIOR", "WB_REGION_MIN_FRAC",
    "PRINT_GAMMA", "PRINT_HI_CEIL", "PRINT_HI_PCT", "PRINT_CLIP_BUDGET",
    "PRINT_TUNE_ITERS",
)
MOVED = {"BORDER_MAX_FRAC": "crop"}
_schema = TuningSchema(FIELDS, GROUPS, PRESETS_DIR, pipeline=PIPELINE,
                       retired=RETIRED, moved=MOVED, independent=INDEPENDENT)
Tuning = _schema.Tuning
INT_FIELDS = _schema.INT_FIELDS
TUPLE_FIELDS = _schema.TUPLE_FIELDS
STAGE_OF = _schema.STAGE_OF
preset_path = _schema.preset_path
from_mapping = _schema.from_mapping
load = _schema.load
load_with_info = _schema.load_with_info
resolve = _schema.resolve
to_mapping = _schema.to_mapping
to_nested = _schema.to_nested
dump = _schema.dump
# staged presets (presets/stages/<stage>/<name>.json; see common/calibration/schema.py)
stage_fields = _schema.stage_fields
upstream_of = _schema.upstream_of
stage_path = _schema.stage_path
list_stage_presets = _schema.list_stage_presets
read_stage = _schema.read_stage
stage_digest = _schema.stage_digest
upstream_warnings = _schema.upstream_warnings
describe = _schema.describe
dump_stage = _schema.dump_stage
dump_composite = _schema.dump_composite
