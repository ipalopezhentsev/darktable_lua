"""NN inversion mode — the torch-FREE part of its definition (specs/07_nn_inversion.md):
which final params a model may correct (the correction catalog) and every
training knob's default. Kept apart from nn_model.py (which imports torch) so the
calibration manager can list the `inversion_nn` kind, its params table and its
method parameters — and the debug UI can list the adopted models — on a machine
WITHOUT the optional `nn` dependency group.
"""

import hashlib
import json
import os
from pathlib import Path

# Adopted models live WITH the presets they are offered next to: a model is a
# FOLDER presets/<name>/{model.json, weights.pt} beside the presets/*.json files
# (copy a calibration session's model/ folder there to use it). Listed in the
# debug UI's preset dropdown as  MODEL_LABEL_PREFIX + name.
PRESETS_DIR = Path(__file__).resolve().parent / "presets"
MODELS_DIR = PRESETS_DIR
MODEL_LABEL_PREFIX = "nn: "

# ---------------------------------------------------------------------------
# The correction catalog: which final params a model may correct, in what space,
# and by how much at most. `range` = [lo, hi] of the correction (it must contain
# 0 = keep the analytical value); the network output passes through tanh, so a
# correction never exceeds it. These are the defaults of the calibration kind
# `inversion_nn`'s params table; a config may select a subset / override ranges.
#   wbchroma  per-channel log-gain projected to zero-sum (2 DOF, like the wheels),
#             then re-normalized (wb_low max=1, wb_high min=1)
#   log       multiplicative: value * exp(delta)
#   add       additive: value + delta
# ---------------------------------------------------------------------------
PARAM_CATALOG = {
    "wb_low":    {"kind": "wbchroma", "range": [-0.5, 0.5],
                  "doc": "shadows wheel (wb_low): per-channel log-chroma "
                         "correction, zero-sum; ±0.5 ≈ ×1.65 on a channel"},
    "wb_high":   {"kind": "wbchroma", "range": [-0.5, 0.5],
                  "doc": "highlights wheel (wb_high): per-channel log-chroma "
                         "correction, zero-sum; ±0.5 ≈ ×1.65 on a channel"},
    "D_max":     {"kind": "log", "range": [-0.4, 0.4],
                  "doc": "D max: log-ratio correction (±0.4 ≈ ×1.5)"},
    "offset":    {"kind": "add", "range": [-0.15, 0.15],
                  "doc": "scan exposure bias (offset): additive correction"},
    "black":     {"kind": "add", "range": [-0.3, 0.3],
                  "doc": "paper black: additive correction"},
    "exposure":  {"kind": "log", "range": [-0.5, 0.5],
                  "doc": "print exposure: log-ratio correction (±0.5 ≈ ×1.65)"},
    "gamma":     {"kind": "log", "range": [-0.5, 0.5],
                  "doc": "paper grade (gamma): log-ratio correction "
                         "(±0.5 ≈ ×1.65)"},
    "soft_clip": {"kind": "add", "range": [-0.45, 0.25],
                  "doc": "paper gloss (soft_clip): additive correction"},
}
PARAM_ORDER = tuple(PARAM_CATALOG)


def param_spec(selection="all"):
    """Ordered correction spec [(name, kind, lo, hi), ...] from a config's
    `fit.params` ("all" or {name: {"range": [lo, hi]}})."""
    if selection in (None, "all", "*"):
        selection = {n: {} for n in PARAM_ORDER}
    unknown = set(selection) - set(PARAM_CATALOG)
    if unknown:
        raise ValueError(f"unknown NN-correctable params {sorted(unknown)} "
                         f"(known: {', '.join(PARAM_ORDER)})")
    out = []
    for name in PARAM_ORDER:
        if name not in selection:
            continue
        ov = selection[name] or {}
        lo, hi = ov.get("range", PARAM_CATALOG[name]["range"])
        if not (lo <= 0.0 <= hi):
            raise ValueError(f"{name}: correction range must contain 0, got "
                             f"[{lo}, {hi}] (0 = keep the analytical value)")
        out.append((name, PARAM_CATALOG[name]["kind"], float(lo), float(hi)))
    if not out:
        raise ValueError("no params selected for the NN to correct")
    return out


def n_outputs(spec):
    return sum(3 if kind == "wbchroma" else 1 for _n, kind, _lo, _hi in spec)


# ---------------------------------------------------------------------------
# Training knobs (the calibration manager's "method parameters"); a config's
# `fit` overrides any of them.
# ---------------------------------------------------------------------------
# Defaults = the regime picked by the 2026-11-29 leave-one-roll-out sweeps (4
# rolls, specs/07 "Results"): COMPACT features (the 101-dim density histograms
# made the network memorize the training rolls), one small hidden layer, a free
# global correction + a penalized per-frame deviation, short training, an
# ensemble of 5. The image embedding is OFF (it hurt on held-out rolls at this
# data size — re-test it as rolls accrue).
TRAIN_DEFAULTS = {
    "base_preset": "",          # "" = the active preset (NEGA_PRESET / default)
    "epochs": 80,
    "batch_frames": 16,
    "pixels_per_frame": 16384,
    "lr": 2e-3,
    "weight_decay": 0.1,
    "dropout": 0.3,
    "in_dropout": 0.2,
    "hidden": "32",
    "ensemble": 5,
    "agree_kappa": 1.0,
    "shrink": 0.5,              # penalty on the PER-FRAME deviation (not the
                                # free global correction = the head bias)
    "ema": 0.99,
    "warmup_frac": 0.05,
    "features": "analytic,render,roll",   # + "density" = 101 more dims (overfits)
    "embedding": "",            # "" = off; else a backbone (convnext_tiny, ...)
    "embed_dims": 16,
    "seed": 0,
    "device": "auto",
    "eval_every": 50,
    "model": "",                # evaluate: the model to score ("" = analytical)
    "oracle_steps": 400,
}

# The methods of the trainer kind and which knobs each one reads.
METHOD_KEYS = {
    "train": [k for k in TRAIN_DEFAULTS if k not in ("model", "oracle_steps")],
    "evaluate": ["base_preset", "model", "device"],
    "oracle": ["base_preset", "oracle_steps", "pixels_per_frame", "seed", "device"],
}

# Loss / clip options (the manager's "tolerances" panel; fit.tolerances).
# clip_max_frac None = the quality suite's CLIP_MAX_FRAC; clip_budget None = the
# base preset's PRINT_CLIP_BUDGET (both resolved in nn_train).
TOLERANCE_DEFAULTS = {
    "clip_max_frac": None, "w_total": 1.0, "w_luma": 0.5, "w_color": 0.5,
    "w_hi999": 0.25, "w_pixel": 0.0, "w_clip": 5.0, "clip_budget": None,
}


def method_params():
    """{method: [(name, type, default), ...]} for the calibration manager."""
    out = {}
    for m, keys in METHOD_KEYS.items():
        out[m] = [(k, type(TRAIN_DEFAULTS[k]), TRAIN_DEFAULTS[k]) for k in keys]
    return out


def tolerance_fields():
    return [(k, float) for k in TOLERANCE_DEFAULTS]


def fittable():
    """The params table rows of the `inversion_nn` kind."""
    return {n: {"range": list(c["range"]), "grid_step": "", "default": 0.0,
                "doc": c["doc"]}
            for n, c in PARAM_CATALOG.items()}


# ---------------------------------------------------------------------------
# Help shown IN the calibration manager (CalibrationAdapter.docs): the method
# descriptions under the method box, the tooltips of every knob / tolerance /
# toggle, and the kind's "Guide…" page (docs/calibration_inversion_nn.md).
# Keep them in step with the code (nn_train.py) when knobs change.
# ---------------------------------------------------------------------------
GUIDE_FILE = Path(__file__).resolve().parent / "docs" / "calibration_inversion_nn.md"

METHOD_DOCS = {
    "train": (
        "TRAIN a network that adds per-frame corrections on top of the base preset's "
        "analytical result, so the rendered histograms get closer to your edits. "
        "Tick 'cross-validate' for the honest test: one model per roll, trained "
        "WITHOUT that roll and scored on it → the ADOPT / DON'T verdict. Tick 'cv "
        "final fit' to also train the model you can adopt (on ALL rolls), written "
        "to the session's model/ folder. Without cross-validation the scores are "
        "in-sample and look ~2x better than reality."),
    "evaluate": (
        "SCORE an existing model without training anything ('model' = a name in "
        "presets/, a model folder, or a calibration session). Main use: run it on "
        "a NEW roll the model never saw — a true test of the model you actually "
        "use. On rolls it was trained on the numbers are flattering (in-sample). "
        "Leave 'model' empty to score the analytical base preset alone (the "
        "baseline). Uses the model's own frozen base-preset copy unless "
        "'base_preset' is set."),
    "oracle": (
        "DIAGNOSTIC, not a model: tunes every frame's corrections directly against "
        "that frame's OWN edit (it peeks at the answer). Shows the best result the "
        "correction ranges allow at all — the floor. The gap between a trained "
        "model and the oracle is what's not yet predictable from the image; a roll "
        "that's bad even here uses a look the corrections can't express."),
}

KNOB_DOCS = {
    "base_preset": "Tuning preset whose analytical result the corrections start "
                   "from (a presets/ name or a .json path). Empty = 'default' (or "
                   "$NEGA_PRESET) — NOT presets/active.txt. A trained model keeps "
                   "a frozen copy of it. evaluate: empty = the model's own copy.",
    "epochs": "Passes over the training frames. More fits the training rolls "
              "better but can memorize them — judge by the cross-validated score.",
    "batch_frames": "Frames per minibatch (each training step).",
    "pixels_per_frame": "Pixels sampled per frame per step for the histogram loss "
                        "(fresh random pixels every step = augmentation).",
    "lr": "Peak learning rate (AdamW; warm-up, then cosine decay).",
    "weight_decay": "AdamW weight decay on the network weights (not on the free "
                    "global correction) — a pull toward small weights against "
                    "overfitting.",
    "dropout": "Dropout on the hidden layer(s) during training (regularization).",
    "in_dropout": "Dropout on the INPUT features during training (regularization).",
    "hidden": "Hidden layer sizes, comma-separated ('32', '64,32'). Empty = no "
              "hidden layer (a linear model; with features 'none' a single "
              "global correction).",
    "ensemble": "Number of networks trained with different seeds; their "
                "corrections are averaged, and shrunk where they disagree.",
    "agree_kappa": "How strongly ensemble DISAGREEMENT shrinks a correction "
                   "toward 0 (s·m²/(m²+κ·var)). 0 = plain average.",
    "shrink": "Penalty on the PER-FRAME part of the correction (the shared global "
              "part is free). Higher = closer to one correction for all frames; "
              "lower = more per-frame freedom (more overfitting risk).",
    "ema": "Exponential moving average of the weights (the averaged weights are "
           "the ones used) — smooths out noisy last steps. 0 = off.",
    "warmup_frac": "Fraction of all steps spent ramping the learning rate up.",
    "features": "Input feature groups, comma-separated: analytic (the analytical "
                "params), render (stats of the analytical render), roll (roll-wide "
                "context), density (101-dim density histograms — overfit at 4 "
                "rolls). 'none' = no inputs (global correction only).",
    "embedding": "Optional frozen image encoder on the analytical POSITIVE "
                 "thumbnail: convnext_tiny / resnet50 / efficientnet_b0; empty = "
                 "off. It hurt on held-out rolls at 4 rolls — re-test as rolls "
                 "accrue (config inversion_nn_cv_embedding).",
    "embed_dims": "PCA dimensions the image embedding is reduced to (fitted on the "
                  "training rolls only).",
    "seed": "Random seed (initialization, pixel sampling, augmentation). Seed-to-"
            "seed noise is about ±0.0013 on the mean held-out change.",
    "device": "auto (GPU if available) / cuda / cpu.",
    "eval_every": "Log progress every N epochs (with cross-validation also the "
                  "held-out score). Diagnostic only — doesn't change the result.",
    "model": "evaluate: the model to score — a name in presets/, a model folder, "
             "or a calibration session folder. Empty = score the analytical base "
             "preset alone.",
    "oracle_steps": "Optimizer steps per frame for the oracle (more = closer to "
                    "the true floor).",
}

TOLERANCE_DOCS = {
    "clip_max_frac": "Hard per-frame clipping budget used in SCORING: a frame "
                     "whose render clips more is 'over clip'. ADOPT needs 0 new "
                     "over-clip frames. Empty = the quality suite's limit.",
    "w_total": "Loss weight: the overall histogram distance (the inversion "
               "metric itself).",
    "w_luma": "Loss weight: brightness-histogram distance.",
    "w_color": "Loss weight: colour cast beyond the common shift.",
    "w_hi999": "Loss weight: highlight point (99.9th percentile of luma).",
    "w_pixel": "Loss weight: per-pixel difference to your edit's render (same "
               "pixels). 0 = off (histogram-only, as you asked for).",
    "w_clip": "Loss weight: soft penalty for clipping above 'clip_budget' during "
              "training.",
    "clip_budget": "Clipping fraction the training penalty starts at. Empty = the "
                   "base preset's PRINT_CLIP_BUDGET.",
}

TOGGLE_DOCS = {
    "cross_validate": "Leave-one-roll-out: train one model per roll WITHOUT that "
                      "roll and score it there — the honest unseen-roll numbers "
                      "and the ADOPT / DON'T verdict (better on ≥¾ of the rolls, "
                      "0 new clipping frames). Needs ≥2 rolls.",
    "cv_final_fit": "After the folds, also train the final model on ALL rolls and "
                    "write it to the session's model/ folder (copy that folder to "
                    "presets/<name>/ to use it). Off = verdict only.",
}


def calibration_docs():
    """The `inversion_nn` entry of CalibrationAdapter.docs."""
    try:
        guide = GUIDE_FILE.read_text(encoding="utf-8")
    except OSError:
        guide = ""
    return {"methods": METHOD_DOCS, "knobs": KNOB_DOCS,
            "tolerances": TOLERANCE_DOCS, "toggles": TOGGLE_DOCS, "guide": guide}


# ---------------------------------------------------------------------------
# Adopted-model discovery (filesystem only)
# ---------------------------------------------------------------------------

def list_models():
    """Names of the adopted models: the folders under presets/ holding
    model.json + weights.pt (the presets themselves are the *.json files)."""
    if not MODELS_DIR.is_dir():
        return []
    return sorted(p.name for p in MODELS_DIR.iterdir()
                  if (p / "model.json").is_file() and (p / "weights.pt").is_file())


def resolve_model_dir(name_or_path):
    """A model NAME (folder under presets/), a model folder path, or a calibration
    SESSION folder (its model/ subfolder) -> the folder holding model.json."""
    p = Path(str(name_or_path))
    for cand in (p, p / "model", MODELS_DIR / str(name_or_path)):
        if (cand / "model.json").is_file():
            return cand
    raise FileNotFoundError(f"no NN model at {name_or_path!r} (looked for "
                            f"model.json in it, its model/ subfolder, and "
                            f"{MODELS_DIR})")


def model_meta(name_or_path):
    """The model's model.json (base preset, corrected params, provenance)."""
    return json.loads((resolve_model_dir(name_or_path) / "model.json").read_text())


def model_label(name):
    return f"{MODEL_LABEL_PREFIX}{name}"


# ---------------------------------------------------------------------------
# A model is corrections ON TOP of its base preset's analytical result — learned
# for those exact values. So training stores a FROZEN COPY of the base preset in
# the model folder (BASE_SNAPSHOT) and the model always runs on that copy:
# editing or deleting the parent preset can't change or break it. The parent's
# name stays in model.json (`base_preset`) as provenance. A model trained before
# copies were taken has none and runs on the parent preset by name (legacy).
# ---------------------------------------------------------------------------
BASE_SNAPSHOT = "base_preset.json"


def preset_file(preset):
    """presets/NAME.json for a bare name; a value with a path separator or a
    .json suffix is a path, used verbatim (tuning.preset_path's rule, without
    importing tuning — this module stays import-light)."""
    s = str(preset)
    if os.sep in s or (os.altsep and os.altsep in s) or s.endswith(".json"):
        return Path(s)
    return PRESETS_DIR / f"{s}.json"


def preset_digest(preset):
    """Fingerprint of a tuning preset's resolved VALUES: tells whether a parent
    preset still equals a model's frozen copy. Computed on the LOADED constants,
    not the file text, so a layout change — a staged preset referencing
    presets/stages/ files instead of inline values, a constant added later with
    its default — doesn't count as a change. None when the file doesn't exist;
    an unloadable file falls back to its canonical raw JSON."""
    p = preset_file(preset)
    if not p.is_file():
        return None
    try:
        import tuning   # light (schema only); kept lazy so this module stays import-light
        values = tuning.to_mapping(tuning.load(str(p)))
    except Exception:   # noqa: BLE001 — still give a fingerprint of a broken file
        values = json.loads(p.read_text(encoding="utf-8"))
    canon = json.dumps(values, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]


def base_source(name_or_path):
    """The preset a model's analysis runs on, as a tuning.load selector: its
    frozen copy <model>/base_preset.json, or — legacy model without one — the
    parent preset's name."""
    d = resolve_model_dir(name_or_path)
    snap = d / BASE_SNAPSHOT
    if snap.is_file():
        return str(snap)
    return model_meta(d).get("base_preset") or ""


def base_status(name_or_path):
    """How a model relates to its parent preset:
      parent        the preset its base copy corresponds to: the preset it was
                    trained on, or — for a REBASED model (model.json `rebased`:
                    its base copy was later swapped, e.g. onto another crop
                    stage) — the preset that copy now equals
      trained_on    the preset it was trained on (provenance)
      rebased       model.json's `rebased` record, or None
      frozen        True = it runs on its own copy (parent edits can't touch it)
      parent_state  "same" | "changed" (the parent was edited since training) |
                    "missing" (the parent was deleted). For a legacy model
                    without a copy only "missing" is detectable.
      usable        False only for a legacy model whose parent is gone."""
    d = resolve_model_dir(name_or_path)
    meta = model_meta(d)
    rebased = meta.get("rebased") or None
    trained_on = meta.get("base_preset") or ""
    parent = (rebased or {}).get("base_preset") or trained_on
    snap = d / BASE_SNAPSHOT
    frozen = snap.is_file()
    if not parent or not preset_file(parent).is_file():
        state = "missing"
    elif frozen and preset_digest(parent) != preset_digest(snap):
        state = "changed"
    else:
        state = "same"
    return {"parent": parent, "frozen": frozen, "parent_state": state,
            "usable": frozen or state != "missing", "trained_on": trained_on,
            "rebased": rebased}


def label_to_model(label):
    """'nn: NAME' -> NAME; anything else (a tuning preset name) -> None."""
    if label and str(label).startswith(MODEL_LABEL_PREFIX):
        return str(label)[len(MODEL_LABEL_PREFIX):].strip() or None
    return None
