"""NN orientation — the torch-FREE runtime (specs/11_nn_orientation.md).

A trained model SUGGESTS each frame's upright turn (relative to the analysis
export, which is always at the frame's base orientation). The debug UI shows it
as the frame's auto turn; your marking (Ctrl+] / Ctrl+[) overrides it, and a
turn darktable already shows (a previous apply, or your own darkroom turn) wins
over it. Apply writes what the screen shows.

HOW. The frame's positive — its params, inside its crop, downsampled in linear
light to a long side of LONG_SIDE px, rendered to 8-bit sRGB — is turned 0 / 90 /
180 / 270° clockwise. Each of the four VIEWS goes through a frozen ImageNet
backbone (MobileNet-v3-large; its feature maps averaged over a 2 x 2 grid) and a
logistic classifier that says how many clockwise quarters that view needs to be
upright. The four votes are combined (view r needs (h - r) quarters if the
export needs h), the roll-count PRIOR (how often the training frames needed each
turn) is added with a learned weight, and the most likely h is the suggestion.
Its probability is the confidence; below `flag_below` the UI flags the frame.

The backbone runs through OpenCV's dnn module from an ONNX file in
presets/backbones/ (tests/export_orientation_backbone.py wrote it, once); each
model records the file's SHA-256 and refuses another file. The classifier is a
StandardScaler + multinomial logistic regression (sklearn at training time,
numpy here). Training (tests/orientation_nn_train.py) needs no torch either: it
computes the features through the same cv2.dnn backbone, so held-out numbers are
production's numbers. Adopted models sit beside the orientation stage presets,
presets/stages/orientation/<name>/, and an orientation stage preset selects one
with ORIENTATION_NN_MODEL (tuning.py; "" = no suggestions).
"""

import hashlib
import json
import os
import sys
import threading
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import orientation as ori  # noqa: E402

# Bump when the rendered picture, the network input or the pooled features
# change: older models then refuse to load.
FEATURE_VERSION = 1
MODEL_KIND = "orientation_nn"

FEATURE_DIR = Path(__file__).resolve().parent
STAGE_DIR = FEATURE_DIR / "presets" / "stages" / "orientation"
BACKBONE_DIR = FEATURE_DIR / "presets" / "backbones"
CALIB_DIR = FEATURE_DIR / "tests" / "calibrations"
META_FILE = "model.json"
WEIGHTS_FILE = "weights.npz"
DEFAULT_BACKBONE = "mobilenet_v3_large_imagenet1k_v2"

LONG_SIDE = 384                      # the rendered positive's long side (px)
INPUT_SHORT, INPUT_LONG = 224, 320   # network input; landscape views are 320 wide
POOL_GRID = 2                        # feature maps averaged over a 2 x 2 grid
MEAN = np.array([0.485, 0.456, 0.406], np.float32)   # ImageNet normalization
STD = np.array([0.229, 0.224, 0.225], np.float32)
# view q (the picture turned q quarters clockwise) needs ANSWER[q] more quarters
# clockwise to be what it was
ANSWER = [(4 - q) % 4 for q in range(4)]


# ---------------------------------------------------------------------------
# The picture the model reads
# ---------------------------------------------------------------------------

def render_small(lin, params, crop_xywh, long_side=LONG_SIDE):
    """A frame's positive as the model reads it: the linear (vignette-
    corrected) export frame inside the normalized [x, y, w, h] crop,
    downsampled in LINEAR light to a long side of `long_side`, rendered with
    `params` to 8-bit sRGB (RGB). In the export's orientation."""
    import nega_model as nm
    h, w = lin.shape[:2]
    x, y, cw, ch = crop_xywh
    x0, y0 = int(round(x * w)), int(round(y * h))
    x1, y1 = int(round((x + cw) * w)), int(round((y + ch) * h))
    x0, y0 = max(0, min(x0, w - 2)), max(0, min(y0, h - 2))
    x1, y1 = max(x0 + 2, min(x1, w)), max(y0 + 2, min(y1, h))
    c = lin[y0:y1, x0:x1]
    s = long_side / max(c.shape[:2])
    size = (max(2, int(round(c.shape[1] * s))), max(2, int(round(c.shape[0] * s))))
    small = cv2.resize(np.ascontiguousarray(c), size, interpolation=cv2.INTER_AREA)
    return nm.render_negadoctor_srgb8(small, params)


def border_xywh(border, w, h):
    """A (l, t, r, b) margin border in px -> the normalized [x, y, w, h] crop."""
    l, t, r, b = (float(v) for v in border)
    return [l / w, t / h, (w - l - r) / w, (h - t - b) / h]


def views(img):
    """The picture turned 0 / 1 / 2 / 3 quarters clockwise (view q)."""
    return [np.ascontiguousarray(ori.turn_array(img, ori.QUARTERS[q]))
            for q in range(4)]


def to_input(img):
    """uint8 H x W x 3 RGB -> the network's float32 CHW input: resized to
    INPUT_LONG x INPUT_SHORT in the picture's own orientation (landscape or
    portrait), ImageNet-normalized."""
    h, w = img.shape[:2]
    dst = (INPUT_LONG, INPUT_SHORT) if w >= h else (INPUT_SHORT, INPUT_LONG)
    x = cv2.resize(np.ascontiguousarray(img), dst, interpolation=cv2.INTER_AREA)
    x = (x.astype(np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def adaptive_avg_pool(fm, g=POOL_GRID):
    """torch's adaptive_avg_pool2d(fm, g).flatten(1) in numpy: [N, C, H, W] ->
    [N, C * g * g]. Bin i of a side of length L spans floor(i L / g) ..
    ceil((i + 1) L / g) — overlapping when L isn't a multiple of g."""
    n, c, hh, ww = fm.shape

    def edges(length):
        return [(i * length // g, -(-(i + 1) * length // g)) for i in range(g)]
    out = np.empty((n, c, g, g), np.float64)
    for i, (h0, h1) in enumerate(edges(hh)):
        for j, (w0, w1) in enumerate(edges(ww)):
            out[:, :, i, j] = fm[:, :, h0:h1, w0:w1].mean(axis=(2, 3))
    return out.reshape(n, -1)


# ---------------------------------------------------------------------------
# The frozen backbone (cv2.dnn on the ONNX file)
# ---------------------------------------------------------------------------

def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Backbone:
    """The ONNX feature trunk run by cv2.dnn. A cv2.dnn net is not thread-safe,
    so forward passes are serialized (each uses OpenCV's own threads)."""

    def __init__(self, path):
        self.path = Path(path)
        self.net = cv2.dnn.readNetFromONNX(str(self.path))
        self.lock = threading.Lock()

    def feature_maps(self, x):
        """[N, 3, H, W] float32 -> [N, C, h, w] feature maps."""
        with self.lock:
            self.net.setInput(np.ascontiguousarray(x, np.float32))
            return np.array(self.net.forward(), copy=True)

    def features(self, imgs):
        """uint8 RGB pictures -> [n, C * POOL_GRID^2] pooled features. Pictures
        of one input shape go through in one batch."""
        xs = [to_input(im) for im in imgs]
        out = [None] * len(xs)
        by_shape = {}
        for i, x in enumerate(xs):
            by_shape.setdefault(x.shape, []).append(i)
        for idx in by_shape.values():
            f = adaptive_avg_pool(self.feature_maps(np.stack([xs[i] for i in idx])))
            for k, i in enumerate(idx):
                out[i] = f[k]
        return np.stack(out)

    def view_features(self, img):
        """[4, dim] features of the picture's four views (view q = turned q
        quarters clockwise)."""
        return self.features(views(img))


_BB_CACHE = {}
_BB_LOCK = threading.Lock()


def backbone_path(file):
    p = Path(file)
    return p if p.is_absolute() else BACKBONE_DIR / p


def get_backbone(file, sha256=None):
    """The backbone in presets/backbones/<file> (loaded once per process), after
    checking its SHA-256 against the one a model recorded."""
    p = backbone_path(file)
    if not p.is_file():
        raise FileNotFoundError(
            f"orientation backbone {p} is missing — it is part of the repo "
            "(presets/backbones/); tests/export_orientation_backbone.py made it")
    st = p.stat()
    key = (str(p.resolve()), st.st_mtime_ns, st.st_size)
    with _BB_LOCK:
        bb = _BB_CACHE.get(key)
        if bb is None:
            bb = Backbone(p)
            bb.sha256 = file_sha256(p)
            _BB_CACHE[key] = bb
    if sha256 and bb.sha256 != sha256:
        raise ValueError(
            f"orientation backbone {p.name} is not the file this model was trained "
            f"on (SHA-256 {bb.sha256[:12]}… vs {sha256[:12]}…) — retrain the model "
            "(calibration kind orientation_nn)")
    return bb


# ---------------------------------------------------------------------------
# The model: classifier + prior
# ---------------------------------------------------------------------------

def log_softmax(z):
    z = np.asarray(z, np.float64)
    m = z.max(axis=-1, keepdims=True)
    return z - m - np.log(np.exp(z - m).sum(axis=-1, keepdims=True))


def export_logp(P):
    """log p(the export needs h quarters clockwise), h = 0..3, from the
    classifier's log p over the export's four turns: P[r, a] = log p(view r
    needs a). View r is the export turned r more quarters, so it needs h - r;
    the four votes are averaged in log space, then normalized."""
    P = np.asarray(P, np.float64)
    lp = np.array([np.mean([P[r, (h - r) % 4] for r in range(4)]) for h in range(4)])
    return lp - np.logaddexp.reduce(lp)


def prior_logp(quarters, alpha=0.5):
    """log of the turn frequencies (0..3 quarters) of the training frames,
    smoothed by `alpha` per turn."""
    c = np.bincount(np.asarray(quarters, int), minlength=4).astype(float) + alpha
    return np.log(c / c.sum())


def resolve_model_dir(name_or_path):
    """A model NAME (folder under presets/stages/orientation/), a model folder,
    a calibration SESSION folder (its model/ subfolder) or a session's NAME ->
    the folder holding model.json + weights.npz."""
    s = str(name_or_path)
    p = Path(s)
    for cand in (p, p / "model", STAGE_DIR / s, CALIB_DIR / s / "model"):
        if (cand / META_FILE).is_file() and (cand / WEIGHTS_FILE).is_file():
            return cand
    raise FileNotFoundError(
        f"no NN orientation model at {s!r} (looked for {META_FILE} + {WEIGHTS_FILE} "
        f"in it, its model/ subfolder, {STAGE_DIR} and the calibration sessions)")


def model_meta(name_or_path):
    return json.loads((resolve_model_dir(name_or_path) / META_FILE)
                      .read_text(encoding="utf-8"))


def list_models():
    if not STAGE_DIR.is_dir():
        return []
    return sorted(p.name for p in STAGE_DIR.iterdir()
                  if (p / META_FILE).is_file() and (p / WEIGHTS_FILE).is_file())


class OrientationModel:
    """A trained orientation model: `meta` (model.json: the backbone file + its
    SHA-256, the prior + its weight, the flag threshold, provenance) + `weights`
    (the classifier: scaler mean / scale, coef [4, dim], intercept [4])."""

    def __init__(self, meta, weights, path=None):
        if meta.get("kind") != MODEL_KIND:
            raise ValueError(f"not an NN orientation model (kind {meta.get('kind')!r})")
        if int(meta.get("feature_version", -1)) != FEATURE_VERSION:
            raise ValueError(
                f"NN orientation model {path or ''} was trained with feature version "
                f"{meta.get('feature_version')}, this code has {FEATURE_VERSION} — "
                "retrain it (calibration kind orientation_nn)")
        self.meta = meta
        self.path = Path(path) if path else None
        self.weights = {k: np.asarray(v, np.float64) for k, v in weights.items()}
        self.prior = np.asarray(meta.get("prior_logp") or np.zeros(4), np.float64)
        self.prior_weight = float(meta.get("prior_weight", 0.0))
        self.flag_below = float(meta.get("flag_below", 0.0))

    @property
    def name(self):
        return self.path.name if self.path else "(unsaved)"

    @property
    def backbone(self):
        b = self.meta["backbone"]
        return get_backbone(b["file"], b.get("sha256"))

    @classmethod
    def load(cls, name_or_path):
        d = resolve_model_dir(name_or_path)
        meta = json.loads((d / META_FILE).read_text(encoding="utf-8"))
        with np.load(d / WEIGHTS_FILE) as z:
            weights = {k: z[k] for k in z.files}
        return cls(meta, weights, d)

    def save(self, path):
        d = Path(path)
        d.mkdir(parents=True, exist_ok=True)
        (d / META_FILE).write_text(json.dumps(self.meta, indent=2), encoding="utf-8")
        np.savez(d / WEIGHTS_FILE, **{k: np.asarray(v, np.float32)
                                      for k, v in self.weights.items()})
        self.path = d

    def view_logp(self, F):
        """[..., 4] log p(a view needs a quarters) of features [..., dim]."""
        w = self.weights
        x = (np.asarray(F, np.float64) - w["mean"]) / w["scale"]
        return log_softmax(x @ w["coef"].T + w["intercept"])

    def decide(self, lp_export, prior_weight=None):
        """(quarters h, probabilities p[4]) from the export's log p (+ the prior)."""
        wgt = self.prior_weight if prior_weight is None else prior_weight
        z = np.asarray(lp_export, np.float64) + wgt * self.prior
        p = np.exp(z - np.logaddexp.reduce(z))
        return int(np.argmax(p)), p

    def predict_features(self, F_views):
        """The suggestion for an export whose four turns have features
        F_views [4, dim] (row r = turned r quarters clockwise): {quarters, turn
        (an orientation code), p, conf, flag}."""
        h, p = self.decide(export_logp(self.view_logp(F_views)))
        conf = float(p[h])
        return {"quarters": h, "turn": int(ori.QUARTERS[h]),
                "p": [round(float(v), 4) for v in p], "conf": round(conf, 4),
                "flag": bool(conf < self.flag_below)}

    def predict_image(self, img):
        return self.predict_features(self.backbone.view_features(img))

    def predict_frame(self, lin, params, border):
        """The suggestion for an analysed frame: its positive (params inside the
        border) rendered small, as the model was trained on."""
        h, w = lin.shape[:2]
        return self.predict_image(render_small(lin, params, border_xywh(border, w, h)))


_CACHE = {}
_CACHE_LOCK = threading.Lock()


def get_model(name_or_path):
    """Load a model once per process (keyed by folder + file mtimes, so a
    retrained / re-adopted model is picked up without restarting); its backbone
    is checked on load."""
    d = resolve_model_dir(name_or_path)
    key = (str(d.resolve()), (d / META_FILE).stat().st_mtime_ns,
           (d / WEIGHTS_FILE).stat().st_mtime_ns)
    with _CACHE_LOCK:
        m = _CACHE.get(key)
        if m is None:
            m = OrientationModel.load(d)
            m.backbone                       # noqa: B018 — fail on load, not later
            _CACHE.clear()
            _CACHE[key] = m
        return m


# ---------------------------------------------------------------------------
# Training knobs of the calibration kind `orientation_nn` (the manager's "method
# parameters"; tests/orientation_nn_train.py reads them) + in-manager help.
# ---------------------------------------------------------------------------
# Defaults = the experiment of 2026-12-10 (12 rolls, 448 frames, held out):
# MobileNet-v3-large 2 x 2-pooled features, C 0.1, no mirrored training views.
TRAIN_DEFAULTS = {
    "base_preset": "",          # "" = the active preset (NEGA_PRESET / default)
    "C": 0.1,
    "mirrors": 1,
    "prior_alpha": 0.5,
    "flag_below": 0.9,
    "model": "",                # evaluate: the model to score ("" = the baseline)
}
METHOD_KEYS = {
    "train": [k for k in TRAIN_DEFAULTS if k != "model"],
    "evaluate": ["base_preset", "model", "flag_below"],
}
# the prior weight is picked from this grid (leave-one-roll-out inside the
# training rolls; ties go to the weight closest to 1 = plain Bayes)
PRIOR_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)


def method_params():
    return {m: [(k, type(TRAIN_DEFAULTS[k]), TRAIN_DEFAULTS[k]) for k in keys]
            for m, keys in METHOD_KEYS.items()}


def tolerance_fields():
    return []


GUIDE_FILE = FEATURE_DIR / "docs" / "calibration_orientation_nn.md"

METHOD_DOCS = {
    "train": (
        "TRAIN the classifier that suggests each frame's upright turn, from the "
        "frames of every roll whose orientation you reviewed (the picture you "
        "approved, turned upright, then turned 0 / 90 / 180 / 270° = four samples "
        "per frame). The backbone is a fixed ImageNet network; only the small "
        "classifier and the prior weight are learned (seconds, no GPU). Tick "
        "'cross-validate' for the honest test: one model per roll, trained WITHOUT "
        "that roll and scored on its frames, against the base preset's own "
        "suggestions (its model; none = every frame as exported) → the ADOPT / DON'T "
        "verdict. Tick 'cv final fit' to also train the model you can adopt (on "
        "ALL rolls), written to the session's model/ folder."),
    "evaluate": (
        "SCORE an existing orientation model without training ('model' = a name "
        "under presets/stages/orientation/, a model folder, or a calibration "
        "session). Main use: a NEW roll it never saw. Leave 'model' empty to "
        "score the base preset's own suggestions alone."),
}

KNOB_DOCS = {
    "base_preset": "Preset whose own orientation model (none = every frame as "
                   "exported) is the baseline the model must beat. The training pictures "
                   "are the ones you approved (their saved records), whatever "
                   "preset. Empty = 'default' (or $NEGA_PRESET) — NOT "
                   "presets/active.txt.",
    "C": "Inverse strength of the classifier's pull toward small weights "
         "(logistic regression C). Smaller = simpler.",
    "mirrors": "1 = train on each upright picture's four turns; 2 = also on its "
               "mirror image's (twice the samples; the experiment found no gain).",
    "prior_alpha": "Smoothing of the prior (the training frames' turn counts get "
                   "this added per turn), so a turn never seen keeps a small "
                   "chance.",
    "flag_below": "Frames whose suggestion is less sure than this probability are "
                  "flagged in the debug UI ('check orientation').",
    "model": "evaluate: the model to score — a name under presets/stages/"
             "orientation/, a model folder, or a calibration session. Empty = the "
             "baseline alone.",
}

TOGGLE_DOCS = {
    "cross_validate": "Leave-one-roll-out: train one model per roll WITHOUT that "
                      "roll and score its frames — the honest unseen-roll numbers "
                      "and the ADOPT / DON'T verdict (fewer wrong turns than the "
                      "baseline). Needs ≥2 rolls.",
    "cv_final_fit": "After the folds, also train the final model on ALL rolls and "
                    "write it to the session's model/ folder (Results → Adopt as "
                    "stage preset… installs it). Off = verdict only.",
}


def calibration_docs():
    """The `orientation_nn` entry of CalibrationAdapter.docs."""
    try:
        guide = GUIDE_FILE.read_text(encoding="utf-8")
    except OSError:
        guide = ""
    return {"methods": METHOD_DOCS, "knobs": KNOB_DOCS, "tolerances": {},
            "toggles": TOGGLE_DOCS, "guide": guide}
