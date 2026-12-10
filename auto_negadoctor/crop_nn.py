"""NN crop stage — the torch-FREE runtime (specs/08_nn_crop.md).

A trained model finds the content crop (the analytical crop it replaced was
removed 2026-12-04) with a per-edge prediction learned from the hand-drawn
crops. For each of the four
frame edges it reads a 1-D PROFILE — statistics of every scan line, from the frame
edge inward — and a small dilated 1-D CNN turns it into a probability
distribution over where the content starts. The crop margin is a QUANTILE of that
distribution, chosen so that leaving holder inside the crop costs W times more
than cutting the same amount of picture (the `crop` kind's containment_weight):
the Bayes-optimal margin for that asymmetric loss is the W/(1+W) quantile.

This module needs only numpy/OpenCV/scipy: the network is a few dozen small
matrices, so inference is a numpy forward pass over weights exported from the
torch trainer (`tests/crop_nn_train.py`). darktable runs therefore work WITHOUT
the optional `nn` dependency group; only training needs torch.

Resolution independence: every frame is resampled so its SHORT side is
CANON_SHORT px before the profiles are taken, so one profile bin is always 1/1000
of the short side whatever the export width, and margins come back as fractions.

Where models live: a model is a FOLDER (model.json + weights.npz). Adopted ones sit
beside the crop stage presets, presets/stages/crop/<name>/, and a crop stage preset
selects one with its `CROP_NN_MODEL` constant (tuning.py; "" = no crop model:
such a roll fails).
"""

import json
import threading
from pathlib import Path

import cv2
import numpy as np
from scipy.special import erf

# Bump when the PROFILE FEATURES change (the channel list / thresholds / the
# canonical scale): older models then refuse to load (retrain them).
FEATURE_VERSION = 1

CANON_SHORT = 1000        # profile bins per short side of the frame
DEPTH_FRAC = 0.6          # each profile reaches this far in (frac of the
                          # perpendicular dimension; a wide rebate fills ~half)
MAX_BINS = 900            # hard cap on profile length (3:2 frames need 900)
_THR = 1e-6

# per-line threshold features: the fraction of the line's pixels past each one
DMAX_T = (-0.1, -0.03, 0.0, 0.03, 0.06, 0.1, 0.15, 0.22, 0.3, 0.45, 0.7, 1.0, 1.5)
DMINP_T = (-0.1, -0.05, -0.02)
LREL_T = (0.6, 0.9, 1.2, 1.5, 2.0)
HUE_T = (0.01, 0.02, 0.03, 0.05, 0.08, 0.12)
LREL_Q = (10, 50, 90)

EDGES = ("left", "top", "right", "bottom")
N_LINE = (len(DMAX_T) + len(DMINP_T) + len(LREL_T) + len(HUE_T) + 1 + 3 + 2
          + len(LREL_Q))
# full line + its central half, shadow cue, band hue, 3 band means, 2 depth codes
N_PROFILE = 2 * N_LINE + 1 + 1 + 3 + 2
N_INPUT = N_PROFILE + len(EDGES)          # + edge one-hot

_I_LREL_MEAN = N_LINE - len(LREL_Q) - 2   # index of the line-mean lrel channel
_I_HUE03 = len(DMAX_T) + len(DMINP_T) + len(LREL_T) + 2
_I_DMAX01 = 5
_I_LREL12 = len(DMAX_T) + len(DMINP_T) + 2

# MONO models (model.json "mono": true; trainer knob `mono`) read every frame in
# GREY: the profiles are taken on the frame's channel mean against the base's
# channel mean (edge_profiles(..., mono=True)), identically at training and at
# run time. The hue rows are then constant and max-channel = min-channel density,
# so a colour frame looks exactly like a black & white one does — the network
# crops from density / leak / holder / shadow alone, and B&W rolls are in its
# input distribution. (A colour model reads a B&W roll's grey base hue as
# "rebate everywhere", and its max/min-channel density cues shift with colour.)

STAGE_DIR = Path(__file__).resolve().parent / "presets" / "stages" / "crop"
CALIB_DIR = Path(__file__).resolve().parent / "tests" / "calibrations"
META_FILE = "model.json"
WEIGHTS_FILE = "weights.npz"
MODEL_KIND = "crop_nn"

# ---------------------------------------------------------------------------
# Training knobs of the calibration kind `crop_nn` (the manager's "method
# parameters"; tests/crop_nn_train.py reads them). Torch-free so the manager can
# show them without the `nn` group. Defaults = the leave-one-roll-out sweep of
# 2026-11-30 (specs/08 "Results").
# ---------------------------------------------------------------------------
TRAIN_DEFAULTS = {
    "base_preset": "",          # "" = the active preset (NEGA_PRESET / default)
    "epochs": 200,
    "batch_edges": 64,
    "lr": 2e-3,
    "weight_decay": 1e-3,
    "dropout": 0.1,
    "channels": 32,
    "dilations": "1,2,4,8,16,32,1",
    "groups": 4,
    "sigma_bins": 2.0,
    "ensemble": 5,
    "jitter_views": 2,
    "wide_guard": 1,
    "wide_guard_min_p": 0.05,
    "mono": 0,                  # 1 = reads frames in grey (B&W-capable model)
    "seed": 0,
    "device": "auto",
    "model": "",                # evaluate: the model to score ("" = the baseline)
    "session": "",              # refold: the session whose fold models to rebuild
}
METHOD_KEYS = {
    "train": [k for k in TRAIN_DEFAULTS if k not in ("model", "session")],
    "evaluate": ["base_preset", "model", "jitter_views", "wide_guard",
                 "wide_guard_min_p"],
    "refold": ["base_preset", "session"],
}
# The decision (fit.tolerances): containment_weight W = how much worse leaving
# holder in is than cutting the same area of picture (the crop kind's soft
# containment; better_crop was fitted with 5); quantile "" = W/(1+W).
TOLERANCE_DEFAULTS = {"containment_weight": 5.0, "quantile": None}


def method_params():
    return {m: [(k, type(TRAIN_DEFAULTS[k]), TRAIN_DEFAULTS[k]) for k in keys]
            for m, keys in METHOD_KEYS.items()}


def tolerance_fields():
    return [(k, float) for k in TOLERANCE_DEFAULTS]


GUIDE_FILE = Path(__file__).resolve().parent / "docs" / "calibration_crop_nn.md"

METHOD_DOCS = {
    "train": (
        "TRAIN the crop network on your hand-drawn crops. Tick 'cross-validate' "
        "for the honest test: one model per roll, trained WITHOUT that roll and "
        "scored on it against the base preset's own crop (its model, or no "
        "crop where it names none) → the ADOPT / DON'T verdict (a mono "
        "model: on the B&W rolls). Tick 'cv final fit' to also train the model you "
        "can adopt "
        "(on ALL rolls), written to the session's model/ folder. Without "
        "cross-validation the scores are in-sample and flattering."),
    "evaluate": (
        "SCORE an existing crop model without training ('model' = a name under "
        "presets/stages/crop/, a model folder, or a calibration session). Main "
        "use: a NEW roll the model never saw. Leave 'model' empty to score the "
        "base preset's own crop alone (the baseline). Needs no torch."),
    "refold": (
        "REBUILD the fold models of an older cross-validated session ('session' "
        "= its folder name), so verdicts can score that session's model HELD OUT "
        "on your CURRENT ground truth (§). Sessions since 2026-12-10 keep their "
        "fold models; older ones don't. It re-runs the session's "
        "leave-one-roll-out with its own options and base preset on the ground "
        "truth AS IT WAS when the session started (GT sessions saved later are "
        "left out), checks it against the ground-truth digests the session "
        "recorded, and keeps the fold models; no final model is trained. Takes "
        "about as long as the session's cross-validation."),
}

KNOB_DOCS = {
    "session": ("refold: the calibration session (folder name under "
                "tests/calibrations/) whose fold models to rebuild — the session "
                "the base preset's model was trained in."),
    "base_preset": "Preset whose vignette + film base the profiles are measured "
                   "on, and whose own crop (its model, or no crop) is "
                   "the baseline. Empty = "
                   "'default' (or $NEGA_PRESET) — NOT presets/active.txt.",
    "epochs": "Passes over the training edges. More fits the training rolls "
              "better but can memorize them — judge by the cross-validated score.",
    "batch_edges": "Edge profiles per minibatch (4 per frame).",
    "lr": "Peak learning rate (AdamW, one-cycle schedule).",
    "weight_decay": "AdamW weight decay — a pull toward small weights.",
    "dropout": "Dropout inside every residual block during training.",
    "channels": "Width of the network (feature channels per bin).",
    "dilations": "One residual block per entry: how far apart (in bins = 0.1% of "
                 "the short side) its k=3 convolution looks. Their sum sets how "
                 "much context each bin sees (default ±127 bins ≈ 13%).",
    "groups": "GroupNorm groups (must divide 'channels').",
    "sigma_bins": "Width of the target around your crop line, in bins (0.1% of "
                  "the short side) — how precise the network is asked to be. "
                  "Smaller = sharper but noisier; 2 won the sweep (1 and 4 lost).",
    "ensemble": "Networks trained with different seeds; their distributions are "
                "averaged (smoother, better-calibrated quantiles).",
    "jitter_views": "Extra copies of every training frame with the film base "
                    "perturbed ±0.03 D per channel — the crop line doesn't move "
                    "when the base estimate is slightly off. 0 = off.",
    "wide_guard": "1 = the model's own WIDE-rebate check (crop_nn.wide_rebate): "
                  "a deliberately scanned half-frame rebate — one example in 150 "
                  "frames, too rare to learn — is found as a solid base-coloured "
                  "band past the holder, and its end becomes the crop line IF the "
                  "network supports it (see wide_guard_min_p). Colour models only. "
                  "0 = network only.",
    "wide_guard_min_p": "The wide-rebate check only moves the line to the band's "
                        "end when the network gives at least this much "
                        "probability to the content starting at or past it. A "
                        "real wide rebate leaves a mode there (0.53 on the "
                        "held-out example).",
    "mono": "1 = a MONO model: it reads every frame in grey (the channel mean, "
            "against the film base's channel mean), in training and at run "
            "time, so it crops from density / leak / holder / shadow alone. "
            "Such a model also crops BLACK & WHITE rolls (B&W rolls then join "
            "its training data); a colour model (0) reads a B&W roll's grey "
            "base as 'rebate everywhere', so B&W runs never use it.",
    "seed": "Random seed (initialization, batches).",
    "device": "auto (GPU if available) / cuda / cpu. Inference is always numpy.",
    "model": "evaluate: the model to score — a name under presets/stages/crop/, "
             "a model folder, or a calibration session. Empty = the baseline "
             "crop alone.",
}

TOLERANCE_DOCS = {
    "containment_weight": "W: leaving holder/rebate INSIDE the crop costs W times "
                          "more than cutting the same area of picture. Sets the "
                          "objective (over-trim + W·under-trim, the crop kind's "
                          "soft containment) AND the crop line: the margin is "
                          "the W/(1+W) quantile of the network's distribution "
                          "(W 5 → 0.833: inward when unsure). better_crop was "
                          "fitted with W 5.",
    "quantile": "Override the margin quantile directly (0.5 = the most likely "
                "line; higher = further inward). Empty = W/(1+W).",
}

TOGGLE_DOCS = {
    "cross_validate": "Leave-one-roll-out: train one model per roll WITHOUT that "
                      "roll and score it there — the honest unseen-roll numbers "
                      "and the ADOPT / DON'T verdict (better than the baseline "
                      "crop on ≥¾ of the rolls and in total; a mono model: on the "
                      "B&W rolls). Needs ≥2 rolls.",
    "cv_final_fit": "After the folds, also train the final model on ALL rolls and "
                    "write it to the session's model/ folder (Results → Adopt as "
                    "stage preset… installs it). Off = verdict only.",
}


def calibration_docs():
    """The `crop_nn` entry of CalibrationAdapter.docs."""
    try:
        guide = GUIDE_FILE.read_text(encoding="utf-8")
    except OSError:
        guide = ""
    return {"methods": METHOD_DOCS, "knobs": KNOB_DOCS,
            "tolerances": TOLERANCE_DOCS, "toggles": TOGGLE_DOCS, "guide": guide}


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def canonical(lin):
    """The frame resampled (area) so its short side is CANON_SHORT px."""
    h, w = lin.shape[:2]
    s = CANON_SHORT / float(min(h, w))
    size = (max(1, int(round(w * s))), max(1, int(round(h * s))))
    return cv2.resize(np.asarray(lin, dtype=np.float32), size,
                      interpolation=cv2.INTER_AREA)


def _pixel_maps(lin, dmin):
    lin = np.maximum(lin, _THR)
    dmin = np.maximum(np.asarray(dmin, dtype=np.float32), _THR)
    dens = np.log10(dmin[None, None, :] / lin)                 # density above base
    lrel = np.log10(float(dmin.mean()) / lin.mean(axis=2))     # luma density
    base_hue = dmin / float(dmin.sum())
    hue = np.abs(lin / lin.sum(axis=2, keepdims=True) - base_hue).sum(axis=2)
    return dens, lrel, hue, base_hue


def _line_feats(dens, lrel, hue):
    """dens (D, N, 3), lrel / hue (D, N) -> (N_LINE, D): statistics of each of the
    D scan lines (axis 1 runs along a line)."""
    dmax = dens.max(axis=2)
    dminp = dens.min(axis=2)
    f = [(dmax < t).mean(axis=1) for t in DMAX_T]
    f += [(dminp < t).mean(axis=1) for t in DMINP_T]          # leak (brighter than base)
    f += [(lrel > t).mean(axis=1) for t in LREL_T]            # dark (holder)
    f += [(hue < t).mean(axis=1) for t in HUE_T]              # base-coloured
    f.append(((hue < 0.03) & (dmax < 0.35) & (lrel < 1.2)).mean(axis=1))
    f += [dens[..., c].mean(axis=1) for c in range(3)]
    f.append(lrel.mean(axis=1))
    f.append(lrel.std(axis=1))
    f += list(np.percentile(lrel, LREL_Q, axis=1))
    return np.stack(f).astype(np.float32)


def _strip(arr, e, depth):
    """The first `depth` scan lines from edge e, as (depth, line_len, ...): lines
    are columns for left/right, rows for top/bottom; index 0 = at the edge."""
    if e == 0:
        return np.swapaxes(arr[:, :depth], 0, 1)
    if e == 2:
        return np.swapaxes(arr[:, ::-1][:, :depth], 0, 1)
    if e == 1:
        return arr[:depth]
    return arr[::-1][:depth]


def edge_depths(hc, wc):
    """Profile length per edge for a canonical frame of hc x wc px."""
    dl = min(MAX_BINS, int(wc * DEPTH_FRAC))
    dt = min(MAX_BINS, int(hc * DEPTH_FRAC))
    return (dl, dt, dl, dt)


def edge_profiles(lin, dmin, mono=False):
    """The four edge profiles of a frame: `lin` = the vignette-corrected linear
    buffer (any resolution), `dmin` = the frame's film base. Returns
    (profiles, (hc, wc)) — profiles[e] is (N_PROFILE, L_e) float32, bin 0 at the
    frame edge — and the canonical frame size the bins index. mono=True: on the
    frame's channel mean against the base's channel mean (a MONO model's input;
    the area resample is linear, so greying after it is the same as before)."""
    can = canonical(lin)
    if mono:
        can = np.repeat(can.mean(axis=2, keepdims=True), 3, axis=2)
        dmin = np.full(3, float(np.mean(np.asarray(dmin, np.float64)[:3])),
                       np.float32)
    hc, wc = can.shape[:2]
    dens, lrel, hue, base_hue = _pixel_maps(can, dmin)
    col_ref = float(np.median(lrel.mean(axis=0)[wc // 4: 3 * wc // 4]))
    row_ref = float(np.median(lrel.mean(axis=1)[hc // 4: 3 * hc // 4]))
    out = []
    for e, depth in enumerate(edge_depths(hc, wc)):
        dd, ll, hh = (_strip(a, e, depth) for a in (dens, lrel, hue))
        rgb = _strip(can, e, depth)
        n = ll.shape[1]
        a, b = n // 4, 3 * n // 4
        full = _line_feats(dd, ll, hh)
        cen = _line_feats(dd[:, a:b], ll[:, a:b], hh[:, a:b])
        ref = col_ref if e in (0, 2) else row_ref
        shadow = full[_I_LREL_MEAN] - ref                     # holder-shadow cue
        # band statistics from the edge to each depth (the old analytical crop's
        # wide-rebate guard in learnable form: is everything up to here base?)
        cs = np.cumsum(rgb.sum(axis=1, dtype=np.float64), axis=0)
        chroma = cs / np.maximum(cs.sum(axis=1, keepdims=True), _THR)
        band_hue = np.abs(chroma - base_hue[None]).sum(axis=1)
        idx = np.arange(1, depth + 1, dtype=np.float32)
        cum = np.cumsum(full[[_I_HUE03, _I_DMAX01, _I_LREL12]], axis=1) / idx
        pos = np.stack([idx / float(CANON_SHORT), np.log1p(idx) / 7.0])
        out.append(np.concatenate([full, cen, shadow[None], band_hue[None], cum, pos])
                   .astype(np.float32))
    return out, (hc, wc)


def edge_input(profile, e):
    """Profile + the edge one-hot -> the network input (N_INPUT, L)."""
    oh = np.zeros((len(EDGES), profile.shape[1]), dtype=np.float32)
    oh[e] = 1.0
    return np.concatenate([profile, oh])


# ---------------------------------------------------------------------------
# The network, numpy forward (mirror of tests/crop_nn_train.EdgeNet)
# ---------------------------------------------------------------------------
# input 1x1 conv -> residual blocks [GroupNorm, GELU, dilated k=3 conv, GroupNorm,
# GELU, 1x1 conv] -> 1x1 conv to one logit per bin. Positions past the profile's
# end are ZERO for every conv (the trainer masks them identically).

def _group_norm(h, gamma, beta, groups, eps=1e-5):
    c, n = h.shape
    g = h.reshape(groups, c // groups * n)
    mean = g.mean(axis=1, keepdims=True)
    var = g.var(axis=1, keepdims=True)
    g = (g - mean) / np.sqrt(var + eps)
    return g.reshape(c, n) * gamma[:, None] + beta[:, None]


def _gelu(x):
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def _conv3(h, w, b, d):
    """Dilated k=3 conv with zero padding: w (out, in, 3)."""
    n = h.shape[1]
    pad = np.zeros((h.shape[0], d), dtype=h.dtype)
    hp = np.concatenate([pad, h, pad], axis=1)
    return (w[:, :, 0] @ hp[:, :n] + w[:, :, 1] @ h + w[:, :, 2] @ hp[:, 2 * d:]
            + b[:, None])


def forward(weights, prefix, arch, x):
    """Logits (L,) of ensemble member `prefix` on a standardized input (C, L)."""
    W = weights
    h = W[f"{prefix}inp.w"] @ x + W[f"{prefix}inp.b"][:, None]
    g = arch["groups"]
    for i, d in enumerate(arch["dilations"]):
        p = f"{prefix}b{i}."
        z = _gelu(_group_norm(h, W[p + "n1.g"], W[p + "n1.b"], g))
        z = _conv3(z, W[p + "c1.w"], W[p + "c1.b"], int(d))
        z = _gelu(_group_norm(z, W[p + "n2.g"], W[p + "n2.b"], g))
        h = h + W[p + "c2.w"] @ z + W[p + "c2.b"][:, None]
    return (W[f"{prefix}out.w"] @ h + W[f"{prefix}out.b"][:, None])[0]


def _softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def quantile_bin(p, q):
    """Continuous bin coordinate where the CDF of `p` reaches q (bin i covers
    [i - 0.5, i + 0.5)); linear inside the bin."""
    c = np.cumsum(p)
    i = int(np.searchsorted(c, q))
    i = min(i, len(p) - 1)
    lo = c[i - 1] if i > 0 else 0.0
    frac = (q - lo) / max(c[i] - lo, 1e-12)
    return float(np.clip(i - 0.5 + frac, 0.0, len(p)))


# ---------------------------------------------------------------------------
# Model I/O + prediction
# ---------------------------------------------------------------------------

def resolve_model_dir(name_or_path):
    """A model NAME (folder under presets/stages/crop/), a model folder, a
    calibration SESSION folder (its model/ subfolder) or a session's NAME (a
    session's fitted_stage.json points at its own model this way until the stage
    is adopted) -> the folder holding model.json."""
    s = str(name_or_path)
    p = Path(s)
    for cand in (p, p / "model", STAGE_DIR / s, CALIB_DIR / s / "model"):
        if (cand / META_FILE).is_file() and (cand / WEIGHTS_FILE).is_file():
            return cand
    raise FileNotFoundError(
        f"no NN crop model at {s!r} (looked for {META_FILE} + {WEIGHTS_FILE} in "
        f"it, its model/ subfolder, {STAGE_DIR} and the calibration sessions)")


def model_meta(name_or_path):
    return json.loads((resolve_model_dir(name_or_path) / META_FILE)
                      .read_text(encoding="utf-8"))


def list_models():
    """Adopted crop models: folders under presets/stages/crop/ holding a model."""
    if not STAGE_DIR.is_dir():
        return []
    return sorted(p.name for p in STAGE_DIR.iterdir()
                  if (p / META_FILE).is_file() and (p / WEIGHTS_FILE).is_file())


class CropModel:
    """A trained crop model: `meta` (model.json) + `weights` (name -> ndarray)."""

    def __init__(self, meta, weights, path=None):
        if meta.get("kind") != MODEL_KIND:
            raise ValueError(f"not an NN crop model (kind {meta.get('kind')!r})")
        if int(meta.get("feature_version", -1)) != FEATURE_VERSION:
            raise ValueError(
                f"NN crop model {path or ''} was trained with feature version "
                f"{meta.get('feature_version')}, this code has {FEATURE_VERSION} "
                "— retrain it (calibration kind crop_nn)")
        self.meta = meta
        self.weights = weights
        self.path = Path(path) if path else None
        self.arch = meta["arch"]
        self.members = int(meta["members"])
        self.mono = bool(meta.get("mono", False))
        self.mu = np.asarray(weights["mu"], dtype=np.float32)[:, None]
        self.sd = np.asarray(weights["sd"], dtype=np.float32)[:, None]

    @property
    def name(self):
        return self.path.name if self.path else "(unsaved)"

    @property
    def quantile(self):
        return float(self.meta["quantile"])

    @classmethod
    def load(cls, name_or_path):
        d = resolve_model_dir(name_or_path)
        meta = json.loads((d / META_FILE).read_text(encoding="utf-8"))
        with np.load(d / WEIGHTS_FILE) as z:
            weights = {k: z[k].astype(np.float32) for k in z.files}
        return cls(meta, weights, d)

    def save(self, path):
        d = Path(path)
        d.mkdir(parents=True, exist_ok=True)
        (d / META_FILE).write_text(json.dumps(self.meta, indent=2), encoding="utf-8")
        np.savez(d / WEIGHTS_FILE, **self.weights)
        self.path = d

    def distributions(self, profiles):
        """The ensemble-mean probability over bins for each edge profile."""
        out = []
        for e, prof in enumerate(profiles):
            x = (edge_input(prof, e) - self.mu) / self.sd
            ps = [_softmax(forward(self.weights, f"m{m}.", self.arch, x))
                  for m in range(self.members)]
            out.append(np.mean(ps, axis=0))
        return out

    def prepare(self, lin, dmin):
        """A frame's crop inputs (frame-parallel): its edge profiles, their
        distributions, the canonical size and the frame's (h, w) — an item of
        decide_roll."""
        profiles, canon = edge_profiles(lin, dmin, mono=self.mono)
        return {"dists": self.distributions(profiles), "profiles": profiles,
                "canon": canon, "dims_hw": tuple(lin.shape[:2])}

    def decide_roll(self, items, quantile=None):
        """The crops of a ROLL's frames from their prepare() items (see the
        module-level decide_roll). -> [(border or None, info)]."""
        out = decide_roll(items, self.quantile if quantile is None else quantile,
                          float(self.meta.get("wide_guard_min_p", 0.05)),
                          use_wide=bool(self.meta.get("wide_guard", True))
                          and not self.mono)
        for _b, info in out:
            info["model"] = self.name
        return out

    def predict(self, lin, dmin, quantile=None):
        """The crop of ONE frame (a roll of one: no roll guards) -> (border,
        info); raises on a degenerate prediction."""
        border, info = self.decide_roll([self.prepare(lin, dmin)], quantile)[0]
        if border is None:
            raise ValueError(info.get("error", "no NN crop"))
        return border, info


# --- the crop model's own guards (no analytical crop involved) ---------------------
#
# WIDE REBATE (a deliberately scanned half-frame of film base — 1 example in 150
# frames, too rare to learn): a small dedicated check on the edge profile itself.
# From the edge: skip the holder (lines mostly darker than the holder level), allow
# its shadow (<= WIDE_PENUMBRA_FRAC), then a run of SOLID base-coloured lines (the
# profile's hue-gated rebate fraction >= WIDE_LINE_FRAC) that ENDS between
# WIDE_MIN_FRAC and WIDE_MAX_FRAC with the band's mean colour on the base's
# (WIDE_BAND_HUE_TOL). Colour only (a mono profile carries no hue). On the colour GT
# it fires exactly on 2511-12-1 DSC_0002 (left 0.470 = the user's crop), nowhere
# else; a looser line fraction (0.6) already adds a false alarm. The values came
# from the removed analytical crop's CROP_REBATE_WIDE_LINE_FRAC / _BAND_HUE_TOL /
# _WIDE_FRAC.
WIDE_LINE_FRAC = 0.8
WIDE_BAND_HUE_TOL = 0.0094
WIDE_MIN_FRAC = 0.08          # deeper than any ordinary holder trim
WIDE_MAX_FRAC = 0.55
WIDE_PENUMBRA_FRAC = 0.04     # the holder's shadow before the rebate starts
WIDE_PAD_FRAC = 0.005         # inward pad past the band (the old analytical crop's)
WIDE_SUPPORT_TOL = 0.01       # NN support counted from 1% before the band's end
_I_REBATE = len(DMAX_T) + len(DMINP_T) + len(LREL_T) + len(HUE_T)
_I_BAND_HUE = 2 * N_LINE + 1

# ROLL GUARD: the same holder frames every frame of a roll, so an edge the network
# cuts more than DEEP_TRIM_GUARD (frac of the dimension) deeper than the roll's
# MEDIAN margin for that edge takes the median. On the GT it fires on exactly the
# 7 dense-sky top edges of B&W roll 2308-10-1 a mono model ate (13-44%; held out
# 2.35 -> 0.62) and on no colour edge (the wide rebate is exempt). A degenerate
# frame takes the roll's median crop.
DEEP_TRIM_GUARD = 0.10


def wide_rebate(profile, dim_c):
    """Depth (frac of the dimension, padded) of a deliberately scanned WIDE rebate
    band at this edge, from its profile (N_PROFILE, L), or None — see above."""
    rebate, hold, band = profile[_I_REBATE], profile[_I_LREL12], profile[_I_BAND_HUE]
    n = profile.shape[1]
    i = 0
    while i < n and hold[i] >= 0.5:
        i += 1
    k = i
    while k < n and rebate[k] < WIDE_LINE_FRAC and k - i <= WIDE_PENUMBRA_FRAC * dim_c:
        k += 1
    if k >= n or rebate[k] < WIDE_LINE_FRAC:
        return None
    j = k
    while j < n and rebate[j] >= WIDE_LINE_FRAC:
        j += 1
    if j >= n:
        return None                       # no end inside the profile: not a band
    d = j / float(dim_c) + WIDE_PAD_FRAC
    if not (WIDE_MIN_FRAC < d < WIDE_MAX_FRAC) or band[j - 1] > WIDE_BAND_HUE_TOL:
        return None
    return d


def decide_roll(items, quantile=5 / 6, wide_min_p=0.05, use_wide=True):
    """The crops of a roll's frames. items = [{"dists", "profiles", "canon",
    "dims_hw"}] (CropModel.prepare). -> [(border (l, t, r, b) px or None, info)].
    Shared by production and the trainer's scoring, so held-out numbers are
    production's numbers.

    Per edge: the `quantile` of its distribution (module doc); then, with
    `use_wide`, a WIDE rebate (wide_rebate) deeper than that, when the network
    SUPPORTS it (>= wide_min_p of its probability at or past the band's end, less
    WIDE_SUPPORT_TOL — a real band leaves a mode there); then the ROLL GUARD (an
    edge cut > DEEP_TRIM_GUARD deeper than the roll's median takes the median;
    wide-rebate edges are exempt and kept out of the median). A degenerate frame
    (the content collapsed) takes the roll's median crop; with nothing to fall back
    on its border is None and info["error"] says why."""
    q = float(quantile)
    rows = []
    for it in items:
        hc, wc = it["canon"]
        dims_c = (wc, hc, wc, hc)
        fr, spread, src, wide = [], [], [], []
        for e, p in enumerate(it["dists"]):
            frac = quantile_bin(p, q) / dims_c[e]
            spread.append(quantile_bin(p, 0.9) / dims_c[e]
                          - quantile_bin(p, 0.1) / dims_c[e])
            s_, w_ = "nn", False
            if use_wide:
                d = wide_rebate(it["profiles"][e], dims_c[e])
                if d is not None and d > frac:
                    start = max(0, int((d - WIDE_PAD_FRAC - WIDE_SUPPORT_TOL)
                                       * dims_c[e]))
                    support = float(np.sum(p[start:]))
                    if support >= wide_min_p:
                        frac, s_, w_ = d, "wide rebate", True
                    else:
                        s_ = f"nn (wide rebate {d:.3f} unsupported, p={support:.4f})"
                elif d is not None and frac <= d + DEEP_TRIM_GUARD:
                    # the network already cuts at the band (a model that saw such
                    # a rebate): keep its line, and exempt it from the roll guard
                    s_, w_ = "nn (wide rebate)", True
            fr.append(frac)
            src.append(s_)
            wide.append(w_)
        rows.append({"fracs": fr, "spread": spread, "source": src, "wide": wide})
    # the roll's median margin per edge (wide-rebate edges left out)
    med = []
    for e in range(4):
        vals = [r["fracs"][e] for r in rows if not r["wide"][e]]
        med.append(float(np.median(vals)) if vals else None)
    out = []
    for it, r in zip(items, rows):
        h, w = it["dims_hw"]
        dims = (w, h, w, h)
        for e in range(4):
            if (not r["wide"][e] and med[e] is not None
                    and r["fracs"][e] > med[e] + DEEP_TRIM_GUARD):
                r["source"][e] = (f"guard: roll median (NN cut "
                                  f"{r['fracs'][e] - med[e]:.3f} deeper)")
                r["fracs"][e] = med[e]
        border = [int(round(f * dims[e])) for e, f in enumerate(r["fracs"])]
        info = {"quantile": q, "margins": [round(v, 5) for v in r["fracs"]],
                "spread_p10_p90": [round(v, 5) for v in r["spread"]],
                "source": r["source"]}
        if border[0] + border[2] > 0.8 * w or border[1] + border[3] > 0.8 * h:
            mb = ([int(round(med[e] * dims[e])) for e in range(4)]
                  if None not in med else None)
            if mb is None or mb[0] + mb[2] > 0.8 * w or mb[1] + mb[3] > 0.8 * h:
                info["error"] = f"degenerate NN crop {border} (no roll median to use)"
                out.append((None, info))
                continue
            info["fallback"] = f"degenerate NN crop {border}; the roll's median crop"
            border = mb
        out.append((tuple(border), info))
    return out


_CACHE = {}
_CACHE_LOCK = threading.Lock()


def get_model(name_or_path):
    """Load a model once per process (process_roll calls this from frame
    threads). Keyed by the resolved folder + its files' mtimes, so a retrained /
    re-adopted model is picked up without restarting."""
    d = resolve_model_dir(name_or_path)
    key = (str(d.resolve()), (d / META_FILE).stat().st_mtime_ns,
           (d / WEIGHTS_FILE).stat().st_mtime_ns)
    with _CACHE_LOCK:
        m = _CACHE.get(key)
        if m is None:
            m = CropModel.load(d)
            _CACHE.clear()  # one live model at a time is plenty
            _CACHE[key] = m
        return m
