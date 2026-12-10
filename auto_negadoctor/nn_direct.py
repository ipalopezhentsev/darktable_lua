"""NN inversion, DIRECT mode — the torch-FREE runtime (specs/09_nn_inversion_direct.md).

A trained model IS the inversion (the analytical inversion it replaced was
deleted 2026-12-05). Per frame it predicts the 8 negadoctor params the user
edits (wb_low, wb_high, D_max, offset, black, exposure, gamma, soft_clip)
straight from the NEGATIVE inside the content crop, given only what the upstream
stages produced: the vignette-corrected frame, the film base (Dmin) and the crop.
A preset whose inversion stage names no model makes the roll FAIL.

INPUTS (`frame_inputs`; identical code at training and inference). Everything is
measured on the density above the film base, d = log10(Dmin / pixel), sampled at
a stride that is a fraction of the frame width (resolution-independent):
  - per-channel density percentiles, channel-difference (cast) percentiles,
  - five tonal BANDS (by per-pixel mean density): each band's level + its colour,
  - log Dmin, and the ROLL context: the median density summary of the roll, this
    frame's deviation from it, and its scan exposure relative to the base frame.

OUTPUT = a point in a "decision space" in which the same output means the same
LOOK on any frame (the network never has to learn darktable's maths):
  - tone: the pre-gamma print levels the frame's thin end and dense end should
    land on; darktable's forward model is inverted in closed form to get the
    black + exposure that put them there — darktable's auto-picker idea with
    LEARNED targets. `tone_mode` "anchored" (default — best held-out) takes the
    two ends from per-channel density percentiles (P1 / P99.5); "quantile"
    measures them as quantiles of the per-pixel luma-weighted print over a fixed
    pixel sample of the crop, under the predicted wb / D_max / offset; "free"
    predicts black / exposure directly (comparison);
  - white balance: a gray-world estimate of the frame's cast — darktable's own
    wb_low / wb_high picker formulas on the thinnest / densest band — applied with
    a learned STRENGTH, plus a learned chroma (`wb_gray` 0 = chroma only);
  - D_max, offset, gamma, soft_clip directly.
Each output is a PRIOR plus a tanh-bounded per-frame move. The prior is fitted in
closed form on the training rolls (the best single setting of this space for the
user's edits); a zero network output reproduces it.

BLACK & WHITE rolls (predict_frame(bw=True)): the white balance is the frame's
NEUTRALIZING wb from process_roll (nm.bw_neutralize — evens the per-channel
density slopes; [1,1,1] when none is given), decided before the tone is solved so
black + exposure fit it, and the params carry the frame's neutralized Dmin + the
film stock process_roll chose (nm.bw_film_stock). No per-frame network move is
applied — the network learned on colour inputs (casts, per-channel Dmin) a B&W
frame doesn't have — so a B&W frame gets the PRIOR's look, adapted to the frame
by the anchored tone (its own thin / dense ends). The prior is the model's
`prior_bw` (fitted on B&W ground truth: fit_bw_prior) when it has one, else the
colour prior's tone / D_max / offset / gamma / soft_clip. PRODUCTION
(process_roll) runs the B&W mode only with a prior_bw — on roll 2306-07-1 the
colour prior printed B&W ~0.06 brighter (luma) than the look the user accepted —
so a B&W roll FAILS under a model without one (an.inversion_model_for says why).

Like the NN crop stage (crop_nn.py) the network is tiny, so inference is a numpy
forward pass over weights exported from the torch trainer
(tests/nn_direct_train.py) — darktable runs need no torch. Adopted models sit
beside the inversion stage presets, presets/stages/inversion/<name>/, and an
inversion stage preset selects one with INVERSION_NN_MODEL (tuning.py).
"""

import json
import math
import threading
from pathlib import Path

import numpy as np
from scipy.special import erf

import nega_model as nm

# Bump when the INPUT FEATURES / anchors change: older models then refuse to load.
FEATURE_VERSION = 1
MODEL_KIND = "inversion_nn_direct"

STAGE_DIR = Path(__file__).resolve().parent / "presets" / "stages" / "inversion"
CALIB_DIR = Path(__file__).resolve().parent / "tests" / "calibrations"
META_FILE = "model.json"
WEIGHTS_FILE = "weights.npz"

# ---------------------------------------------------------------------------
# Features + anchors
# ---------------------------------------------------------------------------
FEATURE_STRIDE_FRAC = 0.003         # sampling stride, fraction of frame width
DENS_PCTS = (1, 5, 25, 50, 75, 95, 99)
CAST_PCTS = (10, 50, 90)
BAND_EDGES = (0, 10, 30, 70, 90, 100)   # percentiles of the per-pixel mean density
SUMMARY_PCTS = (10, 50, 90)         # the per-frame source of the roll context
ANCHOR_LO_PCT = 1.0                 # tone anchors: thin end / dense end
ANCHOR_HI_PCT = 99.5
SHADOW_BAND = (5, 30)               # gray-world bands (mean-density percentiles)
HIGHLIGHT_BAND = (90, 99.5)
D_FLOOR = 0.02                      # densities floored in the wb gray estimates
LUMA_W = (0.299, 0.587, 0.114)      # tone anchors: luma-weighted transmission
N_SAMPLES = 4096                    # "quantile" tone: fixed pixel sample of the crop
Q_THIN = 99.0                       # ... its quantiles of the luma transmission:
Q_DENSE = 0.5                       # thin end (shadows) / dense end (highlights)
N_SUMMARY = 3 * len(SUMMARY_PCTS)
FEATURE_NAMES = (
    [f"pct{p}_{c}" for c in "rgb" for p in DENS_PCTS]
    + [f"cast_{a}_{p}" for a in ("rg", "gb") for p in CAST_PCTS]
    + [f"band{i}_{k}" for i in range(len(BAND_EDGES) - 1)
       for k in ("level", "r", "g", "b")]
    + [f"log_dmin_{c}" for c in "rgb"]
    + [f"roll_{i}" for i in range(N_SUMMARY)]
    + [f"dev_{i}" for i in range(N_SUMMARY)]
    + ["log_exposure_ratio"])
N_FEATURES = len(FEATURE_NAMES)
ANCHOR_NAMES = ("tone_lo", "tone_hi", "shadows", "highlights")   # (4, 3) per frame

# OPTIONAL spatial inputs (2026-12-09, trainer knob `spatial`; a model trained
# with them records "spatial": true and gets them appended to its features).
# Where the light sits in the frame, ROTATION-FREE (the exports are unrotated
# scans, so "top" is unknown): positions are elliptical radii from the crop's
# centre, r = |(x, y)| with x, y in [-1, 1] across the crop, so a 90° turn or
# a flip gives the same numbers. On the per-pixel mean density m (higher = a
# brighter print):
#   centre_med / centre_lo / centre_hi — the centre (r < SP_CENTRE_R) vs the
#     whole crop at its median / P10 / P90 (centre-weighted metering: a dark
#     subject against a bright surround = a backlit portrait);
#   ring_med — the outer band (max(|x|, |y|) > SP_RING) vs the whole crop;
#   bright_r / dark_r — the mean radius of the brightest / darkest tenth minus
#     that of all pixels (bright sky or background at the edges, a dark subject
#     in the middle).
SP_CENTRE_R = 0.5
SP_RING = 0.8
SP_TAIL_PCT = 10
SPATIAL_NAMES = ("sp_centre_med", "sp_centre_lo", "sp_centre_hi", "sp_ring_med",
                 "sp_bright_r", "sp_dark_r")
N_SPATIAL = len(SPATIAL_NAMES)


def crop_rows(lin, border, frac=FEATURE_STRIDE_FRAC):
    """Strided (N, 3) rows of `lin` inside the (l, t, r, b) border."""
    l, t, r, b = (int(v) for v in border)
    h, w = lin.shape[:2]
    s = max(1, int(round(w * frac)))
    return np.asarray(lin[t:h - b:s, l:w - r:s], dtype=np.float64).reshape(-1, 3)


def densities(rows, dmin):
    """Density above the film base per pixel and channel (log10(Dmin / pix))."""
    return np.log10(np.asarray(dmin[:3], np.float64)
                    / np.maximum(rows, nm.THR))


def density_summary(lin, border, dmin):
    """Per-channel density percentiles (SUMMARY_PCTS) of a frame's content — the
    per-frame source of the roll context."""
    d = densities(crop_rows(lin, border), dmin)
    if d.size == 0:
        return np.zeros(N_SUMMARY)
    return np.percentile(d, SUMMARY_PCTS, axis=0).T.reshape(-1)


def roll_context(summaries):
    """Median of the roll's frame summaries."""
    if not summaries:
        return np.zeros(N_SUMMARY)
    return np.median(np.stack(summaries), axis=0)


def _band_mean(d, m, lo_pct, hi_pct):
    lo, hi = np.percentile(m, (lo_pct, hi_pct))
    sel = (m >= lo) & (m <= hi)
    return d[sel].mean(axis=0) if sel.any() else d.mean(axis=0)


def pixel_sample(d, n=N_SAMPLES):
    """A fixed, evenly spaced sample of the crop's density rows (the same
    relative positions at any resolution) — what the "quantile" tone mode
    measures its print quantiles on, at training AND at inference."""
    if len(d) <= n:
        idx = np.arange(n) % len(d)
    else:
        idx = np.linspace(0, len(d) - 1, n).round().astype(np.int64)
    return np.ascontiguousarray(d[idx], dtype=np.float64)


def spatial_features(lin, border, dmin, frac=FEATURE_STRIDE_FRAC):
    """The optional spatial inputs (SPATIAL_NAMES) of one frame over `border`:
    the same strided pixels as crop_rows, kept as a grid for their positions."""
    l, t, r, b = (int(v) for v in border)
    h, w = lin.shape[:2]
    s = max(1, int(round(w * frac)))
    g = np.asarray(lin[t:h - b:s, l:w - r:s], dtype=np.float64)
    gh, gw = g.shape[:2]
    if gh < 4 or gw < 4:
        return np.zeros(N_SPATIAL)
    m = densities(g.reshape(-1, 3), dmin).mean(axis=1)
    yy, xx = np.meshgrid((np.arange(gh) + 0.5) / gh * 2 - 1,
                         (np.arange(gw) + 0.5) / gw * 2 - 1, indexing="ij")
    xx, yy = xx.reshape(-1), yy.reshape(-1)
    rad = np.hypot(xx, yy)
    centre = rad < SP_CENTRE_R
    ring = np.maximum(np.abs(xx), np.abs(yy)) > SP_RING
    lo, med, hi = np.percentile(m, (SP_TAIL_PCT, 50, 100 - SP_TAIL_PCT))

    def rel(sel, p, ref):
        return float(np.percentile(m[sel], p) - ref) if sel.sum() >= 4 else 0.0

    r_all = rad.mean()
    bright, dark = m >= hi, m <= lo
    return np.array([
        rel(centre, 50, med), rel(centre, SP_TAIL_PCT, lo),
        rel(centre, 100 - SP_TAIL_PCT, hi), rel(ring, 50, med),
        float(rad[bright].mean() - r_all) if bright.any() else 0.0,
        float(rad[dark].mean() - r_all) if dark.any() else 0.0])


def frame_inputs(lin, border, dmin, roll_ctx, exposure_ratio=1.0, spatial=False):
    """(features (N_FEATURES,) — + N_SPATIAL with `spatial` —, anchors (4, 3),
    pixel sample (N_SAMPLES, 3)) of one frame over `border`."""
    d = densities(crop_rows(lin, border), dmin)
    if d.shape[0] < 16:
        raise ValueError("content crop too small for the NN inversion")
    m = d.mean(axis=1)
    pct = np.percentile(d, DENS_PCTS, axis=0).T.reshape(-1)
    cast = np.concatenate([np.percentile(d[:, 0] - d[:, 1], CAST_PCTS),
                           np.percentile(d[:, 1] - d[:, 2], CAST_PCTS)])
    bands = []
    for lo, hi in zip(BAND_EDGES[:-1], BAND_EDGES[1:]):
        bm = _band_mean(d, m, lo, hi)
        bands += [bm.mean()] + list(bm - bm.mean())
    summ = np.percentile(d, SUMMARY_PCTS, axis=0).T.reshape(-1)
    ctx = np.asarray(roll_ctx, np.float64)
    feats = np.concatenate([
        pct, cast, bands, np.log(np.maximum(np.asarray(dmin[:3], np.float64),
                                            nm.THR)),
        ctx, summ - ctx, [math.log(max(float(exposure_ratio or 1.0), 1e-6))]])
    if spatial:
        feats = np.concatenate([feats, spatial_features(lin, border, dmin)])
    anchors = np.stack([
        np.percentile(d, ANCHOR_LO_PCT, axis=0),
        np.percentile(d, ANCHOR_HI_PCT, axis=0),
        _band_mean(d, m, *SHADOW_BAND),
        _band_mean(d, m, *HIGHLIGHT_BAND)])
    return feats, anchors, pixel_sample(d)


# ---------------------------------------------------------------------------
# The decision space -> negadoctor params (numpy; tests/nn_direct_net.py has the
# torch twin, equivalence-tested)
# ---------------------------------------------------------------------------
OUTPUTS = (("wb_low", 3), ("wb_low_gray", 1), ("wb_high", 3), ("wb_high_gray", 1),
           ("D_max", 1), ("offset", 1), ("gamma", 1), ("soft_clip", 1),
           ("tone_lo", 1), ("tone_hi", 1))
N_OUT = sum(n for _k, n in OUTPUTS)
# half-width of each output's per-frame move (tanh units -> these units):
#   wb_*: log-chroma; *_gray: strength (0..1); D_max, gamma: log; offset,
#   soft_clip: additive; tone_*: pre-gamma print level ("anchored") or black /
#   log exposure ("free")
RANGES = {"wb_low": 0.6, "wb_low_gray": 0.5, "wb_high": 0.6, "wb_high_gray": 0.5,
          "D_max": 0.3, "offset": 0.1, "gamma": 0.6, "soft_clip": 0.35,
          "tone_lo": 0.4, "tone_hi": 0.1}
FREE_TONE_RANGES = {"tone_lo": 0.4, "tone_hi": 0.6}
SOFT_CLIP_RANGE = (0.05, 1.0)
TONE_MODES = ("quantile", "anchored", "free")


def out_slices():
    out, i = {}, 0
    for k, n in OUTPUTS:
        out[k] = slice(i, i + n)
        i += n
    return out


_SL = out_slices()


def _zs(x):
    """Zero-sum over the channel axis (the 2 chroma DOF of a log-wb)."""
    return x - x.mean(axis=-1, keepdims=True)


def ranges_for(tone_mode):
    r = dict(RANGES)
    if tone_mode == "free":
        r.update(FREE_TONE_RANGES)
    return r


def transmission(d, wb_high, wb_low, d_max, offset):
    """negadoctor's per-channel 10^corrected at densities d (B,3), combined with
    luma weights — the print at d is exposure * (1 + black - this)."""
    t = 10.0 ** (wb_high * (-d / d_max[:, None] + offset[:, None] * wb_low))
    return t @ np.asarray(LUMA_W)


def sample_transmission(s, wb_high, wb_low, d_max, offset):
    """Per-pixel luma-weighted transmission of pixel samples s (B, S, 3)."""
    t = 10.0 ** (wb_high[:, None, :] * (-s / d_max[:, None, None]
                                        + offset[:, None, None] * wb_low[:, None, :]))
    return t @ np.asarray(LUMA_W)


def tone_ends(modes, A, samples, wb_high, wb_low, d_max, offset):
    """(thin-end, dense-end) luma transmission the tone targets are pinned to."""
    if modes["tone"] == "quantile":
        t = sample_transmission(np.asarray(samples, np.float64), wb_high, wb_low,
                                d_max, offset)
        return np.percentile(t, Q_THIN, axis=1), np.percentile(t, Q_DENSE, axis=1)
    return (transmission(A[:, 0], wb_high, wb_low, d_max, offset),
            transmission(A[:, 1], wb_high, wb_low, d_max, offset))


def decode(g, anchors, prior, modes, samples=None, bw=False, bw_wb=None):
    """Network outputs g (B, N_OUT) in [-1, 1] (tanh, ensemble-combined) + anchors
    (B, 4, 3) [+ pixel samples (B, S, 3) for tone "quantile"] -> dict of batched
    params (wb_* (B,3), scalars (B,)). bw=True (a black & white roll): the wb is
    `bw_wb` = (wb_low, wb_high), each (3,) or (B,3) — the frames' neutralizing wb
    — or [1,1,1]; the tone is solved for it."""
    g = np.asarray(g, np.float64)
    A = np.asarray(anchors, np.float64)
    R = ranges_for(modes["tone"])
    P = {k: np.asarray(v, np.float64) for k, v in prior.items()}

    def col(k):
        return g[:, _SL[k]]

    d_max = np.clip(np.exp(P["D_max"] + R["D_max"] * col("D_max")[:, 0]),
                    *nm.DMAX_RANGE)
    offset = np.clip(P["offset"] + R["offset"] * col("offset")[:, 0],
                     *nm.OFFSET_RANGE)
    gamma = np.clip(np.exp(P["gamma"] + R["gamma"] * col("gamma")[:, 0]),
                    *nm.GAMMA_RANGE)
    soft = np.clip(P["soft_clip"] + R["soft_clip"] * col("soft_clip")[:, 0],
                   *SOFT_CLIP_RANGE)
    gray = bool(modes.get("wb_gray", True))

    a_l = (np.clip(P["wb_low_gray"] + R["wb_low_gray"] * col("wb_low_gray")[:, 0],
                   0.0, 1.0) if gray else np.zeros(len(g)))
    g_l = _zs(-np.log(np.maximum(A[:, 2], D_FLOOR)))
    wl = np.exp(P["wb_low"] + _zs(R["wb_low"] * col("wb_low")) + a_l[:, None] * g_l)
    wb_low = np.clip(wl / wl.max(axis=1, keepdims=True), *nm.WB_RANGE)

    a_h = (np.clip(P["wb_high_gray"] + R["wb_high_gray"] * col("wb_high_gray")[:, 0],
                   0.0, 1.0) if gray else np.zeros(len(g)))
    r = A[:, 3] / d_max[:, None] - offset[:, None] * wb_low
    g_h = _zs(-np.log(np.maximum(r, D_FLOOR)))
    wh = np.exp(P["wb_high"] + _zs(R["wb_high"] * col("wb_high")) + a_h[:, None] * g_h)
    wb_high = np.clip(wh / wh.min(axis=1, keepdims=True), *nm.WB_RANGE)
    if bw:
        if bw_wb is None:
            wb_low, wb_high = np.ones_like(wb_low), np.ones_like(wb_high)
        else:
            wb_low = np.broadcast_to(np.asarray(bw_wb[0], np.float64),
                                     wb_low.shape).copy()
            wb_high = np.broadcast_to(np.asarray(bw_wb[1], np.float64),
                                      wb_high.shape).copy()

    if modes["tone"] in ("anchored", "quantile"):
        p_lo = P["tone_lo"] + R["tone_lo"] * col("tone_lo")[:, 0]
        p_hi = P["tone_hi"] + R["tone_hi"] * col("tone_hi")[:, 0]
        t_lo, t_hi = tone_ends(modes, A, samples, wb_high, wb_low, d_max, offset)
        exposure = np.clip(np.maximum(p_hi - p_lo, 0.02)
                           / np.maximum(t_lo - t_hi, 1e-3), *nm.EXPOSURE_RANGE)
        # the dense end (highlights: what clips) is honoured even when exposure
        # hit its range end; the thin end then gives
        black = np.clip(p_hi / exposure + t_hi - 1.0, *nm.BLACK_RANGE)
    else:
        black = np.clip(P["tone_lo"] + R["tone_lo"] * col("tone_lo")[:, 0],
                        *nm.BLACK_RANGE)
        exposure = np.clip(np.exp(P["tone_hi"] + R["tone_hi"] * col("tone_hi")[:, 0]),
                           *nm.EXPOSURE_RANGE)
    return {"wb_low": wb_low, "wb_high": wb_high, "D_max": d_max, "offset": offset,
            "black": black, "exposure": exposure, "gamma": gamma, "soft_clip": soft}


def to_params(dec, i, dmin, film_stock=1):
    """Row i of decode()'s output -> a full negadoctor params dict (film_stock 1 =
    colour; a B&W roll passes the stock nm.bw_film_stock chose)."""
    return {"film_stock": int(film_stock), "Dmin": [float(v) for v in dmin[:3]],
            "wb_high": [float(v) for v in dec["wb_high"][i]],
            "wb_low": [float(v) for v in dec["wb_low"][i]],
            "D_max": float(dec["D_max"][i]), "offset": float(dec["offset"][i]),
            "black": float(dec["black"][i]), "gamma": float(dec["gamma"][i]),
            "soft_clip": float(dec["soft_clip"][i]),
            "exposure": float(dec["exposure"][i])}


# ---------------------------------------------------------------------------
# The network, numpy forward (mirror of tests/nn_direct_net.NegaNet in eval mode):
# (Linear -> LayerNorm -> GELU) x hidden -> Linear head; ensemble -> tanh mean,
# shrunk toward the prior where the members disagree.
# ---------------------------------------------------------------------------

def _layer_norm(h, g, b, eps=1e-5):
    mu = h.mean(axis=-1, keepdims=True)
    var = h.var(axis=-1, keepdims=True)
    return (h - mu) / np.sqrt(var + eps) * g + b


def _gelu(x):
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def forward(weights, prefix, n_hidden, x):
    """Raw head outputs (B, N_OUT) of ensemble member `prefix` on standardized x."""
    h = x
    for i in range(n_hidden):
        p = f"{prefix}l{i}."
        h = h @ weights[p + "w"].T + weights[p + "b"]
        h = _gelu(_layer_norm(h, weights[p + "ln.g"], weights[p + "ln.b"]))
    return h @ weights[f"{prefix}head.w"].T + weights[f"{prefix}head.b"]


def ensemble_g(raws, kappa=1.0):
    """Members' raw outputs -> one g in [-1, 1]: mean of tanh, shrunk toward 0
    (the prior) where they disagree: m * m²/(m² + kappa·var)."""
    S = np.stack([np.tanh(r) for r in raws])
    m = S.mean(axis=0)
    if S.shape[0] < 2 or kappa <= 0:
        return m
    v = S.var(axis=0, ddof=1)
    return m * (m * m) / (m * m + kappa * v + 1e-12)


# ---------------------------------------------------------------------------
# Model I/O + prediction
# ---------------------------------------------------------------------------

def resolve_model_dir(name_or_path):
    """A model NAME (folder under presets/stages/inversion/), a model folder, a
    calibration SESSION folder (its model/ subfolder) or a session's NAME -> the
    folder holding model.json + weights.npz."""
    s = str(name_or_path)
    p = Path(s)
    for cand in (p, p / "model", STAGE_DIR / s, CALIB_DIR / s / "model"):
        if (cand / META_FILE).is_file() and (cand / WEIGHTS_FILE).is_file():
            return cand
    raise FileNotFoundError(
        f"no direct NN inversion model at {s!r} (looked for {META_FILE} + "
        f"{WEIGHTS_FILE} in it, its model/ subfolder, {STAGE_DIR} and the "
        "calibration sessions)")


def model_meta(name_or_path):
    return json.loads((resolve_model_dir(name_or_path) / META_FILE)
                      .read_text(encoding="utf-8"))


def list_models():
    if not STAGE_DIR.is_dir():
        return []
    return sorted(p.name for p in STAGE_DIR.iterdir()
                  if (p / META_FILE).is_file() and (p / WEIGHTS_FILE).is_file())


class DirectModel:
    """A trained direct inversion model: `meta` (model.json: architecture, prior,
    modes, provenance) + `weights` (name -> ndarray: standardizer + members)."""

    def __init__(self, meta, weights, path=None):
        if meta.get("kind") != MODEL_KIND:
            raise ValueError(f"not a direct NN inversion model (kind "
                             f"{meta.get('kind')!r})")
        if int(meta.get("feature_version", -1)) != FEATURE_VERSION:
            raise ValueError(
                f"direct NN inversion model {path or ''} was trained with feature "
                f"version {meta.get('feature_version')}, this code has "
                f"{FEATURE_VERSION} — retrain it (calibration kind "
                "inversion_nn_direct)")
        self.meta = meta
        self.weights = weights
        self.path = Path(path) if path else None
        self.members = int(meta["members"])
        self.n_hidden = len(meta["hidden"])
        self.kappa = float(meta.get("agree_kappa", 1.0))
        self.prior = {k: np.asarray(v, np.float64) for k, v in meta["prior"].items()}
        # the B&W look (fit_bw_prior on B&W ground truth); absent = the colour
        # prior's tone / D_max / offset / gamma / soft_clip (its wb is unused)
        pb = meta.get("prior_bw")
        self.prior_bw = ({k: np.asarray(v, np.float64) for k, v in pb.items()}
                         if pb else None)
        self.modes = {"tone": meta.get("tone_mode", "anchored"),
                      "wb_gray": bool(meta.get("wb_gray", True))}
        # trained with the optional spatial inputs (SPATIAL_NAMES)
        self.spatial = bool(meta.get("spatial", False))
        self.mu = np.asarray(weights["mu"], np.float64)
        self.sd = np.asarray(weights["sd"], np.float64)
        n_in = N_FEATURES + (N_SPATIAL if self.spatial else 0)
        if self.mu.shape[-1] != n_in:
            raise ValueError(f"direct NN inversion model {path or ''}: its weights "
                             f"take {self.mu.shape[-1]} inputs, this code gives "
                             f"{n_in} — retrain it")

    @property
    def name(self):
        return self.path.name if self.path else "(unsaved)"

    @classmethod
    def load(cls, name_or_path):
        d = resolve_model_dir(name_or_path)
        meta = json.loads((d / META_FILE).read_text(encoding="utf-8"))
        with np.load(d / WEIGHTS_FILE) as z:
            weights = {k: z[k].astype(np.float64) for k in z.files}
        return cls(meta, weights, d)

    def save(self, path):
        d = Path(path)
        d.mkdir(parents=True, exist_ok=True)
        (d / META_FILE).write_text(json.dumps(self.meta, indent=2), encoding="utf-8")
        np.savez(d / WEIGHTS_FILE, **{k: np.asarray(v, np.float32)
                                      for k, v in self.weights.items()})
        self.path = d

    def inputs(self, feats):
        x = (np.asarray(feats, np.float64) - self.mu) / self.sd
        return np.clip(x, -5.0, 5.0)

    def g(self, feats):
        """Ensemble-combined outputs (B, N_OUT) in [-1, 1] for raw features."""
        x = self.inputs(np.atleast_2d(feats))
        return ensemble_g([forward(self.weights, f"m{k}.", self.n_hidden, x)
                           for k in range(self.members)], self.kappa)

    def predict(self, feats, anchors, dmins, samples=None, bw=False, film_stock=1,
                bw_wb=None):
        """Params dicts for a batch of frames (feats (B,F), anchors (B,4,3),
        dmins (B,3), pixel samples (B,S,3)). bw=True: the B&W mode (module doc)
        — the prior alone, the frames' neutralizing wb `bw_wb`, `film_stock`
        written."""
        A = np.asarray(anchors).reshape(-1, 4, 3)
        if bw:
            dec = decode(np.zeros((len(A), N_OUT)), A, self.bw_prior(), self.modes,
                         samples, bw=True, bw_wb=bw_wb)
        else:
            dec = decode(self.g(feats), A, self.prior, self.modes, samples)
            film_stock = 1
        return [to_params(dec, i, dmins[i], film_stock) for i in range(len(dmins))]

    def bw_prior(self):
        """The prior a B&W frame is decoded with (prior_bw, else the colour one)."""
        return self.prior_bw if self.prior_bw is not None else self.prior

    def predict_frame(self, lin, border, dmin, roll_ctx, exposure_ratio=1.0,
                      bw=False, film_stock=1, bw_wb=None):
        """(params, info) of one frame (thread-safe: numpy only, no state). bw:
        a black & white roll (module doc); `dmin` is then the frame's neutralized
        Dmin and `bw_wb` its (wb_low, wb_high)."""
        feats, anchors, samples = frame_inputs(lin, border, dmin, roll_ctx,
                                               exposure_ratio, spatial=self.spatial)
        p = self.predict(feats[None], anchors[None], [dmin], samples[None], bw=bw,
                         film_stock=film_stock, bw_wb=bw_wb)[0]
        info = {"model": self.name, "tone_mode": self.modes["tone"]}
        if bw:
            info["bw"] = ("B&W prior" if self.prior_bw is not None else
                          "B&W mode on the colour prior (no B&W ground truth yet)")
        return p, info


def fit_bw_prior(gt_params, anchors, samples=None, modes=None, wbs=None):
    """The B&W prior: the best single setting of the decision space for black &
    white ground truth (closed form, like the trainer's colour fit_prior; wb is
    neutral). gt_params = the frames' approved params; anchors (N, 4, 3) /
    samples (N, S, 3) = frame_inputs() of the same frames under the Dmin those
    params carry; wbs = their (wb_low, wb_high) per frame (default [1,1,1]). A
    median per output, so one roll already gives a usable prior. -> dict for
    model.json "prior_bw"."""
    modes = modes or {"tone": "anchored", "wb_gray": True}

    def arr(k):
        return np.array([float(p[k]) for p in gt_params], np.float64)

    A = np.asarray(anchors, np.float64).reshape(-1, 4, 3)
    dmx, off = arr("D_max"), arr("offset")
    if wbs is None:
        wl = wh = np.ones((len(A), 3))
    else:
        wl = np.array([w[0][:3] for w in wbs], np.float64)
        wh = np.array([w[1][:3] for w in wbs], np.float64)
    prior = {"D_max": math.log(float(np.median(dmx))),
             "offset": float(np.median(off)),
             "gamma": math.log(float(np.median(arr("gamma")))),
             "soft_clip": float(np.median(arr("soft_clip"))),
             "wb_low": [0.0, 0.0, 0.0], "wb_low_gray": 0.0,
             "wb_high": [0.0, 0.0, 0.0], "wb_high_gray": 0.0}
    if modes["tone"] in ("anchored", "quantile"):
        e, b = arr("exposure"), arr("black")
        t_lo, t_hi = tone_ends(modes, A, samples, wh, wl, dmx, off)
        prior["tone_lo"] = float(np.median(e * (1.0 + b - t_lo)))
        prior["tone_hi"] = float(np.median(e * (1.0 + b - t_hi)))
    else:
        prior["tone_lo"] = float(np.median(arr("black")))
        prior["tone_hi"] = math.log(float(np.median(arr("exposure"))))
    return prior


_CACHE = {}
_CACHE_LOCK = threading.Lock()


def get_model(name_or_path):
    """Load a model once per process (keyed by folder + file mtimes, so a
    retrained / re-adopted model is picked up without restarting)."""
    d = resolve_model_dir(name_or_path)
    key = (str(d.resolve()), (d / META_FILE).stat().st_mtime_ns,
           (d / WEIGHTS_FILE).stat().st_mtime_ns)
    with _CACHE_LOCK:
        m = _CACHE.get(key)
        if m is None:
            m = DirectModel.load(d)
            _CACHE.clear()
            _CACHE[key] = m
        return m


# ---------------------------------------------------------------------------
# Training knobs of the calibration kind `inversion_nn_direct` (the manager's
# "method parameters"; tests/nn_direct_train.py reads them) + in-manager help.
# Torch-free so the manager can show them without the `nn` dependency group.
# ---------------------------------------------------------------------------
# Defaults = the leave-one-roll-out sweep of 2026-11-30 (specs/09 "Results"): a
# LINEAR map (no hidden layer — a hidden layer memorized the ~112 training
# frames of a fold), anchored tone, gray-world wb, 5 members.
TRAIN_DEFAULTS = {
    "base_preset": "",          # "" = the active preset (NEGA_PRESET / default)
    "epochs": 60,
    "batch_frames": 16,
    "pixels_per_frame": 16384,
    "lr": 2e-3,
    "weight_decay": 0.1,
    "dropout": 0.3,
    "in_dropout": 0.2,
    "hidden": "",
    "spatial": 0,               # 1 = + the rotation-free spatial inputs (SPATIAL_NAMES)
    "ensemble": 5,
    "agree_kappa": 1.0,
    "shrink": 1.0,
    "ema": 0.99,
    "warmup_frac": 0.05,
    "tone_mode": "anchored",
    "wb_gray": 1,
    "jitter_views": 4,
    "seed": 0,
    "device": "auto",
    "eval_every": 40,
    "bw_prior_always": 0,       # 1 = write the freshly fitted B&W prior even when
                                # its held-out verdict loses (retrain_chain adopt_all)
    "model": "",                # evaluate / bw_prior: the model ("" = the base preset's)
    "session": "",              # refold: the session whose fold models to rebuild
}
METHOD_KEYS = {
    "train": [k for k in TRAIN_DEFAULTS if k not in ("model", "session")],
    "evaluate": ["base_preset", "model"],
    "bw_prior": ["base_preset", "model"],
    "refold": ["base_preset", "session"],
}
# Loss / clip options (fit.tolerances) — the same terms as inversion_nn.
TOLERANCE_DEFAULTS = {
    "clip_max_frac": None, "w_total": 1.0, "w_luma": 0.5, "w_color": 0.5,
    "w_hi999": 0.25, "w_pixel": 0.0, "w_clip": 5.0, "clip_budget": None,
}


def method_params():
    return {m: [(k, type(TRAIN_DEFAULTS[k]), TRAIN_DEFAULTS[k]) for k in keys]
            for m, keys in METHOD_KEYS.items()}


def tolerance_fields():
    return [(k, float) for k in TOLERANCE_DEFAULTS]


GUIDE_FILE = (Path(__file__).resolve().parent / "docs"
              / "calibration_inversion_nn_direct.md")

METHOD_DOCS = {
    "bw_prior": (
        "Give an EXISTING model ('model') a BLACK & WHITE look: fit its B&W prior "
        "on your B&W ground-truth rolls (closed form — the network and its colour "
        "look stay as they are). Tick 'cross-validate' for the honest test: the "
        "prior is fitted WITHOUT each B&W roll and scored on it against the "
        "base preset's own B&W inversion (its model's B&W prior, else its "
        "colour prior printed B&W); the model + prior is written to the session's "
        "model/ folder only when it wins. Adopt it like a trained model. ('train' "
        "also fits the B&W prior, on top of a new colour model.)"),
    "train": (
        "TRAIN a network that sets every frame's negadoctor params DIRECTLY from "
        "the negative (inside the crop, given the film base). Tick "
        "'cross-validate' for the honest test: "
        "one model per roll, trained WITHOUT that roll and scored on it against "
        "the base preset's own direct model (on rolls that model was trained on, "
        "its recorded held-out result) → the ADOPT / DON'T verdict. Tick "
        "'cv final fit' to also train the model you can adopt (on ALL rolls), "
        "written to the session's model/ folder. Without cross-validation the "
        "scores are in-sample and flattering."),
    "evaluate": (
        "SCORE an existing direct model without training ('model' = a name under "
        "presets/stages/inversion/, a model folder, or a calibration session). "
        "Main use: a NEW roll the model never saw. Leave 'model' empty to score "
        "the base preset's own inversion alone (the baseline). Needs no "
        "torch."),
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
    "base_preset": "Preset whose vignette + film base + crop the model reads, and "
                   "whose own direct model is the baseline it must beat (it must "
                   "name one). "
                   "Empty = 'default' (or $NEGA_PRESET) — NOT presets/active.txt.",
    "epochs": "Passes over the training frames. More fits the training rolls "
              "better but can memorize them — judge by the cross-validated score.",
    "batch_frames": "Frames per minibatch (each training step).",
    "pixels_per_frame": "Pixels sampled per frame per step for the histogram loss "
                        "(fresh random pixels every step = augmentation).",
    "lr": "Peak learning rate (AdamW; warm-up, then cosine decay).",
    "weight_decay": "AdamW weight decay on the network weights (not on the free "
                    "global part) — a pull toward small weights.",
    "dropout": "Dropout on the hidden layer(s) during training.",
    "in_dropout": "Dropout on the INPUT features during training.",
    "hidden": "Hidden layer sizes, comma-separated ('32', '64,32'). Empty = a "
              "linear model — the default: with 4 rolls a hidden layer of 32 "
              "memorized the training rolls (held-out 0.047 vs 0.038 linear); "
              "re-tested on 8 colour rolls (2026-12-09): 8 / 16 / 32 all lost.",
    "spatial": "1 = also feed WHERE the light sits in the frame: the centre vs the "
               "whole crop (median / dark end / bright end), the outer band vs the "
               "whole crop, and how far from the centre the brightest / darkest "
               "tenth sit — 6 numbers, the same for a turned or flipped frame (the "
               "scans are unrotated). For scenes like backlit portraits or fog, "
               "where you set the brightness for the subject. 0 = the global "
               "inputs only (the default).",
    "ensemble": "Networks trained with different seeds; their outputs are "
                "averaged, and pulled back toward the prior where they disagree.",
    "agree_kappa": "How strongly ensemble DISAGREEMENT pulls a frame back toward "
                   "the prior (the best single setting). 0 = plain average.",
    "shrink": "Penalty on the PER-FRAME part of the output (the shared global "
              "part is free). Higher = closer to one setting for all frames.",
    "ema": "Exponential moving average of the weights (the averaged weights are "
           "used). 0 = off.",
    "warmup_frac": "Fraction of all steps spent ramping the learning rate up.",
    "tone_mode": "anchored (default) = the network picks the print levels of "
                 "the frame's thin and dense ends (its 1st / 99.5th density "
                 "percentiles) and darktable's maths gives black + exposure — "
                 "adapts to every frame by construction; quantile = the same with "
                 "the ends measured on the pixels' brightness under the chosen "
                 "colour settings (lost to anchored held-out); free = the network "
                 "predicts black + exposure themselves (comparison).",
    "wb_gray": "1 = white balance starts from a gray-world estimate of the "
               "frame's cast (darktable's wb pickers on its thinnest / densest "
               "band) applied with a learned strength; 0 = learned chroma only.",
    "jitter_views": "Random sub-crops per frame the inputs are also computed on "
                    "(training augmentation: your look must not hinge on exactly "
                    "where the crop edge sits). 0 = the crop only.",
    "seed": "Random seed (initialization, pixel sampling, views).",
    "device": "auto (GPU if available) / cuda / cpu. Inference is always numpy.",
    "eval_every": "Log progress every N epochs. Diagnostic only.",
    "bw_prior_always": "1 = write the B&W prior fitted on THESE B&W rolls into the "
                       "model even when its held-out verdict loses (still scored "
                       "and reported). 0 (default) = write it only when it wins; "
                       "a losing one is replaced by the base model's prior "
                       "(carried, so B&W rolls keep their current look). The "
                       "retrain chain sets 1 under adopt_all: a from-scratch "
                       "retrain must not inherit the old model's B&W look.",
    "model": "evaluate: the model to score; bw_prior: the model to give a B&W "
             "prior — a name under presets/stages/inversion/, a model folder, or "
             "a calibration session. Empty (evaluate only) = the baseline "
             "inversion alone.",
}

TOLERANCE_DOCS = {
    "clip_max_frac": "Hard per-frame clipping budget used in SCORING: a frame "
                     "whose render clips more is 'over clip'. ADOPT needs 0 new "
                     "over-clip frames. Empty = the quality suite's limit.",
    "w_total": "Loss weight: the overall histogram distance (the inversion metric "
               "itself).",
    "w_luma": "Loss weight: brightness-histogram distance.",
    "w_color": "Loss weight: colour cast beyond the common shift.",
    "w_hi999": "Loss weight: highlight point (99.9th percentile of luma).",
    "w_pixel": "Loss weight: per-pixel difference to your edit's render. 0 = off.",
    "w_clip": "Loss weight: soft penalty for clipping above 'clip_budget' during "
              "training.",
    "clip_budget": "Clipping fraction the training penalty starts at. Empty = "
                   "auto_negadoctor.CLIP_BUDGET (0.3%).",
}

TOGGLE_DOCS = {
    "cross_validate": "Leave-one-roll-out: train one model per roll WITHOUT that "
                      "roll and score it there — the honest unseen-roll numbers "
                      "and the ADOPT / DON'T verdict (better than the baseline "
                      "inversion on ≥¾ of the rolls, 0 new clipping frames). "
                      "Needs ≥2 rolls.",
    "cv_final_fit": "After the folds, also train the final model on ALL rolls and "
                    "write it to the session's model/ folder (Results → Adopt as "
                    "stage preset… installs it). Off = verdict only.",
}


def calibration_docs():
    """The `inversion_nn_direct` entry of CalibrationAdapter.docs."""
    try:
        guide = GUIDE_FILE.read_text(encoding="utf-8")
    except OSError:
        guide = ""
    return {"methods": METHOD_DOCS, "knobs": KNOB_DOCS,
            "tolerances": TOLERANCE_DOCS, "toggles": TOGGLE_DOCS, "guide": guide}
