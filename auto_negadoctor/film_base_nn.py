"""NN film base — the torch-FREE runtime (specs/10_nn_film_base.md).

A trained model picks the roll-wide film base (it replaced the analytical
largest-uniform-orange-rectangle search, removed 2026-12-04).
It predicts the base COLOUR directly: where the base sits on the frames, or how
big a patch it forms, is never asked. Its training target is the colour of the
base you approved (your override, else the session's stored base) and its score
the film_base kind's metric: the worst-channel density error of that colour.

HOW. Every frame (vignette-corrected, the full uncropped frame) is resampled to a
canonical width (CANON_W, so the export resolution doesn't matter), smoothed by a
small window, divided by its exposure factor (all frames on one scale, as the
global base is) and its brightest pixels are kept. The whole roll's pixels are
pooled into COLOUR CELLS (CELL_D density cubes in log10 RGB). Per cell, 13
roll-relative numbers describe it, for example:
  - how much of the roll is brighter, overall and among similar colours;
  - its colour vs the roll's bright-orange colour, and how neutral it is (white
    backlight leaks are neutral, the base is orange on any colour film);
  - its mass and its neighbourhood's mass, its texture, and on how many frames it
    appears (the base shows on most frames: rebate, frame dividers).
A small MLP ensemble scores every cell. The base is then the score-weighted
colour of the DENSEST scored cluster (mode-seeking: cells within MODE_RADIUS of
the strongest cell). A learned per-channel BIAS (the training rolls' median
residual) is subtracted last. A black & white roll runs the same network with ONE
correction on every channel (no tint): the model's B&W bias when B&W rolls
trained it (`train_bw`, meta `bias_bw`), else the colour bias's channel mean. A
model may instead carry a SEPARATE B&W network (`train_bw` 2: meta `bw_net`,
weights under BW_PREFIX), trained on B&W rolls only: B&W mode runs that.

Training (tests/film_base_nn_train.py, torch) learns the cell scores from
per-cell labels (within pos_d of the approved colour) plus the pooled colour's
error. Inference here is numpy (two matrix products per member), so darktable
runs need no torch. Adopted models sit beside the film_base stage presets,
presets/stages/film_base/<name>/, and a film_base stage preset selects one with
FILM_BASE_NN_MODEL (tuning.py).
"""

import json
import math
import threading
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter
from scipy.special import erf

# Bump when the per-frame pixels or the cell features change: older models then
# refuse to load.
FEATURE_VERSION = 1
MODEL_KIND = "film_base_nn"

STAGE_DIR = Path(__file__).resolve().parent / "presets" / "stages" / "film_base"
CALIB_DIR = Path(__file__).resolve().parent / "tests" / "calibrations"
META_FILE = "model.json"
WEIGHTS_FILE = "weights.npz"
BW_PREFIX = "bw."        # a separate B&W network's weights inside a model (bw_net)

# ---------------------------------------------------------------------------
# Per-frame pixels (canonical resolution) and roll-wide colour cells
# ---------------------------------------------------------------------------
CANON_W = 800            # every frame is resampled to this width (INTER_AREA)
WIN = 3                  # smoothing window at CANON_W (0.375% of the width: fits
                         # inside a thin frame-divider strip, ~1.4% on roll 2410-1)
FRAME_TOP_PCT = 99.9     # per frame keep pixels within FRAME_KEEP_D of this
FRAME_KEEP_D = 0.8       # luma percentile (D)
TOP_ANCHOR = 0.01        # roll anchor = luma at this top fraction of the kept pixels
ROLL_KEEP_D = 0.3        # cells kept from anchor - ROLL_KEEP_D up (no upper cut)
REF_TOP = 0.99           # reference chroma = median over the top 1% of those
CELL_D = 0.01            # colour-cell side (log10 units = D) per channel
CH_BIN = 0.01            # chroma bin of the similar-colour rank
CH_NB = 3                # its neighbourhood half-width (bins)
FEATURE_NAMES = (
    "log_frac_brighter", "log_frac_brighter_similar_colour",
    "rg_vs_ref", "gb_vs_ref", "log_mass", "log_mass_nbhd", "log_texture",
    "log2_frames_nbhd", "log2_frames", "level_vs_anchor", "rg", "gb", "min_chroma")
N_FEATURES = len(FEATURE_NAMES)


def frame_pixels(lin, factor):
    """One frame's contribution: its brightest smoothed pixels at the canonical
    width, exposure-normalized. -> dict(L (N,3) float32 log10 normalized rgb,
    rs (N,) float32 local luma std/mean, x/y (N,) int16 canonical coords,
    canon (h, w))."""
    h, w = lin.shape[:2]
    ch = max(int(round(h * CANON_W / w)), 1)
    s = cv2.resize(np.ascontiguousarray(lin, dtype=np.float32), (CANON_W, ch),
                   interpolation=cv2.INTER_AREA)
    m = cv2.blur(s, (WIN, WIN))
    lu = s.mean(axis=2)
    ml = cv2.blur(lu, (WIN, WIN))
    ml2 = cv2.blur(lu * lu, (WIN, WIN))
    rs = np.sqrt(np.maximum(ml2 - ml * ml, 0.0)) / np.maximum(ml, 1e-9)
    f = float(factor)
    L = np.log10(np.maximum(m / f, 1e-6))
    ll = np.log10(np.maximum(ml / f, 1e-6))
    keep = ll >= np.percentile(ll, FRAME_TOP_PCT) - FRAME_KEEP_D
    yy, xx = np.nonzero(keep)
    return {"L": L[keep].astype(np.float32), "rs": rs[keep].astype(np.float32),
            "x": xx.astype(np.int16), "y": yy.astype(np.int16), "canon": (ch, CANON_W)}


def roll_cells(frames):
    """Pool the roll's frame_pixels into colour cells. -> dict(X (C, N_FEATURES),
    m (C,3) mean log10 colour, cnt (C,), pair_cell / pair_frame / pair_cnt (the
    per-frame make-up of each cell), anchor)."""
    L = np.concatenate([fp["L"] for fp in frames]).astype(np.float64)
    rs = np.concatenate([fp["rs"] for fp in frames])
    f = np.concatenate([np.full(len(fp["L"]), i, np.int64)
                        for i, fp in enumerate(frames)])
    if len(L) < 100:
        raise ValueError("too few pixels for the NN film base")
    luma = np.log10((10.0 ** L).mean(axis=1))
    n_all = len(L)
    anchor = float(np.quantile(luma, 1.0 - TOP_ANCHOR))
    keep = luma >= anchor - ROLL_KEEP_D
    L, rs, f, luma = L[keep], rs[keep], f[keep], luma[keep]
    c_all = np.stack([L[:, 0] - L[:, 1], L[:, 1] - L[:, 2]], axis=1)
    cref = np.median(c_all[luma >= np.quantile(luma, REF_TOP)], axis=0)
    q = np.floor(L / CELL_D).astype(np.int64)
    q -= q.min(axis=0)
    dims = tuple(int(v) for v in q.max(axis=0) + 1)
    key = np.ravel_multi_index(q.T, dims)
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    nc = len(uk)
    m = np.zeros((nc, 3))
    np.add.at(m, inv, L)
    m /= cnt[:, None]
    lrs = np.zeros(nc)
    np.add.at(lrs, inv, np.log10(rs.astype(np.float64) + 1e-4))
    lrs /= cnt
    pk, pcnt = np.unique(inv.astype(np.int64) * 65536 + f, return_counts=True)
    pair_cell, pair_frame = pk // 65536, pk % 65536
    nfr = np.bincount(pair_cell, minlength=nc)
    qi = np.stack(np.unravel_index(uk, dims), axis=1)
    grid = np.zeros(dims, np.float32)
    grid[tuple(qi.T)] = cnt
    nb = uniform_filter(grid, size=5, mode="constant")[tuple(qi.T)] * 125.0
    gfr = np.zeros(dims, np.float32)
    gfr[tuple(qi.T)] = nfr
    nbfr = maximum_filter(gfr, size=3, mode="constant")[tuple(qi.T)]
    cl = np.log10((10.0 ** m).mean(axis=1))
    cc = np.stack([m[:, 0] - m[:, 1], m[:, 1] - m[:, 2]], axis=1)
    # how much of the roll is brighter: overall, and with a similar colour
    order = np.argsort(-cl, kind="stable")
    cum = np.cumsum(cnt[order]) - cnt[order]
    brighter = np.empty(nc)
    brighter[order] = cum
    cb = np.floor((cc - cc.min(axis=0)) / CH_BIN).astype(np.int64)
    H = np.zeros(tuple(cb.max(axis=0) + 1 + 2 * CH_NB))
    loc = np.empty(nc)
    for i in order:
        a, b = cb[i] + CH_NB
        loc[i] = H[a - CH_NB:a + CH_NB + 1, b - CH_NB:b + CH_NB + 1].sum()
        H[a, b] += cnt[i]
    X = np.stack([
        np.log10(brighter / n_all + 1e-7),
        np.log10(loc / n_all + 1e-7),
        cc[:, 0] - cref[0], cc[:, 1] - cref[1],
        np.log10(cnt / n_all), np.log10(nb / n_all + 1e-9),
        lrs, np.log2(nbfr + 1.0), np.log2(nfr + 1.0),
        cl - anchor,
        cc[:, 0], cc[:, 1], np.minimum(cc[:, 0], cc[:, 1]),
    ], axis=1)
    return {"X": X, "m": m, "cnt": cnt.astype(np.int64), "anchor": anchor,
            "pair_cell": pair_cell, "pair_frame": pair_frame,
            "pair_cnt": pcnt.astype(np.int64)}


# ---------------------------------------------------------------------------
# Film type: colour vs black & white (no model needed)
# ---------------------------------------------------------------------------
# A colour negative's orange mask tints EVERY bright pixel — film base and the
# thin scene alike — while a B&W negative is grey (or one faint scan tint). So the
# mass-weighted median log10(R/G) of the roll's bright colour cells separates
# them: +0.27…+0.35 on all 8 colour ground-truth rolls, 0.000 on the B&W roll
# 2306-07-1 (a bluish July B&W scan: about +0.01). The brightest 1% alone is NOT
# safe: on roll 2512-2601-1 it is neutral light leak.
BW_RG_MAX = 0.15
_I_RG = FEATURE_NAMES.index("rg")


def _weighted_median(vals, weights):
    o = np.argsort(vals, kind="stable")
    c = np.cumsum(weights[o])
    return float(vals[o][min(int(np.searchsorted(c, c[-1] / 2.0)), len(o) - 1)])


def film_type(cells):
    """-> (bw, info) from roll_cells(): bw = BOTH the cells' mass-weighted
    median log10(R/G) and the per-frame median of each frame's own
    mass-weighted median are below BW_RG_MAX. The per-frame statistic keeps a
    few reference frames (a blank lightfield/light-box shot is one neutral,
    very bright cell with huge mass) from outvoting the roll's colour film;
    every frame of a colour negative has the orange mask on its bright pixels,
    while a B&W roll is neutral frame by frame."""
    rg = np.asarray(cells["X"][:, _I_RG], np.float64)
    w = np.asarray(cells["cnt"], np.float64)
    pooled = _weighted_median(rg, w)
    med = pooled
    pf = cells.get("pair_frame")
    if pf is not None and len(pf):
        pc = np.asarray(cells["pair_cell"])
        pw = np.asarray(cells["pair_cnt"], np.float64)
        fmeds = []
        for fi in np.unique(pf):
            m = pf == fi
            fmeds.append(_weighted_median(rg[pc[m]], pw[m]))
        if fmeds:
            med = float(np.median(fmeds))
    bw = pooled < BW_RG_MAX and med < BW_RG_MAX
    return bw, {"median_rg": round(med, 4), "threshold": BW_RG_MAX}


def frame_rg(fp):
    """A frame's OWN orange-mask statistic: the median log10(R/G) of its kept
    bright pixels. Every colour negative frame's brightest pixels carry the
    orange mask (~+0.3..+0.6); a blank neutral lightfield / light-box reference
    frame shot through the empty scanner is ~0."""
    L = fp.get("L")
    if L is None or len(L) == 0:
        return float("nan")
    L = np.asarray(L, np.float64)
    return float(np.median(L[:, 0] - L[:, 1]))


def non_film_frame_mask(frames, bw=False):
    """Boolean mask (one per frame) of NON-film frames: on a COLOUR roll a
    neutral reference frame (frame_rg below BW_RG_MAX — a lightfield /
    light-box shot through the empty scanner, no orange film mask) cannot be
    the film base nor feed the film-base cells: its one huge bright neutral
    cell otherwise wins the roll's base (roll 2103-1). A B&W roll is neutral
    frame by frame, so nothing is excluded there. If every frame would be
    excluded, keep them all (the roll stays analysable)."""
    n = len(frames)
    if bw or n == 0:
        return np.zeros(n, dtype=bool)
    skip = np.array([np.isfinite(rg) and rg < BW_RG_MAX
                     for rg in (frame_rg(fp) for fp in frames)], dtype=bool)
    if skip.all():
        return np.zeros(n, dtype=bool)
    return skip


# ---------------------------------------------------------------------------
# Pooling: score-weighted colour of the densest scored cluster
# ---------------------------------------------------------------------------
MODE_TOP = 400           # mode search among this many highest-weight cells


def cell_weights(z, cnt):
    """Pooling weights p (sum 1) = softmax(score + log mass)."""
    s = np.asarray(z, np.float64) + np.log(np.asarray(cnt, np.float64))
    p = np.exp(s - s.max())
    return p / p.sum()


def pool_mode(m, p, radius):
    """Mode-seeking pooled colour: among the top cells, the one whose radius-
    neighbourhood (worst channel) carries the most weight; then the weighted mean
    of every cell in that neighbourhood. -> (colour (3,), near mask)."""
    m = np.asarray(m, np.float64)
    top = np.argsort(-p, kind="stable")[:MODE_TOP]
    mt, pt = m[top], p[top]
    best, bi = -1.0, top[0]
    for j, i in enumerate(top):
        w = pt[np.abs(mt - mt[j]).max(axis=1) <= radius].sum()
        if w > best:
            best, bi = w, i
    near = np.abs(m - m[bi]).max(axis=1) <= radius
    return (p[near] @ m[near]) / p[near].sum(), near


# ---------------------------------------------------------------------------
# The network, numpy forward: Linear -> GELU (x hidden) -> Linear; the
# ensemble's score is the members' mean logit.
# ---------------------------------------------------------------------------

def _gelu(x):
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def forward(weights, prefix, n_hidden, x):
    """Per-cell logits (C,) of member `prefix` on standardized x (C, F)."""
    h = x
    for i in range(n_hidden):
        p = f"{prefix}l{i}."
        h = _gelu(h @ weights[p + "w"].T + weights[p + "b"])
    return (h @ weights[f"{prefix}head.w"].T + weights[f"{prefix}head.b"])[:, 0]


# ---------------------------------------------------------------------------
# Model I/O + prediction
# ---------------------------------------------------------------------------

def resolve_model_dir(name_or_path):
    """A model NAME (folder under presets/stages/film_base/), a model folder, a
    calibration SESSION folder (its model/ subfolder) or a session's NAME -> the
    folder holding model.json + weights.npz."""
    s = str(name_or_path)
    p = Path(s)
    for cand in (p, p / "model", STAGE_DIR / s, CALIB_DIR / s / "model"):
        if (cand / META_FILE).is_file() and (cand / WEIGHTS_FILE).is_file():
            return cand
    raise FileNotFoundError(
        f"no NN film-base model at {s!r} (looked for {META_FILE} + {WEIGHTS_FILE} "
        f"in it, its model/ subfolder, {STAGE_DIR} and the calibration sessions)")


def model_meta(name_or_path):
    return json.loads((resolve_model_dir(name_or_path) / META_FILE)
                      .read_text(encoding="utf-8"))


def list_models():
    if not STAGE_DIR.is_dir():
        return []
    return sorted(p.name for p in STAGE_DIR.iterdir()
                  if (p / META_FILE).is_file() and (p / WEIGHTS_FILE).is_file())


class FilmBaseModel:
    """A trained film-base model: `meta` (model.json: architecture, pooling
    radius, bias, provenance) + `weights` (standardizer + members)."""

    def __init__(self, meta, weights, path=None):
        if meta.get("kind") != MODEL_KIND:
            raise ValueError(f"not an NN film-base model (kind {meta.get('kind')!r})")
        if int(meta.get("feature_version", -1)) != FEATURE_VERSION:
            raise ValueError(
                f"NN film-base model {path or ''} was trained with feature version "
                f"{meta.get('feature_version')}, this code has {FEATURE_VERSION} — "
                "retrain it (calibration kind film_base_nn)")
        self.meta = meta
        self.weights = weights
        self.path = Path(path) if path else None
        self.members = int(meta["members"])
        self.n_hidden = len(meta.get("hidden") or [])
        self.radius = float(meta["mode_radius"])
        self.bias = np.asarray(meta.get("bias") or [0.0, 0.0, 0.0], np.float64)
        # a B&W roll's own constant correction (one value, every channel): the
        # B&W training rolls' median residual — models trained with B&W rolls
        # (`train_bw`) only; None = the colour bias's channel mean
        bb = meta.get("bias_bw")
        self.bias_bw = None if bb is None else float(bb)
        self.mu = np.asarray(weights["mu"], np.float64)
        self.sd = np.asarray(weights["sd"], np.float64)
        # a SEPARATE B&W network (train_bw 2: trained on B&W rolls only), kept
        # in the same model: meta `bw_net` + its weights under BW_PREFIX. B&W
        # mode runs it; None = B&W mode runs this (colour) network
        self.bw_model = None
        sub = meta.get("bw_net")
        if sub:
            sw = {k[len(BW_PREFIX):]: v for k, v in weights.items()
                  if k.startswith(BW_PREFIX)}
            self.bw_model = FilmBaseModel(
                dict(sub, kind=MODEL_KIND, feature_version=meta.get("feature_version")),
                sw, path)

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

    def scores(self, X):
        x = np.clip((np.asarray(X, np.float64) - self.mu) / self.sd, -8.0, 8.0)
        return np.mean([forward(self.weights, f"m{k}.", self.n_hidden, x)
                        for k in range(self.members)], axis=0)

    def predict_cells(self, cells, bias=True, bw=False):
        """(base log10 colour (3,), pooling weights p, near-mode mask) of a
        roll's cells (exposure-normalized, like the cells). bw=True (a black &
        white roll): one correction on every channel, so it adds no tint — the
        model's B&W bias (`bias_bw`, learned on B&W rolls) when it has one, else
        the colour bias's channel MEAN (the colour rolls' residual: its
        per-channel split would tint a grey base). A model with a separate B&W
        network (`bw_model`) runs THAT on a B&W roll."""
        if bw and self.bw_model is not None:
            return self.bw_model.predict_cells(cells, bias=bias, bw=True)
        p = cell_weights(self.scores(cells["X"]), cells["cnt"])
        col, near = pool_mode(cells["m"], p, self.radius)
        if not bias:
            return col, p, near
        if bw:
            return col - (self.bias_bw if self.bias_bw is not None
                          else self.bias.mean()), p, near
        return col - self.bias, p, near

    def predict_roll(self, frames_pix, stems, factors, bw=False, cells=None):
        """The roll's film base from its frames' frame_pixels (`cells` =
        their roll_cells() when already computed). -> dict(rgb_norm (linear,
        exposure-normalized), winner_index (the frame carrying most of the pooled
        weight), winner_stem, winner_factor, winner_rgb (= rgb_norm x
        winner_factor, the value process_roll transfers to every frame), mass (the
        pooled cluster's share of the weight), cells (count)). bw: a black & white
        roll (see predict_cells) — the colour-trained model picked roll
        2306-07-1's base within 0.009 D of the user's (the grey search: 0.059)."""
        if cells is None:
            cells = roll_cells(frames_pix)
        col, p, near = self.predict_cells(cells, bw=bw)
        # the frame contributing most of the near-mode weight
        sel = near[cells["pair_cell"]]
        w = (p[cells["pair_cell"][sel]] * cells["pair_cnt"][sel]
             / cells["cnt"][cells["pair_cell"][sel]])
        per_frame = np.bincount(cells["pair_frame"][sel], weights=w,
                                minlength=len(frames_pix))
        wi = int(np.argmax(per_frame))
        rgb_norm = 10.0 ** col
        fac = float(factors[wi])
        return {"rgb_norm": [float(v) for v in rgb_norm], "winner_index": wi,
                "winner_stem": stems[wi], "winner_factor": fac,
                "winner_rgb": [float(v) * fac for v in rgb_norm],
                "mass": float(p[near].sum()), "cells": int(len(p)),
                "model": self.name}


def base_mask(fp, rgb_norm, radius=0.02):
    """Canonical-resolution boolean mask of a frame's pixels within `radius`
    (worst channel, D) of the base colour — for the display / GT rect."""
    ch, cw = fp["canon"]
    mask = np.zeros((ch, cw), bool)
    near = np.abs(fp["L"] - np.log10(np.asarray(rgb_norm))).max(axis=1) <= radius
    mask[fp["y"][near], fp["x"][near]] = True
    return mask


# the display / GT rect of the base (largest_mask_rect): found on a coarse grid
RECT_STRIDE_FRAC = 0.004   # coarse-cell side, frac of width (resolution-invariant)
RECT_SOLID_FRAC = 0.7      # a cell counts when this fraction of its pixels is set


def largest_true_rectangle(mask):
    """Largest axis-aligned all-True rectangle in a boolean 2D array.

    Classic histogram/stack method, O(H*W): row by row, `heights[c]` counts
    consecutive True cells ending at this row, then the maximal rectangle under
    that histogram is found with a monotonic stack. Returns (x, y, w, h, area)
    in mask coordinates; area 0 (and a degenerate rect) if the mask is all-False.
    The per-row stack runs in Python, so callers pass a COARSE mask
    (largest_mask_rect) to keep it cheap.
    """
    H, W = mask.shape
    heights = np.zeros(W, dtype=np.int32)
    best = (0, 0, 0, 0, 0)
    for row in range(H):
        heights = np.where(mask[row], heights + 1, 0)
        hl = heights.tolist()
        stack = []                       # indices of non-decreasing-height bars
        c = 0
        while c <= W:
            cur = hl[c] if c < W else 0
            if not stack or cur >= hl[stack[-1]]:
                stack.append(c)
                c += 1
            else:
                top = stack.pop()
                ht = hl[top]
                left = stack[-1] + 1 if stack else 0
                area = ht * (c - left)
                if area > best[4]:
                    best = (left, row - ht + 1, c - left, ht, area)
    return best


def largest_mask_rect(mask):
    """Largest inscribed rectangle of a boolean mask, found on a COARSE grid (the
    per-row stack is Python): a coarse cell counts when >= RECT_SOLID_FRAC of its
    pixels are set; the cell size is a fraction of width, so this is
    resolution-invariant. Returns ((x, y, w, h) px of `mask`, area as a frame-area
    FRACTION) or None when no cell is solid. (The display rect of the NN base on
    its winner frame — auto_negadoctor._nn_film_base.)"""
    h, w = mask.shape
    stride = max(int(round(w * RECT_STRIDE_FRAC)), 1)
    cw, ch = max(w // stride, 1), max(h // stride, 1)
    coarse = cv2.resize(mask.astype(np.float32), (cw, ch),
                        interpolation=cv2.INTER_AREA)
    solid = coarse >= RECT_SOLID_FRAC
    cx, cy, crw, crh, carea = largest_true_rectangle(solid)
    if carea == 0:
        return None
    # Map the coarse rectangle back to `mask` pixels.
    sx, sy = w / cw, h / ch
    px = max(0, min(int(round(cx * sx)), w - 1))
    py = max(0, min(int(round(cy * sy)), h - 1))
    pw = min(max(int(round(crw * sx)), 1), w - px)
    ph = min(max(int(round(crh * sy)), 1), h - py)
    return (px, py, pw, ph), float(carea) / float(cw * ch)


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
            m = FilmBaseModel.load(d)
            _CACHE.clear()
            _CACHE[key] = m
        return m


# ---------------------------------------------------------------------------
# Training knobs of the calibration kind `film_base_nn` (the manager's "method
# parameters"; tests/film_base_nn_train.py reads them) + in-manager help.
# Torch-free so the manager can show them without the `nn` dependency group.
# ---------------------------------------------------------------------------
# Defaults = the leave-one-roll-out sweep of 2026-12-01 over the 8 film-base
# ground-truth rolls (specs/10 "Results"): one hidden layer of 16, mode radius
# 0.01 D, the bias correction on.
TRAIN_DEFAULTS = {
    "base_preset": "",          # "" = the active preset (NEGA_PRESET / default)
    "hidden": "16",
    "ensemble": 5,
    "epochs": 400,
    "lr": 1e-2,
    "weight_decay": 1e-3,
    "w_pool": 1.0,
    "pos_d": 0.015,
    "mode_radius": 0.01,
    "bias": 1,
    "train_bw": 0,              # 0 colour only / 1 mixed / 2 separate B&W net
    "seed": 0,
    "device": "cpu",
    "model": "",                # evaluate: the model to score ("" = the baseline)
    "session": "",              # refold: the session whose fold models to rebuild
}
METHOD_KEYS = {
    "train": [k for k in TRAIN_DEFAULTS if k not in ("model", "session")],
    "evaluate": ["base_preset", "model"],
    "refold": ["base_preset", "session"],
}
TOLERANCE_DEFAULTS = {"base_tol_d": 0.02}


def method_params():
    return {m: [(k, type(TRAIN_DEFAULTS[k]), TRAIN_DEFAULTS[k]) for k in keys]
            for m, keys in METHOD_KEYS.items()}


def tolerance_fields():
    return [(k, float) for k in TOLERANCE_DEFAULTS]


GUIDE_FILE = Path(__file__).resolve().parent / "docs" / "calibration_film_base_nn.md"

METHOD_DOCS = {
    "train": (
        "TRAIN a network that picks the roll's film base COLOUR directly from the "
        "colours of all its frames (no rectangle search). Tick 'cross-validate' for "
        "the honest test: one model per roll, trained WITHOUT that roll and scored "
        "on it against the base preset's own film base (its model) → the ADOPT / "
        "DON'T verdict. Tick 'cv final fit' to also train the model you can adopt (on "
        "ALL rolls), written to the session's model/ folder."),
    "evaluate": (
        "SCORE an existing film-base model without training ('model' = a name "
        "under presets/stages/film_base/, a model folder, or a calibration "
        "session). Main use: a NEW roll it never saw. Leave 'model' empty to "
        "score the base preset's own film base alone. Needs no torch."),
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
    "base_preset": "Preset whose vignette the frames are corrected with, and whose "
                   "own film base (its model) is the baseline the model must "
                   "beat. "
                   "Empty = 'default' (or $NEGA_PRESET) — NOT presets/active.txt.",
    "hidden": "Hidden layer sizes of the cell-scoring network, comma-separated. "
              "Empty = linear (lost badly: it can't say 'bright AND orange').",
    "ensemble": "Networks trained with different seeds; their cell scores are "
                "averaged.",
    "epochs": "Full-batch training steps (Adam).",
    "lr": "Adam learning rate.",
    "weight_decay": "Adam weight decay (a pull toward small weights).",
    "w_pool": "Weight of the POOLED colour's error in the loss (next to the "
              "per-cell 'is this the base colour' classification).",
    "pos_d": "A colour cell counts as 'the base' for the per-cell labels when it "
             "is within this density (worst channel) of your approved colour.",
    "mode_radius": "The base = the weighted colour of the strongest cluster: cells "
                   "within this density (worst channel) of the best cell.",
    "bias": "1 = subtract the training rolls' median residual (a constant colour "
            "correction, learned with the model: the colour rolls' per channel; "
            "with train_bw also the B&W rolls' own, one value for every "
            "channel). 0 = off.",
    "train_bw": "How the black & white rolls take part in training. 0 (default) "
                "= only the colour rolls train the network; B&W rolls run it in "
                "its B&W mode. 1 = the B&W rolls train the same network too, with "
                "their own constant correction (lost 2026-12-12). 2 = a SEPARATE "
                "B&W network, trained on the B&W rolls only and run only on B&W "
                "rolls (kept inside the same model); the colour network is as "
                "with 0. Either way every B&W roll with an approved base is "
                "SCORED (in B&W mode, held out) and counts in the verdict.",
    "seed": "Random seed of the first member (member k uses seed + k).",
    "device": "cpu (default — the network is tiny) / cuda / auto.",
    "model": "evaluate: the model to score — a name under presets/stages/"
             "film_base/, a model folder, or a calibration session. Empty = the "
             "baseline film base alone.",
}

TOLERANCE_DOCS = {
    "base_tol_d": "A roll's film base counts as RIGHT when its worst-channel "
                  "density error vs your approved base is at most this (D). "
                  "Default 0.02 — the film_base kind's tolerance.",
}

TOGGLE_DOCS = {
    "cross_validate": "Leave-one-roll-out: train one model per roll WITHOUT that "
                      "roll and score it there — the honest unseen-roll numbers "
                      "and the ADOPT / DON'T verdict (no roll the baseline film "
                      "base gets right may go wrong; fewer wrong rolls, or as few "
                      "and no larger error). Needs ≥2 rolls.",
    "cv_final_fit": "After the folds, also train the final model on ALL rolls and "
                    "write it to the session's model/ folder (Results → Adopt as "
                    "stage preset… installs it). Off = verdict only.",
}


def calibration_docs():
    """The `film_base_nn` entry of CalibrationAdapter.docs."""
    try:
        guide = GUIDE_FILE.read_text(encoding="utf-8")
    except OSError:
        guide = ""
    return {"methods": METHOD_DOCS, "knobs": KNOB_DOCS,
            "tolerances": TOLERANCE_DOCS, "toggles": TOGGLE_DOCS, "guide": guide}
