"""Scanner banding, part 2: the roll's FAINT column pattern (specs/12 "Faint
bands").

Besides its main stripe (banding.py), a film scanner leaves fainter vertical
bands across every frame of a roll: a small gain error per sensor column, per
channel (2208-1, PrimeFilm XEs: ~0.2–0.5% RMS, bands ~1–4% of the long side
wide, visible in skies and shadows). They sit at the same sensor columns on every
frame — aligned on the main stripe, which marks where the scanner's crop put the
sensor — while their strength varies per frame (0.5–1.2x) and their shape drifts
slowly along the roll.

The model, per channel c, for frame f (log of the scanner file's values, rows
binned; s = the sensor column = (j - pos_f) * dir_f, j the file's column along
the main band's normal, pos_f the main stripe, dir_f = -1 when the frame shows it
in its first half — turned the other way):

    log I_f(row, j) = scene(row, j) + e_f(j)
    scene: a quadratic along each smooth run of a row bin (runs cut at CHUNK_FRAC)
    e_f(j) = w1 T_near,f(s) + w2 T_roll(s) + r_f(j)

  s        WHOLE sensor pixels (align): the scanner crops whole pixels, so the
           main stripe sits at the same fraction of a pixel in every frame; its
           measured position only picks the integer offset. A frame measured off
           by more than half a pixel is moved by its narrow bands (register);
  T_roll   the joint fit over every frame's smooth areas: the fixed point "T =
           the median over frames of (log value - the scene fitted to log value
           - T)", Anderson-accelerated, band-limited only afterwards;
  T_near,f the median of the profiles of the NEAR frames nearest in scan order
           (the frame itself included) — the pattern drifts along a roll;
  w        the frame's own mix of the two: ridge least squares of its profile on
           the templates' own profiles after the same scene fits, band-passed;
  r_f      what is left on the frame's own smooth areas, each band of widths
           kept by the share of it that repeats in both halves of the frame's
           rows (a sensor column's error is in every row, a scene leftover is
           not), faded in past the border.

A sensor column can also carry an ADDITIVE error (an offset: the same amount
added at every brightness, so it shows most in the shadows — 2208-1: one blue
column, ~0.0025 of full scale, and one green, ~0.0016). It is no gain, so it is
found first and taken out of the data the gain model is fitted on (find_offsets):
per frame and column the value against the median of its neighbours, fitted as
a + k x brightness over the column's smooth row bins (a needs the brightness to
change along the column: a frame whose column is even tells little, and counts
little — each frame by its fit's precision, capped so that no frame decides
alone); a column whose offset a is the same on the roll's frames (its weighted
median far above its standard error, the same sign on most of the weight, a
visible share of the channel's dark level) is one, and each frame gets the
weighted median of its nearest frames in scan order (the offset drifts).
Each frame's outer BORDER_FRAC is left out of everything: the crop margin /
film edge there follows the frame, not the sensor; the frame's border gets the
templates the other frames' interiors measured there.
The correction is band-limited to widths below HP_FRAC of the long side (wider
structure can't be told from the scene's own gradients).

Checked on 2208-1 by predicting held-out row stripes of every frame (the scene
refitted to the CORRECTED data — measuring the uncorrected data makes any
correction of wide bands look harmful): the median frame's leftover at widths
0.9–3.6% of the long side fell from 0.19/0.20/0.23% (R/G/B) to 0.14/0.15/0.17%,
near its measurement noise 0.14/0.14/0.16%;
on the user's areas, e.g. raw0007's seat 0.55% -> 0.03% (noise 0.03%).

The correction (section 4) is ONE gain field per frame: the main stripe's gain
(banding.py measures it), times the faint pattern's, times — in an offset
column — 1 - a / value per block of rows (an offset is a gain that varies with
the value down the column; OFF_ROWS blocks, from the scanner file's own
values). In darktable (one frame): a raster mask file of ours (PFM in the
scanner file's own orientation, the n file columns x 2 rows — OFF_ROWS with an
offset column —, per channel the fraction of that channel's exposure each pixel
needs) read by three rasterfile instances (one channel each), and three
exposure instances — one per channel through darktable's RGB red / green / blue
blend modes — masked by them, right after the rasterfile module in the pipe
(before flip). Exposure can only scale one way, so the field is made cut-only
per channel (the pixel needing the most brightening stays, the rest darkened
relative to it): a small per-channel level change, which the analysis sees too
(apply_export). darktable 5.6 wires at most three raster masks of one image
correctly (measured: with more, every middle consumer reads the same one), so
everything rides in these three. darktable's rasterfile module caches a mask by
its PARAMETERS (path + file name), never re-reading a changed file: every
mask's name carries a hash of its content.

All sizes are fractions of the file's long side (n) or short side (m).
"""
import base64
import hashlib
import math
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import banding as _banding


def _nanmedian(a, axis):
    """np.nanmedian along `axis` without the all-nan slice warning (those come
    out nan). The all-nan slices are left out instead of silenced: this runs
    in worker threads, and warnings.catch_warnings is not thread-safe (one
    thread restores the filters while another is inside — the warnings leaked
    on 2208-1)."""
    a = np.moveaxis(np.asarray(a, dtype=float), axis, 0)
    ok = ~np.isnan(a).all(axis=0)
    if ok.all():
        return np.nanmedian(a, axis=0)
    out = np.full(ok.shape, np.nan)
    if ok.any():
        out[ok] = np.nanmedian(a[:, ok], axis=0)
    return out


def _colmedian(E):
    """The median of each column of E (rows x columns), nan ignored; nan for a
    column without values. A sort (nan last) — np.nanmedian is ~10x slower on
    the frames' few hundred row bins."""
    S = np.sort(E, axis=0)
    cnt = np.sum(np.isfinite(E), axis=0)
    cols = np.arange(E.shape[1])
    lo = np.maximum((cnt - 1) // 2, 0)
    hi = np.maximum(cnt // 2, 0)
    m = 0.5 * (S[lo, cols].astype(np.float64) + S[hi, cols])
    m[cnt == 0] = np.nan
    return m, cnt

VERSION = 5                 # the version of the WHOLE scanner-banding fix (banding.py
                            # main stripe too): bump when what it finds changes. It keys
                            # the analysis cache + the calibration datasets' caches
                            # (auto_negadoctor.banding_signature), and a ground-truth
                            # session made with another version offers the update
                            # (debug UI: Ground truth -> Update scanner banding fix)

# --- smooth areas (fractions of the long side n / short side m) -------------
BIN_FRAC = 0.0067           # rows per bin, share of m (2208-1: 16 rows)
TEX_FRAC = 0.0088           # texture window, share of n (31 px)
TEX_REL = 1.5               # smooth: texture <= this x the frame's 20th percentile
FLOOR = 0.03                # darker pixels (file value) are left out
CHUNK_FRAC = 0.09           # smooth runs are cut into pieces this long (share of n)
MINLEN_FRAC = 0.0135        # shorter smooth runs are left out
REJECT = 1.5                # runs the scene quadratic fits worse than this x the median: out
BORDER_FRAC = 0.01          # each frame's outer 1% (both ends of n) is left out: the
                            #     scanner's crop margin / the film edge, which follows
                            #     the FRAME, not the sensor (2208-1: 4% RMS at the first
                            #     column; the roll's template 1.6-3.2% where frames'
                            #     edges fell, vs 0.33%). There a frame gets the template
                            #     the other frames' interiors measured

# --- the pattern ---------------------------------------------------------------
HP_FRAC = 0.073             # widths kept: below this share of n (255 px)
MIX_LO_FRAC = 0.00114       # the mix is fitted on widths from here ...
MIX_HI_FRAC = 0.073         # ... to here (4 .. 256 px)
ITERS = 12                  # joint-fit rounds (Anderson-accelerated)
ANDERSON = 5                # ... remembering this many earlier rounds
MIN_FRAMES = 4              # a template column needs this many frames
REG_HI_FRAC = 0.0093        # registration on the narrow bands: widths up to this (33 px)
REG_MAX_FRAC = 0.005        # a frame moves at most this share of n (18 px) ...
REG_MIN_LAG = 0.6           # ... when its correlation peaks this far off (of a PIXEL:
                            #     the crops' own unit; aligned frames scatter +-0.2) ...
REG_MIN_R = 0.3             # ... at a correlation of at least this
REG_WINDOWS = 8             # the correlation: the mean over this many stretches of
                            #     the frame (one busy stretch can't decide it)
REG_ROUNDS = 2              # registration rounds (template -> shifts -> template)
MIN_BINS = 4                # a frame's column needs this many row bins
NEAR = 8                    # neighbours in scan order (+ the frame itself)
RIDGE = 0.05                # of the mix fit (share of the mean diagonal)
EDGE_FRAC = 0.005           # the frame's own part fades in over 0.5% past the border
OWN_BANDS = (0.004, 0.016)  # ... and is kept per band of widths (split here, share of n)
                            #     by how much of it repeats in both halves of its rows
MAX_CORR = 0.03             # |log gain| of the faint pattern per column, at most
MIN_RMS = 0.0002            # a frame whose correction is below 0.02% RMS: none

# --- offset columns (a sensor column's ADDITIVE error, per channel) -------------
OFF_NB = (2, 3, 4)          # a column against the median of these neighbours each side
OFF_SPREAD = 0.03           # a frame's fit needs the brightness along the column to vary
                            #     this much (relative std): else gain and offset are one
                            #     (a frame whose column varies little gets little weight)
OFF_WCAP = 2.0              # the roll: a frame's weight (1 / its fit's variance) at most
                            #     this x the column's median weight (no frame decides alone)
OFF_Z = 5.5                 # ... the weighted median offset / its standard error
OFF_SIGN = 0.85             # ... the same sign on at least this share of the weight
OFF_MIN = 0.01              # ... and at least this share of the channel's dark level
                            #     (the roll's 5th percentile): what it does to the shadows
OFF_ROWS = 25               # darktable: the offset as a gain per row block (the mask file
                            #     gets this many rows, 4% of the short side each)
OFF_FACTOR = (0.5, 1.5)     # ... a row block's factor clipped to this

# --- darktable -----------------------------------------------------------------
MULTI_NAME = "auto_negadoctor pattern"     # + " R" / " G" / " B": our instances
RASTERFILE_MODVERSION = 1
RASTER_MODES = (1, 2, 4)                   # rasterfile mode: the PFM's R / G / B
CHANNEL_BLEND = (0x21, 0x22, 0x23)         # blend mode: RGB red / green / blue
_MASK_ENABLED, _MASK_RASTER = 1, 8
BLEND_RASTER_INSTANCE_OFFSET = 408         # blendop v14: raster_mask_instance (int32)
_RASTERFILE_MAXFILE = 2048
PFM_SUFFIX = ".banding-"                   # <source stem>.banding-<hash>.pfm


# ===========================================================================
# 1. A frame's smooth areas
# ===========================================================================

class Frame:
    """One frame's data for the pattern fit (prepare)."""


def _odd(k):
    k = max(3, int(round(k)))
    return k if k % 2 else k + 1


def read_source(path, band):
    """The scanner file as float32 RGB [0, 1], turned so the main band's normal
    runs along x (columns = sensor columns), with the main stripe's gain applied
    (banding._gain_full): the pattern is what is left after it."""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise RuntimeError(f"cannot read {path}")
    scale = {np.dtype(np.uint16): 65535.0, np.dtype(np.uint8): 255.0}.get(raw.dtype, 1.0)
    if raw.ndim == 2:
        raw = np.repeat(raw[:, :, None], 3, axis=2)
    rgb = raw[:, :, 2::-1].astype(np.float32) / np.float32(scale)
    if (rgb.shape[1], rgb.shape[0]) != (band["w"], band["h"]):
        raise RuntimeError(f"{rgb.shape[1]}x{rgb.shape[0]}, the band was measured on "
                           f"{band['w']}x{band['h']}")
    if band["axis"] == "y":
        rgb = np.ascontiguousarray(rgb.transpose(1, 0, 2))
    rgb *= _banding._gain_full(band).astype(np.float32)[None, :, None]
    return rgb


def prepare(stem, rgb, band, unit=1.0):
    """The frame's smooth areas, rows binned: Frame with L (3, R, n) = the mean
    log value per bin and column over the bin's smooth pixels, the smooth runs
    of each bin row (cr, cs, ct: bin row, first, end column), and s = each
    column's sensor coordinate in REFERENCE pixels (`unit` = this file's pixels
    per reference pixel: 1, or an integer for a scan at a multiple of the roll's
    resolution)."""
    H, n = rgb.shape[:2]
    lum = rgb.mean(axis=2)
    lgl = np.log(np.maximum(lum, 1e-5))
    k = _odd(n * TEX_FRAC)
    hp2 = lgl - cv2.blur(lgl, (k, k))
    tex = np.sqrt(cv2.blur(hp2 * hp2, (k, k)))
    valid = lum > FLOOR
    if valid.sum() < 1000:
        raise RuntimeError("frame too dark")
    keep = valid & (tex <= TEX_REL * float(np.quantile(tex[valid], 0.2)))
    b = max(2, int(round(min(H, n) * BIN_FRAC)))
    R = H // b
    kb = keep[:R * b].reshape(R, b, n)
    cnt = kb.sum(axis=1)
    ok = cnt >= b - max(1, b // 8)
    eb = max(1, int(round(n * BORDER_FRAC)))
    ok[:, :eb] = False                     # the border: see BORDER_FRAC
    ok[:, n - eb:] = False
    f = Frame()
    f.stem, f.n, f.R, f.band, f.unit = stem, n, R, band, float(unit)
    f.ok = ok
    f.L = np.empty((3, R, n), np.float32)
    for c in range(3):
        lg = np.log(np.maximum(rgb[:R * b, :, c], 1e-5)).reshape(R, b, n)
        f.L[c] = np.where(kb, lg, 0.0).sum(axis=1) / np.maximum(cnt, 1)
    pos = float(band["pos"])
    f.dir = -1.0 if pos / n < 0.5 else 1.0
    f.s = (np.arange(n) - pos) * f.dir / f.unit
    chunk = max(8, int(round(n * CHUNK_FRAC)))
    minlen = max(4, int(round(n * MINLEN_FRAC)))
    rs, ss, ts = [], [], []
    for r in range(R):
        m = np.concatenate([[False], ok[r], [False]])
        d = np.diff(m.astype(np.int8))
        for a, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            if e - a < minlen:
                continue
            # cuts staggered between bins: a fraction of the chunk (golden-ratio
            # sequence), the same at any resolution
            off = int(((r * 0.6180339887) % 1.0) * chunk)
            cuts = [a] + [p for p in range(a + (off - a) % chunk, e, chunk)
                          if p - a >= minlen and e - p >= minlen] + [e]
            for s0, t0 in zip(cuts[:-1], cuts[1:]):
                rs.append(r), ss.append(s0), ts.append(t0)
    f.cr, f.cs, f.ct = (np.array(v, dtype=np.int64) for v in (rs, ss, ts))
    N = (f.ct - f.cs).astype(np.float64)
    f.N, f.cm = N, (f.cs + f.ct - 1) / 2.0
    f.su2 = N * (N * N - 1) / 12.0
    f.su4 = N * (N * N - 1) * (3 * N * N - 7) / 240.0
    # the runs' cells, flat (row-major): each run is contiguous there, in run order
    lens = (f.ct - f.cs).astype(np.int64)
    f.starts = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
    f.q = np.repeat(np.arange(len(lens)), lens)
    f.flat = (np.repeat(f.cr * n + f.cs, lens)
              + np.arange(int(lens.sum())) - np.repeat(f.starts, lens))
    f.u = (f.flat % n) - f.cm[f.q]                     # column - the run's centre
    return f


def _chunk_fit(f, y, use):
    """Closed-form quadratic per smooth run on y (R, n): the fitted field (nan
    outside the runs in `use`) and each run's residual RMS."""
    yi = y.ravel()[f.flat].astype(np.float64)
    u = f.u
    if len(f.starts) == 0:
        return np.full((f.R, f.n), np.nan), np.zeros(0)
    Sy = np.add.reduceat(yi, f.starts)
    Suy = np.add.reduceat(yi * u, f.starts)
    Su2y = np.add.reduceat(yi * u * u, f.starts)
    Syy = np.add.reduceat(yi * yi, f.starts)
    c1 = Suy / f.su2
    det = f.su4 * f.N - f.su2 * f.su2
    c2 = (Su2y * f.N - f.su2 * Sy) / det
    c0 = (f.su4 * Sy - f.su2 * Su2y) / det
    rms = np.sqrt(np.maximum(Syy - (c0 * Sy + c1 * Suy + c2 * Su2y), 0) / f.N)
    q = f.q
    keep = use[q]
    fit = np.full(f.R * f.n, np.nan)
    fit[f.flat[keep]] = (c0[q] + c1[q] * u + c2[q] * u * u)[keep]
    return fit.reshape(f.R, f.n), rms


def _runs_used(f, y, rowsel=None, iters=3):
    """The smooth runs (of the selected row bins) the scene quadratic fits on y
    no worse than REJECT x the median."""
    base = np.ones(len(f.cr), bool) if rowsel is None else rowsel[f.cr]
    use = base.copy()
    for _ in range(iters):
        _fit, rms = _chunk_fit(f, y, use)
        if not base.any():
            break
        use = base & (rms <= REJECT * np.median(rms[base]))
    return use


def profile(f, ch, pred, rowsel=None, iters=3, use=None):
    """The frame's column profile of channel ch: the median over the selected
    row bins of (log value - scene), the scene fitted to (log value - pred) —
    pred = the pattern the frame is assumed to have, so the scene can't swallow
    it. Runs the scene fits worse than REJECT x the median are dropped (`use`:
    the runs, else found here). -> (profile, its standard error, row bins per
    column); nan where fewer than MIN_BINS."""
    L = f.L[ch]
    y = L - pred[None, :]
    if use is None:
        use = _runs_used(f, y, rowsel, iters)
    fit, _ = _chunk_fit(f, y, use)
    E = L - fit
    m, cnt = _colmedian(E)
    mad, _ = _colmedian(np.abs(E - m[None, :]))
    # the median's standard error from the MAD (normal-equivalent)
    se = 1.4826 * 1.2533 * mad / np.sqrt(np.maximum(cnt, 1))
    m[cnt < MIN_BINS] = np.nan
    return m, se, cnt


# ===========================================================================
# 2. The roll's templates
# ===========================================================================

def _box(p, k):
    return cv2.blur(p[None, :].astype(np.float64), (int(k), 1),
                    borderType=cv2.BORDER_REFLECT)[0]


def _nanbox(p, k):
    ok = np.isfinite(p)
    return _box(np.where(ok, p, 0.0), k) / np.maximum(_box(ok.astype(float), k), 1e-6)


def _highpass(p, k):
    """p minus its (nan-aware) box mean over k: the widths below k; nan stays."""
    return p - _nanbox(p, k)


def _bandpass(p, lo, hi):
    ok = np.isfinite(p)
    return np.where(ok, _nanbox(p, lo) - _nanbox(p, hi), np.nan)


class Grid:
    """The sensor grid (reference pixels) the roll's templates live on."""

    def __init__(self, frames):
        lo = min(float(f.s.min()) for f in frames)
        hi = max(float(f.s.max()) for f in frames)
        self.g0 = int(math.floor(lo)) - 2
        self.size = int(math.ceil(hi)) + 3 - self.g0
        self.ref = ref = float(np.median([f.n / f.unit for f in frames]))
        self.hp = _odd(ref * HP_FRAC)
        self.mix_lo = max(2, int(round(ref * MIX_LO_FRAC)))
        self.mix_hi = _odd(ref * MIX_HI_FRAC)
        for f in frames:
            f.gi = np.clip(np.round(f.s).astype(int) - self.g0, 0, self.size - 1)

    def at(self, f, t):
        """Template t (on the grid) at the frame's columns (exact sensor coordinate)."""
        return np.interp(f.s, np.arange(self.size) + self.g0, t)

    def band(self, t):
        """t band-limited to widths below HP_FRAC; 0 where t is nan."""
        h = _highpass(t, self.hp)
        return np.where(np.isfinite(h), h, 0.0)


def align(frames):
    """Puts the frames at the roll's resolution on ONE integer sensor grid.

    The scanner crops whole sensor pixels, so its main stripe sits at the same
    fraction of a pixel in every frame (2208-1: ~0.5); the measured position
    wobbles by a tenth of a pixel, which rounded half the frames one pixel off
    the others — the narrow bands then smeared in the templates and missed in
    the correction. Each frame's offset is rounded relative to the roll's
    common phase instead."""
    one = [f for f in frames if f.unit == 1.0]
    if not one:
        return
    off = np.array([-f.dir * float(f.band["pos"]) for f in one])   # s = dir*j + off
    phase = float(np.angle(np.mean(np.exp(2j * np.pi * off))) / (2 * np.pi))
    for f, o in zip(one, off):
        f.shift = int(round(o - phase))
        f.s = f.dir * np.arange(f.n, dtype=np.float64) + f.shift


def _shifted(t, d):
    """y[g] = t[g + d] (nan past the end)."""
    y = np.full_like(t, np.nan)
    if d >= 0:
        y[:len(t) - d] = t[d:]
    else:
        y[-d:] = t[:len(t) + d]
    return y


def register(frames, T, profs, grid):
    """Moves each frame at the roll's resolution by the whole sensor pixels that
    line its narrow bands (widths up to REG_HI_FRAC) up with the roll's template
    T: at most REG_MAX_FRAC of n, when the correlation (at least REG_MIN_R;
    the mean of REG_WINDOWS stretches' own) peaks REG_MIN_LAG of a pixel or
    more off (sub-pixel, a parabola through the best lag) — a main stripe
    measured off by more than half a pixel (2208-1: raw0026 and raw0027 by
    one). -> {stem: shift} (applied to f.s; build a new Grid)."""
    hi = _odd(grid.ref * REG_HI_FRAC)
    K = max(1, int(round(grid.ref * REG_MAX_FRAC)))
    tb = _bandpass(T, grid.mix_lo, hi)
    moved = {}
    for f in frames:
        if f.unit != 1.0 or f.stem not in profs:
            continue
        x = _bandpass(profs[f.stem].astype(np.float64), grid.mix_lo, hi)
        cols = np.flatnonzero(np.isfinite(x))
        if len(cols) < REG_WINDOWS * 50:
            continue
        edges = np.linspace(cols[0], cols[-1] + 1, REG_WINDOWS + 1).astype(int)
        curves = []
        for a, b in zip(edges[:-1], edges[1:]):
            rw = np.full(2 * K + 1, np.nan)
            for i, d in enumerate(range(-K, K + 1)):
                y = _shifted(tb, d)[a:b]
                ok = np.isfinite(x[a:b]) & np.isfinite(y)
                if ok.sum() > 50:
                    rw[i] = np.corrcoef(x[a:b][ok], y[ok])[0, 1]
            if np.isfinite(rw).all():
                curves.append(rw)
        if len(curves) < REG_WINDOWS // 2:
            continue
        rs = np.mean(curves, axis=0)
        best = int(np.argmax(rs))
        if not 0 < best < 2 * K or rs[best] < REG_MIN_R:
            continue
        c = rs[best - 1] - 2 * rs[best] + rs[best + 1]
        peak = best - K + (0.5 * (rs[best - 1] - rs[best + 1]) / c if c < 0 else 0.0)
        d = int(round(peak))
        if d and abs(peak) >= REG_MIN_LAG:
            f.s = f.s + d
            f.shift = getattr(f, "shift", 0) + d
            moved[f.stem] = d
    return moved


def roll_template(frames, ch, grid, iters=ITERS, workers=8):
    """The joint fit over `frames` (channel ch): (T on the grid — NOT
    band-limited, nan where fewer than MIN_FRAMES frames see a column; {stem:
    the frame's own column profile on the grid, the scene fitted against T}).
    Only frames at the roll's resolution (unit 1) shape it.

    T is the fixed point T = median over frames of (log value - the scene
    fitted to log value - T), solved by Anderson acceleration. The caller
    band-limits it (Grid.band): a band limit inside the loop moves the fixed
    point itself — the bands at widths near HP_FRAC came out ~15% too weak."""
    fr = [f for f in frames if f.unit == 1.0]
    uses = {f.stem: np.ones(len(f.cr), bool) for f in fr}
    profs = np.full((len(fr), grid.size), np.nan, np.float32)

    def one(i, b, it):
        f = fr[i]
        fit, rms = _chunk_fit(f, f.L[ch] - b[f.gi][None, :], uses[f.stem])
        if 1 <= it <= 2:                    # then fixed: the iteration stays one map
            uses[f.stem] = rms <= REJECT * np.median(rms)
        m, cnt = _colmedian(f.L[ch] - fit)
        m[cnt < MIN_BINS] = np.nan
        row = np.full(grid.size, np.nan, np.float32)
        row[f.gi] = m
        profs[i] = row

    def F(b, it):
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            list(ex.map(lambda i: one(i, b, it), range(len(fr))))
        bn = _nanmedian(profs, 0)
        sup = np.isfinite(bn) & (np.sum(np.isfinite(profs), 0) >= MIN_FRAMES)
        return np.where(sup, bn, 0.0), sup

    x = np.zeros(grid.size)
    dX, dF = [], []
    xp = fp = None
    for it in range(iters):
        g, sup = F(x, it)
        fk = np.where(sup, g - x, 0.0)
        if fp is not None:
            if np.linalg.norm(fk) > 2 * np.linalg.norm(fp):
                dX, dF = [], []             # a bad step: start the memory again
            else:
                dX.append(x - xp)
                dF.append(fk - fp)
                dX, dF = dX[-ANDERSON:], dF[-ANDERSON:]
        xp, fp = x, fk
        if dF:
            A = np.stack(dF, 1)
            gam = np.linalg.lstsq(A, fk, rcond=1e-6)[0]
            x = g - (np.stack(dX, 1) + A) @ gam
        else:
            x = g
        x = np.where(sup, x, 0.0)
    return np.where(sup, g, np.nan), {f.stem: profs[i] for i, f in enumerate(fr)}


def near_template(profs, order, stem, grid, near=NEAR):
    """The median of the column profiles of the `near` frames nearest to `stem`
    in scan order (`order`: the roll's stems, scanned first first), the frame
    itself included; not band-limited (nan where too few frames)."""
    have = [s for s in order if s in profs]
    if stem not in order or not have:
        return np.full(grid.size, np.nan)
    i = order.index(stem)
    pick = sorted(have, key=lambda s: (abs(order.index(s) - i), order.index(s)))[:near + 1]
    stack = np.array([profs[s] for s in pick])
    t = _nanmedian(stack, 0)
    t[np.sum(np.isfinite(stack), 0) < min(MIN_FRAMES, len(pick))] = np.nan
    return t


# ===========================================================================
# 2b. Offset columns
# ===========================================================================

def _shift_cols(a, d, fill):
    """y[:, j] = a[:, j + d] (fill past the ends)."""
    y = np.full_like(a, fill)
    if d > 0:
        y[:, :-d] = a[:, d:]
    elif d < 0:
        y[:, -d:] = a[:, :d]
    else:
        y[:] = a
    return y


def offset_fit(f, ch):
    """Each file column's additive error in the frame, channel ch: per smooth
    row bin, the column's value minus the median of its neighbours (OFF_NB
    each side; a lone hot neighbour can't move it), fitted d = A + k I over the
    bins (I = the neighbours' value) — A the offset, k a gain of the column's
    own. -> (A, se) (n,) each: the offset and its standard error (from the
    fit's residuals), in the analysis' units — the main stripe's gain applied —,
    nan where the fit can't tell them apart: too few bins, or a brightness that
    varies less than OFF_SPREAD along the column."""
    L = f.L[ch].astype(np.float64)
    valid = f.ok.copy()
    nbs = []
    for d in OFF_NB:
        for s in (-d, d):
            nbs.append(_shift_cols(L, s, np.nan))
            valid &= _shift_cols(f.ok, s, False)
    nb = np.median(np.stack(nbs), axis=0)
    with np.errstate(invalid="ignore", over="ignore"):
        I = np.where(valid, np.exp(nb), 0.0)
        d = np.where(valid, np.exp(L) - np.exp(nb), 0.0)
    N = valid.sum(axis=0).astype(np.float64)
    Sx, Sxx = I.sum(axis=0), (I * I).sum(axis=0)
    Sy, Sxy, Syy = d.sum(axis=0), (I * d).sum(axis=0), (d * d).sum(axis=0)
    det = N * Sxx - Sx * Sx
    with np.errstate(invalid="ignore", divide="ignore"):
        A = (Sxx * Sy - Sx * Sxy) / det
        k = (N * Sxy - Sx * Sy) / det
        rss = np.maximum(Syy - A * Sy - k * Sxy, 0.0)
        se = np.sqrt(rss / np.maximum(N - 2, 1) * Sxx / det)
    good = (N >= 2 * MIN_BINS) & (det > OFF_SPREAD ** 2 * Sx * Sx) & (se > 0)
    return np.where(good, A, np.nan), np.where(good, se, np.nan)


def _wmedian(a, w):
    """Weighted median along axis 0 of (k, n) arrays (nan or zero weight: left
    out; nan where nothing is left)."""
    use = np.isfinite(a) & (w > 0)
    aa = np.where(use, a, np.inf)
    o = np.argsort(aa, axis=0)
    a_s = np.take_along_axis(aa, o, 0)
    cw = np.cumsum(np.take_along_axis(np.where(use, w, 0.0), o, 0), axis=0)
    idx = np.argmax(cw >= 0.5 * cw[-1][None, :], axis=0)
    out = a_s[idx, np.arange(a.shape[1])]
    return np.where(cw[-1] > 0, out, np.nan)


def _offset_weights(S):
    """Per frame and column the weight of its offset fit: 1 / se², capped at
    OFF_WCAP x the column's median weight (0 where there is no fit)."""
    W = np.where(np.isfinite(S) & (S > 0), 1.0 / np.maximum(S, 1e-12) ** 2, 0.0)
    lim = OFF_WCAP * _nanmedian(np.where(W > 0, W, np.nan), 0)
    return np.minimum(W, np.where(np.isfinite(lim), lim, 0.0)[None, :])


def find_offsets(frames, grid, order):
    """The roll's offset columns: per channel, the sensor columns whose
    additive error (offset_fit, in the scanner file's units) is the same on the
    frames. Each frame's fit counts by its precision (1 / se², capped:
    _offset_weights — a frame whose column barely changes brightness tells
    little, and no single frame decides): the weighted median over its standard
    error (the frames' scatter around it, in their own standard errors, at
    least 1) at least OFF_Z, the same sign on OFF_SIGN of the weight, at least
    OFF_MIN of the channel's dark level (a scene feature sits at one sensor
    column on one frame, not on all). -> ({stem: [(channel, file column,
    offset)]} — per frame the weighted median of the NEAR frames nearest in
    scan order, the frame included (the offset drifts along a roll) —, [the
    columns found: {"ch", "s" (sensor coordinate, reference pixels), "a", "z",
    "frames"}]). Frames at another resolution get none."""
    fr = [f for f in frames if f.unit == 1.0]
    out = {f.stem: [] for f in frames}
    found = []
    if len(fr) < MIN_FRAMES:
        return out, found
    rank = {s: i for i, s in enumerate(order)}
    for ch in range(3):
        Ag = np.full((len(fr), grid.size), np.nan)
        Sg = np.full((len(fr), grid.size), np.nan)
        dark = []
        for i, f in enumerate(fr):
            g = _banding._gain_full(f.band)
            a, se = offset_fit(f, ch)
            Ag[i, f.gi] = a / g                          # the file's own units
            Sg[i, f.gi] = se / g
            lv = np.exp(f.L[ch][f.ok])
            if lv.size:
                dark.append(float(np.percentile(lv, 5)))
        if not dark:
            continue
        dark = float(np.median(dark))
        cnt = np.sum(np.isfinite(Ag), axis=0)
        W = _offset_weights(Sg)
        med = _wmedian(Ag, W)
        with np.errstate(invalid="ignore", divide="ignore"):
            c = np.maximum(1.4826 * _nanmedian(np.abs(Ag - med[None, :]) / Sg, 0), 1.0)
            sw = W.sum(axis=0)
            z = med * sw / (c * np.sqrt(np.nansum(W ** 2 * Sg ** 2, axis=0)))
            share = (W * (np.sign(Ag) == np.sign(med)[None, :])).sum(axis=0) / sw
        cand = ((cnt >= max(MIN_FRAMES, len(fr) // 3)) & (np.abs(z) >= OFF_Z)
                & (share >= OFF_SIGN) & (np.abs(med) >= OFF_MIN * dark))
        for gcol in np.flatnonzero(cand):
            col, wc = Ag[:, gcol], W[:, gcol]
            have = [i for i in range(len(fr)) if np.isfinite(col[i]) and wc[i] > 0]
            found.append({"ch": ch, "s": int(gcol + grid.g0), "a": float(med[gcol]),
                          "z": round(float(z[gcol]), 1), "frames": len(have)})
            for i, f in enumerate(fr):
                js = np.flatnonzero(f.gi == gcol)
                if len(js) != 1 or not 0 < js[0] < f.n - 1:
                    continue
                me = rank.get(f.stem, i)
                near = sorted(have, key=lambda q: (abs(rank.get(fr[q].stem, q) - me),
                                                   rank.get(fr[q].stem, q)))[:NEAR + 1]
                a = _wmedian(col[near][:, None], wc[near][:, None])[0]
                out[f.stem].append((ch, int(js[0]), float(a)))
    return out, found


def remove_offsets(f, offs):
    """The frame's binned log values with its offset columns taken out (in
    place: the gain pattern is fitted on what is left)."""
    g = _banding._gain_full(f.band)
    for ch, j, a in offs:
        v = np.exp(f.L[ch][:, j].astype(np.float64)) - a * g[j]
        f.L[ch][:, j] = np.log(np.maximum(v, 1e-5)).astype(np.float32)


def offset_rows(rgb, band, offs, rows=OFF_ROWS):
    """Per offset column, what darktable needs to take it out as a GAIN that
    varies down the column (its mask file then gets `rows` rows; darktable
    stretches file row k to image row k * m / rows, linear between, the last
    held): 1 / value of the column's own pixels at each of those rows, in the
    scanner file's units — the median over a window of rows around each, taken
    at the window's own centre and carried to the row along the line through
    the neighbouring windows (the first window is cut by the frame's edge: its
    centre sits half a window below row 0). rgb = read_source's (columns =
    sensor columns, the main stripe's gain applied). -> [{"c", "j", "a",
    "inv": [rows]}]."""
    if not offs:
        return []
    m = rgb.shape[0]
    g = _banding._gain_full(band)
    yk = np.arange(rows) * m / rows
    half = m / (2.0 * rows)
    out = []
    for ch, j, a in offs:
        col = rgb[:, j, ch].astype(np.float64) / g[j]
        inv = 1.0 / np.maximum(col, 1e-4)
        cen, med = [], []
        for y0 in yk:
            lo = int(max(0, math.floor(y0 - half)))
            hi = max(int(min(m, math.ceil(y0 + half))), lo + 1)
            cen.append(0.5 * (lo + hi - 1))
            med.append(float(np.median(inv[lo:hi])))
        vals = _line_through(yk, np.asarray(cen), np.asarray(med))
        out.append({"c": int(ch), "j": int(j), "a": float(a),
                    "inv": [round(float(max(v, 0.0)), 3) for v in vals]})
    return out


def _line_through(x, xp, fp):
    """np.interp, but past the ends along the first / last segment."""
    v = np.interp(x, xp, fp)
    if len(xp) >= 2:
        for e, (i0, i1) in ((x < xp[0], (0, 1)), (x > xp[-1], (-2, -1))):
            if np.any(e) and xp[i1] > xp[i0]:
                v[e] = fp[i0] + (fp[i1] - fp[i0]) * (x[e] - xp[i0]) / (xp[i1] - xp[i0])
    return v


# ===========================================================================
# 3. A frame's correction
# ===========================================================================

def _resid_profile(f, c, use):
    """Column pattern c (n,) after the frame's scene fits (the runs `use`): the
    column mean of (c - its quadratic per run) — what of c a profile shows."""
    fit, _ = _chunk_fit(f, np.broadcast_to(c, (f.R, f.n)), use)
    E = c[None, :] - fit
    cnt = np.sum(np.isfinite(E), axis=0)
    s = np.where(np.isfinite(E), E, 0.0).sum(axis=0)
    return np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)


def fit_frame(f, ch, raw, hp, grid, rowsel=None):
    """The frame's mix of the templates and its own leftover, from its rows
    `rowsel` (None = all): (weights, e_f per column). raw (k, n) = the
    templates at the frame's columns as fitted (nan where unsupported), hp =
    the same band-limited (Grid.band).

    The weights: ridge least squares of the frame's profile (the scene fitted
    to the data alone) on each template's own profile (the template after the
    same scene fits), both band-passed — the scene quadratics take the same
    share of a band from the template as from the data, so the weights come out
    unbiased at once. (Refitting the scene to data - w x template and repeating
    converges only as fast as that share falls: 4 rounds left them ~20% low.)"""
    k = len(raw)
    okc = np.all(np.isfinite(raw), axis=0)
    raw0 = np.where(okc, raw, 0.0)
    lo = max(2, int(round(grid.mix_lo * f.unit)))
    hi = _odd(grid.mix_hi * f.unit)
    L = f.L[ch]
    w = np.full(k, 1.0 / k)
    for _ in range(2):
        use = _runs_used(f, L - (w @ raw0)[None, :], rowsel)
        m, _se, _cnt = profile(f, ch, np.zeros(f.n), use=use)
        R = np.stack([_resid_profile(f, np.where(okc, c, np.nan), use) for c in raw])
        sup = np.isfinite(m) & okc & np.all(np.isfinite(R), axis=0)
        pm = _bandpass(np.where(sup, m, np.nan), lo, hi)
        pc = np.stack([_bandpass(np.where(sup, r, np.nan), lo, hi) for r in R])
        ok = np.isfinite(pm) & np.all(np.isfinite(pc), axis=0)
        if ok.sum() < 50:
            return np.zeros(k), np.zeros(f.n)
        A = pc[:, ok]
        G = A @ A.T
        tr = float(np.trace(G))
        if not tr > 0:
            return np.zeros(k), np.zeros(f.n)
        w = np.linalg.solve(G + RIDGE * tr / k * np.eye(k), A @ pm[ok])
    pred = w @ raw0
    m, _se, cnt = profile(f, ch, pred, rowsel)
    khp = _odd(grid.hp * f.unit)
    h = _highpass(m - pred, khp)
    ok = np.isfinite(h) & (cnt >= 2 * MIN_BINS)
    own = np.zeros(f.n)
    if ok.sum() > 50:
        sel = np.ones(f.R, bool) if rowsel is None else np.asarray(rowsel, bool)
        idx = np.flatnonzero(sel)
        top = np.zeros(f.R, bool)
        top[idx[:len(idx) // 2]] = True
        ha = _highpass(profile(f, ch, pred, top)[0] - pred, khp)
        hb = _highpass(profile(f, ch, pred, sel & ~top)[0] - pred, khp)
        own = _own_part(h, ha, hb, ok, [_odd(f.n * b) for b in OWN_BANDS] + [khp])
        e = max(1, int(round(f.n * EDGE_FRAC)))
        eb = max(1, int(round(f.n * BORDER_FRAC)))
        j = np.arange(f.n)
        own *= np.clip((np.minimum(j, f.n - 1 - j) - eb) / e, 0.0, 1.0)
    return w, np.clip(w @ hp + own, -MAX_CORR, MAX_CORR)


def _own_part(h, ha, hb, ok, ks):
    """The frame's own leftover h (all its rows), split into bands of widths at
    the box sizes ks (the last = h's own high-pass), each band kept by the share
    of it that REPEATS between the frame's two halves of rows (ha, hb): the
    halves' covariance over h's power — a sensor column's error is in every row,
    the scene the quadratics can't follow is not. (A Wiener gain from the rows'
    scatter alone took that scene for pattern at the wide widths: the held-out
    rows of 2208-1 kept ~0.5 of the pattern at widths 0.9–3.6% instead of ~0.35.)"""
    def bands(x):
        xz = np.where(ok, x, np.nan)
        sm = [xz] + [_nanbox(xz, k) for k in ks[:-1]]
        return [sm[i] - sm[i + 1] for i in range(len(sm) - 1)] + [sm[-1]]
    out = np.zeros(len(h))
    for part, pa, pb in zip(bands(h), bands(ha), bands(hb)):
        okp = ok & np.isfinite(part) & np.isfinite(pa) & np.isfinite(pb)
        if okp.sum() < 50:
            continue
        power = float(np.mean(part[okp] ** 2))
        if not power > 0:
            continue
        gain = min(max(float(np.mean(pa[okp] * pb[okp])) / power, 0.0), 1.0)
        out += np.where(ok & np.isfinite(part), gain * part, 0.0)
    return out


def _unit(n, ref):
    """A file's pixels per reference pixel: 1 at the roll's resolution (the
    scanner's own crop varies the size by a few %), else the nearest integer
    multiple (or fraction) — a scan at another resolution."""
    r = n / ref
    if 0.75 <= r <= 1.4:
        return 1.0
    return float(max(1, round(r))) if r > 1 else 1.0 / max(1, round(1 / r))


def encode_corr(corr):
    return base64.b64encode(np.asarray(corr, dtype="<f4").tobytes()).decode("ascii")


def decode_corr(pattern):
    """The pattern's log-gain error (3, n) (+ = brighter in the negative)."""
    a = np.frombuffer(base64.b64decode(pattern["corr"]), dtype="<f4")
    return a.reshape(3, -1).astype(np.float64)


def analyse_roll(per_stem, sources, order=None, workers=4, log=print):
    """The roll's faint pattern, per frame. `per_stem` = banding.analyse_roll's
    {stem: [band, …]} (the frames with a main stripe; the first band anchors
    the pattern), `sources` = {stem: scanner file}, `order` = the stems in scan
    order (default: sorted). -> ({stem: pattern dict}, info).

    A pattern dict: {"version", "n", "corr" (encode_corr of the (3, n) log-gain
    error per file column along the band's normal), "rms" (per channel, %),
    "mix" (per channel the weights of the near / roll templates), "unit",
    "strength" 1.0, "offsets": offset_rows' [{"c", "j", "a", "inv"}]}. It
    rides in the frame's first band dict (band["pattern"]): same axis, n, w, h
    and export_mirrored. info["offsets"] = find_offsets' columns found."""
    info = {"frames": 0, "corrected": 0, "skipped": {}}
    stems = [s for s in per_stem if per_stem[s] and s in sources]
    if len(stems) < MIN_FRAMES:
        info["note"] = f"{len(stems)} frame(s) with a main stripe: too few"
        return {}, info
    order = [s for s in (order or sorted(per_stem)) if s in stems]
    ref = float(np.median([per_stem[s][0]["n"] for s in stems]))

    def load(stem):
        band = per_stem[stem][0]
        try:
            rgb = read_source(sources[stem], band)
            return prepare(stem, rgb, band, _unit(band["n"], ref)), None
        except Exception as e:
            return None, f"{stem}: {e}"

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        loaded = list(ex.map(load, order))
    times = {"read": time.perf_counter() - t0, "templates": 0.0, "frames": 0.0}
    frames = []
    for (f, err), stem in zip(loaded, order):
        if f is None:
            info["skipped"][stem] = err
        else:
            frames.append(f)
    info["frames"] = len(frames)
    if sum(1 for f in frames if f.unit == 1.0) < MIN_FRAMES:
        info["note"] = "too few frames at the roll's resolution"
        return {}, info
    # one integer sensor grid, then each frame registered on the roll's narrow
    # bands (green: the template of the last round is reused when it moved none)
    t0 = time.perf_counter()
    align(frames)
    grid = Grid(frames)
    shifts, green = {}, None
    for _round in range(REG_ROUNDS):
        T, profs = roll_template(frames, 1, grid, workers=max(1, workers * 2))
        moved = register(frames, T, profs, grid)
        if not moved:
            green = (T, profs)
            break
        for stem, d in moved.items():
            shifts[stem] = shifts.get(stem, 0) + d
        grid = Grid(frames)
    info["shifts"] = shifts
    times["register"] = time.perf_counter() - t0
    # the offset columns first: the gain pattern is fitted on what they leave
    t0 = time.perf_counter()
    offs, found = find_offsets(frames, grid, order)
    for f in frames:
        remove_offsets(f, offs[f.stem])
    info["offsets"] = found
    rows = {}
    todo = [f for f in frames if offs[f.stem]]

    def reread(f):
        try:
            rgb = read_source(sources[f.stem], f.band)
            return f.stem, offset_rows(rgb, f.band, offs[f.stem])
        except Exception as e:                 # it was read a moment ago
            return f.stem, f"offset rows: {e}"
    if todo:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            for stem, r in ex.map(reread, todo):
                if isinstance(r, str):
                    info["skipped"][stem] = r
                else:
                    rows[stem] = r
    times["offsets"] = time.perf_counter() - t0
    corr = {f.stem: np.zeros((3, f.n)) for f in frames}
    mix = {f.stem: [] for f in frames}
    roll_rms = []
    for ch in range(3):
        t0 = time.perf_counter()
        if ch == 1 and green is not None:
            T_roll, profs = green
        else:
            T_roll, profs = roll_template(frames, ch, grid, workers=max(1, workers * 2))
        T_hp = grid.band(T_roll)
        roll_rms.append(float(np.sqrt(np.mean(_bandpass(T_hp, grid.mix_lo, grid.mix_hi)[
            np.isfinite(T_roll)] ** 2))) * 100)
        times["templates"] += time.perf_counter() - t0
        t0 = time.perf_counter()

        def one(f):
            Tn = near_template(profs, order, f.stem, grid)
            raw = np.stack([grid.at(f, Tn), grid.at(f, T_roll)])
            hp = np.stack([grid.at(f, grid.band(Tn)), grid.at(f, T_hp)])
            return f.stem, fit_frame(f, ch, raw, hp, grid)
        with ThreadPoolExecutor(max_workers=max(1, workers * 2)) as ex:
            for stem, (w, e) in ex.map(one, frames):
                corr[stem][ch] = e
                mix[stem].append([round(float(v), 4) for v in w])
        times["frames"] += time.perf_counter() - t0
    info["times"] = {k: round(v, 1) for k, v in times.items()}
    out = {}
    for f in frames:
        c = corr[f.stem]
        rms = [float(np.sqrt(np.mean(c[k] ** 2))) for k in range(3)]
        ofs = rows.get(f.stem, [])
        if max(rms) < MIN_RMS and not ofs:
            info["skipped"].setdefault(f.stem, "pattern below MIN_RMS")
            continue
        if max(rms) < MIN_RMS:
            c = np.zeros_like(c)
        out[f.stem] = {"version": VERSION, "n": int(f.n), "corr": encode_corr(c),
                       "rms": [round(v * 100, 4) for v in rms], "mix": mix[f.stem],
                       "unit": f.unit, "strength": 1.0, "offsets": ofs}
    info["corrected"] = len(out)
    info["template_rms"] = [round(v, 4) for v in roll_rms]
    if log:
        log(f"Scanner banding: faint pattern {'/'.join(f'{v:.2f}' for v in roll_rms)}% "
            f"(R/G/B, the roll's template), corrected on {len(out)}/{len(frames)} frame(s)")
        for o in found:
            log(f"  banding pattern: offset column {'RGB'[o['ch']]} at sensor {o['s']:+d}: "
                f"{o['a']:+.5f} of full scale (z {o['z']}, {o['frames']} frames)")
        if shifts:
            log("  banding pattern: registered on the roll's bands: " + ", ".join(
                f"{s} {d:+d} px" for s, d in sorted(shifts.items())))
        for s, why in sorted(info["skipped"].items()):
            log(f"  banding pattern: {s} skipped — {why}")
    return out, info


# ===========================================================================
# 4. The correction: one gain field per frame, the preview, darktable
# ===========================================================================

def _same_normal(bands):
    """The frame's bands along its first band's normal (all of them: one
    scanner file, one sensor axis)."""
    b0 = bands[0]
    return [b for b in bands if b["axis"] == b0["axis"] and int(b["n"]) == int(b0["n"])]


def frame_strength(bands, strength=None):
    """The strength the frame's faint pattern + offset columns apply at: the
    pattern's own (1.0 unless the debug UI set yours), or `strength`."""
    pat = bands[0].get("pattern") if bands else None
    if not pat:
        return 0.0
    return float(pat.get("strength", 1.0) if strength is None else strength)


def field(bands, strength=None):
    """The frame's whole banding correction as one gain per file pixel, made
    CUT-ONLY per channel (exposure scales one way: the brightest-needing pixel
    stays, the rest are darkened relative to it — a level change the analysis
    sees too): {"G": (3, rows, n) — per mask row (the scanner file's other
    axis, rows = OFF_ROWS with offset columns, else 1) and file column along
    the bands' normal —, "gmin": (3,) each channel's darkest gain, "offs":
    [(channel, column)] the offset columns}, or None without bands.

    The gain: the main stripes' (always), times the faint pattern's exp(-k e)
    and, in an offset column, 1 - k a / (its value) per row block (an additive
    error a is a gain that varies with the value down the column), k =
    frame_strength."""
    if not bands:
        return None
    bs = _same_normal(bands)
    b0 = bs[0]
    n = int(b0["n"])
    g = np.ones((3, n))
    for b in bs:
        g *= _banding._gain_full(b)[None, :]
    pat = b0.get("pattern")
    k = frame_strength(bs, strength)
    offs = []
    if pat and k:
        e = decode_corr(pat)
        if e.shape[1] == n:
            g *= np.exp(-k * e)
        for o in pat.get("offsets") or []:
            if 0 <= int(o["j"]) < n:
                offs.append((int(o["c"]), int(o["j"]), np.asarray(o["inv"], np.float64),
                             float(o["a"])))
    rows = len(offs[0][2]) if offs else 1
    G = np.repeat(g[:, None, :], rows, axis=1)
    for c, j, inv, a in offs:
        if len(inv) != rows:                 # (one analysis writes one length)
            inv = np.interp(np.linspace(0, len(inv) - 1, rows), np.arange(len(inv)), inv)
        G[c, :, j] = g[c, j] * np.clip(1.0 - k * a * inv, *OFF_FACTOR)
    G /= G.max(axis=(1, 2))[:, None, None]
    return {"G": G, "gmin": G.min(axis=(1, 2)), "offs": [(c, j) for c, j, _i, _a in offs]}


def apply_export(lin, bands, w, h, strength=None):
    """`lin` (an export of the frame, float32, w x h) times the frame's gain
    field (`field`) as darktable applies it at the export's scale: along the
    bands' normal darktable's lanczos3 export resampling (banding.export_gain:
    "export_mirrored" of the first band), down the other axis an offset
    column's row blocks as darktable stretches the mask file's rows (row k at
    k x m / rows, linear between, the last held: "rows_mirrored")."""
    fl = field(bands, strength)
    if fl is None:
        return lin
    b0 = _same_normal(bands)[0]
    G, offs = fl["G"], fl["offs"]
    n = G.shape[2]
    mirrored = bool(b0.get("export_mirrored"))
    rows_mirrored = bool(b0.get("rows_mirrored"))
    m = int(b0["h"] if b0["axis"] == "x" else b0["w"])
    gray = lin.ndim == 2
    for c in range(3) if not gray else (1,):
        axis, ge = _banding.export_gain({**b0, "j0": 0, "gain": G[c, 0]}, w, h, mirrored)
        fac = ge[None, :] if axis == "x" else ge[:, None]
        for oc, j in offs:
            if oc != c:
                continue
            delta = np.zeros(n)
            delta[j] = 1.0
            _ax, wj = _banding.export_gain({**b0, "j0": 0, "gain": delta}, w, h, mirrored)
            ne, me = (w, h) if axis == "x" else (h, w)
            s = _banding.export_scale(n, m, ne, me, width_long=axis == "x")
            y = np.arange(me) / s
            if rows_mirrored:
                y = (m - 1) - y
            R = G.shape[1]
            dv = np.interp(y, np.arange(R) * m / R, G[c, :, j]) - G[c, 0, j]
            fac = fac + (wj[None, :] * dv[:, None] if axis == "x"
                         else wj[:, None] * dv[None, :])
        if gray:
            lin *= fac.astype(np.float32)
        else:
            lin[..., c] *= fac.astype(np.float32)
    return lin


def pfm_bytes(bands, strength=None):
    """The raster mask file of a frame (PFM, 3 channels) + each channel's
    exposure EV: mask = (1 - gain) / (1 - the channel's darkest gain) per file
    pixel of the gain field (a channel without a correction: 0 and EV 0). The
    file is in the scanner file's own orientation: the n file columns along the
    bands' normal x 2 rows (OFF_ROWS with offset columns: darktable stretches
    them over the frame), transposed for a normal along y."""
    fl = field(bands, strength)
    G, gmin = fl["G"], fl["gmin"]
    span = 1.0 - gmin
    mask = np.where(span[:, None, None] > 1e-9,
                    (1.0 - G) / np.maximum(span[:, None, None], 1e-12), 0.0)
    if mask.shape[1] == 1:
        mask = np.repeat(mask, 2, axis=1)
    img = np.clip(mask, 0.0, 1.0).transpose(1, 2, 0).astype("<f4")  # rows x n x 3
    if _same_normal(bands)[0]["axis"] != "x":
        img = np.ascontiguousarray(img.transpose(1, 0, 2))          # n rows x rows
    hgt, wid = img.shape[:2]
    head = f"PF\n{wid} {hgt}\n-1.0\n".encode("ascii")
    body = np.ascontiguousarray(img[::-1]).tobytes()                 # PFM: bottom row first
    evs = [float(math.log2(v)) if v < 1.0 - 1e-9 else 0.0 for v in gmin]
    return head + body, evs


def pfm_path(source, data):
    """Where a frame's mask file goes: next to its scanner file, named by a hash
    of its content (darktable's rasterfile module re-reads a file only when the
    name changes)."""
    src = Path(source)
    digest = hashlib.sha256(data).hexdigest()[:10]
    return src.with_name(f"{src.stem}{PFM_SUFFIX}{digest}.pfm")


def rasterfile_params(mode, path):
    """rasterfile v1 params: mode, folder (2048 bytes), file name (2048)."""
    p = Path(path)
    folder = str(p.parent).replace("\\", "/").encode("utf-8")
    name = p.name.encode("utf-8")
    if len(folder) >= _RASTERFILE_MAXFILE or len(name) >= _RASTERFILE_MAXFILE:
        raise ValueError(f"path too long for darktable's rasterfile module: {p}")
    raw = (struct.pack("<i", int(mode)) + folder.ljust(_RASTERFILE_MAXFILE, b"\0")
           + name.ljust(_RASTERFILE_MAXFILE, b"\0"))
    return _banding._gz(raw)


def raster_blend_hex(channel_mode):
    """blendop v14 params (PLAIN hex) of a pattern exposure instance: masked by
    a rasterfile instance's raster mask, blending only `channel_mode` (RGB red /
    green / blue). The raster source's instance (multi_priority) is 0 here: the
    Lua side writes our rasterfile instance's priority at
    BLEND_RASTER_INSTANCE_OFFSET."""
    b = bytearray(_banding._ungz(_banding._BLEND_TEMPLATE))
    struct.pack_into("<I", b, 0, _MASK_ENABLED | _MASK_RASTER)
    struct.pack_into("<I", b, 8, int(channel_mode))
    struct.pack_into("<i", b, 24, 0)
    b[388:408] = b"rasterfile".ljust(20, b"\0")
    struct.pack_into("<iii", b, BLEND_RASTER_INSTANCE_OFFSET, 0, 0, 0)
    return bytes(b).hex()


def design(bands, source, strength=None):
    """A frame's banding correction for darktable (its stripes + faint pattern
    + offset columns at `strength`, None = the pattern's own): {"pfm": path,
    "data": the file's bytes, "evs", "raster" (3 rasterfile params),
    "exposure" (3 exposure params hex), "blend" (3 blend hex), "w", "h"}, or
    None (no bands, or nothing to correct)."""
    if not bands:
        return None
    data, evs = pfm_bytes(bands, strength)
    if all(abs(v) < 1e-7 for v in evs):
        return None
    path = pfm_path(source, data)
    b0 = _same_normal(bands)[0]
    return {"pfm": str(path), "data": data, "evs": evs,
            "raster": [rasterfile_params(m, path) for m in RASTER_MODES],
            "exposure": [_banding.exposure_params_hex(v) for v in evs],
            "blend": [raster_blend_hex(c) for c in CHANNEL_BLEND],
            "w": int(b0["w"]), "h": int(b0["h"])}


def write_pfm(des):
    """Write the design's mask file (once: the name is its content's hash)."""
    p = Path(des["pfm"])
    if p.is_file() and p.stat().st_size == len(des["data"]):
        return p
    tmp = p.with_suffix(".pfm.tmp")
    tmp.write_bytes(des["data"])
    tmp.replace(p)
    return p


def results_lines(stem, des):
    """banding_results.txt lines of a frame: `PATTERN|stem|w=…|h=…|pfm=<path>|
    ev=<r>,<g>,<b>|raster=<gz>,<gz>,<gz>|exposure=<hex>,…|blend=<hex>,…`, or
    `NOPATTERN|stem` (the Lua side turns earlier ones of ours off; either way
    it turns off a frame's retired drawn instance, banding.MULTI_NAME)."""
    if not des:
        return [f"NOPATTERN|{stem}"]
    return [f"PATTERN|{stem}|w={des['w']}|h={des['h']}|pfm={des['pfm']}"
            f"|ev={','.join(f'{v:.6f}' for v in des['evs'])}"
            f"|raster={','.join(des['raster'])}"
            f"|exposure={','.join(des['exposure'])}"
            f"|blend={','.join(des['blend'])}"]
