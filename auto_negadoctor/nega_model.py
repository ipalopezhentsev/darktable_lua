"""Pure math for darktable's negadoctor module (no I/O).

Implements, as exact transcriptions of darktable src/iop/negadoctor.c
(modversion 2):
  - the per-pixel forward model (negative -> inverted print), vectorized
  - the auto-tuner formulas behind every picker in the module UI
  - the 76-byte params blob encoder/decoder used in XMP history entries

All "picked" colors below are MODULE INPUT values: linear pipeline RGB of
the *negative*, exactly what darktable's color pickers sample. We
approximate that space from an sRGB export via srgb gamma inversion plus
the sRGB->Rec2020 primaries matrix (darktable's default working profile).

Sign convention note: negadoctor computes log10(pix/Dmin) (in the C code a
log2 is taken and multiplied by -LOG2_to_LOG10 on the density ratio
Dmin/pix). With that sign, apply_auto_exposure / apply_auto_black are
exactly consistent with the pipeline: the lightest negative area maps to
print_linear/exposure = 0.1 and the densest to print_linear = 0.96.
"""

import math
import os
import struct
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def _single_thread_blas():
    """Cap numpy's BLAS (OpenBLAS) to ONE internal thread, process-wide.

    OpenBLAS runs its own thread pool inside every matmul. The analysis already
    parallelizes at the FRAME level (up to 8 Python threads, each doing per-frame
    matmuls — load_frame's colour management, working_to_srgb, the histogram
    luma). On numpy 2.5 / scipy-openblas 0.3.34 / Python 3.14 that nesting CRASHES
    intermittently: access violations in several threads at once, or silently
    corrupted values (an 'impossible' np.histogram IndexError). Reproduced
    2026-11-29 on the inversion-calibration prep of roll 2511-12-1: 2 of 3 runs
    crashed; with BLAS single-threaded 4/4 runs were clean and the result was
    BIT-IDENTICAL. Our matmuls are tiny-K (N×3 @ 3×3) and memory-bound, so BLAS
    threading buys nothing here. threadpoolctl (a scikit-learn dependency)
    applies the cap even when numpy was imported first. Override with
    NEGA_BLAS_THREADS=<n> (0 = leave OpenBLAS alone)."""
    n = int(os.environ.get("NEGA_BLAS_THREADS", "1") or 0)
    if n <= 0:
        return
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=n, user_api="blas")
    except Exception:            # threadpoolctl missing: keep the default
        pass


_single_thread_blas()

# darktable negadoctor THRESHOLD (2^-32)
THR = 2.3283064365386963e-10

# The forward model and the sRGB OETF are per-PIXEL (every row independent) and
# spend their time in GIL-releasing numpy ufuncs (log10/power/exp), so splitting
# a large frame across threads gives a near-linear speedup with BIT-IDENTICAL
# output. Small arrays (e.g. thumbnails, single patches) run inline — the thread
# pool overhead would outweigh the work.
_PARALLEL_MAX_WORKERS = min(8, os.cpu_count() or 1)
_PARALLEL_MIN_ELEMS = 400_000
_POOL_PREFIX = "nega-render"
_pool = None
_pool_lock = threading.Lock()


def _get_pool():
    """Lazily-created persistent worker pool (avoids per-call thread spawn)."""
    global _pool
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                _pool = ThreadPoolExecutor(max_workers=_PARALLEL_MAX_WORKERS,
                                           thread_name_prefix=_POOL_PREFIX)
    return _pool


def _parallel_rows(fn, arr):
    """Apply a row-independent array fn to `arr` over axis-0 chunks in parallel.

    Result is identical to ``fn(arr)`` (same dtype/values); only the work is
    split across threads when the array is large enough to be worth it. Calls
    made from WITHIN a pool worker run inline, so nested uses (e.g. the fused
    display path calling render + sRGB) never re-dispatch or deadlock."""
    n = arr.shape[0]
    if (_PARALLEL_MAX_WORKERS <= 1 or n < 2 or arr.size < _PARALLEL_MIN_ELEMS
            or threading.current_thread().name.startswith(_POOL_PREFIX)):
        return fn(arr)
    workers = min(_PARALLEL_MAX_WORKERS, n)
    chunks = np.array_split(arr, workers, axis=0)
    parts = list(_get_pool().map(fn, chunks))
    return np.concatenate(parts, axis=0)

# Introspection ranges (clamps when emitting params)
DMIN_RANGE = (1e-5, 1.5)
WB_RANGE = (0.25, 2.0)
DMAX_RANGE = (0.1, 6.0)
OFFSET_RANGE = (-1.0, 1.0)
BLACK_RANGE = (-0.5, 0.5)
GAMMA_RANGE = (1.0, 8.0)
SOFT_CLIP_RANGE = (1e-4, 1.0)
EXPOSURE_RANGE = (0.5, 2.0)

GAMMA_DEFAULT = 4.0
SOFT_CLIP_DEFAULT = 0.75

# Linear BT.709/sRGB -> BT.2020 primaries (both D65)
SRGB_TO_REC2020 = np.array(
    [
        [0.6274039, 0.3292830, 0.0433131],
        [0.0690973, 0.9195404, 0.0113623],
        [0.0163914, 0.0880133, 0.8955953],
    ],
    dtype=np.float64,
)
REC2020_TO_SRGB = np.linalg.inv(SRGB_TO_REC2020)


def clamp(v, lo_hi):
    lo, hi = lo_hi
    return min(max(v, lo), hi)


# ---------------------------------------------------------------------------
# Colorspace helpers
# ---------------------------------------------------------------------------

def srgb_to_linear(img):
    """Piecewise sRGB EOTF. Accepts uint8 or float [0,1]; returns float64."""
    x = np.asarray(img, dtype=np.float64)
    if img.dtype == np.uint8:
        x = x / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)

    def core(a):
        return np.where(a <= 0.0031308, a * 12.92,
                        1.055 * a ** (1.0 / 2.4) - 0.055)

    return _parallel_rows(core, x) if x.ndim >= 2 else core(x)


def linearize_export(img_u8_rgb):
    """sRGB uint8 export (H,W,3 RGB) -> linear Rec2020 float64 (H,W,3).

    Approximates the pipeline RGB that negadoctor sees (darktable's default
    working profile is linear Rec2020). Negative values after the matrix are
    clipped to 0.
    """
    lin = srgb_to_linear(img_u8_rgb)
    out = lin @ SRGB_TO_REC2020.T
    return np.clip(out, 0.0, None)


def working_to_srgb(rgb):
    """darktable's colorout, for the DISPLAY/EXPORT path: working-profile linear
    Rec2020 (D65) -> display sRGB. Returns float [0,1] (apply the OETF result).

    negadoctor runs in the WORKING profile and so emits linear Rec2020 — exactly
    what `render_negadoctor` returns. To match what darktable actually SHOWS
    (and exports), that must be gamut-converted to the sRGB primaries and clipped
    to the display gamut BEFORE the sRGB OETF. Skipping the primaries matrix
    (feeding Rec2020 values straight into `linear_to_srgb`) desaturates saturated
    oranges/reds toward yellow — the long-standing "leaves look yellow in the
    debug UI but orange in darktable" mismatch. Verified against a darktable sRGB
    TIFF export: per-channel mean error < 0.3/255 (vs ~8/255 without the matrix).
    """
    srgb_lin = np.clip(np.asarray(rgb, dtype=np.float64) @ REC2020_TO_SRGB.T,
                       0.0, 1.0)
    return linear_to_srgb(srgb_lin)


# ---------------------------------------------------------------------------
# Exposure compensation between frames
# ---------------------------------------------------------------------------

def exposure_factor(shutter_s, iso, aperture):
    """Relative amount of light reaching the sensor for a DSLR scan shot.

    Linear in shutter time and ISO, inverse-square in aperture f-number.
    Returns (factor, missing_exif_flag); factor 1.0 when EXIF is missing.
    """
    if not shutter_s or not iso or not aperture or shutter_s <= 0 or iso <= 0 or aperture <= 0:
        return 1.0, True
    return (shutter_s * iso) / (aperture * aperture), False


# ---------------------------------------------------------------------------
# Forward model (negative linear RGB -> inverted print, display-linear-ish)
# ---------------------------------------------------------------------------

def effective_dmin(params):
    """The Dmin negadoctor actually divides by: darktable's commit_params copies
    Dmin[0] to every channel for the black & white film stock (film_stock 0,
    "ensure we use a monochrome Dmin for B&W film"); colour (1) uses Dmin as is.
    -> 3 floats."""
    d = [float(v) for v in params["Dmin"][:3]]
    return [d[0]] * 3 if int(params.get("film_stock", 1)) == 0 else d


# --- black & white neutralization ----------------------------------------------
# A B&W negative's content is NEUTRAL (silver), so in a scan every channel's
# density is an affine function of the channel mean. The scan adds a tint that
# varies PER FRAME (camera auto-WB jitter: up to 0.024 D between frames of roll
# 2306-07-1 — a +10/255 sepia on some frames, grey on others, under one roll-wide
# Dmin). Each frame is therefore neutralized from its OWN pixels: the fit's
# per-channel offset goes into the frame's Dmin, its slope into the frame's wb.
BW_SLOPE_RANGE = (0.95, 1.05)   # density slope vs the channel mean, clamped
BW_MIN_RANGE_D = 0.3            # flatter frames: offsets only (slope unreliable)

# darktable's B&W stock (film_stock 0) divides every channel by ONE Dmin, so it
# can't take a frame's per-channel offset. A roll gets it only when every frame's
# neutralized Dmin is within this much (worst channel, D) of grey — 0.01 D is a
# visible ~7/255 cast — else the colour stock (per-channel Dmin, same grey print).
BW_TINT_MAX_D = 0.002


def bw_neutral_fit(rows, dmin):
    """(a, k) of a B&W frame: rows (N,3) = linear negative pixels of its content,
    dmin = its Dmin. Fits D_c = a_c + k_c * D_mean per channel (D = log10(dmin /
    pixel), over the pixels between the 1st and 99th percentile of D_mean). The
    least-squares fits of the channels on their own mean have sum(a) = 0 and
    mean(k) = 1, so neutralizing moves no brightness. Slopes are clamped to
    BW_SLOPE_RANGE, and a frame flatter than BW_MIN_RANGE_D keeps k = 1 (median
    offsets) — both renormalized to sum(a) = 0, mean(k) = 1."""
    px = np.maximum(np.asarray(rows, np.float64).reshape(-1, 3), THR)
    D = np.log10(np.maximum(np.asarray(dmin[:3], np.float64), THR) / px)
    m = D.mean(axis=1)
    if len(m) < 16:
        return np.zeros(3), np.ones(3)
    lo, hi = np.percentile(m, (1.0, 99.0))
    sel = (m >= lo) & (m <= hi)
    if sel.sum() < 16:
        sel = np.ones(len(m), bool)
    ms, Ds = m[sel], D[sel]
    if hi - lo < BW_MIN_RANGE_D:
        k = np.ones(3)
        a = np.median(Ds - ms[:, None], axis=0)
    else:
        mc = ms - ms.mean()
        k = (mc[:, None] * (Ds - Ds.mean(axis=0))).sum(axis=0) / max(
            float((mc * mc).sum()), THR)
        k = np.clip(k, *BW_SLOPE_RANGE)
        a = Ds.mean(axis=0) - k * ms.mean()
    k = k / k.mean()
    return a - a.mean(), k


def bw_neutralize(dmin, a, k):
    """(Dmin, wb_low, wb_high) that print a B&W frame neutral grey, from its
    bw_neutral_fit (a, k): Dmin_c = dmin_c * 10^-a_c removes the offsets
    (log10(Dmin_c / pixel) = k_c * D_mean), wb_high_c ~ 1/k_c evens the slopes,
    and wb_low_c ~ k_c keeps offset_c = wb_high_c * offset * wb_low_c equal on
    every channel. In darktable's picker normalization (min wb_high = max wb_low
    = 1); the product wb_high * wb_low stays channel-independent through it."""
    a = np.asarray(a, np.float64)
    k = np.asarray(k, np.float64)
    d = np.asarray(dmin[:3], np.float64) * 10.0 ** (-a)
    wh = 1.0 / k
    wl = k.copy()
    wh = wh / wh.min()
    wl = wl / wl.max()
    return ([float(v) for v in d], [float(v) for v in wl], [float(v) for v in wh])


def bw_film_stock(dmins):
    """(film_stock, Dmins) for a black & white roll whose frames' NEUTRALIZED
    Dmins are `dmins` (one Dmin or a list of them): darktable's B&W stock (0) with
    each frame's Dmin made grey (geometric mean) when every frame is within
    BW_TINT_MAX_D of grey, else the colour stock (1) with the Dmins as they are.
    A single Dmin returns a single Dmin."""
    single = np.ndim(dmins[0]) == 0
    arr = np.atleast_2d(np.asarray(dmins, np.float64))[:, :3]
    d = np.log10(np.maximum(arr, THR))
    dev = np.abs(d - d.mean(axis=1, keepdims=True)).max()
    if float(dev) <= BW_TINT_MAX_D:
        out = [[float(10.0 ** row.mean())] * 3 for row in d]
        stock = 0
    else:
        out = [[float(v) for v in row] for row in arr]
        stock = 1
    return stock, (out[0] if single else out)


def render_negadoctor(lin_rgb, params):
    """Vectorized transcription of negadoctor's process()/commit_params().

    lin_rgb: (...,3) linear negative values (module input space).
    params: dict with Dmin, wb_high, wb_low (3-seq each), D_max, offset,
            black, gamma, soft_clip, exposure (+ film_stock: 0 = B&W, whose
            commit_params uses Dmin[0] for every channel — effective_dmin).
    Returns (...,3) float64 output in [0, 1].
    """
    pix = np.maximum(np.asarray(lin_rgb, dtype=np.float64), THR)
    dmin = np.asarray(effective_dmin(params), dtype=np.float64)
    wb_high = np.asarray(params["wb_high"][:3], dtype=np.float64)
    wb_low = np.asarray(params["wb_low"][:3], dtype=np.float64)
    d_max = float(params["D_max"])
    offset = float(params["offset"])
    black = float(params["black"])
    gamma = float(params["gamma"])
    soft_clip = float(params["soft_clip"])
    exposure = float(params["exposure"])

    # commit_params derived values
    wb_high_c = wb_high / d_max
    offset_c = wb_high * offset * wb_low
    black_c = -exposure * (1.0 + black)
    soft_comp = 1.0 - soft_clip

    def core(p):
        log_density = np.log10(p / dmin)          # = -log10(Dmin/pix)
        corrected = wb_high_c * log_density + offset_c
        print_linear = np.maximum(
            -(exposure * np.power(10.0, corrected) + black_c), 0.0)
        print_gamma = np.power(print_linear, gamma)
        # highlights roll-off above soft_clip
        over = print_gamma > soft_clip
        rolled = soft_clip + (1.0 - np.exp(
            -(print_gamma - soft_clip) / soft_comp)) * soft_comp
        return np.where(over, rolled, np.minimum(print_gamma, 1.0))

    # large frames are split across threads (bit-identical, just faster)
    return _parallel_rows(core, pix) if pix.ndim >= 2 else core(pix)


def render_negadoctor_srgb8(lin_rgb, params):
    """Full display path: linear negative -> 8-bit sRGB image (H,W,3 uint8).

    Exactly equivalent to
        (working_to_srgb(render_negadoctor(lin)) * 255 + 0.5).astype(uint8)
    but FUSES the render + colorout (Rec2020->sRGB) + OETF + quantize into ONE
    parallel pass (a single split/concat over a persistent pool), which is the
    cheapest way to feed the live debug-UI preview. The `working_to_srgb` step is
    what makes the preview MATCH darktable's own render (see that function)."""
    arr = np.asarray(lin_rgb)

    def core(chunk):
        srgb = working_to_srgb(render_negadoctor(chunk, params))
        return (srgb * 255.0 + 0.5).astype(np.uint8)

    return _parallel_rows(core, arr) if arr.ndim >= 2 else core(arr)


# ---------------------------------------------------------------------------
# Histogram distance (OFFLINE tuning loss: match a rendered output to a target)
#
# The user's ground truth is the inverted PICTURE, not the params that made it
# (exposure<->wb are interdependent, so the params are not a unique encoding).
# The picture is characterized by its histogram, so the loss for choosing the
# algorithm's fixed constants is the distance between the histogram of the
# algorithm's render and that of the user's hand-tuned (GT) render. See
# specs/04_tune_algo_params_via_histograms.md. Pure math; no I/O.
# ---------------------------------------------------------------------------

# Rec.601 luma weights — "brightness" of an sRGB-encoded display pixel.
_LUMA_W = np.array([0.299, 0.587, 0.114], dtype=np.float64)

# Default bin count for the high-resolution FLOAT comparison ("14-bit", 2^14).
# The render is compared as FLOAT (before the 8-bit display quantization), so
# resolution is bounded by float precision + sample count, not by 256 levels —
# this is what lets the metric see fine highlight structure (user request).
HIST_BINS_14 = 1 << 14   # 16384


def _hist_scale(img):
    """(range_upper, value_max) for a histogram of `img`: integer images live on
    [0,256)/255 (8-bit), float images on [0,1]/1.0. Lets the same EMD code
    compare 8-bit OR full-precision float renders."""
    a = np.asarray(img)
    if np.issubdtype(a.dtype, np.integer):
        return 256.0, 255.0
    return 1.0, 1.0


def _as_rgb_rows(img):
    """(N,3) or (H,W,3) uint8/float -> (N,3) float64 rows (first 3 channels)."""
    a = np.asarray(img)
    return a.reshape(-1, a.shape[-1])[:, :3].astype(np.float64)


def _norm_hist(values, bins, hi):
    """Histogram of `values` over [0,hi) normalized to sum 1."""
    h, _ = np.histogram(values, bins=bins, range=(0.0, hi))
    total = h.sum()
    if total <= 0:
        return np.full(bins, 1.0 / bins)
    return h.astype(np.float64) / total


def cumhist_l1(h_a, h_b):
    """1D Wasserstein-1 (EMD) between two normalized histograms of equal length,
    expressed as a fraction of the value range: L1 of the cumulative
    distributions divided by the bin count. Reads as 'how far, in [0,1] tone
    units, the mass must move to turn distribution A into B'. Robust to bin
    jitter and needs no per-pixel registration (A and B may have different
    sample counts)."""
    ca = np.cumsum(np.asarray(h_a, dtype=np.float64))
    cb = np.cumsum(np.asarray(h_b, dtype=np.float64))
    return float(np.abs(ca - cb).sum() / len(ca))


def rgb_histograms(img, bins=64):
    """Per-channel normalized histograms (list of 3) of an sRGB image (uint8 OR
    float [0,1]) plus the bright-clip mass (fraction of pixels whose max channel
    sits in the display's top ~0.4%). Accepts (N,3) or (H,W,3)."""
    hi, vmax = _hist_scale(img)
    rows = _as_rgb_rows(img)
    hists = [_norm_hist(rows[:, c], bins, hi) for c in range(3)]
    top = float(np.mean(rows.max(axis=1) >= 0.99608 * vmax)) if rows.size else 0.0
    return hists, top


def _bright_chroma(rows, lum, vmax):
    """Mean color of the brightest ~1% of pixels (by luma), normalized to vmax.
    Returns zeros when there are too few rows to be meaningful."""
    if rows.shape[0] < 100:
        return np.zeros(3)
    thr = np.percentile(lum, 99.0)
    sel = rows[lum >= thr]
    return sel.mean(axis=0) / vmax if sel.size else np.zeros(3)


def histogram_b_stats(b, bins=64):
    """Precompute the GROUND-TRUTH (B) side of `histogram_distance` ONCE.

    The B side is INDEPENDENT of the candidate A (the [0,hi) histogram scale is
    dtype-only — float→1.0, uint8→256 — and a/b share one representation), so in
    a calibration loop where the GT render is FIXED its histogram / percentiles /
    means never change between trials. Hoist them here and feed
    `histogram_distance_to(a, bstats)` per trial (A varies) instead of calling
    `histogram_distance(a, b)` — numerically identical, but the GT histogram is
    built once instead of every trial. Also smaller to cache than the full GT
    render rows. `bins` MUST match the per-trial `histogram_distance_to`."""
    hi, vmax = _hist_scale(b)
    hb, top_b = rgb_histograms(b, bins)
    rb = _as_rgb_rows(b)
    lb = rb @ _LUMA_W
    return {
        "bins": bins, "hi": hi, "vmax": vmax,
        "hb": hb, "top_b": top_b,
        "lb_hist": _norm_hist(lb, bins, hi),
        "lb_size": int(lb.size),
        "lb_mean": float(lb.mean()) if lb.size else 0.0,
        "rb_mean": rb.mean(axis=0) if rb.size else np.zeros(3),
        "lb_pct": [float(np.percentile(lb, q)) / vmax if lb.size else 0.0
                   for q in (99.0, 99.9, 99.99)],
        "bright": _bright_chroma(rb, lb, vmax),
    }


def histogram_distance_to(a, bstats):
    """`histogram_distance` against a PRECOMPUTED B side (`histogram_b_stats`).
    Identical result to `histogram_distance(a, b)` for the `b`/`bins` the stats
    were built from; only the A side is recomputed (the per-trial cost)."""
    bins, hi, vmax = bstats["bins"], bstats["hi"], bstats["vmax"]
    ha, top_a = rgb_histograms(a, bins)
    per_channel = [cumhist_l1(ha[c], bstats["hb"][c]) for c in range(3)]

    ra = _as_rgb_rows(a)
    la = ra @ _LUMA_W
    luma = cumhist_l1(_norm_hist(la, bins, hi), bstats["lb_hist"])
    luma_signed = (float(bstats["lb_mean"] - float(la.mean())) / vmax
                   if la.size and bstats["lb_size"] else 0.0)

    # per-channel signed mean shift (B - A), and the common (overall) shift;
    # the residual after removing the common shift is the pure chroma cast.
    d_chan = (bstats["rb_mean"] - ra.mean(axis=0)) / vmax
    color = float(np.mean(np.abs(d_chan - d_chan.mean())))

    # top-highlight diagnostics: high luma percentiles + brightest-pixels color
    def _pct(x, q):
        return float(np.percentile(x, q)) / vmax if x.size else 0.0
    p99b, p999b, p9999b = bstats["lb_pct"]
    hi99 = p99b - _pct(la, 99.0)
    hi999 = p999b - _pct(la, 99.9)
    hi9999 = p9999b - _pct(la, 99.99)

    hb_ = bstats["bright"] - _bright_chroma(ra, la, vmax)
    hi_color = float(np.mean(np.abs(hb_ - hb_.mean())))

    return {
        "total": float(np.mean(per_channel)),
        "per_channel": per_channel,
        "luma": luma,
        "color": color,
        "luma_signed": luma_signed,
        "hi99": hi99, "hi999": hi999, "hi9999": hi9999,
        "hi_color": hi_color,
        "top_a": top_a,
        "top_b": bstats["top_b"],
    }


def histogram_distance(a, b, bins=64):
    """Decomposed EMD between two rendered sRGB outputs (A = the algorithm's
    render, B = the ground-truth render). Both must be the SAME representation:
    uint8 (8-bit, range 256) or float [0,1] (full precision — pass this with a
    large `bins`, e.g. HIST_BINS_14, for high-resolution highlight-sensitive
    comparison). All terms are in [0,1] tone units; smaller is closer.

      total        mean per-channel EMD — the headline loss.
      per_channel  [dR, dG, dB] per-channel EMD.
      luma         EMD of the Rec.601 luma histogram — brightness + contrast +
                   clip distribution (goals 1 "bright midtones" + 2 "no clip").
      color        mean |dmean_channel - dmean_overall| — chroma-cast divergence
                   BEYOND the common brightness shift, i.e. shadow/highlight
                   color balance (goal 3). A uniform exposure change leaves it ~0.
      luma_signed  mean(luma B) - mean(luma A) in [0,1]; +ve => B brighter, so
                   the algorithm (A) renders too DARK vs the target.
      hi99/hi999/hi9999  signed luma percentile deltas (B - A) at P99 / P99.9 /
                   P99.99 in [0,1] — the TOP-HIGHLIGHT placement/rolloff gap
                   (user: "top highlights matter"). +ve => A's highlights too dim;
                   -ve => A over-pushes the top toward white.
      hi_color     chroma-cast divergence among the brightest ~1% of pixels —
                   highlight color neutrality (goal 3, top end).
      top_a, top_b near-white mass of A and B.

    The B side is candidate-independent; in a fitting loop precompute it ONCE with
    `histogram_b_stats(b, bins)` and call `histogram_distance_to(a, bstats)` per
    trial (this function just composes the two)."""
    return histogram_distance_to(a, histogram_b_stats(b, bins))


# ---------------------------------------------------------------------------
# Auto-tuner formulas (verbatim from the picker callbacks)
# ---------------------------------------------------------------------------

def compute_dmax(dmin, picked_min):
    """apply_auto_Dmax: picked_min = per-channel darkest values of the frame."""
    rgb = [math.log10(dmin[c] / max(picked_min[c], THR)) for c in range(3)]
    return clamp(max(rgb), DMAX_RANGE)


def compute_offset(dmin, picked_max, d_max):
    """apply_auto_offset: picked_max = per-channel lightest values of the frame."""
    rgb = [math.log10(dmin[c] / max(picked_max[c], THR)) / d_max for c in range(3)]
    return clamp(min(rgb), OFFSET_RANGE)


def compute_wb_low(dmin, picked_dark_gray, d_max):
    """apply_auto_WB_low: picked over a dark gray patch (shadows color cast)."""
    r = [math.log10(dmin[c] / max(picked_dark_gray[c], THR)) / d_max for c in range(3)]
    r_min = min(r)
    return [clamp(r_min / r[c], WB_RANGE) for c in range(3)]


def compute_wb_high(dmin, picked_white, d_max, offset, wb_low):
    """apply_auto_WB_high: picked over a white/light gray patch."""
    r = [
        abs(-1.0 / (offset * wb_low[c]
                    - math.log10(dmin[c] / max(picked_white[c], THR)) / d_max))
        for c in range(3)
    ]
    r_min = min(r)
    return [clamp(r[c] / r_min, WB_RANGE) for c in range(3)]


def compute_black(dmin, picked_max, d_max, wb_high, wb_low, offset):
    """apply_auto_black: lightest area of the negative prints at 0.1 (pre-gamma)."""
    out = []
    for c in range(3):
        v = -math.log10(dmin[c] / max(picked_max[c], THR))
        v *= wb_high[c] / d_max
        v += wb_low[c] * offset * wb_high[c]
        out.append(0.1 - (1.0 - 10.0 ** v))
    return clamp(max(out), BLACK_RANGE)


def compute_exposure(dmin, picked_min, d_max, wb_high, wb_low, offset, black):
    """apply_auto_exposure: densest area of the negative prints at 0.96 (pre-gamma)."""
    out = []
    for c in range(3):
        v = -math.log10(dmin[c] / max(picked_min[c], THR))
        v *= wb_high[c] / d_max
        v += wb_low[c] * offset
        out.append(0.96 / (1.0 - 10.0 ** v + black))
    return clamp(min(out), EXPOSURE_RANGE)


# ---------------------------------------------------------------------------
# Color-wheel <-> white-balance mapping (debug-UI shadows/highlights wheels)
# ---------------------------------------------------------------------------
# A wb vector (wb_low or wb_high) is a normalized 3-channel multiplier with
# only 2 degrees of freedom (wb_low has max==1, wb_high has min==1). A color
# wheel encodes exactly 2 DOF: hue (angle) + chroma (radius). We map between
# them in LOG space via a zero-sum chroma vector projected onto three unit
# axes 120 deg apart (R at 90 deg, G at 210 deg, B at 330 deg) — the standard
# vectorscope embedding, which is a faithful bijection between zero-sum
# 3-vectors and the 2D plane. Neutral wb [1,1,1] -> wheel center (radius 0).

# Log-space chroma magnitude that maps to wheel radius 1.0. At the WB_RANGE
# extreme a single channel reaches ln(2.0) ~ 0.693 away from neutral while the
# other two sit near ln(0.79); the resulting zero-sum vector has magnitude
# ~0.85, so this rim value keeps the usable wb gamut comfortably inside the
# disk.
WHEEL_MAX_CHROMA = 0.9

# Unit axes for R, G, B at 90, 210, 330 degrees (counter-clockwise).
_WHEEL_AXES = np.array(
    [[math.cos(math.radians(a)), math.sin(math.radians(a))]
     for a in (90.0, 210.0, 330.0)],
    dtype=np.float64,
)


def wb_to_wheel(wb):
    """Normalized wb (3-seq) -> (angle_rad, radius in [0,1]).

    Inverse of wheel_to_wb up to the wb normalization/clamp. Neutral -> r=0.
    """
    log_wb = np.log(np.clip(np.asarray(wb[:3], dtype=np.float64),
                            WB_RANGE[0], WB_RANGE[1]))
    d = log_wb - log_wb.mean()                 # zero-sum chroma
    p = _WHEEL_AXES.T @ d                       # 2D point (x, y)
    radius = float(np.hypot(p[0], p[1]) / WHEEL_MAX_CHROMA)
    return math.atan2(p[1], p[0]), min(radius, 1.0)


def wheel_to_wb(angle_rad, radius, kind):
    """(angle_rad, radius in [0,1], kind) -> normalized wb (list of 3).

    kind: "low" normalizes so max(wb)==1, "high" so min(wb)==1. Each channel
    is clamped to WB_RANGE.
    """
    mag = max(0.0, min(float(radius), 1.0)) * WHEEL_MAX_CHROMA
    p = np.array([math.cos(angle_rad), math.sin(angle_rad)],
                 dtype=np.float64) * mag
    # invert the 3->2 zero-sum projection: d_c = (2/3) * p . axis_c
    d = (2.0 / 3.0) * (_WHEEL_AXES @ p)
    wb = np.exp(d)
    if kind == "low":
        wb = wb / wb.max()
    elif kind == "high":
        wb = wb / wb.min()
    else:
        raise ValueError(f"kind must be 'low' or 'high', got {kind!r}")
    return [clamp(float(v), WB_RANGE) for v in wb]


def default_params():
    """darktable's color-film preset values."""
    return {
        "film_stock": 1,
        "Dmin": [1.13, 0.49, 0.27],
        "wb_high": [1.0, 1.0, 1.0],
        "wb_low": [1.0, 1.0, 1.0],
        "D_max": 1.6,
        "offset": -0.05,
        "black": 0.0755,
        "gamma": GAMMA_DEFAULT,
        "soft_clip": SOFT_CLIP_DEFAULT,
        "exposure": 0.9245,
    }


# ---------------------------------------------------------------------------
# Vignette model — exact transcription of darktable's lens-module "manual
# vignette correction" (src/iop/lens.cc): the pixel is MULTIPLIED by
# M(r) = 1 + 2*v_strength * s(r),  s(r) = v + mul*tanh(b*(1-r)),
# v = v_steepness, b = 1 + v_radius*10, mul = -v_steepness/tanh(b),
# with r = distance from center normalized by the half-diagonal (corner=1).
# s(0) = 0 (center untouched), s(1) = v_steepness (full corner boost).
# ---------------------------------------------------------------------------

def vignette_spline(r, strength, radius, steepness):
    """Correction multiplier M(r) for scalar or array r in [0,1]."""
    r = np.asarray(r, dtype=np.float64)
    b = 1.0 + radius * 10.0
    mul = -steepness / math.tanh(b)
    s = steepness + mul * np.tanh(b * (1.0 - r))
    return 1.0 + 2.0 * strength * s


def vignette_field(h, w, params):
    """(H,W) correction-multiplier field for an image of the given size.
    params: dict with strength/radius/steepness (or None/zero strength ->
    all-ones)."""
    if not params or params.get("strength", 0.0) <= 0.0:
        return np.ones((h, w), dtype=np.float64)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    r = np.hypot(xx - cx, yy - cy) / math.hypot(cx, cy)
    return vignette_spline(np.minimum(r, 1.0), params["strength"],
                           params["radius"], params["steepness"])


def fit_vignette(radii, targets):
    """Fit (strength, radius, steepness) of M(r) to target multipliers.

    radii/targets: 1D arrays (target = required correction = center/observed
    envelope value). Coarse grid + two local refinements (no scipy in env).
    Returns (params dict, rms residual)."""
    radii = np.asarray(radii, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)

    def loss(p):
        return float(np.sqrt(np.mean(
            (vignette_spline(radii, *p) - targets) ** 2)))

    best = (0.0, 0.5, 0.5)
    best_l = loss(best)
    grids = [np.linspace(0.0, 1.0, 11)] * 3
    for _round in range(3):
        for s in grids[0]:
            for rad in grids[1]:
                for st in grids[2]:
                    l = loss((s, rad, st))
                    if l < best_l:
                        best, best_l = (s, rad, st), l
        # refine around the current best
        grids = [np.clip(np.linspace(v - sp, v + sp, 9), 0.0, 1.0)
                 for v, sp in zip(best, (0.1, 0.1, 0.1))]
    params = {"strength": round(best[0], 4), "radius": round(best[1], 4),
              "steepness": round(best[2], 4)}
    return params, best_l


# ---------------------------------------------------------------------------
# XMP params blob (modversion 2, 76 bytes LE, plain hex in the sidecar)
# ---------------------------------------------------------------------------

def encode_negadoctor_params(p):
    """params dict -> 152-char hex string for darktable:params."""
    return struct.pack(
        "<i18f",
        int(p.get("film_stock", 1)),
        p["Dmin"][0], p["Dmin"][1], p["Dmin"][2], 0.0,
        p["wb_high"][0], p["wb_high"][1], p["wb_high"][2], 1.0,
        p["wb_low"][0], p["wb_low"][1], p["wb_low"][2], 1.0,
        p["D_max"], p["offset"], p["black"],
        p["gamma"], p["soft_clip"], p["exposure"],
    ).hex()


def decode_negadoctor_params(hex_str):
    """152-char hex string -> params dict (pads dropped)."""
    vals = struct.unpack("<i18f", bytes.fromhex(hex_str))
    return {
        "film_stock": vals[0],
        "Dmin": list(vals[1:4]),
        "wb_high": list(vals[5:8]),
        "wb_low": list(vals[9:12]),
        "D_max": vals[13],
        "offset": vals[14],
        "black": vals[15],
        "gamma": vals[16],
        "soft_clip": vals[17],
        "exposure": vals[18],
    }
