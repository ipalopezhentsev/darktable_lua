"""Scanner banding: find a film scanner's fixed gain stripes and build the
darktable mask that cancels them.

A film scanner can leave a straight stripe across every frame of a roll at the
SAME place of its sensor (roll 2208-1, PrimeFilm XEs: one stripe ~0.55% of the
long side wide, ~7% brighter in the negative — a line 11–16 of 255 sRGB levels
darker in the positive — at 67% of the long side, perpendicular to it). It is
a GAIN error of the scanner: the same ratio at every brightness and in R and G
(B up to ~15% stronger), so multiplying the stripe's columns by the inverse
ratio removes it (in the positive: within 2 levels, every channel). DSLR scans never have it; it is
looked for only on rolls without a shutter time in the EXIF
(auto_negadoctor.camera_scan).

How it is found (specs/12_scanner_banding.md):
  1. every frame's EXPORT (already decoded by the analysis): the high-pass log
     luminance along the long side, median over the short side -> candidate
     peaks (frame_profile);
  2. the ROLL decides: a peak at the same place of the long side — folded,
     min(u, 1 - u), since frames may be turned 180° or mirrored — in at least
     MIN_SUPPORT_FRAC of the frames is a band (roll_consensus); a scene line never
     sits at one place across a roll;
  3. per frame at the SCANNER FILE's full resolution (its source, read again):
     the strip around the band, each row divided by the straight line through
     its flanks -> the band's ratio profile; the roll's TEMPLATE is the median of
     the frames' profiles aligned to sub-pixel; each frame then gets its own
     position (aligned) and strength (median over the rows where the scene is
     flat around the band, so a scene edge can't inflate it). Frames whose
     strength stays below MIN_GAIN (the scanner "healed") get nothing.

How it is corrected in darktable (design / encode): ONE exposure instance of
ours (multi_name MULTI_NAME), BEFORE input colour (so it scales the file's own
values, where the band is a pure gain), exposure = log2 of the strongest needed
gain, through a drawn mask that is, per pixel, the fraction of that exposure
the pixel needs. The mask is a SUM group of path rectangles, one per level of
the quantized profile (LEVELS), built so darktable's rasterizer draws them
PIXEL-EXACT at full resolution (path.c: a rectangle [A, B] covers pixels
floor(A) .. floor(B) + 1, whatever darktable's flip shows — measured through
darktable-cli for all 8 flips), half of each level as a plain rectangle and
half as the intersection of two inverted half-planes — the two err in opposite
directions when darktable renders at a reduced scale (darkroom fit-to-screen,
small exports), so their mix stays within ~0.3–0.5% there too.

All sizes are fractions of the frame's long side (resolution independent).
"""
import base64
import math
import os
import random
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass

# --- detection on the exports (fractions of the frame's long side) ---------
EDGE_FRAC = 0.03            # peaks this close to a frame end are the scanner's border
HP_FRAC = 0.015             # high-pass box of the candidate profile
PEAK_MIN = 0.008            # a candidate's high-pass log amplitude, at least
PEAKS_PER_FRAME = 6         # strongest candidates kept per frame
CONSENSUS_TOL_FRAC = 0.012  # frames' positions of one band spread this much
                            # (the scanner crops each frame itself: 2208-1 0.667–0.680)
MIN_SUPPORT_FRAC = 0.4      # a band shows in at least this share of the frames
MIN_SUPPORT_FRAMES = 3      # ... and in at least this many
MAX_BANDS = 3
SHAPE_TOL_FRAC = 0.02       # a scanner file whose short/long ratio differs from its
                            # export's by more, or that is smaller than the export,
                            # is not the file the export was made from (e.g. a raw's
                            # embedded thumbnail read by OpenCV): skipped

# --- profile on the scanner file (fractions of its long side) --------------
HALF_FRAC = 0.02            # analysis half window around a band
FLANK_IN_FRAC = 0.007       # flank baseline from here ...
FLANK_OUT_FRAC = 0.02       # ... to here, both sides
CORE_FRAC = 0.004           # half width fitted for the strength
ALIGN_FRAC = 0.006          # half width matched when aligning to the template
SUPPORT_FRAC = 0.0045       # the band's reach: the correction is 0 beyond it
TAPER_FRAC = 0.001          # ... reached through a linear taper this wide
BASE_FLOOR = 0.02           # rows whose flank baseline is darker are left out
TEMPLATE_STEP = 0.25        # template grid step, in reference-frame pixels
ALIGN_SEARCH = 3.0          # alignment search +-, reference-frame pixels
AMP_RANGE = (0.0, 2.5)      # a frame's strength relative to the template
# Where the band is judged: the rows whose background next to it is smooth. A
# scene (trees, a wall's edge) beside the band drags a median over ALL rows off
# the band (2208-1 raw0011 / raw0014: by 0.16% / 0.07% of the long side, a
# two-tone line left in a sky and on a wall). Rows are judged in groups (grain
# averages out):
GROUP_FRAC = 0.005          # rows per group, a fraction of the short side
CLEAN_TEX_REL = 1.5         # a smooth group's texture beside the band: at most this
CLEAN_TEX_ABS = 0.01        # x the frame's 10th percentile, or below this anyway
CLEAN_MIN_FRAC = 0.05       # fewer smooth rows than this share: all rows count

# --- the correction ---------------------------------------------------------
MIN_GAIN = 0.01             # a frame whose band needs less than 1% gets nothing
LEVELS = 12                 # mask levels (darktable residual ~1/(2*LEVELS) of the band)
MULTI_NAME = "auto_negadoctor banding"   # our exposure instance + form names
RESULTS_FILENAME = "banding_results.txt"

# darktable binary layouts (darktable 5.x)
EXPOSURE_MODVERSION = 7
BLENDOP_VERSION = 14
# blend params v14 with blend_cst = RGB (scene), normal blend, opacity 100, no
# feathering / blur; mask_mode (offset 0) and mask_id (offset 24) are patched
_BLEND_TEMPLATE = ("gz08eJxjYGBgYAFiCQYYOOHEgAZY0QWAgBGLGANDgz0Ej1Q+dlAx68oBEMbFx"
                   "wX+AwGIBgCbGCeh")
_MASK_MODE_DRAWN = 1 | 2           # DEVELOP_MASK_ENABLED | DEVELOP_MASK_MASK
MASK_PATH, MASK_GROUP = 2, 4       # dt_masks_type_t
_ST_USE, _ST_SHOW, _ST_INVERSE = 1, 2, 4
_ST_INTERSECTION, _ST_SUM = 16, 128
_POINT_USER = 2                    # DT_MASKS_POINT_STATE_USER
_FAR = 0.1                         # far edges this far outside the frame (normalized)


# ===========================================================================
# 1. Detection on the exports
# ===========================================================================

def _odd(k):
    k = max(3, int(k))
    return k if k % 2 else k + 1


def frame_profile(lin):
    """The export's candidate band positions: {"n": long side px, "m": short
    side px, "axis": "x" (landscape: the long side is x) | "y", "peaks":
    [(u, amp), …]} with u the peak's centre as a fraction of the long side and
    amp its high-pass log amplitude (+ brighter in the negative). None for an
    unusable frame."""
    if lin is None or lin.ndim < 2:
        return None
    lum = lin.mean(axis=2, dtype=np.float32) if lin.ndim == 3 else lin.astype(np.float32)
    h, w = lum.shape
    axis = "x" if w >= h else "y"
    if axis == "y":
        lum = lum.T
    n = lum.shape[1]
    if n < 50:
        return None
    lg = np.log(np.maximum(lum, 1e-5))
    k = _odd(round(n * HP_FRAC))
    hp = np.median(lg - cv2.blur(lg, (k, 1)), axis=0)
    edge = int(math.ceil(n * EDGE_FRAC))
    peaks = []
    a = np.abs(hp)
    for i in np.argsort(-a):
        if len(peaks) >= PEAKS_PER_FRAME or a[i] < PEAK_MIN:
            break
        if i < edge or i >= n - edge:
            continue
        if any(abs(i - j) < k for j, _amp in peaks):
            continue
        peaks.append((int(i), float(hp[i])))
    return {"n": int(n), "m": int(lum.shape[0]), "axis": axis,
            "peaks": [((i + 0.5) / n, amp) for i, amp in peaks]}


def _fold(u):
    return min(u, 1.0 - u)


def roll_consensus(profiles):
    """The roll's bands from its frames' frame_profile()s ({stem: profile}):
    [{"fold": folded position, "sign": +1/-1, "support": frames}], strongest
    support first. A band needs a peak within CONSENSUS_TOL_FRAC of the same
    folded position, of the same sign, in MIN_SUPPORT_FRAC of the frames."""
    profiles = {s: p for s, p in profiles.items() if p}
    if not profiles:
        return []
    need = max(MIN_SUPPORT_FRAMES, int(math.ceil(MIN_SUPPORT_FRAC * len(profiles))))
    pts = [(_fold(u), 1 if amp > 0 else -1, stem)
           for stem, p in profiles.items() for u, amp in p["peaks"]]
    bands = []
    while pts and len(bands) < MAX_BANDS:
        best = None
        for f0, s0, _stem in pts:
            near = {}
            for f, s, stem in pts:
                if s == s0 and abs(f - f0) <= CONSENSUS_TOL_FRAC:
                    if stem not in near or abs(f - f0) < abs(near[stem] - f0):
                        near[stem] = f
            if best is None or len(near) > len(best[1]):
                best = (s0, near)
        sign, near = best
        if len(near) < need:
            break
        centre = float(np.median(list(near.values())))
        bands.append({"fold": centre, "sign": sign, "support": len(near),
                      "frames": len(profiles)})
        pts = [p for p in pts if abs(p[0] - centre) > 2 * CONSENSUS_TOL_FRAC]
    return bands


# ===========================================================================
# 2. The profile on the scanner file
# ===========================================================================

def source_mismatch(profile, src):
    """Why the scanner file read (read_source_strips' result) can't be the one
    the export (its frame_profile) was made from, or None. The clean export is
    the whole file (darktable's crop is off), downscaled: the same short/long
    ratio, and never larger than the file."""
    n_e, m_e = profile.get("n"), profile.get("m")
    if not n_e or not m_e:
        return None                     # an older profile: nothing to compare
    r_e, r_s = m_e / n_e, src["m"] / src["n"]
    if abs(r_s - r_e) > SHAPE_TOL_FRAC * r_e:
        return (f"scanner file's shape {src['w']}x{src['h']} is not its export's "
                f"(short/long {r_s:.3f} vs {r_e:.3f})")
    if src["n"] < n_e * (1.0 - SHAPE_TOL_FRAC):
        return (f"scanner file {src['w']}x{src['h']} is smaller than its export "
                f"(long side {n_e})")
    return None


def read_source_strips(path, bands):
    """Read a scanner file and cut, for each roll band ({"fold", "sign"}), the
    strip around it at whichever end of the long side shows it (u = fold or
    1 - fold: the stronger peak of the band's sign).
    -> {"n", "m" (other side), "axis" ("x": the long side is x), "w", "h",
    "strips": [{"x0", "lum" (rows x cols float32, band vertical), "u"} per band]}."""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise RuntimeError(f"cannot read {path}")
    if raw.dtype == np.uint16:
        scale = 65535.0
    elif raw.dtype == np.uint8:
        scale = 255.0
    else:
        scale = 1.0
    h, w = raw.shape[:2]
    axis = "x" if w >= h else "y"
    n, m = (w, h) if axis == "x" else (h, w)
    half = int(round(n * (CONSENSUS_TOL_FRAC + HALF_FRAC))) + 2
    out = {"n": n, "m": m, "axis": axis, "w": w, "h": h, "strips": []}
    for band in bands:
        f, sign = band["fold"], band["sign"]
        best = None
        for u in (f, 1.0 - f):
            c = int(round(u * n))
            x0, x1 = max(0, c - half), min(n, c + half + 1)
            sl = raw[:, x0:x1] if axis == "x" else raw[x0:x1, :]
            if sl.ndim == 3:
                lum = sl[..., :3].mean(axis=2, dtype=np.float32)
            else:
                lum = sl.astype(np.float32)
            lum /= scale
            if axis == "y":
                lum = np.ascontiguousarray(lum.T)
            st = {"x0": x0, "lum": lum, "u": u}
            st["peak"] = _strip_peak(st, n, u, sign)
            if best is None or st["peak"][1] * sign > best["peak"][1] * sign:
                best = st
        out["strips"].append(best)
    return out


def _strip_hp(lum, n):
    lg = np.log(np.maximum(lum, 1e-5))
    k = _odd(round(n * HP_FRAC))
    return np.median(lg - cv2.blur(lg, (k, 1)), axis=0)


def _strip_peak(st, n, u, sign=None):
    """(index in the strip, high-pass value) of the strongest peak within
    CONSENSUS_TOL_FRAC of u (of `sign` when given)."""
    hp = _strip_hp(st["lum"], n)
    c = u * n - st["x0"]
    tol = n * CONSENSUS_TOL_FRAC
    lo, hi = max(0, int(c - tol)), min(len(hp), int(c + tol) + 1)
    if hi <= lo:
        return 0, 0.0
    seg = hp[lo:hi] * sign if sign else np.abs(hp[lo:hi])
    i = lo + int(np.argmax(seg))
    return i, float(hp[i])


def _rel_rows(lum, c, n):
    """Per-row ratio of the strip to the straight line through its flanks,
    columns c - half .. c + half (strip indices). -> (offsets, rel) or None."""
    half = int(round(n * HALF_FRAC))
    f0, f1 = max(2, int(round(n * FLANK_IN_FRAC))), int(round(n * FLANK_OUT_FRAC))
    if c - half < 0 or c + half + 1 > lum.shape[1] or f1 <= f0:
        return None
    win = lum[:, c - half:c + half + 1].astype(np.float64)
    xs = np.arange(-half, half + 1)
    lm = (xs <= -f0) & (xs >= -f1)
    rm = (xs >= f0) & (xs <= f1)
    lv = np.median(win[:, lm], axis=1)
    rv = np.median(win[:, rm], axis=1)
    lx, rx = xs[lm].mean(), xs[rm].mean()
    base = lv[:, None] + (rv - lv)[:, None] * (xs[None, :] - lx) / (rx - lx)
    ok = (base > BASE_FLOOR).all(axis=1)
    if ok.sum() < max(20, lum.shape[0] // 10):
        return None
    return xs, win[ok] / base[ok]


def _clean_rows(xs, rel, n, m):
    """Which rows of `rel` (_rel_rows) show the band on a smooth background:
    rows averaged in groups of GROUP_FRAC of the short side `m` (film grain
    averages out, a scene edge stays), a group's texture = the spread of its
    ratio BESIDE the band (outside the band's reach, inside the window); smooth
    = at most CLEAN_TEX_REL x the frame's 10th percentile, or below
    CLEAN_TEX_ABS. Fewer than CLEAN_MIN_FRAC of the rows smooth: all rows."""
    nr = rel.shape[0]
    allrows = np.ones(nr, dtype=bool)
    beside = np.abs(xs) > n * (SUPPORT_FRAC + TAPER_FRAC) + 2
    if beside.sum() < 4:
        return allrows
    g = max(1, int(round(m * GROUP_FRAC)))
    ng = nr // g
    if ng < 4:
        return allrows
    grp = rel[:ng * g][:, beside].reshape(ng, g, int(beside.sum())).mean(axis=1)
    tex = np.std(grp, axis=1)
    thr = max(CLEAN_TEX_ABS, CLEAN_TEX_REL * float(np.quantile(tex, 0.1)))
    smooth = np.repeat(tex <= thr, g)
    clean = np.zeros(nr, dtype=bool)
    clean[:ng * g] = smooth
    if clean.sum() < max(20, CLEAN_MIN_FRAC * nr):
        return allrows
    return clean


def _centroid(xs, prof, sign, n):
    core = np.abs(xs) <= max(2, int(round(n * CORE_FRAC)))
    wgt = np.maximum(prof[core] * sign, 0)
    if wgt.sum() <= 0:
        return 0.0
    return float((xs[core] * wgt).sum() / wgt.sum())


class _FrameBand:
    """One frame's data for one band (see analyse_roll). A frame whose file
    shows the band at the other end of the long side than most of the roll's
    (turned 180°, or a portrait frame turned the other way) sees the band's
    profile REVERSED: `rev` maps it onto the template's direction (the
    sensor's)."""

    def __init__(self, stem, src, strip, sign):
        self.stem, self.sign = stem, sign
        self.n, self.m, self.axis = src["n"], src["m"], src["axis"]
        self.w, self.h = src["w"], src["h"]
        self.x0, self.lum, self.u = strip["x0"], strip["lum"], strip["u"]
        i, _v = _strip_peak(strip, self.n, self.u, sign)
        self.c = i                     # strip index of the band's peak
        self.xs = self.rel = self.prof = self.clean = None
        self.cen = 0.0
        self.shift = 0.0               # template alignment, reference px
        self.rev = False               # set by analyse_roll
        if self.measure(self.c):
            self.relocate()

    @property
    def s(self):
        return -1.0 if self.rev else 1.0

    def measure(self, c):
        rr = _rel_rows(self.lum, c, self.n)
        if rr is None:
            self.xs = None
            return False
        self.c = c
        self.xs, self.rel = rr
        self.clean = _clean_rows(self.xs, self.rel, self.n, self.m)
        self.prof = np.median(self.rel[self.clean], axis=0) - 1.0
        self.cen = _centroid(self.xs, self.prof, self.sign, self.n)
        return True

    def relocate(self):
        """The first look (the strip's peak over ALL rows) can sit off the band
        where the scene beside it is busy: find the band again on the smooth
        rows' profile (its strongest point of the band's sign within the
        roll's tolerance) and measure there."""
        tol = self.n * CONSENSUS_TOL_FRAC
        reach = self.n * SUPPORT_FRAC
        k = _odd(round(reach))                 # the band's plateau, not a grain spike
        sm = cv2.blur((self.prof * self.sign)[None, :].astype(np.float64), (k, 1))[0]
        near = np.abs(self.xs) <= tol
        if not near.any():
            return
        i = int(self.xs[near][np.argmax(sm[near])])
        c0 = self.c
        if i != 0 and not self.measure(c0 + i):
            self.measure(c0)                   # (the strip's end: keep the first look)

    def pos(self, sc):
        """The band's centre, source pixel-index coordinates along its normal."""
        return self.x0 + self.c + self.cen + self.shift * sc


def _on_grid(fb, grid, sc, shift):
    """fb's profile sampled at template grid points (reference px): template
    point g sits at strip offset cen + shift * sc + s * g * sc."""
    return np.interp(fb.cen + shift * sc + fb.s * grid * sc, fb.xs, fb.prof,
                     left=np.nan, right=np.nan)


def _align(fb, grid, tmpl, sc, wref):
    core = np.abs(grid) <= wref * ALIGN_FRAC
    t = tmpl[core]
    tt = float(np.nansum(t * t))
    if tt <= 0:
        return fb.shift
    best = None
    for dd in np.arange(-ALIGN_SEARCH, ALIGN_SEARCH + 1e-9, TEMPLATE_STEP / 2):
        g = _on_grid(fb, grid, sc, fb.shift + dd)[core]
        ok = np.isfinite(g)
        if ok.sum() < 0.8 * len(g):
            continue
        a = float(np.sum(g[ok] * t[ok]) / max(np.sum(t[ok] ** 2), 1e-12))
        err = float(np.sum((g[ok] - a * t[ok]) ** 2))
        if best is None or err < best[0]:
            best = (err, dd)
    return fb.shift + (best[1] if best else 0.0)


def _template(fbs, wref):
    """The roll's band template on a grid of reference-frame pixels: the median
    of the frames' profiles, aligned to sub-pixel (4 rounds)."""
    reach = wref * FLANK_IN_FRAC
    grid = np.arange(-reach, reach + 1e-9, TEMPLATE_STEP)
    tmpl = None
    for _round in range(4):
        stack = np.array([_on_grid(fb, grid, fb.n / wref, fb.shift) for fb in fbs])
        tmpl = np.nanmedian(stack, axis=0)
        tmpl = np.where(np.isfinite(tmpl), tmpl, 0.0)
        for fb in fbs:
            fb.shift = _align(fb, grid, tmpl, fb.n / wref, wref)
    # the band's reach: 0 beyond SUPPORT, through a short linear taper
    s0, s1 = wref * (SUPPORT_FRAC - TAPER_FRAC), wref * SUPPORT_FRAC
    taper = np.clip((s1 - np.abs(grid)) / max(s1 - s0, 1e-9), 0.0, 1.0)
    return grid, tmpl * taper


def _fit_strength(fb, grid, tmpl, wref):
    """The frame's band strength relative to the template: the median of the
    per-row least-squares strengths over the smooth rows (_clean_rows) that fit
    it best (the flatter half — where no scene edge crosses the band), clamped
    to AMP_RANGE."""
    sc = fb.n / wref
    d = fb.xs - fb.cen - fb.shift * sc             # offsets from the band's centre
    t = np.interp(fb.s * d / sc, grid, tmpl, left=0.0, right=0.0)
    core = np.abs(d) <= max(2, fb.n * CORE_FRAC)
    t = t[core]
    tt = float(t @ t)
    if tt <= 0:
        return 0.0, 0.0
    r = fb.rel[fb.clean][:, core] - 1.0
    a_rows = (r @ t) / tt
    res = np.sqrt(np.mean((r - a_rows[:, None] * t[None, :]) ** 2, axis=1))
    good = res <= np.quantile(res, 0.5)
    amp = float(np.median(a_rows[good]))
    return float(np.clip(amp, *AMP_RANGE)), float(np.median(res[good]))


def _gain_samples(fb, grid, tmpl, wref, amp):
    """(j0, gains): the gain each source pixel j0 .. j0+len-1 along the band's
    normal needs (1 / (1 + the band's ratio))."""
    sc = fb.n / wref
    pos = fb.pos(sc)
    reach = fb.n * SUPPORT_FRAC
    j0 = max(0, int(math.floor(pos - reach)) - 1)
    j1 = min(fb.n - 1, int(math.ceil(pos + reach)) + 1)
    j = np.arange(j0, j1 + 1)
    b = amp * np.interp(fb.s * (j - pos) / sc, grid, tmpl, left=0.0, right=0.0)
    b = np.maximum(b, -0.9)                         # never a non-positive gain
    return j0, 1.0 / (1.0 + b)


def analyse_roll(profiles, sources, workers=4, log=print):
    """The roll's scanner bands, per frame. `profiles` = {stem: frame_profile},
    `sources` = {stem: path of the scanner file}. -> ({stem: [band, …]}, info).

    A band dict: {"axis": "x" | "y" (the source axis the correction varies
    along = the band's normal), "n" (the source's size along it), "w", "h"
    (source size), "pos" (centre, source pixel-index coordinates), "amp"
    (strength vs the roll's template), "j0", "gain" (needed gain of source
    pixels j0 …), "ev" (log2 of its strongest gain), "sign", "fold"}. A frame
    whose band needs less than MIN_GAIN is left out ("healed")."""
    info = {"bands": [], "frames": 0, "corrected": 0, "skipped": {}}
    bands = roll_consensus(profiles)
    info["consensus"] = bands
    if not bands:
        return {}, info
    stems = [s for s in profiles if profiles[s] and s in sources]
    missing = [s for s in profiles if profiles[s] and s not in sources]
    for s in missing:
        info["skipped"][s] = "no scanner file (source_paths.txt)"

    def read(stem):
        try:
            src = read_source_strips(sources[stem], bands)
        except Exception as e:                       # unreadable file
            return stem, None, f"scanner file unreadable: {e}"
        why = source_mismatch(profiles[stem], src)
        return (stem, None, why) if why else (stem, src, None)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        read_out = list(ex.map(read, stems))
    per_stem = {}
    for bi, band in enumerate(bands):
        fbs = []
        for stem, src, err in read_out:
            if src is None:
                info["skipped"][stem] = err
                continue
            fb = _FrameBand(stem, src, src["strips"][bi], band["sign"])
            if fb.xs is None:
                info["skipped"][stem] = "band too near the edge / frame too dark"
                continue
            fbs.append(fb)
        if len(fbs) < MIN_SUPPORT_FRAMES:
            continue
        # the sensor's direction = the end of the long side most frames show
        # the band at; the others see it reversed
        near = sum(1 for fb in fbs if fb.u < 0.5)
        canon_low = near * 2 >= len(fbs)
        for fb in fbs:
            fb.rev = (fb.u < 0.5) != canon_low
        wref = float(np.median([fb.n for fb in fbs]))
        grid, tmpl = _template(fbs, wref)
        peak = float(np.max(tmpl * band["sign"]))
        bi_info = {"fold": band["fold"], "sign": band["sign"],
                   "support": band["support"], "template_peak": round(peak, 5),
                   "reference_px": wref, "frames": {}}
        info["bands"].append(bi_info)
        if peak < MIN_GAIN:
            bi_info["note"] = "template below MIN_GAIN"
            continue
        for fb in fbs:
            amp, res = _fit_strength(fb, grid, tmpl, wref)
            j0, gain = _gain_samples(fb, grid, tmpl, wref, amp)
            need = float(np.max(np.abs(gain - 1.0)))
            bi_info["frames"][fb.stem] = {"amp": round(amp, 4), "need": round(need, 5),
                                          "pos": round(fb.pos(fb.n / wref), 3)}
            if need < MIN_GAIN:
                continue
            g_ext = float(gain.min() if band["sign"] > 0 else gain.max())
            per_stem.setdefault(fb.stem, []).append({
                "axis": fb.axis, "n": int(fb.n), "w": int(fb.w), "h": int(fb.h),
                "pos": round(fb.pos(fb.n / wref), 4), "amp": round(amp, 5),
                "fit_residual": round(res, 5), "j0": int(j0),
                "gain": [round(float(v), 6) for v in gain],
                "ev": round(math.log2(g_ext), 6), "sign": int(band["sign"]),
                "fold": round(float(band["fold"]), 6),
            })
    # one exposure instance per frame: keep the bands of its strongest band's sign
    for stem, bl in per_stem.items():
        lead = max(bl, key=lambda b: abs(b["ev"]))
        per_stem[stem] = [b for b in bl if b["sign"] == lead["sign"]]
    info["frames"] = len(profiles)
    info["corrected"] = len(per_stem)
    if log:
        for b in info["bands"]:
            log(f"Scanner banding: band at {b['fold']:.4f} of the long side "
                f"(either end), in {b['support']}/{len(profiles)} exports, template "
                f"peak {b['template_peak']:+.4f}; corrected on "
                f"{sum(1 for f in b['frames'].values() if f['need'] >= MIN_GAIN)} frame(s)")
        for s, why in sorted(info["skipped"].items()):
            log(f"  banding: {s} skipped — {why}")
    return per_stem, info


# ===========================================================================
# 3. Applying it to an export (the debug UI's preview)
# ===========================================================================

def _gain_full(band):
    """Gain of every source pixel along the band's normal (1 outside)."""
    g = np.ones(band["n"], dtype=np.float64)
    gs = np.asarray(band["gain"], dtype=np.float64)
    j0 = band["j0"]
    g[j0:j0 + len(gs)] = gs[:max(0, min(len(gs), band["n"] - j0))]
    return g


def export_scale(n, m, ne, me):
    """The scale darktable exported a source of n x m pixels (long x short side)
    at, given the export's ne x me. darktable (imageio.c) takes scale =
    max_width / width (or the height's), and the size = floor(scale * size) —
    so a 2000 px target can come out 1999 px through the division's rounding,
    and ne / n is then NOT the scale (the band would sit up to a pixel off).
    The target was ne or ne + 1 on one of the sides: the candidate darktable's
    own double arithmetic turns into exactly ne x me (Python floats are the
    same IEEE doubles); ne / n when none does."""
    cands = []
    for size, out in ((n, ne), (m, me)):
        for target in (out, out + 1):
            s = target / size
            if math.floor(s * n) == ne and math.floor(s * m) == me:
                cands.append(s)
    return float(np.median(cands)) if cands else ne / n


def _lanczos3(d):
    d = np.asarray(d, dtype=np.float64)
    return np.where(np.abs(d) < 3.0, np.sinc(d) * np.sinc(d / 3.0), 0.0)


def export_gain(band, exp_w, exp_h, mirrored):
    """The band's gain on an export of the frame (exp_w x exp_h, its long side
    the source's long side): (axis of the export it varies along, gain per
    export pixel). As darktable's export resamples (interpolation.c, lanczos3 —
    its default export interpolator): export pixel i is centred on source
    pixel INDEX i / scale (export_scale), the kernel 3 export pixels wide
    either side. `mirrored`: the export runs the long side the other way (its
    base orientation flips that axis: index k is source index n - 1 - k)."""
    e_axis = "x" if exp_w >= exp_h else "y"
    ne, me = (exp_w, exp_h) if e_axis == "x" else (exp_h, exp_w)
    g = _gain_full(band)
    n = band["n"]
    m = band["h"] if band["axis"] == "x" else band["w"]
    s = export_scale(n, m, ne, me)
    if mirrored:
        g = g[::-1]
    c = np.arange(ne) / s                                # kernel centres, source index
    unit = min(s, 1.0)                                   # kernel unit: output px when downscaling
    r = int(math.ceil(3.0 / unit)) + 1
    j = np.floor(c)[:, None] + np.arange(-r, r + 2)[None, :]
    wgt = _lanczos3((j - c[:, None]) * unit)
    jj = np.clip(j, 0, n - 1).astype(np.int64)
    out = (wgt * g[jj]).sum(axis=1) / np.maximum(wgt.sum(axis=1), 1e-12)
    return e_axis, out.astype(np.float32)


def export_mirrored(band, export_u=None, base_code=None):
    """Whether the export runs the band's normal the other way round: from the
    frame's base orientation code when known (its FLIP bit on that source
    axis), else from where the export showed the band (export_u, the long-side
    fraction) vs the source."""
    if base_code is not None and base_code >= 0:
        bit = 2 if band["axis"] == "x" else 1          # FLIP_X / FLIP_Y
        return bool(base_code & bit)
    if export_u is not None:
        u = band["pos"] / band["n"]
        return bool(abs(export_u - (1.0 - u)) < abs(export_u - u))
    return False


def apply_lin(lin, bands):
    """`lin` (an export) with its bands corrected (a new array; `lin` itself
    when there is nothing to do). Each band dict carries "export_mirrored"."""
    if not bands or lin is None:
        return lin
    h, w = lin.shape[:2]
    out = lin.astype(np.float32, copy=True)
    for band in bands:
        axis, g = export_gain(band, w, h, bool(band.get("export_mirrored")))
        if axis == "x":
            out *= g[None, :, None] if out.ndim == 3 else g[None, :]
        else:
            out *= g[:, None, None] if out.ndim == 3 else g[:, None]
    return out


# ===========================================================================
# 4. The darktable mask
# ===========================================================================

def covered(a, b):
    """Pixels darktable's path rasterizer fills for a rectangle whose edges
    along one axis sit at continuous pixel coordinates a < b (in the frame
    darktable renders, after its flip): floor(a) .. floor(b) + 1 (path.c's
    edge-flag fill + its falloff's neighbour write; measured through
    darktable-cli for all 8 flips, both band directions)."""
    return math.floor(a), math.floor(b) + 1


def covered_shrunk(a, b):
    """Pixels the intersection of two INVERTED half-planes (-inf, a] and
    [b, +inf) covers: floor(a) + 2 .. floor(b) - 1."""
    return math.floor(a) + 2, math.floor(b) - 1


def _runs(q, k):
    """Maximal runs [s, e] of q >= k."""
    on = q >= k
    out, j, n = [], 0, len(q)
    while j < n:
        if on[j]:
            s = j
            while j < n and on[j]:
                j += 1
            out.append((s, j - 1))
        else:
            j += 1
    return out


def mask_target(band, g_ext):
    """The mask value each source pixel j0 … of the band needs under an
    exposure of log2(g_ext): (1 - gain) / (1 - g_ext), in [0, 1]."""
    c = np.asarray(band["gain"], dtype=np.float64)
    return np.clip((1.0 - c) / (1.0 - g_ext), 0.0, 1.0)


def slabs(band, g_ext, flip_code, levels=LEVELS):
    """The band's mask as rectangles in SOURCE pixel coordinates along its
    normal: [("plain", a, b, opacity) | ("shrunk", a, b, opacity)] so that, in
    the frame darktable shows (flip_code), each level run [L, R] is covered
    exactly: plain = [L + 0.5, R - 0.5] -> covered L..R; shrunk = the inverted
    half-planes at L - 1.5 / R + 1.5 -> L..R. Each run is half plain, half
    shrunk (a one-pixel run, which a plain rectangle can't draw, all shrunk)."""
    m = mask_target(band, g_ext)
    n, j0 = band["n"], band["j0"]
    mirrored = _mirrored(flip_code, band["axis"])
    if mirrored:                       # the frame darktable shows: index n-1-j
        r0 = n - 1 - (j0 + len(m) - 1)
        m = m[::-1]
    else:
        r0 = j0
    q = np.clip(np.round(m * levels), 0, levels).astype(int)
    out = []

    def to_src(x):                     # continuous coordinate, shown -> source
        return n - x if mirrored else x
    for k in range(1, levels + 1):
        for s, e in _runs(q, k):
            lo, hi = r0 + s, r0 + e
            if hi > lo:
                a, b = sorted((to_src(lo + 0.5), to_src(hi - 0.5)))
                out.append(("plain", a, b, 0.5 / levels))
                w = 0.5 / levels
            else:
                w = 1.0 / levels
            a, b = sorted((to_src(lo - 1.5), to_src(hi + 1.5)))
            out.append(("shrunk", a, b, w))
    return out


def _mirrored(flip_code, axis):
    """Whether darktable's flip `flip_code` runs the source `axis` backwards."""
    bit = 2 if axis == "x" else 1                       # FLIP_X / FLIP_Y
    return bool(flip_code is not None and flip_code >= 0 and flip_code & bit)


def raster(slab_list, n, flip_code, axis, scale=1.0):
    """What darktable draws for slab_list across a band whose normal is `axis`
    of a source n pixels long, rendered at `scale` (1 = full resolution) in the
    frame flip_code shows: the mask value of each rendered pixel, in the SHOWN
    order (covered / covered_shrunk; for tests and the design's self-check).
    At scale 1 a mirrored frame's pixel i is source pixel n - 1 - i."""
    mirrored = _mirrored(flip_code, axis)
    size = int(math.ceil(n * scale))
    acc = np.zeros(size)
    for kind, a, b, op in slab_list:
        if mirrored:
            a, b = n - b, n - a
        a, b = a * scale, b * scale
        lo, hi = covered(a, b) if kind == "plain" else covered_shrunk(a, b)
        lo, hi = max(lo, 0), min(hi, size - 1)
        if hi >= lo:
            acc[lo:hi + 1] = np.minimum(1.0, acc[lo:hi + 1] + op)
    return acc


def _gz(raw):
    c = zlib.compress(raw)
    return "gz%02d%s" % (min(len(raw) // len(c) + 1, 99), base64.b64encode(c).decode())


def _ungz(s):
    return zlib.decompress(base64.b64decode(s[4:]))


def exposure_params_hex(ev):
    """exposure v7 params: manual mode, black 0, `ev`, deflicker defaults,
    no exposure-bias / highlight-preservation compensation."""
    return struct.pack("<iffffii", 0, 0.0, float(ev), 50.0, -4.0, 0, 0).hex()


def blend_params(mask_id):
    b = bytearray(_ungz(_BLEND_TEMPLATE))
    struct.pack_into("<I", b, 0, _MASK_MODE_DRAWN)
    struct.pack_into("<i", b, 24, int(mask_id))
    return _gz(bytes(b))


def _rect_hex(axis, a_norm, b_norm):
    """A 4-corner path (TL, BL, BR, TR; sharp corners, no feather) spanning
    [a_norm, b_norm] along `axis` and the whole frame (+ _FAR) across it."""
    lo, hi = -_FAR, 1.0 + _FAR
    if axis == "x":
        pts = [(a_norm, lo), (a_norm, hi), (b_norm, hi), (b_norm, lo)]
    else:
        pts = [(lo, a_norm), (lo, b_norm), (hi, b_norm), (hi, a_norm)]
    return b"".join(struct.pack("<ffffffffi", x, y, x, y, x, y, 0.0, 0.0, _POINT_USER)
                    for x, y in pts).hex()


def design(bands, flip_code=0, levels=LEVELS, seed=None):
    """The darktable correction of a frame's bands: {"ev", "exposure" (params
    hex), "blend" (blendop params), "group" (the mask id the blend uses),
    "forms": [(id, type, nb, name, points hex), …] (paths, inner groups, the
    outer group last), "slabs"}. flip_code = the flip darktable will show the
    frame with (0..7; None / -1 = unknown, treated as 0 — off by at most a
    pixel at full resolution)."""
    if not bands:
        return None
    sign = bands[0]["sign"]
    g_ext = (min(min(b["gain"]) for b in bands) if sign > 0 else
             max(max(b["gain"]) for b in bands))
    if abs(g_ext - 1.0) < 1e-6:
        return None
    rng = random.Random(seed if seed is not None else os.urandom(8))
    used = set()

    def new_id():
        # below darktable's own time()-based form ids (~1.7e9)
        while True:
            i = rng.randrange(100_000_000, 999_999_999)
            if i not in used:
                used.add(i)
                return i
    gid = new_id()                     # the outer group: every member's parent
    forms, outer, all_slabs = [], [], []
    k = 0
    for band in bands:
        sl = slabs(band, g_ext, flip_code, levels)
        all_slabs.append(sl)
        n, axis = band["n"], band["axis"]
        for kind, a, b, op in sl:
            k += 1
            if kind == "plain":
                fid = new_id()
                forms.append((fid, MASK_PATH, 4, f"{MULTI_NAME} {k}",
                              _rect_hex(axis, a / n, b / n)))
                outer.append(struct.pack("<iiif", fid, gid, _ST_USE | _ST_SHOW | _ST_SUM, op))
            else:
                left, right, pair = new_id(), new_id(), new_id()
                forms.append((left, MASK_PATH, 4, f"{MULTI_NAME} {k}a",
                              _rect_hex(axis, -_FAR, a / n)))
                forms.append((right, MASK_PATH, 4, f"{MULTI_NAME} {k}b",
                              _rect_hex(axis, b / n, 1.0 + _FAR)))
                inner = (struct.pack("<iiif", left, pair,
                                     _ST_USE | _ST_SHOW | _ST_INVERSE | _ST_SUM, 1.0)
                         + struct.pack("<iiif", right, pair,
                                       _ST_USE | _ST_SHOW | _ST_INVERSE | _ST_INTERSECTION,
                                       1.0))
                forms.append((pair, MASK_GROUP, 2, f"{MULTI_NAME} {k}", inner.hex()))
                outer.append(struct.pack("<iiif", pair, gid, _ST_USE | _ST_SHOW | _ST_SUM, op))
    forms.append((gid, MASK_GROUP, len(outer), MULTI_NAME, b"".join(outer).hex()))
    ev = math.log2(g_ext)
    return {"ev": ev, "exposure": exposure_params_hex(ev), "blend": blend_params(gid),
            "group": gid, "forms": forms, "slabs": all_slabs,
            "w": int(bands[0]["w"]), "h": int(bands[0]["h"])}


def results_lines(stem, des):
    """banding_results.txt lines for one frame: `BAND|stem|ev=…|w=…|h=…|
    exposure=<hex>|blend=<gz>|forms=<count>` (w x h = the scanner file the mask
    was drawn for: the Lua side skips an image of another size) + one
    `FORM|stem|id|type|nb|name|points` per form, or `NOBAND|stem` (no
    correction: the Lua side removes ours if present)."""
    if not des:
        return [f"NOBAND|{stem}"]
    lines = [f"BAND|{stem}|ev={des['ev']:.6f}|w={des['w']}|h={des['h']}"
             f"|exposure={des['exposure']}|blend={des['blend']}"
             f"|forms={len(des['forms'])}"]
    for fid, typ, nb, name, hexs in des["forms"]:
        lines.append(f"FORM|{stem}|{fid}|{typ}|{nb}|{name}|{hexs}")
    return lines
