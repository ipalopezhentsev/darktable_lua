"""Render darktable's retouch HEAL of a spot set onto an exported frame.

The ground truth of auto_retouch is what darktable's retouch module made of the
frame — a clean picture — not where the brushes sat: two brush sets that heal a
speck in a blue sky to the same clear sky are equally right. This module
reproduces darktable's heal (src/common/heal.c, after T. Georgiev, "Photoshop
Healing Brush: a Tool for Seamless Cloning"):

  1. the brush mask is placed at the defect (dest) and, shifted by the form's
     INTEGER source offset, at the source; an offset of 0 heals nothing;
  2. diff = dest - source over the mask's neighbourhood;
  3. inside the mask diff is replaced by the solution of Laplace's equation
     whose boundary values are diff around the mask (darktable iterates an
     over-relaxed Gauss-Seidel to convergence; here a direct sparse solve);
  4. healed = source + diff inside the mask. Our brushes are hard (hardness =
     density = 1), so darktable's mask is all-or-nothing (measured) and the
     healed pixels simply replace the old ones.

Forms are healed one after the other on the same buffer, as darktable does (a
later form's source sees the earlier heals).

The masks follow OUR encoder (detect_dust.generate_xmp_data_for_spots):
  * dot    — a disc of radius `brush_radius_px` at (cx, cy); its source
             (src_cx, src_cy) is where the centre is copied from;
  * stroke — the brush swept along the Bezier curve darktable draws through
             `path` (Catmull-Rom handles, make_stroke_mask_points), half-width
             `brush_radius_px`, round ends; darktable translates the whole
             stroke so path[0] lands on (src_cx, src_cy).
A spot without a source gets the encoder's fallback offset (1 % of the frame
right + down — the encoder applies it in raw space, so this is approximate).

FIDELITY (tests/test_heal_render.py, darktable-cli on a PNG, where darktable
heals the very values we see): given darktable's own mask, this heal equals
darktable's to 8-bit rounding, spot by spot (dots, a stroke, offsets truncated
the float32 way). The modelled mask differs from darktable's raster only in a
few boundary pixels (DT_GRID_*), so the healed picture differs there.

DOMAIN: darktable heals the NEGATIVE before negadoctor inverts it; this heals
the exported positive. Both sides of a comparison (ground truth vs a candidate)
are rendered here, so the difference largely cancels.

The heal is LINEAR in the pixel values (given the masks), so healing a gray
image gives exactly the gray of the healed colour image: the score works on
gray, the debug UI's preview on colour.
"""
import math

import numpy as np

HEAL_SOURCE_OFFSET_FRAC = 0.01     # the encoder's fallback source offset (approx.)
STROKE_SAMPLE_FRAC = 0.25          # disc spacing along a stroke, × its half-width
# darktable's brush RASTER, measured with darktable-cli (tests/test_heal_render.py:
# a clone from white into black reads the mask back): it covers the pixels
# within (radius - DT_GRID_SHRINK) of the encoded point moved DT_GRID_SHIFT up
# and left. Both are fractions of ONE PIXEL of the image darktable heals (its
# pixel grid convention), not sizes: they are the same at any resolution.
DT_GRID_SHIFT = 0.9
DT_GRID_SHRINK = 0.15


def _bezier_samples(path, step_px):
    """Points along the curve darktable draws through `path`: cubic Bezier
    segments between consecutive nodes with Catmull-Rom handles (± (next -
    prev) / 6, one-sided at the ends — make_stroke_mask_points), sampled at
    most `step_px` apart."""
    pts = np.asarray(path, dtype=np.float64)
    n = len(pts)
    if n == 1:
        return pts
    out = [pts[:1]]
    for i in range(n - 1):
        p0, p3 = pts[i], pts[i + 1]
        t0 = (pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]) / 6.0
        t1 = (pts[min(i + 2, n - 1)] - pts[i]) / 6.0
        c1, c2 = p0 + t0, p3 - t1
        approx = (np.linalg.norm(c1 - p0) + np.linalg.norm(c2 - c1)
                  + np.linalg.norm(p3 - c2))
        k = max(2, int(math.ceil(approx / max(step_px, 1e-3))) + 1)
        t = np.linspace(0.0, 1.0, k)[1:, None]
        seg = ((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * c1
               + 3 * (1 - t) * t ** 2 * c2 + t ** 3 * p3)
        out.append(seg)
    return np.concatenate(out)


def spot_geometry(spot, width, height):
    """(centres, radius, (ox, oy)) of a spot, in the healed image's pixel grid:
    the disc centres whose union is darktable's brush mask (one for a dot,
    samples along the curve for a stroke) and its radius — both moved onto
    darktable's raster (DT_GRID_SHIFT / DT_GRID_SHRINK) — and the integer
    offset from a healed pixel to the pixel it is healed from."""
    r = float(spot["brush_radius_px"])
    if spot.get("kind") == "stroke" and len(spot.get("path") or []) >= 2:
        path = [(float(x), float(y)) for x, y in spot["path"]]
        ax, ay = path[0]
    else:
        ax, ay = float(spot["cx"]), float(spot["cy"])
        path = None
    if spot.get("src_cx") is not None and spot.get("src_cy") is not None:
        sx, sy = float(spot["src_cx"]), float(spot["src_cy"])
    else:
        sx = ax + HEAL_SOURCE_OFFSET_FRAC * width
        sy = ay + HEAL_SOURCE_OFFSET_FRAC * height
    rr = max(r - DT_GRID_SHRINK, 0.5)
    if path is not None:
        shifted = [(x - DT_GRID_SHIFT, y - DT_GRID_SHIFT) for x, y in path]
        centres = _bezier_samples(shifted, max(0.25, rr * STROKE_SAMPLE_FRAC))
    else:
        centres = np.array([[ax - DT_GRID_SHIFT, ay - DT_GRID_SHIFT]])
    return centres, rr, (-_dt_delta(ax, sx, width), -_dt_delta(ay, sy, height))


def _dt_delta(target, source, size):
    """darktable's integer heal offset along one axis (retouch.c
    rt_masks_point_calc_delta): both points as the float32 fractions the XMP
    stores, times the image size in float32, subtracted and TRUNCATED toward
    zero — so an offset of exactly 200 px can come out as 199."""
    f = np.float32
    n = f(size)
    return int(f(f(target / size) * n) - f(f(source / size) * n))


def mask_window(centres, r, width, height, pad=2):
    """The brush mask in its own window: (x0, y0, mask bool[h, w]) — the pixels
    within `r` of any centre; the window is the mask's bounding box + `pad`
    px (darktable's mask buffer margin), clipped to the frame. None when the
    mask misses the frame."""
    x0 = max(0, int(math.floor(centres[:, 0].min() - r)) - pad)
    y0 = max(0, int(math.floor(centres[:, 1].min() - r)) - pad)
    x1 = min(width, int(math.ceil(centres[:, 0].max() + r)) + pad + 1)
    y1 = min(height, int(math.ceil(centres[:, 1].max() + r)) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    mask = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    r2 = r * r
    ri = int(math.ceil(r))
    for cx, cy in centres:
        bx0, by0 = max(x0, int(math.floor(cx)) - ri), max(y0, int(math.floor(cy)) - ri)
        bx1 = min(x1, int(math.floor(cx)) + ri + 2)
        by1 = min(y1, int(math.floor(cy)) + ri + 2)
        if bx1 <= bx0 or by1 <= by0:
            continue
        yy, xx = np.ogrid[by0:by1, bx0:bx1]
        mask[by0 - y0:by1 - y0, bx0 - x0:bx1 - x0] |= (
            (xx - cx) ** 2 + (yy - cy) ** 2 <= r2)
    if not mask.any():
        return None
    return x0, y0, mask


def _laplace_fill(diff, mask):
    """diff (h, w[, c]) with its values inside `mask` replaced by the harmonic
    interpolation of the values around it (Dirichlet), the frame edge being a
    free (Neumann) boundary — darktable's Adiag = 4 - edges."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    n = len(ys)
    idx = -np.ones((h, w), dtype=np.int64)
    idx[ys, xs] = np.arange(n)
    flat = diff.reshape(h, w, -1).astype(np.float64)
    rhs = np.zeros((n, flat.shape[2]))
    diag = np.zeros(n)
    rows, cols = [], []
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ny, nx = ys + dy, xs + dx
        inside = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
        diag += inside
        nyi, nxi = ny[inside], nx[inside]
        k = np.nonzero(inside)[0]
        nb = idx[nyi, nxi]
        unk = nb >= 0
        rows.append(k[unk])
        cols.append(nb[unk])
        known = ~unk
        np.add.at(rhs, k[known], flat[nyi[known], nxi[known]])
    rows = np.concatenate(rows + [np.arange(n)])
    cols = np.concatenate(cols + [np.arange(n)])
    vals = np.concatenate([-np.ones(len(rows) - n), diag])
    a = coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()
    sol = splu(a).solve(rhs)
    out = flat.copy()
    out[ys, xs] = sol
    return out.reshape(diff.shape)


def heal_spots(image, spots, inplace=False):
    """`image` (h, w) or (h, w, c), any dtype, with every spot healed, in order,
    as darktable's retouch heal does (module doc). Returns float32 (a new array
    unless `inplace` and the input is already float32)."""
    img = image if (inplace and image.dtype == np.float32) else image.astype(np.float32)
    height, width = img.shape[:2]
    for spot in spots:
        heal_one(img, spot, width, height)
    return img


def heal_one(img, spot, width=None, height=None, mask_win=None):
    """Heal one spot into float32 `img` in place. Returns the mask window
    (x0, y0, mask) it changed, or None (nothing to heal: the mask misses the
    frame, or the source IS the spot — darktable skips a zero offset).
    `mask_win` replaces the modelled mask (tests feed darktable's own)."""
    height, width = img.shape[:2] if width is None else (height, width)
    centres, r, (ox, oy) = spot_geometry(spot, width, height)
    if ox == 0 and oy == 0:
        return None
    win = mask_win if mask_win is not None else mask_window(centres, r, width, height)
    if win is None:
        return None
    x0, y0, mask = win
    h, w = mask.shape
    dest = img[y0:y0 + h, x0:x0 + w]
    # the source window (edge pixels repeated where it leaves the frame)
    ys = np.clip(np.arange(y0, y0 + h) + oy, 0, height - 1)
    xs = np.clip(np.arange(x0, x0 + w) + ox, 0, width - 1)
    src = img[ys[:, None], xs[None, :]]
    diff = dest.astype(np.float64) - src
    filled = _laplace_fill(diff, mask)
    healed = src + filled
    dest[mask] = healed[mask].astype(np.float32)
    return win
