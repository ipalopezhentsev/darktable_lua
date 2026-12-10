"""NN dust dots — the torch-FREE runtime (specs/07_nn_dust_spec.md).

A trained model decides which stage-1 candidates are dust DOTS. It is STACKED
on the rule cascade (detect_dust.detect_dust_spots): the cascade still runs,
and for every candidate the model sees the cascade's VERDICT (kept, dropped by
the RF post-filter or the isolation pass, turned into a thread, or the gate
that rejected it — CASCADE_REASONS) next to its own features. With the
cascade's own output as ground truth it reproduces the cascade; corrected
ground truth (false positives marked, missed dust added) teaches it where the
cascade is wrong. (A stand-alone model — own features only — lost 33x to the
cascade held out on the June roll, whose labels ARE the cascade's output: the
spec's Evidence.) Stage 1 is unchanged, and so is everything around the dots:
threads / scratches, the dot → thread conversion (the model decides after it,
where the RF post-filter sits), the brush radius and the healing source.

CANDIDATES = every component whose area lies within [CAND_MIN_AREA_FRAC,
CAND_MAX_AREA_FRAC] × min_dim² (a little wider than the cascade's size gate, so
a speck that misses it by a rounding hair can still be judged), plus every
component that passed the cascade's gates.

OWN FEATURES (OWN_FEATURES, all resolution-free: sizes as fractions of the
frame's short side, levels as ratios to the noise / threshold / bright
reference) come from WHOLE-FRAME maps read at or around each candidate — the
cascade's medians over rings and circles cost too much for ~10 000 candidates:
  * the component: area, extent, aspect, fill, peak contrast, its shape;
  * brightness: the spot and its background vs the frame's bright reference;
  * grain: the std of the background-subtracted frame AROUND the spot with
    every above-threshold pixel left out, at three scales (ring, wider
    surroundings, context), and the spot's contrast against each;
  * the background's gradient (edge halos), its saturation excess (colour),
    the darkest surroundings at two scales (bright spots embedded in a dark
    frame are reflections, not dust);
  * how many candidates crowd around it (foliage / crowds are dense);
  * its distance to the frame edge.
The RF post-filter's p is NOT a feature (its inputs are pixel sizes): only its
verdict, which production applies anyway.

MODEL (model.json `arch`): gradient-boosted decision trees ("gbm", the
default: trained by scikit-learn, EXPORTED to plain node arrays — feature,
threshold, children, leaf value — and walked here in numpy, all trees at once
level by level), or an ensemble of small tanh MLPs on standardized features
("mlp", averaged logits). Either gives a logit → p; a candidate is a dot at p ≥
the model's threshold (fitted by the trainer for the picture score's W_FP :
W_MISS). The cascade's dots it keeps stay as the cascade made them; a dot it
adds inside a kept brush is skipped. Inference is numpy only: no sklearn /
torch / pickle at run time. Models live in presets/dust_nn/<name>/
(model.json + weights.npz); a preset selects one with DOT_NN_MODEL (tuning.py;
"" = the cascade alone). Trainer: tests/dust_nn_train.py (calibration kind
`dust_nn`).
"""

import json
import math
import threading
from pathlib import Path

import cv2
import numpy as np

from scipy.spatial import cKDTree

# Bump when the candidates or the features change: older models then refuse to
# load (retrain: calibration kind dust_nn).
FEATURE_VERSION = 2
MODEL_KIND = "dust_nn"

PKG_DIR = Path(__file__).resolve().parent
MODEL_DIR = PKG_DIR / "presets" / "dust_nn"
CALIB_DIR = PKG_DIR / "tests" / "calibrations"
META_FILE = "model.json"
WEIGHTS_FILE = "weights.npz"

# ---------------------------------------------------------------------------
# Candidates + features (shared by training and inference)
# ---------------------------------------------------------------------------
CAND_MIN_AREA_FRAC = 3.78e-7     # 0.9 x the cascade's MIN_SPOT_AREA_FRAC (× min_dim²)
CAND_MAX_AREA_FRAC = 1.12e-4     # 2 x the cascade's MAX_SPOT_AREA_FRAC
TEX_SCALES = (0.004, 0.012, 0.04)   # grain window sides (× min_dim)
DARK_SCALES = (0.003, 0.010)        # darkest-surroundings window sides (× min_dim)
DARK_SMOOTH_FRAC = 2.2e-4           # Gaussian sigma (× min_dim) the frame is smoothed
                                    # with before its local minimum (~3x3 px at full res)
DENSITY_RADII = (0.01, 0.04)        # crowding radii (× min_dim)
STRONG_C_THR = 2.0                  # a "strong" neighbour: contrast ≥ this × threshold
EDGE_NEAR = 0.05                    # edge distance saturates here (× min_dim)
NOISE_FLOOR = 0.5                   # gray levels: floor of noise / texture divisors
RING_POINTS = 8      # grain windows per scale, on a ring just outside the candidate
CAND_MAX_EXTENT_FRAC = 2.0 * (CAND_MAX_AREA_FRAC / math.pi) ** 0.5 * 2.0
                     # generous bound on a candidate's bounding-box side (× min_dim)
GRID_PER_PX = 1.0 / 1000.0   # the wider grain windows run on a grid_for(min_dim)-
                             # times smaller copy (4 at a 3 800 px short side, 1 below
                             # 1 500): whole cells, so a region crop starting on a
                             # multiple of it (detect_dust.detect_region) sees the
                             # full frame's own cells
# the widest neighbourhood a candidate's features read (× min_dim): a region
# detect's context margin must reach at least this far
CONTEXT_FRAC = max(EDGE_NEAR, max(DENSITY_RADII),
                   CAND_MAX_EXTENT_FRAC / 2 + max(TEX_SCALES) + 0.002,
                   max(DARK_SCALES) / 2 + 0.002)


def grid_for(min_dim):
    """Cell size (px) of the downsampled grain maps for a frame's short side."""
    return max(1, int(round(float(min_dim) * GRID_PER_PX)))

OWN_FEATURES = (
    "log_area", "log_extent", "aspect", "fill",
    "log_c_thr", "log_c_noise", "peak_shape",
    "spot_bright", "bg_bright", "peak_gray",
    "log_tex_ring", "log_tex_wide", "log_tex_ctx",
    "log_c_tex_ring", "log_c_tex_wide", "log_c_tex_ctx",
    "grad_ratio", "spot_sat", "excess_sat",
    "dark_near", "dark_wide",
    "log_n_near", "log_n_wide", "log_n_strong",
    "edge")
N_OWN = len(OWN_FEATURES)
# the cascade's verdict on a candidate (detect_dust.detect_dust_spots): kept,
# dropped by the RF post-filter / the isolation pass, turned into a thread by the
# stroke stage, or the gate that rejected it — one-hot, after OWN_FEATURES
CASCADE_REASONS = (
    "accepted", "rf", "isolation", "stroke",
    "too_small", "too_large", "shape", "contrast", "large_dim", "dim",
    "dark_bg", "embedded", "edge", "texture", "ratio", "context", "votes",
    "color", "sat_high", "other")
CASCADE_DOTS = ("accepted", "rf", "isolation", "stroke")   # passed every gate
FEATURE_NAMES = OWN_FEATURES + tuple("cascade_" + r for r in CASCADE_REASONS)
N_FEATURES = len(FEATURE_NAMES)


def _odd(n):
    return max(3, int(round(n)) | 1)


def candidate_labels(stats, min_dim):
    """Component ids (1..) whose area is within the candidate size range."""
    area = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
    a2 = float(min_dim) * float(min_dim)
    ok = (area >= CAND_MIN_AREA_FRAC * a2) & (area <= CAND_MAX_AREA_FRAC * a2)
    return np.nonzero(ok)[0].astype(np.int32) + 1


def _sample(m, ix, iy):
    return m[iy, ix].astype(np.float64)


def candidate_features(gray, diff, local_bg, bg_gradient, saturation,
                       labels, stats, centroids, threshold, noise_std, bright_ref,
                       min_dim, ids=None):
    """Own features (N, N_OWN) float32 of the candidates `ids` (component ids;
    default candidate_labels) + a dict of per-candidate measures the spot dicts
    reuse (contrast, spot_sat, excess_sat, textures, area)."""
    h, w = gray.shape[:2]
    md = float(min_dim)
    if ids is None:
        ids = candidate_labels(stats, md)
    ids = np.asarray(ids, np.int32)
    n = len(ids)
    if n == 0:
        return np.zeros((0, N_OWN), np.float32), {}
    noise = max(float(noise_std), NOISE_FLOOR)
    thr = max(float(threshold), NOISE_FLOOR)
    bref = max(float(bright_ref), 1.0)

    area = stats[ids, cv2.CC_STAT_AREA].astype(np.float64)
    bw = stats[ids, cv2.CC_STAT_WIDTH].astype(np.float64)
    bh = stats[ids, cv2.CC_STAT_HEIGHT].astype(np.float64)
    cx = centroids[ids, 0].astype(np.float64)
    cy = centroids[ids, 1].astype(np.float64)
    ix = np.clip(np.rint(cx).astype(np.int64), 0, w - 1)
    iy = np.clip(np.rint(cy).astype(np.int64), 0, h - 1)

    # per-component stats over the above-threshold pixels only (the components
    # are made of them; a few % of the frame)
    fy, fx = np.nonzero(labels)
    lut = np.full(int(labels.max()) + 1, -1, np.int64)
    lut[ids] = np.arange(n)
    ci = lut[labels[fy, fx]]
    sel = ci >= 0
    ci, fy, fx = ci[sel], fy[sel], fx[sel]
    dpx = diff[fy, fx].astype(np.float64)
    gpx = gray[fy, fx].astype(np.float64)
    cnt_px = np.maximum(np.bincount(ci, minlength=n), 1)
    contrast = np.full(n, -np.inf)
    np.maximum.at(contrast, ci, dpx)
    peak_gray = np.zeros(n)
    np.maximum.at(peak_gray, ci, gpx)
    mean_diff = np.bincount(ci, dpx, minlength=n) / cnt_px
    spot_gray = np.bincount(ci, gpx, minlength=n) / cnt_px
    spot_sat = np.bincount(ci, saturation[fy, fx].astype(np.float64), minlength=n) / cnt_px
    contrast = np.maximum(contrast, 1e-3)

    # grain AROUND the spot: the std of diff with every above-threshold pixel
    # left out, pooled over RING_POINTS square windows (side s x min_dim) on a
    # ring just outside the candidate (radius = half its extent + half a
    # window) — so the windows measure the surroundings, not the spot, whatever
    # its size. Box sums; the wider scales on a grid_for(min_dim)-size copy.
    valid = (diff <= threshold).astype(np.float32)
    dv = diff * valid
    d2v = dv * diff
    sv = saturation.astype(np.float32) * valid
    ext = np.maximum(bw, bh)
    ang = np.arange(RING_POINTS) * (2.0 * math.pi / RING_POINTS)
    cos_a, sin_a = np.cos(ang)[None, :], np.sin(ang)[None, :]
    g = grid_for(md)
    small = None
    tex = []
    for j, s in enumerate(TEX_SCALES):
        if j == 0 or g == 1:
            k, maps, cell = _odd(s * md), (valid, dv, d2v, sv), 1
            mh, mw = h, w
        else:
            if small is None:
                # whole g x g cells only (a partial last row / column is left
                # out), so the cells sit at the same pixels in a crop
                sz = (max(1, w // g), max(1, h // g))
                small = tuple(cv2.resize(m[:sz[1] * g or h, :sz[0] * g or w], sz,
                                         interpolation=cv2.INTER_AREA)
                              for m in (valid, dv, d2v))
            k, maps, cell = _odd(s * md / g), small, g
            mh, mw = small[0].shape[:2]
        rad = (0.5 * ext + 0.5 * k * cell)[:, None]
        sx = np.clip(((cx[:, None] + rad * cos_a) / cell).astype(np.int64), 0, mw - 1)
        sy = np.clip(((cy[:, None] + rad * sin_a) / cell).astype(np.int64), 0, mh - 1)
        box = [cv2.boxFilter(m, -1, (k, k), normalize=False, borderType=cv2.BORDER_REFLECT)
               for m in maps]
        cnt = np.maximum(box[0][sy, sx].astype(np.float64).sum(1), 1e-6)
        mu = box[1][sy, sx].astype(np.float64).sum(1) / cnt
        var = box[2][sy, sx].astype(np.float64).sum(1) / cnt - mu * mu
        tex.append(np.sqrt(np.maximum(var, 0.0)))
        if j == 0:                       # surrounding saturation, ring scale
            sur_sat = box[3][sy, sx].astype(np.float64).sum(1) / cnt

    bg = np.maximum(_sample(local_bg, ix, iy), 1.0)
    grad = _sample(bg_gradient, ix, iy)

    # darkest surroundings (a lightly smoothed frame's local minimum)
    sm = cv2.GaussianBlur(gray, (0, 0), DARK_SMOOTH_FRAC * md)
    dark = []
    for s in DARK_SCALES:
        k = _odd(s * md)
        er = cv2.erode(sm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        dark.append(_sample(er, ix, iy) / bg)

    # crowding
    pts = np.column_stack([cx, cy])
    tree = cKDTree(pts)
    dens = [np.asarray(tree.query_ball_point(pts, r * md, return_length=True),
                       np.float64) - 1.0 for r in DENSITY_RADII]
    strong = contrast >= STRONG_C_THR * thr
    if strong.any():
        st = cKDTree(pts[strong])
        n_strong = np.asarray(st.query_ball_point(pts, DENSITY_RADII[1] * md,
                                                  return_length=True), np.float64)
        n_strong -= strong.astype(np.float64)
    else:
        n_strong = np.zeros(n)

    edge = np.minimum.reduce([cx, cy, (w - 1) - cx, (h - 1) - cy]) / md
    a2 = md * md
    X = np.column_stack([
        np.log(area / a2), np.log(np.maximum(bw, bh) / md),
        np.minimum(bw, bh) / np.maximum(bw, bh), area / (bw * bh),
        np.log(contrast / thr), np.log(contrast / noise), mean_diff / contrast,
        spot_gray / bref, bg / bref, peak_gray / 255.0,
        *[np.log(np.maximum(t, NOISE_FLOOR) / noise) for t in tex],
        *[np.log(contrast / np.maximum(t, NOISE_FLOOR)) for t in tex],
        np.clip(grad / contrast, 0.0, 5.0), spot_sat / 255.0, (spot_sat - sur_sat) / 255.0,
        *dark,
        *[np.log1p(np.maximum(d, 0.0)) for d in dens], np.log1p(np.maximum(n_strong, 0.0)),
        np.clip(edge / EDGE_NEAR, 0.0, 1.0),
    ]).astype(np.float32)
    measures = {"contrast": contrast, "spot_sat": spot_sat,
                "excess_sat": spot_sat - sur_sat, "texture": tex[0],
                "context_texture": tex[2], "area": area, "cx": cx, "cy": cy}
    return X, measures


# ---------------------------------------------------------------------------
# The network (numpy forward; the trainer writes the same weights)
# ---------------------------------------------------------------------------

def forward(weights, prefix, n_hidden, x):
    """Logits (N,) of member `prefix` on standardized x (N, F): tanh layers."""
    hdn = x
    for i in range(n_hidden):
        p = f"{prefix}l{i}."
        hdn = np.tanh(hdn @ weights[p + "w"] + weights[p + "b"])
    return hdn @ weights[f"{prefix}head.w"][:, 0] + weights[f"{prefix}head.b"][0]


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


# The boosted trees as flat node arrays (every tree's nodes one after the
# other; `left` / `right` are GLOBAL node indices, `roots` each tree's first
# node). A sample goes left when its feature value <= threshold (a NaN where
# `missing_left` says) — scikit-learn's HistGradientBoosting rule.
GBM_ARRAYS = ("roots", "feature", "threshold", "left", "right", "leaf", "value",
              "missing_left", "baseline")


def gbm_raw(weights, X):
    """Raw scores (N,) = baseline + the sum of every tree's leaf value."""
    X = np.asarray(X, np.float64)
    n = len(X)
    if n == 0:
        return np.zeros(0)
    roots = np.asarray(weights["roots"], np.int64)
    feat = np.asarray(weights["feature"], np.int64)
    thr = np.asarray(weights["threshold"], np.float64)
    left = np.asarray(weights["left"], np.int64)
    right = np.asarray(weights["right"], np.int64)
    leaf = np.asarray(weights["leaf"], bool)
    mleft = np.asarray(weights["missing_left"], bool)
    node = np.broadcast_to(roots, (n, len(roots))).copy()
    while True:                       # level by level, every tree at once
        r, c = np.nonzero(~leaf[node])
        if len(r) == 0:
            break
        nd = node[r, c]
        xv = X[r, feat[nd]]
        go_left = np.where(np.isnan(xv), mleft[nd], xv <= thr[nd])
        node[r, c] = np.where(go_left, left[nd], right[nd])
    value = np.asarray(weights["value"], np.float64)
    return float(np.asarray(weights["baseline"]).ravel()[0]) + value[node].sum(axis=1)


def resolve_model_dir(name_or_path):
    """A model NAME (folder under presets/dust_nn/), a model folder, a
    calibration SESSION folder (its model/ subfolder) or a session's NAME -> the
    folder holding model.json + weights.npz."""
    s = str(name_or_path)
    p = Path(s)
    for cand in (p, p / "model", MODEL_DIR / s, CALIB_DIR / s / "model"):
        if (cand / META_FILE).is_file() and (cand / WEIGHTS_FILE).is_file():
            return cand
    raise FileNotFoundError(
        f"no NN dust model at {s!r} (looked for {META_FILE} + {WEIGHTS_FILE} in it, "
        f"its model/ subfolder, {MODEL_DIR} and the calibration sessions)")


def list_models():
    if not MODEL_DIR.is_dir():
        return []
    return sorted(p.name for p in MODEL_DIR.iterdir()
                  if (p / META_FILE).is_file() and (p / WEIGHTS_FILE).is_file())


ARCHES = ("gbm", "mlp")


class DustModel:
    """A trained dot model: `meta` (model.json: arch, threshold, provenance) +
    `weights` (gbm: the GBM_ARRAYS; mlp: standardizer mu / sd + the members)."""

    def __init__(self, meta, weights, path=None):
        if meta.get("kind") != MODEL_KIND:
            raise ValueError(f"not an NN dust model (kind {meta.get('kind')!r})")
        if int(meta.get("feature_version", -1)) != FEATURE_VERSION:
            raise ValueError(
                f"NN dust model {path or ''} was trained with feature version "
                f"{meta.get('feature_version')}, this code has {FEATURE_VERSION} — "
                "retrain it (calibration kind dust_nn)")
        self.arch = meta.get("arch", "mlp")
        if self.arch not in ARCHES:
            raise ValueError(f"NN dust model {path or ''}: unknown arch {self.arch!r}")
        self.meta = meta
        self.weights = weights
        self.path = Path(path) if path else None
        self.threshold = float(meta.get("threshold", 0.5))
        if self.arch == "mlp":
            self.members = int(meta["members"])
            self.n_hidden = len(meta.get("hidden") or [])
            self.mu = np.asarray(weights["mu"], np.float64)
            self.sd = np.asarray(weights["sd"], np.float64)
        else:
            missing = [k for k in GBM_ARRAYS if k not in weights]
            if missing:
                raise ValueError(f"NN dust model {path or ''}: no {', '.join(missing)}")

    @property
    def name(self):
        return self.path.name if self.path else "(unsaved)"

    @classmethod
    def load(cls, name_or_path):
        d = resolve_model_dir(name_or_path)
        meta = json.loads((d / META_FILE).read_text(encoding="utf-8"))
        with np.load(d / WEIGHTS_FILE) as z:
            weights = {k: z[k] for k in z.files}      # dtypes as saved
        return cls(meta, weights, d)

    def save(self, path):
        """model.json + weights.npz (every array in its own dtype: a tree's
        thresholds stay float64, so a feature sits on the same side of every
        split after a save / load)."""
        d = Path(path)
        d.mkdir(parents=True, exist_ok=True)
        (d / META_FILE).write_text(json.dumps(self.meta, indent=2), encoding="utf-8")
        np.savez(d / WEIGHTS_FILE, **{k: np.asarray(v) for k, v in self.weights.items()})
        self.path = d

    def logits(self, X):
        if len(X) == 0:
            return np.zeros(0)
        if self.arch == "gbm":
            return gbm_raw(self.weights, X)
        x = np.clip((np.asarray(X, np.float64) - self.mu) / self.sd, -8.0, 8.0)
        return np.mean([forward(self.weights, f"m{k}.", self.n_hidden, x)
                        for k in range(self.members)], axis=0)

    def predict(self, X):
        """p(dust) per candidate."""
        return _sigmoid(self.logits(X))


_CACHE = {}
_CACHE_LOCK = threading.Lock()


def get_model(name_or_path):
    """Load a model once per process (keyed by folder + file mtimes, so a
    retrained / re-adopted model is picked up without restarting)."""
    if isinstance(name_or_path, DustModel):
        return name_or_path
    d = resolve_model_dir(name_or_path)
    key = (str(d.resolve()), (d / META_FILE).stat().st_mtime_ns,
           (d / WEIGHTS_FILE).stat().st_mtime_ns)
    with _CACHE_LOCK:
        m = _CACHE.get(key)
        if m is None:
            m = DustModel.load(d)
            _CACHE[key] = m
        return m


# ---------------------------------------------------------------------------
# The decision: candidates (+ the cascade's verdict) -> dot spot dicts
# ---------------------------------------------------------------------------


def _enclosing_radius(labels, stats, lid):
    x, y = stats[lid, cv2.CC_STAT_LEFT], stats[lid, cv2.CC_STAT_TOP]
    bw, bh = stats[lid, cv2.CC_STAT_WIDTH], stats[lid, cv2.CC_STAT_HEIGHT]
    m = (labels[y:y + bh, x:x + bw] == lid).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return math.sqrt(float(stats[lid, cv2.CC_STAT_AREA]) / math.pi)
    pts = np.concatenate(cs)
    return float(cv2.minEnclosingCircle(pts)[1])


def stacked_features(s1, verdict):
    """(candidate ids, features (N, N_FEATURES), measures) of a frame: the
    candidates (candidate_labels, plus every component that passed the
    cascade's gates — a preset may widen its size gate past the candidate
    range) with OWN features + the cascade's verdict one-hot. `s1` =
    detect_dust.stage1's result; `verdict` = {component id: CASCADE_REASONS
    entry} (detect_dust_spots records it)."""
    ids = candidate_labels(s1.stats, s1.min_dim)
    passed = [lid for lid, r in verdict.items() if r in CASCADE_DOTS]
    if passed:
        ids = np.union1d(ids, np.asarray(passed, np.int32)).astype(np.int32)
    X, meas = candidate_features(s1.gray, s1.diff, s1.local_bg, s1.bg_gradient,
                                 s1.saturation, s1.labels, s1.stats, s1.centroids,
                                 s1.threshold, s1.noise_std, s1.bright_ref,
                                 s1.min_dim, ids)
    col = {r: j for j, r in enumerate(CASCADE_REASONS)}
    hot = np.zeros((len(ids), len(CASCADE_REASONS)), np.float32)
    for i, lid in enumerate(ids):
        hot[i, col.get(verdict.get(int(lid)), col["other"])] = 1.0
    return ids, np.hstack([X.reshape(len(ids), N_OWN), hot]), meas


def _new_dot(s1, meas, i, lid, p, brush_floor_px, enc_radius_scale):
    """A spot dict for a candidate the cascade had dropped (its fields as the
    cascade's dots carry them)."""
    enc_r = _enclosing_radius(s1.labels, s1.stats, lid)
    return {
        "kind": "dot", "_label_id": lid,
        "cx": float(meas["cx"][i]), "cy": float(meas["cy"][i]),
        "radius_px": enc_r,
        "brush_radius_px": max(brush_floor_px, enc_r * enc_radius_scale),
        "threshold": float(s1.threshold), "area": int(meas["area"][i]),
        "contrast": float(meas["contrast"][i]),
        "texture": float(meas["texture"][i]),
        "excess_sat": float(meas["excess_sat"][i]),
        "spot_sat": float(meas["spot_sat"][i]),
        "context_texture": float(meas["context_texture"][i]),
        "nn_p": round(float(p), 4),
    }


def decide(model, s1, ids, X, meas, dots, verdict, brush_floor_px, enc_radius_scale,
           min_p=0.0, collect_rejects=False):
    """The model's dots: the cascade's `dots` (after the stroke stage, before
    the RF post-filter; with `_label_id`) it keeps, in their order, then the
    candidates the cascade had dropped that it accepts (a new dot inside a kept
    brush is the same speck: skipped). A candidate the stroke stage turned into
    a thread stays a thread. Returns (dots, rejects): the cascade's dots the
    model dropped, reason "nn" (the cascade's own rejects are listed by
    detect_dust_spots). `min_p` > 0 overrides the model's threshold (the boost
    tool lowers it)."""
    model = get_model(model)
    if len(ids) == 0:
        return [], []
    p = model.predict(X)
    thr_p = float(min_p) if min_p and min_p > 0 else model.threshold
    p_of = {int(lid): float(v) for lid, v in zip(ids, p)}
    kept, rejects = [], []
    for s in dots:
        q = p_of.get(s["_label_id"], 0.0)
        s["nn_p"] = round(q, 4)
        if q >= thr_p:
            kept.append(s)
        elif collect_rejects:
            rejects.append({"cx": float(s["cx"]), "cy": float(s["cy"]),
                            "area": int(s["area"]), "contrast": float(s["contrast"]),
                            "reason": "nn",
                            "detail": f"p={q:.2f}<{thr_p:.2f} (the cascade kept it)"})
    have = {s["_label_id"] for s in dots}
    new = []
    for i in np.nonzero(p >= thr_p)[0]:
        lid = int(ids[i])
        if lid in have or verdict.get(lid) == "stroke":
            continue
        new.append(_new_dot(s1, meas, i, lid, p[i], brush_floor_px, enc_radius_scale))
    new.sort(key=lambda s: -s["brush_radius_px"])
    for s in new:
        if any((s["cx"] - k["cx"]) ** 2 + (s["cy"] - k["cy"]) ** 2 <= k["brush_radius_px"] ** 2
               for k in kept):
            continue
        kept.append(s)
    return kept, rejects
