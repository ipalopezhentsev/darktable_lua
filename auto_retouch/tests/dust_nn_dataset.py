"""The NN dust trainer's dataset (specs/07_nn_dust_spec.md): every stage-1
candidate of every ground-truth frame, its features and its label.

Features come from EXACTLY production's path — detect_dust.detect_dust_spots
with the base preset runs stage 1 + the cascade (+ the RF post-filter's verdict)
and hands the stacked features (dust_nn.stacked_features: own features + the
cascade's verdict) to a probe instead of a model — so a model sees in training
what it sees in darktable. They are cached per frame in
tests/nn_cache/dust/<roll>/ (keyed by detector_key: the export, every value of
the base preset, detect_dust.py's + dust_nn.py's source, the RF model, the
dataset version); a change to any rebuilds that frame. Each candidate also
carries its heal COST (heal_costs), which prices it for the threshold fit.

Labels are made at LOAD time from the roll's ground truth (the brushes the
screen showed when the session was saved — retouch_gt.gt_frames), so a new GT
session never needs a feature rebuild:
   1  the candidate's centre lies inside an approved DOT brush (dust),
  -1  ... under an approved THREAD brush (the stroke stage heals it; the dot
      model is neither rewarded nor punished for it — left out of training),
   0  everything else (grain, detail, highlights: must stay).
"""

import contextlib
import hashlib
import io
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR.parent.parent))   # repo root -> common
sys.path.insert(0, str(TESTS_DIR.parent))          # auto_retouch
sys.path.insert(0, str(TESTS_DIR))

import detect_dust as dd     # noqa: E402
import dust_nn               # noqa: E402
import retouch_gt            # noqa: E402

import tuning                # noqa: E402

DATASET_VERSION = 3
CACHE_DIR = TESTS_DIR / "nn_cache" / "dust"
COST_RING_POINTS = 8
RF_FILE = Path(dd.__file__).with_name("dust_ml_model.pkl")


def detector_key(frame, cfg, *extra):
    """Cache key of something derived from detecting one frame: its export,
    every value of the preset, detect_dust.py's source, the RF post-filter's
    model, + `extra` (bytes)."""
    p = Path(frame["image"])
    st = p.stat()
    rf_sig = (RF_FILE.stat().st_size, RF_FILE.stat().st_mtime_ns) if RF_FILE.is_file() else None
    blob = json.dumps({"cfg": tuning.to_mapping(cfg), "image": p.name,
                       "bytes": st.st_size, "mtime": st.st_mtime_ns, "rf": rf_sig},
                      sort_keys=True, default=str).encode()
    h = hashlib.sha1(blob + Path(dd.__file__).read_bytes())
    for e in extra:
        h.update(e)
    return h.hexdigest()[:16]


def heal_costs(gray, stats, ids, min_dim, enc_radius_scale):
    """Per candidate: what healing it changes in the picture score's terms
    (gray levels of structure past the score's tolerance) — the structure peak
    over the candidate less the structure just outside its brush. A missed
    speck costs the score about this much, so does a healed detail; grain and
    flat sky cost ~0 either way (retouch_gt.score_frame). The threshold fit
    weighs each candidate by it instead of counting them all alike."""
    n = len(ids)
    if n == 0:
        return np.zeros(0, np.float32)
    S = retouch_gt.structure_map(gray)
    h, w = S.shape
    _fine, _coarse, energy = retouch_gt.structure_scales(min_dim)
    pad = int(np.ceil(2 * energy))
    st = stats[ids]
    x, y = st[:, cv2.CC_STAT_LEFT], st[:, cv2.CC_STAT_TOP]
    bw, bh = st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]
    peak = np.empty(n, np.float32)
    for i in range(n):
        peak[i] = S[max(0, y[i] - pad):min(h, y[i] + bh[i] + pad),
                    max(0, x[i] - pad):min(w, x[i] + bw[i] + pad)].max()
    cx, cy = x + 0.5 * bw, y + 0.5 * bh
    brush = np.maximum(dd.MIN_BRUSH_FRAC * min_dim,
                       0.5 * np.maximum(bw, bh) * enc_radius_scale)
    rad = (brush + 2 * energy)[:, None]
    ang = np.arange(COST_RING_POINTS) * (2 * np.pi / COST_RING_POINTS)
    sx = np.clip((cx[:, None] + rad * np.cos(ang)).astype(np.int64), 0, w - 1)
    sy = np.clip((cy[:, None] + rad * np.sin(ang)).astype(np.int64), 0, h - 1)
    ring = np.median(S[sy, sx], axis=1)
    return np.maximum(0.0, peak - ring - retouch_gt.TOLERANCE_LEVEL).astype(np.float32)


def frame_key(frame, cfg):
    """Cache key of one frame's features."""
    return detector_key(frame, cfg, Path(dust_nn.__file__).read_bytes(),
                        f"dataset {DATASET_VERSION}".encode())


def compute_features(image_path, cfg):
    """{X, cx, cy, area, cost, w, h} of one export, computed like production
    (detect_dust_spots with the RF post-filter, stopped by a probe where the
    model would decide)."""
    got = {}

    def probe(s1, ids, X, meas):
        got.update(s1=s1, ids=ids, X=X, meas=meas)

    _sp, _rej, err, _ls = dd.detect_dust_spots(str(image_path), cfg=cfg,
                                               rf=dd.load_ml_model(), stack_probe=probe)
    if err or not got:
        raise OSError(f"{image_path}: {err or 'no features'}")
    s1, ids, X, meas = got["s1"], got["ids"], got["X"], got["meas"]
    h, w = s1.gray.shape[:2]
    n = len(ids)
    cost = heal_costs(retouch_gt.load_gray(image_path), s1.stats, ids, s1.min_dim,
                      cfg.ENC_RADIUS_SCALE)
    return {"X": X, "cx": np.asarray(meas.get("cx", np.zeros(n)), np.float64),
            "cy": np.asarray(meas.get("cy", np.zeros(n)), np.float64),
            "area": np.asarray(meas.get("area", np.zeros(n)), np.float64),
            "cost": cost, "w": int(w), "h": int(h)}


def frame_features(roll_id, frame, cfg, log=print):
    """The frame's candidate features, from the cache when it is current."""
    d = CACHE_DIR / roll_id
    key = frame_key(frame, cfg)
    path = d / f"{frame['stem']}__{key}.npz"
    if path.is_file():
        try:
            with np.load(path) as z:
                return {k: (z[k] if z[k].ndim else z[k].item()) for k in z.files}
        except (OSError, ValueError, KeyError):
            pass
    feat = compute_features(frame["image"], cfg)
    d.mkdir(parents=True, exist_ok=True)
    for old in d.glob(f"{frame['stem']}__*.npz"):      # an outdated cache entry
        old.unlink(missing_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **feat)
    os.replace(tmp, path)
    return feat


def gt_spots_at(frame, w, h):
    """The frame's ground-truth brushes in pixels of a (w, h) export."""
    gt = frame["spots"]
    if (w, h) != tuple(frame["size"]):
        gt = retouch_gt.spots_from_record(retouch_gt.shown_record(gt, *frame["size"]), w, h)
    return gt


def labels_for(feat, gt_spots):
    """1 / 0 / -1 per candidate (see the module doc)."""
    n = len(feat["cx"])
    y = np.zeros(n, np.int8)
    if n == 0:
        return y
    c = np.column_stack([feat["cx"], feat["cy"]])
    for s in gt_spots:
        if s.get("kind") != "stroke" or not s.get("path"):
            continue
        pts = np.asarray(s["path"], np.float64)
        r = float(s["brush_radius_px"])
        if len(pts) == 1:
            pts = np.vstack([pts, pts])
        for a, b in zip(pts[:-1], pts[1:]):
            ab = b - a
            t = np.clip(((c - a) @ ab) / max(float(ab @ ab), 1e-9), 0.0, 1.0)
            dist = np.hypot(*(c - (a + t[:, None] * ab)).T)
            y[(dist <= r) & (y == 0)] = -1
    for s in gt_spots:
        if s.get("kind") == "stroke":
            continue
        dist = np.hypot(c[:, 0] - s["cx"], c[:, 1] - s["cy"])
        y[dist <= float(s["brush_radius_px"])] = 1
    return y


def _workers(n):
    w = int(os.environ.get("RETOUCH_CALIB_WORKERS", "3"))
    return max(1, min(w, n))


def load_roll(roll, cfg, log=print):
    """[{roll, stem, frame, X, y, cost, cx, cy, w, h}] for every frame of a
    run_calibration.discover_rolls roll."""
    frames = roll["frames"]

    def one(fr):
        feat = frame_features(roll["id"], fr, cfg, log)
        gt = gt_spots_at(fr, feat["w"], feat["h"])
        return {"roll": roll["id"], "stem": fr["stem"], "frame": fr,
                "X": np.asarray(feat["X"], np.float32), "y": labels_for(feat, gt),
                "cost": np.asarray(feat["cost"], np.float32),
                "cx": feat["cx"], "cy": feat["cy"], "w": feat["w"], "h": feat["h"]}

    with contextlib.redirect_stdout(io.StringIO()):     # the detector's prints
        with ThreadPoolExecutor(max_workers=_workers(len(frames)),
                                thread_name_prefix="dust-nn-feat") as ex:
            out = list(ex.map(one, frames))
    pos = sum(int((d["y"] == 1).sum()) for d in out)
    cand = sum(len(d["y"]) for d in out)
    log(f"[dust-nn] {roll['id']}: {len(out)} frames, {cand} candidates, {pos} on "
        "an approved dust brush")
    return out
