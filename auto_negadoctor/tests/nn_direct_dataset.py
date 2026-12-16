"""Training/evaluation DATASET for the DIRECT NN inversion
(specs/09_nn_inversion_direct.md).

Per annotated roll, runs the pipeline ONCE under a base preset up to the
inversion (process_roll(inversion=False): vignette, film base, crop, each
frame's Dmin — B&W: + its neutralizing wb and the roll's film stock) and stores,
per GT frame:
  - the model INPUTS (nn_direct.frame_inputs: features + tone/wb anchors) for the
    content crop + a few jittered SUB-crops (training-time view augmentation),
    with the roll context computed over every analysed frame of the roll
  - the frame's Dmin (film base stage) — the model's params use it unchanged
  - the negative's pixels inside the SCORING region (the user's hand-drawn crop)
    at exactly the picture metric's stride + the clip-check rows — the picture
    metric's pixels
  - the BASELINE params = the base preset's own inversion: its direct model, run
    exactly as production runs it (on a B&W roll its B&W prior — or, when the
    model has none, its colour prior in B&W mode: what it would print without a
    B&W look). None when the preset names no model (the analytical inversion was
    removed 2026-12-05) — the trainer then has no baseline to compare with.
  - the GT params (stored GT-folder base + annotations)
  - B&W: each frame's neutralizing wb + the film stock (`bw_wb`, `film_stock`) —
    what the model's B&W mode reads

BLACK & WHITE rolls (`bw` in the pack) are kept too: their GT params are
neutralized per frame like production's (an.bw_neutral_params — the stored GT
base can carry the old roll-wide tint), and each frame also stores the anchors /
pixel sample under the GT's OWN Dmin (`gt_anchors` / `gt_samples`), from which the
trainer fits the B&W prior (nn_direct.fit_bw_prior) exactly: the user's print
levels at the frame's own thin / dense ends, whatever Dmin production lands on.

Cached under tests/nn_cache/direct/ (gitignored; rebuilt automatically), keyed by
the base preset's resolved values, the crop model it may use, the annotation
files, the TIFFs and the feature / dataset versions.

CLI: uv run python auto_negadoctor/tests/nn_direct_dataset.py --preset NAME [--rolls ...]
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR.parent.parent))   # repo root -> common
sys.path.insert(0, str(TESTS_DIR.parent))
sys.path.insert(0, str(TESTS_DIR))

import auto_negadoctor as an          # noqa: E402
import nega_model as nm               # noqa: E402
import nn_direct as nd                # noqa: E402
import run_quality_tests as rqt       # noqa: E402

DATASET_VERSION = 7          # 2: + the per-view pixel samples (tone "quantile")
                             # 3: + B&W rolls (neutralized GT, gt_anchors/samples)
                             # 4: baseline = the base preset's own inversion
                             # 5: no analytical inversion: baseline = the base
                             #    model (None without one); + bw_wb / film_stock
                             # 6: GT = the frame's `shown` record where saved
                             #    (B&W: not re-neutralized)
                             # 7: feats + the optional spatial inputs (the last
                             #    nd.N_SPATIAL columns; the trainer drops them
                             #    unless its `spatial` knob is on)
CACHE_DIR = TESTS_DIR / "nn_cache" / "direct"
N_JITTER_VIEWS = 6          # stored; the trainer uses the first 1 + jitter_views
JITTER_MAX_FRAC = 0.08
CLIP_STRIDE_FRAC = an.PRINT_TUNE_SUBSAMPLE_FRAC   # == run_calibration._clip_frac
PARAM_KEYS = ("film_stock", "Dmin", "wb_high", "wb_low", "D_max", "offset", "black",
              "gamma", "soft_clip", "exposure")


def _label(preset):
    return Path(str(preset)).stem if preset else an.DEFAULT_PRESET


def _base_cfg(preset):
    """The preset's values: the baseline the direct model must beat is that
    preset's OWN inversion (its direct model)."""
    return an._tuning.load(preset)


def _cache_key(roll, preset):
    h = hashlib.sha256()
    h.update(f"ds{DATASET_VERSION}|feat{nd.FEATURE_VERSION}|v{N_JITTER_VIEWS}"
             f"|j{JITTER_MAX_FRAC}".encode())
    cfg = _base_cfg(preset)
    h.update(json.dumps(an._tuning.to_mapping(cfg), sort_keys=True).encode())
    for _crop in sorted({cfg.CROP_NN_MODEL, cfg.CROP_NN_MODEL_BW} - {""}):
        import crop_nn
        md = crop_nn.resolve_model_dir(_crop)
        for f in (crop_nn.META_FILE, crop_nn.WEIGHTS_FILE):
            h.update((md / f).read_bytes())
    if cfg.INVERSION_NN_MODEL:
        # the baseline model's files (a retrained model may keep its name)
        md = nd.resolve_model_dir(cfg.INVERSION_NN_MODEL)
        for f in (nd.META_FILE, nd.WEIGHTS_FILE):
            h.update((md / f).read_bytes())
    if cfg.FILM_BASE_NN_MODEL:
        import film_base_nn
        md = film_base_nn.resolve_model_dir(cfg.FILM_BASE_NN_MODEL)
        for f in (film_base_nn.META_FILE, film_base_nn.WEIGHTS_FILE):
            h.update((md / f).read_bytes())
    for f in roll["fixtures"]:
        h.update(str(f.relative_to(roll["dir"])).encode())
        h.update(f.read_bytes())
        dbg = f.parent / f.name.replace("_annotations.json", "_debug_nega.json")
        if dbg.is_file():
            h.update(dbg.read_bytes())
    # saved sessions approve untouched frames' auto look (gt_session.json)
    h.update(rqt.gt_manifest_digest(roll["fixtures"]).encode())
    for p in roll["images"]:
        st = Path(p).stat()
        h.update(f"{Path(p).name}|{st.st_size}|{int(st.st_mtime)}".encode())
    # a film-scanner roll's frames carry the scanner-banding fix (process_roll's,
    # as production's inversion sees them): its version + the scanner files (""
    # on a camera roll, whose key stays as it was)
    sig = an.banding_signature(roll["images"], roll.get("exif") or {})
    if sig:
        h.update(sig.encode())
    return h.hexdigest()[:16]


def stored_bw(roll):
    """Whether a ground-truth roll is black & white, as its stored sessions say
    (no analysis needed)."""
    for f in roll["fixtures"]:
        dbg = f.parent / f.name.replace("_annotations.json", "_debug_nega.json")
        if dbg.is_file():
            return bool(json.loads(dbg.read_text(encoding="utf-8")).get("bw"))
    return False


def jitter_border(border, shape, rng, max_frac=JITTER_MAX_FRAC):
    """A random SUB-crop of the content border (each edge pulled in by up to
    max_frac of its dimension)."""
    h, w = shape[:2]
    l, t, r, b = border
    dl, dr = (rng.uniform(0, max_frac, 2) * w).astype(int)
    dt, db = (rng.uniform(0, max_frac, 2) * h).astype(int)
    return (l + dl, t + dt, r + dr, b + db)


def _rows(lin, border, frac):
    l, t, r, b = border
    h, w = lin.shape[:2]
    s = max(1, int(round(w * frac)))
    return np.ascontiguousarray(lin[t:h - b:s, l:w - r:s].reshape(-1, 3),
                                dtype=np.float32)


def build_roll(roll, preset, log=print):
    cfg = _base_cfg(preset)
    t0 = time.perf_counter()
    log(f"[nn-direct-data] roll {roll['id']}: analysing {len(roll['images'])} "
        f"frame(s) under preset {_label(preset)}…")
    prefix = an.process_roll_prefix(roll["images"], roll["exif"], cfg=cfg)
    frames, roll_meta = an.process_roll(roll["images"], roll["exif"], cfg=cfg,
                                        prep=prefix, inversion=False)
    loaded = {fr["stem"]: fr.get("_loaded") for fr in prefix["frames"]}
    ok = [fr for fr in frames if not fr.get("error") and fr.get("border")]
    bw = bool((roll_meta or {}).get("bw"))
    # the baseline: the base preset's own direct model (B&W without a B&W prior:
    # its colour prior in B&W mode); none when the preset names no model
    base_model = (nd.get_model(cfg.INVERSION_NN_MODEL) if cfg.INVERSION_NN_MODEL
                  else None)

    def _lin(fr):
        # with the scanner-banding fix of a film-scanner roll (the prefix's
        # cached decodes are already corrected): the negative production's
        # inversion sees
        got = loaded.get(fr["stem"])
        return got[1] if got is not None else an.load_frame(
            fr["path"], fr.get("vignette"), fr.get("banding"))[1]

    summaries = an._map_frames(lambda fr: nd.density_summary(_lin(fr), fr["border"],
                                                             fr["dmin"]),
                               ok, an._proc_workers(len(ok)))
    ctx = nd.roll_context(summaries)
    wf = (roll_meta or {}).get("winner_factor") or 0.0

    gt = rqt._load_ground_truth(roll["fixtures"])
    gt_base = rqt._load_gt_base(roll["fixtures"])
    gt_crops = rqt._load_gt_crops(roll["fixtures"])
    items = [fr for fr in ok if fr["stem"] in gt]
    # a look seen under another vignette than the one these pixels are corrected
    # with renders differently here (the record holds params, not pixels): say so
    seen_vig = rqt.gt_shown_vignettes(roll["fixtures"])
    off_vig = sorted(fr["stem"] for fr in items if fr["stem"] in seen_vig
                     and not rqt.same_vignette(seen_vig[fr["stem"]], fr.get("vignette")))
    if off_vig:
        log(f"[nn-direct-data] roll {roll['id']}: WARNING {len(off_vig)} frame(s) "
            f"were approved under another vignette correction than this preset's "
            f"({', '.join(off_vig[:4])}{' …' if len(off_vig) > 4 else ''}); their "
            f"GT picture is rendered on this preset's pixels")
    # likewise a look approved under an older scanner-banding fix than today's
    # (the pixels here carry today's): re-save the session with today's fix
    item_stems = {fr["stem"] for fr in items if fr.get("banding")}
    off_band = sorted(s for s, b in rqt.gt_shown_banding(roll["fixtures"]).items()
                      if s in item_stems
                      and b["version"] != an._banding_pattern.VERSION)
    if off_band:
        log(f"[nn-direct-data] roll {roll['id']}: WARNING {len(off_band)} frame(s) "
            f"were approved under an older scanner-banding fix than today's "
            f"({', '.join(off_band[:4])}{' …' if len(off_band) > 4 else ''}); their "
            f"GT picture is rendered on today's corrected pixels. Open the session "
            f"in the debug UI: Ground truth -> Update scanner banding fix, then "
            f"Save as new")

    def _one(fr):
        stem = fr["stem"]
        lin = _lin(fr)
        rng = np.random.default_rng(int(hashlib.md5(stem.encode()).hexdigest()[:8], 16))
        border = tuple(int(v) for v in fr["border"])
        ef = fr.get("exposure_factor") or 0.0
        ratio = (ef / wf) if (wf > 0 and ef > 0) else 1.0
        views = [border] + [jitter_border(border, lin.shape, rng)
                            for _i in range(N_JITTER_VIEWS)]
        bw_wb = ([list(fr["wb_low"][:3]), list(fr["wb_high"][:3])] if bw else None)
        base_p = None
        if base_model is not None:      # = production's call (process_roll B2)
            base_p, _info = base_model.predict_frame(
                lin, border, fr["dmin"], ctx, ratio, bw=bw,
                film_stock=fr.get("film_stock", 1),
                bw_wb=(fr["wb_low"], fr["wb_high"]) if bw else None)
        fa = [nd.frame_inputs(lin, v, fr["dmin"], ctx, ratio, spatial=True)
              for v in views]
        sb = rqt.score_border(fr, gt_crops.get(stem), lin.shape)
        gb = gt_base.get(stem)
        if gb is None and base_p is None:
            return None         # no stored GT settings and nothing to stand in
        # the GT picture: the stored GT-folder settings + the annotations (the
        # live baseline stands in only for a frame without stored settings)
        gt_p = dict(rqt.gt_params_for_frame(dict(fr, params=base_p), gt[stem], gb))
        bw_gt = {}
        if bw:
            # neutral GT picture (the stored base may print the scan tint) — not
            # for a frame with a `shown` record: that IS the picture approved,
            # neutralization included — and the inputs under the GT's own Dmin
            # for the exact B&W prior fit
            if not gt[stem].get("shown"):
                gt_p = an.bw_neutral_params(gt_p, lin, sb)[0]
            _f, ga, gs = nd.frame_inputs(lin, border, nm.effective_dmin(gt_p), ctx, ratio)
            bw_gt = {"gt_anchors": ga, "gt_samples": gs.astype(np.float32)}
        return {
            "stem": stem,
            "feats": np.stack([f for f, _a, _s in fa]),
            "anchors": np.stack([a for _f, a, _s in fa]),
            "samples": np.stack([s for _f, _a, s in fa]).astype(np.float32),
            "dmin": [float(v) for v in fr["dmin"][:3]],
            "eval_rows": _rows(lin, sb, rqt.HIST_SUBSAMPLE_FRAC),
            "clip_rows": _rows(lin, sb, CLIP_STRIDE_FRAC),
            "base": ({k: base_p[k] for k in PARAM_KEYS} if base_p is not None
                     else None),
            "gt": gt_p,
            "bw_wb": bw_wb, "film_stock": int(fr.get("film_stock", 1)),
            "border": list(border), "score_border": list(sb),
            **bw_gt,
        }

    recs = [r for r in an._map_frames(_one, items, an._proc_workers(len(items)))
            if r is not None]
    del prefix, loaded, frames
    log(f"[nn-direct-data] roll {roll['id']}: {len(recs)} GT frame(s) in "
        f"{time.perf_counter() - t0:.1f}s" + (" (black & white)" if bw else ""))
    return _pack(roll["id"], preset, recs, bw)


def _pack(roll_id, preset, recs, bw=False):
    def offs(key):
        o = [0]
        for r in recs:
            o.append(o[-1] + len(r[key]))
        return np.array(o, np.int64)

    nv = 1 + N_JITTER_VIEWS
    return {
        "roll": roll_id, "preset": _label(preset),
        "stems": [r["stem"] for r in recs],
        "feats": (np.stack([r["feats"] for r in recs]) if recs
                  else np.zeros((0, nv, nd.N_FEATURES + nd.N_SPATIAL))),
        "anchors": (np.stack([r["anchors"] for r in recs]) if recs
                    else np.zeros((0, nv, 4, 3))),
        "samples": (np.stack([r["samples"] for r in recs]) if recs
                    else np.zeros((0, nv, nd.N_SAMPLES, 3), np.float32)),
        "dmin": (np.array([r["dmin"] for r in recs]) if recs else np.zeros((0, 3))),
        "eval_rows": (np.concatenate([r["eval_rows"] for r in recs]) if recs
                      else np.zeros((0, 3), np.float32)),
        "eval_off": offs("eval_rows"),
        "clip_rows": (np.concatenate([r["clip_rows"] for r in recs]) if recs
                      else np.zeros((0, 3), np.float32)),
        "clip_off": offs("clip_rows"),
        "base": [r["base"] for r in recs], "gt": [r["gt"] for r in recs],
        "bw_wb": [r.get("bw_wb") for r in recs],
        "film_stock": [int(r.get("film_stock", 1)) for r in recs],
        "border": [r["border"] for r in recs],
        "score_border": [r["score_border"] for r in recs],
        "bw": bool(bw),
        "gt_anchors": (np.stack([r["gt_anchors"] for r in recs]) if bw and recs
                       else np.zeros((0, 4, 3))),
        "gt_samples": (np.stack([r["gt_samples"] for r in recs]) if bw and recs
                       else np.zeros((0, nd.N_SAMPLES, 3), np.float32)),
    }


_JSON_KEYS = ("stems", "base", "gt", "border", "score_border", "bw", "bw_wb",
              "film_stock")
_ARRAY_KEYS = ("feats", "anchors", "samples", "dmin", "eval_rows", "eval_off",
               "clip_rows", "clip_off", "gt_anchors", "gt_samples")


def _save(ds, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {k: ds[k] for k in _JSON_KEYS}
    meta.update(roll=ds["roll"], preset=ds["preset"])
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, meta=np.array(json.dumps(meta)), **{k: ds[k] for k in _ARRAY_KEYS})
    tmp.replace(path)


def _load(path):
    z = np.load(path, allow_pickle=False)
    ds = json.loads(str(z["meta"]))
    for k in _ARRAY_KEYS:
        ds[k] = z[k]
    return ds


def load_roll(roll, preset, log=print, rebuild=False):
    """The roll's dataset under `preset` — cached when its key matches, else built."""
    key = _cache_key(roll, preset)
    path = CACHE_DIR / f"{roll['id']}__{_label(preset)}__{key}.npz"
    if path.is_file() and not rebuild:
        log(f"[nn-direct-data] roll {roll['id']}: cached ({path.name})")
        return _load(path)
    ds = build_roll(roll, preset, log)
    for old in CACHE_DIR.glob(f"{roll['id']}__{_label(preset)}__*.npz"):
        if old != path:
            old.unlink()
    _save(ds, path)
    return ds


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preset", default=None)
    ap.add_argument("--rolls", nargs="+")
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    rolls = rqt.discover_rolls(gt="look")
    if args.rolls:
        rolls = [r for r in rolls if r["id"] in set(args.rolls)]
    if not rolls:
        print("SKIP: no rolls with local TIFFs (see fixtures/rolls/README.md)")
        return 0
    for r in rolls:
        ds = load_roll(r, args.preset or an.DEFAULT_PRESET, rebuild=args.rebuild)
        print(f"  {ds['roll']}: {len(ds['stems'])} frames, feats {ds['feats'].shape}, "
              f"eval rows {len(ds['eval_rows'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
