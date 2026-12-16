"""Training/evaluation DATASET for the NN crop stage (specs/08_nn_crop.md).

Per annotated roll, runs the prefix ONCE under a base preset (vignette + the
global film base — everything UPSTREAM of the crop) and stores, per frame with
a hand-drawn crop:
  - the four edge PROFILES (crop_nn.edge_profiles — exactly what production feeds
    the model) on the vignette-corrected frame, plus `jitter_views` copies with the
    film base perturbed (±JITTER_D per channel: label-consistent augmentation — the
    crop doesn't move when the base estimate is a little off). `mono` datasets
    hold the GREY profiles a mono model reads (edge_profiles(..., mono=True); the
    jitter is then one shift for all channels) and are cached separately
  - the hand-drawn crop (normalized rect + margins as fractions)
  - the base preset's OWN crop of the same frame (`baseline`, what every score is
    compared with): its crop model's (production's roll decision over the roll's
    hand-cropped frames) where the preset names one that applies, else NO crop
    (margins 0 — the analytical crop was removed 2026-12-04; such a roll has no
    crop in production)
  - frame dims (export px) and the canonical size the profile bins index

Cached under tests/nn_cache/crop/ (gitignored; safe to delete — it is rebuilt),
keyed by the base preset's vignette / film_base / crop stage VALUES, the annotation
files, the TIFFs and the feature / dataset versions. Torch-free.

CLI: uv run python auto_negadoctor/tests/crop_nn_dataset.py [--preset NAME]
     [--rolls ...] [--jitter-views N] [--rebuild]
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
import crop_nn                        # noqa: E402
import run_quality_tests as rqt       # noqa: E402

DATASET_VERSION = 3          # 2: `baseline` = the base preset's own crop;
                             # 3: no model -> baseline = no crop (no analytical)
CACHE_DIR = TESTS_DIR / "nn_cache" / "crop"
JITTER_D = 0.03          # film-base perturbation of the jitter views (log10 / channel)
UPSTREAM = ("vignette", "film_base", "crop")   # stages whose values shape the data


def _preset_label(preset):
    p = Path(str(preset))
    return p.parent.name + "-" + p.stem if p.suffix == ".json" else p.name


def _cache_key(roll, preset, jitter_views, mono=False):
    cfg = an._tuning.load(preset)
    h = hashlib.sha256()
    h.update(f"ds{DATASET_VERSION}|feat{crop_nn.FEATURE_VERSION}|j{jitter_views}"
             .encode())
    if mono:
        h.update(b"|mono")
    for s in UPSTREAM:
        h.update(f"{s}:{an._tuning.stage_digest(cfg, s)}".encode())
    for name in sorted({cfg.CROP_NN_MODEL, cfg.CROP_NN_MODEL_BW} - {""}):
        # the baseline crop models' files (a retrained model may keep its name)
        md = crop_nn.resolve_model_dir(name)
        for f in (crop_nn.META_FILE, crop_nn.WEIGHTS_FILE):
            h.update((md / f).read_bytes())
    if cfg.FILM_BASE_NN_MODEL:
        # the NN film base's files (a retrained model may keep its name)
        import film_base_nn
        md = film_base_nn.resolve_model_dir(cfg.FILM_BASE_NN_MODEL)
        for f in (film_base_nn.META_FILE, film_base_nn.WEIGHTS_FILE):
            h.update((md / f).read_bytes())
    exif = roll["dir"] / "exif_params.txt"
    if exif.is_file():
        h.update(exif.read_bytes())
    # a film-scanner roll's frames are decoded with the scanner-banding fix (as
    # production's crop sees them): its version + the scanner files ("" on a
    # camera roll, whose key stays as it was)
    sig = an.banding_signature(roll["images"], roll.get("exif") or {})
    if sig:
        h.update(sig.encode())
    for f in roll["fixtures"]:
        crop = (json.loads(f.read_text()).get("crop_correction") or {}).get("corrected")
        h.update(f"{f.relative_to(roll['dir'])}|{crop}".encode())
    # saved sessions approve untouched frames' auto crops (gt_session.json)
    h.update(rqt.gt_manifest_digest(roll["fixtures"]).encode())
    for p in roll["images"]:
        st = Path(p).stat()
        h.update(f"{Path(p).name}|{st.st_size}|{int(st.st_mtime)}".encode())
    return h.hexdigest()[:16]


def _margins(rect):
    x, y, rw, rh = (float(v) for v in rect)
    return [x, y, 1.0 - x - rw, 1.0 - y - rh]


def build_roll(roll, preset, jitter_views, log=print, mono=False):
    """Run the upstream stages on one roll under `preset` and extract every
    hand-cropped frame's record (grey profiles when `mono`). Returns the dataset
    dict (see module doc)."""
    cfg = an._tuning.load(preset)
    t0 = time.perf_counter()
    gt = rqt._load_gt_crops(roll["fixtures"])
    log(f"[crop-data] roll {roll['id']}: {len(gt)} hand-cropped frame(s); "
        f"running vignette + film base under {_preset_label(preset)}…")
    # decode on demand: the prefix would otherwise keep every frame's float
    # buffers resident (~2.4 GB per roll) until we are done with them
    keep_cache = an._FRAME_CACHE
    an._FRAME_CACHE = False
    try:
        prefix = an.process_roll_prefix(roll["images"], roll["exif"], cfg=cfg)
    finally:
        an._FRAME_CACHE = keep_cache
    bw = bool(prefix.get("bw"))
    if prefix["winner_stem"] is None:
        log(f"[crop-data] roll {roll['id']}: no film base found — skipped")
        return _pack(roll["id"], preset, bw, [])
    items = [fr for fr in prefix["frames"] if not fr.get("error") and fr["stem"] in gt]
    base_model, _note = an.crop_model_for(cfg, bw)   # the baseline's crop model

    def _one(fr):
        stem = fr["stem"]
        # with the scanner-banding fix of a film-scanner roll: the negative
        # production's crop reads (process_roll corrects it after stage A)
        _enc, lin = an.load_frame(fr["path"], fr.get("vignette"), fr.get("banding"))
        dmin = np.asarray(an.dmin_for_frame(prefix["winner_rgb"],
                                            prefix["winner_factor"],
                                            fr["exposure_factor"]), np.float32)
        base_item = base_model.prepare(lin, dmin) if base_model is not None else None
        baseline = (0, 0, 0, 0) if base_model is None else None   # no crop
        rng = np.random.default_rng(int(hashlib.md5(
            f"{roll['id']}/{stem}".encode()).hexdigest()[:8], 16))
        views = []
        for v in range(1 + jitter_views):
            # a mono model sees one grey base: jitter it as a whole
            d = dmin if v == 0 else dmin * 10.0 ** rng.uniform(
                -JITTER_D, JITTER_D, 1 if mono else 3)
            profiles, canon = crop_nn.edge_profiles(lin, d, mono=mono)
            views.append([p.astype(np.float16) for p in profiles])
        h, w = lin.shape[:2]
        return {"stem": stem, "views": views, "canon": list(canon),
                "dims": [int(h), int(w)], "gt_rect": [float(v) for v in gt[stem]],
                "gt_margins": _margins(gt[stem]),
                "baseline": [int(v) for v in baseline] if baseline else None,
                "_base_item": base_item}

    recs = an._map_frames(_one, items, an._proc_workers(len(items)))
    if base_model is not None:
        # the baseline model's crops, decided per roll as production does
        for r, (border, info) in zip(recs, base_model.decide_roll(
                [r["_base_item"] for r in recs])):
            r["baseline"] = ([int(v) for v in border] if border is not None
                             else [0, 0, 0, 0])
    for r in recs:
        r.pop("_base_item", None)
    log(f"[crop-data] roll {roll['id']}: {len(recs)} frame(s) in "
        f"{time.perf_counter() - t0:.1f}s")
    return _pack(roll["id"], preset, bw, recs)


def _pack(roll_id, preset, bw, recs):
    return {"roll": roll_id, "preset": _preset_label(preset), "bw": bw,
            "frames": recs}


def _save(ds, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays, meta_frames = {}, []
    for i, fr in enumerate(ds["frames"]):
        for v, view in enumerate(fr["views"]):
            for e, p in enumerate(view):
                arrays[f"f{i}_v{v}_e{e}"] = p
        meta_frames.append({k: fr[k] for k in fr if k != "views"}
                           | {"n_views": len(fr["views"])})
    meta = {"roll": ds["roll"], "preset": ds["preset"], "bw": ds["bw"],
            "frames": meta_frames}
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, meta=np.array(json.dumps(meta)), **arrays)
    tmp.replace(path)


def _load(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        frames = []
        for i, fr in enumerate(meta["frames"]):
            fr = dict(fr)
            fr["views"] = [[z[f"f{i}_v{v}_e{e}"] for e in range(4)]
                           for v in range(fr.pop("n_views"))]
            frames.append(fr)
    return {"roll": meta["roll"], "preset": meta["preset"], "bw": meta["bw"],
            "frames": frames}


def load_roll(roll, preset, jitter_views=2, log=print, rebuild=False, mono=False):
    """The roll's dataset under `preset` (grey profiles when `mono`) — from the
    cache when its key matches, else built (and cached)."""
    key = _cache_key(roll, preset, jitter_views, mono)
    # a distinct label: the stale-cache sweep below must not take the other one
    label = _preset_label(preset) + ("-mono" if mono else "")
    path = CACHE_DIR / f"{roll['id']}__{label}__{key}.npz"
    if path.is_file() and not rebuild:
        log(f"[crop-data] roll {roll['id']}: cached ({path.name})")
        return _load(path)
    ds = build_roll(roll, preset, jitter_views, log, mono)
    for old in CACHE_DIR.glob(f"{roll['id']}__{label}__*.npz"):
        if old != path:
            old.unlink()       # stale cache of this roll+preset (rebuildable)
    _save(ds, path)
    return ds


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preset", default=None, help="base preset name/path")
    ap.add_argument("--rolls", nargs="+")
    ap.add_argument("--jitter-views", type=int, default=2)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--mono", action="store_true", help="grey (mono-model) profiles")
    args = ap.parse_args()
    rolls = rqt.discover_rolls(gt="crop")
    if args.rolls:
        rolls = [r for r in rolls if r["id"] in set(args.rolls)]
    if not rolls:
        print("SKIP: no rolls with local TIFFs (see fixtures/rolls/README.md)")
        return 0
    preset = args.preset or an.DEFAULT_PRESET
    for r in rolls:
        ds = load_roll(r, preset, args.jitter_views, rebuild=args.rebuild,
                       mono=args.mono)
        print(f"  {ds['roll']}: {len(ds['frames'])} frames, bw={ds['bw']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
