"""Training/evaluation DATASET for the NN inversion mode (specs/07_nn_inversion.md).

Per annotated roll, runs the analytical pipeline ONCE under a base preset and
stores, per GT frame:
  - input features (nn_model.frame_features) for the auto content crop + a few
    jittered SUB-crops (training-time view augmentation)
  - analytical POSITIVE thumbnails (+ flipped / cropped / exposure-jittered views)
    for the optional image encoder, and the raw-NEGATIVE thumbnail (only for the
    embedding sanity check)
  - the negative's pixels inside the SCORING region (the user's hand-drawn crop,
    run_quality_tests.score_border) at EXACTLY the picture metric's stride
    (HIST_SUBSAMPLE_FRAC) — training samples from these, and evaluation renders
    all of them, so the NN is scored on the same pixels as the `inversion` kind —
    plus the coarser clip-check rows (_clip_frac's stride)
  - the analytical params and the GT params (stored GT-folder base + annotations)

Cached under tests/nn_cache/ (gitignored; safe to delete — it is rebuilt), keyed
by the base preset's CONTENT, the annotation files, the TIFFs and the feature /
dataset versions, so any change re-builds automatically.

CLI (normally driven by nn_train.py / the calibration kind `inversion_nn`):
  uv run python auto_negadoctor/tests/nn_dataset.py --preset NAME [--rolls ...]
      [--embedding-check [--backbone convnext_tiny]]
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
import nega_torch as nt               # noqa: E402
import nn_model                       # noqa: E402
import nn_spec                        # noqa: E402
import run_quality_tests as rqt       # noqa: E402

DATASET_VERSION = 1
CACHE_DIR = TESTS_DIR / "nn_cache"
N_JITTER_VIEWS = 4          # feature views besides the original crop
JITTER_MAX_FRAC = 0.08
# thumbnail views: (flip, sub-crop?, exposure multiplier); view 0 = production
THUMB_VIEWS = ((False, False, 1.0), (True, False, 1.0), (False, True, 1.0),
               (True, True, 1.0), (False, False, 0.85), (False, False, 1.15))
CLIP_STRIDE_FRAC = an.PRINT_TUNE_SUBSAMPLE_FRAC   # == run_calibration._clip_frac


def _preset_label(preset):
    if not preset:
        return an.DEFAULT_PRESET
    p = Path(str(preset))
    # a model's frozen base copy (<model>/base_preset.json) -> "<model>-base", so
    # different models' copies don't share (and evict) one cache label
    if p.name == nn_spec.BASE_SNAPSHOT:
        return f"{p.parent.name}-base"
    return p.stem


def _cache_key(roll, preset):
    h = hashlib.sha256()
    h.update(f"ds{DATASET_VERSION}|feat{nn_model.FEATURE_VERSION}".encode())
    # the preset's RESOLVED values (a staged preset's file only names its stage
    # presets — hashing the file would miss an edit to one of them) + the NN
    # crop model its crop stage may use (weights by content)
    cfg = an._tuning.load(preset)
    h.update(json.dumps(an._tuning.to_mapping(cfg), sort_keys=True).encode())
    if cfg.CROP_NN_MODEL:
        import crop_nn
        md = crop_nn.resolve_model_dir(cfg.CROP_NN_MODEL)
        for f in (crop_nn.META_FILE, crop_nn.WEIGHTS_FILE):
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
    return h.hexdigest()[:16]


def _rows(lin, border, frac):
    l, t, r, b = border
    h, w = lin.shape[:2]
    s = max(1, int(round(w * frac)))
    return np.ascontiguousarray(lin[t:h - b:s, l:w - r:s].reshape(-1, 3),
                                dtype=np.float32)


def build_roll(roll, preset, log=print):
    """Run the analytical pipeline on one roll under `preset` and extract the
    per-GT-frame training/eval record. Returns the dataset dict (see module doc)."""
    cfg = an._tuning.load(preset)
    t0 = time.perf_counter()
    log(f"[nn-data] roll {roll['id']}: analysing {len(roll['images'])} frame(s) "
        f"under preset {_preset_label(preset)}…")
    prefix = an.process_roll_prefix(roll["images"], roll["exif"], cfg=cfg)
    frames, roll_meta = an.process_roll(roll["images"], roll["exif"], cfg=cfg,
                                        prep=prefix)
    loaded = {fr["stem"]: fr.get("_loaded") for fr in prefix["frames"]}
    ok = [fr for fr in frames if not fr.get("error") and "params" in fr
          and loaded.get(fr["stem"]) is not None]
    summaries = [nn_model.density_summary(loaded[fr["stem"]][1], fr["border"],
                                          fr["dmin"]) for fr in ok]
    ctx = nn_model.roll_context(summaries)

    gt = rqt._load_ground_truth(roll["fixtures"])
    gt_base = rqt._load_gt_base(roll["fixtures"])
    gt_crops = rqt._load_gt_crops(roll["fixtures"])
    items = [fr for fr in ok if fr["stem"] in gt]

    def _one(fr):
        stem = fr["stem"]
        lin = loaded[stem][1]
        rng = np.random.default_rng(int(hashlib.md5(stem.encode()).hexdigest()[:8], 16))
        params = fr["params"]
        meta = nn_model.frame_meta(fr, roll_meta)
        border = tuple(fr["border"])
        views = [border] + [nn_model.jitter_border(border, lin.shape, rng,
                                                   JITTER_MAX_FRAC)
                            for _i in range(N_JITTER_VIEWS)]
        feats = np.stack([nn_model.frame_features(lin, v, params, meta, ctx)
                          for v in views])
        thumbs = []
        for flip, sub, mul in THUMB_VIEWS:
            crop = (nn_model.jitter_border(border, lin.shape, rng, 0.12)
                    if sub else None)
            thumbs.append(nn_model.thumbnail(lin, border, params, flip=flip,
                                             crop=crop, exposure_mul=mul))
        sb = rqt.score_border(fr, gt_crops.get(stem), lin.shape)
        return {
            "stem": stem, "feats": feats, "thumbs": np.stack(thumbs),
            "neg_thumb": nn_model.negative_thumbnail(lin, border),
            "eval_rows": _rows(lin, sb, rqt.HIST_SUBSAMPLE_FRAC),
            "clip_rows": _rows(lin, sb, CLIP_STRIDE_FRAC),
            "base": {k: params[k] for k in ("film_stock",) + nt.PARAM_KEYS},
            "gt": {k: v for k, v in rqt.gt_params_for_frame(
                fr, gt[stem], gt_base.get(stem)).items()},
            "border": list(border), "score_border": list(sb),
            "user_crop": stem in gt_crops,
        }

    recs = an._map_frames(_one, items, an._proc_workers(len(items)))
    recs = [r for r in recs if r is not None]
    del prefix, loaded, frames
    log(f"[nn-data] roll {roll['id']}: {len(recs)} GT frame(s) in "
        f"{time.perf_counter() - t0:.1f}s")
    return _pack(roll["id"], preset, recs)


def _pack(roll_id, preset, recs):
    def offs(key):
        o = [0]
        for r in recs:
            o.append(o[-1] + len(r[key]))
        return np.array(o, np.int64)

    return {
        "roll": roll_id, "preset": _preset_label(preset),
        "stems": [r["stem"] for r in recs],
        "feats": np.stack([r["feats"] for r in recs]),
        "thumbs": np.stack([r["thumbs"] for r in recs]),
        "neg_thumbs": np.stack([r["neg_thumb"] for r in recs]),
        "eval_rows": np.concatenate([r["eval_rows"] for r in recs]),
        "eval_off": offs("eval_rows"),
        "clip_rows": np.concatenate([r["clip_rows"] for r in recs]),
        "clip_off": offs("clip_rows"),
        "base": [r["base"] for r in recs], "gt": [r["gt"] for r in recs],
        "border": [r["border"] for r in recs],
        "score_border": [r["score_border"] for r in recs],
        "user_crop": [r["user_crop"] for r in recs],
    }


_JSON_KEYS = ("stems", "base", "gt", "border", "score_border", "user_crop")
_ARRAY_KEYS = ("feats", "thumbs", "neg_thumbs", "eval_rows", "eval_off",
               "clip_rows", "clip_off")


def _save(ds, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {k: ds[k] for k in _JSON_KEYS}
    meta.update(roll=ds["roll"], preset=ds["preset"])
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, meta=np.array(json.dumps(meta)),
             **{k: ds[k] for k in _ARRAY_KEYS})
    tmp.replace(path)


def _load(path):
    z = np.load(path, allow_pickle=False)
    ds = json.loads(str(z["meta"]))
    for k in _ARRAY_KEYS:
        ds[k] = z[k]
    return ds


def load_roll(roll, preset, log=print, rebuild=False):
    """The roll's dataset under `preset` — from the cache when its key matches,
    else built (and cached)."""
    key = _cache_key(roll, preset)
    path = CACHE_DIR / f"{roll['id']}__{_preset_label(preset)}__{key}.npz"
    if path.is_file() and not rebuild:
        log(f"[nn-data] roll {roll['id']}: cached ({path.name})")
        return _load(path)
    ds = build_roll(roll, preset, log)
    # drop stale caches of this roll+preset (other keys) — they are rebuildable
    for old in CACHE_DIR.glob(f"{roll['id']}__{_preset_label(preset)}__*.npz"):
        if old != path:
            old.unlink()
    _save(ds, path)
    return ds


def load_rolls(rolls, preset, log=print, rebuild=False):
    return [load_roll(r, preset, log, rebuild) for r in rolls]


# ---------------------------------------------------------------------------
# Embedding sanity check: does the encoder tell scenes apart on the POSITIVE,
# and does the raw NEGATIVE collapse (the user's 'everything is deep orange')?
# ---------------------------------------------------------------------------

def _participation_ratio(e):
    """Effective dimensionality of a set of embeddings (1 = everything on one
    axis; higher = spread over many directions)."""
    c = np.cov((e - e.mean(0)).T)
    ev = np.clip(np.linalg.eigvalsh(c), 0, None)
    return float(ev.sum() ** 2 / max((ev ** 2).sum(), 1e-30))


def _cos_stats(e):
    u = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
    s = u @ u.T
    iu = np.triu_indices(len(u), 1)
    return float(s[iu].mean()), u


def embedding_check(datasets, backbone="convnext_tiny", out_png=None, device=None):
    import torch
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    bb = nn_model.Backbone(backbone, dev)
    pos = np.concatenate([ds["thumbs"][:, 0] for ds in datasets])
    neg = np.concatenate([ds["neg_thumbs"] for ds in datasets])
    labels = [f"{ds['roll']}/{s}" for ds in datasets for s in ds["stems"]]
    ep, en = bb.embed(list(pos)), bb.embed(list(neg))
    cp, up = _cos_stats(ep)
    cn, un = _cos_stats(en)
    print(f"\nEmbedding check ({backbone}, {len(pos)} frames):")
    print(f"  mean pairwise cosine   positive {cp:.3f}   negative {cn:.3f}   "
          "(higher = more alike / collapsed)")
    print(f"  effective dimensions   positive {_participation_ratio(ep):.1f}   "
          f"negative {_participation_ratio(en):.1f}   (higher = more spread)")
    # nearest neighbours of a few spread-out queries: do they agree?
    sp, sn = up @ up.T, un @ un.T
    np.fill_diagonal(sp, -1)
    np.fill_diagonal(sn, -1)
    same_roll_p = np.mean([labels[i].split("/")[0] == labels[int(np.argmax(sp[i]))]
                           .split("/")[0] for i in range(len(labels))])
    same_roll_n = np.mean([labels[i].split("/")[0] == labels[int(np.argmax(sn[i]))]
                           .split("/")[0] for i in range(len(labels))])
    print(f"  nearest neighbour from the SAME roll: positive {same_roll_p:.0%}   "
          f"negative {same_roll_n:.0%}")
    if out_png:
        import cv2
        rng = np.random.default_rng(1)
        queries = rng.choice(len(pos), size=min(6, len(pos)), replace=False)
        tile = 112
        rows = []
        for q in queries:
            nbp = np.argsort(-sp[q])[:3]
            nbn = np.argsort(-sn[q])[:3]
            cells = [pos[q]] + [pos[i] for i in nbp] + [np.full_like(pos[q], 255)] \
                + [pos[i] for i in nbn]
            rows.append(np.concatenate([cv2.resize(c, (tile, tile)) for c in cells],
                                       axis=1))
        sheet = np.concatenate(rows, axis=0)
        cv2.imwrite(str(out_png), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        print(f"  contact sheet: {out_png}  (each row: query | 3 nearest by "
              "POSITIVE embedding | gap | 3 nearest by NEGATIVE embedding)")
    return {"cos_pos": cp, "cos_neg": cn,
            "dims_pos": _participation_ratio(ep), "dims_neg": _participation_ratio(en),
            "same_roll_pos": float(same_roll_p), "same_roll_neg": float(same_roll_n)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preset", default=None, help="base preset name/path")
    ap.add_argument("--rolls", nargs="+")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--embedding-check", action="store_true")
    ap.add_argument("--backbone", default="convnext_tiny")
    ap.add_argument("--png", default=None, help="contact sheet output path")
    args = ap.parse_args()
    rolls = rqt.discover_rolls(gt="look")
    if args.rolls:
        rolls = [r for r in rolls if r["id"] in set(args.rolls)]
    if not rolls:
        print("SKIP: no rolls with local TIFFs (see fixtures/rolls/README.md)")
        return 0
    preset = args.preset or an.DEFAULT_PRESET
    datasets = load_rolls(rolls, preset, rebuild=args.rebuild)
    for ds in datasets:
        print(f"  {ds['roll']}: {len(ds['stems'])} frames, feats "
              f"{ds['feats'].shape}, eval rows {len(ds['eval_rows'])}, "
              f"user crops {sum(ds['user_crop'])}")
    if args.embedding_check:
        embedding_check(datasets, args.backbone, args.png)
    return 0


if __name__ == "__main__":
    sys.exit(main())
