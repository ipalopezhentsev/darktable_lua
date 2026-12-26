"""Training data of the NN film base (calibration kind film_base_nn,
specs/10_nn_film_base.md).

Per roll: the upstream stage (vignette) runs under the base preset exactly as in
production (`process_roll_prefix`; the base preset's OWN film base is the
baseline — its FILM_BASE_NN_MODEL where it names one, else none: the
analytical search was removed 2026-12-04), every frame's pixels go through
`film_base_nn.frame_pixels` and the roll's colour cells through
`film_base_nn.roll_cells` — the same code a darktable run uses, so training
inputs are inference inputs. The target is the roll's APPROVED film base
(`run_quality_tests._load_gt_film_base`: your override, else the stored base of a
session where you tuned the look), re-measured on the current vignette-corrected
frame like the film_base kind does.

Cached per roll in tests/nn_cache/film_base/ (gitignored), keyed by the base
preset's vignette + film_base stage values, the feature version, the roll's
exif + session files and the TIFFs; delete freely.

CLI: uv run python auto_negadoctor/tests/film_base_nn_dataset.py [--rolls ..]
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
import film_base_nn as fbn            # noqa: E402
import run_quality_tests as rqt       # noqa: E402

DATASET_VERSION = 5          # 2: baseline = the base preset's own film base
                             # 3: the base recorded from the screen (`shown`)
                             #    is the target as shown (same vignette)
                             # 4: B&W rolls get their cells too (scored in B&W
                             #    mode; `train_bw` trains on them)
                             # 5: colour rolls drop non-film neutral reference
                             #    frames (a lightfield shot) from the cells, as
                             #    production's film base does
CACHE_DIR = TESTS_DIR / "nn_cache" / "film_base"
UPSTREAM = ("vignette", "film_base")   # stages whose values shape the data
ARRAYS = ("X", "m", "cnt", "pair_cell", "pair_frame", "pair_cnt")


def _base_cfg(preset):
    """The preset's values: the baseline the model must beat is that preset's OWN
    film base (its model where it names one, else none)."""
    return an._tuning.load(preset)


def _label(preset):
    p = Path(str(preset))
    return p.parent.name + "-" + p.stem if p.suffix == ".json" else p.name


def _cache_key(roll, preset):
    cfg = _base_cfg(preset)
    h = hashlib.sha256()
    h.update(f"ds{DATASET_VERSION}|feat{fbn.FEATURE_VERSION}".encode())
    for s in UPSTREAM:
        h.update(f"{s}:{an._tuning.stage_digest(cfg, s)}".encode())
    if cfg.FILM_BASE_NN_MODEL:
        # the baseline model's files (a retrained model may keep its name)
        md = fbn.resolve_model_dir(cfg.FILM_BASE_NN_MODEL)
        for f in (fbn.META_FILE, fbn.WEIGHTS_FILE):
            h.update((md / f).read_bytes())
    exif = Path(roll["dir"]) / "exif_params.txt"
    if exif.is_file():
        h.update(exif.read_bytes())
    for f in roll["fixtures"]:
        h.update(str(Path(f).relative_to(roll["dir"])).encode())
        h.update(Path(f).read_bytes())
        dbg = Path(f).parent / Path(f).name.replace("_annotations.json",
                                                    "_debug_nega.json")
        if dbg.is_file():
            h.update(dbg.read_bytes())
    # saved sessions approve the film base shown (gt_session.json)
    h.update(rqt.gt_manifest_digest(roll["fixtures"]).encode())
    for p in roll["images"]:
        st = Path(p).stat()
        h.update(f"{Path(p).name}|{st.st_size}|{int(st.st_mtime)}".encode())
    return h.hexdigest()[:16]


def build_roll(roll, preset, log=print):
    """Run the upstream stage on one roll under `preset` and build its cells +
    ground truth. -> dict (see module doc; arrays under ARRAYS)."""
    cfg = _base_cfg(preset)
    t0 = time.perf_counter()
    gt = rqt._load_gt_film_base(roll["fixtures"])
    pre = an.process_roll_prefix(roll["images"], roll["exif"], cfg=cfg)
    pix, stems, factors = [], [], []
    gt_now, how = (gt["rgb_norm"], "stored") if gt else (None, None)
    for fr in pre["frames"]:
        if fr.get("error"):
            continue
        _enc, lin = an._get_loaded(fr)
        if gt and fr["stem"] == gt["stem"]:
            gt_now, how = rqt.gt_film_base_now(gt, fr["exposure_factor"], lin,
                                               fr.get("vignette"))
        # colour AND B&W: production runs the model on both (B&W in its B&W
        # mode, film_base_nn.predict_cells)
        pix.append(fbn.frame_pixels(lin, fr["exposure_factor"]))
        stems.append(fr["stem"])
        factors.append(fr["exposure_factor"])
        fr.pop("_loaded", None)
    out = {"roll": roll["id"], "bw": bool(pre["bw"]),
           "film_type": pre.get("film_type"), "stems": stems,
           "factors": factors, "gt": gt, "gt_norm": gt_now, "gt_how": how,
           "baseline_stem": pre["winner_stem"],
           "baseline_norm": ([float(v) / pre["winner_factor"]
                              for v in pre["winner_rgb"]]
                             if pre["winner_stem"] else None)}
    if pix:
        ignored = []
        if not out["bw"]:
            skip = fbn.non_film_frame_mask(pix)
            if skip.any():
                ignored = [s for s, b in zip(stems, skip) if b]
                log(f"[film-base-nn] roll {roll['id']}: ignoring non-film "
                    f"frame(s) {ignored}")
                pix = [p for p, b in zip(pix, skip) if not b]
                stems = [s for s, b in zip(stems, skip) if not b]
                factors = [f for f, b in zip(factors, skip) if not b]
                out["stems"], out["factors"] = stems, factors
        cells = fbn.roll_cells(pix)
        out.update({k: cells[k] for k in ARRAYS})
        out["anchor"] = cells["anchor"]
        if ignored:
            out["ignored_stems"] = ignored
    log(f"[film-base-nn] roll {roll['id']}: {len(stems)} frames, "
        f"{len(out.get('cnt', []))} colour cells, approved base = "
        f"{gt['source'] + ' ' + gt['stem'] if gt else 'NONE'} ({how}) "
        f"in {time.perf_counter() - t0:.1f}s")
    return out


def _paths(roll, preset):
    key = _cache_key(roll, preset)
    stem = f"{roll['id']}__{_label(preset)}__{key}"
    return CACHE_DIR / f"{stem}.npz", CACHE_DIR / f"{stem}.json"


def load_roll(roll, preset, log=print):
    """The roll's dataset, from the cache when its key still matches."""
    npz, js = _paths(roll, preset)
    if npz.is_file() and js.is_file():
        out = json.loads(js.read_text(encoding="utf-8"))
        with np.load(npz) as z:
            out.update({k: z[k] for k in z.files})
        log(f"[film-base-nn] roll {roll['id']}: cached ({npz.name})")
        return out
    ds = build_roll(roll, preset, log)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    arrays = {k: np.asarray(ds[k]) for k in ARRAYS if k in ds}
    np.savez(npz, **arrays)
    js.write_text(json.dumps({k: v for k, v in ds.items() if k not in ARRAYS},
                             indent=1), encoding="utf-8")
    return ds


def main():
    import run_calibration as rc
    ap = argparse.ArgumentParser(description="build / refresh the NN film-base cache")
    ap.add_argument("--rolls", nargs="+")
    ap.add_argument("--preset", default=an.DEFAULT_PRESET)
    args = ap.parse_args()
    for r in rc.discover_kind_rolls("film_base_nn", args.rolls):
        load_roll(r, args.preset)
    return 0


if __name__ == "__main__":
    sys.exit(main())
