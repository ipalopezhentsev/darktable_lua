"""Training data of the NN orientation model (specs/11): every frame of
every roll whose orientation is ground truth (`rqt._load_gt_orientation`),
rendered as the picture you approved — its `shown` record's params, crop and
vignette, and on a film-scanner roll the session's scanner-banding fix at your
strength (rqt.session_banding) — small, and turned UPRIGHT by its approved turn.

A model learns from the upright pictures turned 0 / 90 / 180 / 270° (four
samples with known answers per frame) and is judged on the frames as exported
(the turn it must find = the approved one).

Cached per roll in tests/nn_cache/orientation/ (gitignored: these are your
photos), keyed by the dataset version, the roll's annotation + session files
and the TIFFs' sizes + mtimes; delete freely.

CLI: uv run python auto_negadoctor/tests/orientation_nn_dataset.py [--rolls ..]
"""

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR.parent.parent))   # repo root -> common
sys.path.insert(0, str(TESTS_DIR.parent))
sys.path.insert(0, str(TESTS_DIR))

import auto_negadoctor as an          # noqa: E402
import orientation_nn as _on          # noqa: E402
import run_quality_tests as rqt       # noqa: E402
from common import orientation as ori  # noqa: E402

DATASET_VERSION = 1
CACHE_DIR = TESTS_DIR / "nn_cache" / "orientation"
LONG_SIDE = _on.LONG_SIDE    # px of the stored picture's long side


def _cache_key(roll):
    h = hashlib.sha256()
    h.update(f"ds{DATASET_VERSION}|long{LONG_SIDE}".encode())
    for f in roll["fixtures"]:
        h.update(str(Path(f).relative_to(roll["dir"])).encode())
        h.update(Path(f).read_bytes())
    for d in sorted({Path(f).parent for f in roll["fixtures"]}):
        for name in ("gt_session.json", ori.STATE_FILE):
            if (d / name).is_file():
                h.update(name.encode())
                h.update((d / name).read_bytes())
    # a film-scanner roll's pictures carry the scanner-banding fix they were
    # shown with (the session's stored bands): a camera roll's key is unchanged
    for f in roll["fixtures"]:
        dbg = Path(f).parent / Path(f).name.replace("_annotations.json",
                                                   "_debug_nega.json")
        if dbg.is_file():
            data = dbg.read_bytes()
            if b'"banding_roll"' in data:
                h.update(b"banding|" + hashlib.sha256(data).digest())
    for p in roll["images"]:
        st = Path(p).stat()
        h.update(f"{Path(p).name}|{st.st_size}|{st.st_mtime_ns}".encode())
    return h.hexdigest()[:16]


def render_small(lin, params, crop_xywh, long_side=LONG_SIDE):
    """The approved picture of a linear (vignette-corrected) export frame — the
    same rendering production feeds the model (orientation_nn.render_small)."""
    return _on.render_small(lin, params, crop_xywh, long_side)


def _frame(roll, stem, g):
    ann = Path(roll["dir"]) / g["session"] / f"{stem}_annotations.json"
    data = json.loads(ann.read_text()) if ann.is_file() else None
    rec = rqt.shown_record(data) if data else None
    if rec is None or not rec.get("crop"):
        return None, f"{stem}: no shown record in {g['session']}"
    tif = Path(roll["dir"]) / f"{stem}.tif"
    if not tif.is_file():
        return None, f"{stem}: no TIFF"
    band = rqt.session_banding(ann.parent, stem, data)
    lin = an.load_frame(str(tif), rec.get("vignette"),
                        band["bands"] if band else None)[1]
    img = render_small(lin, rec["params"], rec["crop"])
    up = np.ascontiguousarray(ori.turn_array(img, g["turn"]))
    bw = int(rec["params"].get("film_stock", 1)) == 0
    return {"stem": stem, "turn": int(g["turn"]), "marked": bool(g["marked"]),
            "bw": bw, "upright": up}, None


def load_roll(roll, log=print, workers=6):
    """{roll, stems, turns, marked, bw, upright: [uint8 HxWx3]} — cached."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{roll['id']}__{_cache_key(roll)}.npz"
    if path.is_file():
        z = np.load(path)
        n = int(z["n"])
        return {"roll": roll["id"], "stems": [str(s) for s in z["stems"]],
                "turns": z["turns"].tolist(), "marked": z["marked"].tolist(),
                "bw": z["bw"].tolist(),
                "upright": [z[f"img_{i}"] for i in range(n)]}
    gt = rqt._load_gt_orientation(roll["fixtures"])
    t0 = time.perf_counter()
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(lambda kv: _frame(roll, *kv), sorted(gt.items())))
    frames = [r for r, _e in res if r]
    for _r, e in res:
        if e:
            log(f"  {roll['id']}: skipped {e}")
    out = {"roll": roll["id"], "stems": [f["stem"] for f in frames],
           "turns": [f["turn"] for f in frames],
           "marked": [f["marked"] for f in frames],
           "bw": [f["bw"] for f in frames],
           "upright": [f["upright"] for f in frames]}
    for old in CACHE_DIR.glob(f"{roll['id']}__*.npz"):
        old.unlink()
    np.savez(path, n=len(frames), stems=np.array(out["stems"]),
             turns=np.array(out["turns"]), marked=np.array(out["marked"]),
             bw=np.array(out["bw"]),
             **{f"img_{i}": im for i, im in enumerate(out["upright"])})
    log(f"  {roll['id']}: {len(frames)} frames rendered in "
        f"{time.perf_counter() - t0:.0f} s")
    return out


def load_all(roll_ids=None, log=print):
    rolls = rqt.discover_rolls(gt="orientation")
    if roll_ids:
        rolls = [r for r in rolls if r["id"] in set(roll_ids)]
    return [load_roll(r, log) for r in rolls]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rolls", nargs="*")
    args = ap.parse_args(argv)
    for ds in load_all(args.rolls):
        turns = {}
        for t in ds["turns"]:
            turns[ori.describe(t)] = turns.get(ori.describe(t), 0) + 1
        print(f"{ds['roll']}: {len(ds['stems'])} frames, {turns}")


if __name__ == "__main__":
    main()
