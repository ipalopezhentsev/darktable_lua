"""Turn the June 2026 approved baseline (tests/baseline_session/ + tests/images/,
roll 2512-2601-1) into a ground-truth session of the new layout (retouch_gt):

  fixtures/rolls/2512-2601-1/
      DSC_*.jpg                      hard links to tests/images/ (gitignored)
      gt_0_converted_<date>/         every frame's _debug_spots.json + its
                                     _annotations.json with the `shown` record
                                     (= the baseline's detections: approved as
                                     is) + gt_session.json (reviewed: dust)

The baseline's annotations are all empty — the user approved its detections as
they are — so each frame's ground truth is its detected set. A JPEG already in
the roll folder with the same pixels is replaced by the link (the June copy of
DSC_0002.jpg differs only in metadata). Dry run by default; --write does it and
then checks that the session gives back exactly the baseline's spots.

Run: uv run python auto_retouch/tests/convert_baseline_gt.py [--write]
"""
import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path

import cv2
import numpy as np

TESTS = Path(__file__).resolve().parent
sys.path[:0] = [str(TESTS.parent), str(TESTS.parent.parent)]
import retouch_gt as rg                      # noqa: E402
from common import gt_store as gs           # noqa: E402

BASELINE = TESTS / "baseline_session"
IMAGES = TESTS / "images"
ROLL = "2512-2601-1"


def _same_pixels(a, b):
    pa, pb = cv2.imread(str(a), cv2.IMREAD_UNCHANGED), cv2.imread(str(b), cv2.IMREAD_UNCHANGED)
    return pa is not None and pb is not None and pa.shape == pb.shape \
        and np.array_equal(pa, pb)


def plan(rolls_dir=rg.ROLLS_DIR, session_name=None):
    roll = Path(rolls_dir) / ROLL
    sess = roll / (session_name or f"gt_0_converted_{date.today().isoformat()}")
    if sess.exists():
        raise ValueError(f"{sess} exists already")
    frames = {}
    for dbg in sorted(BASELINE.glob(f"*{rg.DBG}")):
        stem = dbg.name[:-len(rg.DBG)]
        img = IMAGES / f"{stem}.jpg"
        if not img.is_file():
            raise ValueError(f"no export {img} for {dbg.name}")
        ann = BASELINE / f"{stem}{rg.ANN}"
        if gs.has_edits(ann):
            raise ValueError(f"{ann.name} carries edits: the conversion only takes "
                             "approved-as-is frames")
        d = json.loads(dbg.read_text(encoding="utf-8"))
        frames[stem] = {"dbg": d, "image": img}
    replace, link = [], []
    for stem, f in frames.items():
        dst = roll / f["image"].name
        if not dst.exists():
            link.append(stem)
        elif not gs.same_image(f["image"], dst):
            raise ValueError(f"{dst} shows another picture than {f['image']}")
        else:
            try:
                if not os.path.samefile(f["image"], dst):
                    replace.append(stem)
            except OSError:
                replace.append(stem)
    return {"roll": roll, "session": sess, "frames": frames, "link": link,
            "replace": replace}


def write(p, log=print):
    roll, sess = p["roll"], p["session"]
    roll.mkdir(parents=True, exist_ok=True)
    for stem in p["link"] + p["replace"]:
        src = p["frames"][stem]["image"]
        dst = roll / src.name
        if dst.exists():
            dst.unlink()                       # same pixels (checked in plan)
        try:
            os.link(src, dst)
        except OSError:
            import shutil
            shutil.copy2(src, dst)
    shown = {stem: rg.shown_record(f["dbg"].get("detected") or [],
                                   f["dbg"]["width"], f["dbg"]["height"])
             for stem, f in p["frames"].items()}
    rg.STORE.write_session(BASELINE, sess, list(p["frames"]), {"dust"}, 0,
                           "auto_retouch/tests/baseline_session (the approved "
                           "June 2026 baseline, converted)", shown=shown)
    log(f"wrote {sess} ({len(p['frames'])} frames; {len(p['link'])} JPEG(s) linked, "
        f"{len(p['replace'])} replaced by links)")


def _same_src(a, b):
    sa, sb = (a.get("src_cx"), a.get("src_cy")), (b.get("src_cx"), b.get("src_cy"))
    if None in sa or None in sb:
        return (None in sa) == (None in sb)
    return max(abs(sa[0] - sb[0]), abs(sa[1] - sb[1])) <= 1e-3


def verify(p):
    """The session's ground truth == the baseline's detections (positions to
    the record's rounding, radii, sources, kinds)."""
    got = {f["stem"]: f for f in rg.gt_frames(p["roll"], p["session"])}
    bad = []
    for stem, f in p["frames"].items():
        g = got.get(stem)
        want = f["dbg"].get("detected") or []
        if g is None or not g["recorded"] or len(g["spots"]) != len(want):
            bad.append(stem)
            continue
        for a, b in zip(want, g["spots"]):
            pa = a["path"] if a.get("kind") == "stroke" else [[a["cx"], a["cy"]]]
            pb = b["path"] if b.get("kind") == "stroke" else [[b["cx"], b["cy"]]]
            if (a.get("kind") == "stroke") != (b.get("kind") == "stroke") \
                    or np.abs(np.asarray(pa, float) - np.asarray(pb, float)).max() > 1e-3 \
                    or abs(a["brush_radius_px"] - b["brush_radius_px"]) > 1e-3 \
                    or not _same_src(a, b):
                bad.append(stem)
                break
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    try:
        p = plan()
    except ValueError as e:
        sys.exit(f"not converted: {e}")
    n = sum(len(f["dbg"].get("detected") or []) for f in p["frames"].values())
    print(f"{ROLL}: {len(p['frames'])} frames, {n} approved spots -> {p['session']}")
    print(f"  JPEGs: {len(p['link'])} to link, {len(p['replace'])} same-pixel copies "
          "to replace by links")
    if not a.write:
        print("dry run (--write to convert)")
        return
    write(p)
    bad = verify(p)
    print("verified: the session gives back every baseline spot" if not bad
          else f"MISMATCH on {', '.join(bad)}")
    print(rg.check_text())
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
