"""The APPROVED film base of a ground-truth roll (run_quality_tests.
_load_gt_film_base) — fixture-free. It is the target the NN film base
(film_base_nn) trains and is scored on.

(Until 2026-12-04 this file also tested the analytical per-frame film-base search
and the `film_base` calibration kind; both were removed — the NN film base
replaces them, see tests/test_film_base_nn.py.)

Run: uv run python tests/test_film_base.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(TESTS_DIR))
sys.path.insert(0, TESTS_DIR)
import run_quality_tests as rqt  # noqa: E402

FAILURES = []

REBATE = (0.85, 0.47, 0.28)     # unexposed base (raw values of DSC_0010's rebate)
W, H = 300, 200
STRIP = (10, 15, 14, 170)                       # x, y, w, h of frame 0's rebate


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(name)


def _write_session(d, anns, debugs=()):
    d.mkdir(parents=True, exist_ok=True)
    for stem, a in anns.items():
        (d / f"{stem}_annotations.json").write_text(json.dumps(dict(a, stem=stem)))
    for stem, dbg in debugs:
        (d / f"{stem}_debug_nega.json").write_text(json.dumps(dict(dbg, stem=stem)))


def _stored_winner(stem, rect_px):
    return (stem, {"width": W, "height": H, "exif": {"exposure_factor": 1.0},
                   "film_base": {"is_global_winner": True,
                                 "applied_dmin": [0.3, 0.12, 0.05],
                                 "global_rect_on_winner": rect_px}})


def test_gt_loader():
    print("approved film base: which session, override vs stored winner:")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # a crop-only session: its stored winner was never reviewed as an inversion
        _write_session(root / "correct-crops",
                       {"DSC_0001": {"crop_correction": {"corrected": [0, 0, 1, 1]}}},
                       [_stored_winner("DSC_0001", [90, 20, 190, 90])])
        fx = sorted(root.rglob("*_annotations.json"))
        check("crop-only session gives no approved base", rqt._load_gt_film_base(fx) is None)
        # an inversion GT session without an override: its stored winner is approved
        _write_session(root / "correct-inversion",
                       {"DSC_0000": {"print_overrides": {"black": 0.01}},
                        "DSC_0002": {}},
                       [_stored_winner("DSC_0002", [100, 20, 180, 90])])
        g = rqt._load_gt_film_base(sorted(root.rglob("*_annotations.json")))
        check("inversion session's stored winner is the approved base",
              g and g["source"] == "approved_auto" and g["stem"] == "DSC_0002"
              and g["session"] == "correct-inversion", str(g))
        check("its rect is normalized", g and abs(g["rect"][0] - 100 / W) < 1e-9, str(g))
        # the user then overrides it with frame 0's rebate
        x, y, w, h = STRIP
        _write_session(root / "correct-inversion", {"DSC_0000": {
            "print_overrides": {"black": 0.01},
            "patch_corrections": {"film_base": {"corrected": [x / W, y / H, w / W, h / H]}},
            "global_base": {"winner_rgb": list(REBATE), "winner_factor": 1.0}}})
        g = rqt._load_gt_film_base(sorted(root.rglob("*_annotations.json")))
        check("an explicit override wins over the stored winner",
              g and g["source"] == "override" and g["stem"] == "DSC_0000", str(g))
        check("override location = the frame's corrected film-base patch",
              g and np.allclose(g["rect"], [x / W, y / H, w / W, h / H]), str(g))


def main():
    test_gt_loader()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        sys.exit(1)
    print("ALL FILM-BASE TESTS PASSED")


if __name__ == "__main__":
    main()
