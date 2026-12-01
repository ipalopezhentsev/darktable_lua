"""Per-frame film-base candidate (find_film_base_candidate) — fixture-free.

The base is the film's MINIMUM density = the BRIGHTEST uniform orange region. A
large uniform orange SCENE area (overcast sky, a grey wall: denser = darker in the
negative) must not out-size a narrow but brighter rebate strip. Roll 2410-2503-1
(2026-11-30): on DSC_0010 a sky rectangle covering 6.3% of the frame at luma 0.15
beat the 2.7% left rebate at 0.55, and the roll's base became a scene patch.

Run: uv run python tests/test_film_base.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(TESTS_DIR))
sys.path.insert(0, TESTS_DIR)
import auto_negadoctor as an  # noqa: E402
import run_quality_tests as rqt  # noqa: E402
import run_calibration as rc  # noqa: E402

FAILURES = []

REBATE = (0.85, 0.47, 0.28)     # unexposed base (raw values of DSC_0010's rebate)
SKY = (0.27, 0.11, 0.04)        # big uniform orange scene area, ~0.5 D denser


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(name)


def synth_frame(h=400, w=600, speck=False, seed=0):
    """Textured scene (fails the uniformity guard), a wide uniform orange 'sky'
    block, a narrow vertical rebate strip at the left, optionally a tiny very
    bright orange speck."""
    rng = np.random.default_rng(seed)
    lin = rng.uniform(0.02, 0.4, (h, w, 3)).astype(np.float32)   # texture
    lin[..., 0] *= 1.6                                           # orange-ish
    lin[40:160, 200:560] = SKY                                   # 18% of frame
    lin[20:380, 20:44] = REBATE                                  # 3.6% of frame
    if speck:
        lin[300:306, 300:306] = (2.0, 1.1, 0.6)                  # 0.015%: a fleck
    enc = np.zeros_like(lin)                                     # float export
    return enc, lin


def candidate(lin, enc, cfg):
    win = max(int(round(lin.shape[1] * cfg.BASE_WIN_FRAC)), 3)
    return an.find_film_base_candidate(lin, enc, win, cfg)


def inside_rebate(rect):
    x, y, w, h = rect
    return x >= 14 and x + w <= 50 and h > 200


def test_bright_strip_beats_big_dim_area():
    print("narrow bright rebate vs large dimmer uniform scene area:")
    enc, lin = synth_frame()
    cfg = an.DEFAULT_TUNING
    c = candidate(lin, enc, cfg)
    check("candidate found", c is not None)
    if c:
        check("candidate is the rebate strip", inside_rebate(c["rect"]), str(c["rect"]))
        check("base colour = rebate colour",
              np.allclose(c["rgb_linear"], REBATE, atol=0.02),
              str(np.round(c["rgb_linear"], 3).tolist()))
        check("rebate qualifies on area (>= BASE_AREA_MIN_FRAC)",
              c["area_frac"] >= cfg.BASE_AREA_MIN_FRAC, f"{c['area_frac']:.4f}")
    # The old rule (no density cut) is what picked the sky — keeps the test honest.
    old = candidate(lin, enc, cfg._replace(BASE_REL_DENSITY_TOL=99.0))
    check("without the density cut the big sky block wins (the bug)",
          old is not None and not inside_rebate(old["rect"]),
          str(old and old["rect"]))


def test_speck_does_not_set_reference():
    print("a tiny very bright speck must not set the brightness reference:")
    enc, lin = synth_frame(speck=True)
    c = candidate(lin, enc, an.DEFAULT_TUNING)
    check("candidate is still the rebate strip", c is not None and inside_rebate(c["rect"]),
          str(c and c["rect"]))


def test_no_rebate_falls_back_to_brightest_scene():
    print("frame without a rebate: the brightest uniform orange area is used:")
    enc, lin = synth_frame()
    lin[20:380, 20:44] = lin[20:380, 60:84]          # paint the rebate over with texture
    c = candidate(lin, enc, an.DEFAULT_TUNING)
    check("candidate = the sky block", c is not None and c["rect"][0] >= 190,
          str(c and c["rect"]))


def test_resolution_invariant():
    print("2x frame gives a ~2x rect:")
    enc, lin = synth_frame()
    c1 = candidate(lin, enc, an.DEFAULT_TUNING)
    lin2 = np.repeat(np.repeat(lin, 2, axis=0), 2, axis=1)
    c2 = candidate(lin2, np.zeros_like(lin2), an.DEFAULT_TUNING)
    ok = c1 and c2 and all(abs(b - 2 * a) <= 2 * 8 for a, b in zip(c1["rect"], c2["rect"]))
    check("rect scales 2x (within a coarse cell)", bool(ok),
          f"{c1 and c1['rect']} -> {c2 and c2['rect']}")


# ---------------------------------------------------------------------------
# The film_base CALIBRATION kind (run_calibration.make_film_base_evaluator) on a
# synthetic roll shaped like 2410-2503-1: frame 0 has a narrow bright rebate AND a
# big sky block only 0.35 D denser; frames 1-2 have big skies. A too-LOOSE
# BASE_REL_DENSITY_TOL lets the sky merge into the base mask and out-size the
# rebate — the calibration must find the values that get the approved base.
# ---------------------------------------------------------------------------

W, H = 300, 200
STRIP = (10, 15, 14, 170)                       # x, y, w, h of frame 0's rebate
SKY_D = 0.35                                    # how much denser the skies are


def _write_tiff(path, lin):
    assert cv2.imwrite(path, cv2.cvtColor(lin.astype(np.float32), cv2.COLOR_RGB2BGR))


def _make_roll(tmp):
    rng = np.random.default_rng(7)
    rebate = np.array(REBATE, np.float32)
    sky = rebate * 10 ** -SKY_D
    paths = []
    for i in range(3):
        lin = rng.uniform(0.02, 0.4, (H, W, 3)).astype(np.float32)
        lin[..., 0] *= 1.6
        lin[20:110, 80 + 10 * i:280] = sky * (1.0 + 0.02 * i)
        if i == 0:
            x, y, w, h = STRIP
            lin[y:y + h, x:x + w] = rebate
        p = os.path.join(tmp, f"DSC_{i:04d}.tif")
        _write_tiff(p, lin)
        paths.append(p)
    return paths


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


def _roll(tmp, paths):
    return {"id": "SYNTH", "images": paths, "exif": {},
            "fixtures": sorted(Path(tmp).rglob("*_annotations.json"))}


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


def _with_override_session(tmp):
    x, y, w, h = STRIP
    _write_session(Path(tmp) / "correct-inversion", {"DSC_0000": {
        "print_overrides": {"black": 0.01},
        "patch_corrections": {"film_base": {"corrected": [x / W, y / H, w / W, h / H]}},
        "global_base": {"winner_rgb": list(REBATE), "winner_factor": 1.0}}})


def test_evaluator():
    print("film_base evaluator on the synthetic roll:")
    with tempfile.TemporaryDirectory() as tmp:
        paths = _make_roll(tmp)
        _with_override_session(tmp)
        evaluate, _ = rc.make_film_base_evaluator([_roll(tmp, paths)], {"downsample": 1})
        loose = evaluate({"BASE_REL_DENSITY_TOL": 99.0})     # = the old rule
        check("no density cut: the sky wins, the roll is WRONG",
              loose["aggregate"]["wrong_rolls"] == 1 and loose["objective"] > 0.1,
              f"{loose['per_frame']}")
        right = evaluate({"BASE_REL_DENSITY_TOL": 0.1})
        pf = right["per_frame"][0]
        check("tol 0.1: frame 0's rebate is the base, objective 0",
              right["objective"] == 0 and pf["stem"] == "DSC_0000" and pf["right"],
              f"{right['per_frame']}")
        check("the approved base was re-measured (it has a rect)",
              pf["gt_value"] == "re-measured", pf["gt_value"])


def test_session_finds_the_range():
    """The user's workflow: the CURRENT value gets a roll's base wrong; a grid
    session over the constant reports the range that gets it right and moves the
    value into it (its middle)."""
    print("grid session: the current value is wrong -> optimal range + new value:")
    with tempfile.TemporaryDirectory() as tmp:
        paths = _make_roll(tmp)
        _with_override_session(tmp)
        roll = _roll(tmp, paths)
        o_dir, o_disc = rc.CALIB_DIR, rc.discover_image_rolls
        o_live = an.BASE_REL_DENSITY_TOL
        rc.CALIB_DIR = Path(tmp) / "calibrations"
        rc.discover_image_rolls = lambda roll_ids=None: [roll]
        an.BASE_REL_DENSITY_TOL = 0.6     # the live value a search starts from: too loose
        try:
            session = rc.run_session({
                "kind": "film_base", "rolls": ["SYNTH"],
                "fit": {"method": "grid", "downsample": 1, "verbose": False,
                        "params": {"BASE_REL_DENSITY_TOL": {
                            "range": [0.05, 0.6], "grid_step": 0.05}}}})
        finally:
            rc.CALIB_DIR, rc.discover_image_rolls = o_dir, o_disc
            an.BASE_REL_DENSITY_TOL = o_live
        check("session written", session is not None and session.is_dir())
        if not session:
            return
        res = json.loads((session / "results.json").read_text())
        lo, hi = res["trace"]["optimal_range"]["BASE_REL_DENSITY_TOL"]
        fitted = res["fitted"]["BASE_REL_DENSITY_TOL"]
        check("the current value (0.6) gets the roll wrong", res["objective_initial"] > 0,
              str(res["objective_initial"]))
        check("fitted value gets the roll right", res["objective_final"] == 0
              and res["aggregate"]["wrong_rolls"] == 0, str(res["aggregate"]))
        check("a too-loose value fails (range has an upper edge)", hi < 0.6, f"{lo}..{hi}")
        check("fit = middle of the optimal range",
              abs(fitted - (lo + hi) / 2) <= 0.05 / 2 + 1e-9, f"{fitted} in {lo}..{hi}")
        report = (session / "report.md").read_text(encoding="utf-8")
        check("report shows the optimal range + every grid point",
              "optimal range of BASE_REL_DENSITY_TOL" in report
              and report.count("| 0.") >= 10, "report.md")
        check("fitted_preset.json carries the fitted value",
              abs(json.loads((session / "fitted_preset.json").read_text())
                  ["film_base"]["rectangle"]["BASE_REL_DENSITY_TOL"] - fitted) < 1e-9)
        print(f"    optimal range {lo:g}..{hi:g}, fitted {fitted:g}")


def main():
    test_bright_strip_beats_big_dim_area()
    test_speck_does_not_set_reference()
    test_no_rebate_falls_back_to_brightest_scene()
    test_resolution_invariant()
    test_gt_loader()
    test_evaluator()
    test_session_finds_the_range()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        sys.exit(1)
    print("ALL FILM-BASE TESTS PASSED")


if __name__ == "__main__":
    main()
