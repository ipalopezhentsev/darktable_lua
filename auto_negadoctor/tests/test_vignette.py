"""Regression tests for the roll-wide vignette estimator (pure math, no images).

Exercises `auto_negadoctor.fit_vignette_profile()` on radial-envelope profiles
captured from two real rolls, so it needs none of the (uncommitted, ~1.2GB)
TIFF exports:

  - roll 2512-2601-1 ("roll 1", the reference roll): the envelope is brightest
    at the dead centre and falls monotonically — the long-standing good case.
  - roll 2511-12-1 ("roll 2"): a genuine ~29% vignette whose envelope PEAKS just
    off-centre (innermost bins are slightly dimmer/noisier), so the innermost
    `target` reads >1 falling to 1 at the peak. The old monotone-tail cut
    started at bin 0, mistook that central dip for the corner-leak tail, cut
    after 2 bins and rejected the whole roll ("profile not vignette-like") — so
    no correction was applied and the inverted corners came out too bright. The
    fix anchors the cut at the envelope peak; this test pins that behaviour.

Run: uv run python auto_negadoctor/tests/test_vignette.py
Exit code 0 = all pass.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import auto_negadoctor as an

FAILURES = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name}{('  ' + detail) if detail and not cond else ''}")
    if not cond:
        FAILURES.append(name)


def approx(a, b, tol):
    return abs(a - b) <= tol


# Radial-envelope profiles captured by replaying estimate_vignette's
# accumulation on the two rolls' linear-Rec2020 TIFF exports (37 frames each).
# R = bin-centre radii in [0,1]; E = per-bin envelope brightness.

# roll 2512-2601-1 — centre-brightest, the reference good case.
ROLL_2512_2601_1_R = [0.0156, 0.0469, 0.0781, 0.1094, 0.1406, 0.1719, 0.2031,
    0.2344, 0.2656, 0.2969, 0.3281, 0.3594, 0.3906, 0.4219, 0.4531, 0.4844,
    0.5156, 0.5469, 0.5781, 0.6094, 0.6406, 0.6719, 0.7031, 0.7344, 0.7656,
    0.7969, 0.8281, 0.8594, 0.8906, 0.9219, 0.9531]
ROLL_2512_2601_1_E = [88.5672, 87.9861, 87.4434, 87.1555, 86.5714, 86.2633,
    85.9865, 85.5534, 84.889, 84.3157, 83.4269, 82.6782, 82.0233, 81.2566,
    80.3823, 79.6461, 78.7677, 78.2133, 77.4353, 76.4695, 75.6695, 74.5866,
    73.1663, 71.6903, 70.7212, 83.373, 83.3272, 79.5558, 80.1409, 106.6574,
    108.9449]

# roll 2511-12-1 — envelope peaks at r=0.078 (innermost two bins dimmer): the
# central-dip case the old cut rejected. Corner-leak tail at the last two bins.
ROLL_2511_12_1_R = list(ROLL_2512_2601_1_R)
ROLL_2511_12_1_E = [84.0253, 85.3364, 87.0038, 86.8614, 86.6443, 86.4116,
    86.0966, 85.6931, 85.2595, 84.7745, 84.299, 83.8638, 83.334, 82.6966,
    82.1052, 81.3165, 80.6659, 80.0252, 79.2848, 78.4295, 77.4603, 76.4441,
    75.2754, 74.0405, 72.3799, 70.4537, 69.2463, 67.1851, 65.5846, 71.7916,
    111.2731]


# roll 2410-2503-1 — Sigma 50mm macro + JJC holder (another rig): a real,
# strong, smooth falloff (~1.5x at r=0.75, cross-checked against the unexposed
# rebate on DSC_0010), then the LAST bin collapses (holder/shadow in the outer
# ring): target steps 4.08x. Captured 2026-11-30 at 2000px, 21 bins.
ROLL_2410_2503_1_R = [0.023, 0.068, 0.114, 0.159, 0.205, 0.25, 0.295, 0.341,
    0.386, 0.432, 0.477, 0.523, 0.568, 0.614, 0.659, 0.705, 0.75, 0.795, 0.841,
    0.886, 0.932]
ROLL_2410_2503_1_E = [16.031, 16.3644, 16.2488, 16.5268, 16.1713, 16.3885,
    16.5064, 16.2872, 15.7357, 15.0328, 14.69, 14.1342, 13.512, 12.6682,
    11.9291, 11.5067, 11.2574, 10.4294, 9.4569, 8.5833, 2.1028]


def test_holder_jump_tail_cut():
    """A sudden collapse of the outermost ring is holder intrusion, not
    vignetting: it must be cut, or the fit pins at its range limits (strength 1,
    steepness 1, residual 1.14) and over-brightens every edge."""
    print("roll 2410-2503-1 (outer-ring holder jump):")
    params, info = an.fit_vignette_profile(
        ROLL_2410_2503_1_R, ROLL_2410_2503_1_E, used=35)
    check("vignette found", params is not None, str(info.get("reason")))
    if params:
        check("jump bin cut (20 of 21 bins kept)", info["bins"] == 20,
              f"bins={info.get('bins')}")
        check("fit no longer degenerate (residual < 0.05)",
              info["residual"] < 0.05, str(info.get("residual")))
        check("steepness off its range limit", params["steepness"] < 0.99,
              str(params["steepness"]))
        # the kept profile itself says ~1.47x at r=0.75 — the model must follow it
        mult = float(an.nm.vignette_spline(0.75, **params))
        check("correction at r=0.75 ~1.47x (data), not ~1.76x",
              approx(mult, 1.47, 0.08), f"{mult:.3f}")


def test_reference_roll_unchanged():
    print("roll 2512-2601-1 (reference, centre-brightest):")
    params, info = an.fit_vignette_profile(
        ROLL_2512_2601_1_R, ROLL_2512_2601_1_E, used=37)
    check("vignette found", params is not None, str(info.get("reason")))
    if params:
        check("strength 0.525", approx(params["strength"], 0.525, 1e-3),
              str(params["strength"]))
        check("radius 0.05", approx(params["radius"], 0.05, 1e-3),
              str(params["radius"]))
        check("steepness 0.375", approx(params["steepness"], 0.375, 1e-3),
              str(params["steepness"]))
        check("corner falloff ~28%", approx(info["corner_falloff"], 0.2825, 0.01),
              str(info.get("corner_falloff")))


def test_central_dip_roll_now_corrected():
    print("roll 2511-12-1 (off-centre peak — was wrongly rejected):")
    params, info = an.fit_vignette_profile(
        ROLL_2511_12_1_R, ROLL_2511_12_1_E, used=37)
    # The whole point of the fix: this roll must NOT be rejected.
    check("not rejected as 'profile not vignette-like'",
          params is not None,
          str(info.get("reason")))
    if params:
        # genuine, meaningful correction (corners brightened in the negative ->
        # darker after inversion). Exact values pin the current fit.
        check("strength 0.25", approx(params["strength"], 0.25, 1e-3),
              str(params["strength"]))
        check("radius 0.125", approx(params["radius"], 0.125, 1e-3),
              str(params["radius"]))
        check("steepness 0.825", approx(params["steepness"], 0.825, 1e-3),
              str(params["steepness"]))
        check("corner falloff ~29%", approx(info["corner_falloff"], 0.292, 0.01),
              str(info.get("corner_falloff")))
        check("corner-leak tail trimmed (29 of 31 bins kept)",
              info["bins"] == 29, f"bins={info.get('bins')}")


def test_corner_leak_tail_still_cut():
    """A clean monotone-rising profile with a falling corner-leak tail must keep
    the rising part and drop the tail (the cut's original purpose)."""
    print("synthetic corner-leak tail:")
    r = [(k + 0.5) / 16 for k in range(16)]
    # envelope falls smoothly to the corner, then two bins jump back up (leak)
    e = [100.0 - 1.5 * k for k in range(14)] + [120.0, 130.0]
    params, info = an.fit_vignette_profile(r, e, used=10)
    check("vignette found", params is not None, str(info.get("reason")))
    if params:
        check("tail dropped (<=14 bins kept)", info["bins"] <= 14,
              f"bins={info.get('bins')}")


def test_frame_cache_envelope_identical():
    """The decode-once cache (vignette_frame_cache + vignette_envelope(...,
    frame_cache=)) must reproduce the decode-each-trial envelope EXACTLY — this
    is the speedup the calibration runner's vignette FULL path relies on. Driven
    by a monkeypatched load_frame so it needs no TIFFs."""
    print("frame-cache envelope equivalence (no TIFFs):")
    import numpy as np

    # Two synthetic frames: a centred radial falloff + a bit of per-frame noise,
    # as float exports (enc_f.max()==0 -> no clip mask), with a dark border.
    def synth(seed):
        rng = np.random.default_rng(seed)
        h, w = 120, 160
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        rad = np.hypot(xx - cx, yy - cy) / np.hypot(cx, cy)
        base = (1.0 - 0.4 * rad ** 2) * (0.8 + 0.1 * seed)
        lin = np.repeat((base + rng.normal(0, 0.002, base.shape))[:, :, None],
                        3, axis=2)
        lin[:6, :] = 0.0; lin[-6:, :] = 0.0   # dark holder border top/bottom
        lin[:, :6] = 0.0; lin[:, -6:] = 0.0
        enc = np.zeros_like(lin)
        return enc, lin

    frames = {"a.tif": synth(1), "b.tif": synth(2), "c.tif": synth(3)}
    paths = list(frames)
    orig_lf, orig_exif = an.load_frame, an.read_exif_fallback
    an.load_frame = lambda p, vig=None: frames[__import__("os").path.basename(p)]
    an.read_exif_fallback = lambda p: {}
    try:
        env_fresh = an.vignette_envelope(paths, {})           # decode each call
        fc = an.vignette_frame_cache(paths, {})               # decode once
        env_cached = an.vignette_envelope(paths, {}, frame_cache=fc)
    finally:
        an.load_frame, an.read_exif_fallback = orig_lf, orig_exif

    check("cache build decoded all frames",
          sum(c is not None for c in fc) == len(paths))
    check("envelope radii identical", env_fresh["r"] == env_cached["r"])
    check("envelope values identical (bit-for-bit)", env_fresh["e"] == env_cached["e"])
    check("frame count identical", env_fresh["used"] == env_cached["used"])


def _synth_frame(h, w, seed, falloff=0.4):
    """A float export (enc_f all zeros -> no clip mask) with a centred radial
    falloff, a little noise and a dark holder border."""
    import numpy as np
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    rad = np.hypot(xx - cx, yy - cy) / np.hypot(cx, cy)
    base = (1.0 - falloff * rad ** 2) * (0.8 + 0.1 * seed)
    lin = np.repeat((base + rng.normal(0, 0.002, base.shape))[:, :, None], 3, axis=2)
    lin[:6, :] = 0.0; lin[-6:, :] = 0.0
    lin[:, :6] = 0.0; lin[:, -6:] = 0.0
    return np.zeros_like(lin), lin


def _with_frames(frames, fn):
    """Run fn() with load_frame serving `frames` {basename: (enc, lin)}."""
    orig_lf, orig_exif = an.load_frame, an.read_exif_fallback
    an.load_frame = lambda p, vig=None: frames[os.path.basename(p)]
    an.read_exif_fallback = lambda p: {}
    try:
        return fn()
    finally:
        an.load_frame, an.read_exif_fallback = orig_lf, orig_exif


def test_near_size_frames_pooled():
    """A film scanner crops each frame itself, so its frames differ by a pixel
    or two (roll 2208-1: 17 sizes in 38 frames). The envelope used to pool only
    frames of the FIRST frame's exact size -> 1 frame -> "too few frames" -> the
    camera rig's default vignette. Near sizes (VIG_SHAPE_TOL) are now resampled
    onto the most common size; a frame of another size (portrait) stays out."""
    print("near-size frames pooled into one envelope (no TIFFs):")
    frames = {"a.tif": _synth_frame(120, 160, 1), "b.tif": _synth_frame(122, 160, 2),
              "c.tif": _synth_frame(120, 160, 3), "d.tif": _synth_frame(119, 161, 4),
              "p.tif": _synth_frame(160, 120, 5)}       # portrait: another size
    env = _with_frames(frames, lambda: an.vignette_envelope(list(frames), {}))
    check("the 4 near-size frames pooled, the portrait one left out",
          env["used"] == 4, f"used={env['used']} reason={env.get('reason')}")
    params, info = an.fit_vignette_profile(env["r"], env["e"], env["used"])
    check("the shared falloff is found", params is not None, str(info.get("reason")))
    # one size: every frame folds as it is (no resampling: what it always did)
    same = {k: _synth_frame(120, 160, i) for i, k in enumerate(("a.tif", "b.tif"), 1)}
    env1 = _with_frames(same, lambda: an.vignette_envelope(list(same), {}))
    import numpy as np
    check("one-size roll pools every frame", env1["used"] == 2)
    a = np.arange(12.0).reshape(3, 4)
    a[0, 0] = -np.inf
    check("resampling onto the same grid is the identity",
          np.array_equal(an._resample_nearest(a, a.shape), a))
    check("resampling keeps the no-data marks",
          np.isneginf(an._resample_nearest(a, (6, 8))[0, 0]))


def test_fallback_camera_vs_scanner():
    """A failed / negligible fit: a CAMERA scan (a shutter time in the EXIF) gets
    the rig's DEFAULT_VIGNETTE, as before; a film scanner's roll (no shutter
    time) gets NO correction — its envelope is flat (roll 2208-1: within 1% to
    r=0.86) and the rig's ~30% corner falloff darkened its corners and made the
    NN crop trim 11 of 38 frames 5–13%."""
    print("vignette fallback: camera scan vs film scanner:")
    orig = an.read_exif_fallback
    an.read_exif_fallback = lambda p: {}
    try:
        cam = an.camera_scan(["x/a.tif", "x/b.tif"],
                             {"a": {"exposure_s": 0.0}, "b": {"exposure_s": 0.01}})
        scan = an.camera_scan(["x/a.tif", "x/b.tif"],
                              {"a": {"exposure_s": 0.0}, "b": {"exposure_s": None}})
        none = an.camera_scan(["x/a.tif"], {})
    finally:
        an.read_exif_fallback = orig
    check("a shutter time on any frame = camera scan", cam)
    check("no shutter time anywhere = not a camera scan", not scan and not none)

    # the scanner roll's flat envelope (captured, 2208-1) fits as negligible
    r = [(k + 0.5) / 18 for k in range(18)]
    e = [0.5304, 0.5259, 0.5318, 0.5322, 0.5322, 0.5382, 0.5371, 0.5340, 0.5347,
         0.5338, 0.5353, 0.5334, 0.5322, 0.5308, 0.5307, 0.5314, 0.8036, 0.9996]
    params, info = an.fit_vignette_profile(r, e, 34)
    check("a flat scanner envelope fits as negligible",
          params is None and info.get("reason") == "vignette negligible",
          str(info.get("reason")))
    v_cam, i_cam, _ = an.vignette_fallback(info, camera=True)
    v_scan, i_scan, line = an.vignette_fallback(info, camera=False)
    check("camera scan: the rig's default vignette",
          v_cam == an.DEFAULT_VIGNETTE and i_cam["default"] is True)
    check("film scanner: no correction",
          v_scan is None and i_scan["default"] is False and i_scan["no_camera"],
          str(v_scan))
    check("the log says why", "no shutter time" in line, line)
    check("the fit's reason is kept", i_scan["fit_reason"] == "vignette negligible")


def main():
    test_reference_roll_unchanged()
    test_central_dip_roll_now_corrected()
    test_corner_leak_tail_still_cut()
    test_holder_jump_tail_cut()
    test_frame_cache_envelope_identical()
    test_near_size_frames_pooled()
    test_fallback_camera_vs_scanner()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        sys.exit(1)
    print("ALL VIGNETTE TESTS PASSED")


if __name__ == "__main__":
    main()
