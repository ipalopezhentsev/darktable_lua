"""Resolution-invariance guardrail.

The detection pipeline is designed to be resolution-independent: every
size-dependent constant is a fraction of the frame dimension (a *_FRAC),
turned into pixels with `int(round(w * FRAC))`. This test exists so that the
NEXT feature can't quietly reintroduce a raw, export-resolution-tied pixel
constant (the bug fixed 2026-06-13).

It feeds the detectors a frame at size W and a pixel-exact 2x copy of the SAME
frame, and asserts every output margin scales ~2x. Because it checks SCALING
(not absolute values), threshold tuning doesn't break it — only a constant that
fails to scale with resolution does. Fixture-free, so it always runs.

Run: uv run python auto_negadoctor/tests/test_resolution_invariance.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import auto_negadoctor as an

# margins may differ from an exact 2x by a couple px (rounding of each
# fraction*width plus the +pad); a real absolute-pixel constant breaks it by more
TOL_PX = 2

DMIN = np.array([1.0, 0.5, 0.4], dtype=np.float32)   # orange film base (linear)


def _synthetic_frame(w, h, border, rebate):
    """Linear-RGB frame engineered to exercise the holder-border detector and
    the film-base rect: a dark holder border on all sides, a film-rebate strip
    (base color) just inside the right border, and denser 'scene' content
    filling the rest. Returns (h, w, 3) float32."""
    lin = np.full((h, w, 3), 0.20, dtype=np.float32)        # gray content (dense)
    lin[:, w - border - rebate:w - border] = DMIN            # right rebate = base
    lin[:border, :] = 0.001                                  # top holder
    lin[h - border:, :] = 0.001                              # bottom holder
    lin[:, :border] = 0.001                                  # left holder
    lin[:, w - border:] = 0.001                              # right holder
    return lin


def _upscale_2x(lin):
    """Pixel-exact 2x (each pixel -> 2x2 block); no resampling, so any
    deviation from 2x scaling in the output comes purely from the code."""
    return np.repeat(np.repeat(lin, 2, axis=0), 2, axis=1)


def _check(name, m1, m2, results):
    """Assert each of the 4 margins in m2 is ~2x the matching one in m1."""
    for i, edge in enumerate(("left", "top", "right", "bottom")):
        expected = m1[i] * 2
        ok = abs(m2[i] - expected) <= TOL_PX
        results.append(ok)
        flag = "PASS" if ok else "FAIL"
        print(f"  [{flag}] {name} {edge}: {m1[i]} -> {m2[i]} (expect ~{expected})")


def main():
    results = []

    print("no REF_WIDTH / _px leftovers (constants must be pure ratios):")
    leftovers = [n for n in ("REF_WIDTH", "_px") if hasattr(an, n)]
    ok = not leftovers
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] auto_negadoctor exposes no "
          f"{leftovers or 'REF_WIDTH/_px'}")

    lin = _synthetic_frame(480, 320, border=16, rebate=24)
    lin2 = _upscale_2x(lin)

    b1, b2 = an.detect_dark_border(lin), an.detect_dark_border(lin2)

    # guard against a vacuous test: the detector must actually find margins
    nonzero = sum(b1) > 0
    results.append(nonzero)
    print(f"\n  [{'PASS' if nonzero else 'FAIL'}] detector produced non-zero "
          f"margins (border={b1})")

    print("\ndetect_dark_border (the vignette's holder mask) scales 2x:")
    _check("border", b1, b2, results)

    # The NN crop + NN film base have their own 2x checks (test_crop_nn /
    # test_film_base_nn). What stays here: the film-base display rect on the
    # winner frame (film_base_nn.largest_mask_rect over the base-coloured mask —
    # the rect a later ground-truth session re-measures). The rebate strip is
    # the rectangle; it must scale ~2x and its area FRACTION must stay constant.
    import film_base_nn as fbn
    m1 = np.all(lin == DMIN, axis=2)
    m2 = np.all(lin2 == DMIN, axis=2)
    r1, r2 = fbn.largest_mask_rect(m1), fbn.largest_mask_rect(m2)
    found = bool(r1) and bool(r2)
    results.append(found)
    print(f"\n  [{'PASS' if found else 'FAIL'}] film-base rectangle found at both "
          f"resolutions")
    if found:
        (rect1, af1), (rect2, af2) = r1, r2
        # located on a COARSE grid (cell = RECT_STRIDE_FRAC of width), so each
        # edge can shift by up to ~one coarse cell at 2x — a quantization, not a
        # resolution-tied constant; area_frac below is the strong invariance proof
        base_tol = 2 * max(int(round(960 * fbn.RECT_STRIDE_FRAC)), 1)
        print(f"largest_mask_rect scales 2x (+/-{base_tol}px coarse-grid):")
        for i, edge in enumerate(("x", "y", "w", "h")):
            expected = rect1[i] * 2
            ok = abs(rect2[i] - expected) <= base_tol
            results.append(ok)
            print(f"  [{'PASS' if ok else 'FAIL'}] base {edge}: {rect1[i]} -> "
                  f"{rect2[i]} (expect ~{expected})")
        af_ok = abs(af1 - af2) <= 0.01
        results.append(af_ok)
        print(f"  [{'PASS' if af_ok else 'FAIL'}] base area_frac stable: "
              f"{af1:.4f} -> {af2:.4f} (frame fraction, must not change with "
              f"resolution)")

    print()
    if all(results):
        print("ALL CHECKS PASSED")
        return 0
    print(f"FAILED ({results.count(False)}/{len(results)} checks) - a detection "
          "constant is tied to absolute resolution; make it a fraction of the "
          "frame dimension applied as int(round(w * FRAC)).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
