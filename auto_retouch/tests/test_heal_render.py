"""heal_render: our re-implementation of darktable's retouch HEAL — the
renderer behind the outcome-based ground truth (a brush set is judged by the
picture it heals to).

  * synthetic (always runs): a speck on a linear gradient heals to the exact
    background; the heal is linear (gray of the colour heal == heal of the
    gray); a zero offset heals nothing (darktable skips it); a spot at the frame
    edge stays inside the frame; the float32 offset truncation; a stroke.
  * darktable-cli (SKIPPED when absent, or NEGA_SKIP_DARKTABLE_CLI=1), on a PNG
    so darktable heals the very values we see:
      - the MASK: a CLONE (algo 1) from a white half into a black one reads
        darktable's brush raster back; ours (DT_GRID_SHIFT / DT_GRID_SHRINK)
        must cover the same pixels but for a few on the boundary;
      - the HEAL: on a textured probe, given darktable's own mask per spot, our
        heal == darktable's to 8-bit rounding; with our modelled mask, the
        difference stays a small fraction of what the heal changes.

Run: uv run python tests/test_heal_render.py
"""
import copy
import os
import shutil
import struct
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

TESTS = Path(__file__).resolve().parent
PKG = TESTS.parent
REPO = PKG.parent
sys.path[:0] = [str(PKG), str(TESTS), str(REPO / "auto_negadoctor" / "tests"), str(REPO)]

import detect_dust                                                  # noqa: E402
import heal_render as hr                                            # noqa: E402
from test_import_retouch import _history_entry, _mask_entries_xml   # noqa: E402
from test_orientation import DT_CLI, _render, check, xmp_doc, FAILURES   # noqa: E402

W, H = 400, 300
# dots on the left half, each healed from 200 px to the right; fractional
# centres on purpose (the raster and the offset truncation depend on them)
DOTS = [(40.0, 40.0, 5.0), (100.3, 40.7, 5.0), (40.5, 120.5, 6.0), (100.0, 120.0, 5.41),
        (40.25, 200.75, 3.0), (100.6, 200.2, 8.0), (150.0, 60.0, 2.0), (150.5, 150.5, 4.5)]
STROKE = {"kind": "stroke", "path": [[20.0, 260.0], [60.0, 250.0], [110.0, 275.0], [160.0, 262.0]],
          "brush_radius_px": 3.0, "src_cx": 220.0, "src_cy": 260.0}


def probe_spots():
    spots = [{"cx": cx, "cy": cy, "brush_radius_px": r, "src_cx": cx + 200, "src_cy": cy}
             for cx, cy, r in DOTS]
    return spots + [copy.deepcopy(STROKE)]


# ---------------------------------------------------------------- synthetic

def test_synthetic():
    print("synthetic heals")
    yy, xx = np.mgrid[0:120, 0:160].astype(np.float32)
    bg = 30 + 0.8 * xx + 0.5 * yy
    img = bg.copy()
    cv2.circle(img, (60, 50), 3, 250.0, -1)
    spot = {"cx": 60.0, "cy": 50.0, "brush_radius_px": 6.0, "src_cx": 90.0, "src_cy": 50.0}
    out = hr.heal_spots(img, [spot])
    err = float(np.abs(out - bg)[40:61, 50:71].max())
    check("a speck on a linear gradient heals to the exact background", err < 1e-3,
          f"max |healed - background| {err:.2g}")
    check("pixels outside the mask are untouched",
          float(np.abs(out - img)[:, 80:].max()) == 0.0)

    rng = np.random.default_rng(1)
    col = rng.uniform(0, 255, (120, 160, 3)).astype(np.float32)
    wts = np.array([0.299, 0.587, 0.114], np.float32)
    g_of_heal = hr.heal_spots(col, [spot]) @ wts
    heal_of_g = hr.heal_spots(col @ wts, [spot])
    d = float(np.abs(g_of_heal - heal_of_g).max())
    check("linear: gray of the colour heal == heal of the gray", d < 1e-2, f"max {d:.2g}")

    same = dict(spot, src_cx=60.4, src_cy=50.2)
    check("a source within the same pixel heals nothing (darktable skips offset 0)",
          float(np.abs(hr.heal_spots(img, [same]) - img).max()) == 0.0)

    edge = {"cx": 2.0, "cy": 118.0, "brush_radius_px": 6.0, "src_cx": 30.0, "src_cy": 100.0}
    win = hr.heal_one(img.copy(), edge)
    check("a spot at the frame edge is clipped to the frame",
          win is not None and win[0] == 0 and win[1] + win[2].shape[0] <= 120)

    _c, _r, off = hr.spot_geometry({"cx": 100.3, "cy": 40.7, "brush_radius_px": 5.0,
                                    "src_cx": 300.3, "src_cy": 40.7}, W, H)
    check("offset truncated the float32 way (darktable heals that one from 199 px)",
          off == (199, 0), off)

    line = bg.copy()
    pts = [(20, 90), (60, 80), (110, 100)]
    for x, y in hr._bezier_samples(pts, 0.5):       # a thread along darktable's curve
        cv2.circle(line, (int(round(x)), int(round(y))), 1, 250.0, -1)
    st = {"kind": "stroke", "path": [list(p) for p in pts], "brush_radius_px": 3.5,
          "src_cx": 20.0, "src_cy": 60.0}
    healed = hr.heal_spots(line, [st])
    left = float(np.abs(healed - bg)[70:110, 15:115].max())
    check("a stroke heals the line along its curve", left < 1.0, f"max left {left:.2f}")


# ---------------------------------------------------------------- darktable-cli

def _xmp(spots, algo):
    x = detect_dust.generate_xmp_data_for_spots(copy.deepcopy(spots), W, H)
    if algo != detect_dust.RETOUCH_ALGO_HEAL:
        import base64
        import zlib
        raw = bytearray(zlib.decompress(base64.b64decode(x["retouch_params"][4:])))
        for i in range(len(spots)):
            struct.pack_into("<i", raw, i * 44 + 8, algo)        # per-form algorithm
        struct.pack_into("<i", raw, detect_dust.MAX_FORMS * 44, algo)
        x["retouch_params"] = detect_dust.dt_xmp_encode(bytes(raw))
    doc = xmp_doc([_history_entry(0, x["retouch_params"], x["blendop_params"], 0, "film dust")])
    return doc.replace("<rdf:Seq/>", "<rdf:Seq>\n" + _mask_entries_xml(x, 0) + "\n    </rdf:Seq>", 1)


def _window(spot, grow=3):
    c, r, _off = hr.spot_geometry(spot, W, H)
    return hr.mask_window(c, r + grow, W, H)


def test_darktable_cli():
    print("darktable-cli renders")
    if not DT_CLI.is_file() or os.environ.get("NEGA_SKIP_DARKTABLE_CLI") == "1":
        print("  SKIP: darktable-cli not found (or NEGA_SKIP_DARKTABLE_CLI=1)")
        return
    spots = probe_spots()
    tmp = Path(tempfile.mkdtemp(prefix="heal_render_dtcli_"))
    try:
        # the MASK: clone from white into black -> darktable's raster
        bw = np.zeros((H, W, 3), np.uint8)
        bw[:, W // 2:] = 255
        Image.fromarray(bw).save(tmp / "probe.png")
        r = _render(tmp / "probe.png", _xmp(spots, 1), tmp, "clone")
        if r is None:
            check("darktable-cli rendered the clone probe", False)
            return
        dt_mask = r[:, :, 0] > 127
        dt_mask[:, W // 2:] = False
        ours = np.zeros_like(dt_mask)
        for s in spots:
            c, rad, _o = hr.spot_geometry(s, W, H)
            x0, y0, m = hr.mask_window(c, rad, W, H)
            ours[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] |= m
        vals = np.unique(r[:, :W // 2, 0])
        check("darktable's mask of a hard brush is all-or-nothing",
              set(vals.tolist()) <= {0.0, 255.0}, vals.tolist()[:8])
        miss = int((ours ^ dt_mask).sum())
        check("our raster == darktable's but for boundary pixels",
              miss <= 0.08 * dt_mask.sum(), f"{miss} of {int(dt_mask.sum())} px differ")
        worst = 0.0
        for s in spots:
            x0, y0, m = _window(s)
            sl = (slice(y0, y0 + m.shape[0]), slice(x0, x0 + m.shape[1]))
            a, b = np.argwhere(dt_mask[sl]), np.argwhere(ours[sl])
            worst = max(worst, float(np.abs(a.mean(0) - b.mean(0)).max()))
        check("... and sits where darktable's does", worst < 0.4,
              f"worst centroid gap {worst:.2f} px")

        # the HEAL on a textured probe
        rng = np.random.default_rng(3)
        f = cv2.GaussianBlur(rng.normal(0, 1, (H, W, 3)).astype(np.float32), (0, 0), 6)
        f = (f - f.min()) / (f.max() - f.min())
        xx = np.arange(W)[None, :, None]
        img = np.clip(40 + 150 * f + 30 * np.sin(xx / 9.0) + rng.normal(0, 4, (H, W, 3)),
                      0, 255).astype(np.uint8)
        for cx, cy, rad in DOTS:
            cv2.circle(img, (int(cx), int(cy)), max(1, int(rad * 0.5)), (250, 250, 250), -1)
        Image.fromarray(img).save(tmp / "probe.png")
        dt = _render(tmp / "probe.png", _xmp(spots, detect_dust.RETOUCH_ALGO_HEAL), tmp, "heal")
        if dt is None:
            check("darktable-cli rendered the heal probe", False)
            return
        base = img.astype(np.float32)
        with_dt_mask, modelled = base.copy(), base.copy()
        for s in spots:
            x0, y0, m = _window(s)
            hr.heal_one(with_dt_mask, s,
                        mask_win=(x0, y0, dt_mask[y0:y0 + m.shape[0], x0:x0 + m.shape[1]].copy()))
            hr.heal_one(modelled, s)
        e1 = float(np.abs(dt - with_dt_mask).max())
        check("given darktable's mask, our heal == darktable's (8-bit rounding)", e1 <= 1.0,
              f"max |diff| {e1}")
        eff = np.abs(dt - base).max(-1) > 0.5
        effect = float(np.abs(dt - base)[eff].mean())
        e2 = float(np.abs(dt - modelled)[eff].mean())
        check("with our modelled mask the healed picture stays close",
              e2 <= 0.15 * effect, f"mean |diff| {e2:.2f} where the heal changed {effect:.1f}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    test_synthetic()
    test_darktable_cli()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        sys.exit(1)
    print("ALL PASS")


if __name__ == "__main__":
    main()
