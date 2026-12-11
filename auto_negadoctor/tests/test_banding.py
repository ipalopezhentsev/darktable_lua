"""Scanner banding (banding.py), fixture-free: a synthetic scanner roll — a scene
with its own sharp lines, a gain stripe at one place of the "sensor" (the
scanner crops each frame a little differently), a frame turned 180°, two
portrait frames, a frame where the stripe "healed" — written as 16-bit TIFF
scanner files + downscaled exports.

  * detection: the roll's consensus finds the stripe (not the scene's lines),
    every frame's position to a fraction of a pixel and its strength; the
    healed frame gets nothing; a roll with scene lines only finds nothing; a
    busy scene beside the stripe on most of a frame's rows doesn't pull its
    position or strength (the smooth rows decide; self-tested); a
    source file that can't be the export's (another shape, or smaller — a
    raw's embedded thumbnail) is skipped; auto_negadoctor.scanner_banding
    (source_paths.txt, a roll without orientation_state.txt, the corrected
    decodes, the cache);
  * resolution invariance: the same roll at twice the size -> twice the
    positions, the same strengths;
  * the mask design is PIXEL-EXACT in darktable's rasterizer model (banding.
    covered: path.c's rule, measured through darktable-cli) for all 8 flips:
    the drawn mask = the quantized target, so the corrected file is flat to
    1/(2*LEVELS) of the stripe; at half scale it stays close;
  * the encoders: exposure params, blend params (mask id), the forms (group
    members exist, parents, counts, names, the rectangles' coordinates), the
    results lines; apply_lin (the debug UI's preview) flattens an export;
  * darktable-cli (SKIPPED when absent, or with NEGA_SKIP_DARKTABLE_CLI=1): the
    designed exposure + mask rendered by darktable flattens the stripe at full
    resolution (as scanned and turned counter-clockwise = mirrored) and at
    half size.

Run: uv run python tests/test_banding.py
"""
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
PKG = TESTS_DIR.parent
sys.path.insert(0, str(PKG))
sys.path.insert(1, str(PKG.parent))        # the repo root: common/
import banding  # noqa: E402
from common import orientation as ori  # noqa: E402

DT_BIN = Path(os.environ.get("DARKTABLE_BIN", r"C:/Program Files/darktable/bin"))
DT_CLI = DT_BIN / "darktable-cli.exe"
FAILURES = []

BAND_U = 0.674          # where the "sensor" stripe sits (landscape, as scanned)
EXPORT_SCALE = 0.57     # the analysis export vs the scanner file


def check(name, cond, detail=""):
    detail = str(detail) if detail is not None else ""
    cond = bool(cond)
    line = f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else "")
    print(line.encode("ascii", "backslashreplace").decode())
    if not cond:
        FAILURES.append(name)


# ---------------------------------------------------------------------------
# A synthetic scanner roll
# ---------------------------------------------------------------------------

def stripe(x_frac):
    """The stripe's ratio - 1 at an offset (fraction of the long side): an
    asymmetric ~0.55%-wide plateau with a ramp on each side (2208-1's shape,
    roughly), 7% at its top."""
    x = np.asarray(x_frac) * 3516.0            # in 2208-1's pixels
    up = np.clip((x + 10.0) / 4.0, 0.0, 1.0)
    down = np.clip((9.0 - x) / 5.0, 0.0, 1.0)
    return 0.07 * up * down * (0.9 + 0.1 * np.clip((x + 10) / 19, 0, 1))


def scene(h, w, rng):
    """A scene: smooth light + texture + a few sharp lines of its own."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    s = 0.25 + 0.15 * np.sin(xx / w * rng.uniform(2, 5) + rng.uniform(0, 6)) \
        * np.cos(yy / h * rng.uniform(1, 4) + rng.uniform(0, 6))
    s += 0.02 * cv2.GaussianBlur(rng.standard_normal((h, w)), (0, 0), 3)
    for _i in range(4):                              # scene lines, anywhere
        c = rng.integers(int(0.05 * w), int(0.95 * w))
        r0, r1 = sorted(rng.integers(0, h, 2))
        s[r0:r1, c:c + rng.integers(2, 6)] *= rng.uniform(1.05, 1.3)
    s += 0.004 * rng.standard_normal((h, w))         # grain
    return np.clip(s, 0.05, 0.9)


def _resample_matrix(n, ne, s):
    """darktable's downscale along one axis (interpolation.c): output pixel i is
    centred on input index i / s, lanczos3 in output-pixel units."""
    c = np.arange(ne) / s
    j = np.arange(n)
    wgt = banding._lanczos3((j[None, :] - c[:, None]) * s)
    return wgt / wgt.sum(axis=1, keepdims=True)


def dt_export(rgb, max_width):
    """An export the way auto_negadoctor.lua asks darktable for one: max_width =
    the target, max_height = floor(h * max_width / w); darktable's scale = the
    smaller ratio, size = floor(scale * size) (imageio.c), lanczos3."""
    h, w = rgb.shape[:2]
    max_height = math.floor(h * (max_width / w))
    s = min(max_width / w, max_height / h)
    ew, eh = math.floor(s * w), math.floor(s * h)
    mx, my = _resample_matrix(w, ew, s), _resample_matrix(h, eh, s)
    out = np.einsum("ij,jkc->ikc", my, rgb.astype(np.float64))
    out = np.einsum("ij,kjc->kic", mx, out)
    return out.astype(np.float32)


def make_roll(tmp, long_side=1800, seed=7, with_band=True):
    """Scanner files (16-bit TIFF) + exports (float arrays). Returns
    {stem: {"src", "scene" (as scanned), "pos" (true stripe centre, scanner
    px index coords along the long side) | None, "amp", "axis", "export"}}."""
    rng = np.random.default_rng(seed)
    tmp.mkdir(parents=True, exist_ok=True)
    short = int(round(long_side * 0.675))
    frames = {}
    specs = [("f00", 0, 1.0), ("f01", 0, 0.9), ("f02", 0, 1.1), ("f03", 2, 1.0),
             ("f04", 1, 0.95), ("f05", 3, 1.05), ("f06", 0, 0.0), ("f07", 0, 1.0)]
    # kind: 0 landscape, 1 portrait (turned CW), 2 landscape turned 180°,
    # 3 portrait turned CCW; amp 0 = the stripe "healed" on that frame
    for stem, kind, amp in specs:
        n = long_side + int(rng.integers(-12, 13))         # the scanner crops
        sc = scene(short, n, rng)
        pos = BAND_U * n + rng.uniform(-0.004, 0.004) * n    # px index coords
        j = np.arange(n)
        ratio = 1.0 + (amp * stripe((j - pos) / n) if with_band else np.zeros(n))
        img = sc * ratio[None, :]
        truth_pos, axis = pos, "x"
        if kind == 2:
            img, sc = img[::-1, ::-1], sc[::-1, ::-1]
            truth_pos = n - 1 - pos
        elif kind == 1:
            img, sc = np.rot90(img, -1), np.rot90(sc, -1)    # column x -> row x
            axis = "y"
        elif kind == 3:
            img, sc = np.rot90(img, 1), np.rot90(sc, 1)      # column x -> row n-1-x
            axis, truth_pos = "y", n - 1 - pos
        img = np.ascontiguousarray(img)
        rgb = np.stack([img * 0.9, img, img * 0.8], -1)        # neutral stripe
        src = tmp / f"{stem}.tif"
        cv2.imwrite(str(src), np.round(rgb[..., ::-1] * 65535).astype(np.uint16))
        exp = dt_export(rgb, int(round(img.shape[1] * EXPORT_SCALE)))
        frames[stem] = {"src": src, "scene": np.ascontiguousarray(sc),
                        "pos": truth_pos if (with_band and amp > 0) else None,
                        "amp": amp, "axis": axis, "export": exp,
                        "rev": kind in (2, 3)}   # the stripe's shape runs backwards
    return frames


def analyse(frames):
    profiles = {s: banding.frame_profile(f["export"]) for s, f in frames.items()}
    sources = {s: str(f["src"]) for s, f in frames.items()}
    return banding.analyse_roll(profiles, sources, workers=4, log=None)


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

def test_detection(tmp):
    print("detection (synthetic scanner roll)")
    frames = make_roll(tmp / "a")
    per, info = analyse(frames)
    cons = info["consensus"]
    check("one band, found from the exports",
          len(cons) == 1 and abs(cons[0]["fold"] - (1 - BAND_U)) < 0.006
          and cons[0]["sign"] == 1, cons)
    errs, ratios = [], []
    for stem, f in frames.items():
        bl = per.get(stem)
        if f["pos"] is None:
            check(f"{stem}: healed frame gets no correction", not bl, bl)
            continue
        ok = bool(bl) and bl[0]["axis"] == f["axis"]
        if ok:
            # the found position is the template's origin: the stripe's
            # centre + a constant offset, mirrored on a frame that sees the
            # stripe backwards
            errs.append((bl[0]["pos"] - f["pos"]) * (-1 if f["rev"] else 1))
            ratios.append(bl[0]["amp"] / f["amp"])
        check(f"{stem}: found, along {f['axis']}", ok)
    spread = (np.abs(np.array(errs) - np.median(errs)).max() if errs else 99)
    check("positions consistent within 0.3 px", spread < 0.3,
          f"spread {spread:.3f}, offset {np.median(errs) if errs else 0:+.2f}")
    rel = np.array(ratios) / np.median(ratios)     # template scale is arbitrary
    check("each frame's strength (relative to the others) within 6%",
          len(rel) and np.abs(rel - 1).max() < 0.06, np.round(rel, 3))
    # the corrected scanner file is flat: the stripe's gain over the scene
    worst = 0.0
    for stem, f in frames.items():
        if not per.get(stem):
            continue
        r = flat_residual(f, per[stem])
        worst = max(worst, r)
        print(f"    {stem}: amp {per[stem][0]['amp']:.3f} (true {f['amp']}), residual max {r:.4f}")
    check("corrected files flat within 0.8% (stripe 7%)", worst < 0.008, f"{worst:.4f}")
    return frames, per


def flat_residual(f, bands):
    """The band left in frame f's scanner file after the designed correction:
    max |median over rows of (corrected / the scene alone) - 1| around it."""
    band = bands[0]
    des = banding.design(bands, flip_code=0, seed=1)
    g_ext = 2.0 ** des["ev"]
    m = banding.raster(des["slabs"][0], band["n"], 0, band["axis"])
    gain = 1.0 + (g_ext - 1.0) * m
    img = cv2.imread(str(f["src"]), cv2.IMREAD_UNCHANGED)[..., 1] / 65535.0
    if band["axis"] == "y":
        img, sc = img.T, f["scene"].T
    else:
        sc = f["scene"]
    fixed = img * gain[None, :len(img[0])]
    c = int(round(band["pos"]))
    cols = slice(c - 15, c + 16)
    return float(np.abs(np.median(fixed[:, cols] / sc[:, cols], axis=0) - 1).max())


def test_no_band(tmp):
    print("a roll without a stripe")
    frames = make_roll(tmp / "nb", seed=11, with_band=False)
    per, info = analyse(frames)
    check("scene lines make no band", not per and not info["consensus"], info["consensus"])


def _busy(sc, pos, frac, rng):
    """A busy scene right beside the stripe (2208-1 raw0011's trees, raw0014's
    wall edge): from 2 px past its centre to 3% of the long side, brighter by
    ~12% with a texture of its own, on the last `frac` of the rows."""
    h, n = sc.shape
    x = np.arange(n) - pos
    tex = cv2.GaussianBlur(rng.standard_normal((h, n)), (0, 0), 2.5)
    tex /= tex.std()
    zone = ((x > 2) & (x < 0.03 * n)).astype(np.float64)
    rows = np.zeros(h)
    rows[int(h * (1 - frac)):] = 1.0
    return sc * (1.0 + rows[:, None] * zone[None, :] * (0.12 + 0.08 * tex))


def test_busy_scene(tmp):
    """A scene beside the stripe on most of a frame's rows pulls a profile
    taken over ALL rows off the stripe (2208-1: raw0011 by 0.14%, raw0014 by
    0.08% of the long side, a two-tone line left in a sky and on a wall). The
    band is judged on the smooth rows (banding._clean_rows) and found again
    there (relocate). Self-test: with every row counted the same frame is off
    by pixels."""
    print("a busy scene beside the stripe on 75% of one frame's rows")
    frames = make_roll(tmp / "busy")
    f = frames["f00"]                                   # landscape, as scanned
    n = f["scene"].shape[1]
    sc = _busy(f["scene"], f["pos"], 0.75, np.random.default_rng(99))
    img = sc * (1.0 + f["amp"] * stripe((np.arange(n) - f["pos"]) / n))[None, :]
    rgb = np.stack([img * 0.9, img, img * 0.8], -1)
    cv2.imwrite(str(f["src"]), np.round(rgb[..., ::-1] * 65535).astype(np.uint16))
    f["export"], f["scene"] = dt_export(rgb, int(round(n * EXPORT_SCALE))), sc

    def off(per):
        """f00's position against the other frames' (the found position is the
        template's origin: a constant offset from the truth) + the band its
        correction leaves (on every row, the busy ones too)."""
        err = {s: (per[s][0]["pos"] - g["pos"]) * (-1 if g["rev"] else 1)
               for s, g in frames.items() if g["pos"] is not None and per.get(s)}
        if "f00" not in err:
            return 99.0, 99.0
        others = [err[s] for s in err if s != "f00"]
        return err["f00"] - float(np.median(others)), flat_residual(f, per["f00"])

    d_pos, left = off(analyse(frames)[0])
    check("position as on the other frames (within 0.5 px)", abs(d_pos) < 0.5, f"{d_pos:+.2f}")
    check("its file flat within 0.8% (stripe 7%)", left < 0.008, f"{left:.4f}")
    saved = banding._clean_rows
    banding._clean_rows = lambda xs, rel, n, m: np.ones(rel.shape[0], dtype=bool)
    try:
        a_pos, a_left = off(analyse(frames)[0])
    finally:
        banding._clean_rows = saved
    check("self-test: with every row counted it is off", abs(a_pos) > 2 and a_left > 0.02,
          f"{a_pos:+.2f} px, {a_left:.4f} left")


def test_wrong_source(tmp, frames):
    """A source that can't be the file the export was made from — e.g. a raw's
    small embedded thumbnail, which OpenCV reads from a NEF — is skipped."""
    print("a scanner file that isn't the export's")
    d = tmp / "wrong"
    d.mkdir()
    sources = {s: str(f["src"]) for s, f in frames.items()}
    full = cv2.imread(sources["f00"], cv2.IMREAD_UNCHANGED)
    thumb = d / "thumb.tif"                               # same shape, tiny
    cv2.imwrite(str(thumb), cv2.resize(full, (full.shape[1] // 12, full.shape[0] // 12),
                                       interpolation=cv2.INTER_AREA))
    other = d / "other.tif"                               # another shape (1:1)
    cv2.imwrite(str(other), full[:, :full.shape[0]])
    sources["f00"], sources["f01"] = str(thumb), str(other)
    profiles = {s: banding.frame_profile(f["export"]) for s, f in frames.items()}
    per, info = banding.analyse_roll(profiles, sources, workers=4, log=None)
    sk = info["skipped"]
    check("tiny file skipped (smaller than its export)",
          "f00" not in per and "smaller than its export" in sk.get("f00", ""), sk.get("f00"))
    check("other shape skipped", "f01" not in per and "shape" in sk.get("f01", ""),
          sk.get("f01"))
    check("the other frames still corrected",
          all(s in per for s, f in frames.items() if f["pos"] is not None
              and s not in ("f00", "f01")), sorted(per))
    check("a profile without the short side compares nothing",
          banding.source_mismatch({"n": 100}, {"n": 5, "m": 5, "w": 5, "h": 5}) is None)


def test_scanner_banding(tmp, frames):
    """auto_negadoctor.scanner_banding, the analysis' entry point: the scanner
    files come from source_paths.txt next to the exports, a roll WITHOUT an
    orientation_state.txt works (the export's own peak decides
    export_mirrored), the frames' cached decodes are corrected, and a second
    run is served from the cache with the same result."""
    print("auto_negadoctor.scanner_banding (source_paths.txt, no orientation state)")
    import auto_negadoctor as an
    d = tmp / "an_export"
    d.mkdir()
    (d / "source_paths.txt").write_text(
        "".join(f"{s}|{f['src']}\n" for s, f in frames.items()), encoding="utf-8")

    def frame_dicts():
        out = []
        for s, f in frames.items():
            lin = f["export"]
            out.append({"stem": s, "path": str(d / f"{s}.tif"), "error": None,
                        "_band_profile": banding.frame_profile(lin),
                        "_loaded": (None, lin)})
        return out

    runs = []
    for _i in range(2):
        fr = frame_dicts()
        roll = an.scanner_banding(fr, workers=4)
        runs.append((fr, roll))
    fr, roll = runs[0]
    check("no orientation_state.txt: no crash, one band",
          roll is not None and len(roll["bands"]) == 1, roll and roll["bands"])
    want = sorted(s for s, f in frames.items() if f["pos"] is not None)
    got = sorted(f["stem"] for f in fr if f.get("banding"))
    check("the frames with a stripe get a fix, the healed one doesn't",
          got == want and roll["healed"] == ["f06"], (got, roll["healed"]))
    check("no _band_profile left on the frames",
          all("_band_profile" not in f for f in fr))
    flat = []
    for f in fr:
        if not f.get("banding"):
            continue
        sc = frames[f["stem"]]
        # the export of the scene alone, made exactly as make_roll made the frame's
        exp_scene = dt_export(np.stack([sc["scene"] * 0.9, sc["scene"], sc["scene"] * 0.8], -1),
                              int(round(sc["scene"].shape[1] * EXPORT_SCALE)))
        lum = f["_loaded"][1].mean(axis=2) / exp_scene.mean(axis=2)
        if sc["axis"] == "y":
            lum = lum.T
        u = f["banding"][0]["pos"] / f["banding"][0]["n"]
        if f["banding"][0]["export_mirrored"]:
            u = 1.0 - u
        c = int(round(u * lum.shape[1]))
        flat.append(float(np.abs(np.median(lum[:, c - 8:c + 9], axis=0) - 1).max()))
    check("the cached decodes are corrected (stripe 7%)", flat and max(flat) < 0.012,
          f"max {max(flat):.4f}" if flat else "none")
    fr2, roll2 = runs[1]
    check("a second run (cache) gives the same result",
          roll2 == roll and [f.get("banding") for f in fr2] == [f.get("banding") for f in fr])


def test_resolution(tmp, frames1, per1):
    print("resolution invariance (an exact 2x copy of every scanner file)")
    d = tmp / "x2"
    d.mkdir()
    frames2 = {}
    for stem, f in frames1.items():
        img = cv2.imread(str(f["src"]), cv2.IMREAD_UNCHANGED)
        src = d / f"{stem}.tif"
        cv2.imwrite(str(src), np.repeat(np.repeat(img, 2, axis=0), 2, axis=1))
        frames2[stem] = dict(f, src=src)
    per2, _info = analyse(frames2)
    ok, worst_pos, worst_amp = True, 0.0, 0.0
    for stem in frames1:
        b1, b2 = per1.get(stem), per2.get(stem)
        if not b1 or not b2:
            ok &= (not b1) == (not b2)
            continue
        # pixel j of the 1x file is pixels 2j, 2j+1 at 2x: index 2 * pos + 0.5
        worst_pos = max(worst_pos, abs(b2[0]["pos"] - (2 * b1[0]["pos"] + 0.5)))
        worst_amp = max(worst_amp, abs(b1[0]["amp"] / b2[0]["amp"] - 1))
    check("the same frames corrected at 2x", ok)
    check("positions scale 2x (within 0.6 px at 2x)", worst_pos < 0.6, f"{worst_pos:.3f}")
    check("strengths agree within 3%", worst_amp < 0.03, f"{worst_amp:.4f}")


# ---------------------------------------------------------------------------
# The mask design vs darktable's rasterizer model
# ---------------------------------------------------------------------------

def _band(n=2000, pos=1351.3, axis="x", amp=1.0, sign=1):
    j0 = int(pos - 0.0045 * n) - 1
    j = np.arange(j0, int(pos + 0.0045 * n) + 2)
    b = sign * amp * stripe((j - pos) / n * 1.0)
    return {"axis": axis, "n": n, "w": n, "h": int(n * 0.67), "pos": pos, "amp": amp,
            "j0": j0, "gain": list(1.0 / (1.0 + b)), "sign": sign,
            "ev": math.log2(min(1.0 / (1.0 + b)) if sign > 0 else max(1.0 / (1.0 + b))),
            "fold": 0.3}


def test_design_exact():
    print("mask design vs darktable's rasterizer (all flips)")
    rng = np.random.default_rng(3)
    ok_exact, worst_half = True, 0.0
    for flip in range(8):
        for axis in ("x", "y"):
            for sign in (1, -1):
                n = int(rng.integers(1500, 4000))
                band = _band(n=n, pos=float(rng.uniform(0.3, 0.7)) * n, axis=axis,
                             sign=sign)
                g_ext = (min(band["gain"]) if sign > 0 else max(band["gain"]))
                sl = banding.slabs(band, g_ext, flip)
                shown = banding.raster(sl, band["n"], flip, axis)
                mirrored = banding._mirrored(flip, axis)
                src = shown[::-1] if mirrored else shown      # source pixel order
                want = np.zeros(band["n"])
                m = banding.mask_target(band, g_ext)
                want[band["j0"]:band["j0"] + len(m)] = (
                    np.round(m * banding.LEVELS) / banding.LEVELS)
                ok_exact &= bool(np.allclose(src, want, atol=1e-9))
                # half scale: vs the box average of the exact mask
                half = banding.raster(sl, band["n"], flip, axis, scale=0.5)
                ideal = 1.0 + (g_ext - 1.0) * want
                ideal_sh = ideal[::-1] if mirrored else ideal
                k = min(len(half), band["n"] // 2)
                box = (ideal_sh[0:2 * k:2] + ideal_sh[1:2 * k:2]) / 2
                got = 1.0 + (g_ext - 1.0) * half[:k]
                worst_half = max(worst_half, float(np.max(np.abs(got / box - 1))))
    check("full resolution: drawn mask == quantized target, every flip / axis / sign",
          ok_exact)
    check("half scale within 2% of the box-averaged gain (stripe 7%)",
          worst_half < 0.02, f"{worst_half:.4f}")
    # a one-pixel level run is drawn by the shrunk pair alone
    lo, hi = banding.covered_shrunk(10 - 1.5, 10 + 1.5)
    check("shrunk pair covers a single pixel", (lo, hi) == (10, 10))
    check("plain rule", banding.covered(100.3, 110.6) == (100, 111)
          and banding.covered(200.5, 210.5) == (200, 211)
          and banding.covered(300.2, 300.4) == (300, 301))


def test_encoders():
    print("encoders")
    band = _band()
    des = banding.design([band], flip_code=0, seed=5)
    ev = des["ev"]
    p = struct.unpack("<iffffii", bytes.fromhex(des["exposure"]))
    check("exposure params: manual, black 0, ev, no compensation",
          p[0] == 0 and p[1] == 0.0 and abs(p[2] - ev) < 1e-6 and p[5] == 0 and p[6] == 0)
    raw = banding._ungz(des["blend"])
    check("blend params: drawn mask of the outer group",
          len(raw) == 420 and struct.unpack_from("<I", raw, 0)[0] == 3
          and struct.unpack_from("<i", raw, 24)[0] == des["group"]
          and struct.unpack_from("<I", raw, 4)[0] == 4)
    ids = {f[0]: f for f in des["forms"]}
    check("form ids unique", len(ids) == len(des["forms"]))
    check("outer group last, named", des["forms"][-1][0] == des["group"]
          and des["forms"][-1][3] == banding.MULTI_NAME)
    ok = True
    for fid, typ, nb, name, hexs in des["forms"]:
        ok &= name.startswith(banding.MULTI_NAME)
        data = bytes.fromhex(hexs)
        if typ == banding.MASK_GROUP:
            ok &= len(data) == 16 * nb
            for k in range(nb):
                mid, parent, state, op = struct.unpack_from("<iiif", data, 16 * k)
                ok &= mid in ids and parent == fid and 0 < op <= 1
        else:
            ok &= typ == banding.MASK_PATH and nb == 4 and len(data) == 36 * 4
    check("groups reference existing forms; parents; sizes; names", ok)
    # the plain rectangles sit where the design put them (normalized by n)
    plain = [s for s in des["slabs"][0] if s[0] == "plain"]
    first = [f for f in des["forms"] if f[1] == banding.MASK_PATH][0]
    x0 = struct.unpack_from("<f", bytes.fromhex(first[4]), 0)[0]
    check("rectangle coordinates normalized", abs(x0 - plain[0][1] / band["n"]) < 1e-6,
          (x0, plain[0][1] / band["n"]))
    lines = banding.results_lines("raw0002", des)
    check("results lines", lines[0].startswith("BAND|raw0002|ev=")
          and len(lines) == 1 + len(des["forms"])
          and all(ln.startswith("FORM|raw0002|") for ln in lines[1:])
          and banding.results_lines("x", None) == ["NOBAND|x"])
    check("no bands -> no design", banding.design([], 0) is None)


def test_preview():
    print("the debug UI's preview (apply_lin)")
    n, h = 3516, 2386                            # a 2208-1 scan: exported 1999 x 1357
    band = dict(_band(n=n, pos=2370.4), h=h)
    j = np.arange(n)
    ratio = 1.0 + stripe((j - band["pos"]) / n)
    for mirrored in (False, True):
        img = np.tile((0.3 * ratio)[None, :, None], (h, 1, 3)).astype(np.float32)
        if mirrored:
            img = img[:, ::-1]
        exp = dt_export(img, 2000)
        b = dict(band, export_mirrored=mirrored)
        out = banding.apply_lin(exp, [b])
        r = out[..., 1].mean(axis=0) / 0.3 - 1
        check(f"export flattened ({'mirrored' if mirrored else 'as scanned'}, "
              f"{exp.shape[1]} px)",
              np.abs(r).max() < 0.003, f"before {np.abs(exp[..., 1].mean(0) / 0.3 - 1).max():.4f}"
              f" after {np.abs(r).max():.4f}")
    check("export_scale: darktable's 1999-px export of a 3516-px scan at 2000 "
          "(scale = 1357 / 2386, not 1999 / 3516)",
          abs(banding.export_scale(3516, 2386, 1999, 1357) - 1357 / 2386) < 1e-12
          and exp.shape[:2] == (1357, 1999))
    check("export_mirrored from the base code / the export position",
          banding.export_mirrored({"axis": "x", "pos": 600, "n": 1000}, base_code=2)
          and not banding.export_mirrored({"axis": "x", "pos": 600, "n": 1000}, base_code=1)
          and banding.export_mirrored({"axis": "x", "pos": 600, "n": 1000}, export_u=0.4)
          and not banding.export_mirrored({"axis": "x", "pos": 600, "n": 1000},
                                          export_u=0.6))


# ---------------------------------------------------------------------------
# darktable-cli
# ---------------------------------------------------------------------------

COLORIN_LIN2020 = "gz48eJxjYRgFowABWAbaAaNgwAEAHHQACQ=="
BLEND_DEFAULT = "gz11eJxjYIAACQYYOOHEgAZY0QWAgBGLGANDgz0Ej1Q+dcF/IADRAGpyHQU="


def _li(num, op, params, modv, blend=BLEND_DEFAULT, name="", prio=0):
    return (f'     <rdf:li darktable:num="{num}" darktable:operation="{op}" '
            f'darktable:enabled="1" darktable:modversion="{modv}" '
            f'darktable:params="{params}" darktable:multi_name="{name}" '
            f'darktable:multi_name_hand_edited="1" darktable:multi_priority="{prio}" '
            f'darktable:blendop_version="14" darktable:blendop_params="{blend}"/>')


def _mask_rows(num, forms):
    return [f'     <rdf:li darktable:mask_num="{num}" darktable:mask_id="{fid}" '
            f'darktable:mask_type="{typ}" darktable:mask_name="{name}" '
            f'darktable:mask_version="6" darktable:mask_points="{hexs}" '
            f'darktable:mask_nb="{nb}" darktable:mask_src="0000000000000000"/>'
            for fid, typ, nb, name, hexs in forms]


def band_xmp(des, flip=None):
    """colorin (linear Rec2020) [+ flip] + our exposure with its mask."""
    entries = [_li(0, "colorin", COLORIN_LIN2020, 7)]
    if flip is not None:
        entries.append(_li(1, "flip", struct.pack("<i", flip).hex(), 2))
    num = len(entries)
    entries.append(_li(num, "exposure", des["exposure"], banding.EXPOSURE_MODVERSION,
                       des["blend"], name=banding.MULTI_NAME))
    rows = "\n".join(_mask_rows(num, des["forms"]))
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="XMP Core 4.4.0-Exiv2">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:xmpMM="http://ns.adobe.com/xap/1.0/mm/"
    xmlns:darktable="http://darktable.sf.net/"
   xmpMM:DerivedFrom="stripe.tif"
   darktable:xmp_version="5"
   darktable:raw_params="0"
   darktable:auto_presets_applied="1"
   darktable:history_end="{len(entries)}"
   darktable:iop_order_version="4">
   <darktable:masks_history>
    <rdf:Seq>
{rows}
    </rdf:Seq>
   </darktable:masks_history>
   <darktable:history>
    <rdf:Seq>
{chr(10).join(entries)}
    </rdf:Seq>
   </darktable:history>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
"""


def _render(src, xmp_text, tmp, tag, width=0):
    x = tmp / f"{tag}.xmp"
    x.write_text(xmp_text, encoding="utf-8")
    out = tmp / f"{tag}.tif"
    args = [str(DT_CLI), src.as_posix(), x.as_posix(), out.as_posix()]
    if width:
        args += ["--width", str(width), "--hq", "false"]
    args += ["--icc-type", "LIN_REC2020", "--apply-custom-presets", "0", "--core",
             "--configdir", (tmp / f"cfg_{tag}").as_posix(), "--library", ":memory:",
             "--conf", "plugins/imageio/format/tiff/bpp=32"]
    subprocess.run(args, capture_output=True, text=True, timeout=600)
    if not out.is_file():
        return None
    return cv2.imread(str(out), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64)


def test_darktable_cli(tmp):
    print("darktable-cli")
    if not DT_CLI.is_file() or os.environ.get("NEGA_SKIP_DARKTABLE_CLI") == "1":
        print("  SKIP: darktable-cli not found (or NEGA_SKIP_DARKTABLE_CLI=1)")
        return
    d = tmp / "dt"
    d.mkdir()
    n, h, pos = 2400, 400, 1617.3
    j = np.arange(n)
    ratio = 1.0 + stripe((j - pos) / n)
    flat = 0.4
    img = np.tile((flat * ratio)[None, :, None], (h, 1, 3))
    src = d / "stripe.tif"
    cv2.imwrite(str(src), np.round(img * 65535).astype(np.uint16))
    b = _band(n=n, pos=pos)
    j0 = b["j0"]
    jj = np.arange(j0, j0 + len(b["gain"]))
    b["gain"] = list(1.0 / (1.0 + stripe((jj - pos) / n)))
    for flip, width in ((None, 0), (ori.CCW, 0), (None, n // 2)):
        des = banding.design([b], flip_code=flip or 0, seed=2)
        out = _render(src, band_xmp(des, flip), d, f"f{flip}_{width}", width)
        tag = (f"flip {flip}" if flip is not None else "as scanned") + (
            f", {width} px wide" if width else ", full resolution")
        if out is None:
            check(f"darktable rendered ({tag})", False)
            continue
        lum = out.mean(axis=2)
        prof = np.median(lum, axis=1 if flip in (ori.CCW, ori.CW) else 0)
        r = prof / np.median(prof) - 1
        before = 0.07
        check(f"stripe flattened ({tag})",
              np.abs(r).max() < (0.004 if not width else 0.008),
              f"{before:.3f} -> max {np.abs(r).max():.4f}")


def main():
    tmp = Path(tempfile.mkdtemp(prefix="band_test_"))
    try:
        frames, per = test_detection(tmp)
        test_no_band(tmp)
        test_busy_scene(tmp)
        test_wrong_source(tmp, frames)
        test_scanner_banding(tmp, frames)
        test_resolution(tmp, frames, per)
        test_design_exact()
        test_encoders()
        test_preview()
        test_darktable_cli(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        sys.exit(1)
    print("ALL PASSED")


if __name__ == "__main__":
    main()
