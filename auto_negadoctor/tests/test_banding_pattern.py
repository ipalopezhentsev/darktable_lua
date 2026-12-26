"""Scanner banding, part 2 — the roll's FAINT column pattern (banding_pattern.py,
specs/12 "Faint bands"), fixture-free: a synthetic scanner roll whose frames
carry the main stripe (banding.py anchors the pattern on it) plus a faint
per-channel gain pattern at fixed SENSOR columns (each frame cropped a little
differently by the scanner, its strength varying, a frame turned 180°, a
portrait frame) and two OFFSET columns (an amount added to one column of one
channel: blue +0.004, green -0.003), written as 16-bit TIFF scanner files +
downscaled exports.

  * recovery: every frame's correction matches the pattern it carries (at the
    widths the model corrects — below HP_FRAC of the long side), the leftover
    a fraction of it, at full strength (not shrunk); a roll WITHOUT a pattern
    gets (almost) nothing — no noise sold as bands — and no frame is moved;
  * offset columns: exactly the two planted are found (channel, sign), on
    every frame at the right file column (turned + portrait frames too), the
    amounts within 25%; on the scanner file the row factors (OFF_ROWS blocks,
    stretched as darktable stretches the mask file) leave < 35% of the error;
    the preview matches the export of the corrected file there (also with the
    rows running the other way: rows_mirrored);
  * registration: the scanner crops whole sensor pixels — a frame whose main
    stripe was measured more than half a pixel off is moved back onto the
    roll's sensor grid by its narrow bands;
  * resolution invariance: an exact 2x copy of every scanner file -> the same
    correction, per file column pair;
  * the encoders: corr round trip, the gain field (cut-only per channel, max
    1; strength 2 doubles the log gain; offset columns as OFF_ROWS row factors,
    none at strength 0), the mask file (PFM header, n x 2 / 2 x n, n x OFF_ROWS
    / OFF_ROWS x n with offset columns, the per-channel mask = (1 - g) /
    (1 - g_min), its name = its content's hash), rasterfile params (mode +
    folder + name), the raster blend (mask mode, channel blend, source
    "rasterfile"), the results lines, design() at strength 0 / 1 / 2;
  * the preview: banding.apply_lin applies a band's pattern to an export (the
    scanner file's lanczos3 resampling at darktable's scale, export_scale,
    turned + mirrored frames) — the export of a patterned file comes out as the
    export of the clean one (< 3% of the pattern left);
  * auto_negadoctor.scanner_banding attaches the pattern to each corrected
    frame's first band and reports it in the roll summary (cached).

darktable's own rendering of the mask files is tested in test_lua_plugin.py
(test_banding_darktable: the Lua's XMP through darktable-cli — the main stripe,
a pattern and an offset column, landscape + portrait).

Run: uv run python tests/test_banding_pattern.py
"""
import math
import shutil
import struct
import sys
import tempfile
import zlib
import base64
from pathlib import Path

import cv2
import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
PKG = TESTS_DIR.parent
sys.path.insert(0, str(PKG))
sys.path.insert(1, str(PKG.parent))        # the repo root: common/
sys.path.insert(2, str(TESTS_DIR))
import banding  # noqa: E402
import banding_pattern as bp  # noqa: E402
from test_banding import FAILURES, check, dt_export, stripe  # noqa: E402

BAND_U = 0.674          # the main stripe (landscape, as scanned)
EXPORT_SCALE = 0.57


def sensor_pattern(rng, span, amp_rms=0.004, fine_rms=0.0):
    """A (3, len(span)) log-gain pattern over sensor coordinates `span` (px):
    Gaussian bumps 0.4–1.6% of the long side wide, partly shared by the
    channels, + `fine_rms` of per-column noise (each sensor element's own gain,
    half shared by the channels: 2208-1 has ~0.2% RMS at widths below 0.23%)."""
    s = np.asarray(span, dtype=np.float64)
    n = (s.max() - s.min()) / 2
    shared = np.zeros_like(s)
    own = np.zeros((3, len(s)))
    for _i in range(26):
        c = rng.uniform(s.min(), s.max())
        sig = rng.uniform(0.004, 0.016) * n
        shared += rng.normal() * np.exp(-0.5 * ((s - c) / sig) ** 2)
    for ch in range(3):
        for _i in range(12):
            c = rng.uniform(s.min(), s.max())
            sig = rng.uniform(0.004, 0.016) * n
            own[ch] += rng.normal() * np.exp(-0.5 * ((s - c) / sig) ** 2)
    pat = shared[None, :] + 0.6 * own
    pat -= pat.mean(axis=1, keepdims=True)
    pat *= amp_rms / np.sqrt(np.mean(pat ** 2))
    if fine_rms:
        fine = rng.standard_normal(len(s))[None, :] + rng.standard_normal((3, len(s)))
        pat += fine * (fine_rms / np.sqrt(2.0))
    return pat


def film_scene(h, w, rng):
    """A scene like a negative's: smooth light (sky, walls, shadows) over most
    of the frame, textured patches (foliage, ground) over ~35%, a few sharp
    lines of its own, film grain."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    s = 0.3 + 0.12 * np.sin(xx / w * rng.uniform(2, 5) + rng.uniform(0, 6)) \
        * np.cos(yy / h * rng.uniform(1, 4) + rng.uniform(0, 6))
    tex = cv2.GaussianBlur(rng.standard_normal((h, w)), (0, 0), 2.5)
    patch = np.zeros((h, w))
    for _i in range(5):                              # textured patches
        x0, y0 = rng.integers(0, w), rng.integers(0, h)
        pw, ph = rng.integers(w // 10, w // 3), rng.integers(h // 10, h // 2)
        patch[y0:y0 + ph, x0:x0 + pw] = 1.0
    s += 0.03 * tex * patch
    for _i in range(4):                              # scene lines, anywhere
        c = rng.integers(int(0.05 * w), int(0.95 * w))
        r0, r1 = sorted(rng.integers(0, h, 2))
        s[r0:r1, c:c + rng.integers(2, 6)] *= rng.uniform(1.05, 1.3)
    s *= 1.0 + 0.006 * rng.standard_normal((h, w))   # grain
    return np.clip(s, 0.05, 0.9)


def make_roll(tmp, long_side=1500, seed=5, with_pattern=True, nframes=12, offsets=()):
    """Scanner files + exports. `offsets` = [(channel, sensor column relative
    to the stripe's, amount added to the file's value)]: offset columns.
    Returns {stem: {"src", "export", "kind", "e" ((3, n) the log error along
    the band's normal in read_source's column order — what the analysis should
    find), "offs" ([(channel, read_source column, amount)]), "base" (the
    clean scene), …}}."""
    rng = np.random.default_rng(seed)
    tmp.mkdir(parents=True, exist_ok=True)
    short = int(round(long_side * 0.675))
    half = long_side
    span = np.arange(-half, half + 1)
    pattern = sensor_pattern(rng, span, fine_rms=0.0015)
    drift = sensor_pattern(rng, span, amp_rms=0.0012)
    frames = {}
    for i in range(nframes):
        stem = f"f{i:02d}"
        kind = {3: 2, 7: 1}.get(i, 0)       # 2 = turned 180°, 1 = portrait
        n = long_side + int(rng.integers(-10, 11))          # the scanner crops
        sc = film_scene(short, n, rng)
        # the scanner's crop margin: each frame's outer columns fall off — it
        # follows the FRAME, not the sensor (2208-1: ~4% at the first column,
        # gone ~0.6% in); BORDER_FRAC keeps it out of the templates
        # (its own generator: the roll's other draws stay as they were)
        erng = np.random.default_rng(seed * 1000 + i)
        jj = np.arange(n)
        tau = 0.002 * n
        sc = sc * (1.0 - erng.uniform(0.03, 0.08) * np.exp(-jj / tau)
                   - erng.uniform(0.03, 0.08) * np.exp(-(n - 1 - jj) / tau))[None, :]
        # the scanner crops whole sensor pixels: the main stripe sits at the
        # same fraction of a pixel in every frame (2208-1: ~half), the pattern
        # on the sensor's own columns
        off = int(round(BAND_U * n + rng.uniform(-0.004, 0.004) * n))
        pos = off + 0.45
        j = np.arange(n)
        amp_f = rng.uniform(0.6, 1.2) if with_pattern else 0.0
        t = i / max(1, nframes - 1)
        e = amp_f * (pattern + (t - 0.5) * drift)[:, np.clip(j - off + half, 0, 2 * half)]
        ratio = 1.0 + stripe((j - pos) / n)
        base = np.stack([sc * 0.9, sc, sc * 0.8], -1)
        img = base * ratio[None, :, None] * np.exp(e.T)[None, :, :]
        offs = []
        for ch, s0, a in offsets:                 # added to the file's value
            jc = s0 + off
            img[:, jc, ch] += a
            offs.append((ch, n - 1 - jc if kind == 2 else jc, a))
        if kind == 2:
            img, base, e = img[::-1, ::-1], base[::-1, ::-1], e[:, ::-1]
        elif kind == 1:
            img, base = np.rot90(img, -1), np.rot90(base, -1)   # column x -> row x
        img = np.ascontiguousarray(img)
        base = np.ascontiguousarray(base)
        src = tmp / f"{stem}.tif"
        cv2.imwrite(str(src), np.round(np.clip(img, 0, 1)[..., ::-1] * 65535).astype(np.uint16))
        width = int(round(max(img.shape[:2]) * EXPORT_SCALE))
        frames[stem] = {"src": src, "export": dt_export(img, width), "kind": kind,
                        "e": e, "amp": amp_f, "base": base, "width": width, "offs": offs,
                        "pos": pos if kind != 2 else n - 1 - pos}
    return frames


def expected_shifts(frames, per):
    """The registration each frame needs: its main stripe's measured position
    off the truth, relative to the roll's common bias (the stripe's measured
    centre sits a fixed fraction of a pixel off on every frame), rounded — the
    frames measured more than REG_MIN_LAG off."""
    err = {s: float(per[s][0]["pos"]) - frames[s]["pos"] for s in per if per[s]}
    med = float(np.median(list(err.values())))
    out = {}
    for s, e in err.items():
        d = (-1.0 if float(per[s][0]["pos"]) / per[s][0]["n"] < 0.5 else 1.0) * (e - med)
        if abs(d) >= bp.REG_MIN_LAG and round(d):
            out[s] = int(round(d))
    return out


def analyse(frames, workers=4):
    profiles = {s: banding.frame_profile(f["export"]) for s, f in frames.items()}
    sources = {s: str(f["src"]) for s, f in frames.items()}
    per, _info = banding.analyse_roll(profiles, sources, workers=workers, log=None)
    pat, info = bp.analyse_roll(per, sources, order=sorted(frames), workers=workers, log=None)
    info["expected_shifts"] = expected_shifts(frames, per)
    return per, pat, info


def _band_limited(e, n):
    return np.stack([bp._highpass(e[c], bp._odd(n * bp.HP_FRAC)) for c in range(3)])


def _edge(n):
    k = int(round(0.01 * n))
    return slice(k, n - k)


def test_recovery(tmp):
    print("recovery (synthetic scanner roll with a faint pattern + 2 offset columns)")
    frames = make_roll(tmp / "a", offsets=OFFSETS)
    per, pat, info = analyse(frames)
    check("every frame with a main stripe gets a pattern",
          sorted(pat) == sorted(per) and len(pat) == len(frames),
          (sorted(pat), info.get("skipped")))
    ratios, corrs, wide, scales, edges = [], [], [], [], []
    for stem, f in sorted(frames.items()):
        if stem not in pat:
            continue
        c = bp.decode_corr(pat[stem])
        n = c.shape[1]
        want = _band_limited(f["e"], n)
        sl = _edge(n)
        left = np.sqrt(np.mean((want[:, sl] - c[:, sl]) ** 2, axis=1))
        before = np.sqrt(np.mean(want[:, sl] ** 2, axis=1))
        ratios.append(float(np.max(left / before)))
        for lo, hi in ((0.004, 0.016), (0.016, 0.06)):
            bw = np.stack([bp._bandpass(want[k], bp._odd(n * lo), bp._odd(n * hi)) -
                           bp._bandpass(c[k], bp._odd(n * lo), bp._odd(n * hi))
                           for k in range(3)])[:, sl]
            bb = np.stack([bp._bandpass(want[k], bp._odd(n * lo), bp._odd(n * hi))
                           for k in range(3)])[:, sl]
            r = np.sqrt((bw ** 2).mean(axis=1) / (bb ** 2).mean(axis=1))
            if lo == 0.016:
                wide.append(float(r.max()))
            print(f'      widths {lo:.1%}-{hi:.1%}: left/pattern {np.round(r, 2)}')
        for k in range(3):
            a = bp._bandpass(want[k], bp._odd(n * 0.008), bp._odd(n * 0.06))[sl]
            b = bp._bandpass(c[k], bp._odd(n * 0.008), bp._odd(n * 0.06))[sl]
            scales.append(float(a @ b / (a @ a)))
        corrs.append(float(min(np.corrcoef(want[k, sl], c[k, sl])[0, 1] for k in range(3))))
        # the outer 4%, all of it, at widths < 1.6% (the same filter on both
        # sides: the template is band-limited over the sensor, `want` over the frame)
        ez = np.zeros(n, bool)
        ez[:int(0.04 * n)] = ez[n - int(0.04 * n):] = True
        kn = bp._odd(n * 0.016)
        d = np.stack([bp._highpass(f["e"][k] - c[k], kn) for k in range(3)])[:, ez]
        q = np.stack([bp._highpass(f["e"][k], kn) for k in range(3)])[:, ez]
        edges.append(float(np.max(np.sqrt((d ** 2).mean(axis=1) / (q ** 2).mean(axis=1)))))
        print(f"    {stem} (kind {f['kind']}): pattern {np.round(before * 100, 3)}% -> "
              f"left {np.round(left * 100, 3)}%, mix G {pat[stem]['mix'][1]}")
    # (the widths below ~0.8% carry little of this pattern: there the frames'
    # noise is a large share of what is left)
    check("each frame's correction matches its pattern (worst channel correlation > 0.9)",
          corrs and min(corrs) > 0.9, np.round(corrs, 3))
    check("the leftover is < 40% of the pattern on every frame and channel",
          ratios and max(ratios) < 0.4, np.round(ratios, 3))
    # (the outer 1% gets only the other frames' template: ~0.5-0.65 left there;
    # the margins sold as bands is test_no_pattern's check)
    check("the frames' own edges: over the outer 4%, widths < 1.6%, the leftover "
          "is < 75% of the pattern", edges and max(edges) < 0.75, np.round(edges, 3))
    check("widths 1.6-6%: the leftover is < 30% of the pattern on every frame and channel "
          "(~0.20-0.25; the crop margins cost ~0.03-0.05 of it)",
          wide and max(wide) < 0.30, np.round(wide, 3))
    check("full strength: the correction's scale vs the pattern (widths 0.8-6%) "
          "has a median >= 0.9 (a band limit inside the joint fit made it ~0.83)",
          scales and float(np.median(scales)) >= 0.9,
          f"median {np.median(scales):.3f}, min {np.min(scales):.3f}")
    check("registration: exactly the frames whose main stripe was measured off are "
          "moved, each by what the truth says",
          info.get("shifts", {}) == info["expected_shifts"],
          (info.get("shifts"), info["expected_shifts"]))
    check("the correction stays within MAX_CORR",
          all(np.abs(bp.decode_corr(p)).max() <= bp.MAX_CORR + 1e-9 for p in pat.values()))
    # the offset columns: found on the roll, at every frame's own file column
    found = sorted((o["ch"], round(o["a"], 4)) for o in info.get("offsets", []))
    check("the roll's offset columns: exactly the two planted (channel, sign)",
          [(c, a > 0) for c, a in found] == sorted((c, a > 0) for c, _s, a in OFFSETS),
          info.get("offsets"))
    wrong, amounts = [], []
    for stem, f in frames.items():
        got = {(o["c"], o["j"]): o["a"] for o in (pat.get(stem) or {}).get("offsets", [])}
        want = {(c, j): a for c, j, a in f["offs"]}
        if set(got) != set(want):
            wrong.append((stem, sorted(got), sorted(want)))
        amounts += [got[k] / want[k] for k in want if k in got]
    check("every frame: its offset columns at the right file column + channel "
          "(turned and portrait frames included)", not wrong, wrong[:3])
    check("the amounts within 25% of the planted ones",
          amounts and max(abs(r - 1) for r in amounts) < 0.25, np.round(amounts, 3))
    return frames, per, pat


OFFSETS = ((2, -300, 0.004), (1, 200, -0.003))   # (channel, sensor column, amount)


def _field_2d(bands, m):
    """The gain field per file pixel (3, m, n), the offset columns' row blocks
    stretched as darktable stretches the mask file's rows."""
    fl = bp.field(bands)
    G = fl["G"]
    R, n = G.shape[1], G.shape[2]
    out = np.repeat(G[:, :1, :], m, axis=1)
    y = np.arange(m)
    for c, j in fl["offs"]:
        out[c, :, j] = np.interp(y, np.arange(R) * m / R, G[c, :, j])
    return out


def test_offsets(frames, per, pat):
    """The offset columns' correction: on the scanner file (the field darktable
    applies, row blocks stretched as darktable does) an offset column comes out
    as if nothing had been added; the preview of a landscape export
    (apply_lin) matches the export of the corrected file there."""
    print("offset columns: the correction (file + preview)")
    ratios, prev = [], []
    flipped_done = False
    for stem, f in sorted(frames.items()):
        if stem not in pat or not f["offs"]:
            continue
        bands = [dict(per[stem][0], pattern=pat[stem], export_mirrored=False,
                      rows_mirrored=False)] + per[stem][1:]
        rgb = bp.read_source(f["src"], bands[0])
        V = rgb / banding._gain_full(bands[0])[None, :, None]      # the file's values
        m = V.shape[0]
        G2 = _field_2d(bands, m)
        fit = {(o["c"], o["j"]): o for o in pat[stem]["offsets"]}
        for c, j, a in f["offs"]:
            o = fit.get((c, j))
            if o is None:
                ratios.append(1.0)
                continue
            v = V[:, j, c]
            truth = np.maximum(v - a, 1e-4)
            before = np.log(v / truth)
            # the column's row factor darktable applies (row blocks stretched)
            R = len(o["inv"])
            fk = np.clip(1.0 - o["a"] * np.asarray(o["inv"]), *bp.OFF_FACTOR)
            F = np.interp(np.arange(m), np.arange(R) * m / R, fk)
            after = np.log(v * F / truth)
            ratios.append(float(np.sqrt(np.mean(after ** 2)) / np.sqrt(np.mean(before ** 2))))
        if f["kind"] == 1:
            continue
        # the preview: as scanned, and an export whose rows run the other way
        # (a base orientation flipping the stripe's axis: rows_mirrored)
        fixed_file = np.clip(V, 0, None) * G2.transpose(1, 2, 0)
        cases = [(f["export"], fixed_file, False)]
        if not flipped_done:
            cases.append((dt_export(V[::-1], f["width"]), fixed_file[::-1], True))
            flipped_done = True
        for exp, ideal_src, rm in cases:
            bb = [dict(bands[0], rows_mirrored=rm)] + bands[1:]
            exp_fixed = banding.apply_lin(exp, bb)
            ideal = dt_export(ideal_src, f["width"])
            for c, j, a in f["offs"]:
                je = int(round(j * f["width"] / V.shape[1]))
                cols = slice(max(0, je - 2), je + 3)
                d = np.log(exp_fixed[:, cols, c] / np.maximum(ideal[:, cols, c], 1e-5))
                b = np.log(exp[:, cols, c] / np.maximum(ideal[:, cols, c], 1e-5))
                prev.append(float(np.sqrt(np.mean((d - np.median(d)) ** 2))
                                  / np.sqrt(np.mean((b - np.median(b)) ** 2))))
    check("on the scanner file the offset columns' error falls below 35% "
          "(row blocks of 4% of the short side; the scene varies inside them)",
          ratios and max(ratios) < 0.35, np.round(ratios, 3))
    check("the preview (apply_lin) matches the export of the corrected file at "
          "the offset columns (left < 25% of the uncorrected difference)",
          prev and max(prev) < 0.25, np.round(prev, 3))


def test_no_pattern(tmp):
    print("a roll WITHOUT a faint pattern (only the main stripe)")
    frames = make_roll(tmp / "np", seed=9, with_pattern=False)
    _per, pat, info = analyse(frames)
    worst = max((max(p["rms"]) for p in pat.values()), default=0.0)
    check("no noise (nor the frames' crop margins: BORDER_FRAC) sold as bands: every "
          "frame's correction < 0.05% RMS",
          worst < 0.05, f"worst {worst:.4f}% RMS, {len(pat)} frame(s) corrected")
    check("no frame moved by noise", not info.get("shifts"), info.get("shifts"))


def test_registration(frames):
    """A main stripe measured 1.3 px off (the real roll: raw0026 / raw0027 by
    about one): the frame is moved back onto the sensor grid by its narrow
    bands, and its correction matches its pattern as well as the others'."""
    print("registration: one frame's main stripe measured 1.3 px off")
    profiles = {s: banding.frame_profile(f["export"]) for s, f in frames.items()}
    sources = {s: str(f["src"]) for s, f in frames.items()}
    per, _info = banding.analyse_roll(profiles, sources, workers=4, log=None)
    stem = "f05"                                   # landscape, as scanned
    per[stem][0]["pos"] = float(per[stem][0]["pos"]) + 1.3
    want = expected_shifts(frames, per)
    pat, info = bp.analyse_roll(per, sources, order=sorted(frames), workers=4, log=None)
    check("the frame is moved by one pixel (and only the frames the truth says)",
          want.get(stem) == 1 and info.get("shifts") == want, (info.get("shifts"), want))
    f = frames[stem]
    c = bp.decode_corr(pat[stem])
    want = _band_limited(f["e"], c.shape[1])
    sl = _edge(c.shape[1])
    r = min(np.corrcoef(want[k, sl], c[k, sl])[0, 1] for k in range(3))
    check("its correction matches its pattern (worst channel correlation > 0.9)", r > 0.9,
          f"{r:.3f}")


def test_resolution(tmp, frames1, pat1):
    print("resolution invariance (an exact 2x copy of every scanner file)")
    d = tmp / "x2"
    d.mkdir()
    frames2 = {}
    for stem, f in frames1.items():
        img = cv2.imread(str(f["src"]), cv2.IMREAD_UNCHANGED)
        src = d / f"{stem}.tif"
        cv2.imwrite(str(src), np.repeat(np.repeat(img, 2, axis=0), 2, axis=1))
        frames2[stem] = dict(f, src=src)
    _per2, pat2, _info = analyse(frames2)
    worst = 0.0
    ok = sorted(pat2) == sorted(pat1)
    for stem in pat1:
        if stem not in pat2:
            continue
        c1, c2 = bp.decode_corr(pat1[stem]), bp.decode_corr(pat2[stem])
        n = c1.shape[1]
        ok &= c2.shape[1] == 2 * n
        if c2.shape[1] != 2 * n:
            continue
        pair = c2.reshape(3, n, 2).mean(axis=2)          # file column j = 2j, 2j+1
        sl = _edge(n)
        rel = (np.sqrt(np.mean((pair[:, sl] - c1[:, sl]) ** 2))
               / np.sqrt(np.mean(c1[:, sl] ** 2)))
        worst = max(worst, float(rel))
    check("the same frames corrected at 2x", ok, (sorted(pat1), sorted(pat2)))
    check("the correction per file column pair agrees within 15% of its RMS", worst < 0.15,
          f"{worst:.3f}")


def _ungz(s):
    return zlib.decompress(base64.b64decode(s[4:]))


def test_encoders(tmp):
    print("encoders: corr, gains, the mask file, rasterfile + blend params, results")
    rng = np.random.default_rng(1)
    n = 900
    e = rng.normal(0, 0.004, (3, n))
    pat = {"version": bp.VERSION, "n": n, "corr": bp.encode_corr(e), "rms": [0.4] * 3,
           "mix": [[1, 0]] * 3, "unit": 1.0, "strength": 1.0}
    check("encode_corr / decode_corr round trip (float32)",
          np.allclose(bp.decode_corr(pat), e, atol=1e-7))
    nostripe = {"j0": 0, "gain": []}                       # the main stripe's gain: 1
    fl = bp.field([dict(nostripe, axis="x", n=n, w=n, h=600, pattern=pat)])
    g, gmin = fl["G"][:, 0], fl["gmin"]
    check("the field is cut-only: max 1 per channel, g = exp(-e) / max, one row",
          fl["G"].shape == (3, 1, n) and np.allclose(g.max(axis=1), 1.0)
          and np.all(g <= 1.0 + 1e-12)
          and np.allclose(g, np.exp(-e) / np.exp(-e).max(axis=1, keepdims=True))
          and np.allclose(gmin, g.min(axis=1)))
    g2 = bp.field([dict(nostripe, axis="x", n=n, w=n, h=600, pattern=pat)], 2.0)["G"][:, 0]
    check("strength 2 doubles the log gain",
          np.allclose(np.log(g2) - np.log(g2).max(axis=1, keepdims=True),
                      2 * (np.log(g) - np.log(g).max(axis=1, keepdims=True))))
    # an offset column: its gain varies by row block, 1 - k a inv (OFF_FACTOR)
    inv = np.linspace(2.0, 30.0, bp.OFF_ROWS)
    po = dict(pat, offsets=[{"c": 2, "j": 400, "a": 0.004, "inv": list(inv)},
                            {"c": 1, "j": 100, "a": -0.003, "inv": list(inv)}])
    fo = bp.field([dict(nostripe, axis="x", n=n, w=n, h=600, pattern=po)])
    G = fo["G"]
    raw = np.exp(-e)
    want_b = raw[2, 400] * np.clip(1 - 0.004 * inv, *bp.OFF_FACTOR)
    want_g = raw[1, 100] * np.clip(1 + 0.003 * inv, *bp.OFF_FACTOR)
    top_g = max(raw[1].max(), want_g.max())
    check("offset columns: OFF_ROWS rows, the column x its row factors, the "
          "channel normalised over all of it (a cold column's factor > 1 sets the max)",
          G.shape == (3, bp.OFF_ROWS, n) and sorted(fo["offs"]) == [(1, 100), (2, 400)]
          and np.allclose(G[2, :, 400] * raw[2].max(), want_b)
          and np.allclose(G[1, :, 100] * top_g, want_g)
          and np.allclose(G[0], G[0, :1]) and np.isclose(G[1].max(), 1.0)
          and np.allclose(G[2, :, 401], G[2, 0, 401]))
    check("strength 0: no offset columns either",
          not bp.field([dict(nostripe, axis="x", n=n, w=n, h=600, pattern=po)], 0.0)["offs"])
    src = tmp / "scan dir" / "raw0042.tif"
    src.parent.mkdir()
    for axis, w, h in (("x", n, 600), ("y", 600, n)):
        band = dict(nostripe, axis=axis, n=n, w=w, h=h, pattern=pat)
        data, evs = bp.pfm_bytes([band])
        head, rest = data.split(b"\n", 1)
        dims, rest = rest.split(b"\n", 1)
        scale, body = rest.split(b"\n", 1)
        pw, ph = map(int, dims.split())
        arr = np.frombuffer(body, dtype="<f4").reshape(ph, pw, 3)[::-1]   # top row first
        mask = (1 - g) / (1 - gmin[:, None])
        prof = arr[0] if axis == "x" else arr[:, 0]                       # (n, 3)
        check(f"PFM ({axis}): 'PF', {'n x 2' if axis == 'x' else '2 x n'}, little-endian "
              "scale, every row / column the same",
              head == b"PF" and (pw, ph) == ((n, 2) if axis == "x" else (2, n))
              and float(scale) < 0 and np.array_equal(arr[0], arr[-1] if axis == "x" else arr[0])
              and (axis == "x" or np.array_equal(arr[:, 0], arr[:, 1])))
        check(f"PFM ({axis}): the mask = (1 - g) / (1 - g_min) per channel, EV = log2 g_min",
              np.allclose(prof.T, mask, atol=1e-6)
              and np.allclose(evs, np.log2(gmin), atol=1e-9))
        # with offset columns: OFF_ROWS rows (columns for a normal along y)
        data, evs = bp.pfm_bytes([dict(band, pattern=po)])
        _h, rest = data.split(b"\n", 1)
        dims, rest = rest.split(b"\n", 1)
        _s, body = rest.split(b"\n", 1)
        pw, ph = map(int, dims.split())
        arr = np.frombuffer(body, dtype="<f4").reshape(ph, pw, 3)[::-1]
        if axis != "x":
            arr = arr.transpose(1, 0, 2)                                   # rows x n
        mo = (1 - G) / (1 - fo["gmin"][:, None, None])
        check(f"PFM ({axis}) with offset columns: {'n x OFF_ROWS' if axis == 'x' else 'OFF_ROWS x n'}"
              ", the mask per row block",
              (pw, ph) == ((n, bp.OFF_ROWS) if axis == "x" else (bp.OFF_ROWS, n))
              and np.allclose(arr.transpose(2, 0, 1), mo, atol=1e-6)
              and np.allclose(evs, np.log2(fo["gmin"]), atol=1e-9))
    band = dict(nostripe, axis="x", n=n, w=n, h=600, pattern=pat)
    d1, d2 = bp.design([band], str(src)), bp.design([band], str(src), 1.5)
    check("design: the mask file sits next to the scanner file, named by its content",
          Path(d1["pfm"]).parent == src.parent
          and Path(d1["pfm"]).name.startswith("raw0042" + bp.PFM_SUFFIX)
          and d1["pfm"] != d2["pfm"])
    check("design at strength 0 (and no main stripe): None",
          bp.design([band], str(src), 0.0) is None)
    bp.write_pfm(d1)
    check("write_pfm writes the bytes (and again: unchanged)",
          Path(d1["pfm"]).read_bytes() == d1["data"]
          and bp.write_pfm(d1) == Path(d1["pfm"]))
    raw = _ungz(d1["raster"][1])
    mode = struct.unpack_from("<i", raw, 0)[0]
    folder = raw[4:4 + 2048].rstrip(b"\0").decode()
    name = raw[4 + 2048:].rstrip(b"\0").decode()
    check("rasterfile params: mode (G = 2), the folder (forward slashes), the file name",
          len(raw) == 4 + 2 * 2048 and mode == 2 and folder == str(src.parent).replace("\\", "/")
          and name == Path(d1["pfm"]).name, (mode, folder, name))
    b = bytes.fromhex(d1["blend"][2])
    check("raster blend: mask ENABLED|RASTER, RGB-blue blend, source 'rasterfile', "
          "instance 0 (the Lua writes ours)",
          struct.unpack_from("<I", b, 0)[0] == 9 and struct.unpack_from("<I", b, 8)[0] == 0x23
          and b[388:408].rstrip(b"\0") == b"rasterfile"
          and struct.unpack_from("<i", b, bp.BLEND_RASTER_INSTANCE_OFFSET)[0] == 0
          and len(b) == 420)
    ev = struct.unpack_from("<f", bytes.fromhex(d1["exposure"][0]), 8)[0]
    check("exposure params carry each channel's EV", abs(ev - d1["evs"][0]) < 1e-6,
          (ev, d1["evs"][0]))
    line = bp.results_lines("raw0042", d1)[0]
    check("results line: PATTERN|stem|w|h|pfm|ev|raster|exposure|blend",
          line.startswith(f"PATTERN|raw0042|w={n}|h=600|pfm={d1['pfm']}|ev=")
          and line.count("|") == 8 and all(f"|{k}=" in line for k in
                                           ("raster", "exposure", "blend")))
    check("results line without a design: NOPATTERN",
          bp.results_lines("raw0042", None) == ["NOPATTERN|raw0042"])


def test_preview(frames, per, pat):
    """banding.apply_lin on the export, away from the main stripe's own
    neighbourhood (this roll's stripes are measured ~0.3 px off — banding.py's
    business, test_banding): the TRUE pattern gives the clean scene's export
    (the mechanics), and the fitted one is as far from the band-limited truth as
    at the file's own resolution (test_recovery)."""
    print("the preview: banding.apply_lin applies the pattern to an export")
    worst = {"before": 0.0, "true": 0.0, "fit": 0.0}
    for stem, f in sorted(frames.items()):
        if stem not in pat or abs(float(per[stem][0]["pos"]) - f["pos"]) > 1.0:
            continue                               # (a main stripe fixed off its place)
        b0 = dict(per[stem][0], export_mirrored=False)     # exports as scanned, here
        n = int(pat[stem]["n"])
        clean = dt_export(f["base"], f["width"])
        main_only = banding.apply_lin(f["export"], [dict(b0)])
        fixed = banding.apply_lin(f["export"], [dict(b0, pattern=pat[stem])])
        e_full = f["e"] - f["e"].mean(axis=1, keepdims=True)
        full = dict(pat[stem], corr=bp.encode_corr(e_full))
        limited = dict(pat[stem], corr=bp.encode_corr(_band_limited(f["e"], n)))
        fixed_full = banding.apply_lin(f["export"], [dict(b0, pattern=full)])
        fixed_lim = banding.apply_lin(f["export"], [dict(b0, pattern=limited)])
        axis = 1 if b0["axis"] == "x" else 0

        def resid(lin, ref):
            r = np.log(np.median(lin / ref, axis=1 - axis))       # per column, (n, 3)
            ne = r.shape[0]
            j = np.arange(ne)
            r[np.abs(j - float(b0["pos"]) / n * ne) < 0.02 * ne] = np.nan
            k = max(3, int(0.01 * ne))
            r = r[k:ne - k] - np.nanmedian(r[k:ne - k], axis=0)
            bpass = np.stack([bp._bandpass(r[:, c], bp._odd(ne * 0.004),
                                           bp._odd(ne * bp.HP_FRAC)) for c in range(3)])
            return float(np.sqrt(np.nanmean(bpass ** 2)))
        before = resid(main_only, clean)
        worst["before"] = max(worst["before"], before)
        worst["true"] = max(worst["true"], resid(fixed_full, clean) / before)
        worst["fit"] = max(worst["fit"], resid(fixed, fixed_lim) / before)
    check("the TRUE pattern through apply_lin gives the clean scene's export "
          "(leftover < 3% of the pattern; ~8% while export_scale took the median "
          "of two fitting targets: 0.4 px off on some sizes)", worst["true"] < 0.03,
          f"worst {worst['true']:.3f} (pattern up to {worst['before'] * 100:.3f}%)")
    check("the fitted pattern in the export: off the band-limited truth by < 35% "
          "of the pattern (~25-28% at the file's own resolution)", worst["fit"] < 0.35,
          f"worst {worst['fit']:.3f}")
    lin = frames["f00"]["export"]
    b0 = dict(per["f00"][0], export_mirrored=False)
    off = dict(b0, pattern=dict(pat["f00"], strength=0.0))
    check("strength 0 = the main stripe's correction alone",
          np.array_equal(banding.apply_lin(lin, [off]), banding.apply_lin(lin, [b0])))


def test_scanner_banding(tmp, frames):
    print("auto_negadoctor.scanner_banding attaches the pattern")
    import auto_negadoctor as an
    d = tmp / "an_export"
    d.mkdir()
    (d / "source_paths.txt").write_text(
        "".join(f"{s}|{f['src']}\n" for s, f in frames.items()), encoding="utf-8")
    runs = []
    for _i in range(2):
        fr = [{"stem": s, "path": str(d / f"{s}.tif"), "error": None,
               "_band_profile": banding.frame_profile(f["export"]),
               "_loaded": (None, f["export"])} for s, f in frames.items()]
        runs.append((fr, an.scanner_banding(fr, workers=4)))
    fr, roll = runs[0]
    with_pat = [f["stem"] for f in fr if f.get("banding") and f["banding"][0].get("pattern")]
    check("every corrected frame carries the pattern in its first band",
          sorted(with_pat) == sorted(f["stem"] for f in fr if f.get("banding")) and with_pat,
          with_pat)
    check("the roll summary reports it",
          roll["pattern"]["corrected"] == len(with_pat)
          and len(roll["pattern"]["template_rms"]) == 3, roll["pattern"])
    fr2, roll2 = runs[1]
    check("a second run (cache) gives the same result",
          roll2 == roll and [f.get("banding") for f in fr2] == [f.get("banding") for f in fr])


def main():
    tmp = Path(tempfile.mkdtemp(prefix="band_pattern_test_"))
    try:
        frames, per, pat = test_recovery(tmp)
        test_no_pattern(tmp)
        test_registration(frames)
        test_resolution(tmp, frames, pat)
        test_encoders(tmp)
        test_offsets(frames, per, pat)
        test_preview(frames, per, pat)
        test_scanner_banding(tmp, frames)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        sys.exit(1)
    print("ALL PASSED")


if __name__ == "__main__":
    main()
