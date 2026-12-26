"""Black-and-white film support (fixture-free, end-to-end on tiny synthetic rolls).

A B&W scan can't be told from a colour one by channel count (the DSLR always
exports RGB). auto_negadoctor tells them apart by COLOUR: a colour negative's
orange mask tints every bright pixel, a B&W negative is grey (or carries one faint
scan tint) — film_base_nn.film_type, the mass-weighted median log10(R/G) of the
roll's bright pixels. A B&W roll's base is the NN film base (its B&W mode), wb
neutralizes each frame, and the film stock is ADAPTIVE (nm.bw_film_stock):
darktable's B&W stock divides every channel by ONE Dmin (its commit_params copies
Dmin[0]), so a neutral scan gets that stock with a grey Dmin, while a TINTED scan
gets the colour stock with its per-channel Dmin — both print neutral grey.

This test generates three tiny synthetic rolls (a bluish-tinted B&W roll, a
neutral B&W roll and an orange colour roll), writes them as float TIFFs, and
asserts:
  - "auto" detects B&W on both grey rolls (via the colour statistic) and keeps
    the orange roll colour (film_stock 1);
  - the neutral B&W roll gets film_stock 0 with a grey Dmin, the tinted one
    film_stock 1 with its tinted Dmin; wb neutral on both; both render neutral;
  - the renderer honours film_stock 0 like darktable: the tinted Dmin under the
    B&W stock prints the tint (Dmin[0] on every channel);
  - "off" forces colour, "on" forces B&W;
  - bw_film_stock's threshold.

Run: uv run python auto_negadoctor/tests/test_bw.py
"""

import contextlib
import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import auto_negadoctor as an
import nega_model as nm

_fail = 0


def check(cond, msg):
    global _fail
    print(f"  [{'PASS' if cond else 'FAIL'}] {msg}")
    if not cond:
        _fail += 1


def _write_tiff(path, lin_rgb):
    """Write a linear-RGB float32 frame as a 3-channel float TIFF (no ICC, so
    load_frame treats it as linear Rec2020 — exactly the B&W case here)."""
    bgr = cv2.cvtColor(lin_rgb.astype(np.float32), cv2.COLOR_RGB2BGR)
    assert cv2.imwrite(path, bgr), path


def _make_roll(tmp, tint, prefix="BW", n=3, w=240, h=180, jitter=None):
    """A tiny negative roll of the given base `tint`: a dense grey scene ramp with
    a bright base patch (transmission ~1 -> the tint) and a dark holder border.
    Different per-frame brightness so exposure logic has something to chew on.
    jitter = per-frame log10 tint offsets (n, 3) — the camera's auto-WB changing
    the scan tint from frame to frame."""
    paths = []
    for i in range(n):
        if jitter is not None:
            tint_i = (tint * 10.0 ** np.asarray(jitter[i])).astype(np.float32)
        else:
            tint_i = tint
        lin = np.empty((h, w, 3), dtype=np.float32)
        # scene: horizontal transmission ramp 0.12..0.7 of the base tint (denser
        # than the base everywhere), so the base patch stays the brightest region.
        ramp = np.linspace(0.12, 0.70, w, dtype=np.float32)[None, :, None]
        lin[:] = tint_i[None, None, :] * ramp * (0.85 + 0.1 * i)
        lin[40:150, 40:90] = tint_i * (0.98 + 0.01 * i)   # bright base patch
        lin[:12, :] = 0.001                              # holder border
        lin[-12:, :] = 0.001
        lin[:, :12] = 0.001
        lin[:, -12:] = 0.001
        p = os.path.join(tmp, f"{prefix}_{i:04d}.tif")
        _write_tiff(p, lin)
        paths.append(p)
    return paths



@contextlib.contextmanager
def crop_fallback():
    """The synthetic frames are holder + scene + a base patch, with no film rebate:
    outside what a crop model was trained on. A model may find no edge there and
    fail the roll (nn_crop_09Dec2026 does on the orange roll, 2026-12-09), and
    whether it does depends on the model, not on what these tests check (film
    type, film base, inversion, GT plumbing; the crop has test_crop_nn). So a
    frame the real crop gives up on takes a fixed 10% margin; every other frame
    keeps the real crop. A rebate on the synthetic frame is no way out: bright
    enough for the crop, it becomes the film base, which the default vignette
    pushes past Dmin's 1.5 cap at the edge."""
    import crop_nn
    real = crop_nn.CropModel.decide_roll

    def decide(self, items, quantile=None):
        out = []
        for it, (border, info) in zip(items, real(self, items, quantile)):
            if border is None:
                h, w = it["dims_hw"]
                border = (w // 10, h // 10, w // 10, h // 10)
                info = {k: v for k, v in info.items() if k != "error"}
            out.append((border, info))
        return out
    crop_nn.CropModel.decide_roll = decide
    try:
        yield
    finally:
        crop_nn.CropModel.decide_roll = real

BW_TINT = np.array([0.42, 0.41, 0.53], dtype=np.float32)     # cool bluish grey
BW_NEUTRAL = np.array([0.45, 0.45, 0.45], dtype=np.float32)  # white-balanced scan
ORANGE_TINT = np.array([1.30, 0.76, 0.40], dtype=np.float32)  # colour-neg base


def _spread(lin, params):
    """Mean channel spread (/255) of the rendered positive."""
    img = nm.render_negadoctor_srgb8(lin, params).reshape(-1, 3).astype(float)
    m = img.mean(axis=0)
    return float(m.max() - m.min())


def run():
    print("test_bw:")
    with tempfile.TemporaryDirectory() as tmp, crop_fallback():
        bw_paths = _make_roll(tmp, BW_TINT, "BW")

        # --- auto: a grey roll is detected B&W by its colour ---
        frames, roll = an.process_roll(bw_paths, {}, bw_mode="auto")
        check(roll is not None and roll.get("bw") is True,
              "auto detects B&W on a tinted grey-base roll")
        ft = (roll or {}).get("film_type") or {}
        check(ft.get("bw") is True and "median_rg" in ft
              and ft["median_rg"] < ft.get("threshold", 0),
              f"... by the bright pixels' colour ({ft})")
        ok = [f for f in frames if not f["error"]]
        check(len(ok) == len(bw_paths), f"all {len(bw_paths)} B&W frames succeed")
        p0 = ok[0]["params"]
        check(np.allclose(p0["wb_low"], 1.0, atol=1e-4)
              and np.allclose(p0["wb_high"], 1.0, atol=1e-4),
              f"B&W wb ~[1,1,1] (it only evens per-channel slopes; this synthetic "
              f"scan has none: {[round(v, 6) for v in p0['wb_high']]})")
        # a TINTED scan: the colour stock, Dmin keeps the tint (B highest)
        check(p0["film_stock"] == 1,
              "tinted B&W scan gets the COLOUR stock (B&W stock can't divide a tint)")
        check(p0["Dmin"][2] > p0["Dmin"][0] > 0,
              f"tinted B&W Dmin keeps the base tint ({[round(v,3) for v in p0['Dmin']]})")
        _enc, lin = an.load_frame(ok[0]["path"], roll.get("vignette"))
        s = _spread(lin, p0)
        check(s < 4.0, f"tinted B&W render is near-neutral (spread {s:.2f}/255)")
        # darktable's B&W stock would print that tint (Dmin[0] on every channel)
        s0 = _spread(lin, dict(p0, film_stock=0))
        check(s0 > 3 * max(s, 1.0),
              f"the renderer honours film_stock 0 like darktable: same Dmin under "
              f"the B&W stock prints the tint (spread {s0:.2f}/255)")

        # --- off: force colour (until 2026-12-04 the analytical orange search
        # found no base on a grey roll and it errored; the NN chain runs it as
        # colour: colour stock, no B&W neutralization) ---
        frames_off, roll_off = an.process_roll(bw_paths, {}, bw_mode="off")
        okoff = [f for f in frames_off if not f["error"]]
        check(roll_off is not None and not roll_off.get("bw") and okoff
              and all(f["params"]["film_stock"] == 1 for f in okoff),
              "bw_mode=off forces colour (colour stock, no B&W mode)")

        # --- on: force B&W directly ---
        frames_on, roll_on = an.process_roll(bw_paths, {}, bw_mode="on")
        okon = [f for f in frames_on if not f["error"]]
        check(roll_on is not None and roll_on.get("bw") is True and okon
              and all(np.allclose(f["params"]["wb_high"], 1.0, atol=1e-4)
                      for f in okon),
              "bw_mode=on forces B&W")

        # --- a NEUTRAL (white-balanced) B&W scan: darktable's B&W stock ---
        neutral_paths = _make_roll(tmp, BW_NEUTRAL, "NT")
        frames_n, roll_n = an.process_roll(neutral_paths, {}, bw_mode="auto")
        okn = [f for f in frames_n if not f["error"]]
        check(roll_n is not None and roll_n.get("bw") is True and okn,
              "auto detects B&W on a neutral grey roll")
        if okn:
            pn = okn[0]["params"]
            check(pn["film_stock"] == 0, "neutral B&W scan gets the B&W stock (0)")
            check(pn["Dmin"][0] == pn["Dmin"][1] == pn["Dmin"][2],
                  f"... with a grey Dmin ({[round(v, 4) for v in pn['Dmin']]})")
            _enc, linn = an.load_frame(okn[0]["path"], roll_n.get("vignette"))
            sn = _spread(linn, pn)
            check(sn < 4.0, f"neutral B&W render is neutral (spread {sn:.2f}/255)")

        # --- auto keeps a real orange roll in colour ---
        orange_paths = _make_roll(tmp, ORANGE_TINT, "CL")
        frames_c, roll_c = an.process_roll(orange_paths, {}, bw_mode="auto")
        okc = [f for f in frames_c if not f["error"]]
        check(roll_c is not None and not roll_c.get("bw") and okc
              and all(f["params"]["film_stock"] == 1 for f in okc),
              "auto keeps an orange-base roll in colour (film_stock=1)")
        ftc = (roll_c or {}).get("film_type") or {}
        check(ftc.get("bw") is False and ftc.get("median_rg", 0) > ftc.get("threshold", 1),
              f"... by the bright pixels' colour ({ftc})")
        # a blank neutral lightfield/light-box shot in the selection (one huge
        # neutral bright cell) must not outvote the colour roll's frames
        import film_base_nn as fbn
        white_path = os.path.join(tmp, "LF_0000.tif")
        _write_tiff(white_path, np.full((180, 240, 3), 0.9, dtype=np.float32))
        fps = []
        for p in list(orange_paths) + [white_path]:
            _e, lin = an.load_frame(p, None)
            fps.append(fbn.frame_pixels(lin, 1.0))
        bw_o, info_o = fbn.film_type(fbn.roll_cells(fps))
        check(bw_o is False and info_o["median_rg"] > info_o["threshold"],
              f"an extra neutral lightfield frame keeps a colour roll colour ({info_o})")

        # --- per-frame scan tint (auto-WB jitter): every frame prints grey ---
        jit = [[0.012, 0.002, -0.014], [-0.006, 0.001, 0.005], [0.0, -0.004, 0.004]]
        jpaths = _make_roll(tmp, BW_NEUTRAL, "JT", jitter=jit)
        frames_j, roll_j = an.process_roll(jpaths, {}, bw_mode="auto")
        okj = [f for f in frames_j if not f["error"]]
        spreads = []
        for f in okj:
            _enc, linj = an.load_frame(f["path"], roll_j.get("vignette"))
            spreads.append(_spread(linj, f["params"]))
        check(roll_j and roll_j.get("bw") and len(okj) == 3 and max(spreads) < 1.0,
              f"per-frame tints: every frame neutralized from its own pixels "
              f"(spreads {[round(v, 2) for v in spreads]}/255)")
        check(all(f.get("bw_neutral") for f in okj)
              and len({tuple(round(v, 4) for v in f["params"]["Dmin"]) for f in okj}) > 1,
              "... each frame gets its own Dmin (bw_neutral recorded)")
        # one roll-wide Dmin (what sessions stored before) prints the jitter
        shared = dict(okj[0]["params"])
        _enc, lin1 = an.load_frame(okj[1]["path"], roll_j.get("vignette"))
        s_shared = _spread(lin1, dict(okj[1]["params"], Dmin=shared["Dmin"]))
        check(s_shared > 4.0,
              f"... a roll-wide Dmin would print frame 2 tinted ({s_shared:.1f}/255)")

        # --- a session stored before the per-frame neutralization: migrated ---
        old = []
        for f in okj:
            sd = an.frame_session_dict(f, roll_j)
            sd["bw_neutral"] = None
            sd["params"] = dict(sd["params"], Dmin=shared["Dmin"], film_stock=1,
                                wb_low=[1.0, 1.0, 1.0], wb_high=[1.0, 1.0, 1.0])
            old.append(sd)
        n_mig = an.neutralize_bw_frames(old)
        mspreads = []
        for sd in old:
            _enc, linm = an.load_frame(sd["negative_path"], sd.get("vignette"))
            mspreads.append(_spread(linm, sd["params"]))
        check(n_mig == 3 and max(mspreads) < 1.0
              and all(sd["bw_neutral"].get("migrated") for sd in old),
              f"neutralize_bw_frames: an old stored B&W session prints grey "
              f"({[round(v, 2) for v in mspreads]}/255)")
        check(an.neutralize_bw_frames(old) == 0,
              "... and leaves already-neutralized frames alone")

    # --- bw_film_stock threshold (0.002 D: 0.01 D is a visible ~7/255 cast) ---
    st, d = nm.bw_film_stock([0.40, 0.40, 0.40 * 10 ** 0.0024])  # 0.0016 D off grey
    check(st == 0 and d[0] == d[1] == d[2],
          "bw_film_stock: a sub-0.002-D tint stays the B&W stock, grey Dmin")
    st, _d = nm.bw_film_stock([0.40, 0.40, 0.40 * 10 ** 0.012])  # 0.008 D off grey
    check(st == 1, "bw_film_stock: a 0.008-D tint already takes the colour stock")
    st, ds = nm.bw_film_stock([[0.4, 0.4, 0.4], [0.4, 0.4, 0.4 * 10 ** 0.012]])
    check(st == 1 and len(ds) == 2,
          "bw_film_stock: ONE tinted frame puts the whole roll on the colour stock")
    # --- the neutral fit itself: offsets + slopes recovered, print exactly grey ---
    rng = np.random.default_rng(0)
    mden = rng.uniform(0.1, 1.2, 20000)
    dm = np.array([0.40, 0.38, 0.47])
    a_t, k_t = np.array([0.012, 0.002, -0.014]), np.array([1.01, 1.0, 0.99])
    px = dm / 10 ** (a_t + k_t * mden[:, None])
    a_f, k_f = nm.bw_neutral_fit(px, dm)
    d2, wl, wh = nm.bw_neutralize(dm, a_f, k_f)
    pr = {"film_stock": 1, "Dmin": d2, "wb_low": wl, "wb_high": wh, "D_max": 1.9,
          "offset": 0.02, "black": 0.1, "gamma": 4.5, "soft_clip": 0.75,
          "exposure": 1.2}
    out = nm.working_to_srgb(nm.render_negadoctor(px, pr)) * 255
    check(np.allclose(a_f, a_t, atol=1e-6) and np.allclose(k_f, k_t, atol=1e-6)
          and float((out.max(1) - out.min(1)).max()) < 1e-6,
          "bw_neutral_fit / bw_neutralize: offsets + slopes recovered, print grey")
    st, d = nm.bw_film_stock(list(BW_TINT))
    check(st == 1 and d == [float(v) for v in BW_TINT],
          "bw_film_stock: a visible tint -> colour stock, per-channel Dmin")
    check(nm.effective_dmin({"film_stock": 0, "Dmin": [0.4, 0.5, 0.6]}) == [0.4] * 3
          and nm.effective_dmin({"Dmin": [0.4, 0.5, 0.6]}) == [0.4, 0.5, 0.6],
          "effective_dmin: Dmin[0] everywhere for film_stock 0 (darktable)")

    if _fail:
        print(f"\n{_fail} CHECK(S) FAILED")
        sys.exit(1)
    print("\nALL B&W CHECKS PASSED")


if __name__ == "__main__":
    run()
