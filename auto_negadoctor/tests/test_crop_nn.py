"""NN crop stage (specs/08_nn_crop.md) — fixture-free.

  - the numpy forward pass production runs == the torch network it was trained as
    (incl. the masked GroupNorm on a padded batch)
  - the edge profiles + the decided margins are resolution-independent
  - the decision rule: quantile placement, the wide-rebate guard, the degenerate
    fallback; model save/load and its version guards
  - content_crop: the model's crop + provenance; no model / a colour model on a
    B&W roll -> no crop (ValueError: the analytical crop was removed 2026-12-04);
    a model that can't load raises
  - the crop stage's CROP_NN_MODEL constant (a `str` schema field)
  - END TO END on a synthetic two-roll dataset: a crop_nn session through the
    shared runner (leave-one-roll-out + final model + fitted_stage.json with its
    model pointer) and the calibration manager's "Adopt as stage preset" copying
    the model into a temp presets folder and pointing the stage at it.

Run: uv run python tests/test_crop_nn.py   (the torch parts need `uv sync --group nn`)
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(TESTS_DIR)))   # repo root
sys.path.insert(0, os.path.dirname(TESTS_DIR))
sys.path.insert(0, TESTS_DIR)
import auto_negadoctor as an  # noqa: E402
import crop_nn  # noqa: E402
import tuning  # noqa: E402

FAILURES = []
BASE = np.array([0.8, 0.42, 0.24], np.float32)      # film base (linear, orange)


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(name)


def synth_frame(h, w, margins, seed=0):
    """A negative scan: dark holder around a textured orange-ish scene, with a
    thin base-coloured rebate strip just inside the holder. margins = holder
    (l, t, r, b) as fractions; the 'true' content starts 0.004 further in."""
    rng = np.random.default_rng(seed)
    lin = (BASE[None, None, :] * 10 ** -rng.uniform(0.1, 1.2, (h, w, 1))
           * rng.uniform(0.9, 1.1, (h, w, 3))).astype(np.float32)
    l, t, r, b = (int(round(m * d)) for m, d in zip(margins, (w, h, w, h)))
    reb = max(1, int(round(0.004 * w)))
    inner = lin.copy()
    lin[:] = BASE * 0.85                                         # rebate everywhere…
    lin[t + reb:h - b - reb, l + reb:w - r - reb] = \
        inner[t + reb:h - b - reb, l + reb:w - r - reb]          # …scene inside
    hold = np.full((h, w), True)
    hold[t:h - b, l:w - r] = False
    lin[hold] = 0.004                                            # opaque holder
    gt = [(l + reb) / w, (t + reb) / h, (r + reb) / w, (b + reb) / h]
    return lin, gt


def random_model(members=2, ch=8, dil=(1, 2, 4), seed=0, quantile=0.8):
    rng = np.random.default_rng(seed)
    cin = crop_nn.N_INPUT
    W = {"mu": rng.normal(0, 0.1, cin).astype(np.float32),
         "sd": rng.uniform(0.5, 1.5, cin).astype(np.float32)}
    for k in range(members):
        p = f"m{k}."
        W[p + "inp.w"] = rng.normal(0, 0.2, (ch, cin)).astype(np.float32)
        W[p + "inp.b"] = rng.normal(0, 0.1, ch).astype(np.float32)
        for i in range(len(dil)):
            q = f"{p}b{i}."
            W[q + "n1.g"] = rng.uniform(0.5, 1.5, ch).astype(np.float32)
            W[q + "n1.b"] = rng.normal(0, 0.1, ch).astype(np.float32)
            W[q + "c1.w"] = rng.normal(0, 0.2, (ch, ch, 3)).astype(np.float32)
            W[q + "c1.b"] = rng.normal(0, 0.1, ch).astype(np.float32)
            W[q + "n2.g"] = rng.uniform(0.5, 1.5, ch).astype(np.float32)
            W[q + "n2.b"] = rng.normal(0, 0.1, ch).astype(np.float32)
            W[q + "c2.w"] = rng.normal(0, 0.2, (ch, ch)).astype(np.float32)
            W[q + "c2.b"] = rng.normal(0, 0.1, ch).astype(np.float32)
        W[p + "out.w"] = rng.normal(0, 0.2, (1, ch)).astype(np.float32)
        W[p + "out.b"] = np.zeros(1, np.float32)
    meta = {"kind": crop_nn.MODEL_KIND, "feature_version": crop_nn.FEATURE_VERSION,
            "arch": {"channels": ch, "dilations": list(dil), "groups": 4},
            "members": members, "quantile": quantile, "wide_guard": True}
    return crop_nn.CropModel(meta, W)


# ---------------------------------------------------------------------------

def test_numpy_matches_torch():
    print("numpy forward (production) == torch EdgeNet (training):")
    try:
        import torch
        import crop_nn_net
    except ImportError:
        print("  [SKIP] torch not installed (uv sync --group nn)")
        return
    torch.manual_seed(3)
    nets = [crop_nn_net.EdgeNet(crop_nn.N_INPUT, 16, (1, 2, 4, 8), 4, 0.0).eval()
            for _k in range(2)]
    for net in nets:
        for prm in net.parameters():
            prm.data += 0.1 * torch.randn_like(prm)
    rng = np.random.default_rng(0)
    mu = rng.normal(0, 0.1, crop_nn.N_INPUT).astype(np.float32)
    sd = rng.uniform(0.5, 1.5, crop_nn.N_INPUT).astype(np.float32)
    meta = {"kind": crop_nn.MODEL_KIND, "feature_version": crop_nn.FEATURE_VERSION,
            "arch": {"channels": 16, "dilations": [1, 2, 4, 8], "groups": 4},
            "members": 2, "quantile": 0.8}
    model = crop_nn.CropModel(meta, crop_nn_net.export_weights(nets, mu, sd))
    lens = (600, 900, 333, 37)
    profs = [rng.normal(0, 1, (crop_nn.N_PROFILE, n)).astype(np.float32) for n in lens]
    dn = model.distributions(profs)
    # torch: ONE padded batch (masked GroupNorm must ignore the padding)
    X = np.zeros((4, crop_nn.N_INPUT, crop_nn.MAX_BINS), np.float32)
    M = np.zeros((4, crop_nn.MAX_BINS), bool)
    for e, p in enumerate(profs):
        X[e, :, :p.shape[1]] = crop_nn.edge_input(p, e)
        M[e, :p.shape[1]] = True
    xt = ((torch.from_numpy(X) - torch.from_numpy(mu)[None, :, None])
          / torch.from_numpy(sd)[None, :, None] * torch.from_numpy(M)[:, None])
    with torch.no_grad():
        pt = torch.stack([torch.softmax(n(xt, torch.from_numpy(M)), 1)
                          for n in nets]).mean(0).numpy()
    err = max(float(np.abs(dn[e] - pt[e, :lens[e]]).max()) for e in range(4))
    check("ensemble distributions equal (padded batch vs unpadded numpy)",
          err < 1e-5, f"max |dp| {err:.2e}")
    check("nothing leaks past a profile's end", float(pt[3, lens[3]:].sum()) < 1e-6)


def test_column_stats_match_numpy():
    print("standardizer stats, a few columns at a time == one numpy call:")
    try:
        import crop_nn_net
    except ImportError:
        print("  [SKIP] torch not installed (uv sync --group nn)")
        return
    rng = np.random.default_rng(7)
    # like the trainer's X / M: float32, many items, a channel count that isn't
    # a multiple of the block; `flat` = what build_model reduced before
    X = (rng.lognormal(0, 1.5, (900, crop_nn.N_INPUT, 300)) - 2).astype(np.float32)
    M = rng.random((900, 300)) < 0.8
    mu, sd = crop_nn_net._column_stats(X, M)
    flat = np.transpose(X, (0, 2, 1))[M]
    mu0 = flat.mean(axis=0, dtype=np.float64)
    sd0 = flat.std(axis=0, dtype=np.float64)
    check("float64 mean / std bit-equal to the one-shot call",
          np.array_equal(mu, mu0) and np.array_equal(sd, sd0),
          f"max |dmu| {np.abs(mu - mu0).max():.2e}, |dsd| {np.abs(sd - sd0).max():.2e}")
    check("and the float32 standardizer the model stores",
          np.array_equal(mu.astype(np.float32), mu0.astype(np.float32))
          and np.array_equal((sd + 1e-3).astype(np.float32),
                             (sd0 + 1e-3).astype(np.float32)))


def test_resolution_invariance():
    print("profiles + decided margins don't depend on the export size:")
    margins = (0.03, 0.025, 0.035, 0.02)
    lin, _gt = synth_frame(400, 600, margins, seed=1)
    lin2 = np.repeat(np.repeat(lin, 2, axis=0), 2, axis=1)    # exact 2x copy
    p1, c1 = crop_nn.edge_profiles(lin, BASE)
    p2, c2 = crop_nn.edge_profiles(lin2, BASE)
    check("same canonical size", c1 == c2, f"{c1} vs {c2}")
    d = max(float(np.abs(a - b).max()) for a, b in zip(p1, p2))
    check("profiles ~equal at W and 2W", d < 0.05, f"max |d| {d:.4f}")
    m = random_model()
    # (a random model's distributions are broad: read a low quantile so the
    # crop isn't degenerate — the point is equality across sizes)
    b1, i1 = m.predict(lin, BASE, quantile=0.03)
    b2, i2 = m.predict(lin2, BASE, quantile=0.03)
    fr = np.abs(np.array(i1["margins"]) - np.array(i2["margins"])).max()
    check("decided margins equal as fractions", fr < 0.002, f"{fr:.4f}")
    check("px margins scale 2x", all(abs(2 * a - b) <= 2 for a, b in zip(b1, b2)),
          f"{b1} vs {b2}")
    check("profile lengths: 0.6 of the dim, capped", [p.shape[1] for p in p1]
          == [900, 600, 900, 600], [p.shape[1] for p in p1])


def _item(dists, canon=(1000, 1500), dims=(1336, 1998), profiles=None):
    """A decide_roll item; profiles default to all-zero (no wide-rebate band)."""
    if profiles is None:
        profiles = [np.zeros((crop_nn.N_PROFILE, len(d)), np.float32) for d in dists]
    return {"dists": dists, "canon": canon, "dims_hw": dims, "profiles": profiles}


def _wide_profile(n=900, holder=40, start=75, end=700, band_hue=0.003):
    """An edge profile with a deliberately scanned wide rebate: holder lines, its
    shadow, then solid base-coloured lines up to `end`."""
    prof = np.zeros((crop_nn.N_PROFILE, n), np.float32)
    prof[crop_nn._I_LREL12, :holder] = 1.0
    prof[crop_nn._I_REBATE, start:end] = 0.95
    prof[crop_nn._I_BAND_HUE, :] = band_hue
    return prof


def test_decide():
    print("roll decision (quantile, wide-rebate check, roll guard, fallback):")
    p = np.zeros(900)
    p[30] = 1.0                                          # all mass on bin 30
    dists = [p, p[:600], p, p[:600]]
    (border, info), = crop_nn.decide_roll([_item(dists)], quantile=0.83)
    check("a point mass decides its own bin (any quantile)",
          abs(info["margins"][0] - 30 / 1500) < 0.0006
          and abs(info["margins"][1] - 30 / 1000) < 0.0006, info["margins"])
    two = np.zeros(900)
    two[20], two[40] = 0.5, 0.5
    d2 = [two, two[:600], two, two[:600]]
    (_b, i_lo), = crop_nn.decide_roll([_item(d2)], quantile=0.3)
    (_b, i_hi), = crop_nn.decide_roll([_item(d2)], quantile=0.8)
    check("a higher quantile trims further in", i_hi["margins"][0] > i_lo["margins"][0],
          f"{i_lo['margins'][0]} vs {i_hi['margins'][0]}")
    # the model's own wide-rebate check (no analytical crop)
    band = _wide_profile()
    d = crop_nn.wide_rebate(band, 1500)
    check("wide_rebate finds the band's end (+ pad)",
          d is not None and abs(d - (700 / 1500 + crop_nn.WIDE_PAD_FRAC)) < 1e-6, d)
    check("...not without an end inside the profile",
          crop_nn.wide_rebate(_wide_profile(end=900), 1500) is None)
    check("...not when the band's colour is off the base",
          crop_nn.wide_rebate(_wide_profile(band_hue=0.02), 1500) is None)
    check("...not when it starts far past the holder (scene, not rebate)",
          crop_nn.wide_rebate(_wide_profile(start=200), 1500) is None)
    bi = np.zeros(900)
    bi[30], bi[700] = 0.85, 0.15                         # the net keeps a mode there
    profs = [band, np.zeros((crop_nn.N_PROFILE, 600), np.float32),
             np.zeros((crop_nn.N_PROFILE, 900), np.float32),
             np.zeros((crop_nn.N_PROFILE, 600), np.float32)]
    (border, info), = crop_nn.decide_roll([_item([bi, p[:600], p, p[:600]],
                                                 profiles=profs)], quantile=0.83)
    check("a wide rebate the network supports moves the line to the band's end",
          info["source"][0] == "wide rebate"
          and abs(info["margins"][0] - d) < 1e-4, info["source"])
    (border, info), = crop_nn.decide_roll([_item(dists, profiles=profs)], quantile=0.83)
    check("...one the network gives no support is not used",
          border[0] < 100 and "unsupported" in info["source"][0], info["source"])
    (border, info), = crop_nn.decide_roll([_item([bi, p[:600], p, p[:600]],
                                                 profiles=profs)],
                                          quantile=0.83, use_wide=False)
    check("check off: the network decides", border[0] < 100, border)
    # the roll guard: an edge cut far deeper than the roll's median takes it
    cut = np.zeros(900)
    cut[450] = 1.0                     # 30% of the width
    mild = np.zeros(900)
    mild[180] = 1.0                    # 12% of the width
    items = [_item(dists) for _i in range(4)] + [_item([cut, p[:600], mild, p[:600]])]
    res = crop_nn.decide_roll(items, quantile=0.83)
    b5, i5 = res[-1]
    check("roll guard: a cut 28% deeper than the roll's median takes the median",
          i5["source"][0].startswith("guard:") and b5[0] == res[0][0][0],
          i5["source"])
    check("...a cut 10% deeper stays the network's",
          i5["source"][2] == "nn" and b5[2] > res[0][0][2], i5["source"])
    # ...a wide-rebate edge is exempt (and stays out of the median)
    items = [_item(dists) for _i in range(4)] + [
        _item([bi, p[:600], p, p[:600]], profiles=profs)]
    res = crop_nn.decide_roll(items, quantile=0.83)
    check("...a wide-rebate edge is exempt", res[-1][1]["source"][0] == "wide rebate",
          res[-1][1]["source"])
    # a degenerate frame takes the roll's median crop; alone it has none
    deep = np.zeros(900)
    deep[700] = 1.0                    # ~47% (left/right) / 70% (top/bottom) in
    items = [_item(dists) for _i in range(3)] + [_item([deep, deep[:600], deep,
                                                        deep[:600]])]
    res = crop_nn.decide_roll(items, quantile=0.83)
    check("a degenerate frame takes the roll's median crop (edge by edge: guard)",
          res[-1][0] == res[0][0]
          and all(str(x).startswith("guard:") for x in res[-1][1]["source"]),
          res[-1][1]["source"])
    # a frame degenerate WITHOUT any edge past the guard: the whole-frame fallback
    half = np.zeros(900)
    half[int(0.405 * 1500)] = 1.0      # 40.5% each side -> 81% of the width
    hh = np.zeros(600)
    hh[30] = 1.0
    mid = np.zeros(900)
    mid[int(0.32 * 1500)] = 1.0        # the roll's frames sit at 32% (within 10%)
    items = [_item([mid, hh, mid, hh]) for _i in range(3)] + [_item([half, hh, half, hh])]
    res = crop_nn.decide_roll(items, quantile=0.83)
    check("...and a degenerate frame within the guard takes it whole (fallback)",
          res[-1][0] == res[0][0] and "fallback" in res[-1][1],
          (res[-1][0], res[-1][1].get("fallback")))
    (border, info), = crop_nn.decide_roll([_item([deep, deep[:600], deep, deep[:600]])],
                                          quantile=0.83)
    check("...alone (no roll median) it reports an error, no crop",
          border is None and "error" in info, info)


def test_model_io(tmp):
    print("model save / load / guards:")
    m = random_model()
    d = Path(tmp) / "m1"
    m.save(d)
    m2 = crop_nn.CropModel.load(d)
    prof = [np.random.default_rng(1).normal(0, 1, (crop_nn.N_PROFILE, n))
            .astype(np.float32) for n in (900, 600, 900, 600)]
    same = all(np.allclose(a, b) for a, b in
               zip(m.distributions(prof), m2.distributions(prof)))
    check("save -> load reproduces the distributions", same)
    check("resolve by model folder", crop_nn.resolve_model_dir(d) == d)
    meta = json.loads((d / crop_nn.META_FILE).read_text())
    meta["feature_version"] = crop_nn.FEATURE_VERSION + 1
    (d / crop_nn.META_FILE).write_text(json.dumps(meta))
    try:
        crop_nn.CropModel.load(d)
        check("a model with another feature version is refused", False)
    except ValueError:
        check("a model with another feature version is refused", True)
    try:
        crop_nn.resolve_model_dir(Path(tmp) / "nope")
        check("a missing model raises FileNotFoundError", False)
    except FileNotFoundError:
        check("a missing model raises FileNotFoundError", True)


def test_content_crop(tmp):
    print("content_crop (the pipeline's crop call):")
    lin, _gt = synth_frame(400, 600, (0.03, 0.025, 0.035, 0.02), seed=2)
    cfg = an.DEFAULT_TUNING._replace(CROP_NN_MODEL="", CROP_NN_MODEL_BW="")
    try:
        an.content_crop(lin, BASE, cfg)
        check("no model -> no crop (ValueError, nothing analytical)", False)
    except ValueError as e:
        check("no model -> no crop (ValueError, nothing analytical)",
              "names no crop model" in str(e), e)
    d = Path(tmp) / "cc_model"
    random_model(quantile=0.03).save(d)      # low quantile: a non-degenerate crop
    cfg_nn = cfg._replace(CROP_NN_MODEL=str(d))
    border, extra = an.content_crop(lin, BASE, cfg_nn)
    check("the model's crop is used (not the degenerate fallback)",
          "fallback" not in extra.get("crop_nn", {}) and "error" not in
          extra.get("crop_nn", {}), extra.get("crop_nn"))
    want, _info = crop_nn.CropModel.load(d).predict(lin, BASE)
    check("model set -> its crop", border == tuple(want), f"{border} vs {want}")
    check("provenance: the model info, no analytical crop",
          "border_analytical" not in extra
          and extra.get("crop_nn", {}).get("model") == d.name, extra.get("crop_nn"))
    try:
        an.content_crop(lin, BASE, cfg_nn, bw=True)
        check("B&W roll + a colour model -> no crop (ValueError)", False)
    except ValueError as e:
        check("B&W roll + a colour model -> no crop (ValueError)",
              "MONO" in str(e), e)
    # a MONO model reads frames in grey: it crops B&W rolls too
    dm = Path(tmp) / "cc_model_mono"
    mm = random_model(quantile=0.03)
    mm.meta["mono"] = True
    mm.save(dm)
    border, extra = an.content_crop(lin, BASE, cfg._replace(CROP_NN_MODEL=str(dm)),
                                    bw=True)
    want, _info = crop_nn.CropModel.load(dm).predict(lin, BASE)
    check("B&W roll + a mono model -> its crop", border == tuple(want)
          and "error" not in extra.get("crop_nn", {}), extra.get("crop_nn"))
    # CROP_NN_MODEL_BW: the B&W rolls' crop; colour rolls keep CROP_NN_MODEL
    both = cfg._replace(CROP_NN_MODEL=str(d), CROP_NN_MODEL_BW=str(dm))
    b_bw, x_bw = an.content_crop(lin, BASE, both, bw=True)
    b_col, x_col = an.content_crop(lin, BASE, both)
    check("CROP_NN_MODEL_BW crops B&W, CROP_NN_MODEL colour",
          b_bw == tuple(want) and x_bw["crop_nn"].get("model") == dm.name
          and x_col["crop_nn"].get("model") == d.name, (x_bw, x_col))
    try:
        an.content_crop(lin, BASE, cfg._replace(CROP_NN_MODEL_BW=str(d)), bw=True)
        check("a COLOUR model named as the B&W crop is not run on B&W", False)
    except ValueError as e:
        check("a COLOUR model named as the B&W crop is not run on B&W", True, e)
    # mono profiles are blind to hue: the same channel mean, any colour
    grey = np.repeat(lin.mean(axis=2, keepdims=True), 3, axis=2)
    pa, _ = crop_nn.edge_profiles(lin, BASE, mono=True)
    pb, _ = crop_nn.edge_profiles(grey, np.full(3, float(np.mean(BASE))), mono=True)
    check("mono profiles ignore colour (frame + base greyed first)",
          all(np.allclose(a, b, atol=1e-5) for a, b in zip(pa, pb)))
    try:
        an.content_crop(lin, BASE, cfg._replace(CROP_NN_MODEL="no_such_model"))
        check("a missing model raises (no silent analytical fallback)", False)
    except FileNotFoundError:
        check("a missing model raises (no silent analytical fallback)", True)


def test_schema_field():
    print("CROP_NN_MODEL in the crop stage:")
    flat0 = tuning.to_mapping(tuning.load("default"))
    flat0.pop("CROP_NN_MODEL")
    cfg = tuning.from_mapping(flat0)
    check("a preset without it loads with '' (no crop model)", cfg.CROP_NN_MODEL == "")
    check("it belongs to the crop stage", tuning.STAGE_OF["CROP_NN_MODEL"] == "crop")
    flat = dict(tuning.to_mapping(cfg), CROP_NN_MODEL="mymodel")
    c2 = tuning.from_mapping(flat)
    check("a str field keeps its value", c2.CROP_NN_MODEL == "mymodel")
    check("the crop stage digest changes with the model name",
          tuning.stage_digest(cfg, "crop") != tuning.stage_digest(c2, "crop"))
    check("other stages' digests don't",
          tuning.stage_digest(cfg, "inversion") == tuning.stage_digest(c2, "inversion"))


# ---------------------------------------------------------------------------
# End to end on a synthetic dataset
# ---------------------------------------------------------------------------

def _synth_datasets():
    """Two 'rolls' x 6 frames in crop_nn_dataset's format (built from synthetic
    frames through the production feature code). The baseline (the base preset's
    own crop) is the truth pushed 1% inward — the network must learn to beat it."""
    out = {}
    for r, rid in enumerate(("R1", "R2")):
        frames = []
        for k in range(6):
            rng = np.random.default_rng(100 * r + k)
            margins = tuple(rng.uniform(0.02, 0.05, 4))
            lin, gt = synth_frame(240, 360, margins, seed=100 * r + k)
            prof, canon = crop_nn.edge_profiles(lin, BASE)
            h, w = lin.shape[:2]
            ana = [int(round((g + 0.01) * d)) for g, d in zip(gt, (w, h, w, h))]
            x, y = gt[0], gt[1]
            frames.append({"stem": f"F{k}", "views": [[p.astype(np.float16) for p in prof]],
                           "canon": list(canon), "dims": [h, w],
                           "gt_rect": [x, y, 1 - x - gt[2], 1 - y - gt[3]],
                           "gt_margins": gt, "baseline": ana})
        out[rid] = {"roll": rid, "preset": "synthetic", "bw": False, "frames": frames}
    return out


def test_end_to_end(tmp):
    print("crop_nn session (runner) -> fitted_stage.json -> manager adopt:")
    try:
        import torch  # noqa: F401
    except ImportError:
        print("  [SKIP] torch not installed (uv sync --group nn)")
        return
    import crop_nn_dataset
    import run_calibration as rc
    ds = _synth_datasets()
    o_load, o_dir, o_disc = crop_nn_dataset.load_roll, rc.CALIB_DIR, rc.discover_image_rolls
    crop_nn_dataset.load_roll = (lambda roll, preset, jv=2, log=print, rebuild=False,
                                 mono=False: ds[roll["id"]])
    rc.CALIB_DIR = Path(tmp) / "calibrations"
    rc.discover_image_rolls = lambda roll_ids=None: [{"id": "R1"}, {"id": "R2"}]
    o_calib = crop_nn.CALIB_DIR
    crop_nn.CALIB_DIR = rc.CALIB_DIR
    try:
        session = rc.run_session({"kind": "crop_nn", "rolls": ["R1", "R2"], "fit": {
            "method": "train", "cross_validate": True, "cv_final_fit": True,
            "epochs": 300, "batch_edges": 16, "channels": 8, "dilations": "1,2,4,8",
            "ensemble": 1, "jitter_views": 0, "device": "cpu",
            "tolerances": {"containment_weight": 5.0}}})
    finally:
        crop_nn_dataset.load_roll = o_load
        rc.discover_image_rolls = o_disc
    try:
        res = json.loads((session / "results.json").read_text())
        agg = res["aggregate"]
        check("held-out objective beats the 1%-off baseline",
              agg["objective"] < agg["base_objective"],
              f"{agg['base_objective']:.4f} -> {agg['objective']:.4f}")
        check("held-out median edge error < 0.5% of the dimension",
              agg["median_edge_err"] < 0.005, f"{100 * agg['median_edge_err']:.2f}%")
        check("final model written", (session / "model" / "model.json").is_file())
        st = json.loads((session / "fitted_stage.json").read_text())
        meta = st["_meta"]
        check("fitted_stage = the crop stage with CROP_NN_MODEL -> this session",
              st["nn"]["CROP_NN_MODEL"] == session.name and meta["stage"] == "crop"
              and meta["model_field"] == "CROP_NN_MODEL" and meta["kind"] == "crop_nn",
              json.dumps(meta)[:200])
        check("provenance: base preset + upstream vignette/film_base",
              set((meta.get("upstream") or {})) == {"vignette", "film_base"}, meta)
        check("the session name resolves to its model until adopted",
              crop_nn.resolve_model_dir(session.name) == session / "model")
        fr = res["crop_nn"]["folds"]
        check("every fold's model is kept (folds/<roll>/, heldout_baseline)",
              {f["roll"] for f in fr} == {"R1", "R2"}
              and all((session / f["fold_model"] / "model.json").is_file()
                      and crop_nn.CropModel.load(session / f["fold_model"])
                      .meta.get("fold_held_out") == f["roll"] for f in fr),
              [f.get("fold_model") for f in fr])
        check("report names base preset + verdict",
              "- base preset:" in (session / "report.md").read_text(encoding="utf-8")
              and agg.get("verdict") in ("ADOPT", "DO NOT ADOPT"))
        _manager_adopt(session, tmp)
    finally:
        rc.CALIB_DIR, crop_nn.CALIB_DIR = o_dir, o_calib


def test_mono_cv_holds_out_bw_only():
    """2026-12-09 (user: "Shouldn't it apply just to bw rolls?"): a MONO model only
    crops B&W rolls and is judged on them, so its cross-validation holds out only
    the B&W rolls — the colour rolls still train every fold (in grey)."""
    print("crop_nn mono cross-validation: only the B&W rolls are held out:")
    try:
        import torch  # noqa: F401
    except ImportError:
        print("  [SKIP] torch not installed (uv sync --group nn)")
        return
    import crop_nn_dataset
    import crop_nn_train
    ds = {}
    for r, rid in enumerate(("C1", "B1", "C2")):
        frames = []
        for k in range(4):
            rng = np.random.default_rng(100 * r + k)
            margins = tuple(rng.uniform(0.02, 0.05, 4))
            lin, gt = synth_frame(240, 360, margins, seed=100 * r + k)
            prof, canon = crop_nn.edge_profiles(lin, BASE, mono=True)
            h, w = lin.shape[:2]
            x, y = gt[0], gt[1]
            frames.append({"stem": f"F{k}", "views": [[p.astype(np.float16) for p in prof]],
                           "canon": list(canon), "dims": [h, w],
                           "gt_rect": [x, y, 1 - x - gt[2], 1 - y - gt[3]],
                           "gt_margins": gt, "baseline": [int(round((g + 0.01) * d))
                                                          for g, d in zip(gt, (w, h, w, h))]})
        ds[rid] = {"roll": rid, "preset": "synthetic", "bw": rid.startswith("B"),
                   "frames": frames}
    seen, logs = [], []
    o_load = crop_nn_dataset.load_roll

    def load(roll, preset, jv=2, log=print, rebuild=False, mono=False):
        seen.append(mono)
        return ds[roll["id"]]

    crop_nn_dataset.load_roll = load
    try:
        res = crop_nn_train.train(
            [{"id": r} for r in ds], {"fit": {
                "method": "train", "cross_validate": True, "cv_final_fit": False,
                "mono": 1, "epochs": 20, "batch_edges": 16, "channels": 8,
                "dilations": "1,2", "ensemble": 1, "jitter_views": 0,
                "device": "cpu", "tolerances": {"containment_weight": 5.0}}},
            log=logs.append)
    finally:
        crop_nn_dataset.load_roll = o_load
    folds = res["crop_nn"]["folds"]
    check("mono data loaded for every roll (the colour ones in grey)",
          seen == [True, True, True], seen)
    check("only the B&W roll is held out", [f["roll"] for f in folds] == ["B1"],
          [f["roll"] for f in folds])
    check("…its fold trained on both colour rolls",
          any("hold out B1 (4 frames), train on 8" in m for m in logs),
          [m for m in logs if "hold out" in m])
    check("the out-of-fold records + the verdict are the B&W roll's",
          {r["roll"] for r in res["per_frame"]} == {"B1"}
          and res["verdict"]["judged_rolls"] == ["B1"], res["verdict"])


def _manager_adopt(session, tmp):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets
    from common.calibration import calib_ui
    from common.calibration.schema import TuningSchema
    import run_calibration as rc
    base = tuning.load("default")
    d = Path(tmp) / "presets"
    s = TuningSchema(tuning.FIELDS, tuning.GROUPS, str(d), pipeline=tuning.PIPELINE)
    for st in s.PIPELINE:
        s.dump_stage(base, st, s.stage_path(st, "default"), {"stage": st})
    s.dump_composite({st: "default" for st in s.PIPELINE}, s.preset_path("default"))

    class TmpAdapter(rc.NegaAdapter):
        schema = s

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    ui = calib_ui.CalibManagerUI(TmpAdapter(), rc.__file__, rc.CALIB_DIR / "configs")
    answers = iter(["nn_synth", "default__nn_synth"])
    o_get = QtWidgets.QInputDialog.getText
    o_q, o_i = QtWidgets.QMessageBox.question, QtWidgets.QMessageBox.information
    o_c = QtWidgets.QMessageBox.critical
    errors = []
    QtWidgets.QInputDialog.getText = staticmethod(lambda *a, **k: (next(answers), True))
    QtWidgets.QMessageBox.question = staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Yes)
    QtWidgets.QMessageBox.information = staticmethod(lambda *a, **k: None)
    QtWidgets.QMessageBox.critical = staticmethod(lambda *a, **k: errors.append(a[2]))
    o_sel = ui._selected_session
    ui._selected_session = lambda: session
    o_stage = crop_nn.STAGE_DIR
    crop_nn.STAGE_DIR = Path(s.stage_dir("crop"))
    try:
        ui._adopt_stage()
        check("adopt raised no error box", not errors, errors)
        sp = Path(s.stage_path("crop", "nn_synth"))
        body = json.loads(sp.read_text())
        check("stage preset written, pointing at the adopted model name",
              body["nn"]["CROP_NN_MODEL"] == "nn_synth")
        check("model folder copied beside it",
              (sp.parent / "nn_synth" / crop_nn.META_FILE).is_file()
              and crop_nn.resolve_model_dir("nn_synth") == sp.parent / "nn_synth")
        cfg, info = s.load_with_info("default__nn_synth")
        check("new preset = default with the NN crop stage",
              cfg.CROP_NN_MODEL == "nn_synth"
              and info["stages"]["crop"]["ref"] == "nn_synth", s.describe("default__nn_synth"))
        check("its upstream matches: no warning", info["warnings"] == [], info["warnings"])
        groups = ui._stage_groups()
        lbl = {g[0]: g[1] for g in groups}
        check("manager numbers crop_nn as the crop stage (3.); the retired "
              "analytical crop kind is listed as history",
              lbl.get("crop_nn", "").startswith("3. crop_nn")
              and lbl.get("crop", "").startswith("✕ crop"),
              [g[1][:20] for g in groups])
    finally:
        crop_nn.STAGE_DIR = o_stage
        QtWidgets.QInputDialog.getText = o_get
        QtWidgets.QMessageBox.question, QtWidgets.QMessageBox.information = o_q, o_i
        QtWidgets.QMessageBox.critical = o_c
        ui._selected_session = o_sel
        ui.close()


def main():
    sys.stdout.reconfigure(errors="replace")
    test_numpy_matches_torch()
    test_column_stats_match_numpy()
    test_resolution_invariance()
    test_decide()
    test_schema_field()
    with tempfile.TemporaryDirectory() as tmp:
        test_model_io(tmp)
        test_content_crop(tmp)
        test_end_to_end(tmp)
    test_mono_cv_holds_out_bw_only()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        sys.exit(1)
    print("ALL NN-CROP TESTS PASSED")


if __name__ == "__main__":
    main()
