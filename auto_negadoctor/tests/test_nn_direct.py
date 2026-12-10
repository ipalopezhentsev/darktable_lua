"""Direct NN inversion (specs/09_nn_inversion_direct.md) — fixture-free.

  - the numpy decision-space decoder + network production runs == the torch twins
    the model is trained through (float64 exact)
  - the inputs are resolution-independent (an exact 2x frame gives the same)
  - the closed-form PRIOR fit recovers a decision-space setting exactly (a zero
    network output reproduces it), in both tone modes
  - model save/load + its kind / feature-version guards
  - process_roll with the inversion stage's INVERSION_NN_MODEL: the model's params
    ARE the inversion (provenance in the session dict); no model named, a model
    that can't load, or a B&W roll under a model without a B&W prior FAILS the
    roll (the analytical inversion was removed 2026-12-05); inversion=False stops
    after crop + Dmin (the trainers' dataset path)
  - the inversion stage's INVERSION_NN_MODEL constant (a `str` schema field)
  - END TO END on a synthetic two-roll dataset: an inversion_nn_direct session
    through the shared runner (leave-one-roll-out + final model +
    fitted_stage.json pointing at it) and the calibration manager's "Adopt as
    stage preset" installing it into a temp presets folder.

Run: uv run python tests/test_nn_direct.py   (the torch parts need `uv sync --group nn`)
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
import nega_model as nm  # noqa: E402
import nn_direct as nd  # noqa: E402
import tuning  # noqa: E402

FAILURES = []
DMIN = np.array([0.8, 0.42, 0.24])
PRIOR = {"D_max": np.log(1.9), "offset": 0.02, "gamma": np.log(4.7), "soft_clip": 0.68,
         "wb_low": [0.1, -0.05, -0.05], "wb_low_gray": 0.4,
         "wb_high": [0.15, 0.05, -0.2], "wb_high_gray": 0.6,
         "tone_lo": 0.35, "tone_hi": 0.985}


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(name)


def _has_torch():
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        print("  [SKIP] torch not installed (uv sync --group nn)")
        return False


def synth_negative(h, w, seed=0, cast=(0.0, 0.05, 0.12), spread=1.0):
    """A colour negative: Dmin * 10^-density with a smooth textured scene, a cast
    per channel and a dark holder border."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w] / max(h, w)
    scene = (0.2 + 0.9 * spread * (0.5 + 0.5 * np.sin(6 * xx + 3 * seed) * np.cos(4 * yy))
             + 0.05 * rng.standard_normal((h, w)))
    d = scene[..., None] * (1.0 + np.asarray(cast))[None, None] + 0.03
    lin = DMIN[None, None] * 10.0 ** (-d)
    b = max(2, h // 25)
    lin[:b], lin[-b:], lin[:, :b], lin[:, -b:] = 0.002, 0.002, 0.002, 0.002
    return lin, (b + 1, b + 1, b + 1, b + 1)


def random_samples(rng, n, s=512):
    """Pixel-sample densities (n, s, 3) like a crop's: a spread scene + a cast."""
    base = rng.uniform(0.0, 1.7, (n, s, 1))
    return base * (1.0 + rng.uniform(-0.1, 0.2, (n, 1, 3))) + rng.uniform(0, 0.05, (n, s, 3))


def random_anchors(rng, n):
    return np.stack([np.stack([rng.uniform(0.02, 0.2, 3), rng.uniform(1.0, 1.7, 3),
                               rng.uniform(0.15, 0.5, 3), rng.uniform(0.9, 1.5, 3)])
                     for _i in range(n)])


# ---------------------------------------------------------------------------

def test_numpy_matches_torch():
    print("numpy runtime == torch twins (decoder + network):")
    if not _has_torch():
        return
    import torch
    import nn_direct_net as net
    rng = np.random.default_rng(0)
    for tone in nd.TONE_MODES:
        for gray in (True, False):
            g = rng.uniform(-1, 1, (64, nd.N_OUT))
            A = random_anchors(rng, 64)
            S = random_samples(rng, 64)
            prior = dict(PRIOR)
            if tone == "free":
                prior.update(tone_lo=0.1, tone_hi=np.log(1.2))
            modes = {"tone": tone, "wb_gray": gray}
            want = nd.decode(g, A, prior, modes, S)
            got = net.decode_t(torch.tensor(g, dtype=torch.float64),
                               torch.tensor(A, dtype=torch.float64),
                               net.prior_tensors(prior, "cpu", torch.float64), modes, 0.0,
                               torch.tensor(S, dtype=torch.float64))
            err = max(float(np.abs(want[k] - got[k].numpy()).max()) for k in want)
            check(f"decode tone={tone} wb_gray={gray}: max |numpy - torch| < 1e-12",
                  err < 1e-12, f"{err:.2e}")
    m = net.NegaNet(nd.N_FEATURES, nd.N_OUT, (16, 8), 0.3, 0.2).double().eval()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.3)
    x = rng.standard_normal((20, nd.N_FEATURES))
    with torch.no_grad():
        want = m(torch.tensor(x)).numpy()
    got = nd.forward(net.export_member(m, "m0."), "m0.", 2, x)
    check("network forward: max |numpy - torch| < 1e-10",
          np.abs(want - got).max() < 1e-10, f"{np.abs(want - got).max():.2e}")


def test_resolution_invariance():
    print("inputs are resolution-independent:")
    lin, border = synth_negative(200, 300, seed=1)
    big = np.repeat(np.repeat(lin, 2, axis=0), 2, axis=1)
    ctx = np.zeros(nd.N_SUMMARY)
    f1, a1, s1 = nd.frame_inputs(lin, border, DMIN, ctx, 1.3)
    f2, a2, s2 = nd.frame_inputs(big, tuple(2 * v for v in border), DMIN, ctx, 1.3)
    check("features at 2x == 1x", np.allclose(f1, f2, atol=1e-9),
          f"{np.abs(f1 - f2).max():.2e}")
    check("anchors at 2x == 1x", np.allclose(a1, a2, atol=1e-9))
    check("pixel sample at 2x == 1x", s1.shape == (nd.N_SAMPLES, 3)
          and np.allclose(s1, s2, atol=1e-9))
    check("feature count matches FEATURE_NAMES", len(f1) == nd.N_FEATURES == 69)


def test_prior_fit():
    print("closed-form prior recovers a decision-space setting:")
    import nn_direct_train as tr
    rng = np.random.default_rng(3)
    n = 40
    A = random_anchors(rng, n)
    S = random_samples(rng, n)
    for tone in nd.TONE_MODES:
        prior = dict(PRIOR)
        if tone == "free":
            prior.update(tone_lo=0.08, tone_hi=np.log(1.15))
        modes = {"tone": tone, "wb_gray": True}
        dec = nd.decode(np.zeros((n, nd.N_OUT)), A, prior, modes, S)
        gts = [nd.to_params(dec, i, DMIN) for i in range(n)]

        class D:
            pass
        d = D()
        d.gt, d.anchors, d.samples = gts, A[:, None], S[:, None]
        fit = tr.fit_prior(d, list(range(n)), modes)
        dec2 = nd.decode(np.zeros((n, nd.N_OUT)), A, fit, modes, S)
        err = max(float(np.abs(dec[k] - dec2[k]).max()) for k in dec)
        check(f"tone={tone}: params from the fitted prior == the GT (max err "
              f"{err:.1e})", err < 1e-6)
        check(f"tone={tone}: gray strengths recovered",
              abs(fit["wb_low_gray"] - prior["wb_low_gray"]) < 1e-6
              and abs(fit["wb_high_gray"] - prior["wb_high_gray"]) < 1e-6,
              (fit["wb_low_gray"], fit["wb_high_gray"]))
    # params are always valid darktable values
    g = rng.uniform(-1, 1, (200, nd.N_OUT)) * 3
    dec = nd.decode(np.clip(g, -1, 1), random_anchors(rng, 200), PRIOR,
                    {"tone": "quantile", "wb_gray": True}, random_samples(rng, 200))
    ok = (np.all(dec["wb_low"].max(1) <= 1 + 1e-9) and np.all(dec["wb_high"].min(1) >= 1 - 1e-9)
          and np.all((dec["exposure"] >= nm.EXPOSURE_RANGE[0]) & (dec["exposure"] <= nm.EXPOSURE_RANGE[1]))
          and np.all((dec["black"] >= nm.BLACK_RANGE[0]) & (dec["black"] <= nm.BLACK_RANGE[1])))
    check("extreme outputs stay normalized + inside darktable's ranges", ok)


def random_model(seed=0, hidden=(8,), members=2, spatial=False):
    rng = np.random.default_rng(seed)
    n_in = nd.N_FEATURES + (nd.N_SPATIAL if spatial else 0)
    w = {"mu": rng.normal(0, 0.1, n_in), "sd": np.ones(n_in)}
    for k in range(members):
        d = n_in
        for i, h in enumerate(hidden):
            w[f"m{k}.l{i}.w"] = rng.normal(0, 0.2, (h, d))
            w[f"m{k}.l{i}.b"] = np.zeros(h)
            w[f"m{k}.l{i}.ln.g"] = np.ones(h)
            w[f"m{k}.l{i}.ln.b"] = np.zeros(h)
            d = h
        w[f"m{k}.head.w"] = rng.normal(0, 0.3, (nd.N_OUT, d))
        w[f"m{k}.head.b"] = rng.normal(0, 0.1, nd.N_OUT)
    meta = {"kind": nd.MODEL_KIND, "feature_version": nd.FEATURE_VERSION,
            "members": members, "hidden": list(hidden), "agree_kappa": 1.0,
            "prior": {k: (list(v) if isinstance(v, list) else float(v))
                      for k, v in PRIOR.items()},
            "tone_mode": "quantile", "wb_gray": True, "spatial": spatial}
    return nd.DirectModel(meta, w)


def test_spatial_inputs():
    """The optional spatial inputs (trainer knob `spatial`, 2026-12-09): where
    the light sits, the same for a turned / flipped / 2x frame."""
    print("optional spatial inputs:")
    h, w = 240, 360
    yy, xx = np.meshgrid((np.arange(h) + 0.5) / h * 2 - 1,
                         (np.arange(w) + 0.5) / w * 2 - 1, indexing="ij")
    # a print-DARK subject in the middle (a thin negative) on a print-BRIGHT
    # surround (a dense one): a backlit portrait
    dens = (np.where(np.hypot(xx, yy) < 0.45, 0.15, 0.9)[..., None]
            + np.array([0.0, 0.02, 0.04]))
    lin = (np.asarray(DMIN[:3]) / 10 ** dens).astype(np.float32)
    border = (6, 6, 6, 6)
    sp = nd.spatial_features(lin, border, DMIN)
    f = dict(zip(nd.SPATIAL_NAMES, np.round(sp, 3)))
    check("a dark subject in the centre on a bright surround reads as one",
          f["sp_centre_med"] < -0.5 and f["sp_dark_r"] < -0.2
          and f["sp_bright_r"] > 0 and abs(f["sp_ring_med"]) < 1e-9, f)
    turned = nd.spatial_features(np.ascontiguousarray(np.rot90(lin)), border, DMIN)
    flipped = nd.spatial_features(np.ascontiguousarray(lin[::-1, ::-1]), border, DMIN)
    check("a turned or flipped frame gives the same numbers",
          np.allclose(sp, turned, atol=0.02) and np.allclose(sp, flipped, atol=1e-9),
          (np.abs(sp - turned).max(), np.abs(sp - flipped).max()))
    big = np.repeat(np.repeat(lin, 2, axis=0), 2, axis=1)
    sp2 = nd.spatial_features(big, tuple(2 * v for v in border), DMIN)
    check("2x resolution == 1x", np.allclose(sp, sp2, atol=0.02),
          np.abs(sp - sp2).max())
    ctx = np.zeros(nd.N_SUMMARY)
    f0, a0, s0 = nd.frame_inputs(lin, border, DMIN, ctx, 1.0)
    f1, a1, s1 = nd.frame_inputs(lin, border, DMIN, ctx, 1.0, spatial=True)
    check("frame_inputs(spatial=True) = the same inputs + the spatial ones",
          len(f0) == nd.N_FEATURES and len(f1) == nd.N_FEATURES + nd.N_SPATIAL
          and np.array_equal(f1[:nd.N_FEATURES], f0) and np.allclose(f1[nd.N_FEATURES:], sp)
          and np.array_equal(a0, a1) and np.array_equal(s0, s1))
    m = random_model(spatial=True)
    p, _i = m.predict_frame(lin, border, DMIN, ctx, 1.0)
    want = m.predict(f1[None], a1[None], [DMIN], s1[None])[0]
    check("a model trained with them gets them at inference (predict_frame)",
          m.spatial and all(np.allclose(p[k], want[k]) for k in p))
    plain = random_model()
    try:
        nd.DirectModel(dict(plain.meta, spatial=True), plain.weights)
        check("a model whose weights don't take the spatial inputs is refused", False)
    except ValueError:
        check("a model whose weights don't take the spatial inputs is refused", True)
    check("a model without the flag (all models before) reads the plain inputs",
          not plain.spatial and len(plain.mu) == nd.N_FEATURES)


def test_model_io(tmp):
    print("model save / load + guards:")
    m = random_model()
    d = Path(tmp) / "direct_model"
    m.save(d)
    m2 = nd.DirectModel.load(d)
    lin, border = synth_negative(120, 180, seed=2)
    p1, _ = m.predict_frame(lin, border, DMIN, np.zeros(nd.N_SUMMARY), 1.0)
    p2, info = m2.predict_frame(lin, border, DMIN, np.zeros(nd.N_SUMMARY), 1.0)
    check("reloaded model predicts the same params (float32 weights)",
          all(np.allclose(p1[k], p2[k], atol=1e-5) for k in p1), info)
    check("a model folder path resolves to itself", nd.resolve_model_dir(d) == d)
    for bad, why in (({"kind": "crop_nn"}, "kind"), ({"feature_version": 99}, "version")):
        try:
            nd.DirectModel(dict(m.meta, **bad), m.weights)
            check(f"a wrong {why} is refused", False)
        except ValueError:
            check(f"a wrong {why} is refused", True)


def test_process_roll(tmp):
    print("process_roll with the inversion stage's INVERSION_NN_MODEL:")
    from test_bw import _make_roll, crop_fallback, ORANGE_TINT, BW_TINT
    m = random_model(seed=5)
    d = Path(tmp) / "proll_model"
    m.save(d)
    m = nd.DirectModel.load(d)
    with tempfile.TemporaryDirectory() as rt, crop_fallback():
        paths = _make_roll(rt, ORANGE_TINT, n=3, w=240, h=180)
        cfg = an.DEFAULT_TUNING._replace(INVERSION_NN_MODEL="")   # NN base + crop
        none, r0 = an.process_roll(paths, {}, cfg=cfg)
        check("no INVERSION_NN_MODEL: the roll fails, saying why",
              r0 is None and all("names no direct NN model" in (f.get("error") or "")
                                 for f in none), [f.get("error") for f in none][:1])
        pre, rpre = an.process_roll(paths, {}, cfg=cfg, inversion=False)
        okp = [f for f in pre if not f.get("error")]
        check("inversion=False: crop + Dmin without any inversion model, no params",
              rpre is not None and len(okp) == 3
              and all(f.get("border") and f.get("dmin") and "params" not in f
                      and "_loaded" not in f for f in okp),
              [sorted(f) for f in okp][:1])
        frames, roll = an.process_roll(paths, {}, cfg=cfg._replace(
            INVERSION_NN_MODEL=str(d)))
        ok = [f for f in frames if not f.get("error")]
        check("every frame analysed", len(ok) == 3)
        # recompute the prediction exactly as production does
        lins = {f["stem"]: an.load_frame(f["path"], f.get("vignette"))[1] for f in ok}
        ctx = nd.roll_context([nd.density_summary(lins[f["stem"]], f["border"], f["dmin"])
                               for f in ok])
        same = True
        for f in ok:
            ratio = (f["exposure_factor"] / roll["winner_factor"]
                     if roll["winner_factor"] and f.get("exposure_factor") else 1.0)
            want, _i = m.predict_frame(lins[f["stem"]], f["border"], f["dmin"], ctx, ratio)
            same &= all(np.allclose(want[k], f["params"][k], atol=1e-12) for k in want)
        check("params = the model's prediction (roll context included)", same)
        check("crop + Dmin are the inversion=False ones (the trainers see "
              "production's inputs)",
              [(f["border"], f["dmin"]) for f in ok]
              == [(f["border"], f["dmin"]) for f in okp])
        check("params_hex encodes the model's params",
              all(f["params_hex"] == nm.encode_negadoctor_params(f["params"]) for f in ok))
        sd = an.frame_session_dict(ok[0], roll)
        inv = sd.get("inversion_nn", {})
        check("session dict carries inversion_nn + what the UI re-runs it with",
              inv.get("model") == d.name and inv.get("model_ref") == str(d)
              and np.allclose(inv.get("roll_ctx"), ctx)
              and "params_analytical" not in sd, inv)
        # the debug UI: a crop correction re-runs THIS model on the new crop
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        import debug_ui as dbg
        from common.debug_ui_base import ensure_app
        ensure_app()
        sess = Path(tmp) / "ui_session"
        sess.mkdir()
        an.write_debug_sessions(frames, roll, sess, wall_time_s=1.0,
                                cfg=cfg._replace(INVERSION_NN_MODEL=str(d)))
        ui = dbg.NegadoctorDebugUI(str(sess))
        try:
            img = ui.images[0]
            f0 = next(f for f in ok if f["stem"] == img["stem"])
            W, H = img["width"], img["height"]
            rect = [20, 15, W - 50, H - 40]
            ui.annotations[img["stem"]]["crop_correction"] = rect
            got = ui._corrected_params(img)
            cb = (20, 15, W - 20 - (W - 50), H - 15 - (H - 40))
            r0 = (f0["exposure_factor"] / roll["winner_factor"]
                  if roll["winner_factor"] and f0.get("exposure_factor") else 1.0)
            want, _i = m.predict_frame(np.asarray(ui._neg_lin(img), np.float32), cb,
                                       f0["dmin"], ctx, r0)
            check("debug UI: a crop correction re-runs the frame's NN on that crop",
                  got is not None and all(np.allclose(want[k], got[k], atol=1e-9)
                                          for k in ("black", "exposure", "gamma",
                                                    "wb_high", "wb_low")),
                  {k: (got or {}).get(k) for k in ("black", "exposure")})
        finally:
            ui.root.close()
        bad, _r = an.process_roll(paths, {}, cfg=cfg._replace(
            INVERSION_NN_MODEL="no_such_model"))
        check("a missing model fails the roll (no silent analytical fallback)",
              _r is None and all("NN model can't load" in (f.get("error") or "")
                                 for f in bad), [f.get("error") for f in bad][:1])
    # without a B&W prior the model can't invert a B&W roll: it fails
    with tempfile.TemporaryDirectory() as rt, crop_fallback():
        paths = _make_roll(rt, BW_TINT, n=3, w=240, h=180)
        frames, roll = an.process_roll(paths, {}, cfg=an.DEFAULT_TUNING._replace(
            INVERSION_NN_MODEL=str(d)))
        check("B&W roll, model without a B&W prior: the roll fails, saying why",
              roll is None and all("has no B&W prior" in (f.get("error") or "")
                                   for f in frames),
              [f.get("error") for f in frames][:1])
    # a model WITH a B&W prior runs its B&W mode
    dbw = Path(tmp) / "proll_model_bw"
    m.save(dbw)
    meta = json.loads((dbw / nd.META_FILE).read_text())
    meta["prior_bw"] = {k: (np.asarray(v).tolist()) for k, v in m.prior.items()}
    (dbw / nd.META_FILE).write_text(json.dumps(meta))
    m = nd.DirectModel.load(dbw)
    for tint, label in ((BW_TINT, "tinted"), (np.array([0.45, 0.45, 0.45],
                                                         np.float32), "neutral")):
        with tempfile.TemporaryDirectory() as rt, crop_fallback():
            paths = _make_roll(rt, tint, n=3, w=240, h=180)
            frames, roll = an.process_roll(paths, {}, cfg=an.DEFAULT_TUNING._replace(
                INVERSION_NN_MODEL=str(dbw)))
            ok = [f for f in frames if not f.get("error")]
            stock = nm.bw_film_stock(ok[0]["dmin"])[0] if ok else None
            check(f"B&W roll ({label}): the model's B&W mode runs (neutral wb, "
                  f"film_stock {stock}, no analytical inversion)",
                  roll.get("bw") and ok and stock == (1 if label == "tinted" else 0)
                  and all(f["inversion_nn"].get("bw")
                          and f["params"]["film_stock"] == stock
                          and np.allclose(f["params"]["wb_high"], 1.0, atol=1e-4)
                          and np.allclose(f["params"]["wb_low"], 1.0, atol=1e-4)
                          and "params_analytical" not in f for f in ok))
            same = True
            for f in ok:
                lin = an.load_frame(f["path"], f.get("vignette"))[1]
                ratio = (f["exposure_factor"] / roll["winner_factor"]
                         if roll["winner_factor"] and f.get("exposure_factor") else 1.0)
                ctx = np.zeros(nd.N_SUMMARY)      # the B&W mode reads no context
                want, _i = m.predict_frame(
                    lin, f["border"], f["dmin"], ctx, ratio, bw=True,
                    film_stock=stock,
                    bw_wb=(f["params"]["wb_low"], f["params"]["wb_high"]))
                same &= all(np.allclose(want[k], f["params"][k], atol=1e-12)
                            for k in want)
            check(f"B&W roll ({label}): params = the model's B&W prediction", same)


def test_bw_prior():
    print("B&W mode + fit_bw_prior:")
    m = random_model(seed=7)
    rng = np.random.default_rng(3)
    lins = [np.clip(rng.uniform(0.05, 0.4, (60, 90, 3)).astype(np.float32)
                    * np.float32([1.0, 1.0, 1.0]), 1e-4, None) for _ in range(4)]
    dmin = [0.45, 0.45, 0.45]
    border = (2, 2, 2, 2)
    ctx = np.zeros(nd.N_SUMMARY)
    outs = [m.predict_frame(lin, border, dmin, ctx, 1.0, bw=True, film_stock=0)[0]
            for lin in lins]
    ins = [nd.frame_inputs(lin, border, dmin, ctx) for lin in lins]
    check("B&W mode ignores the network (= the prior with g = 0)",
          all(np.allclose(o["exposure"], nd.to_params(nd.decode(
              np.zeros((1, nd.N_OUT)), a[None], m.prior, m.modes, s[None], bw=True),
              0, dmin)["exposure"]) for o, (_f, a, s) in zip(outs, ins)))
    anchors = np.stack([a for _f, a, _s in ins])
    samples = np.stack([s for _f, _a, s in ins])
    pb = nd.fit_bw_prior(outs, anchors, samples, modes=m.modes)
    want = {k: float(np.asarray(m.prior[k])) for k in
            ("D_max", "offset", "gamma", "soft_clip", "tone_lo", "tone_hi")}
    check("fit_bw_prior recovers the prior that made those params",
          all(abs(pb[k] - v) < 1e-6 for k, v in want.items()),
          {k: (round(pb[k], 6), round(v, 6)) for k, v in want.items()})
    m.prior_bw = {k: np.asarray(v, np.float64) for k, v in
                  dict(pb, tone_hi=pb["tone_hi"] - 0.05).items()}
    o2 = m.predict_frame(lins[0], border, dmin, ctx, 1.0, bw=True, film_stock=0)
    check("a model's prior_bw drives its B&W mode",
          o2[1]["bw"] == "B&W prior" and o2[0]["exposure"] != outs[0]["exposure"])


def test_schema_field():
    print("INVERSION_NN_MODEL in the inversion stage:")
    cfg = tuning.load("default")
    check("the default preset names a direct model", bool(cfg.INVERSION_NN_MODEL))
    old = tuning.to_mapping(cfg)
    old.pop("INVERSION_NN_MODEL")
    check("an older preset without the field loads with \"\" (no model: the roll "
          "then fails)", tuning.from_mapping(old).INVERSION_NN_MODEL == "")
    check("it belongs to the inversion stage",
          tuning.STAGE_OF["INVERSION_NN_MODEL"] == "inversion")
    c2 = tuning.from_mapping(dict(tuning.to_mapping(cfg), INVERSION_NN_MODEL="mymodel"))
    check("a str field keeps its value", c2.INVERSION_NN_MODEL == "mymodel")


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------

def _synth_datasets():
    """Two 'rolls' x 8 frames in nn_direct_dataset's format. GT = a fixed
    decision-space setting (so per-frame black/exposure/wb still vary with each
    frame's densities); the baseline (the base preset's own inversion) is the GT
    with gamma x1.3 and black +0.08 — the model must beat it."""
    import nn_direct_dataset as ndd
    out = {}
    for r, rid in enumerate(("R1", "R2")):
        recs = []
        for k in range(8):
            seed = 100 * r + k
            rng = np.random.default_rng(seed)
            lin, border = synth_negative(90, 135, seed=seed, spread=rng.uniform(0.6, 1.3),
                                         cast=tuple(rng.uniform(-0.05, 0.15, 3)))
            views = [border] + [ndd.jitter_border(border, lin.shape, rng)
                                for _i in range(2)]
            fa = [nd.frame_inputs(lin, v, DMIN, np.zeros(nd.N_SUMMARY), 1.0) for v in views]
            dec = nd.decode(np.zeros((1, nd.N_OUT)), fa[0][1][None], PRIOR,
                            {"tone": "quantile", "wb_gray": True}, fa[0][2][None])
            gt = nd.to_params(dec, 0, DMIN)
            base = dict(gt, gamma=gt["gamma"] * 1.3, black=min(0.5, gt["black"] + 0.08))
            rows = ndd._rows(lin, border, 0.02)
            recs.append({"stem": f"F{k}", "feats": np.stack([f for f, _a, _s in fa]),
                         "anchors": np.stack([a for _f, a, _s in fa]),
                         "samples": np.stack([s for _f, _a, s in fa]).astype(np.float32),
                         "dmin": list(DMIN),
                         "eval_rows": rows, "clip_rows": rows, "base": base, "gt": gt,
                         "border": list(border), "score_border": list(border)})
        out[rid] = ndd._pack(rid, "synthetic", recs)
        out[rid]["feats"] = out[rid]["feats"][:, :3]
        out[rid]["anchors"] = out[rid]["anchors"][:, :3]
        out[rid]["samples"] = out[rid]["samples"][:, :3]
    return out


def test_end_to_end(tmp):
    print("inversion_nn_direct session (runner) -> fitted_stage.json -> manager adopt:")
    if not _has_torch():
        return
    import nn_direct_dataset
    import run_calibration as rc
    ds = _synth_datasets()
    o_load, o_dir, o_disc = (nn_direct_dataset.load_roll, rc.CALIB_DIR,
                             rc.discover_image_rolls)
    nn_direct_dataset.load_roll = lambda roll, preset, log=print, rebuild=False: ds[roll["id"]]
    rc.CALIB_DIR = Path(tmp) / "calibrations"
    rc.discover_image_rolls = lambda roll_ids=None: [{"id": "R1"}, {"id": "R2"}]
    o_calib = nd.CALIB_DIR
    nd.CALIB_DIR = rc.CALIB_DIR
    try:
        session = rc.run_session({"kind": "inversion_nn_direct", "rolls": ["R1", "R2"],
                                  "fit": {"method": "train", "cross_validate": True,
                                          "cv_final_fit": True, "epochs": 30,
                                          "batch_frames": 8, "pixels_per_frame": 2048,
                                          "hidden": "8", "ensemble": 1,
                                          "jitter_views": 2, "device": "cpu"}})
    finally:
        nn_direct_dataset.load_roll = o_load
        rc.discover_image_rolls = o_disc
    try:
        res = json.loads((session / "results.json").read_text())
        agg = res["aggregate"]
        check("held-out NN beats the off-taste baseline",
              agg["median_total"] < agg["median_base_total"],
              f"{agg['median_base_total']:.4f} -> {agg['median_total']:.4f}")
        check("final model written", (session / "model" / nd.META_FILE).is_file())
        st = json.loads((session / "fitted_stage.json").read_text())
        meta = st["_meta"]
        check("fitted_stage = the inversion stage with INVERSION_NN_MODEL -> this session",
              st["nn"]["INVERSION_NN_MODEL"] == session.name and meta["stage"] == "inversion"
              and meta["model_field"] == "INVERSION_NN_MODEL"
              and meta["kind"] == "inversion_nn_direct", json.dumps(meta)[:200])
        check("provenance: upstream vignette / film_base / crop",
              set((meta.get("upstream") or {})) == {"vignette", "film_base", "crop"}, meta)
        check("the session name resolves to its model until adopted",
              nd.resolve_model_dir(session.name) == session / "model")
        rep = (session / "report.md").read_text(encoding="utf-8")
        check("report has the fold table with the prior-only column + verdict",
              "prior only" in rep and agg.get("verdict") in ("ADOPT", "DO NOT ADOPT"))
        fr = res["nn_direct"]["folds"]
        check("every fold's model is kept (folds/<roll>/, heldout_baseline)",
              {f["roll"] for f in fr} == {"R1", "R2"}
              and all((session / f["fold_model"] / nd.META_FILE).is_file()
                      for f in fr), [f.get("fold_model") for f in fr])
        _refold_roundtrip(session, rc, ds)
        _manager_adopt(session, tmp)
    finally:
        rc.CALIB_DIR, nd.CALIB_DIR = o_dir, o_calib


def _refold_roundtrip(session, rc, ds):
    """A session without kept fold models (as every session before 2026-12-10)
    gets them back by method refold: the same folds — training is
    deterministic —, verified against its records, then found by the verdicts
    (heldout_baseline.fold_source). Temp calibrations only."""
    import shutil
    import heldout_baseline as hb
    import nn_direct_dataset
    import run_quality_tests as rqt
    shutil.rmtree(session / hb.FOLDS_DIR)          # pretend an older session
    rp = session / "results.json"
    res = json.loads(rp.read_text())
    for f in res["nn_direct"]["folds"]:
        f.pop("fold_model")
    rp.write_text(json.dumps(res))
    model = nd.DirectModel.load(session / "model")
    saved = (hb.CALIB_DIR, rqt.discover_rolls, rqt.roll_as_of,
             nn_direct_dataset.load_roll, rc.discover_image_rolls)
    hb.CALIB_DIR = rc.CALIB_DIR
    rqt.discover_rolls = lambda *a, **k: [{"id": "R1"}, {"id": "R2"}]
    rqt.roll_as_of = lambda r, when: r
    nn_direct_dataset.load_roll = (lambda roll, preset, log=print, rebuild=False:
                                   ds[roll["id"]])
    rc.discover_image_rolls = lambda roll_ids=None: [{"id": "R1"}, {"id": "R2"}]
    try:
        check("no fold models kept -> nothing to score on today's ground truth",
              hb.fold_source(model, "nn_direct") == (None, {}))
        refold = rc.run_session({"kind": "inversion_nn_direct", "rolls": [],
                                 "fit": {"method": "refold",
                                         "session": session.name}})
        rr = json.loads((refold / "results.json").read_text())
        rep = rr.get("reproduction") or {}
        check("refold rebuilds the same folds (deterministic training)",
              rep.get("gt_match") and rep.get("max_abs_diff") is not None
              and rep["max_abs_diff"] < 1e-9, rep)
        check("…keeps their models and trains no final model",
              (refold / hb.FOLDS_DIR / "R1" / nd.META_FILE).is_file()
              and not (refold / "model").exists()
              and not (refold / "fitted_stage.json").exists())
        txt = (refold / "report.md").read_text(encoding="utf-8")
        check("its report says what it rebuilt",
              f"Rebuilt the fold models of `{session.name}`" in txt)
        sess, rec = hb.fold_source(model, "nn_direct")
        check("verdicts on that session's model now find the rebuilt fold models",
              sess == refold.name and set(rec) == {"R1", "R2"}, (sess, list(rec)))
    finally:
        (hb.CALIB_DIR, rqt.discover_rolls, rqt.roll_as_of,
         nn_direct_dataset.load_roll, rc.discover_image_rolls) = saved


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
    answers = iter(["direct_synth", "default__direct_synth"])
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
    o_stage = nd.STAGE_DIR
    nd.STAGE_DIR = Path(s.stage_dir("inversion"))
    try:
        ui._adopt_stage()
        check("adopt raised no error box", not errors, errors)
        sp = Path(s.stage_path("inversion", "direct_synth"))
        body = json.loads(sp.read_text())
        check("stage preset written, pointing at the adopted model name",
              body["nn"]["INVERSION_NN_MODEL"] == "direct_synth")
        check("model folder copied beside it",
              (sp.parent / "direct_synth" / nd.META_FILE).is_file()
              and nd.resolve_model_dir("direct_synth") == sp.parent / "direct_synth")
        cfg, info = s.load_with_info("default__direct_synth")
        check("new preset = default with the direct NN inversion stage",
              cfg.INVERSION_NN_MODEL == "direct_synth"
              and info["stages"]["inversion"]["ref"] == "direct_synth")
        groups = [(g[0], g[1]) for g in ui._stage_groups()]
        check("manager numbers inversion_nn_direct by its stage (4.)",
              any(k == "inversion_nn_direct" and lbl.startswith("4.")
                  for k, lbl in groups), [g[1][:24] for g in ui._stage_groups()])
    finally:
        nd.STAGE_DIR = o_stage
        QtWidgets.QInputDialog.getText = o_get
        QtWidgets.QMessageBox.question, QtWidgets.QMessageBox.information = o_q, o_i
        QtWidgets.QMessageBox.critical = o_c
        ui._selected_session = o_sel
        ui.close()


def main():
    sys.stdout.reconfigure(errors="replace")
    test_numpy_matches_torch()
    test_resolution_invariance()
    test_spatial_inputs()
    test_prior_fit()
    test_bw_prior()
    test_schema_field()
    with tempfile.TemporaryDirectory() as tmp:
        test_model_io(tmp)
        test_process_roll(tmp)
        test_end_to_end(tmp)
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        sys.exit(1)
    print("ALL DIRECT-NN-INVERSION TESTS PASSED")


if __name__ == "__main__":
    main()
