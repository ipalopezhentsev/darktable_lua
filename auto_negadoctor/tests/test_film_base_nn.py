"""NN film base (specs/10_nn_film_base.md) — fixture-free.

  - the numpy cell scorer production runs == the torch net it is trained as
  - the inputs are resolution-independent (an exact 2x frame gives the same cells)
  - the cells see what the model needs: the base strip, a brighter NEUTRAL leak and
    denser scene are separable by the roll-relative features
  - model save/load + its kind / feature-version guards
  - process_roll_prefix / process_roll with the film_base stage's
    FILM_BASE_NN_MODEL: the model's base sets every frame's Dmin (the session
    dict carries its provenance); a missing / failing model or none named fails
    the roll (the analytical search was removed 2026-12-04) unless a base was set
    by hand; a user override still wins; B&W rolls run its B&W mode
  - FILM_BASE_NN_MODEL in the film_base stage, and the digest rule (an unset model
    leaves the stage digest unchanged)
  - kind-aware roll discovery: the film-base-only rolls reach the film-base kinds
    and no other
  - END TO END on synthetic rolls: a film_base_nn session through the shared
    runner (leave-one-roll-out fixes a roll the baseline gets wrong + final
    model + fitted_stage.json pointing at it) and the calibration manager's "Adopt
    as stage preset" installing it into a temp presets folder.

Run: uv run python tests/test_film_base_nn.py   (the torch parts need `uv sync --group nn`)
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
import film_base_nn as fbn  # noqa: E402
import tuning  # noqa: E402

FAILURES = []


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


def synth_frame(base, factor, seed, w=fbn.CANON_W, h=None, strip=True, leak=False):
    """A colour negative frame, linear: base*factor*10^-density. Scene densities
    0.08..1.3 (textured, a slightly shifted hue), a thin base strip (2.5% of the
    width, density 0), optionally a bright NEUTRAL backlight leak, holder border."""
    h = h or int(w * 2 / 3)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w] / max(h, w)
    d = 0.08 + 1.2 * (0.5 + 0.5 * np.sin(7 * xx + seed) * np.cos(5 * yy + 2 * seed))
    d = d[..., None] * np.array([1.0, 1.04, 1.1]) + 0.01 * rng.standard_normal((h, w, 1))
    lin = np.asarray(base) * factor * 10.0 ** (-d)
    if strip:
        x0, sw = int(0.4 * w), max(int(0.025 * w), 4)
        lin[int(0.1 * h):int(0.9 * h), x0:x0 + sw] = np.asarray(base) * factor
    if leak:
        lin[int(0.05 * h):int(0.12 * h), int(0.7 * w):int(0.78 * w)] = \
            factor * np.max(base) * 2.5
    b = max(3, h // 30)
    lin[:b], lin[-b:], lin[:, :b], lin[:, -b:] = 1e-3, 1e-3, 1e-3, 1e-3
    return lin.astype(np.float32)


def synth_roll(base, n=5, seed=0, leak_every=2):
    """(frame_pixels list, stems, factors) of a synthetic roll."""
    rng = np.random.default_rng(seed)
    pix, stems, facs = [], [], []
    for k in range(n):
        f = float(rng.uniform(0.01, 0.04))
        lin = synth_frame(base, f, seed * 31 + k, strip=(k % 2 == 0),
                          leak=(k % leak_every == 1))
        pix.append(fbn.frame_pixels(lin, f))
        stems.append(f"F{k}")
        facs.append(f)
    return pix, stems, facs


def random_model(hidden=(8,), members=2, seed=0, radius=0.01):
    rng = np.random.default_rng(seed)
    w = {"mu": rng.normal(0, 1, fbn.N_FEATURES), "sd": rng.uniform(0.5, 2, fbn.N_FEATURES)}
    for k in range(members):
        n_in = fbn.N_FEATURES
        for i, h in enumerate(hidden):
            w[f"m{k}.l{i}.w"] = rng.normal(0, 0.5, (h, n_in))
            w[f"m{k}.l{i}.b"] = rng.normal(0, 0.1, h)
            n_in = h
        w[f"m{k}.head.w"] = rng.normal(0, 0.5, (1, n_in))
        w[f"m{k}.head.b"] = rng.normal(0, 0.1, 1)
    meta = {"kind": fbn.MODEL_KIND, "feature_version": fbn.FEATURE_VERSION,
            "members": members, "hidden": list(hidden), "mode_radius": radius,
            "bias": [0.001, -0.002, 0.003]}
    return fbn.FilmBaseModel(meta, w)


# ---------------------------------------------------------------------------

def test_numpy_matches_torch():
    print("numpy cell scorer == the torch net it is trained as:")
    if not _has_torch():
        return
    import torch
    import film_base_nn_train as tr
    torch.manual_seed(3)
    for hidden in ([16], [8, 4], []):
        net = tr.make_net(hidden).double()
        x = np.random.default_rng(1).normal(0, 2, (500, fbn.N_FEATURES))
        want = net(torch.tensor(x))[:, 0].detach().numpy()
        got = fbn.forward(tr.export_net(net), "", len(hidden), x)
        check(f"hidden {hidden or 'none'}: logits equal", np.allclose(want, got, atol=1e-10),
              f"max diff {np.abs(want - got).max():.2e}")


def test_resolution_invariance():
    print("resolution independence (an exact 2x frame gives the same cells):")
    base = np.array([0.9, 0.5, 0.3])
    lin = synth_frame(base, 0.02, 7, w=1600, h=1066, leak=True)
    big = np.repeat(np.repeat(lin, 2, axis=0), 2, axis=1)
    a, b = fbn.frame_pixels(lin, 0.02), fbn.frame_pixels(big, 0.02)
    check("same canonical size + kept pixels", a["canon"] == b["canon"]
          and len(a["L"]) == len(b["L"]), f"{a['canon']} {len(a['L'])} vs {len(b['L'])}")
    check("same pixel colours", np.allclose(a["L"], b["L"], atol=1e-5))
    ca, cb = fbn.roll_cells([a]), fbn.roll_cells([b])
    check("same cells + features", ca["X"].shape == cb["X"].shape
          and np.allclose(ca["X"], cb["X"], atol=1e-4))


def test_cells():
    print("colour cells: base strip vs neutral leak vs scene:")
    base = np.array([1.2, 0.66, 0.38])
    pix, _s, _f = synth_roll(base, n=6, seed=2, leak_every=2)
    c = fbn.roll_cells(pix)
    y = np.log10(base)
    near = np.abs(c["m"] - y).max(axis=1) <= 0.01
    leak = c["X"][:, fbn.FEATURE_NAMES.index("level_vs_anchor")] > \
        c["X"][near, fbn.FEATURE_NAMES.index("level_vs_anchor")].max() + 0.1
    check("the base colour is a cell cluster", near.any(), f"{int(near.sum())} cells")
    check("a brighter leak exists in the cells", leak.any())
    mc = fbn.FEATURE_NAMES.index("min_chroma")
    check("the leak is neutral, the base orange (min_chroma)",
          c["X"][leak, mc].max() < c["X"][near, mc].min() - 0.1)
    fr = fbn.FEATURE_NAMES.index("log2_frames")
    check("the base cells appear on several frames",
          c["X"][near, fr].max() >= np.log2(3 + 1) - 1e-9)


def test_model_io(tmp):
    print("model save / load + guards:")
    m = random_model()
    base = np.array([1.0, 0.55, 0.32])
    pix, stems, facs = synth_roll(base, n=4, seed=4)
    d = Path(tmp) / "fb_model"
    m.save(d)
    m2 = fbn.FilmBaseModel.load(d)
    r1 = m.predict_roll(pix, stems, facs)
    r2 = m2.predict_roll(pix, stems, facs)
    check("reloaded model predicts the same base (float32 weights)",
          np.allclose(r1["rgb_norm"], r2["rgb_norm"], rtol=1e-4), r2["rgb_norm"])
    check("winner_rgb = rgb_norm x the winner's factor",
          np.allclose(r1["winner_rgb"], np.asarray(r1["rgb_norm"]) * r1["winner_factor"]))
    check("a model folder path resolves to itself", fbn.resolve_model_dir(d) == d)
    cells = fbn.roll_cells(pix)
    raw = m.predict_cells(cells, bias=False)[0]
    check("no B&W bias: B&W mode = the colour bias's channel mean",
          m.bias_bw is None
          and np.allclose(m.predict_cells(cells, bw=True)[0], raw - m.bias.mean()))
    mb = fbn.FilmBaseModel(dict(m.meta, bias_bw=0.0123), m.weights)
    mb.save(Path(tmp) / "fb_model_bw")
    mb2 = fbn.FilmBaseModel.load(Path(tmp) / "fb_model_bw")
    check("a B&W bias (train_bw) survives save/load and is B&W mode's one "
          "correction on every channel; colour mode keeps its per-channel bias",
          mb2.bias_bw == 0.0123
          and np.allclose(mb2.predict_cells(cells, bw=True)[0], raw - 0.0123,
                          atol=1e-6)
          and np.allclose(mb2.predict_cells(cells)[0], raw - m.bias, atol=1e-6))
    from film_base_nn_train import combine
    sub = random_model(hidden=(4,), members=1, seed=9, radius=0.02)
    sub = fbn.FilmBaseModel(dict(sub.meta, bias_bw=-0.004), sub.weights)
    cm = combine(m, sub)
    cm.save(Path(tmp) / "fb_model_sep")
    cm2 = fbn.FilmBaseModel.load(Path(tmp) / "fb_model_sep")
    check("a separate B&W network (train_bw 2) survives save/load; B&W mode runs "
          "it (its own net, radius + bias), colour mode the colour network",
          cm2.bw_model is not None
          and np.allclose(cm2.predict_cells(cells, bw=True)[0],
                          sub.predict_cells(cells, bw=True)[0], atol=1e-5)
          and not np.allclose(sub.predict_cells(cells, bw=True)[0],
                              m.predict_cells(cells, bw=True)[0], atol=1e-5)
          and np.allclose(cm2.predict_cells(cells)[0], m.predict_cells(cells)[0],
                          atol=1e-5)
          and np.allclose(cm2.predict_roll(pix, stems, facs, bw=True)["rgb_norm"],
                          sub.predict_roll(pix, stems, facs, bw=True)["rgb_norm"],
                          rtol=1e-4))
    for bad, why in (({"kind": "crop_nn"}, "kind"), ({"feature_version": 99}, "version")):
        try:
            fbn.FilmBaseModel(dict(m.meta, **bad), m.weights)
            check(f"a wrong {why} is refused", False)
        except ValueError:
            check(f"a wrong {why} is refused", True)


def test_lightfield_frame(tmp):
    print("a neutral lightfield/light-box frame on a colour roll is not the film base:")
    from test_bw import _make_roll, crop_fallback, ORANGE_TINT, BW_TINT, _write_tiff
    base = np.array([1.2, 0.66, 0.38])
    pix, _s, _f = synth_roll(base, n=3, seed=6)
    white = fbn.frame_pixels(np.full((120, 160, 3), 0.9, dtype=np.float32), 1.0)
    check("frame_rg: orange film frames are positive, a neutral reference shot ~0",
          all(fbn.frame_rg(p) > fbn.BW_RG_MAX for p in pix)
          and abs(fbn.frame_rg(white)) < 1e-3,
          [round(fbn.frame_rg(p), 4) for p in pix] + [round(fbn.frame_rg(white), 4)])
    mask = fbn.non_film_frame_mask(list(pix) + [white])
    check("non_film_frame_mask skips only the neutral frame",
          list(mask) == [False] * len(pix) + [True], list(mask))
    check("...and a B&W roll skips nothing (neutral frame by frame)",
          not fbn.non_film_frame_mask([white, white], bw=True).any())

    m = random_model(seed=11)
    d = Path(tmp) / "lf_fb_model"
    m.save(d)
    cfg = an.DEFAULT_TUNING._replace(FILM_BASE_NN_MODEL=str(d))
    with tempfile.TemporaryDirectory() as rt, crop_fallback():
        paths = _make_roll(rt, ORANGE_TINT, n=3, w=240, h=180)
        lf = os.path.join(rt, "lightfield.tif")
        _write_tiff(lf, np.full((180, 240, 3), 0.9, dtype=np.float32))
        pre = an.process_roll_prefix(paths + [lf], {}, cfg=cfg)
        bn = pre.get("base_nn") or {}
        check("the prefix leaves the lightfield frame out of the film base",
              bn.get("ignored_frames") == ["lightfield"]
              and pre.get("winner_stem") != "lightfield"
              and "rgb_norm" in bn, bn.get("ignored_frames"))
        good = [f for f in pre["frames"]
                if not f.get("error") and f["stem"] != "lightfield"]
        lins = [an.load_frame(f["path"], f.get("vignette"))[1] for f in good]
        want = m.predict_roll(
            [fbn.frame_pixels(lin, f["exposure_factor"]) for lin, f in zip(lins, good)],
            [f["stem"] for f in good],
            [f["exposure_factor"] for f in good])
        check("...and predicts exactly as on the roll without it",
              np.allclose(pre["winner_rgb"], want["winner_rgb"], rtol=1e-12)
              and pre["winner_stem"] == want["winner_stem"],
              f"{pre.get('winner_stem')} vs {want['winner_stem']}")
        check("the ignored reference frame is still in the roll's frames",
              any(f["stem"] == "lightfield" for f in pre["frames"]))

    with tempfile.TemporaryDirectory() as rt, crop_fallback():
        paths = _make_roll(rt, BW_TINT, n=3, w=240, h=180)
        lf = os.path.join(rt, "lightfield.tif")
        _write_tiff(lf, np.full((180, 240, 3), 0.9, dtype=np.float32))
        pre = an.process_roll_prefix(paths + [lf], {}, cfg=cfg)
        check("B&W roll: a neutral frame is NOT treated as a non-film frame",
              pre["bw"] and "ignored_frames" not in (pre.get("base_nn") or {}),
              (pre.get("base_nn") or {}).get("ignored_frames"))


def test_process_roll(tmp):
    print("process_roll with the film_base stage's FILM_BASE_NN_MODEL:")
    from test_bw import _make_roll, crop_fallback, ORANGE_TINT, BW_TINT
    m = random_model(seed=5)
    d = Path(tmp) / "proll_fb_model"
    m.save(d)
    m = fbn.FilmBaseModel.load(d)
    # the default preset's NN crop + direct inversion stay (a roll without
    # either fails)
    cfg = an.DEFAULT_TUNING._replace(FILM_BASE_NN_MODEL="")
    with tempfile.TemporaryDirectory() as rt, crop_fallback():
        paths = _make_roll(rt, ORANGE_TINT, n=3, w=240, h=180)
        ana = an.process_roll_prefix(paths, {}, cfg=cfg)
        pre = an.process_roll_prefix(paths, {}, cfg=cfg._replace(FILM_BASE_NN_MODEL=str(d)))
        # recompute the prediction exactly as production does
        good = [f for f in ana["frames"] if not f.get("error")]
        lins = [an.load_frame(f["path"], f.get("vignette"))[1] for f in good]
        want = m.predict_roll([fbn.frame_pixels(lin, f["exposure_factor"])
                               for lin, f in zip(lins, good)],
                              [f["stem"] for f in good],
                              [f["exposure_factor"] for f in good])
        nn = pre["base_nn"]
        check("the prefix's base = the model's prediction",
              np.allclose(pre["winner_rgb"], want["winner_rgb"], rtol=1e-12)
              and pre["winner_stem"] == want["winner_stem"], f"{pre['winner_rgb']}")
        check("no per-frame candidates, no analytical provenance (the search was "
              "removed 2026-12-04)",
              "analytical" not in nn
              and all(f.get("base") is None for f in pre["frames"]), sorted(nn))
        check("no frame keeps its NN pixels", all("_fbn" not in f for f in pre["frames"]))
        frames, roll = an.process_roll(paths, {}, cfg=cfg._replace(
            FILM_BASE_NN_MODEL=str(d)), prep=pre)
        ok = [f for f in frames if not f.get("error")]
        check("every frame's Dmin is transferred from the NN base",
              ok and all(np.allclose(f["params"]["Dmin"], an.dmin_for_frame(
                  want["winner_rgb"], want["winner_factor"], f["exposure_factor"]))
                  for f in ok))
        sd = an.frame_session_dict(ok[0], roll)
        check("session dict carries film_base.nn", sd["film_base"].get("nn", {})
              .get("model") == d.name and "rgb_norm" in sd["film_base"]["nn"])
        ovr = {"winner_rgb": [0.9, 0.5, 0.3], "winner_factor": 1.0, "source_stem": "X"}
        fo, ro = an.process_roll(paths, {}, cfg=cfg._replace(FILM_BASE_NN_MODEL=str(d)),
                                 base_override=ovr)
        check("a user override still wins (auto_base = the NN's)",
              ro["winner_rgb"] == ovr["winner_rgb"]
              and ro["auto_base"]["stem"] == want["winner_stem"])
        bad_cfg = cfg._replace(FILM_BASE_NN_MODEL="no_such_model")
        bad = an.process_roll_prefix(paths, {}, cfg=bad_cfg)
        check("a missing model: no film base (no analytical fallback), says why",
              bad["winner_stem"] is None and bad["base_nn"].get("error"))
        bf, broll = an.process_roll(paths, {}, cfg=bad_cfg, prep=bad)
        check("...and the roll's frames error with that reason",
              broll is None and all("NN film base" in (f.get("error") or "")
                                    for f in bf), [f.get("error") for f in bf][:1])
        check("no model: no film base (nothing analytical)",
              ana["base_nn"] is None and ana["winner_stem"] is None)
        nf, nroll = an.process_roll(paths, {}, cfg=cfg, prep=ana)
        check("...and the roll fails saying the stage names no model",
              nroll is None and all("names no film-base model" in (f.get("error") or "")
                                    for f in nf), [f.get("error") for f in nf][:1])
        hand = an.process_roll(paths, {}, cfg=cfg, base_override=ovr)[1]
        check("...unless a film base was set by hand",
              hand is not None and hand["winner_rgb"] == ovr["winner_rgb"])
    with tempfile.TemporaryDirectory() as rt, crop_fallback():
        paths = _make_roll(rt, BW_TINT, n=3, w=240, h=180)
        pre = an.process_roll_prefix(paths, {}, cfg=cfg._replace(FILM_BASE_NN_MODEL=str(d)))
        bn = pre["base_nn"] or {}
        check("B&W roll: the model picks the base too (B&W mode)",
              pre["bw"] and "rgb_norm" in bn and bn.get("bw") is True
              and pre["winner_rgb"] == list(bn["winner_rgb"]), bn)
        m = fbn.get_model(str(d))
        fps = [fbn.frame_pixels(an._get_loaded(f)[1], f["exposure_factor"])
               for f in pre["frames"] if not f.get("error")]
        cells = fbn.roll_cells(fps)
        raw, _p, _n = m.predict_cells(cells, bias=False)
        bwc, _p, _n = m.predict_cells(cells, bw=True)
        check("B&W mode applies the learned bias as its channel mean only",
              np.allclose(bwc, raw - m.bias.mean()))
        check("film_type: colour statistic says B&W here",
              fbn.film_type(cells)[0] is True)


def test_schema_field():
    print("FILM_BASE_NN_MODEL in the film_base stage + the digest rule:")
    flat0 = tuning.to_mapping(tuning.load("default"))
    flat0.pop("FILM_BASE_NN_MODEL")
    cfg = tuning.from_mapping(flat0)
    check("a preset without it loads with '' (no model)", cfg.FILM_BASE_NN_MODEL == "")
    check("it belongs to the film_base stage",
          tuning.STAGE_OF["FILM_BASE_NN_MODEL"] == "film_base")
    # the film_base digest nn_crop_30Nov2026 recorded (2026-11-30, before the
    # field existed; that stage preset was deleted 2026-12-05 as superseded)
    rec = "44136fa355b3678a"
    check("an UNSET model leaves the stage digest as recorded before the field existed",
          tuning.stage_digest(cfg, "film_base") == rec,
          f"{tuning.stage_digest(cfg, 'film_base')} vs {rec}")
    c2 = cfg._replace(FILM_BASE_NN_MODEL="mymodel")
    check("a SET model changes the digest",
          tuning.stage_digest(c2, "film_base") != tuning.stage_digest(cfg, "film_base"))


def test_discovery(tmp):
    print("kind-aware roll discovery (what each roll is ground truth for):")
    import run_calibration as rc
    import run_quality_tests as rqt
    root = Path(tmp) / "gt_rolls"

    def debug(stem, winner):
        return {"stem": stem, "width": 100, "height": 80, "border": [4, 3, 5, 2],
                "params": {"Dmin": [1.2, 0.7, 0.4]}, "exif": {"exposure_factor": 0.5},
                "film_base": {"is_global_winner": winner,
                              "applied_dmin": [0.6, 0.35, 0.2],
                              "global_rect_on_winner": [1, 1, 2, 20]}}

    def roll(rid, session, reviewed, anns):
        d = root / rid / session
        d.mkdir(parents=True)
        (root / rid / "DSC_0001.tif").write_bytes(b"")
        for i, (stem, ann) in enumerate(anns.items()):
            (d / f"{stem}_annotations.json").write_text(json.dumps(dict(stem=stem, **ann)))
            (d / f"{stem}_debug_nega.json").write_text(json.dumps(debug(stem, i == 0)))
        if reviewed is not None:
            (d / "gt_session.json").write_text(json.dumps({"reviewed": reviewed}))

    roll("FULL", "gt_a", ["film_base", "crop", "look"], {"DSC_0001": {}})
    roll("FBONLY", "gt_a", ["film_base"],     # an incidental look edit: not GT
         {"DSC_0001": {"wb_overrides": {"shadows": {"corrected": [1.1, 1.0, 0.9]}}}})
    roll("LEGACY", "correct-crops", None,
         {"DSC_0001": {"crop_correction": {"corrected": [0.1, 0.1, 0.8, 0.8]}}})
    o_dir = rqt.ROLLS_DIR
    rqt.ROLLS_DIR = root
    try:
        def ids(kind, sel=None):
            return [r["id"] for r in rc.discover_kind_rolls(kind, sel)]
        gt = {r["id"]: r["gt"] for r in rqt.discover_rolls()}
        check("ground truth for: FULL all, FBONLY film base, LEGACY its explicit crop",
              gt == {"FULL": {"film_base", "crop", "look"}, "FBONLY": {"film_base"},
                     "LEGACY": {"crop"}}, gt)
        check("film base kinds: FULL + FBONLY",
              ids("film_base_nn") == ids("film_base") == ["FBONLY", "FULL"])
        check("crop kinds: FULL + LEGACY", ids("crop_nn") == ["FULL", "LEGACY"])
        check("inversion kinds: FULL only (FBONLY's stray look edit doesn't count)",
              ids("inversion_nn_direct") == ids("inversion") == ["FULL"])
        check("vignette: every roll", ids("vignette") == ["FBONLY", "FULL", "LEGACY"])
        check("filtering by id works", ids("film_base", ["FBONLY"]) == ["FBONLY"])
        check("the adapter routes through it",
              [r["id"] for r in rc.ADAPTER.discover_rolls_for("film_base_nn")]
              == ["FBONLY", "FULL"])
        check("discover_rolls(gt=…) filters the same way",
              [r["id"] for r in rqt.discover_rolls(gt="look")] == ["FULL"]
              and [r["id"] for r in rqt.discover_rolls(gt=("crop", "look"))]
              == ["FULL", "LEGACY"])
    finally:
        rqt.ROLLS_DIR = o_dir


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------

BASES = {"R1": [1.2, 0.66, 0.38], "R2": [0.8, 0.42, 0.26], "R3": [1.0, 0.6, 0.30],
         "R4": [0.7, 0.36, 0.25]}


def _synth_datasets():
    """Four synthetic rolls in film_base_nn_dataset's format; the baseline base
    is right on three and picks a denser scene colour on R3 (stored under the
    dataset's older 'analytical_*' keys, which the trainer still reads)."""
    out = {}
    for i, (rid, base) in enumerate(BASES.items()):
        pix, stems, facs = synth_roll(np.asarray(base), n=5, seed=10 + i)
        c = fbn.roll_cells(pix)
        ana = list(np.asarray(base) * (0.7 if rid == "R3" else 1.0))
        out[rid] = dict({k: c[k] for k in ("X", "m", "cnt", "pair_cell", "pair_frame",
                                           "pair_cnt")},
                        roll=rid, bw=False, stems=stems, factors=facs,
                        gt={"source": "override", "stem": "F0"}, gt_norm=list(base),
                        gt_how="stored", analytical_stem="F2", analytical_norm=ana)
    return out


def test_end_to_end(tmp):
    print("film_base_nn session (runner) -> fitted_stage.json -> manager adopt:")
    if not _has_torch():
        return
    import film_base_nn_dataset
    import run_calibration as rc
    ds = _synth_datasets()
    o_load, o_dir, o_disc = (film_base_nn_dataset.load_roll, rc.CALIB_DIR,
                             rc.discover_kind_rolls)
    film_base_nn_dataset.load_roll = lambda roll, preset, log=print: ds[roll["id"]]
    rc.CALIB_DIR = Path(tmp) / "calibrations"
    rc.discover_kind_rolls = lambda kind, roll_ids=None: [{"id": r} for r in BASES]
    o_calib = fbn.CALIB_DIR
    fbn.CALIB_DIR = rc.CALIB_DIR
    try:
        session = rc.run_session({"kind": "film_base_nn", "rolls": list(BASES),
                                  "fit": {"method": "train", "cross_validate": True,
                                          "cv_final_fit": True, "epochs": 150,
                                          "ensemble": 1, "hidden": "8"}})
    finally:
        film_base_nn_dataset.load_roll = o_load
        rc.discover_kind_rolls = o_disc
    try:
        res = json.loads((session / "results.json").read_text())
        agg = res["aggregate"]
        check("held-out: the roll the baseline gets wrong is fixed, none breaks",
              agg["base_wrong_rolls"] == 1 and agg["wrong_rolls"] == 0
              and agg["new_wrong_rolls"] == 0,
              json.dumps({k: agg[k] for k in ("wrong_rolls", "base_wrong_rolls",
                                              "max_error_d")}))
        check("verdict ADOPT", agg.get("verdict") == "ADOPT")
        check("final model written", (session / "model" / fbn.META_FILE).is_file())
        st = json.loads((session / "fitted_stage.json").read_text())
        meta = st["_meta"]
        check("fitted_stage = the film_base stage with FILM_BASE_NN_MODEL -> this session",
              st["nn"]["FILM_BASE_NN_MODEL"] == session.name
              and meta["stage"] == "film_base"
              and meta["model_field"] == "FILM_BASE_NN_MODEL"
              and meta["kind"] == "film_base_nn", json.dumps(meta)[:200])
        check("provenance: upstream vignette only",
              set((meta.get("upstream") or {})) == {"vignette"}, meta.get("upstream"))
        check("the session name resolves to its model until adopted",
              fbn.resolve_model_dir(session.name) == session / "model")
        fr = res["film_base_nn"]["folds"]
        check("every fold's model is kept (folds/<roll>/, heldout_baseline)",
              len(fr) == len(BASES)
              and all((session / f["fold_model"] / fbn.META_FILE).is_file()
                      for f in fr), [f.get("fold_model") for f in fr])
        _manager_adopt(session, tmp)
    finally:
        rc.CALIB_DIR, fbn.CALIB_DIR = o_dir, o_calib


def _run_synth_session(ds, fit, tmp, sub):
    """A film_base_nn session through the shared runner on the synthetic
    datasets `ds` (results.json, session folder)."""
    import film_base_nn_dataset
    import run_calibration as rc
    o_load, o_dir, o_disc, o_calib = (film_base_nn_dataset.load_roll, rc.CALIB_DIR,
                                      rc.discover_kind_rolls, fbn.CALIB_DIR)
    film_base_nn_dataset.load_roll = lambda roll, preset, log=print: ds[roll["id"]]
    rc.CALIB_DIR = fbn.CALIB_DIR = Path(tmp) / sub
    rc.discover_kind_rolls = lambda kind, roll_ids=None: [{"id": r} for r in ds]
    try:
        session = rc.run_session({"kind": "film_base_nn", "rolls": list(ds),
                                  "fit": fit})
        return json.loads((session / "results.json").read_text()), session
    finally:
        film_base_nn_dataset.load_roll = o_load
        rc.discover_kind_rolls = o_disc
        rc.CALIB_DIR, fbn.CALIB_DIR = o_dir, o_calib


def test_bw_rolls(tmp):
    print("B&W rolls in a film_base_nn session (scored in B&W mode; train_bw):")
    if not _has_torch():
        return
    ds = _synth_datasets()
    grey = [0.9, 0.88, 0.86]          # a faintly tinted B&W scan
    pix, stems, facs = synth_roll(np.asarray(grey), n=5, seed=40)
    c = fbn.roll_cells(pix)
    ds["B1"] = dict({k: c[k] for k in ("X", "m", "cnt", "pair_cell", "pair_frame",
                                       "pair_cnt")},
                    roll="B1", bw=True, stems=stems, factors=facs,
                    gt={"source": "override", "stem": "F0"}, gt_norm=grey,
                    gt_how="stored", analytical_stem="F0", analytical_norm=grey)
    fit = {"method": "train", "cross_validate": True, "cv_final_fit": True,
           "epochs": 60, "ensemble": 1, "hidden": "8"}
    res, session = _run_synth_session(ds, dict(fit), tmp, "cal_bw0")
    agg, folds = res["aggregate"], res["film_base_nn"]["folds"]
    meta = json.loads((session / "model" / fbn.META_FILE).read_text())
    check("train_bw=0: the B&W roll is SCORED (B&W mode) and in the verdict's count",
          agg["n_rolls"] == 5 and agg["bw_n_rolls"] == 1
          and agg["colour_n_rolls"] == 4 and res["per_roll"]["B1"]["bw"] is True,
          json.dumps({k: agg.get(k) for k in ("n_rolls", "bw_n_rolls")}))
    check("...but not trained on: the model's rolls are the colour ones, no B&W bias",
          sorted(meta["trained_on_rolls"]) == sorted(BASES)
          and meta.get("bias_bw") is None and meta.get("train_bw") == 0,
          meta.get("trained_on_rolls"))
    b1 = [f for f in folds if f["roll"] == "B1"]
    check("...its fold model is kept: the model of all colour rolls (held out)",
          len(b1) == 1 and (session / b1[0]["fold_model"] / fbn.META_FILE).is_file()
          and sorted(fbn.model_meta(session / b1[0]["fold_model"])
                     ["trained_on_rolls"]) == sorted(BASES))
    final = fbn.FilmBaseModel.load(session / "model")
    want = final.predict_cells(ds["B1"], bw=True)[0]
    check("...and it is scored by B&W mode (its record = the final model's B&W "
          "prediction)", np.allclose(np.log10(b1[0]["nn_norm"]), want, atol=1e-3))
    res1, s1 = _run_synth_session(ds, dict(fit, train_bw=1), tmp, "cal_bw1")
    meta1 = json.loads((s1 / "model" / fbn.META_FILE).read_text())
    f1 = {f["roll"]: f for f in res1["film_base_nn"]["folds"]}
    check("train_bw=1: the B&W roll trains the model too, with its own B&W bias",
          "B1" in meta1["trained_on_rolls"] and meta1.get("train_bw") == 1
          and isinstance(meta1.get("bias_bw"), float), meta1.get("bias_bw"))
    check("...and its own fold leaves it out",
          "B1" not in fbn.model_meta(s1 / f1["B1"]["fold_model"])["trained_on_rolls"]
          and len(f1) == 5)
    fm1 = fbn.FilmBaseModel.load(s1 / "model")
    want_bias = np.median([fm1.predict_cells(ds[r], bias=False)[0]
                           - np.log10(np.asarray(ds[r]["gt_norm"])) for r in BASES],
                          axis=0)
    check("...the colour bias is still the colour rolls' (B&W residuals excluded)",
          np.allclose(meta1["bias"], want_bias, atol=1e-5)
          and "train_bw=1" in res1["method_desc"], meta1["bias"])

    # train_bw=2: a SEPARATE B&W network (needs >= 2 B&W rolls to cross-validate)
    grey2 = [0.8, 0.79, 0.78]
    pix, stems, facs = synth_roll(np.asarray(grey2), n=5, seed=41)
    c = fbn.roll_cells(pix)
    ds["B2"] = dict({k: c[k] for k in ("X", "m", "cnt", "pair_cell", "pair_frame",
                                       "pair_cnt")},
                    roll="B2", bw=True, stems=stems, factors=facs,
                    gt={"source": "override", "stem": "F0"}, gt_norm=grey2,
                    gt_how="stored", analytical_stem="F0", analytical_norm=grey2)
    res0b, s0b = _run_synth_session(ds, dict(fit), tmp, "cal_bw0b")
    res2, s2 = _run_synth_session(ds, dict(fit, train_bw=2), tmp, "cal_bw2")
    m2 = fbn.FilmBaseModel.load(s2 / "model")
    m0 = fbn.FilmBaseModel.load(s0b / "model")
    meta2 = m2.meta
    check("train_bw=2: the final model carries a separate B&W network, trained on "
          "the B&W rolls only",
          m2.bw_model is not None and "bw_net" in meta2 and meta2["train_bw"] == 2
          and sorted(meta2["trained_on_rolls"]) == sorted(list(BASES) + ["B1", "B2"])
          and isinstance(m2.bw_model.bias_bw, float), meta2.get("trained_on_rolls"))
    check("...its colour network is train_bw=0's (same rolls, deterministic): colour "
          "rolls predict the same",
          all(np.allclose(m2.predict_cells(ds[r])[0], m0.predict_cells(ds[r])[0],
                          atol=1e-6) for r in BASES))
    want_b = m2.bw_model.predict_cells(ds["B1"], bw=True)[0]
    check("...and B&W mode runs the B&W network",
          np.allclose(m2.predict_cells(ds["B1"], bw=True)[0], want_b))
    f2 = {f["roll"]: f for f in res2["film_base_nn"]["folds"]}
    fb1 = fbn.FilmBaseModel.load(s2 / f2["B1"]["fold_model"])
    check("...a B&W roll's fold: the B&W network trained WITHOUT it (the other "
          "B&W roll), the colour network on all colour rolls",
          sorted(fb1.meta["trained_on_rolls"]) == sorted(list(BASES) + ["B2"])
          and fb1.bw_model is not None, fb1.meta["trained_on_rolls"])
    fr1 = fbn.FilmBaseModel.load(s2 / f2["R1"]["fold_model"])
    check("...a colour roll's fold: the colour network without it, the B&W network "
          "on both B&W rolls",
          sorted(fr1.meta["trained_on_rolls"]) == ["B1", "B2", "R2", "R3", "R4"]
          and fr1.bw_model is not None, fr1.meta["trained_on_rolls"])
    check("...train_bw=2 with one B&W roll can't cross-validate (says why)",
          _raises(lambda: _run_synth_session(
              {k: v for k, v in ds.items() if k != "B2"}, dict(fit, train_bw=2),
              tmp, "cal_bw2x"), "B&W"))


def _raises(fn, text):
    try:
        fn()
    except ValueError as e:
        return text in str(e)
    return False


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
    answers = iter(["fb_synth", "default__fb_synth"])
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
    o_stage = fbn.STAGE_DIR
    fbn.STAGE_DIR = Path(s.stage_dir("film_base"))
    try:
        ui._adopt_stage()
        check("adopt raised no error box", not errors, errors)
        sp = Path(s.stage_path("film_base", "fb_synth"))
        body = json.loads(sp.read_text())
        check("stage preset written, pointing at the adopted model name",
              body["nn"]["FILM_BASE_NN_MODEL"] == "fb_synth")
        check("model folder copied beside it",
              (sp.parent / "fb_synth" / fbn.META_FILE).is_file()
              and fbn.resolve_model_dir("fb_synth") == sp.parent / "fb_synth")
        cfg, info = s.load_with_info("default__fb_synth")
        check("new preset = default with the NN film base stage",
              cfg.FILM_BASE_NN_MODEL == "fb_synth"
              and info["stages"]["film_base"]["ref"] == "fb_synth")
        groups = [(g[0], g[1]) for g in ui._stage_groups()]
        check("manager numbers film_base_nn as the film_base stage (2.); the "
              "retired analytical film_base kind is listed as history",
              any(k == "film_base_nn" and lbl.startswith("2. ") for k, lbl in groups)
              and any(k == "film_base" and lbl.startswith("✕ ") for k, lbl in groups),
              [g[1][:24] for g in ui._stage_groups()])
        ui.kind_cb.setCurrentText("film_base_nn")
        ui._on_kind_selected()
        check("the roll list follows the kind",
              ui._roll_ids == ui._discover_roll_ids("film_base_nn"))
    finally:
        fbn.STAGE_DIR = o_stage
        QtWidgets.QInputDialog.getText = o_get
        QtWidgets.QMessageBox.question, QtWidgets.QMessageBox.information = o_q, o_i
        QtWidgets.QMessageBox.critical = o_c
        ui._selected_session = o_sel
        ui.close()


def main():
    sys.stdout.reconfigure(errors="replace")
    test_numpy_matches_torch()
    test_resolution_invariance()
    test_cells()
    test_schema_field()
    with tempfile.TemporaryDirectory() as tmp:
        test_model_io(tmp)
        test_lightfield_frame(tmp)
        test_process_roll(tmp)
        test_discovery(tmp)
        test_end_to_end(tmp)
        test_bw_rolls(tmp)
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        sys.exit(1)
    print("ALL NN-FILM-BASE TESTS PASSED")


if __name__ == "__main__":
    main()
