"""NN orientation (specs/11_nn_orientation.md) — fixture-free (synthetic pictures;
the real backbone file in presets/backbones/ is part of the repo).

  - adaptive_avg_pool == torch's adaptive_avg_pool2d (bins overlap when the side
    isn't a multiple of the grid)
  - the views / export-views algebra: the export turned r is the upright picture
    turned r - q (pixel-exact), and the four votes find the turn
  - the backbone: batched features == one by one; a wrong file (SHA-256) refused
  - model save / load; the kind / feature-version guards
  - the numpy classifier == sklearn's predict_log_proba
  - render_small is resolution-independent (an exact 2x frame: the same picture)
  - the schema: ORIENTATION_NN_MODEL in the INDEPENDENT orientation stage (no
    upstream; presets written before the stage load; other stages' digests
    unchanged)
  - process_roll with the stage's model: every frame carries the suggestion
    (= the model on that frame's picture), the session dict too; a missing model
    fails the roll; no model, no suggestion
  - the ground truth: shown record > your marking > darktable's turn > the
    model's suggestion stored with the frame > as exported; its digest follows
    the turns
  - END TO END on synthetic scenes: an orientation_nn session through the shared
    runner (leave-one-roll-out beats "as exported", fold models kept,
    fitted_stage.json without upstream), a retrain whose base is that model
    scores the base by its kept fold models (§, a tie: DO NOT ADOPT), and
    adopting it into a temp presets folder.

Run: uv run python auto_negadoctor/tests/test_orientation_nn.py
"""
import copy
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
import orientation_nn as on  # noqa: E402
import orientation_nn_train as ont  # noqa: E402
import tuning  # noqa: E402
from common import orientation as ori  # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(name)


def scene(seed, h=240, w=360):
    """An upright synthetic outdoor picture (uint8 RGB): a sky brightening to
    the horizon with a sun, dark textured ground below."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.float32)
    hz = int(h * (0.55 + 0.1 * rng.random()))
    t = np.linspace(0, 1, hz)[:, None, None]
    img[:hz] = (np.array([90, 140, 225]) * (1 - t) + np.array([210, 225, 245]) * t)
    yy, xx = np.mgrid[0:h, 0:w]
    sx, sy, r = rng.integers(w // 6, 5 * w // 6), rng.integers(h // 10, hz // 2), h // 12
    img[(xx - sx) ** 2 + (yy - sy) ** 2 < r * r] = (255, 250, 220)
    ground = np.array([55, 80, 35]) * (0.7 + 0.6 * rng.random((h - hz, w, 1)))
    img[hz:] = ground
    img += rng.normal(0, 4, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def synth_model(dim, seed=0, flag_below=0.9):
    rng = np.random.default_rng(seed)
    meta = {"kind": on.MODEL_KIND, "feature_version": on.FEATURE_VERSION,
            "backbone": ont._backbone_ref(), "flag_below": flag_below,
            "prior_logp": [float(v) for v in on.prior_logp([0, 0, 0, 3])],
            "prior_weight": 0.5}
    w = {"mean": rng.normal(0, 0.1, dim), "scale": 0.5 + rng.random(dim),
         "coef": rng.normal(0, 0.05, (4, dim)), "intercept": rng.normal(0, 0.1, 4)}
    return on.OrientationModel(meta, w)


# ---------------------------------------------------------------------------

def test_pool():
    print("adaptive_avg_pool == torch's adaptive_avg_pool2d:")
    rng = np.random.default_rng(1)
    for shape in ((2, 3, 7, 10), (1, 4, 8, 8), (1, 2, 5, 3)):
        fm = rng.normal(size=shape)
        got = on.adaptive_avg_pool(fm, 2)
        # the torch rule, written out: bin i spans floor(i L/g) .. ceil((i+1) L/g)
        n, c, hh, ww = shape
        ref = np.zeros((n, c, 2, 2))
        for i in range(2):
            for j in range(2):
                h0, h1 = (i * hh) // 2, -(-((i + 1) * hh) // 2)
                w0, w1 = (j * ww) // 2, -(-((j + 1) * ww) // 2)
                ref[:, :, i, j] = fm[:, :, h0:h1, w0:w1].mean(axis=(2, 3))
        ok = np.allclose(got, ref.reshape(n, -1))
        try:
            import torch
            tt = torch.nn.functional.adaptive_avg_pool2d(
                torch.from_numpy(fm), 2).flatten(1).numpy()
            ok = ok and np.allclose(got, tt)
        except ImportError:
            pass
        check(f"shape {shape}", ok)


def test_views():
    print("views / export views / the four votes:")
    up = scene(3)
    V = on.views(up)
    check("view q = the picture turned q quarters clockwise",
          all(np.array_equal(V[q], np.rot90(up, -q)) for q in range(4)))
    for q in range(4):
        export = ori.turn_array(up, ori.inverse(ori.QUARTERS[q]))
        check(f"export needing {q} quarter(s): turned back by ANSWER is upright",
              np.array_equal(ori.turn_array(export, ori.QUARTERS[q]), up))
        E = on.views(export)
        F = np.arange(4)[None, None, :, None] * np.ones((1, 1, 4, 1))   # [1,1,4,1]
        ev = ont.export_views(F, 0, q)[:, 0]
        check(f"  export turned r = upright view (r - {q}) % 4 (pixels + mapping)",
              all(np.array_equal(E[r], V[(r - q) % 4]) for r in range(4))
              and list(ev) == [(r - q) % 4 for r in range(4)])
        # a perfect classifier: view r needs ANSWER[(r - q) % 4] = (q - r) % 4
        P = np.log(np.full((4, 4), 1e-6))
        for r in range(4):
            P[r, (q - r) % 4] = 0.0
        check(f"  the votes give {q}", int(np.argmax(on.export_logp(P))) == q)


def test_backbone(tmp):
    print("the backbone (cv2.dnn on the ONNX file):")
    ref = ont._backbone_ref()
    bb = on.get_backbone(ref["file"], ref["sha256"])
    imgs = [scene(1), np.ascontiguousarray(np.rot90(scene(2))), scene(4, 200, 300)]
    F = bb.features(imgs)
    one = np.stack([bb.features([im])[0] for im in imgs])
    check("features: batched == one by one", np.allclose(F, one, atol=1e-4),
          f"max {np.abs(F - one).max():.2e}")
    check("dim = channels x grid^2", F.shape[1] % (on.POOL_GRID ** 2) == 0, F.shape)
    try:
        on.get_backbone(ref["file"], "0" * 64)
        refused = False
    except ValueError as e:
        refused = "retrain" in str(e)
    check("a model recorded on another file (SHA-256) is refused", refused)
    return F.shape[1]


def test_model_io(tmp, dim):
    print("model save / load + guards:")
    m = synth_model(dim, seed=2)
    d = Path(tmp) / "orient_io"
    m.save(d)
    m2 = on.OrientationModel.load(d)
    rng = np.random.default_rng(0)
    Fv = rng.normal(size=(4, dim))
    a, b = m.predict_features(Fv), m2.predict_features(Fv)
    check("a saved model predicts the same (float32 weights)",
          a["quarters"] == b["quarters"] and np.allclose(a["p"], b["p"], atol=1e-3),
          f"{a} vs {b}")
    check("prediction shape: quarters / turn code / p / conf / flag",
          b["turn"] == ori.QUARTERS[b["quarters"]] and abs(sum(b["p"]) - 1) < 1e-3
          and b["conf"] == max(b["p"]) and b["flag"] == (b["conf"] < 0.9))
    for bad, why in ((dict(m.meta, kind="crop_nn"), "kind"),
                     (dict(m.meta, feature_version=on.FEATURE_VERSION + 1), "version")):
        try:
            on.OrientationModel(bad, m.weights)
            ok = False
        except ValueError:
            ok = True
        check(f"a wrong {why} is refused", ok)
    check("get_model loads by folder", on.get_model(str(d)).name == "orient_io")


def test_head_matches_sklearn():
    print("numpy classifier == sklearn:")
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(3)
    X = rng.normal(size=(200, 30)) + np.repeat(np.eye(4, 30) * 2, 50, axis=0)
    y = np.repeat(np.arange(4), 50)
    w = ont.fit_head(X, y, 0.1)
    m = on.OrientationModel({"kind": on.MODEL_KIND, "feature_version": on.FEATURE_VERSION,
                             "backbone": {"file": "x"}}, w)
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(X), y)
    ref = lr.predict_log_proba(sc.transform(X[:20]))
    got = m.view_logp(X[:20])
    check("view_logp == predict_log_proba", np.allclose(got, ref, atol=1e-4),
          f"max {np.abs(got - ref).max():.2e}")


def test_render_resolution():
    print("render_small is resolution-independent:")
    rng = np.random.default_rng(5)
    h, w = 600, 900          # both sizes are downsampled to LONG_SIDE
    lin = (0.05 + 0.5 * rng.random((h // 6, w // 6, 3))).astype(np.float32)
    lin = np.repeat(np.repeat(lin, 6, 0), 6, 1)
    lin2 = np.repeat(np.repeat(lin, 2, 0), 2, 1)
    p = {"film_stock": 1, "Dmin": [1.0, 0.6, 0.35],
                               "wb_high": [1.0, 1.0, 1.0], "wb_low": [1.0, 1.0, 1.0],
                               "D_max": 1.6, "offset": -0.02, "black": 0.0,
                               "gamma": 4.0, "soft_clip": 0.75, "exposure": 0.9}
    crop = [0.1, 0.1, 0.8, 0.8]
    a = on.render_small(lin, p, crop).astype(int)
    b = on.render_small(lin2, p, crop).astype(int)
    check("a 2x frame gives the same small picture",
          a.shape == b.shape and np.abs(a - b).mean() < 1.0 and a.shape[1] == on.LONG_SIDE,
          f"{a.shape} {np.abs(a - b).mean():.3f}")


def test_schema():
    print("ORIENTATION_NN_MODEL in the INDEPENDENT orientation stage:")
    check("its own stage, last in the pipeline",
          tuning.STAGE_OF["ORIENTATION_NN_MODEL"] == "orientation"
          and tuning.PIPELINE[-1] == "orientation")
    check("independent: no upstream (a retrained inversion never flags it)",
          tuning.upstream_of("orientation") == [] and "orientation" in tuning.INDEPENDENT)
    check("the other stages' upstream is unchanged",
          tuning.upstream_of("inversion") == ["vignette", "film_base", "crop"])
    cfg = tuning.load("default")
    flat = tuning.to_mapping(cfg)
    flat.pop("ORIENTATION_NN_MODEL")
    check("a preset written before the stage loads with '' (no model)",
          tuning.from_mapping(flat).ORIENTATION_NN_MODEL == "")
    with tempfile.TemporaryDirectory() as td:
        from common.calibration.schema import TuningSchema
        s = TuningSchema(tuning.FIELDS, tuning.GROUPS, td, pipeline=tuning.PIPELINE,
                         independent=tuning.INDEPENDENT)
        stages = {st: v for st, v in tuning.to_nested(cfg).items() if st != "orientation"}
        s.dump_composite(stages, s.preset_path("old"))
        c2, info = s.load_with_info("old")
        check("a composite without the orientation stage is written + loads",
              c2.ORIENTATION_NN_MODEL == "" and not info["warnings"])
        from common.calibration import adopt
        check("... the stage reads 'not set' (not 'inline'), and a preset made "
              "from it leaves it out too",
              info["stages"]["orientation"]["omitted"]
              and not info["stages"]["crop"]["omitted"]
              and "orientation: not set" in s.describe("old")
              and "orientation" not in adopt.composite_stages(s, "old", {}),
              s.describe("old"))
        try:
            s.dump_composite({k: v for k, v in stages.items() if k != "crop"},
                             s.preset_path("bad"))
            refused = False
        except ValueError:
            refused = True
        check("only an INDEPENDENT stage may be left out (the crop may not)", refused)
        check("an unset model leaves its stage digest = the empty stage's",
              s.stage_digest(c2, "orientation") == s.stage_digest(
                  c2._replace(ORIENTATION_NN_MODEL=""), "orientation")
              and s.stage_digest(c2._replace(ORIENTATION_NN_MODEL="m"), "orientation")
              != s.stage_digest(c2, "orientation"))


def test_process_roll(tmp, dim):
    print("process_roll with the orientation stage's ORIENTATION_NN_MODEL:")
    from test_bw import _make_roll, crop_fallback, ORANGE_TINT
    m = synth_model(dim, seed=7, flag_below=0.5)
    d = Path(tmp) / "proll_orient"
    m.save(d)
    m = on.OrientationModel.load(d)
    cfg = an.DEFAULT_TUNING._replace(ORIENTATION_NN_MODEL=str(d))
    with tempfile.TemporaryDirectory() as rt, crop_fallback():
        paths = _make_roll(rt, ORANGE_TINT, n=3, w=240, h=180)
        frames, roll = an.process_roll(paths, {}, cfg=cfg)
        ok = [f for f in frames if not f.get("error")]
        check("the roll runs", roll is not None and len(ok) == 3,
              [f.get("error") for f in frames][:1])
        on_ok = all(isinstance(f.get("orientation_nn"), dict)
                    and "quarters" in f["orientation_nn"] for f in ok)
        check("every frame carries the model's suggestion", on_ok,
              [f.get("orientation_nn") for f in ok][:1])
        if on_ok:
            same = True
            for f in ok:
                lin = an.load_frame(f["path"], f.get("vignette"))[1]
                want = m.predict_frame(lin, f["params"], f["border"])
                same = same and want["quarters"] == f["orientation_nn"]["quarters"] \
                    and np.allclose(want["p"], f["orientation_nn"]["p"], atol=1e-4)
            check("... = the model on the frame's picture (params inside its crop)",
                  same)
            sd = an.frame_session_dict(ok[0], roll)
            check("the session dict carries it (+ the model ref)",
                  sd.get("orientation_nn", {}).get("model_ref") == str(d)
                  and sd["orientation_nn"]["turn"] == ori.QUARTERS[
                      sd["orientation_nn"]["quarters"]])
        nf, nroll = an.process_roll(paths, {}, cfg=cfg._replace(
            ORIENTATION_NN_MODEL="no_such_orientation_model"))
        check("a missing model fails the roll, saying why",
              nroll is None and all("can't load" in (f.get("error") or "") for f in nf),
              [f.get("error") for f in nf][:1])
        f0, r0 = an.process_roll(paths, {}, cfg=cfg._replace(ORIENTATION_NN_MODEL=""))
        check("no model: no suggestion", r0 is not None
              and all("orientation_nn" not in f for f in f0 if not f.get("error")))


def test_gt_loader(tmp):
    print("the orientation ground truth (what the screen showed):")
    import heldout_baseline as hb
    import run_quality_tests as rqt
    d = Path(tmp) / "gtroll" / "gt_x"
    d.mkdir(parents=True)
    (d / "gt_session.json").write_text(json.dumps({"reviewed": ["orientation"]}))
    anns = {"A": {"orientation": {"corrected": 5},
                  "shown": {"params": {"gamma": 4.0}, "orientation": 6}},
            "B": {"orientation": {"auto": 0, "corrected": 5}},
            "C": {}, "D": {}, "E": {}}
    sugg = {"C": {"turn": 6, "quarters": 3}, "E": {"turn": 5, "error": "boom"}}
    for stem, a in anns.items():
        (d / f"{stem}_annotations.json").write_text(json.dumps(dict(stem=stem, **a)))
        dbg = {"stem": stem}
        if stem in sugg:
            dbg["orientation_nn"] = sugg[stem]
        (d / f"{stem}_debug_nega.json").write_text(json.dumps(dbg))
    fx = sorted(str(p) for p in d.glob("*_annotations.json"))
    gt = rqt._load_gt_orientation(fx)
    got = {s: (g["turn"], g["marked"]) for s, g in gt.items()}
    check("shown > marking > the stored suggestion > as exported (an errored "
          "suggestion doesn't count)",
          got == {"A": (6, True), "B": (5, True), "C": (6, False), "D": (0, False),
                  "E": (0, False)}, got)
    d1 = hb.gt_digest(fx, "orientation_nn")
    a = json.loads((d / "C_annotations.json").read_text())
    (d / "C_annotations.json").write_text(json.dumps(dict(a, orientation={"corrected": 0})))
    d2 = hb.gt_digest(fx, "orientation_nn")
    check("its digest follows the approved turns", d1 != d2 and len(d1) == 16)


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------

ROLLS = ("R1", "R2", "R3", "R4")


def _synth_dataset(rid, k):
    stems, turns, ups = [], [], []
    for i in range(8):
        stems.append(f"F{i}")
        # 2 frames turned counter-clockwise, 1 clockwise, the rest as exported
        turns.append(ori.CCW if i in (1, 5) else ori.CW if i == 3 else ori.NONE)
        ups.append(scene(100 * k + i))
    return {"roll": rid, "stems": stems, "turns": turns, "marked": [t != 0 for t in turns],
            "bw": [False] * 8, "upright": ups}


def test_end_to_end(tmp):
    print("orientation_nn session (runner) -> folds kept -> § baseline -> adopt:")
    import heldout_baseline as hb
    import orientation_nn_dataset as ond
    import run_calibration as rc
    from common.calibration import adopt
    ds = {r: _synth_dataset(r, k) for k, r in enumerate(ROLLS)}
    saved = (ond.load_roll, ond._cache_key, ont.FEAT_DIR, ont.base_model_of,
             rc.CALIB_DIR, rc.discover_kind_rolls, hb.CALIB_DIR, on.CALIB_DIR)
    ond.load_roll = lambda roll, log=print: ds[roll["id"]]
    ond._cache_key = lambda roll: f"synth-{roll['id']}"
    ont.FEAT_DIR = Path(tmp) / "feat"
    ont.base_model_of = lambda preset, log=print: (None, "test: every frame as exported")
    rc.CALIB_DIR = hb.CALIB_DIR = on.CALIB_DIR = Path(tmp) / "calibrations"
    rc.discover_kind_rolls = lambda kind, roll_ids=None: [{"id": r} for r in ROLLS]
    try:
        session = rc.run_session({"kind": "orientation_nn", "rolls": list(ROLLS),
                                  "fit": {"method": "train", "cross_validate": True,
                                          "cv_final_fit": True}})
        res = json.loads((session / "results.json").read_text())
        agg = res["aggregate"]
        check("held-out: fewer wrong turns than 'as exported' (12 turned frames)",
              agg["base_errors"] == 12 and agg["errors"] <= 2,
              json.dumps({k: agg[k] for k in ("errors", "base_errors", "flagged")}))
        check("verdict ADOPT", agg.get("verdict") == "ADOPT")
        folds = res["orientation_nn"]["folds"]
        check("every fold's model is kept (folds/<roll>/)",
              len(folds) == 4 and all((session / f["fold_model"] / on.META_FILE).is_file()
                                      for f in folds))
        st = json.loads((session / "fitted_stage.json").read_text())
        meta = st["_meta"]
        check("fitted_stage = the orientation stage, ORIENTATION_NN_MODEL -> this "
              "session, no upstream (independent)",
              st["nn"]["ORIENTATION_NN_MODEL"] == session.name
              and meta["stage"] == "orientation"
              and meta["model_field"] == "ORIENTATION_NN_MODEL"
              and not meta.get("upstream"), json.dumps(meta)[:300])
        mm = json.loads((session / "model" / on.META_FILE).read_text())
        check("the model records its backbone (file + SHA-256) and no upstream",
              mm["backbone"]["sha256"] == ont._backbone_ref()["sha256"]
              and mm["upstream_digests"] == {} and mm["trained_on_rolls"] == list(ROLLS))
        check("the session name resolves to its model",
              on.resolve_model_dir(session.name) == session / "model")

        # a retrain whose base preset names that model: its baseline is the
        # model's kept fold models (§), so the identical retrain ties
        base = on.OrientationModel.load(session / "model")
        ont.base_model_of = lambda preset, log=print: (base, "test: the first model")
        s2 = rc.run_session({"kind": "orientation_nn", "rolls": list(ROLLS),
                             "fit": {"method": "train", "cross_validate": True,
                                     "cv_final_fit": False}})
        r2 = json.loads((s2 / "results.json").read_text())
        f2 = r2["orientation_nn"]["folds"]
        check("§: every roll's baseline = the base model's fold model (held out)",
              all(f.get("base_refold") == session.name for f in f2),
              [f.get("base_refold") for f in f2])
        check("... which scores like the retrain (same data): a tie, DO NOT ADOPT",
              r2["aggregate"]["base_errors"] == r2["aggregate"]["errors"]
              == agg["errors"] and r2["aggregate"].get("verdict") == "DO NOT ADOPT",
              json.dumps({k: r2["aggregate"][k] for k in ("errors", "base_errors")}))

        # adopt into a temp presets folder (the manager's Results -> Adopt)
        from common.calibration.schema import TuningSchema
        pd = Path(tmp) / "presets"
        s = TuningSchema(tuning.FIELDS, tuning.GROUPS, str(pd), pipeline=tuning.PIPELINE,
                         independent=tuning.INDEPENDENT)
        cfg0 = tuning.load("default")
        for stg in s.PIPELINE:
            s.dump_stage(cfg0, stg, s.stage_path(stg, "default"), {"stage": stg})
        s.dump_composite({stg: "default" for stg in s.PIPELINE}, s.preset_path("default"))
        plan = adopt.plan_adopt(s, session, "orient_synth", rc.ADAPTER)
        adopt.apply_adopt(s, plan)
        sp = Path(s.stage_path("orientation", "orient_synth"))
        body = json.loads(sp.read_text())
        check("stage preset + model folder written",
              body["nn"]["ORIENTATION_NN_MODEL"] == "orient_synth"
              and (sp.parent / "orient_synth" / on.META_FILE).is_file())
        info = adopt.write_composite(
            s, adopt.composite_stages(s, "default", {"orientation": "orient_synth"}),
            s.preset_path("default_orient"))
        check("a preset with it has no upstream warnings", not info["warnings"],
              info["warnings"])
        # the inversion stage swapped for other values: still no warning on it
        inv = copy.deepcopy(tuning.to_nested(cfg0)["inversion"])
        inv["nn"]["INVERSION_NN_MODEL"] = "some_other_model"
        _c, info2 = s.resolve(dict(adopt.composite_stages(
            s, "default_orient", {}), inversion=inv))
        check("... also when the inversion before it changes (independent)",
              not [w for w in info2["warnings"] if w.startswith("orientation")],
              info2["warnings"])
    finally:
        (ond.load_roll, ond._cache_key, ont.FEAT_DIR, ont.base_model_of,
         rc.CALIB_DIR, rc.discover_kind_rolls, hb.CALIB_DIR, on.CALIB_DIR) = saved


def main():
    sys.stdout.reconfigure(errors="replace")
    test_pool()
    test_views()
    test_head_matches_sklearn()
    test_render_resolution()
    test_schema()
    with tempfile.TemporaryDirectory() as tmp:
        dim = test_backbone(tmp)
        test_model_io(tmp, dim)
        test_process_roll(tmp, dim)
        test_gt_loader(tmp)
        test_end_to_end(tmp)
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        sys.exit(1)
    print("ALL NN-ORIENTATION TESTS PASSED")


if __name__ == "__main__":
    main()
