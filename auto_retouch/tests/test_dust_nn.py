"""The NN dust dots (specs/07_nn_dust_spec.md): runtime (dust_nn), dataset
(dust_nn_dataset) and trainer (dust_nn_train). Fixture-free: synthetic frames in
a temp folder; the real rolls, nn_cache and calibrations folders are never
touched (the dataset cache is redirected into the temp folder).

  * features are resolution-free: the same scene at an exact 2x copy gives the
    same features for the same specks;
  * the exported trees ARE sklearn's model (numpy == decision_function), the
    save / load round trip is exact, the MLP forward is the trainer's;
  * labels: a candidate under a dot brush = 1, under a thread = -1, else 0;
  * production with a model: detect() takes its dots from the model (nn_p on
    every dot, the specks found, the detail not), a preset naming the model
    by folder does the same, and a region detect gives the same dots as the
    full detect inside the rectangle;
  * the debug UI: the boost lowers the model's p threshold by x, a rejected
    "nn" candidate names DOT_NN_MIN_P;
  * the trainer end to end through the shared runner (two synthetic rolls,
    leave-one-roll-out + final fit): fold models kept, model/ written,
    fitted_preset.json names the session's model, the verdict recorded;
  * the registry leaves the model name out of the fittable constants.

Run: uv run python auto_retouch/tests/test_dust_nn.py
"""
import json
import shutil
import sys
import tempfile
import types
from pathlib import Path

import cv2
import numpy as np

TESTS = Path(__file__).resolve().parent
PKG = TESTS.parent
REPO = PKG.parent
sys.path[:0] = [str(PKG), str(TESTS), str(REPO)]

import detect_dust as dd                    # noqa: E402
import dust_nn                              # noqa: E402
import dust_nn_dataset as dsn               # noqa: E402
import dust_nn_train as T                   # noqa: E402
import retouch_gt                           # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(name)


# ---------------------------------------------------------------- a scene

W, H = 900, 600


def scene(seed=0, n_specks=6, thread=False):
    """A W x H BGR frame: soft shading + grain, a band of fine stripes and a
    patch of crowded small highlights (detail: must stay) and `n_specks`
    bright specks on flat areas (dust). Returns (bgr uint8, gt spots)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = 70 + 50 * xx / W + 25 * yy / H
    img += cv2.GaussianBlur(rng.normal(0, 2.5, (H, W)).astype(np.float32), (0, 0), 0.7)
    band = (yy > 470) & (yy < 540)
    img[band] += 30 * np.sign(np.sin(xx[band] / 2.0))
    for _ in range(120):                          # crowded highlights (foliage)
        x, y = int(rng.uniform(620, 860)), int(rng.uniform(40, 220))
        cv2.circle(img, (x, y), int(rng.integers(1, 3)), float(rng.uniform(150, 210)), -1)
    gt = []
    pts = []
    while len(pts) < n_specks:
        x, y = float(rng.uniform(40, 560)), float(rng.uniform(40, 430))
        if all((x - a) ** 2 + (y - b) ** 2 > 60 ** 2 for a, b in pts):
            pts.append((x, y))
    for x, y in pts:
        # radius 2-3 px = 0.3-0.5% of the 600 px short side (dust-dot sized)
        r = int(rng.integers(2, 4))
        cv2.circle(img, (int(round(x)), int(round(y))), r, 235.0, -1)
        gt.append({"kind": "dot", "cx": round(x), "cy": round(y), "radius_px": float(r),
                   "brush_radius_px": float(r + 3), "src_cx": round(x) + 25.0,
                   "src_cy": float(round(y))})
    if thread:
        cv2.line(img, (300, 560), (420, 585), 225.0, 2)
        gt.append({"kind": "stroke", "path": [[300.0, 560.0], [360.0, 572.5], [420.0, 585.0]],
                   "cx": 300.0, "cy": 560.0, "brush_radius_px": 4.0,
                   "src_cx": 300.0, "src_cy": 520.0})
    gray = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), gt


def write(folder, stem, bgr):
    p = Path(folder) / f"{stem}.png"
    cv2.imwrite(str(p), bgr)
    return p


def frame_dict(path, gt, stem):
    return {"stem": stem, "image": Path(path), "size": (W, H), "spots": gt,
            "recorded": True, "session": "gt_test"}


def nearest(feat, x, y):
    d = np.hypot(feat["cx"] - x, feat["cy"] - y)
    i = int(np.argmin(d)) if len(d) else -1
    return i, (float(d[i]) if i >= 0 else 1e9)


# ---------------------------------------------------------------- tests

def test_features_resolution(tmp):
    print("features are resolution-free (an exact 2x copy)")
    cfg = dd.DEFAULT_TUNING
    bgr, gt = scene(0)
    big = np.repeat(np.repeat(bgr, 2, axis=0), 2, axis=1)
    f1 = dsn.compute_features(write(tmp, "s1", bgr), cfg)
    f2 = dsn.compute_features(write(tmp, "s2", big), cfg)
    worst, per = 0.0, []
    for s in gt:
        i, d1 = nearest(f1, s["cx"], s["cy"])
        j, d2 = nearest(f2, 2 * s["cx"] + 0.5, 2 * s["cy"] + 0.5)
        if d1 > 3 or d2 > 6:
            per.append(None)
            continue
        diff = np.abs(f1["X"][i].astype(np.float64) - f2["X"][j])
        per.append(diff)
        worst = max(worst, float(diff.max()))
    found = sum(p is not None for p in per)
    check("every speck is a candidate at both sizes", found == len(gt), f"{found}/{len(gt)}")
    if found:
        stack = np.array([p for p in per if p is not None])
        med = np.median(stack, axis=0)
        # (window sides are rounded to odd pixel counts: on this small frame that
        # alone moves a grain std by up to ~0.16 in log; a pixel-sized constant
        # — e.g. the 3x3-px smoothing this test once caught — moved one by 0.6)
        bad = [dust_nn.FEATURE_NAMES[k] for k in np.nonzero(stack.max(axis=0) > 0.3)[0]]
        check("... with the same features (every feature within 0.3, median within "
              "0.15)", not bad and float(med.max()) < 0.15,
              f"worst {worst:.3f}; median worst {float(med.max()):.3f}; off: {bad}")


def test_heal_cost(tmp):
    print("the threshold fit prices candidates like the picture score")
    cfg = dd.DEFAULT_TUNING
    bgr, gt = scene(0)
    big = np.repeat(np.repeat(bgr, 2, axis=0), 2, axis=1)
    f1 = dsn.compute_features(write(tmp, "c1", bgr), cfg)
    f2 = dsn.compute_features(write(tmp, "c2", big), cfg)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sp1, sp2, ratio = [], [], []
    for s in gt:
        if s["kind"] != "dot":
            continue
        i, d1 = nearest(f1, s["cx"], s["cy"])
        j, d2 = nearest(f2, 2 * s["cx"] + 0.5, 2 * s["cy"] + 0.5)
        if d1 <= 3 and d2 <= 6:
            sp1.append(float(f1["cost"][i]))
            sp2.append(float(f2["cost"][j]))
            # what the picture score charges for leaving this one speck
            left = retouch_gt.score_frame(retouch_gt.FrameTruth(gray, [s]), [])["left"]
            ratio.append(sp1[-1] / max(left, 1e-6))
    check("a speck's price ~ what the score charges for leaving it (x0.5..2)",
          ratio and 0.5 <= min(ratio) and max(ratio) <= 2.0,
          f"price / charge {min(ratio, default=0):.2f}..{max(ratio, default=0):.2f}; "
          f"prices {min(sp1, default=0):.0f}..{max(sp1, default=0):.0f}")
    rel = [abs(a - b) / max(a, b) for a, b in zip(sp1, sp2)]
    check("... the same on an exact 2x copy (within 25%)", rel and max(rel) < 0.25,
          f"worst {max(rel, default=1):.2f}")
    # sorted by logit: 10 free non-dust, 5 dust worth 20, 10 non-dust worth 20
    lg = np.concatenate([np.full(10, 6.0), np.full(5, 4.0), np.full(10, 2.0)])
    y = np.array([0] * 10 + [1] * 5 + [0] * 10)
    c = np.array([0.0] * 10 + [20.0] * 5 + [20.0] * 10)
    p_count, _ = T.best_threshold(lg, y, 3.0, 1.0)
    p_cost, _ = T.best_threshold(lg, y, 3.0, 1.0, c)
    check("counted alike, 10 FPs outweigh 5 dust: accept nothing", p_count >= 1.0, p_count)
    check("priced, the free FPs are taken to heal the dust (cut between 4 and 2)",
          dust_nn._sigmoid(2.0) < p_cost < dust_nn._sigmoid(4.0), round(p_cost, 4))


def test_model_io(tmp):
    print("the exported trees, the save / load, the MLP forward")
    from sklearn.ensemble import HistGradientBoostingClassifier
    rng = np.random.default_rng(1)
    X = rng.normal(size=(3000, dust_nn.N_FEATURES)).astype(np.float32)
    y = ((X[:, 0] + 0.5 * X[:, 3] - X[:, 7] ** 2 + rng.normal(0, 0.3, 3000)) > 0).astype(int)
    clf = HistGradientBoostingClassifier(max_iter=40, max_leaf_nodes=15,
                                         early_stopping=False, random_state=0)
    clf.fit(X.astype(np.float64), y)
    w = T.export_gbm(clf)
    ref = clf.decision_function(X.astype(np.float64))
    ours = dust_nn.gbm_raw(w, X)
    check("numpy trees == sklearn's decision_function", float(np.abs(ref - ours).max()) < 1e-9,
          f"max |diff| {float(np.abs(ref - ours).max()):.2g}")
    o = T.resolve_opts({})
    m = dust_nn.DustModel(T._meta(o, trees=40), w)
    m.threshold = m.meta["threshold"] = 0.37
    sess = Path(tmp) / "a_session"
    m.save(sess / "model")
    m2 = dust_nn.DustModel.load(sess)                # a session folder resolves
    check("save / load: the same logits, the threshold kept",
          float(np.abs(m2.logits(X) - m.logits(X)).max()) == 0.0
          and abs(m2.threshold - 0.37) < 1e-12)
    check("thresholds stay float64 on disk", m2.weights["threshold"].dtype == np.float64)
    # the MLP: its loss gradient = the numerical one (weighted, regularized)
    from scipy.optimize import check_grad
    sizes = [5, 4, 3, 1]
    th = T._pack(T._init(np.random.default_rng(2), sizes))
    xg = rng.normal(size=(40, 5))
    yg = (rng.random(40) > 0.6).astype(np.float64)
    swg = rng.uniform(0.5, 3.0, 40)
    err = check_grad(lambda t: T._loss(t, sizes, xg, yg, swg, 1e-3)[0],
                     lambda t: T._loss(t, sizes, xg, yg, swg, 1e-3)[1], th)
    check("MLP: the analytic gradient = the numerical one", err < 1e-5, f"{err:.2g}")
    om = T.resolve_opts({"arch": "mlp", "hidden": "8", "members": 2, "iters": 100,
                         "neg_frac": 1.0})
    wm, meta = T.fit_network(X, y.astype(np.int8), om, 0)
    mm = dust_nn.DustModel(meta, wm)
    x = np.clip((X.astype(np.float64) - wm["mu"]) / wm["sd"], -8, 8)
    man = np.mean([np.tanh(x @ wm[f"m{k}.l0.w"] + wm[f"m{k}.l0.b"]) @ wm[f"m{k}.head.w"][:, 0]
                   + wm[f"m{k}.head.b"][0] for k in range(2)], axis=0)
    check("MLP: the runtime forward = the trained network",
          float(np.abs(mm.logits(X) - man).max()) < 1e-9)
    acc = float(((mm.logits(X) > 0) == (y > 0)).mean())
    check("MLP: it learned the rule", acc > 0.85, f"accuracy {acc:.2f}")
    try:
        dust_nn.DustModel(dict(m.meta, feature_version=dust_nn.FEATURE_VERSION + 1), w)
        check("a model of another feature version refuses to load", False)
    except ValueError:
        check("a model of another feature version refuses to load", True)


def test_labels():
    print("labels from the approved brushes")
    feat = {"cx": np.array([100.0, 104.0, 200.0, 360.0, 500.0]),
            "cy": np.array([100.0, 100.0, 50.0, 573.0, 300.0])}
    gt = [{"kind": "dot", "cx": 100.0, "cy": 100.0, "brush_radius_px": 5.0},
          {"kind": "stroke", "path": [[300.0, 560.0], [420.0, 585.0]], "brush_radius_px": 4.0}]
    y = dsn.labels_for(feat, gt)
    check("dot brush -> 1, thread -> -1, elsewhere 0", y.tolist() == [1, 1, 0, -1, 0], y.tolist())


def _train_frames(tmp, seeds, roll="R"):
    cfg = dd.DEFAULT_TUNING
    out = []
    for s in seeds:
        bgr, gt = scene(s, thread=(s % 2 == 0))
        stem = f"{roll}_{s}"
        p = write(tmp, stem, bgr)
        fr = frame_dict(p, gt, stem)
        feat = dsn.frame_features(roll, fr, cfg)
        out.append({"roll": roll, "stem": stem, "frame": fr, "X": feat["X"],
                    "y": dsn.labels_for(feat, gt), "cost": feat["cost"],
                    "cx": feat["cx"], "cy": feat["cy"], "w": feat["w"], "h": feat["h"]})
    return out


def test_detect_with_model(tmp):
    print("production with a model")
    cfg = dd.DEFAULT_TUNING
    data = _train_frames(tmp, range(1, 7))
    o = T.resolve_opts({"thr_folds": 0, "trees": 80, "neg_frac": 1.0})
    model = T.build_model(data, o, log=lambda m: None)
    bgr, gt = scene(11)
    p = write(tmp, "test", bgr)
    spots, rej, err, _ls = dd.detect(str(p), cfg=cfg, dot_model=model, collect_rejects=True)
    dots = [s for s in spots if s.get("kind", "dot") == "dot"]
    check("no error, every dot carries the model's p", err is None and dots
          and all("nn_p" in s and s["nn_p"] >= model.threshold for s in dots),
          f"{len(dots)} dots")
    hit = sum(1 for g in gt if any(np.hypot(s["cx"] - g["cx"], s["cy"] - g["cy"]) < 4
                                   for s in dots))
    check("the specks are found", hit >= len(gt) - 1, f"{hit}/{len(gt)}")
    in_detail = [s for s in dots if (620 <= s["cx"] <= 860 and 40 <= s["cy"] <= 220)
                 or 470 < s["cy"] < 540]
    check("the crowded highlights / stripes are left alone", len(in_detail) <= 1,
          f"{len(in_detail)} dots in the detail")
    # a preset naming the model (a folder) = the same dots
    mdir = Path(tmp) / "m"
    model.save(mdir)
    cfg_m = cfg._replace(DOT_NN_MODEL=str(mdir))
    s2, _r, _e, _l = dd.detect(str(p), cfg=cfg_m)
    key = lambda ss: sorted((round(s["cx"], 2), round(s["cy"], 2), round(s["brush_radius_px"], 2))
                            for s in ss if s.get("kind", "dot") == "dot")
    check("a preset naming the model by folder detects the same dots", key(s2) == key(spots))
    # the region detect (the boost tool) inside a rectangle = the full detect there
    roi = (150, 100, 520, 420)
    inside = lambda ss: [s for s in ss if roi[0] <= s["cx"] < roi[2] and roi[1] <= s["cy"] < roi[3]]
    rs, _r, rerr, _l = dd.detect_region(str(p), roi, cfg=cfg_m)
    check("region detect: the same dots as the full detect inside the rectangle",
          rerr is None and key(inside(rs)) == key(inside(s2)),
          f"{len(inside(rs))} vs {len(inside(s2))}")
    # the debug UI's boost: the p threshold divided by x
    import debug_ui as dbg
    ui = dbg.DustDebugUI.__new__(dbg.DustDebugUI)
    b = ui._boosted_cfg(cfg_m, 4.0)
    check("boost x4 with a model: DOT_NN_MIN_P = its threshold / 4",
          abs(b.DOT_NN_MIN_P - model.threshold / 4) < 1e-9,
          f"{b.DOT_NN_MIN_P:.4f} vs {model.threshold:.4f}")
    check("boost without a model leaves DOT_NN_MIN_P alone",
          ui._boosted_cfg(cfg, 4.0).DOT_NN_MIN_P == cfg.DOT_NN_MIN_P)
    check("a rejected 'nn' candidate names DOT_NN_MIN_P",
          "DOT_NN_MIN_P" in ui._reject_params_for("nn", "p=0.10<0.40"))
    lowered = sorted(dd.detect(str(p), cfg=b)[0], key=lambda s: s["cx"])
    check("... and finds at least as many dots", len([s for s in lowered
                                                      if s.get("kind", "dot") == "dot"])
          >= len(dots))


def scene_corrections(seed):
    """scene()'s background + detail with three speck classes 10% apart:
    'dust' gray 235 (the cascade keeps them), 'tint' a coloured 235 (the
    cascade drops them: colour) and 'pale' gray 200 (the cascade keeps them).
    The ground truth says dust = dust + tint, not pale — the corrections a
    stacked model must learn. Returns (bgr, gt spots, {class: [(x, y)]})."""
    bgr, _gt = scene(seed, n_specks=0)
    rng = np.random.default_rng(1000 + seed)
    pts = []
    while len(pts) < 9:
        x, y = float(rng.uniform(40, 560)), float(rng.uniform(40, 430))
        if all((x - a) ** 2 + (y - b) ** 2 > 60 ** 2 for a, b in pts):
            pts.append((round(x), round(y)))
    cls = {"dust": pts[:3], "tint": pts[3:6], "pale": pts[6:]}
    colour = {"dust": (235, 235, 235), "tint": (120, 235, 235), "pale": (200, 200, 200)}
    gt = []
    for name, ps in cls.items():
        for x, y in ps:
            cv2.circle(bgr, (x, y), 2, colour[name], -1)
            if name != "pale":
                gt.append({"kind": "dot", "cx": x, "cy": y, "radius_px": 2.0,
                           "brush_radius_px": 5.0, "src_cx": x + 25.0, "src_cy": float(y)})
    return bgr, gt, cls


def test_stacked_corrections(tmp):
    print("stacked on the cascade: the model learns where the ground truth disagrees")
    cfg = dd.DEFAULT_TUNING
    data = []
    for s in range(40, 50):
        bgr, gt, _cls = scene_corrections(s)
        stem = f"C_{s}"
        fr = frame_dict(write(tmp, stem, bgr), gt, stem)
        feat = dsn.frame_features("C", fr, cfg)
        data.append({"roll": "C", "stem": stem, "frame": fr, "X": feat["X"],
                     "y": dsn.labels_for(feat, gt), "cost": feat["cost"],
                     "cx": feat["cx"], "cy": feat["cy"], "w": feat["w"], "h": feat["h"]})
    o = T.resolve_opts({"thr_folds": 0, "trees": 80, "neg_frac": 1.0, "min_leaf": 3})
    model = T.build_model(data, o, log=lambda m: None)
    bgr, _gt, cls = scene_corrections(77)
    p = write(tmp, "corr", bgr)

    def found(spots):
        return {k: sum(1 for x, y in ps
                       if any(np.hypot(s["cx"] - x, s["cy"] - y) < 3 for s in spots
                              if s.get("kind", "dot") == "dot"))
                for k, ps in cls.items()}
    b_spots, b_rej, _e, _l = dd.detect(str(p), cfg=cfg, collect_rejects=True)
    base = found(b_spots)
    b_tint = [r["reason"] for r in b_rej if any(np.hypot(r["cx"] - x, r["cy"] - y) < 3
                                                 for x, y in cls["tint"])]
    check("the cascade alone: keeps dust + pale, drops the tinted (listed: colour)",
          base == {"dust": 3, "tint": 0, "pale": 3} and b_tint == ["color"] * 3,
          f"{base}; tinted listed as {b_tint}")
    spots, rej, err, _ls = dd.detect(str(p), cfg=cfg, dot_model=model, collect_rejects=True)
    nn = found(spots)
    check("with the model: dust + tinted, the pale ones dropped",
          err is None and nn == {"dust": 3, "tint": 3, "pale": 0}, nn)
    dropped = [r for r in rej if r["reason"] == "nn"
               and any(np.hypot(r["cx"] - x, r["cy"] - y) < 3 for x, y in cls["pale"])]
    check("the pale ones are listed as rejected, reason nn (the cascade kept them)",
          len(dropped) == 3 and all("cascade kept" in r["detail"] for r in dropped),
          [r["detail"] for r in dropped])
    tinted = [r for r in rej if any(np.hypot(r["cx"] - x, r["cy"] - y) < 3
                                    for x, y in cls["tint"])]
    check("the tinted ones (now dots) are no longer listed as the cascade's rejects",
          not tinted, [r["reason"] for r in tinted])


def test_trainer_session(tmp):
    print("the trainer end to end through the shared runner")
    import run_calibration as rc
    import tuning
    from common.calibration import runner
    rolls = []
    for name, seeds in (("RA", (21, 22, 23)), ("RB", (31, 32, 33))):
        frames = []
        for s in seeds:
            bgr, gt = scene(s, thread=(s % 2 == 0))
            stem = f"{name}_{s}"
            frames.append(frame_dict(write(tmp, stem, bgr), gt, stem))
        rolls.append({"id": name, "dir": Path(tmp), "session": "gt_test", "frames": frames})
    calib = Path(tmp) / "calib"
    calib.mkdir()

    class Adapter(rc.RetouchAdapter):
        @property
        def calib_dir(self):
            return calib

        def discover_rolls_for(self, kind, roll_ids=None):
            return rolls

    config = {"kind": "dust_nn", "rolls": [], "comment": "test",
              "fit": {"method": "train", "cross_validate": True, "cv_final_fit": True,
                      "trees": 60, "thr_folds": 2, "neg_frac": 0.5,
                      "tolerances": {"w_fp": 3.0, "w_miss": 1.0}}}
    session = runner.run_trainer_session(Adapter(), config)
    check("a session was written", session is not None and (session / "results.json").is_file())
    if session is None:
        return
    res = json.loads((session / "results.json").read_text())
    check("one fold model per held-out roll", sorted(p.name for p in (session / "folds").iterdir())
          == ["RA", "RB"])
    check("the verdict is recorded", isinstance(res.get("verdict"), dict)
          and "adopt" in res["verdict"] and res["aggregate"]["scored"] == "held-out")
    check("every held-out frame scored", len(res["per_frame"]) == 6
          and all("score" in r and "base_score" in r for r in res["per_frame"]))
    fp = tuning.load(str(session / "fitted_preset.json"))
    check("fitted_preset.json names the session's model", fp.DOT_NN_MODEL == session.name,
          fp.DOT_NN_MODEL)
    m = dust_nn.DustModel.load(session)
    check("the final model loads from the session (arch gbm, trained on both rolls)",
          m.arch == "gbm" and m.meta.get("trained_on_rolls") == ["RA", "RB"])
    check("the report + index exist", (session / "report.md").is_file()
          and (calib / "INDEX_dust_nn.md").is_file())
    cfg_s = dd.DEFAULT_TUNING._replace(DOT_NN_MODEL=str(session))
    sp, _r, err, _l = dd.detect(str(rolls[0]["frames"][0]["image"]), cfg=cfg_s)
    check("a preset pointing at the session detects with its model",
          err is None and any("nn_p" in s for s in sp))
    head = rc._headline("dust_nn", res["aggregate"])
    check("the headline reads the aggregate", "picture" in head and "NN" in head, head)
    # adopt: the model + a preset the debug UI lists
    pdir, mroot = Path(tmp) / "presets", Path(tmp) / "models"
    pdir.mkdir()
    mdir, pfile = T.adopt(session, "dust_test", presets_dir=pdir, model_dir=mroot)
    ap = tuning.load(str(pfile))
    check("adopt: preset <name>.json naming model <name>, the session's other values",
          pfile == pdir / "dust_test.json" and ap.DOT_NN_MODEL == "dust_test"
          and ap._replace(DOT_NN_MODEL="") == fp._replace(DOT_NN_MODEL=""),
          ap.DOT_NN_MODEL)
    am = dust_nn.DustModel.load(mdir)
    check("adopt: the model copied (same trees + threshold, its session recorded)",
          am.meta.get("session") == session.name and am.threshold == m.threshold
          and all(np.array_equal(am.weights[k], m.weights[k]) for k in m.weights))
    try:
        T.adopt(session, "dust_test", presets_dir=pdir, model_dir=mroot)
        again = "overwrote"
    except FileExistsError:
        again = "refused"
    check("adopt refuses to overwrite a preset / model", again == "refused", again)


def test_registry():
    print("the fittable catalog")
    import calibration_registry as reg
    names = set(reg.fittable("dust"))
    check("DOT_NN_MIN_P is fittable, the model name is not",
          "DOT_NN_MIN_P" in names and "DOT_NN_MODEL" not in names)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="test_dust_nn_"))
    old_cache = dsn.CACHE_DIR
    dsn.CACHE_DIR = tmp / "nn_cache"           # never the real cache
    try:
        test_labels()
        test_registry()
        test_model_io(tmp)
        test_features_resolution(tmp)
        test_heal_cost(tmp)
        test_detect_with_model(tmp)
        test_stacked_corrections(tmp)
        test_trainer_session(tmp)
    finally:
        dsn.CACHE_DIR = old_cache
        shutil.rmtree(tmp, ignore_errors=True)
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {', '.join(FAILURES)}")
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
