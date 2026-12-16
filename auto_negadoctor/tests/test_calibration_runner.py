"""Self-tests for the calibration runner (spec 05) — pure / fixture-light.

Covers the optimizers, the algorithm-independent metrics, the registry's
apply/restore (globals must be left untouched), and the session writer's schema.
The vignette exercises use an INLINE radial envelope + a fake evaluator, so they
need NO committed fixture and NO TIFFs.

Run: uv run python auto_negadoctor/tests/test_calibration_runner.py
Exit 0 = all pass.
"""

import json
import os
import sys
import tempfile
from pathlib import Path

TESTS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(TESTS_DIR.parent))
sys.path.insert(0, str(TESTS_DIR))

import auto_negadoctor as an          # noqa: E402
import run_quality_tests as rqt       # noqa: E402
import calibration_registry as reg    # noqa: E402
import run_calibration as rc          # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}"
          f"{('  ' + str(detail)) if detail and not cond else ''}")
    if not cond:
        FAILURES.append(name)


# ---------------------------------------------------------------------------

def test_optimizers_find_min():
    print("optimizers on a synthetic 1-D parabola (min at a=0.3):")
    spec = {"a": {"range": [0.0, 1.0], "grid_step": 0.05, "init": 0.0}}

    def f(x):
        return (x["a"] - 0.3) ** 2

    x, obj, n, tr = rc.optimize(f, spec, {"method": "none"})
    check("none returns init", abs(x["a"] - 0.0) < 1e-9 and n == 1)

    x, obj, n, tr = rc.optimize(f, spec, {"method": "grid"})
    check("grid lands on the grid min", abs(x["a"] - 0.3) <= 0.05 + 1e-9, x)

    x, obj, n, tr = rc.optimize(f, spec, {"method": "coordinate_descent",
                                      "epsilon": 1e-6, "max_iters": 40})
    check("coordinate_descent converges", abs(x["a"] - 0.3) < 0.01, x)

    x, obj, n, tr = rc.optimize(f, spec, {"method": "random_search",
                                      "n_trials": 4000, "seed": 1})
    check("random_search gets close", abs(x["a"] - 0.3) < 0.03, x)

    x, obj, n, tr = rc.optimize(f, spec, {"method": "cmaes", "max_iters": 40,
                                          "seed": 1, "verbose": False})
    check("cmaes converges", abs(x["a"] - 0.3) < 0.01, x)

    x, obj, n, tr = rc.optimize(f, spec, {"method": "spsa", "max_iters": 300,
                                          "seed": 1, "a": 0.3, "c": 0.1,
                                          "verbose": False})
    check("spsa converges", abs(x["a"] - 0.3) < 0.02, x)


def test_grid_plateau_middle():
    print("1-param grid on a PLATEAU objective (e.g. count of wrong rolls):")
    spec = {"a": {"range": [0.0, 1.0], "grid_step": 0.1, "init": 0.0}}
    x, obj, n, tr = rc.optimize(lambda p: 0.0 if 0.25 <= p["a"] <= 0.75 else 1.0,
                                spec, {"method": "grid", "verbose": False})
    check("optimal range recorded", tr.get("optimal_range") == {"a": [0.3, 0.7]},
          tr.get("optimal_range"))
    check("fit = MIDDLE of the plateau, not its lower edge", abs(x["a"] - 0.5) < 1e-9, x)
    check("every grid point recorded", len(tr.get("points") or []) == 11)
    # a plateau that runs into the search bound: its 'middle' would only be the
    # middle of the bounds, so the current value is kept when it's inside...
    edge = lambda p: 0.0 if p["a"] <= 0.6 else 1.0          # noqa: E731
    x, obj, n, tr = rc.optimize(edge, dict(spec, a=dict(spec["a"], init=0.2)),
                                {"method": "grid", "verbose": False})
    check("open-ended plateau holding the current value: kept",
          abs(x["a"] - 0.2) < 1e-9 and tr["optimal_range_open"] == {"a": [True, False]},
          (x, tr.get("optimal_range_open")))
    # ...and when the current value is WRONG it moves into the plateau
    x, obj, n, tr = rc.optimize(edge, dict(spec, a=dict(spec["a"], init=0.9)),
                                {"method": "grid", "verbose": False})
    check("current value wrong: moves to the plateau's middle", abs(x["a"] - 0.3) < 1e-9, x)
    x, obj, n, tr = rc.optimize(lambda p: (p["a"] - 0.3) ** 2, spec,
                                {"method": "grid", "verbose": False})
    check("a unique minimum is unchanged (run of one)",
          abs(x["a"] - 0.3) < 1e-9 and tr["optimal_range"] == {"a": [0.3, 0.3]}, x)


def test_coordinate_descent_two_params():
    print("coordinate descent on a 2-D bowl (min at (0.6, 0.2)):")
    spec = {"a": {"range": [0.0, 1.0], "init": 0.0},
            "b": {"range": [0.0, 1.0], "init": 1.0}}

    def f(x):
        return (x["a"] - 0.6) ** 2 + (x["b"] - 0.2) ** 2

    x, obj, n, tr = rc.optimize(f, spec, {"method": "coordinate_descent",
                                      "epsilon": 1e-7, "max_iters": 60})
    check("both params converge", abs(x["a"] - 0.6) < 0.01
          and abs(x["b"] - 0.2) < 0.01, x)


def test_convergence_trace():
    print("optimizers record a uniform convergence trace:")
    spec = {"a": {"range": [0.0, 1.0], "grid_step": 0.1, "init": 0.0}}

    def f(x):
        return (x["a"] - 0.3) ** 2

    _, _, n, tr = rc.optimize(f, spec, {"method": "none"})
    check("none trace: 1 trial + 1 improvement",
          tr["method"] == "none" and tr["trials"] == 1
          and len(tr["improvements"]) == 1, tr)

    _, _, n, tr = rc.optimize(f, spec, {"method": "coordinate_descent",
                                        "epsilon": 1e-6, "max_iters": 40})
    check("cd trace: per-cycle + improvements + trials match",
          tr["cycles"] and tr["improvements"] and tr["trials"] == n
          and "converged_early" in tr, tr.keys())
    check("cd trace: best-so-far is monotonically decreasing",
          all(tr["improvements"][i]["objective"] >= tr["improvements"][i + 1]["objective"]
              for i in range(len(tr["improvements"]) - 1)))

    _, _, n, tr = rc.optimize(f, spec, {"method": "grid"})
    check("grid trace: grid_total recorded", tr.get("grid_total") == 11, tr)

    _, _, n, tr = rc.optimize(f, spec, {"method": "random_search",
                                        "n_trials": 50, "seed": 3})
    check("random trace: n_trials + seed", tr.get("n_trials") == 50
          and tr.get("seed") == 3, tr)


def test_contributions():
    print("coordinate descent credits the dominant param:")
    spec = {"a": {"range": [0.0, 1.0], "init": 0.0},
            "b": {"range": [0.0, 1.0], "init": 0.0}}

    def f(x):                      # 'a' has 100x the leverage of 'b'
        return 10.0 * (x["a"] - 0.7) ** 2 + 0.1 * (x["b"] - 0.3) ** 2

    _, _, _, tr = rc.optimize(f, spec, {"method": "coordinate_descent",
                                        "epsilon": 1e-7, "max_iters": 40})
    contribs = tr.get("contributions")
    check("contributions present + sorted", bool(contribs)
          and contribs[0]["param"] == "a", contribs)
    check("dominant param owns most of the objective drop",
          contribs[0]["pct"] > 80.0, contribs)


def test_principal_components():
    print("principal components recover coupled directions:")
    # f = (a+b-1)^2 + 0.01*(a-b)^2 — min at a=b=0.5; the a+b direction is stiff,
    # the a-b direction is soft. PCA should rank them so.
    spec = {"a": {"range": [0.0, 1.0], "grid_step": 0.1},
            "b": {"range": [0.0, 1.0], "grid_step": 0.1}}

    def evaluate(x):
        return {"objective": (x["a"] + x["b"] - 1.0) ** 2
                + 0.01 * (x["a"] - x["b"]) ** 2}

    pca = rc.principal_components(evaluate, spec, {"a": 0.5, "b": 0.5})
    comps = pca["components"]
    check("two components returned", len(comps) == 2, len(comps))
    pc1 = {ld["param"]: ld["weight"] for ld in comps[0]["top_loadings"]}
    pc2 = {ld["param"]: ld["weight"] for ld in comps[1]["top_loadings"]}
    check("PC1 (stiff) couples a,b with the SAME sign",
          pc1.get("a", 0) * pc1.get("b", 0) > 0, pc1)
    check("PC2 (soft) couples a,b with OPPOSITE sign",
          pc2.get("a", 0) * pc2.get("b", 0) < 0, pc2)
    check("PC1 eigenvalue >> PC2 eigenvalue",
          abs(comps[0]["eigenvalue"]) > 5 * abs(comps[1]["eigenvalue"]),
          (comps[0]["eigenvalue"], comps[1]["eigenvalue"]))

    # Per-param sensitivity (the freeze signal): at the minimum the gradient is
    # ~0 in both axes; the symmetric f makes a and b equally curved, so their
    # one-step Δobjective is positive and equal.
    sens = {s["param"]: s for s in pca["sensitivity"]}
    check("sensitivity reports both params", set(sens) == {"a", "b"}, set(sens))
    check("gradient ~0 at the minimum",
          abs(sens["a"]["gradient"]) < 1e-9 and abs(sens["b"]["gradient"]) < 1e-9,
          (sens["a"]["gradient"], sens["b"]["gradient"]))
    check("symmetric params have equal, positive max Δobj",
          sens["a"]["max_step_delta"] > 0
          and abs(sens["a"]["max_step_delta"]
                  - sens["b"]["max_step_delta"]) < 1e-12,
          (sens["a"]["max_step_delta"], sens["b"]["max_step_delta"]))


def test_crop_overtrim_metric():
    print("crop over-trim metric:")
    # delegate to the shared self-test in run_quality_tests
    try:
        rqt.selftest_crop_overtrim()
        check("run_quality_tests crop-overtrim self-test", True)
    except AssertionError as e:
        check("run_quality_tests crop-overtrim self-test", False, e)


def test_registry_apply_restore():
    print("registry apply/restore leaves globals untouched:")
    before = an.VIG_MIN_STRENGTH
    snap = reg.snapshot(["VIG_MIN_STRENGTH"])
    reg.apply({"VIG_MIN_STRENGTH": before + 0.01234})
    changed = an.VIG_MIN_STRENGTH
    reg.restore(snap)
    after = an.VIG_MIN_STRENGTH
    check("apply changed the global", abs(changed - (before + 0.01234)) < 1e-9)
    check("restore put it back", abs(after - before) < 1e-12)


def test_registry_int():
    # (negadoctor has no tuple-valued constant left since the analytical
    # inversion's wb priors went, 2026-12-05; the generic NAME[i] path stays in
    # common/calibration/registry.py)
    print("registry handles integer constants:")
    snap = reg.snapshot(["VIG_BINS"])
    orig_bins = an.VIG_BINS
    try:
        reg.apply({"VIG_BINS": 33.7})
        check("int constant coerced to int", an.VIG_BINS == 34
              and isinstance(an.VIG_BINS, int), an.VIG_BINS)
    finally:
        reg.restore(snap)
    check("restore put the int back", an.VIG_BINS == orig_bins)


def test_build_spec_rejects_unknown():
    print("build_spec rejects a non-fittable param:")
    try:
        rc.build_spec("vignette", {"NOT_A_PARAM": {}})
        check("raised", False, "no error")
    except ValueError:
        check("raised", True)
    # and accepts a real one, seeding init from the live value
    spec = rc.build_spec("vignette", {"VIG_MIN_STRENGTH": {}})
    check("init seeded from source", abs(spec["VIG_MIN_STRENGTH"]["init"]
                                         - an.VIG_MIN_STRENGTH) < 1e-12)
    # "all" expands to the whole catalog for the kind
    all_spec = rc.build_spec("vignette", "all")
    check("'all' expands to the full vignette catalog",
          len(all_spec) == len(reg.fittable("vignette")) and len(all_spec) > 10,
          len(all_spec))
    check("'all' includes the holder-mask + profile-fit levers",
          "BORDER_MAX_FRAC" in all_spec and "VIG_TAIL_JUMP_MAX" in all_spec)


# A real centre-brightest radial vignette envelope (roll 2512-2601-1, captured
# from estimate_vignette) — INLINE so these tests need NO committed fixture and
# NO TIFFs. fit_vignette_profile turns it into a valid (strength 0.525) fit.
GOOD_R = [0.0156, 0.0469, 0.0781, 0.1094, 0.1406, 0.1719, 0.2031, 0.2344, 0.2656,
          0.2969, 0.3281, 0.3594, 0.3906, 0.4219, 0.4531, 0.4844, 0.5156, 0.5469,
          0.5781, 0.6094, 0.6406, 0.6719, 0.7031, 0.7344, 0.7656, 0.7969, 0.8281,
          0.8594, 0.8906, 0.9219, 0.9531]
GOOD_E = [88.5672, 87.9861, 87.4434, 87.1555, 86.5714, 86.2633, 85.9865, 85.5534,
          84.889, 84.3157, 83.4269, 82.6782, 82.0233, 81.2566, 80.3823, 79.6461,
          78.7677, 78.2133, 77.4353, 76.4695, 75.6695, 74.5866, 73.1663, 71.6903,
          70.7212, 83.373, 83.3272, 79.5558, 80.1409, 106.6574, 108.9449]
GOOD_ENV = {"r": GOOD_R, "e": GOOD_E, "used": 37, "reason": None}
FLAT_ENV = {"r": [(k + 0.5) / 12 for k in range(12)], "e": [100.0] * 12,
            "used": 10, "reason": None}


def test_vignette_objective_penalizes_rejection():
    print("vignette objective: a rejected roll dominates:")
    snap = reg.snapshot(list(reg.fittable("vignette")))
    try:
        res = rc._vignette_result([rc._envelope_record("REF", GOOD_ENV),
                                   rc._envelope_record("FLAT", FLAT_ENV)])
        good_only = rc._vignette_result([rc._envelope_record("REF", GOOD_ENV)])
    finally:
        reg.restore(snap)
    check("objective >= BIG_PENALTY (a roll rejected)",
          res["objective"] >= rc.BIG_PENALTY, res["objective"])
    check("aggregate counts the rejected (flat) roll",
          res["aggregate"]["rejected_rolls"] == 1, res["aggregate"])
    check("good roll alone is not rejected",
          good_only["aggregate"]["rejected_rolls"] == 0, good_only["aggregate"])


def test_vignette_flat_scanner_not_rejected():
    """A film scanner's flat envelope fits as negligible, and production then
    applies NO correction (an.vignette_fallback) — the right answer, so the
    calibration must not count it as rejected (it made retrain chain 16Dec2026
    re-fit the estimator to force a vignette onto 2208-1). A camera roll's
    negligible fit, and a scanner roll whose fit FAILED, stay rejected."""
    print("vignette objective: a flat film-scanner roll is not a rejection:")
    snap = reg.snapshot(list(reg.fittable("vignette")))
    try:
        flat_cam = rc._envelope_record("CAM", FLAT_ENV, camera=True)
        flat_scan = rc._envelope_record("SCAN", FLAT_ENV, camera=False)
        failed_scan = rc._envelope_record(
            "SCAN2", {"r": None, "e": None, "used": 1, "reason": "too few frames"},
            camera=False)
        res = rc._vignette_result([rc._envelope_record("REF", GOOD_ENV), flat_scan])
    finally:
        reg.restore(snap)
    check("the flat envelope fits as negligible",
          flat_scan["reason"] == "vignette negligible", flat_scan)
    check("a camera roll's negligible fit stays rejected", flat_cam["rejected"],
          flat_cam)
    check("a scanner roll's negligible fit is not rejected",
          not flat_scan["rejected"], flat_scan)
    check("a scanner roll whose fit failed stays rejected", failed_scan["rejected"],
          failed_scan)
    check("no rejected roll in the aggregate",
          res["aggregate"]["rejected_rolls"] == 0, res["aggregate"])
    check("the negligible fit's residual still counts",
          flat_scan["residual"] is not None
          and res["aggregate"]["max_residual"] >= flat_scan["residual"],
          res["aggregate"])


def test_session_end_to_end_vignette():
    print("end-to-end vignette session (method none; fake evaluator, no TIFFs):")
    before = reg.snapshot(list(reg.fittable("vignette")))

    def fake_disc(roll_ids=None):
        return [{"id": "SYNTH", "images": ["x.tif"], "exif": {}, "fixtures": []}]

    def fake_factory(rolls, tol, fit_params=()):
        def evaluate(overrides):
            reg.apply(overrides)
            return rc._vignette_result([rc._envelope_record("SYNTH", GOOD_ENV)])
        return evaluate, {"SYNTH": 0.0}

    with tempfile.TemporaryDirectory() as tmp:
        o_dir = rc.CALIB_DIR
        o_disc = rc.discover_image_rolls
        o_fac = rc.EVALUATORS["vignette"]
        rc.CALIB_DIR = Path(tmp) / "calibrations"
        rc.discover_image_rolls = fake_disc
        rc.EVALUATORS["vignette"] = fake_factory
        try:
            config = {"kind": "vignette", "rolls": ["SYNTH"],
                      "fit": {"method": "coordinate_descent",
                              "epsilon": 0.001, "max_iters": 3,
                              "params": {"VIG_MIN_STRENGTH": {},
                                         "VIG_TAIL_CUT_REL": {}}}}
            session = rc.run_session(config)
        finally:
            rc.CALIB_DIR = o_dir
            rc.discover_image_rolls = o_disc
            rc.EVALUATORS["vignette"] = o_fac
        check("session folder created", session is not None and session.is_dir())
        if not session:
            return
        for fn in ("config.json", "results.json", "report.md",
                   "fitted_params.json"):
            check(f"wrote {fn}", (session / fn).is_file())
        results = json.loads((session / "results.json").read_text())
        for key in ("wall_seconds", "trial_count", "objective_initial",
                    "objective_final", "trace", "fitted", "aggregate", "per_roll",
                    "per_frame"):
            check(f"results has {key}", key in results)
        check("trace records the method + improvement curve",
              results["trace"].get("method") == "coordinate_descent"
              and results["trace"].get("improvements"), results["trace"])
        check("wall time recorded", isinstance(results["wall_seconds"], (int, float)))
        check("objective finite (roll not rejected)",
              results["objective_final"] < rc.BIG_PENALTY,
              results["objective_final"])
        report = (session / "report.md").read_text()
        check("report lists the method's params (epsilon/max_iters)",
              "method params:" in report and "epsilon=" in report
              and "max_iters=" in report, report[:400])
        idx = session.parent / "INDEX_vignette.md"
        idx_txt = idx.read_text()
        check("INDEX_vignette.md created + has a row",
              idx.is_file() and "report.md" in idx_txt)
        check("INDEX row carries method params, not just the name",
              "coordinate_descent(" in idx_txt and "epsilon=" in idx_txt,
              idx_txt)
    after = reg.snapshot(list(reg.fittable("vignette")))
    check("globals restored after the session", before == after,
          (before, after))


def test_trainer_session():
    """A TRAINER kind through the shared runner, with a fake trainer kind
    `fake_nn` (no torch, no TIFFs): the staged artifact lands in the session, the
    report embeds the trainer's body, the INDEX row is written, cross-validation is
    routed to the trainer with the flag set — and a FAILING trainer leaves no
    session behind. Also: sessions are matched by EXACT kind tag."""
    print("trainer kind session (fake trainer, no torch / TIFFs):")
    from common.calibration import runner
    seen = {}

    def fake_disc(roll_ids=None):
        return [{"id": "SYNTH", "images": ["x.tif"], "exif": {}, "fixtures": []}]

    def fake_trainer(rolls, config, session_dir, log):
        seen["cv"] = bool(config["fit"].get("cross_validate"))
        if config["fit"].get("fail"):
            raise RuntimeError("boom")
        (Path(session_dir) / "model").mkdir()
        (Path(session_dir) / "model" / "model.json").write_text("{}")
        per_frame = [{"roll": "SYNTH", "stem": "A", "total": 0.04,
                      "base_total": 0.05, "delta": -0.01}]
        agg = {"median_total": 0.04, "median_base_total": 0.05, "scored": "x",
               "frames_improved": 1, "n_frames": 1, "frames_over_clip_budget": 0}
        return {"objective_initial": 0.05, "objective_final": 0.04,
                "aggregate": agg, "per_roll": runner.per_roll_summary(per_frame,
                                                                     "total"),
                "per_frame": per_frame, "trace": {"method": "nn_train"},
                "trial_count": 1, "prep_seconds": 0.0,
                "prep_seconds_by_roll": {"SYNTH": 0.0},
                "report_md": "## FAKE TRAINER BODY", "method_desc": "train(fake)"}

    with tempfile.TemporaryDirectory() as tmp:
        o_dir, o_disc = rc.CALIB_DIR, rc.discover_image_rolls
        o_tr = dict(rc.NegaAdapter.trainers)
        o_wk, o_hl = rc._worst_key, rc._headline
        rc.CALIB_DIR = Path(tmp) / "calibrations"
        rc.discover_image_rolls = fake_disc
        rc.NegaAdapter.trainers["fake_nn"] = fake_trainer
        # the fake kind reports like the direct NN inversion trainer
        rc.METRIC_NAME["fake_nn"] = rc.METRIC_NAME["inversion_nn_direct"]
        rc._worst_key = lambda k: o_wk("inversion_nn_direct" if k == "fake_nn" else k)
        rc._headline = lambda k, agg: o_hl(
            "inversion_nn_direct" if k == "fake_nn" else k, agg)
        try:
            cfg = {"kind": "fake_nn", "rolls": [], "fit": {"method": "train"}}
            session = rc.run_session(cfg)
            cv_session = rc.run_cross_validation(
                {"kind": "fake_nn", "rolls": [], "fit": {"method": "train"}})
            cv_flag = seen.get("cv")
            failed = None
            try:
                rc.run_session({"kind": "fake_nn", "rolls": [],
                                "fit": {"method": "train", "fail": True}})
            except RuntimeError as e:
                failed = str(e)
            sessions = sorted(p.name for p in rc.CALIB_DIR.iterdir() if p.is_dir())
        finally:
            rc.CALIB_DIR, rc.discover_image_rolls = o_dir, o_disc
            rc.NegaAdapter.trainers.clear()
            rc.NegaAdapter.trainers.update(o_tr)
            rc.METRIC_NAME.pop("fake_nn", None)
            rc._worst_key, rc._headline = o_wk, o_hl
        check("trainer session folder created", session is not None and session.is_dir())
        if not session:
            return
        check("staged artifact moved into the session",
              (session / "model" / "model.json").is_file())
        for fn in ("config.json", "results.json", "report.md"):
            check(f"wrote {fn}", (session / fn).is_file())
        report = (session / "report.md").read_text(encoding="utf-8")
        check("report embeds the trainer's body + the shared tail",
              "FAKE TRAINER BODY" in report and "## Per-roll" in report)
        idx = (session.parent / "INDEX_fake_nn.md").read_text(encoding="utf-8")
        check("INDEX_fake_nn.md row uses the trainer's method_desc",
              "train(fake)" in idx)
        check("cross-validation routed to the trainer with the flag set",
              cv_session is not None and cv_flag is True)
        check("a failing trainer raises and leaves NO session behind",
              failed == "boom" and len(sessions) == 2, sessions)
    check("session_tag compares the whole kind tag",
          runner.session_tag("2026-06-28_024823_inversion_cv_01") == "inversion_cv"
          and runner.session_tag("2026-11-29_101010_inversion_nn_03") == "inversion_nn"
          and runner.session_tag("2026-11-29_101010_inversion_12") == "inversion"
          and runner.session_tag("README.md") is None)


def test_manager_docs_complete():
    """Every method / knob / tolerance the calibration manager offers has help
    text (shown next to the method box + as tooltips), and each trainer's Guide
    page loads — so a new knob can't ship undocumented."""
    print("\n[manager help text]")
    import crop_nn
    import film_base_nn
    import nn_direct
    from common.calibration import calib_ui
    for kind, mod in (("crop_nn", crop_nn), ("film_base_nn", film_base_nn),
                      ("inversion_nn_direct", nn_direct)):
        d = rc.ADAPTER.docs.get(kind) or {}
        check(f"{kind}: every method described",
              set(d.get("methods", {})) == set(mod.METHOD_KEYS),
              set(mod.METHOD_KEYS) ^ set(d.get("methods", {})))
        knobs = {k for keys in mod.METHOD_KEYS.values() for k in keys}
        check(f"{kind}: every method parameter documented",
              knobs <= set(d.get("knobs", {})), knobs - set(d.get("knobs", {})))
        tols = {t for t, _ in mod.tolerance_fields()}
        check(f"{kind}: every tolerance documented",
              tols <= set(d.get("tolerances", {})), tols - set(d.get("tolerances", {})))
        check(f"{kind}: both CV toggles documented",
              {"cross_validate", "cv_final_fit"} <= set(d.get("toggles", {})))
        check(f"{kind}: Guide page loads", "\n## " in (d.get("guide") or ""))
    check("the retired kinds are listed with why",
          {"film_base", "crop", "inversion", "inversion_nn"}
          <= set(rc.NegaAdapter.retired_kinds)
          and not set(rc.NegaAdapter.retired_kinds) & set(rc.ADAPTER.kinds()))
    gen = {k for ps in calib_ui.METHOD_PARAMS.values() for k, _t, _d in ps}
    check("generic: every optimizer method described",
          set(calib_ui.METHODS) <= set(calib_ui.METHOD_DOCS))
    check("generic: every optimizer knob documented",
          gen <= set(calib_ui.KNOB_DOCS), gen - set(calib_ui.KNOB_DOCS))


def test_to_tuning_builds_cfg():
    """reg.to_tuning builds an immutable Tuning from overrides: scalar, int
    coercion, and {} == DEFAULT_TUNING — the thread-safe replacement for the
    global-mutating apply()."""
    print("registry.to_tuning builds a per-trial cfg:")
    base = an.DEFAULT_TUNING
    check("to_tuning({}) == DEFAULT_TUNING", reg.to_tuning({}) == base)
    cfg = reg.to_tuning({"VIG_MIN_STRENGTH": 0.05, "VIG_BINS": 40.4})
    check("scalar override applied", cfg.VIG_MIN_STRENGTH == 0.05)
    check("int constant coerced to int", cfg.VIG_BINS == 40
          and isinstance(cfg.VIG_BINS, int), cfg.VIG_BINS)
    check("DEFAULT_TUNING is immutable / untouched",
          an.DEFAULT_TUNING.VIG_MIN_STRENGTH == base.VIG_MIN_STRENGTH)


def test_tuning_presets():
    """The externalized tuning system: the bundled default preset reproduces
    DEFAULT_TUNING exactly (value AND type), the schema validates keys, and a
    fitted Tuning round-trips through dump/load — so 'adopt fitted values' is a
    file drop, not a source edit."""
    import os
    import tempfile
    import tuning
    print("tuning presets (external JSON + Python schema):")
    # bundled default == the live DEFAULT_TUNING, exactly
    dflt = tuning.load("default")
    mism = [n for n in tuning.FIELDS
            if getattr(dflt, n) != getattr(an.DEFAULT_TUNING, n)
            or type(getattr(dflt, n)) is not type(getattr(an.DEFAULT_TUNING, n))]
    check("default preset == DEFAULT_TUNING (value+type)", not mism, mism[:5])
    check("Tuning fields == registry _TUNABLE_NAMES",
          tuple(tuning.FIELDS) == an._TUNABLE_NAMES)
    check("an._tuning is the top-level tuning module", an._tuning is tuning)
    # schema validation: missing and unknown keys both rejected
    for bad, label in [({}, "missing"),
                       ({**tuning.to_mapping(dflt), "BOGUS": 1}, "unknown")]:
        try:
            tuning.from_mapping(bad)
            check(f"rejects {label} key", False)
        except ValueError:
            check(f"rejects {label} key", True)
    # a fitted cfg (int + scalar overrides) round-trips via dump/load
    cfg = reg.to_tuning({"VIG_MIN_STRENGTH": 0.03, "VIG_BINS": 14.0})
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "fp.json")
        tuning.dump(cfg, p)
        back = tuning.load(p)
    check("fitted preset dump/load is identity", back == cfg)
    check("int field stayed int through JSON", isinstance(back.VIG_BINS, int))
    # nested layout: dump writes the GROUPS tree; GROUPS partitions FIELDS
    nested = tuning.to_nested(dflt)
    leaves = [n for kind in nested.values() for sub in kind.values() for n in sub]
    check("to_nested partitions FIELDS exactly", sorted(leaves) == sorted(tuning.FIELDS))
    # (+ the INDEPENDENT orientation stage last, 2026-12-10)
    pipeline = ["vignette", "film_base", "crop", "inversion", "orientation"]
    check("top level is the calibration stages, in pipeline order",
          list(nested) == pipeline, list(nested))
    check("every top-level group is a calibration kind or a trainer's stage",
          set(nested) <= set(rc.ADAPTER.kinds())
          | set(rc.ADAPTER.trainer_stage.values()), sorted(rc.ADAPTER.kinds()))
    keys = list(json.load(open(tuning.preset_path("default"))))
    check("dump writes nested (stages at top level, in order; an independent "
          "stage may be left out)",
          keys == [s for s in pipeline if s in keys]
          and all(tuning._schema.may_omit(s) for s in pipeline if s not in keys), keys)
    # an OLD flat preset still loads (back-compat)
    with tempfile.TemporaryDirectory() as d:
        fp = os.path.join(d, "flat.json")
        json.dump(tuning.to_mapping(dflt), open(fp, "w"))
        check("flat preset still loads", tuning.load(fp) == dflt)
    # an OLD nested preset (film_base under inversion, predating the defaulted
    # fields, still carrying the RETIRED analytical film-base / crop / inversion
    # constants and BORDER_MAX_FRAC in the crop group) still loads — the NN
    # models' frozen base copies and recorded sessions are so
    old = tuning.to_nested(dflt)
    fb = old.pop("film_base")
    old["inversion"]["film_base"] = {n: v for sub in fb.values() for n, v in sub.items()}
    old["inversion"]["film_base"].update(BASE_MIN_LUMA=0.05, BASE_REL_DENSITY_TOL=0.1)
    old["inversion"]["print"] = {"PRINT_GAMMA": 5.0, "PRINT_HI_CEIL": 0.97,
                                 "WB_HIGH_PRIOR": [1.5, 1.2, 1.0]}
    old["vignette"]["profile"].pop("VIG_TAIL_JUMP_MAX")
    old["crop"]["rebate"] = {"CROP_REBATE_MAX_FRAC": 0.04,
                             "BORDER_MAX_FRAC": old["vignette"]["holder_mask"].pop(
                                 "BORDER_MAX_FRAC")}
    check("the retired names are known to the schema",
          {"BASE_MIN_LUMA", "BASE_REL_DENSITY_TOL", "CROP_REBATE_MAX_FRAC",
           "PRINT_GAMMA", "PRINT_HI_CEIL", "WB_HIGH_PRIOR"} <= set(tuning.RETIRED))
    with tempfile.TemporaryDirectory() as d:
        fp = os.path.join(d, "old_nested.json")
        json.dump(old, open(fp, "w"))
        back = tuning.load(fp)
        check("old nested preset loads; retired fields dropped, added fields "
              "take their defaults", back == dflt._replace(VIG_TAIL_JUMP_MAX=1.5))
        no_border = tuning.to_mapping(dflt)
        no_border.pop("BORDER_MAX_FRAC")
        check("BORDER_MAX_FRAC defaults to 0.08 when a preset lacks it",
              tuning.from_mapping(no_border).BORDER_MAX_FRAC == 0.08)
    try:
        missing = dict(tuning.to_mapping(dflt))
        missing.pop("VIG_BINS")
        tuning.from_mapping(missing)
        check("a missing field WITHOUT a default still fails", False)
    except ValueError:
        check("a missing field WITHOUT a default still fails", True)


def test_random_search_parallel_equivalence():
    """Parallel random_search (workers>1) must give a BIT-IDENTICAL result to the
    serial run — same best, same point, same convergence curve — because points
    are sampled up front (seeded) and recorded in order. Enabled by the cfg
    refactor (trials no longer share mutated globals)."""
    print("parallel random_search == serial (deterministic):")
    spec = {"a": {"range": [0.0, 1.0], "grid_step": 0.1, "init": 0.5},
            "b": {"range": [0.0, 1.0], "grid_step": 0.1, "init": 0.5}}

    def f(x):
        return (x["a"] - 0.3) ** 2 + (x["b"] - 0.7) ** 2

    base = {"method": "random_search", "n_trials": 60, "seed": 7, "verbose": False}
    bx1, bo1, n1, tr1 = rc.optimize(f, spec, dict(base, workers=1))
    bx4, bo4, n4, tr4 = rc.optimize(f, spec, dict(base, workers=4))
    check("same best objective", bo1 == bo4, (bo1, bo4))
    check("same best point", bx1 == bx4, (bx1, bx4))
    check("same convergence curve",
          tr1["improvements"] == tr4["improvements"])
    check("trial count == n_trials", n1 == 60 and n4 == 60, (n1, n4))
    check("trace records the worker count", tr4.get("workers") == 4,
          tr4.get("workers"))


def test_cmaes_parallel_equivalence():
    """Parallel cmaes (workers>1) must give a BIT-IDENTICAL result to the serial run:
    each generation's candidates are independent, evaluated in any order but recorded
    (and told back to the optimizer) in fixed index order, so the seeded run is
    deterministic regardless of which worker finishes first."""
    print("parallel cmaes == serial (deterministic):")
    spec = {"a": {"range": [0.0, 1.0], "grid_step": 0.1, "init": 0.5},
            "b": {"range": [0.0, 1.0], "grid_step": 0.1, "init": 0.5}}

    def f(x):
        return (x["a"] - 0.3) ** 2 + (x["b"] - 0.7) ** 2

    base = {"method": "cmaes", "max_iters": 30, "seed": 7, "verbose": False}
    bx1, bo1, n1, tr1 = rc.optimize(f, spec, dict(base, workers=1))
    bx4, bo4, n4, tr4 = rc.optimize(f, spec, dict(base, workers=4))
    check("same best objective", bo1 == bo4, (bo1, bo4))
    check("same best point", bx1 == bx4, (bx1, bx4))
    check("same convergence curve",
          tr1["improvements"] == tr4["improvements"])
    check("cmaes converged near (0.3, 0.7)",
          abs(bx1["a"] - 0.3) < 0.02 and abs(bx1["b"] - 0.7) < 0.02, bx1)
    check("trace records the worker count", tr4.get("workers") == 4,
          tr4.get("workers"))


def test_spsa_parallel_equivalence():
    """Parallel spsa (workers>=2) must give a BIT-IDENTICAL result to the serial run:
    each iteration's plus/minus pair is independent, evaluated in any order but
    recorded in fixed (plus, minus) order, so the seeded run is deterministic."""
    print("parallel spsa == serial (deterministic):")
    spec = {"a": {"range": [0.0, 1.0], "grid_step": 0.1, "init": 0.5},
            "b": {"range": [0.0, 1.0], "grid_step": 0.1, "init": 0.5}}

    def f(x):
        return (x["a"] - 0.3) ** 2 + (x["b"] - 0.7) ** 2

    base = {"method": "spsa", "max_iters": 200, "seed": 7, "a": 0.3, "c": 0.1,
            "verbose": False}
    bx1, bo1, n1, tr1 = rc.optimize(f, spec, dict(base, workers=1))
    bx2, bo2, n2, tr2 = rc.optimize(f, spec, dict(base, workers=4))
    check("same best objective", bo1 == bo2, (bo1, bo2))
    check("same best point", bx1 == bx2, (bx1, bx2))
    check("same convergence curve",
          tr1["improvements"] == tr2["improvements"])
    check("spsa converged near (0.3, 0.7)",
          abs(bx1["a"] - 0.3) < 0.03 and abs(bx1["b"] - 0.7) < 0.03, bx1)
    check("trace records the worker count", tr2.get("workers") == 4,
          tr2.get("workers"))


def main():
    test_optimizers_find_min()
    test_grid_plateau_middle()
    test_coordinate_descent_two_params()
    test_convergence_trace()
    test_contributions()
    test_principal_components()
    test_crop_overtrim_metric()
    test_to_tuning_builds_cfg()
    test_tuning_presets()
    test_random_search_parallel_equivalence()
    test_cmaes_parallel_equivalence()
    test_spsa_parallel_equivalence()
    test_registry_apply_restore()
    test_registry_int()
    test_build_spec_rejects_unknown()
    test_vignette_objective_penalizes_rejection()
    test_vignette_flat_scanner_not_rejected()
    test_session_end_to_end_vignette()
    test_trainer_session()
    test_manager_docs_complete()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        sys.exit(1)
    print("ALL CALIBRATION-RUNNER TESTS PASSED")


if __name__ == "__main__":
    main()
