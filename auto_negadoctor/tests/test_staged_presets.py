"""Staged presets (common/calibration/schema.py) — fixture-free.

A preset maps every pipeline stage (vignette -> film_base -> crop -> inversion) to
inline values or to a STAGE PRESET presets/stages/<stage>/<name>.json; a stage
calibrated by a session records the upstream stages it saw, and a preset that puts
it on other upstream values gets a warning. Also: the runner writes the fitted
stage (fitted_stage.json) with that provenance, and the calibration manager's
"Adopt as stage preset" / "New preset" flows. Everything runs in a TEMP presets
folder — the real presets are never touched.

Run: uv run python tests/test_staged_presets.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(TESTS_DIR)))   # repo root
sys.path.insert(0, os.path.dirname(TESTS_DIR))
sys.path.insert(0, TESTS_DIR)
import tuning  # noqa: E402
from common.calibration.schema import TuningSchema  # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(name)


def temp_schema(d):
    return TuningSchema(tuning.FIELDS, tuning.GROUPS, d, pipeline=tuning.PIPELINE)


def test_staged_load():
    print("staged preset = stage references, same values as inline:")
    base = tuning.load("default")
    with tempfile.TemporaryDirectory() as d:
        s = temp_schema(d)
        for st in s.PIPELINE:
            s.dump_stage(base, st, s.stage_path(st, "a"), {"stage": st})
        s.dump_composite({st: "a" for st in s.PIPELINE}, s.preset_path("p"))
        cfg, info = s.load_with_info("p")
        check("values identical to the inline preset", cfg == base)
        check("each stage reports its reference",
              all(info["stages"][st]["ref"] == "a" for st in s.PIPELINE))
        check("no warnings without recorded upstream", info["warnings"] == [])
        check("list_stage_presets", s.list_stage_presets("crop") == ["a"])
        check("describe", s.describe("p") == " · ".join(f"{st}: a" for st in s.PIPELINE),
              s.describe("p"))
        # mixed: one stage inline, the rest referenced
        mixed = {st: "a" for st in s.PIPELINE}
        mixed["crop"] = tuning.to_nested(base)["crop"]
        cfg2, info2 = s.resolve(mixed)
        check("a stage may stay inline next to references",
              cfg2 == base and info2["stages"]["crop"]["ref"] is None)
        # a stage file must only hold its own stage's constants
        bad = tuning.to_nested(base)["crop"]
        bad["content"]["BASE_MIN_LUMA"] = 0.04
        Path(s.stage_path("crop", "bad")).write_text(json.dumps(bad))
        try:
            s.read_stage("crop", "bad")
            check("a foreign constant in a stage file is rejected", False)
        except ValueError:
            check("a foreign constant in a stage file is rejected", True)
        try:
            s.dump_composite({"vignette": "a"}, os.path.join(d, "x.json"))
            check("a preset must give every stage", False)
        except ValueError:
            check("a preset must give every stage", True)


def test_upstream_warning():
    print("a stage calibrated on one upstream, used on another -> warning:")
    base = tuning.load("default")
    other_fb = base._replace(BASE_REL_DENSITY_TOL=0.3)
    with tempfile.TemporaryDirectory() as d:
        s = temp_schema(d)
        for st in s.PIPELINE:
            s.dump_stage(base, st, s.stage_path(st, "a"), {"stage": st})
        s.dump_stage(other_fb, "film_base", s.stage_path("film_base", "b"))
        # crop "c" calibrated on vignette a + film_base a
        s.dump_stage(base._replace(CROP_PAD_FRAC=0.01), "crop", s.stage_path("crop", "c"),
                     {"stage": "crop", "upstream": {
                         "vignette": {"name": "a", "digest": s.stage_digest(base, "vignette")},
                         "film_base": {"name": "a", "digest": s.stage_digest(base, "film_base")}}})
        ok = {"vignette": "a", "film_base": "a", "crop": "c", "inversion": "a"}
        check("same upstream: no warning", s.resolve(ok)[1]["warnings"] == [])
        moved = dict(ok, film_base="b")
        w = s.resolve(moved)[1]["warnings"]
        check("other film_base under it: one warning naming both",
              len(w) == 1 and "crop 'c'" in w[0] and "film_base 'a'" in w[0]
              and "'b'" in w[0], w)
        # digests are by VALUE: an identical film_base under another name is fine
        s.dump_stage(base, "film_base", s.stage_path("film_base", "a_copy"))
        check("same values under another name: no warning",
              s.resolve(dict(ok, film_base="a_copy"))[1]["warnings"] == [])
        check("only UPSTREAM stages are checked",
              s.upstream_of("crop") == ["vignette", "film_base"]
              and s.upstream_of("vignette") == [])


def test_real_presets_are_staged():
    print("the shipped presets resolve through stage files:")
    for p in ("default", "default_better_crop_and_inversion"):
        cfg, info = tuning.load_with_info(p)
        check(f"{p}: every stage is a reference",
              all(st["ref"] for st in info["stages"].values()),
              tuning.describe(p))
    import nn_spec
    for m in nn_spec.list_models():
        st = nn_spec.base_status(m)
        check(f"NN model {m}: parent still equals its frozen copy (value digest)",
              st["parent_state"] == "same", st)


def test_runner_writes_fitted_stage(tmp):
    """A film_base session (synthetic roll, in-process) writes fitted_stage.json:
    only the film_base constants + the upstream (vignette) it was calibrated on,
    and the report names the base preset."""
    print("runner: fitted_stage.json + base preset provenance:")
    import run_calibration as rc
    import test_film_base as tfb
    if True:   # tmp is kept by main() until the manager test has used the session
        paths = tfb._make_roll(tmp)
        tfb._with_override_session(tmp)
        roll = tfb._roll(tmp, paths)
        o_dir, o_disc = rc.CALIB_DIR, rc.discover_image_rolls
        rc.CALIB_DIR = Path(tmp) / "calibrations"
        rc.discover_image_rolls = lambda roll_ids=None: [roll]
        try:
            session = rc.run_session({"kind": "film_base", "rolls": ["SYNTH"],
                                      "fit": {"method": "none", "downsample": 1}})
            try:   # asking for another base than the process loaded must fail
                rc.run_session({"kind": "film_base", "rolls": ["SYNTH"],
                                "fit": {"method": "none", "downsample": 1,
                                        "base_preset": "default_calib_on_two"}})
                check("in-process base_preset mismatch is refused", False)
            except SystemExit:
                check("in-process base_preset mismatch is refused", True)
        finally:
            rc.CALIB_DIR, rc.discover_image_rolls = o_dir, o_disc
        st = json.loads((session / "fitted_stage.json").read_text())
        meta = st.pop("_meta")
        check("fitted_stage holds only the film_base stage",
              set(st) == set(tuning.GROUPS["film_base"]), list(st))
        check("provenance: base preset + the upstream vignette it saw",
              meta.get("base_preset") == rc.an.DEFAULT_PRESET
              and set(meta.get("upstream") or {}) == {"vignette"}
              and meta["upstream"]["vignette"]["digest"]
              == tuning.stage_digest(rc.an.DEFAULT_TUNING, "vignette"), meta)
        cfgj = json.loads((session / "config.json").read_text())
        check("config records base preset + its stages",
              cfgj.get("base_preset") and set(cfgj.get("base_stages") or {})
              == set(tuning.PIPELINE), cfgj.get("base_stages"))
        check("report names the base preset",
              "- base preset:" in (session / "report.md").read_text(encoding="utf-8"))
        return session


def test_manager_adopt_and_compose(session):
    """Manager (offscreen Qt, temp presets dir): adopt the session's stage, make a
    preset from it, then a 'New preset' that breaks the upstream gets a warning."""
    print("calibration manager: adopt stage + compose presets (temp presets dir):")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets
    from common.calibration import calib_ui
    import run_calibration as rc
    base = tuning.load("default")
    with tempfile.TemporaryDirectory() as d:
        s = temp_schema(d)
        for st in s.PIPELINE:
            s.dump_stage(base, st, s.stage_path(st, "default"), {"stage": st})
        s.dump_composite({st: "default" for st in s.PIPELINE}, s.preset_path("default"))

        class TmpAdapter(rc.NegaAdapter):
            schema = s

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        ui = calib_ui.CalibManagerUI(TmpAdapter(), rc.__file__, rc.CALIB_DIR / "configs")
        answers = iter(["fb_new", "default__fb_new"])
        o_get = QtWidgets.QInputDialog.getText
        o_q, o_i = QtWidgets.QMessageBox.question, QtWidgets.QMessageBox.information
        o_c = QtWidgets.QMessageBox.critical
        QtWidgets.QInputDialog.getText = staticmethod(lambda *a, **k: (next(answers), True))
        QtWidgets.QMessageBox.question = staticmethod(
            lambda *a, **k: QtWidgets.QMessageBox.Yes)
        shown, errors = [], []
        QtWidgets.QMessageBox.information = staticmethod(lambda *a, **k: shown.append(a[2]))
        # a modal error box would block an offscreen run forever: record it instead
        QtWidgets.QMessageBox.critical = staticmethod(lambda *a, **k: errors.append(a[2]))
        o_sel = ui._selected_session
        ui._selected_session = lambda: session
        try:
            ui._adopt_stage()
        finally:
            QtWidgets.QInputDialog.getText = o_get
            QtWidgets.QMessageBox.question, QtWidgets.QMessageBox.information = o_q, o_i
            QtWidgets.QMessageBox.critical = o_c
            ui._selected_session = o_sel
        check("adopt raised no error box", not errors, errors)
        check("stage file written under stages/film_base/",
              Path(s.stage_path("film_base", "fb_new")).is_file())
        cfg, info = s.load_with_info("default__fb_new")
        check("new preset = base with film_base swapped",
              info["stages"]["film_base"]["ref"] == "fb_new"
              and info["stages"]["crop"]["ref"] == "default", s.describe("default__fb_new"))
        check("its upstream (vignette) matches: no warning", info["warnings"] == [],
              info["warnings"])
        check("the manager's tables list both",
              ui.preset_tree.exists("preset|default__fb_new")
              and ui.stage_tree.exists("stage|film_base|fb_new"))
        # a preset putting fb_new on ANOTHER vignette must be flagged
        s.dump_stage(base._replace(VIG_TAIL_JUMP_MAX=2.0), "vignette",
                     s.stage_path("vignette", "other"))
        w = s.resolve({"vignette": "other", "film_base": "fb_new",
                       "crop": "default", "inversion": "default"})[1]["warnings"]
        check("fb_new on another vignette -> warning", len(w) == 1 and "fb_new" in w[0], w)
        ui.close()


def main():
    test_staged_load()
    test_upstream_warning()
    test_real_presets_are_staged()
    with tempfile.TemporaryDirectory() as tmp:
        session = test_runner_writes_fitted_stage(tmp)
        test_manager_adopt_and_compose(session)
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        sys.exit(1)
    print("ALL STAGED-PRESET TESTS PASSED")


if __name__ == "__main__":
    main()
