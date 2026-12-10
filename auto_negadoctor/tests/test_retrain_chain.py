"""retrain_chain (the `retrain_chain` PIPELINE calibration kind) +
common/calibration/adopt.py + the manager's pipeline / dropdown support —
fixture-free, no training.

The chain's sessions are SIMULATED (a fake step runner writes the session folder
a real run would: config.json, results.json with a verdict, fitted_stage.json with
the upstream it saw + a model folder) into a temp presets / calibrations tree, so
this checks the chain's own logic in seconds:
  - all steps win (vignette check passes): stage presets + model folders adopted,
    one preset per step on top of the previous, final chain_<tag> without upstream
    warnings, activate rewrites active.txt keeping its comments
  - a failed step KEEPS the base preset's stage when its upstream is unchanged…
  - …and STOPS the chain when an earlier step changed its upstream (vignette
    re-fit -> the old NN film base no longer fits) — darktable left alone
  - the MODEL a kept stage names is checked too (its recorded upstream_digests):
    a B&W mono crop model trained on an older vignette / film base stops the
    chain even though the crop stage itself looks fine
  - a kept LAST step: the final preset is a copy under chain_<tag>
  - the INDEPENDENT orientation step (tuning.INDEPENDENT): most checks run the
    core steps only (CORE); a chain stopping after the inversion still ends in
    chain_<tag> (only independent stages follow), and a losing orientation step
    keeps the base's model — or "not set" when the base has none
  - an error mid-way keeps the record of the steps already adopted
  - tag collisions get a b/c suffix; existing names are never overwritten
  - a config drives it (run_config): its step configs, plan = nothing run, and
    the chain's own session folder + INDEX row
  - the calibration manager: the chain is a config kind in a group of its own,
    its parameters are dropdowns, a config round-trips, it runs from the queue
    (method plan, the real runner); every kind's base preset is the dropdown
    (a trainer's too — no free-text base_preset knob)
Run: uv run python tests/test_retrain_chain.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR.parent.parent))   # repo root
sys.path.insert(0, str(TESTS_DIR.parent))
sys.path.insert(0, str(TESTS_DIR))

import tuning  # noqa: E402
from common.calibration import adopt  # noqa: E402
from common.calibration.schema import TuningSchema  # noqa: E402
import retrain_chain as rc  # noqa: E402

FAILURES = []
MODEL_FIELD = {"film_base": "FILM_BASE_NN_MODEL", "crop": "CROP_NN_MODEL",
               "crop_bw": "CROP_NN_MODEL_BW", "inversion": "INVERSION_NN_MODEL",
               "orientation": "ORIENTATION_NN_MODEL"}
# the steps that learn from the ones before them (vignette -> inversion); most
# tests run these: a chain stopping after the inversion still ends in
# chain_<tag> (the orientation stage after it is INDEPENDENT) — the orientation
# step has test_orientation_step
CORE = [st for st in rc.STEPS if st.stage not in tuning.INDEPENDENT]
# the B&W crop step runs only with B&W crop ground truth: none by default here
rc.bw_crop_gt_rolls = lambda rolls_dir=None: []
# model.json of the models the presets name, by name: none records an upstream
# unless a test puts one here (then the stage check alone decides, as before the
# per-model check) — never the real presets/ models
FAKE_MODEL_META = {}
rc._model_meta = lambda field, ref: FAKE_MODEL_META.get(ref, {})


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(name)


def make_schema(tmp):
    d = Path(tmp) / "presets"
    s = TuningSchema(tuning.FIELDS, tuning.GROUPS, str(d), pipeline=tuning.PIPELINE,
                     independent=tuning.INDEPENDENT)
    base = tuning.load("default")
    for st in s.PIPELINE:
        s.dump_stage(base, st, s.stage_path(st, "default"), {"stage": st})
    # like the shipped presets: the orientation stage left out ("not set")
    s.dump_composite({st: "default" for st in s.PIPELINE if not s.may_omit(st)},
                     s.preset_path("default"))
    return s


class FakeRunner:
    """Writes the session folder a real run would. `outcomes`: {"vignette_check":
    rejected rolls, "vignette_fit": rejected rolls, "film_base" / "crop" /
    "inversion": adopt?}; a key "error_<step>" raises ChainError there."""

    seq = 0          # session numbering shared by every runner (one calib dir)

    def __init__(self, schema, calib, outcomes):
        self.schema, self.calib, self.outcomes = schema, Path(calib), outcomes
        self.calls = []

    def __call__(self, step, config_name, base, extra_args, comment, log):
        self.calls.append((step.key, base, tuple(extra_args), config_name))
        if f"error_{step.key}" in self.outcomes:
            raise rc.ChainError(f"{config_name} exited with code 1")
        FakeRunner.seq += 1
        s = self.calib / f"2026-12-01_{FakeRunner.seq:06d}_{step.kind}_01"
        s.mkdir(parents=True)
        cfg, info = self.schema.load_with_info(base)
        (s / "config.json").write_text(json.dumps(
            {"kind": step.kind, "base_preset": base, "comment": comment,
             "rolls": ["r1", "r2"]}))
        meta = {"stage": step.stage, "session": s.name, "base_preset": base,
                "upstream": {u: {"name": info["stages"][u]["ref"],
                                 "digest": info["stages"][u]["digest"]}
                             for u in self.schema.upstream_of(step.stage)}}
        body = {"_meta": meta, **self.schema.to_nested(cfg)[step.stage]}
        if step.key == "vignette":
            check_run = "--method" in extra_args
            rej = self.outcomes["vignette_check" if check_run else "vignette_fit"]
            res = {"aggregate": {"rejected_rolls": rej, "median_residual": 0.007},
                   "per_roll": {"r1": {"rejected": bool(rej)}}}
            if not check_run:
                body["profile"]["VIG_MIN_STRENGTH"] = 0.0123
                (s / "fitted_stage.json").write_text(json.dumps(body))
        else:
            wins = self.outcomes[step.key]
            res = {"verdict": {"adopt": wins}}
            (s / "report.md").write_text(
                f"# x\n\n**Verdict: {'ADOPT' if wins else 'DO NOT ADOPT'}** — fake\n",
                encoding="utf-8")
            (s / "model").mkdir()
            (s / "model" / "weights.npz").write_bytes(b"w" + s.name.encode())
            meta.update(model_dir="model", model_field=MODEL_FIELD[step.key])
            adopt.set_nested(body, MODEL_FIELD[step.key], s.name)
            (s / "fitted_stage.json").write_text(json.dumps(body))
        (s / "results.json").write_text(json.dumps(res))
        log(f"Session written: {s}")
        return s


def run(s, tmp, base, tag, outcomes, steps=None, activate=False, configs=None,
        adopt_all=False):
    runner = FakeRunner(s, Path(tmp) / "calib", outcomes)
    lines = []
    summary = rc.run_chain(base, tag, steps or CORE, configs=configs, schema=s,
                           runner=runner, log=lines.append, activate=activate,
                           active_file=Path(tmp) / "active.txt", adopt_all=adopt_all)
    return summary, runner, lines


def stages_of(s, preset):
    """{stage: its stage preset} — a stage left out ("not set") is left out."""
    return {st: v["ref"] for st, v in s.load_with_info(preset)[1]["stages"].items()
            if not v.get("omitted")}


def test_all_win(s, tmp):
    print("all steps win, vignette check passes:")
    (Path(tmp) / "active.txt").write_text("# comment kept\n\ndefault\n# tail\n")
    summary, runner, lines = run(s, tmp, "default", "T1",
                                 {"vignette_check": 0, "film_base": True,
                                  "crop": True, "inversion": True}, activate=True)
    check("status done", summary["status"] == "done", summary["status"])
    check("vignette: one check run, no re-fit",
          [c[2] for c in runner.calls if c[0] == "vignette"] == [("--method", "none")])
    check("each step trained on the preset the step before produced",
          [c[1] for c in runner.calls] == ["default", "default", "chain_T1_2_film_base",
                                            "chain_T1_3_crop"], runner.calls)
    check("each step ran its default config (crop_bw skipped: no B&W GT)",
          [c[3] for c in runner.calls] == [st.config for st in CORE
                                           if st.key != "crop_bw"])
    check("crop_bw skipped without B&W crop ground truth",
          any(r["step"] == "crop_bw" and str(r.get("action", "")).startswith("skipped")
              for r in summary["steps"]), [r.get("action") for r in summary["steps"]])
    check("final preset = the adopted stages",
          stages_of(s, "chain_T1") == {"vignette": "default", "film_base": "nn_base_T1",
                                        "crop": "nn_crop_T1", "inversion": "nn_direct_T1"},
          stages_of(s, "chain_T1"))
    cfg = s.load("chain_T1")
    check("model fields point at the adopted names",
          (cfg.FILM_BASE_NN_MODEL, cfg.CROP_NN_MODEL, cfg.INVERSION_NN_MODEL)
          == ("nn_base_T1", "nn_crop_T1", "nn_direct_T1"))
    check("models copied beside their stage presets",
          all((Path(s.stage_dir(st)) / n / "weights.npz").is_file()
              for st, n in (("film_base", "nn_base_T1"), ("crop", "nn_crop_T1"),
                            ("inversion", "nn_direct_T1"))))
    check("no vignette stage preset written",
          not Path(s.stage_path("vignette", "vignette_T1")).exists())
    check("final has no upstream warnings", summary["warnings"] == [],
          summary["warnings"])
    act = (Path(tmp) / "active.txt").read_text()
    check("active.txt switched, comments kept",
          act == "# comment kept\n\nchain_T1\n# tail\n"
          and summary["activated"] == ("chain_T1", "default"), repr(act))
    opts = rc.chain_options({})
    d = rc.write_session(summary, lines, {"kind": rc.KIND, "comment": "c"}, opts,
                         calib_dir=Path(tmp) / "calib")
    text = (d / "report.md").read_text(encoding="utf-8")
    index = (Path(tmp) / "calib" / "INDEX_retrain_chain.md").read_text(encoding="utf-8")
    check("the chain's own session: config / results / report / log + INDEX row",
          d.name.endswith("_retrain_chain_01") and (d / "config.json").is_file()
          and json.loads((d / "results.json").read_text())["final"] == "chain_T1"
          and "chain_T1" in text and "ADOPTED" in text and (d / "chain.log").is_file()
          and d.name in index
          and json.loads((d / "config.json").read_text())["rolls"] == ["r1", "r2"])


def test_refit_then_stop(s, tmp):
    print("vignette re-fit adopted, then the film base fails -> STOP:")
    (Path(tmp) / "active.txt").write_text("chain_T1\n")
    summary, runner, _l = run(s, tmp, "chain_T1", "T2",
                              {"vignette_check": 1, "vignette_fit": 0,
                               "film_base": False, "crop": True, "inversion": True},
                              activate=True)
    check("vignette checked, then re-fitted",
          [c[2] for c in runner.calls if c[0] == "vignette"]
          == [("--method", "none"), ()])
    check("vignette stage adopted + its preset",
          stages_of(s, "chain_T2_1_vignette")["vignette"] == "vignette_T2")
    check("stopped at the film base (old NN base trained on the old vignette)",
          summary["status"] == "stopped"
          and summary["steps"][-1]["step"] == "film_base"
          and summary["resume_base"] == "chain_T2_1_vignette", summary["status"])
    check("crop / inversion never ran",
          [c[0] for c in runner.calls] == ["vignette", "vignette", "film_base"])
    check("no final preset, darktable untouched",
          summary["final"] is None and not Path(s.preset_path("chain_T2")).exists()
          and (Path(tmp) / "active.txt").read_text() == "chain_T1\n")


def test_keep_unchanged_upstream(s, tmp):
    print("a failed step keeps its stage while its upstream is unchanged:")
    summary, runner, _l = run(s, tmp, "chain_T1", "T3",
                              {"vignette_check": 0, "film_base": False,
                               "crop": True, "inversion": True})
    rec = {r["step"]: r for r in summary["steps"]}
    check("film base kept (vignette unchanged)",
          rec["film_base"]["action"].startswith("NOT adopted — kept film_base "
                                                "'nn_base_T1'"), rec["film_base"]["action"])
    check("crop trained on the unchanged base, inversion on the new crop",
          [c[1] for c in runner.calls] == ["chain_T1", "chain_T1", "chain_T1",
                                            "chain_T3_3_crop"], runner.calls)
    check("final = kept film base + new crop + new inversion, no warnings",
          stages_of(s, "chain_T3") == {"vignette": "default", "film_base": "nn_base_T1",
                                        "crop": "nn_crop_T3", "inversion": "nn_direct_T3"}
          and summary["warnings"] == [], stages_of(s, "chain_T3"))
    check("not activated without activate", summary["activated"] is None)


def test_kept_last_step(s, tmp):
    print("the last step kept (its stage + model record no upstream):")
    steps = [st for st in CORE if st.key != "vignette"]
    summary, _r, _l = run(s, tmp, "default", "T4",
                          {"film_base": True, "crop": True, "inversion": False},
                          steps=steps)
    check("final written as a copy under chain_<tag>",
          summary["status"] == "done" and summary["final"] == "chain_T4"
          and stages_of(s, "chain_T4") == stages_of(s, "chain_T4_3_crop"))


def test_adopt_all(s, tmp):
    print("adopt_all: every retrained step adopted, whatever its verdict:")
    summary, runner, lines = run(s, tmp, "default", "TA",
                                 {"vignette_check": 0, "film_base": False,
                                  "crop": False, "inversion": True}, adopt_all=True)
    rec = {r["step"]: r for r in summary["steps"]}
    check("status done, the losing steps adopted and marked",
          summary["status"] == "done"
          and all(rec[k]["action"].startswith("verdict lost, ADOPTED anyway (adopt_all)")
                  and rec[k]["adopted_despite_verdict"] for k in ("film_base", "crop")),
          [rec[k].get("action") for k in ("film_base", "crop")])
    check("a winning step is plain ADOPTED, not marked",
          rec["inversion"]["action"].startswith("ADOPTED as")
          and rec["inversion"]["adopted_despite_verdict"] is False,
          rec["inversion"]["action"])
    check("the inversion step writes its fresh B&W prior (never the old one)",
          [c[2] for c in runner.calls if c[0] == "inversion"]
          == [("--set", "bw_prior_always=1")]
          and all(c[2] == () for c in runner.calls if c[0] in ("film_base", "crop")),
          runner.calls)
    check("the vignette check passed: no re-fit, nothing adopted",
          [c[2] for c in runner.calls if c[0] == "vignette"] == [("--method", "none")]
          and rec["vignette"]["action"].startswith("kept"))
    check("each step trained on the (lost but adopted) step before",
          [c[1] for c in runner.calls] == ["default", "default", "chain_TA_2_film_base",
                                            "chain_TA_3_crop"], runner.calls)
    check("final preset = every retrained stage",
          stages_of(s, "chain_TA") == {"vignette": "default", "film_base": "nn_base_TA",
                                        "crop": "nn_crop_TA", "inversion": "nn_direct_TA"},
          stages_of(s, "chain_TA"))
    opts = rc.chain_options({"adopt_all": 1})
    d = rc.write_session(summary, lines, {"kind": rc.KIND, "comment": "c"}, opts,
                         calib_dir=Path(tmp) / "calib")
    text = (d / "report.md").read_text(encoding="utf-8")
    check("the report says so",
          "adopt_all" in text and "ADOPTED anyway" in text
          and json.loads((d / "config.json").read_text())["resolved"]["adopt_all"] is True,
          text[:300])
    check("without it the same losses keep the stages (adopt_all off by default)",
          rc.chain_options({})["adopt_all"] is False)
    seen = {}
    keep = rc.run_config
    rc.run_config = lambda cfg, **k: seen.update(cfg) or 0
    try:
        rc.main(["--adopt-all", "--dry-run", "--tag", "X"])
        on = seen["fit"]["adopt_all"]
        seen.clear()
        rc.main(["--dry-run", "--tag", "X"])
        off = seen["fit"]["adopt_all"]
    finally:
        rc.run_config = keep
    check("CLI --adopt-all reaches the config", (on, off) == (1, 0), (on, off))


def test_error_midway(s, tmp):
    print("an error mid-way keeps the record:")
    summary, _r, _l = run(s, tmp, "default", "T5",
                          {"vignette_check": 0, "film_base": True,
                           "error_crop": True, "inversion": True})
    check("status error, film base adopted, resume from its preset",
          summary["status"].startswith("error")
          and summary["steps"][1].get("preset") == "chain_T5_2_film_base"
          and summary["resume_base"] == "chain_T5_2_film_base"
          and summary["steps"][2]["action"].startswith("ERROR"), summary["status"])
    d = rc.write_session(summary, ["x"], {"kind": rc.KIND}, rc.chain_options({}),
                         calib_dir=Path(tmp) / "calib")
    check("its report says darktable unchanged + how to resume",
          "darktable unchanged" in (d / "report.md").read_text(encoding="utf-8")
          and "start_at = `crop`" in (d / "report.md").read_text(encoding="utf-8"))


def test_names(s, tmp):
    print("names:")
    check("date tag", rc.date_tag(__import__("datetime").datetime(2026, 12, 2))
          == "02Dec2026")
    check("taken tag gets a suffix", rc.free_tag(s, "T1", rc.STEPS) == "T1b",
          rc.free_tag(s, "T1", rc.STEPS))
    check("step names", rc.step_names("X", rc.STEPS[1]) == ("nn_base_X", "chain_X_2_film_base")
          and rc.step_names("X", CORE[-1]) == ("nn_direct_X", "chain_X_5_inversion")
          and rc.step_names("X", rc.STEPS[-1]) == ("nn_orient_X", "chain_X"))
    check("a chain ends in chain_<tag> after the inversion (only the independent "
          "orientation comes after it), not after the crop",
          rc.reaches_end("inversion", s) and rc.reaches_end("orientation", s)
          and not rc.reaches_end("crop_bw", s))
    before = Path(s.stage_path("crop", "nn_crop_T1")).read_text()
    summary, _r, _l = run(s, tmp, "chain_T1", "T1", {"crop": True}, steps=[rc.STEPS[2]])
    check("existing stage preset never overwritten",
          summary["status"].startswith("error")
          and Path(s.stage_path("crop", "nn_crop_T1")).read_text() == before,
          summary["status"])


def test_config(s, tmp):
    print("a config drives it (run_config):")
    calib = Path(tmp) / "calib_cfg"
    fake = FakeRunner(s, calib, {"vignette_check": 0, "film_base": True, "crop": True,
                                 "inversion": True})
    active = Path(tmp) / "active_cfg.txt"
    active.write_text("default\n")
    cfg = {"kind": rc.KIND, "comment": "5th roll", "fit": {
        "method": "run", "base_preset": "default", "tag": "C1",
        "start_at": "film_base", "stop_after": "inversion", "activate": 1,
        "crop_config": "crop_nn_cv"}}
    code = rc.run_config(cfg, schema=s, step_runner=fake, calib_dir=calib,
                         active_file=active)
    check("ran film_base -> inversion with the chosen crop config, exit 0",
          code == 0 and [c[0] for c in fake.calls] == ["film_base", "crop", "inversion"]
          and fake.calls[1][3] == "crop_nn_cv", fake.calls)
    check("activated", active.read_text().strip() == "chain_C1")
    chain_sessions = sorted(calib.glob("*_retrain_chain_*"))
    check("one chain session recorded, steps' comments carry the config comment",
          len(chain_sessions) == 1
          and all(json.loads((calib / n / "config.json").read_text())["comment"]
                  .startswith("5th roll — retrain chain C1")
                  for r in json.loads((chain_sessions[0] / "results.json").read_text())
                  ["steps"] for n in r["sessions"]))
    plan = dict(cfg, fit=dict(cfg["fit"], method="plan", tag="C2"))
    n_before = len(list(calib.iterdir()))
    code = rc.run_config(plan, schema=s, step_runner=fake, calib_dir=calib,
                         active_file=active)
    check("method plan: exit 0, nothing run or written",
          code == 0 and len(list(calib.iterdir())) == n_before
          and not Path(s.preset_path("chain_C2")).exists())
    bad = dict(cfg, fit=dict(cfg["fit"], crop_config="film_base_nn_cv", tag="C3"))
    check("a step config of the wrong kind is refused",
          rc.run_config(bad, schema=s, step_runner=fake, calib_dir=calib,
                        active_file=active) == 1)
    order = dict(cfg, fit=dict(cfg["fit"], start_at="crop", stop_after="film_base"))
    check("stop_after before start_at is refused",
          rc.run_config(order, schema=s, step_runner=fake, calib_dir=calib,
                        active_file=active) == 1)


def test_active_file(tmp):
    print("active.txt helpers:")
    p = Path(tmp) / "a2.txt"
    check("missing file -> None", rc.read_active_entry(p) is None)
    old = rc.write_active_entry("x", p)
    check("write to a missing file", old is None and rc.read_active_entry(p) == "x")


def _run_job(ui, job, qapp_loop_cls, timer_cls, limit=1200):
    loop = qapp_loop_cls()
    ticks = [0]

    def tick():
        ticks[0] += 1
        ui._pump()
        if job.state in ("done", "failed") or ticks[0] > limit:
            loop.quit()
        else:
            timer_cls.singleShot(100, tick)
    timer_cls.singleShot(0, tick)
    loop.exec()


def test_manager():
    print("calibration manager: the chain kind + dropdowns:")
    from PySide6 import QtWidgets
    from PySide6.QtCore import QTimer, QEventLoop
    from common.calibration import calib_ui
    import run_calibration as rcal
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    ui = calib_ui.CalibManagerUI(rcal.NegaAdapter(), rcal.__file__,
                                 rcal.CALIB_DIR / "configs")
    try:
        groups = ui._stage_groups()
        check("retrain_chain is a kind, in a group of its own on top",
              rc.KIND in ui.kinds and groups[0][0] == rc.KIND
              and groups[0][1].startswith("▶ retrain_chain"), groups[0][1][:40])
        cfg_path = rcal.CALIB_DIR / "configs" / "retrain_chain.json"
        shipped = json.loads(cfg_path.read_text())
        ui._load_config_into_editor(shipped, cfg_path)
        combos = {n: e for n, e in ui.hyper_edits.items()
                  if isinstance(e, QtWidgets.QComboBox)}
        check("its parameters are dropdowns (steps, activate, step configs)",
              set(combos) == {"start_at", "stop_after", "activate", "adopt_all",
                              "vignette_config",
                              "film_base_config", "crop_config", "crop_bw_config",
                              "inversion_config", "orientation_config"}
              and isinstance(ui.hyper_edits["tag"], QtWidgets.QLineEdit),
              sorted(ui.hyper_edits))
        offered = [combos["crop_config"].itemData(i)
                   for i in range(combos["crop_config"].count())]
        check("a step's dropdown offers that kind's configs",
              "crop_nn_cv_nn_base" in offered and "crop_nn_cv" in offered
              and "film_base_nn_cv" not in offered, offered)
        check("fit panels hidden for a pipeline",
              ui._adv_box.isHidden() and ui._roll_box.isHidden()
              and ui._params_box.isHidden() and ui._tol_box.isHidden())
        # (an empty value — tag "" — is left out: same meaning)
        expect = dict(shipped, rolls=[],
                      fit={k: v for k, v in shipped["fit"].items() if v != ""})
        check("the config round-trips through the editor",
              ui._editor_to_config() == expect, ui._editor_to_config())
        check("its base-preset default names darktable's active preset",
              ui.base_cb.itemText(0).startswith("(default: darktable's active preset"),
              ui.base_cb.itemText(0))

        print("calibration manager: Open ▸ next to a config dropdown:")
        buttons = {b.objectName(): b for b in ui.findChildren(QtWidgets.QPushButton)
                   if b.objectName().startswith("open_") and b.isVisibleTo(ui)}
        check("one Open ▸ button per step config",
              set(buttons) == {f"open_{st.key}_config" for st in rc.STEPS},
              sorted(buttons))
        check("a freshly loaded config is not 'edited'", not ui._is_editor_dirty())
        combos["crop_config"].setCurrentIndex(combos["crop_config"].findData("crop_nn_cv"))
        asked = []
        o_q = QtWidgets.QMessageBox.question
        QtWidgets.QMessageBox.question = staticmethod(
            lambda *a, **k: asked.append(a[2]) or QtWidgets.QMessageBox.Cancel)
        try:
            buttons["open_crop_config"].click()
            check("unsaved edits: it asks, and Cancel stays put",
                  asked and ui.current_config_path == cfg_path, asked[:1])
            QtWidgets.QMessageBox.question = staticmethod(
                lambda *a, **k: QtWidgets.QMessageBox.Discard)
            buttons["open_crop_config"].click()
        finally:
            QtWidgets.QMessageBox.question = o_q
        target = rcal.CALIB_DIR / "configs" / "crop_nn_cv.json"
        check("Discard: the chosen config is open in the editor + selected",
              ui.current_config_path == target and ui._kind() == "crop_nn"
              and ui.lib_tree.selected_iid() == str(target)
              and not ui._is_editor_dirty(), str(ui.current_config_path))
        ui._load_config_into_editor(shipped, cfg_path)
        ui._jump_to_config("film_base_nn_cv")
        check("unchanged: opens straight away (no question)",
              ui.current_config_path.name == "film_base_nn_cv.json")

        print("calibration manager: base preset is a dropdown for every kind:")
        tr_path = rcal.CALIB_DIR / "configs" / "film_base_nn_cv.json"
        tr = json.loads(tr_path.read_text())
        ui._load_config_into_editor(tr, tr_path)
        check("a trainer: the dropdown is enabled and shows its base preset",
              ui.base_cb.isEnabled() and ui._base_value() == tr["fit"]["base_preset"],
              ui._base_value())
        check("no free-text base_preset knob", "base_preset" not in ui.hyper_edits)
        check("saved from the dropdown", ui._editor_to_config()["fit"]["base_preset"]
              == tr["fit"]["base_preset"])
        i = ui.base_cb.findData("default")
        ui.base_cb.setCurrentIndex(i)
        check("picking another preset changes the config",
              ui._editor_to_config()["fit"]["base_preset"] == "default")
        ui.method_cb.setCurrentText("evaluate")
        ui._rebuild_hyper()
        check("evaluate's default names the model's own base",
              "model's own base" in ui.base_cb.itemText(0), ui.base_cb.itemText(0))

        print("calibration manager: the chain runs from the queue (plan):")
        ui._load_config_into_editor(shipped, cfg_path)
        ui.method_cb.setCurrentText("plan")
        ui._rebuild_hyper()
        ui.max_parallel.setValue(1)
        ui._enqueue_editor()
        job = ui.jobs[max(ui.jobs)]
        check("queued as kind retrain_chain, method plan",
              job.kind == rc.KIND and job.method == "plan")
        _run_job(ui, job, QEventLoop, QTimer)
        out = job.text.toPlainText() if job.text is not None else ""
        check("the real runner ran it: plan printed, nothing run",
              job.state == "done" and "plan only: nothing run" in out
              and "final preset: chain_" in out, f"{job.state}: {out[-200:]!r}")
    finally:
        for job in ui.jobs.values():
            ui._cleanup_temp_config(job)
        ui.close()


def test_bw_crop_step(s, tmp):
    print("B&W crop ground truth: the mono crop step runs, lands in CROP_NN_MODEL_BW:")
    keep = rc.bw_crop_gt_rolls
    rc.bw_crop_gt_rolls = lambda rolls_dir=None: ["bw1"]
    try:
        summary, runner, _lines = run(s, tmp, "default", "TB",
                                      {"vignette_check": 0, "film_base": True,
                                       "crop": True, "crop_bw": True,
                                       "inversion": True})
    finally:
        rc.bw_crop_gt_rolls = keep
    check("status done, every step ran",
          summary["status"] == "done"
          and [c[0] for c in runner.calls] == ["vignette", "film_base", "crop",
                                                "crop_bw", "inversion"],
          [c[0] for c in runner.calls])
    check("crop_bw trained on the colour crop's preset",
          [c[1] for c in runner.calls if c[0] == "crop_bw"] == ["chain_TB_3_crop"])
    cfg = s.load("chain_TB")
    check("final crop stage: the colour model AND the B&W mono model",
          (cfg.CROP_NN_MODEL, cfg.CROP_NN_MODEL_BW) == ("nn_crop_TB", "nn_crop_bw_TB")
          and stages_of(s, "chain_TB")["crop"] == "nn_crop_bw_TB",
          (cfg.CROP_NN_MODEL, cfg.CROP_NN_MODEL_BW))


def test_kept_model_upstream(s, tmp):
    print("a failed step's kept MODEL must sit on the upstream it was trained on:")
    keep = rc.bw_crop_gt_rolls
    rc.bw_crop_gt_rolls = lambda rolls_dir=None: ["bw1"]
    cfg0, info0 = s.load_with_info("default")
    bw_model = cfg0.CROP_NN_MODEL_BW
    fresh = {st: info0["stages"][st]["digest"] for st in ("vignette", "film_base")}
    try:
        # the mono model was trained on THIS upstream: kept
        FAKE_MODEL_META[bw_model] = {"upstream_digests": fresh}
        summary, runner, _l = run(s, tmp, "default", "TM1",
                                  {"vignette_check": 0, "film_base": False,
                                   "crop": False, "crop_bw": False,
                                   "inversion": False})
        rec = {r["step"]: r for r in summary["steps"]}
        check("unchanged upstream: the B&W mono model is kept (nothing changed)",
              summary["status"] == "unchanged"
              and rec["crop_bw"]["action"].startswith("NOT adopted — kept crop"),
              rec["crop_bw"]["action"])
        # a new film base, the colour crop retrained, the mono retrain loses:
        # the old mono model would now sit on a film base it never saw -> STOP
        summary, runner, _l = run(s, tmp, "default", "TM2",
                                  {"vignette_check": 0, "film_base": True,
                                   "crop": True, "crop_bw": False,
                                   "inversion": True})
        rec = {r["step"]: r for r in summary["steps"]}
        check("a moved upstream: the stale B&W mono model stops the chain",
              summary["status"] == "stopped"
              and summary["steps"][-1]["step"] == "crop_bw"
              and "CROP_NN_MODEL_BW" in rec["crop_bw"]["action"]
              and "film_base" in rec["crop_bw"]["action"]
              and [c[0] for c in runner.calls] == ["vignette", "film_base", "crop",
                                                    "crop_bw"],
              rec["crop_bw"]["action"])
        check("... and the crop stage alone would have passed (the old blind spot)",
              adopt.stage_upstream_ok(s.load_with_info("chain_TM2_3_crop")[1], "crop"))
    finally:
        rc.bw_crop_gt_rolls = keep
        FAKE_MODEL_META.pop(bw_model, None)


def test_orientation_step(s, tmp):
    print("the orientation step (INDEPENDENT of the steps before it):")
    summary, runner, _l = run(s, tmp, "default", "TO",
                              {"vignette_check": 0, "film_base": True, "crop": True,
                               "inversion": True, "orientation": True},
                              steps=rc.STEPS)
    check("the whole chain: the orientation trains last, on the inversion's preset",
          summary["status"] == "done"
          and [c[:2] for c in runner.calls][-1] == ("orientation", "chain_TO_5_inversion"),
          runner.calls)
    cfg = s.load("chain_TO")
    check("final chain_<tag> = every stage + the new orientation model, no warnings",
          stages_of(s, "chain_TO")["orientation"] == "nn_orient_TO"
          and cfg.ORIENTATION_NN_MODEL == "nn_orient_TO"
          and stages_of(s, "chain_TO_5_inversion")["inversion"] == "nn_direct_TO"
          and summary["warnings"] == [], stages_of(s, "chain_TO"))
    # retrain the learning steps on chain_TO and stop after the inversion: the
    # orientation model it carries stays, with no upstream warning
    summary, runner, _l = run(s, tmp, "chain_TO", "TO2",
                              {"vignette_check": 0, "film_base": True, "crop": True,
                               "inversion": True})
    check("a chain stopping after the inversion keeps the base's orientation "
          "model, no warnings (it learned from the approved pictures, not from "
          "these stages)",
          summary["final"] == "chain_TO2"
          and stages_of(s, "chain_TO2")["orientation"] == "nn_orient_TO"
          and stages_of(s, "chain_TO2")["inversion"] == "nn_direct_TO2"
          and summary["warnings"] == [], (stages_of(s, "chain_TO2"), summary["warnings"]))
    summary, runner, _l = run(s, tmp, "chain_TO2", "TO3", {"orientation": False},
                              steps=[rc.STEPS[-1]])
    rec = summary["steps"][0]
    check("a losing orientation retrain keeps the base's model (no upstream to "
          "outgrow): nothing changed",
          summary["status"] == "unchanged"
          and rec["action"].startswith("NOT adopted — kept orientation 'nn_orient_TO'"),
          (summary["status"], rec.get("action")))
    summary, runner, _l = run(s, tmp, "default", "TO4", {"orientation": False},
                              steps=[rc.STEPS[-1]])
    check("... and on a preset without one it stays 'not set'",
          summary["status"] == "unchanged"
          and summary["steps"][0]["action"].startswith(
              "NOT adopted — kept orientation 'not set'"),
          summary["steps"][0].get("action"))


def main():
    sys.stdout.reconfigure(errors="replace")
    with tempfile.TemporaryDirectory() as tmp:
        s = make_schema(tmp)
        test_all_win(s, tmp)
        test_bw_crop_step(s, tmp)
        test_refit_then_stop(s, tmp)
        test_keep_unchanged_upstream(s, tmp)
        test_kept_last_step(s, tmp)
        test_kept_model_upstream(s, tmp)
        test_adopt_all(s, tmp)
        test_error_midway(s, tmp)
        test_names(s, tmp)
        test_config(s, tmp)
        test_orientation_step(s, tmp)
        test_active_file(tmp)
    test_manager()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        sys.exit(1)
    print("ALL RETRAIN-CHAIN TESTS PASSED")


if __name__ == "__main__":
    main()
