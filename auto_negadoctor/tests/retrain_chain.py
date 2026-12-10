"""Retrain the NN pipeline on the current ground-truth rolls, end to end — the
calibration kind `retrain_chain` (a PIPELINE kind: common/calibration/runner.py).

    calibration manager: Configs → group "retrain_chain" → config retrain_chain
    uv run python auto_negadoctor/tests/run_calibration.py \\
        --config auto_negadoctor/tests/calibrations/configs/retrain_chain.json
    uv run python auto_negadoctor/tests/retrain_chain.py [--base P] [--tag T]
        [--start-at S] [--stop-after S] [--activate] [--adopt-all] [--dry-run]
        (same, no config)

The steps (docs/adding_a_gt_roll.md), each on the preset the step before produced:
  1. vignette  — its config evaluated as is (method none); RE-FITTED with the
                 config's own method only when some roll's vignette is rejected.
  2. film_base — default config `film_base_nn_cv`                 (NN film base)
  3. crop      — default config `crop_nn_cv_nn_base`              (NN crop)
  4. crop_bw   — default config `crop_nn_cv_nn_base_mono`         (the B&W rolls'
                 MONO crop -> CROP_NN_MODEL_BW; judged on the B&W rolls; SKIPPED
                 when no ground-truth roll is B&W with a reviewed crop)
  5. inversion — default config `inversion_nn_direct_cv_nn_base`  (direct NN
                 inversion; it also fits the B&W prior on the B&W rolls)
  6. orientation — default config `orientation_nn_cv`             (NN orientation:
                 the turn the debug UI suggests; an INDEPENDENT stage — it learns
                 from the approved pictures, not from the steps before, so it is
                 never stale and a chain may stop before it)
Every step is an ordinary recorded session (tests/calibrations/<date>_<kind>_NN/)
run in its own process — the base preset is applied when run_calibration.py
starts. A step whose verdict wins (ADOPT; for the vignette: no roll rejected) is
adopted exactly like the manager's Results → "Adopt as stage preset…"
(common/calibration/adopt.py): stage preset `<prefix>_<tag>` (+ its model folder)
and a preset = the current base with that stage swapped in — `chain_<tag>_<n>_<step>`,
the next step's base. A step that does NOT win keeps the base preset's stage,
which is allowed only while that stage still sits on the upstream values it was
trained on (no upstream warning); otherwise the chain STOPS, because a stage
must never run on a different upstream than it learned. With adopt_all
(`--adopt-all`) every retrained step is adopted whatever its verdict (the
verdict is still computed, reported and marked).

When the last step is reached (or one after which only independent stages come)
the result is written as preset `chain_<tag>`; with
activate it becomes darktable's (presets/active.txt) — only when it has no
upstream warnings. The chain records its own session `<date>_retrain_chain_NN/`
(config / results / report.md / chain.log) + a row in INDEX_retrain_chain.md.

The config (`fit`): method `run` | `plan` (print the plan, run nothing);
base_preset ("" = darktable's active preset), tag ("" = today's date, + b/c/…
when taken), start_at / stop_after (step keys), activate (0/1), adopt_all (0/1),
and
<step>_config (which config each step runs). Exit code: 0 done / nothing to
change / plan, 2 stopped, 1 error.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import types
from collections import namedtuple
from datetime import datetime
from pathlib import Path

TESTS = Path(__file__).resolve().parent
FEATURE = TESTS.parent
ROOT = FEATURE.parent
for p in (str(ROOT), str(FEATURE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import tuning  # noqa: E402
from common.calibration import adopt  # noqa: E402
from common.calibration import runner as calib_runner  # noqa: E402
from common.calibration.schema import ref_label  # noqa: E402

KIND = "retrain_chain"
RUNNER = TESTS / "run_calibration.py"
CALIB_DIR = TESTS / "calibrations"
CONFIGS_DIR = CALIB_DIR / "configs"
ACTIVE_FILE = Path(tuning.PRESETS_DIR) / "active.txt"
GUIDE_FILE = FEATURE / "docs" / "adding_a_gt_roll.md"

Step = namedtuple("Step", "key kind config stage prefix title")
STEPS = [
    Step("vignette", "vignette", "vignette_default", "vignette", "vignette",
         "vignette (check; re-fit only when a roll is rejected)"),
    Step("film_base", "film_base_nn", "film_base_nn_cv", "film_base", "nn_base",
         "NN film base"),
    Step("crop", "crop_nn", "crop_nn_cv_nn_base", "crop", "nn_crop", "NN crop"),
    Step("crop_bw", "crop_nn", "crop_nn_cv_nn_base_mono", "crop", "nn_crop_bw",
         "NN crop for B&W rolls (mono)"),
    Step("inversion", "inversion_nn_direct", "inversion_nn_direct_cv_nn_base",
         "inversion", "nn_direct", "direct NN inversion"),
    Step("orientation", "orientation_nn", "orientation_nn_cv", "orientation",
         "nn_orient", "NN orientation (independent of the steps before)"),
]
# the model field each step trains: a step that loses keeps the base's model in
# that field, which must have been trained on the upstream the base gives it
STEP_MODEL_FIELD = {"film_base": "FILM_BASE_NN_MODEL", "crop": "CROP_NN_MODEL",
                    "crop_bw": "CROP_NN_MODEL_BW", "inversion": "INVERSION_NN_MODEL",
                    "orientation": "ORIENTATION_NN_MODEL"}
STEP_KEYS = [s.key for s in STEPS]


def reaches_end(last_key, schema=None):
    """Does a chain whose last step is `last_key` produce the final chain_<tag>?
    Yes when only INDEPENDENT stages (tuning.INDEPENDENT: they don't learn from
    the stages before them) come after it — the base preset's ones stay valid."""
    indep = getattr(schema or tuning._schema, "INDEPENDENT", frozenset())
    return all(s.stage in indep for s in STEPS[STEP_KEYS.index(last_key) + 1:])
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct",
           "Nov", "Dec")


class ChainError(Exception):
    pass


# --------------------------------------------------------------------------
# the config: parameters (the manager's method-parameter panel) + docs
# --------------------------------------------------------------------------
def configs_of_kind(kind, configs_dir=None):
    """Config names (file stems) in configs/ whose kind is `kind`."""
    out = []
    for p in sorted(Path(configs_dir or CONFIGS_DIR).glob("*.json")):
        try:
            if json.loads(p.read_text()).get("kind") == kind:
                out.append(p.stem)
        except Exception:      # noqa: BLE001 — a broken file just isn't offered
            pass
    return out


def method_params():
    """[(name, type, default)] — the same for both methods."""
    steps = calib_runner.Choice([(s.key, f"{i}. {s.key}") for i, s in
                           enumerate(STEPS, 1)])
    params = [("tag", str, ""),
              ("start_at", steps, STEPS[0].key),
              ("stop_after", steps, STEPS[-1].key),
              ("activate", calib_runner.Choice(
                  [(0, "no — leave presets/active.txt alone"),
                   (1, "yes — make the final preset darktable's")]), 0),
              ("adopt_all", calib_runner.Choice(
                  [(0, "no — adopt a step only when its verdict wins"),
                   (1, "yes — adopt every retrained step, whatever its verdict")]),
               0)]
    for s in STEPS:
        params.append((f"{s.key}_config",
                       calib_runner.Choice(lambda k=s.kind: configs_of_kind(k),
                                           link="config"), s.config))
    return params


METHODS = {"run": method_params(), "plan": method_params()}

METHOD_DOCS = {
    "run": "Retrain the pipeline in pipeline order: vignette check (re-fit only "
           "when a roll is rejected) → NN film base → NN crop → the B&W rolls' "
           "mono crop (skipped without B&W crop ground truth) → direct NN "
           "inversion (+ its B&W prior) → NN orientation (independent of the "
           "others), each step on the preset the step before produced. A step "
           "whose held-out verdict wins is adopted (stage preset + a preset with "
           "it swapped in); a losing step keeps its stage only while nothing "
           "upstream changed, else the chain stops. About an hour on 5 rolls.",
    "plan": "Print what `run` would do — the base preset, the tag and every "
            "name it would write — and run nothing (no session).",
}
KNOB_DOCS = {
    "tag": "Name tag of everything the chain writes: stage presets nn_base_<tag> / "
           "nn_crop_<tag> / nn_crop_bw_<tag> / nn_direct_<tag> / nn_orient_<tag> (+ "
           "vignette_<tag> if re-fitted), "
           "presets chain_<tag>_<n>_<step> and the final chain_<tag>. Empty = "
           "today's date (02Dec2026), with b / c / … when those names exist. "
           "Existing names are never overwritten.",
    "start_at": "First step. To resume a stopped chain: the stopped step, base "
                "preset = the last preset it made, the same tag.",
    "stop_after": "Last step. Before 'inversion' no final chain_<tag> preset is "
                  "written (the later stages would sit on a changed upstream); "
                  "stopping after 'inversion' still writes it, with the base "
                  "preset's orientation (an independent stage).",
    "activate": "yes = write the final preset into presets/active.txt (darktable "
                "uses it from its next run) — only when it has no upstream "
                "warnings, i.e. every stage sits on what it was trained on.",
    "adopt_all": "yes = adopt every retrained step even when its held-out verdict "
                 "loses (each later step then trains on it); the verdicts are still "
                 "computed and reported, and a step adopted against its verdict is "
                 "marked so. For retraining EVERYTHING on new ground truth "
                 "(user's decision 2026-12-08: \"why would they be kept, when I "
                 "asked you to retrain everything?\"). The vignette is still only "
                 "re-fitted when a roll is rejected.",
}
for _s in STEPS:
    KNOB_DOCS[f"{_s.key}_config"] = (
        f"The {_s.kind} config step '{_s.key}' runs (its own hyperparameters; "
        f"the chain sets its base preset). Default {_s.config}.")


def calibration_docs():
    try:
        guide = GUIDE_FILE.read_text(encoding="utf-8")
    except OSError:
        guide = ""
    return {"methods": METHOD_DOCS, "knobs": KNOB_DOCS, "guide": guide}


def chain_options(fit):
    """The chain's options from a config's `fit` (defaults filled in, checked)."""
    fit = fit or {}
    o = {"method": fit.get("method") or "run",
         "base_preset": fit.get("base_preset") or "",
         "tag": str(fit.get("tag") or "").strip(),
         "start_at": fit.get("start_at") or STEP_KEYS[0],
         "stop_after": fit.get("stop_after") or STEP_KEYS[-1],
         "activate": bool(int(fit.get("activate") or 0)),
         "adopt_all": bool(int(fit.get("adopt_all") or 0)),
         "configs": {s.key: fit.get(f"{s.key}_config") or s.config for s in STEPS}}
    if o["method"] not in METHODS:
        raise ChainError(f"method {o['method']!r}: expected one of {list(METHODS)}")
    for k in ("start_at", "stop_after"):
        if o[k] not in STEP_KEYS:
            raise ChainError(f"{k} {o[k]!r}: expected one of {STEP_KEYS}")
    if STEP_KEYS.index(o["stop_after"]) < STEP_KEYS.index(o["start_at"]):
        raise ChainError("stop_after comes before start_at")
    return o


# --------------------------------------------------------------------------
# names
# --------------------------------------------------------------------------
def date_tag(now=None):
    """'02Dec2026' — the date style the adopted presets already use (locale-free)."""
    now = now or datetime.now()
    return f"{now.day:02d}{_MONTHS[now.month - 1]}{now.year}"


def step_names(tag, step):
    """(stage preset name, preset name written after the step)."""
    i = STEP_KEYS.index(step.key)
    preset = f"chain_{tag}" if i == len(STEPS) - 1 else f"chain_{tag}_{i + 1}_{step.key}"
    return f"{step.prefix}_{tag}", preset


def taken_names(schema, tag, steps):
    """The names among `steps`' outputs (+ the final preset) that exist already."""
    out = []
    for st in steps:
        stage_name, preset = step_names(tag, st)
        sp = Path(schema.stage_path(st.stage, stage_name))
        for p in (sp, sp.parent / stage_name, Path(schema.preset_path(preset))):
            if p.exists():
                out.append(str(p))
    final = Path(schema.preset_path(f"chain_{tag}"))
    if final.exists() and str(final) not in out:
        out.append(str(final))
    return out


def free_tag(schema, base_tag, steps):
    """base_tag, else base_tag + b / c / … — the first whose names are all free."""
    for suffix in [""] + [chr(c) for c in range(ord("b"), ord("z") + 1)]:
        tag = base_tag + suffix
        if not taken_names(schema, tag, steps):
            return tag
    raise ChainError(f"no free tag left for {base_tag!r}")


# --------------------------------------------------------------------------
# B&W crop ground truth (step crop_bw runs only when there is some)
# --------------------------------------------------------------------------
ROLLS_DIR = TESTS / "fixtures" / "rolls"


def bw_crop_gt_rolls(rolls_dir=None):
    """Ground-truth rolls that are black & white and had their crops reviewed
    (a saved session's gt_session.json + a B&W session file) — what the mono crop
    step is judged on. Tests stub this."""
    out = []
    d = Path(rolls_dir or ROLLS_DIR)
    if not d.is_dir():
        return out
    for roll in sorted(p for p in d.iterdir() if p.is_dir()):
        for g in sorted(roll.rglob("gt_session.json")):
            try:
                reviewed = json.loads(g.read_text(encoding="utf-8")).get("reviewed") or []
                dbg = next(g.parent.glob("*_debug_nega.json"), None)
                bw = bool(dbg and json.loads(dbg.read_text(encoding="utf-8")).get("bw"))
            except Exception:       # noqa: BLE001 — an unreadable session is not GT
                continue
            if "crop" in reviewed and bw:
                out.append(roll.name)
                break
    return out


# --------------------------------------------------------------------------
# active.txt
# --------------------------------------------------------------------------
def read_active_entry(path=ACTIVE_FILE):
    """The first non-blank, non-# line of presets/active.txt (None if none)."""
    if not Path(path).is_file():
        return None
    for raw in Path(path).read_text(encoding="utf-8-sig").splitlines():
        entry = raw.strip()
        if entry and not entry.startswith("#"):
            return entry
    return None


def write_active_entry(name, path=ACTIVE_FILE):
    """Replace the entry line of active.txt (comments kept); returns the old one."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8-sig").splitlines() if path.is_file() else []
    old = None
    for i, raw in enumerate(lines):
        entry = raw.strip()
        if entry and not entry.startswith("#"):
            old, lines[i] = entry, name
            break
    else:
        lines.append(name)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return old


def default_base_label(method=None):
    """The manager's base-preset dropdown: what an empty base_preset means."""
    return f"darktable's active preset: {read_active_entry() or 'default'}"


# --------------------------------------------------------------------------
# running one session
# --------------------------------------------------------------------------
def run_session(step, config_name, base, extra_args, comment, log):
    """Run one calibration session in its own process (base preset applied at
    start, as the manager does) and return its session folder. Raises ChainError
    when it fails or records no session."""
    cmd = [sys.executable, "-u", str(RUNNER), "--config",
           str(CONFIGS_DIR / f"{config_name}.json"), "--base-preset", base,
           "--comment", comment] + list(extra_args)
    log(f"$ {' '.join(cmd[2:])}")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    proc = subprocess.Popen(cmd, cwd=str(TESTS), env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT)
    session = None
    for raw in proc.stdout:
        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        log(line)
        if line.startswith("Session written:"):
            session = Path(line.split(":", 1)[1].strip())
    rc = proc.wait()
    if rc != 0:
        raise ChainError(f"{config_name} exited with code {rc}")
    if session is None or not (session / "config.json").is_file():
        raise ChainError(f"{config_name} recorded no session (see the log above)")
    return session


def session_outcome(step, session):
    """(wins, one-line verdict) of a finished session."""
    res = json.loads((session / "results.json").read_text())
    if step.key == "vignette":
        agg = res.get("aggregate") or {}
        rej = agg.get("rejected_rolls")
        bad = [r for r, v in (res.get("per_roll") or {}).items()
               if isinstance(v, dict) and v.get("rejected")]
        line = (f"rejected rolls {rej}{' (' + ', '.join(bad) + ')' if bad else ''}, "
                f"median residual {agg.get('median_residual')}")
        return rej == 0, line
    verdict = res.get("verdict") or {}
    line = ""
    rep = session / "report.md"
    if rep.is_file():
        line = next((ln.strip().replace("**", "") for ln in
                     rep.read_text(encoding="utf-8").splitlines()
                     if ln.startswith("**Verdict")), "")
    return bool(verdict.get("adopt")), line or f"verdict {verdict}"


def check_step_configs(configs, configs_dir=None):
    """Every step's config exists and is of the step's kind."""
    for st in STEPS:
        name = configs[st.key]
        p = Path(configs_dir or CONFIGS_DIR) / f"{name}.json"
        try:
            kind = json.loads(p.read_text()).get("kind")
        except Exception as ex:     # noqa: BLE001
            raise ChainError(f"step {st.key}: config {name!r}: {ex}")
        if kind != st.kind:
            raise ChainError(f"step {st.key}: config {name!r} is a {kind!r} config, "
                             f"not {st.kind!r}")


# --------------------------------------------------------------------------
# the chain
# --------------------------------------------------------------------------
def _model_meta(field, ref):
    """model.json of the model a stage field names (a stage-preset model name,
    a model folder or a session), or None when it can't be found."""
    import crop_nn
    import film_base_nn
    import nn_direct
    import orientation_nn
    mod = {"FILM_BASE_NN_MODEL": film_base_nn, "CROP_NN_MODEL": crop_nn,
           "CROP_NN_MODEL_BW": crop_nn, "INVERSION_NN_MODEL": nn_direct,
           "ORIENTATION_NN_MODEL": orientation_nn}[field]
    try:
        return mod.model_meta(ref)
    except (OSError, ValueError, KeyError):
        return None


def model_upstream_ok(schema, base, step):
    """(ok, why) — does the model the base preset names in this step's field sit
    on the upstream it was TRAINED on? The stage check (adopt.stage_upstream_ok)
    covers only the session that wrote the stage file; a stage can name more
    than one model (the crop's colour + B&W mono models), and a model kept
    across a retrain must not run on an upstream it never saw. A model that
    records no `upstream_digests` (older direct models) is judged by its stage.
    No model in the field (e.g. no separate B&W crop model): nothing to check."""
    field = STEP_MODEL_FIELD.get(step.key)
    if field is None or step.stage in getattr(schema, "INDEPENDENT", ()):
        return True, ""          # an independent stage has no upstream
    cfg, info = schema.load_with_info(base)
    ref = getattr(cfg, field, "")
    if not ref:
        return True, ""
    meta = _model_meta(field, ref)
    if meta is None:
        return False, f"{field} model {ref!r} can't be read"
    rec = meta.get("upstream_digests")
    if not rec:
        return True, f"{field} model {ref!r} records no upstream (judged by its stage)"
    moved = [s for s, d in rec.items()
             if s in info["stages"] and d and d != info["stages"][s]["digest"]]
    if moved:
        return False, (f"{field} model {ref!r} was trained on a different "
                       f"{' / '.join(moved)} than {base} gives it")
    return True, ""


def adopter_ns():
    """What adopt.session_stage needs from an adapter: kind -> stage for trainers."""
    return types.SimpleNamespace(trainer_stage={s.kind: s.stage for s in STEPS
                                                if s.kind != s.stage})


def run_chain(base, tag, steps, configs=None, schema=None, runner=run_session,
              log=print, activate=False, active_file=ACTIVE_FILE, comment="",
              adopt_all=False):
    """Run `steps` on top of preset `base`; returns the summary dict.
    `runner(step, config_name, base, extra_args, comment, log)` -> session dir."""
    schema = schema or tuning._schema
    configs = dict({s.key: s.config for s in STEPS}, **(configs or {}))
    summary = {"base": base, "tag": tag, "steps": [], "final": None, "warnings": [],
               "activated": None, "status": "done", "started": datetime.now()}
    if not steps:
        return summary
    state = {"base": base, "changed": False}
    try:
        _run_steps(summary, state, tag, steps, configs, schema, runner, log, comment,
                   adopt_all)
    except ChainError as ex:
        log(f"[chain] ERROR: {ex}")
        summary["status"] = f"error: {ex}"
        summary["resume_base"] = state["base"]
        if summary["steps"]:
            summary["steps"][-1].setdefault("action", f"ERROR: {ex}")
    base, changed = state["base"], state["changed"]
    summary["last_preset"] = base
    if summary["status"] != "done":
        return summary
    reached_end = reaches_end(steps[-1].key, schema)
    if not changed:
        summary["status"] = "unchanged"
        return summary
    if reached_end:
        final = f"chain_{tag}"
        if base != final:      # the last step(s) kept their stage: copy under the name
            adopt.write_composite(schema, adopt.composite_stages(schema, base, {}),
                                  schema.preset_path(final))
        summary["final"] = final
        _cfg, info = schema.load_with_info(final)
        summary["warnings"] = info["warnings"]
        if activate and not info["warnings"]:
            summary["activated"] = (final, write_active_entry(final, active_file))
    return summary


def _run_steps(summary, state, tag, steps, configs, schema, runner, log, comment,
               adopt_all=False):
    """The step loop of run_chain; `state` carries the current base preset and
    whether anything was adopted (kept up to date for an error mid-way).
    `adopt_all`: a step whose verdict loses is adopted too (marked so)."""
    for st in steps:
        base = state["base"]
        n = STEP_KEYS.index(st.key) + 1
        stage_name, preset = step_names(tag, st)
        cfg_name = configs[st.key]
        rec = {"step": st.key, "title": st.title, "base": base, "config": cfg_name,
               "sessions": []}
        summary["steps"].append(rec)
        log("")
        log("#" * 70)
        log(f"# STEP {n}/{len(STEPS)}  {st.title}   (config {cfg_name}, base preset "
            f"{base})")
        log("#" * 70)
        note = ((comment.strip() + " — ") if comment.strip() else "") + \
            f"retrain chain {tag}, step {n} ({st.key}) on {base}"
        if st.key == "crop_bw":
            bw_rolls = bw_crop_gt_rolls()
            if not bw_rolls:
                rec["action"] = ("skipped: no black & white ground-truth roll with "
                                 "reviewed crops (the mono crop is judged on them)")
                log(f"[chain] {rec['action']}")
                continue
            log(f"[chain] B&W crop ground truth: {', '.join(bw_rolls)}")
        if st.key == "vignette":
            s = runner(st, cfg_name, base, ["--method", "none"], note + ": check", log)
            rec["sessions"].append(s.name)
            wins, line = session_outcome(st, s)
            rec["verdict"] = line
            if wins:
                rec["action"] = "kept: every roll's vignette fits — no re-fit needed"
                log(f"[chain] {rec['action']}")
                continue
            log("[chain] a roll's vignette is rejected — re-fitting the estimator")
            s = runner(st, cfg_name, base, [], note + ": re-fit", log)
        else:
            # adopt_all = a from-scratch retrain: the inversion's B&W prior is the
            # one fitted now, never the old model's carried over
            extra = (["--set", "bw_prior_always=1"]
                     if adopt_all and st.key == "inversion" else [])
            s = runner(st, cfg_name, base, extra, note, log)
        rec["sessions"].append(s.name)
        wins, line = session_outcome(st, s)
        rec["verdict"] = line
        log(f"[chain] {line}")
        if wins or adopt_all:
            plan = adopt.plan_adopt(schema, s, stage_name, adopter_ns())
            clash = [str(p) for p in (plan["path"], plan["model_dst"])
                     if p is not None and Path(p).exists()]
            if clash:
                raise ChainError(f"won't overwrite {', '.join(clash)}")
            adopt.apply_adopt(schema, plan)
            stages = adopt.composite_stages(schema, base, {st.stage: stage_name})
            info = adopt.write_composite(schema, stages, schema.preset_path(preset))
            rec["action"] = (("verdict lost, ADOPTED anyway (adopt_all)" if not wins
                              else "ADOPTED")
                             + f" as stage preset {stage_name} -> preset {preset}")
            rec["adopted_despite_verdict"] = not wins
            rec["stage_preset"], rec["preset"] = stage_name, preset
            if info["warnings"]:
                rec["warnings"] = info["warnings"]
            log(f"[chain] {rec['action']}")
            state["base"], state["changed"] = preset, True
            continue
        _cfg, info = schema.load_with_info(base)
        ref = ref_label(info["stages"][st.stage])
        m_ok, m_why = model_upstream_ok(schema, base, st)
        if adopt.stage_upstream_ok(info, st.stage) and m_ok:
            why = ("independent of the steps before it"
                   if st.stage in getattr(schema, "INDEPENDENT", ()) else
                   "it still sits on the upstream it was trained on")
            rec["action"] = (f"NOT adopted — kept {st.stage} '{ref}' ({why})"
                             + (f"; {m_why}" if m_why else ""))
            log(f"[chain] {rec['action']}")
            continue
        rec["action"] = (f"NOT adopted, and {st.stage} '{ref}' can't be kept: "
                         + (m_why if not m_ok else
                            f"it was trained on a different upstream than {base} "
                            "gives it"))
        log(f"[chain] {rec['action']} — STOPPING")
        summary["status"] = "stopped"
        summary["resume_base"] = base
        return


# --------------------------------------------------------------------------
# the chain's own session (Results / INDEX like every kind)
# --------------------------------------------------------------------------
def _report(summary, opts):
    lines = [f"# Retrain chain `{summary['tag']}`", "",
             f"- started: {summary['started'].isoformat(timespec='seconds')}",
             f"- base preset: `{summary['base']}`",
             f"- steps: {opts['start_at']} → {opts['stop_after']}"
             + ("; adopt_all: every retrained step adopted, whatever its verdict"
                if opts.get("adopt_all") else ""),
             f"- status: **{summary['status']}**"]
    if opts.get("comment"):
        lines.append(f"- comment: {opts['comment']}")
    lines += ["", "| step | config | base | sessions | verdict | action |",
              "|---|---|---|---|---|---|"]
    for r in summary["steps"]:
        sess = "<br>".join(f"[{s}](../{s}/report.md)" for s in r["sessions"])
        lines.append(f"| {r['title']} | `{r.get('config', '')}` | `{r['base']}` | "
                     f"{sess} | {r.get('verdict', '').replace('|', '/')} | "
                     f"{r.get('action', '')} |")
    lines.append("")
    if summary["final"]:
        lines.append(f"Final preset: **`{summary['final']}`**.")
        if summary["warnings"]:
            lines += ["", "Upstream warnings (not activated):", ""]
            lines += [f"- {w}" for w in summary["warnings"]]
        if summary["activated"]:
            name, old = summary["activated"]
            lines.append(f"\n`presets/active.txt`: `{old}` → `{name}` (darktable uses "
                         "it from its next run).")
        elif not summary["warnings"]:
            lines.append("\nNot activated: put its name in `presets/active.txt` to "
                         "make darktable use it.")
    elif summary["status"] not in ("done", "unchanged"):
        lines.append(f"{summary['status'].capitalize()}. darktable unchanged. Presets "
                     f"made so far end at `{summary.get('resume_base')}`. To resume: "
                     f"start_at = `{summary['steps'][-1]['step'] if summary['steps'] else '?'}`, "
                     f"base preset = `{summary.get('resume_base')}`, tag = "
                     f"`{summary['tag']}`.")
    elif summary["status"] == "unchanged":
        lines.append("Nothing changed: no new preset; darktable unchanged.")
    else:
        lines.append(f"Partial run; last preset `{summary.get('last_preset')}`.")
    return "\n".join(lines) + "\n"


def _headline(summary):
    adopted = [r["stage_preset"] for r in summary["steps"] if r.get("stage_preset")]
    if summary["final"]:
        h = f"{', '.join(adopted) or 'nothing new'} -> {summary['final']}"
        return h + (" (active)" if summary["activated"] else "")
    if summary["status"] == "unchanged":
        return "nothing changed"
    if summary["status"] == "done":
        return f"partial: {', '.join(adopted) or 'nothing'}"
    last = summary["steps"][-1]["step"] if summary["steps"] else "?"
    return f"{summary['status'].split(':')[0]} at {last}"


def write_session(summary, log_lines, config, opts, calib_dir=CALIB_DIR, wall=0.0):
    """The chain's own session folder <date>_retrain_chain_NN/ + INDEX row."""
    d = calib_runner._session_dir(Path(calib_dir), KIND)
    rolls = []
    for r in summary["steps"]:
        for s in r["sessions"]:
            try:
                for rid in json.loads((Path(calib_dir) / s / "config.json")
                                      .read_text()).get("rolls") or []:
                    if rid not in rolls:
                        rolls.append(rid)
            except Exception:       # noqa: BLE001
                pass
    commit = calib_runner._git_commit(calib_dir)
    cfg = dict(config, kind=KIND, rolls=rolls, git_commit=commit,
               created=summary["started"].isoformat(timespec="seconds"),
               resolved={"base_preset": summary["base"], "tag": summary["tag"],
                         "start_at": opts["start_at"], "stop_after": opts["stop_after"],
                         "activate": opts["activate"], "adopt_all": opts["adopt_all"],
                         "configs": opts["configs"]})
    (d / "config.json").write_text(json.dumps(cfg, indent=2))
    res = {k: v for k, v in summary.items() if k != "started"}
    res["wall_seconds"] = round(wall, 2)
    (d / "results.json").write_text(json.dumps(res, indent=2, default=str))
    (d / "report.md").write_text(_report(summary, dict(opts, comment=config.get(
        "comment"))), encoding="utf-8")
    (d / "chain.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    calib_runner._append_index_row(
        Path(calib_dir), KIND, session_name=d.name, comment=config.get("comment"),
        rolls=rolls, method=f"{opts['method']}({opts['start_at']}->"
                            f"{opts['stop_after']})",
        objective="", headline=_headline(summary), wall=round(wall, 2), commit=commit)
    return d


# --------------------------------------------------------------------------
# entry points
# --------------------------------------------------------------------------
def run_config(config, schema=None, step_runner=run_session, calib_dir=CALIB_DIR,
               active_file=ACTIVE_FILE, configs_dir=None):
    """The `retrain_chain` pipeline: run a config (CLI / manager queue).
    Returns the exit code."""
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:          # noqa: BLE001 — not a real console stream
        pass
    schema = schema or tuning._schema
    try:
        opts = chain_options(config.get("fit"))
        check_step_configs(opts["configs"], configs_dir)
    except ChainError as ex:
        print(f"error: {ex}")
        return 1
    i0, i1 = STEP_KEYS.index(opts["start_at"]), STEP_KEYS.index(opts["stop_after"])
    steps = STEPS[i0:i1 + 1]
    base = opts["base_preset"] or read_active_entry(active_file)
    if not base:
        print(f"error: no base preset and no entry in {active_file}")
        return 1
    if base.lower().startswith("nn:"):
        print(f"error: {base!r} is an NN model, not a staged preset — pick a base "
              "preset")
        return 1
    try:
        _cfg, info = schema.load_with_info(base)
    except Exception as ex:    # noqa: BLE001
        print(f"error: can't load base preset {base!r}: {ex}")
        return 1
    if opts["tag"]:
        tag, clash = opts["tag"], taken_names(schema, opts["tag"], steps)
        if clash:
            print("error: these names exist already — pick another tag:\n  "
                  + "\n  ".join(clash))
            return 1
    else:
        tag = free_tag(schema, date_tag(), steps)

    stages = " · ".join(f"{s}: {ref_label(st)}" for s, st in info["stages"].items())
    print(f"Retrain chain {tag}: base preset {base!r} ({stages})")
    for w in info["warnings"]:
        print(f"  note: base preset warning: {w}")
    for st in steps:
        stage_name, preset = step_names(tag, st)
        print(f"  {STEP_KEYS.index(st.key) + 1}. {st.title:<45} config "
              f"{opts['configs'][st.key]}  -> stage {stage_name}, preset {preset}")
    if reaches_end(steps[-1].key, schema):
        print(f"  final preset: chain_{tag}"
              + ("  (then presets/active.txt, if no upstream warnings)"
                 if opts["activate"] else ""))
    if opts["adopt_all"]:
        print("  adopt_all: every retrained step is adopted, also when its verdict loses")
    if opts["method"] == "plan":
        print("plan only: nothing run")
        return 0

    log_lines = []

    def log(msg):
        log_lines.append(msg)
        print(msg, flush=True)

    t0 = time.perf_counter()
    summary = run_chain(base, tag, steps, configs=opts["configs"], schema=schema,
                        runner=step_runner, log=log, activate=opts["activate"],
                        active_file=active_file, comment=config.get("comment") or "",
                        adopt_all=opts["adopt_all"])
    wall = time.perf_counter() - t0
    d = write_session(summary, log_lines, config, opts, calib_dir, wall)
    print("")
    print("=" * 70)
    print(f"RETRAIN CHAIN {tag}: {summary['status']}  ({wall / 60:.1f} min)")
    for r in summary["steps"]:
        print(f"  {r['step']:<10} {r.get('action', '')}")
    if summary["final"]:
        print(f"  final preset: {summary['final']}")
        for w in summary["warnings"]:
            print(f"  WARNING: {w}")
        if summary["activated"]:
            print(f"  presets/active.txt: {summary['activated'][1]} -> "
                  f"{summary['activated'][0]}")
        elif not summary["warnings"]:
            print("  (not activated: put its name in presets/active.txt to use it)")
    elif summary["status"] not in ("done", "unchanged") and summary["steps"]:
        print(f"  darktable unchanged. To resume after fixing: start_at "
              f"{summary['steps'][-1]['step']}, base preset "
              f"{summary.get('resume_base')}, tag {tag}")
    print(f"\nSession written: {d}")
    return 0 if summary["status"] in ("done", "unchanged") else \
        2 if summary["status"] == "stopped" else 1


def main(argv=None):
    """CLI without a config file: flags -> a config -> run_config."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("--base", help="preset to start from (default: the entry of "
                                   "presets/active.txt)")
    ap.add_argument("--tag", help="name tag of the new presets (default: today's "
                                  "date, e.g. 02Dec2026, with b/c/… when taken)")
    ap.add_argument("--start-at", choices=STEP_KEYS, default=STEP_KEYS[0])
    ap.add_argument("--stop-after", choices=STEP_KEYS, default=STEP_KEYS[-1])
    ap.add_argument("--activate", action="store_true",
                    help="make the final preset darktable's (presets/active.txt) "
                         "when it has no upstream warnings")
    ap.add_argument("--adopt-all", action="store_true", dest="adopt_all",
                    help="adopt every retrained step, whatever its verdict "
                         "(still computed and reported)")
    ap.add_argument("--dry-run", action="store_true", help="= method plan")
    ap.add_argument("--comment", default="")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)
    fit = {"method": "plan" if args.dry_run else "run",
           "base_preset": args.base or "", "tag": args.tag or "",
           "start_at": args.start_at, "stop_after": args.stop_after,
           "activate": int(args.activate), "adopt_all": int(args.adopt_all)}
    return run_config({"kind": KIND, "rolls": [], "comment": args.comment, "fit": fit})


if __name__ == "__main__":
    sys.exit(main())
