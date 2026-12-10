"""Adopting a calibration session into presets — the logic behind the manager's
Results → "Adopt as stage preset…" and Presets → "New preset…", shared with
scripted pipelines (e.g. auto_negadoctor/tests/retrain_chain.py) so both write
exactly the same files.

    stage, config = session_stage(schema, session_dir, adapter)
    plan = plan_adopt(schema, session_dir, name, adapter)    # nothing written yet
    apply_adopt(schema, plan)                                 # stage preset (+ model)
    stages = composite_stages(schema, base, {stage: name})
    write_composite(schema, stages, schema.preset_path(new_name))

Callers decide about overwriting: the plan names every path it would write
(`path`, and `model_dst` when the session carries a model) so a UI can confirm
and a script can refuse."""
import json
import shutil
import time
from pathlib import Path


def set_nested(body, field, value):
    """Set `field` wherever it sits in a (sub-grouped) preset body; add it at the
    top level when it isn't there."""
    stack = [body]
    while stack:
        d = stack.pop()
        if field in d:
            d[field] = value
            return
        stack.extend(v for k, v in d.items() if k != "_meta" and isinstance(v, dict))
    body[field] = value


def session_stage(schema, session_dir, adapter=None):
    """(stage, config) of an adoptable session: the preset stage its results
    belong to — its kind when that is a stage, else the adapter's
    `trainer_stage[kind]` (e.g. crop_nn -> crop). Raises ValueError when the
    session fits no stage or wrote nothing to adopt."""
    d = Path(session_dir)
    config = json.loads((d / "config.json").read_text())
    kind = config.get("kind")
    stage_of = getattr(adapter, "trainer_stage", {}) or {}
    groups = getattr(schema, "GROUPS", {})
    stage = kind if kind in groups else stage_of.get(kind, kind)
    if stage not in groups:
        raise ValueError(f"{kind!r} sessions don't fit a preset stage "
                         f"(stages: {', '.join(groups)})")
    if not (d / "fitted_stage.json").is_file() and not (d / "fitted_preset.json").is_file():
        raise ValueError("This session wrote no fitted constants (a "
                         "cross-validation run without the final fit).")
    return stage, config


def session_base_preset(config):
    """The preset a session ran on top of (None when it doesn't say)."""
    return config.get("base_preset") or (config.get("fit") or {}).get("base_preset") \
        or None


def plan_adopt(schema, session_dir, name, adapter=None):
    """What adopting `session_dir` as stage preset `name` writes, without writing:
    {stage, session, config, path (the stage preset .json), body (its content, or
    None for an older session that only has fitted_preset.json), model_src /
    model_dst (the session's model folder and where it goes —
    presets/stages/<stage>/<name>/ — or None)}. Raises ValueError /
    FileNotFoundError when the session can't be adopted."""
    d = Path(session_dir)
    stage, config = session_stage(schema, d, adapter)
    path = Path(schema.stage_path(stage, name))
    stage_file = d / "fitted_stage.json"
    body = json.loads(stage_file.read_text()) if stage_file.is_file() else None
    meta = (body or {}).get("_meta") or {}
    model_src = d / meta["model_dir"] if meta.get("model_dir") else None
    if model_src is not None and not model_src.is_dir():
        raise FileNotFoundError(f"the session's model folder is missing: {model_src}")
    return {"stage": stage, "session": d, "config": config, "name": name,
            "path": path, "body": body, "model_src": model_src,
            "model_dst": path.parent / name if model_src is not None else None}


def apply_adopt(schema, plan, stamp=None):
    """Write the plan: the stage preset (with `_meta.adopted`) and, for a session
    whose stage selects a MODEL, a copy of the model beside it with the stage's
    model constant pointing at it. Overwrites whatever is there — confirm first.
    Returns the stage preset path."""
    stamp = stamp or time.strftime("%Y-%m-%dT%H:%M:%S")
    path, body, d, name = plan["path"], plan["body"], plan["session"], plan["name"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if body is None:      # an older session: take the stage out of its full preset
        schema.dump_stage(schema.load(str(d / "fitted_preset.json")), plan["stage"],
                          str(path), {
                              "stage": plan["stage"], "session": d.name,
                              "adopted": stamp,
                              "note": "taken from the session's fitted_preset.json "
                                      "(written before sessions recorded their "
                                      "stage) — the upstream stages it was "
                                      "calibrated on were not recorded"})
        return path
    body = json.loads(json.dumps(body))
    body.setdefault("_meta", {})["adopted"] = stamp
    if plan["model_src"] is not None:
        meta = body["_meta"]
        dst = plan["model_dst"]
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(plan["model_src"], dst)
        set_nested(body, meta["model_field"], name)
        meta["model"] = f"{name}/ (copied from {d.name}/{meta['model_dir']})"
    path.write_text(json.dumps(body, indent=2) + "\n")
    return path


def composite_stages(schema, base, swaps):
    """`base`'s stages ({stage: stage-preset name, or its inline values}) with
    `swaps` {stage: stage-preset name} applied — the content of a new preset."""
    base_cfg, info = schema.load_with_info(base)
    nested = schema.to_nested(base_cfg)
    may_omit = getattr(schema, "may_omit", lambda s: False)
    # a stage the base leaves out ("not set") stays out
    stages = {s: st["ref"] or nested[s] for s, st in info["stages"].items()
              if not (st.get("omitted") and may_omit(s))}
    stages.update(swaps)
    return stages


def write_composite(schema, stages, path):
    """Validate `stages` (they must resolve) and write them as a preset. Returns
    the resolve info ({"stages", "warnings"} — the upstream mismatches)."""
    _cfg, info = schema.resolve(stages)
    schema.dump_composite(stages, path)
    return info


def stage_upstream_ok(info, stage):
    """True when `stage` (in a load_with_info / resolve `info`) sits on the same
    upstream values it was calibrated on — or recorded none."""
    st = info["stages"][stage]
    for up, rec in ((st["meta"] or {}).get("upstream") or {}).items():
        if up in info["stages"] and rec.get("digest") and \
                rec["digest"] != info["stages"][up]["digest"]:
            return False
    return True
