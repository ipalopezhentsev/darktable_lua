"""Feature-agnostic tuning SCHEMA + preset I/O.

A feature's `tuning.py` describes its fittable constants once — a `FIELDS` map of
`name -> _F(doc, kind)` (the canonical commented schema; JSON can't carry comments)
and a `GROUPS` tree (the nested layout a preset JSON is written in) — and hands them
to `TuningSchema`. The schema then provides:

  - `.Tuning`        an immutable namedtuple (one field per constant; docstring built
                     from FIELDS) — the dependency-injected config the analysis reads.
  - `.load(preset)`  read + validate a preset (NAME or path; nested or flat JSON).
  - `.dump(cfg)`     write a Tuning back as a nested preset (the calibration runner
                     emits a drop-in `fitted_preset.json` this way).

Why split values out: a preset is a plain `name -> value` JSON map, so adopting a
calibration result is "drop in a new preset file", never editing Python. The per-field
RATIONALE (the valuable part, distilled from tuning sessions) stays HERE in FIELDS.

Structural/correctness constants (byte offsets, blob templates, mask versions) do NOT
belong in a schema — a "different" value there is a corrupt sidecar, not a different
look — so each feature keeps those inline in its source.
"""
import collections
import hashlib
import json
import os

_Field = collections.namedtuple("_Field", "kind doc default")
_NO_DEFAULT = object()


def ref_label(st):
    """How to show a stage of a load_with_info / resolve info: its stage-preset
    name, "not set" (left out of the preset: its defaults) or "inline"."""
    return st.get("ref") or ("not set" if st.get("omitted") else "inline")


def _F(doc, kind="float", default=_NO_DEFAULT):
    """A schema entry. `kind` drives load-time coercion so a JSON `2` stays an int
    and a JSON `[5, 30]` becomes the `(5.0, 30.0)` tuple the code expects.

    `default` is ONLY for a field ADDED after presets already exist: a preset that
    predates it (an older named preset, an NN model's frozen base copy, a recorded
    calibration session) loads with this value instead of failing validation, and
    without its file being rewritten (which would change its digest). Fields
    without a default stay mandatory. (A field REMOVED from the schema goes in
    TuningSchema's `retired` instead.)"""
    return _Field(kind, doc, default)


class TuningSchema:
    """Holds a feature's FIELDS + GROUPS and serves its `Tuning` type + preset I/O.

    `fields`  OrderedDict name -> _F(doc, kind in {float,int,tuple,bool,str}) — a
              `str` field is a non-numeric SETTING (e.g. the name of a trained model
              a stage uses), never fittable.
    `groups`  OrderedDict kind -> OrderedDict sub_stage -> [field names]; purely a
              cosmetic layout for the preset JSON (load flattens it). MUST partition
              FIELDS exactly (asserted) so a new constant can't be silently dropped.
    `presets_dir`  directory bare preset NAMEs resolve into (NAME -> NAME.json).
    `pipeline`     optional ordered list of top-level GROUPS (= STAGES) forming a
              processing chain: each stage runs on the output of the ones before it
              (its UPSTREAM), so a stage preset calibrated on one upstream is only
              trustworthy on that upstream. Enables the upstream checks below.

    STAGED PRESETS. Each top-level group is a STAGE. A preset file maps every stage
    to EITHER its values inline (nested by sub-stage, or flat — the classic layout)
    OR the NAME of a stage preset, `presets/stages/<stage>/<name>.json`, holding
    only that stage's constants plus a `_meta` block (provenance, and for a
    calibrated stage the digests of the upstream stages it was calibrated on):

        {"vignette": "default", "film_base": "default",
         "crop": "tuned_crop1", "inversion": {...inline...}}

    So one calibrated stage can be shared by many presets, and `load_with_info`
    warns when a preset combines a stage with a different upstream than the one
    it was calibrated on.

    RETIRED FIELDS. `retired` names constants REMOVED from the schema (their code
    is gone): a preset, stage preset, NN model's frozen base copy or recorded
    session that still holds one loads with it silently dropped — so history keeps
    loading without being rewritten. `moved` = {field: the stage it used to be
    in} for a constant that moved to another stage: an old stage preset of its
    former stage still holding it has it dropped (the value then comes from the
    new stage's preset).

    INDEPENDENT STAGES. `independent` names pipeline stages that RUN after the
    ones before them but don't LEARN from their output (e.g. a model trained on
    pictures the user approved, whatever stages made them): `upstream_of` gives
    them no upstream, so changing an earlier stage never flags them.

    An independent stage whose fields ALL have defaults may be left out of a
    preset (presets written before the stage existed, and ones that don't use
    it): it loads with the defaults, marked `omitted` ("not set").
    """

    STAGES_SUBDIR = "stages"

    def __init__(self, fields, groups, presets_dir, type_name="Tuning", pipeline=None,
                 retired=(), moved=None, independent=()):
        self.FIELDS = fields
        self.RETIRED = frozenset(retired)
        self.MOVED = dict(moved or {})
        assert not (self.RETIRED & set(fields)), "a retired field is still in FIELDS"
        assert all(n in fields for n in self.MOVED), "a moved field is not in FIELDS"
        self.GROUPS = groups
        self.PRESETS_DIR = presets_dir
        self.PIPELINE = list(pipeline) if pipeline else []
        assert all(s in groups for s in self.PIPELINE), "pipeline names unknown stages"
        self.INDEPENDENT = frozenset(independent)
        assert all(s in groups for s in self.INDEPENDENT), \
            "independent names unknown stages"
        self.STAGE_OF = {n: stage for stage, subs in groups.items()
                         for names in subs.values() for n in names}
        self.INT_FIELDS = frozenset(n for n, f in fields.items() if f.kind == "int")
        self.TUPLE_FIELDS = frozenset(n for n, f in fields.items()
                                      if f.kind == "tuple")
        self.BOOL_FIELDS = frozenset(n for n, f in fields.items()
                                     if f.kind == "bool")
        self.STR_FIELDS = frozenset(n for n, f in fields.items() if f.kind == "str")

        # The grouping must cover EXACTLY the field set, once each.
        grouped = [n for kind in groups.values()
                   for grp in kind.values() for n in grp]
        assert sorted(grouped) == sorted(fields) and len(grouped) == len(fields), (
            "GROUPS must partition FIELDS exactly: "
            f"missing {sorted(set(fields) - set(grouped))}, "
            f"extra/dup {sorted([n for n in grouped if grouped.count(n) > 1 or n not in fields])}")

        self.Tuning = collections.namedtuple(type_name, list(fields))
        self.Tuning.__doc__ = (
            "Immutable tuning configuration (one field per fittable constant; values "
            "loaded from a preset JSON). Field docs:\n\n"
            + "\n".join(f"  {n}: {f.doc}" for n, f in fields.items()))

    # -- coercion ----------------------------------------------------------
    def _coerce(self, name, val):
        if name in self.STR_FIELDS:
            return "" if val is None else str(val)
        if name in self.BOOL_FIELDS:
            return bool(val)
        if name in self.INT_FIELDS:
            return int(round(val)) if isinstance(val, float) else int(val)
        if name in self.TUPLE_FIELDS:
            return tuple(float(x) for x in val)
        return float(val)

    def from_mapping(self, raw, source="<mapping>"):
        """Build a Tuning from a flat name->value mapping, validating it covers
        EXACTLY the schema (no missing or unknown keys) and coercing types. A
        missing field that declares a `default` (added after older presets were
        written) takes that default; a RETIRED field is dropped."""
        raw = {k: v for k, v in dict(raw).items() if k not in self.RETIRED}
        for n, f in self.FIELDS.items():
            if n not in raw and f.default is not _NO_DEFAULT:
                raw[n] = f.default
        missing = [n for n in self.FIELDS if n not in raw]
        unknown = [n for n in raw if n not in self.FIELDS]
        if missing or unknown:
            raise ValueError(
                f"preset {source}: missing {missing or '[]'}, unknown {unknown or '[]'}")
        return self.Tuning(**{n: self._coerce(n, raw[n]) for n in self.FIELDS})

    def _flatten(self, tree, source, _flat=None):
        """Collapse a (possibly nested) preset mapping to a flat name->value dict.
        Any key that is a field name is a leaf; any other key must map to a nested
        dict (a group) and is recursed into. Accepts the OLD flat layout unchanged.
        A RETIRED field is skipped. Raises on a stray/unknown key."""
        flat = {} if _flat is None else _flat
        for k, v in tree.items():
            if k == "_meta" or k in self.RETIRED:   # provenance / removed constants
                continue
            if k in self.FIELDS:
                if k in flat:
                    raise ValueError(f"preset {source}: field {k!r} appears twice")
                flat[k] = v
            elif isinstance(v, dict):
                self._flatten(v, source, flat)
            else:
                raise ValueError(
                    f"preset {source}: {k!r} is neither a tuning field nor a group")
        return flat

    # -- paths + load/dump -------------------------------------------------
    def preset_path(self, preset):
        """Resolve a preset selector to a JSON path. A bare NAME -> presets/NAME.json;
        a value containing a path separator or ending in .json is used verbatim."""
        if (os.sep in preset or (os.altsep and os.altsep in preset)
                or preset.endswith(".json")):
            return preset
        return os.path.join(self.PRESETS_DIR, preset + ".json")

    def load(self, preset="default"):
        """Load + validate a preset (NAME or path) into an immutable Tuning. The
        JSON may be nested by GROUPS or a flat name->value map (both accepted), and
        any stage may be a reference to a stage preset (see the class doc)."""
        return self.load_with_info(preset)[0]

    def load_with_info(self, preset="default"):
        """(Tuning, info). info = {"path", "stages": {stage: {"ref": stage-preset
        name or None (inline), "meta": the stage file's _meta or {}, "digest",
        "omitted": True when the preset leaves the stage out (its defaults)}},
        "warnings": [str]} — a warning per stage calibrated on a DIFFERENT upstream
        (stage values) than this preset gives it."""
        path = self.preset_path(preset)
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
        return self.resolve(raw, source=path)

    def resolve(self, raw, source="<preset>"):
        """(Tuning, info) of an in-memory preset mapping — what load_with_info does
        after reading the file; lets a UI check a stage combination (its upstream
        warnings) before writing it."""
        flat, refs = {}, {}
        for k, v in raw.items():
            if k in self.GROUPS and isinstance(v, str):
                sflat, smeta = self.read_stage(k, v)
                for n, val in sflat.items():
                    if n in flat:
                        raise ValueError(f"preset {source}: field {n!r} appears twice")
                    flat[n] = val
                refs[k] = {"ref": v, "meta": smeta}
            else:
                self._flatten({k: v}, source, flat)
        cfg = self.from_mapping(flat, source=source)
        # a stage the preset leaves out (no reference, none of its fields) = its
        # defaults
        stages = {s: {"ref": (refs.get(s) or {}).get("ref"),
                      "meta": (refs.get(s) or {}).get("meta") or {},
                      "digest": self.stage_digest(cfg, s),
                      "omitted": s not in refs
                      and not any(n in flat for n in self.stage_fields(s))}
                  for s in self.GROUPS}
        return cfg, {"path": source, "stages": stages,
                     "warnings": self.upstream_warnings(stages)}

    # -- stages ------------------------------------------------------------
    def stage_fields(self, stage):
        return [n for names in self.GROUPS[stage].values() for n in names]

    def upstream_of(self, stage):
        """The stages a stage runs on (earlier in the pipeline) and learned from;
        [] without one, and for an INDEPENDENT stage."""
        if stage in self.INDEPENDENT:
            return []
        return (self.PIPELINE[:self.PIPELINE.index(stage)]
                if stage in self.PIPELINE else [])

    def stage_dir(self, stage):
        return os.path.join(self.PRESETS_DIR, self.STAGES_SUBDIR, stage)

    def stage_path(self, stage, name):
        """A stage preset selector -> path: a bare NAME lives in
        presets/stages/<stage>/NAME.json; a path is used verbatim."""
        if (os.sep in name or (os.altsep and os.altsep in name)
                or name.endswith(".json")):
            return name
        return os.path.join(self.stage_dir(stage), name + ".json")

    def list_stage_presets(self, stage):
        d = self.stage_dir(stage)
        return sorted(f[:-5] for f in os.listdir(d)
                      if f.endswith(".json")) if os.path.isdir(d) else []

    def read_stage(self, stage, name):
        """(flat values, _meta) of a stage preset; validates that it holds only
        that stage's constants (a missing one that has a default is filled later;
        a constant that MOVED out of this stage is dropped)."""
        path = self.stage_path(stage, name)
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
        flat = {n: v for n, v in self._flatten(raw, path).items()
                if self.MOVED.get(n) != stage or self.STAGE_OF.get(n) == stage}
        foreign = sorted(n for n in flat if self.STAGE_OF.get(n) != stage)
        if foreign:
            raise ValueError(f"stage preset {path}: not {stage} constants: {foreign}")
        return flat, raw.get("_meta") or {}

    def stage_values(self, cfg, stage):
        flat = self.to_mapping(cfg)
        return collections.OrderedDict((n, flat[n]) for n in self.stage_fields(stage))

    def stage_digest(self, cfg, stage):
        """Fingerprint of a stage's VALUES (canonical JSON): two presets with the
        same values for a stage agree, whatever file or layout they came from.

        An UNSET optional setting — a str field at its empty default, e.g. "no
        NN model" — is left out: adding such a field to a stage later then keeps
        the digests other stages already recorded as their upstream (the stage's
        behaviour is unchanged until a value is set)."""
        vals = collections.OrderedDict(
            (n, v) for n, v in self.stage_values(cfg, stage).items()
            if not (n in self.STR_FIELDS and v == ""
                    and self.FIELDS[n].default == ""))
        canon = json.dumps(vals, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]

    def upstream_warnings(self, stages):
        """Warnings for stages whose recorded calibration upstream (_meta.upstream:
        {stage: {"digest", "name"}}) differs from the upstream values they now sit
        on. `stages` = load_with_info's info["stages"]."""
        out = []
        for s, st in stages.items():
            for up, rec in ((st["meta"] or {}).get("upstream") or {}).items():
                if up in stages and rec.get("digest") and \
                        rec["digest"] != stages[up]["digest"]:
                    now = stages[up]["ref"] or (
                        "not set" if stages[up].get("omitted") else "inline values")
                    out.append(f"{s} '{ref_label(st)}' was calibrated on "
                               f"{up} '{rec.get('name') or '?'}', but here {up} is "
                               f"'{now}' (different values)")
        return out

    def describe(self, preset):
        """One line per preset for tooltips: 'vignette: default · crop: x · …'."""
        _cfg, info = self.load_with_info(preset)
        return " · ".join(f"{s}: {ref_label(st)}"
                          for s, st in info["stages"].items())

    def dump_stage(self, cfg, stage, path, meta=None):
        """Write ONE stage of a Tuning as a stage preset (+ optional _meta)."""
        nested = self.to_nested(cfg)[stage]
        body = collections.OrderedDict()
        if meta:
            body["_meta"] = meta
        body.update(nested)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(body, fh, indent=2)
            fh.write("\n")

    def _all_defaults(self, stage):
        return all(self.FIELDS[n].default is not _NO_DEFAULT
                   for n in self.stage_fields(stage))

    def may_omit(self, stage):
        """Whether a preset may leave `stage` out: an INDEPENDENT stage whose
        fields all have defaults (nothing before it depends on it)."""
        return stage in self.INDEPENDENT and self._all_defaults(stage)

    def dump_composite(self, stages, path, meta=None):
        """Write a preset whose stages are given as {stage: stage-preset NAME or
        an inline {sub: {field: value}} / flat dict}. Every stage is required,
        except one `may_omit` allows (left out: it loads with its defaults); the
        result is validated by loading it back."""
        missing = [s for s in self.GROUPS if s not in stages and not self.may_omit(s)]
        if missing:
            raise ValueError(f"composite preset needs every stage; missing {missing}")
        body = collections.OrderedDict()
        if meta:
            body["_meta"] = meta
        for s in self.GROUPS:
            if s in stages:
                body[s] = stages[s]
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(body, fh, indent=2)
            fh.write("\n")
        self.load(path)

    def to_mapping(self, cfg):
        """Tuning -> a FLAT JSON-ready dict (tuples become lists)."""
        out = collections.OrderedDict()
        for n in self.FIELDS:
            v = getattr(cfg, n)
            out[n] = list(v) if isinstance(v, tuple) else v
        return out

    def to_nested(self, cfg):
        """Tuning -> a NESTED JSON-ready dict grouped by GROUPS (tuples -> lists)."""
        flat = self.to_mapping(cfg)
        out = collections.OrderedDict()
        for kind, subs in self.GROUPS.items():
            out[kind] = collections.OrderedDict(
                (sub, collections.OrderedDict((n, flat[n]) for n in names))
                for sub, names in subs.items())
        return out

    def dump(self, cfg, path):
        """Write a Tuning as a NESTED preset JSON (values only; docs live in the
        feature's tuning.py). Used by the calibration runner to emit a fitted preset."""
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_nested(cfg), fh, indent=2)
            fh.write("\n")
