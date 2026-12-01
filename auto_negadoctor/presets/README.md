# Tuning presets

Everything the debug UI's preset dropdown offers lives here:

| on disk | in the dropdown | what it is |
|---|---|---|
| `<name>.json` | `<name>` | a **tuning preset** — picks one stage preset per pipeline stage (below) |
| `stages/<stage>/<name>.json` | — | a **stage preset** — ONE stage's constants + where they came from ([Staged presets](#staged-presets)) |
| `stages/film_base/<name>/` (folder) | — | an **NN film base model** a film_base stage preset selects ([NN film base stage](#nn-film-base-stage-stagesfilm_basename-folders)) |
| `stages/crop/<name>/` (folder) | — | an **NN crop model** a crop stage preset selects ([NN crop stage](#nn-crop-stage-stagescropname-folders)) |
| `stages/inversion/<name>/` (folder) | — | a **direct NN inversion model** an inversion stage preset selects ([Direct NN inversion stage](#direct-nn-inversion-stage-stagesinversionname-folders)) |
| `<name>/` (folder) | `nn: <name>` | an **NN inversion model** — per-frame corrections on top of its base preset ([NN models](#nn-models-name-folders)) |
| `active.txt` | — | which one **darktable** runs use ([Selecting a preset](#selecting-a-preset)) |

A **preset** is the values of the 66 fittable tuning constants (+ three settings,
`FILM_BASE_NN_MODEL` / `CROP_NN_MODEL` / `INVERSION_NN_MODEL`: which NN model the
film_base / crop / inversion stage uses, if any), split into the
four pipeline **stages** — each runs on the output of the ones before it, and
they are calibrated in that order:

```
vignette  ->  film_base  ->  crop  ->  inversion
```

Each stage of a preset is either the NAME of a stage preset or its values inline:

```jsonc
// presets/default_better_crop_and_inversion.json
{ "vignette": "default", "film_base": "default",
  "crop": "better_crop", "inversion": "calib_on_two" }

// a stage inline instead (the classic layout; flat CONSTANT: value maps load too)
{ ..., "crop": { "border": {…}, "content": {…} }, ... }
```

(Presets written before 2026-11-30 were fully inline, with `film_base` under
`inversion`; they load unchanged — NN models' frozen `base_preset.json` copies
are like that.)

It is the *values* half of the tuning configuration; the *documentation* half —
every field's rationale — lives in [`../tuning.py`](../tuning.py)'s `FIELDS`
schema, because JSON can't carry comments. The grouping (`GROUPS` in `tuning.py`)
is purely cosmetic: on load the tree is flattened back to the field set and
validated (it must cover **exactly** the 69 fields — no missing, no unknown,
each once) before being parsed into the immutable `Tuning` object the analysis
code reads via its `cfg` argument. A bare **flat** `CONSTANT: value` map is also
still accepted (older presets keep loading).

**Constants added later carry a default** (`_F(..., default=…)` in `tuning.py`):
a preset written before such a constant existed — any preset here, an NN model's
frozen `base_preset.json`, a recorded calibration session — loads with that
default instead of failing validation, and its file is left untouched (so an NN
model's parent/copy digest still matches). So far: `BASE_REL_DENSITY_TOL` (0.1),
`VIG_TAIL_JUMP_MAX` (1.5), `CROP_NN_MODEL` (`""` = analytical crop) and
`INVERSION_NN_MODEL` (`""` = analytical inversion), all 2026-11-30;
`FILM_BASE_NN_MODEL` (`""` = analytical film base), 2026-12-01. An unset model
setting (`""`) is left out of its stage's value digest, so adding one never makes
stages calibrated earlier warn about a "different" upstream. A newly written/fitted preset
spells them out.

Structural/format constants (XMP byte offsets, the lens/negadoctor blob
templates, `CLIP_SRGB_THR`, `RESULTS_FILENAME`) are **not** here — a different
value there means a corrupt sidecar, not a different look, so there is nothing
to tune and they stay as plain constants in `auto_negadoctor.py`.

## Selecting a preset

**For darktable runs: edit [`active.txt`](active.txt)** — one line, written as the
dropdown shows it (`default_nn_crop_and_nn_direct_inversion` — the current one —,
`default_nn_base_nn_crop_and_nn_direct_inversion` — the same plus the NN film
base —, `nn: 29Nov2026`, …). It is
read fresh on every run, so the next darktable action uses it with no darktable
restart. Only darktable / command-line runs read it: the calibration runner and
the tests start from `default` (or `$NEGA_PRESET`, or a session's own base
preset), so a darktable-side choice never moves a calibration baseline.

From the command line, by name (→ `presets/<name>.json`) or by explicit path:

```sh
python auto_negadoctor.py img.tif --preset punchy
python auto_negadoctor.py img.tif --preset /path/to/experiment.json
python auto_negadoctor.py img.tif --model 29Nov2026        # an NN model folder
NEGA_PRESET=punchy python auto_negadoctor.py img.tif      # env var, same effect
```

Precedence: `--preset` / `--model` > `$NEGA_PRESET` / `$NEGA_MODEL` >
`active.txt` > the bundled `default`.

## Staged presets

`stages/<stage>/<name>.json` holds ONLY that stage's constants plus a `_meta`
block saying where they came from. A stage preset made from a calibration
session records the **upstream** stages it was calibrated on (name + a
fingerprint of their values):

```jsonc
// presets/stages/crop/better_crop.json
{ "_meta": { "stage": "crop", "session": "2026-..._crop_07",
             "base_preset": "default",
             "upstream": { "vignette":  {"name": "default", "digest": "466d5e…"},
                           "film_base": {"name": "default", "digest": "6508ab…"} } },
  "border": {…}, "content": {…} }
```

A preset that puts a stage on DIFFERENT upstream values than it was calibrated on
gets a **warning** (calibration manager Presets tab, the debug UI dropdown
tooltip): e.g. *"crop 'better_crop' was calibrated on film_base 'default', but
here film_base is 'v2'"*. Fingerprints compare values, so a renamed copy of the
same values doesn't warn. Re-calibrate the downstream stage on the new upstream
to clear it.

The four original presets were split this way on 2026-11-30 (values verified
identical; NN models still see their parent as unchanged). Their stage presets
say `migrated_from` instead of a session — how they were calibrated wasn't
recorded, so they carry no upstream and never warn.

## Calibrating stage by stage

1. **Pick the base preset** for a session (calibration manager: the *base preset*
   row in the config editor; CLI `--base-preset NAME`; config `fit.base_preset`).
   Everything the session doesn't fit comes from it — in particular the stages
   BEFORE the one you calibrate. Default: `default`.
2. Run it. Besides `fitted_preset.json` (the full base + fit), the session writes
   **`fitted_stage.json`**: just the calibrated stage, with its provenance.
3. **Adopt** it: calibration manager → Results → *Adopt as stage preset…* saves it
   as `stages/<stage>/<name>.json` and offers to create a preset = the base preset
   with that stage swapped in. Or compose presets yourself in the **Presets** tab
   (*New preset…*: one stage preset per stage; mismatches are flagged before you
   save).
4. Move on to the next stage with the new preset as its base.

By hand: `cp tests/calibrations/<session>/fitted_stage.json
presets/stages/<stage>/<name>.json`, then reference `<name>` in a preset.
`fitted_params.json` stays the minimal record of *just what moved*;
`fitted_preset.json` is a complete runnable preset (`--preset <path>` to try it).

## NN crop stage (`stages/crop/<name>/` folders)

A crop stage preset can REPLACE the analytical content crop with a trained network
([specs/08](../specs/08_nn_crop.md)): its `CROP_NN_MODEL` names a model folder
`stages/crop/<name>/` (`model.json` + `weights.npz`). The analytical crop constants
stay in the same stage preset — the analytical crop still runs as the NN's
baseline, its wide-rebate guard and the fallback (B&W rolls, a model error).

```jsonc
// presets/stages/crop/nn_crop_30Nov.json
{ "_meta": { "stage": "crop", "kind": "crop_nn", "session": "…_crop_nn_01", … },
  "border": {…}, "content": {…},              // analytical (fallback / guard)
  "nn": { "CROP_NN_MODEL": "nn_crop_30Nov" } } // -> stages/crop/nn_crop_30Nov/
```

**Adopting** = calibration manager → Results → select a `crop_nn` session →
*Adopt as stage preset…*: it copies the session's `model/` folder to
`stages/crop/<name>/`, writes `stages/crop/<name>.json` pointing at it, and offers
a preset = the base preset with that crop stage. By hand: copy the folder, copy
the session's `fitted_stage.json` to `stages/crop/<name>.json` and set its
`CROP_NN_MODEL` to `<name>`.

Inference is numpy — darktable runs need no torch. A model whose folder is gone
STOPS a darktable run with an error (rather than silently cropping
analytically). A model records its feature version; after a feature change it
refuses to load → retrain (calibration kind `crop_nn`, config `crop_nn_cv`).
The active NN *inversion* model `nn: 29Nov2026` was REBASED onto this crop on
2026-11-30 (see [Rebasing a model](#rebasing-a-model-onto-another-stage)), so
darktable runs use the NN crop + the NN inversion together.

## NN film base stage (`stages/film_base/<name>/` folders)

A film_base stage preset can REPLACE the analytical choice of the roll's film base
with a trained network ([specs/10](../specs/10_nn_film_base.md)): its
`FILM_BASE_NN_MODEL` names a model folder `stages/film_base/<name>/`
(`model.json` + `weights.npz`). The model picks the base COLOUR from all frames'
colours, with no rectangle search. The analytical constants stay in the same
stage preset; the analytical search still runs (per-frame candidates, fallback,
the comparison in the session files). B&W rolls keep the grey base search; your
override (*Set global film base from this frame*) still wins. Adopting works like
the NN crop (Results → *Adopt as stage preset…* on a `film_base_nn` session).
Inference is numpy; a model that can't load STOPS a darktable run.

`nn_base_01Dec2026` (2026-12-01, 8 rolls held out: wrong rolls 1 → 0 — roll 2410-1
0.198 → 0.009 D — median error 0.0045 → 0.0041 D). Retraining the NN crop and the
direct NN inversion on it gave `nn_crop_01Dec2026` / `nn_direct_01Dec2026` (level
with the 30Nov models on the 4 crop / inversion rolls, whose base barely moved).
Together: **`default_nn_base_nn_crop_and_nn_direct_inversion`** = vignette
`default` · film_base `nn_base_01Dec2026` · crop `nn_crop_01Dec2026` · inversion
`nn_direct_01Dec2026`. The crop and inversion learned on that film base: a preset
combining them with another film base gets the upstream warning.

## Direct NN inversion stage (`stages/inversion/<name>/` folders)

An inversion stage preset can REPLACE the analytical inversion with a trained
network ([specs/09](../specs/09_nn_inversion_direct.md)): its `INVERSION_NN_MODEL`
names a model folder `stages/inversion/<name>/` (`model.json` + `weights.npz`). The
model sets all 8 params per frame from the negative + film base + crop alone; the
analytical constants stay in the same stage preset as the fallback (B&W rolls, a
model error) and for comparison (`params_analytical` in the session files).
Adopting works exactly like the NN crop (Results → *Adopt as stage preset…* on an
`inversion_nn_direct` session). Inference is numpy (no torch); a model that can't
load STOPS a darktable run.

`nn_direct_30Nov2026` (2026-11-30, held-out 0.0488 → 0.0376 vs the analytical
inversion, the corrective `29Nov2026` 0.0440 on the same crop) is used by
`default_nn_crop_and_nn_direct_inversion` = vignette `default` · film_base
`default` · crop `nn_crop_30Nov2026` · inversion `nn_direct_30Nov2026` — the
current `active.txt` entry. The model learned on what its upstream stages produce:
a preset combining it with another vignette / film base / crop gets the upstream
warning — retrain (`inversion_nn_direct_cv`) on that base.

## NN models (`<name>/` folders)

A folder here holding `model.json` + `weights.pt` is a trained **NN inversion
model** (calibration kind `inversion_nn`, [specs/07](../specs/07_nn_inversion.md)):
per-frame corrections applied on top of the analytical result of its **base
preset** — the analysis runs on that preset, whatever else is selected. The folder
holds `model.json` (the parent preset's name, which params it corrects and by how
much at most, its feature groups, training options + provenance, the
cross-validation verdict), `weights.pt` (the ensemble members, feature scaling,
optional embedding PCA) and `base_preset.json` (the frozen copy of the base preset,
see below).

**Adopting a model** = copy a calibration session's `model/` folder here under a
name of your choice:

    tests/calibrations/<session>/model/  ->  presets/<name>/

It then appears in the dropdown as `nn: <name>`; choosing it re-runs the roll with
the model's corrections (annotations and apply-on-close work as with any preset).
Put `nn: <name>` in `active.txt` to make darktable use it.

**A model carries its own copy of its base preset.** Its corrections were learned
for that preset's exact values, so training stores a frozen copy,
`<name>/base_preset.json`, and the model always runs on it. Editing or deleting the
parent `presets/<preset>.json` afterwards can't change or break the model.
Recalibrating the parent doesn't update the model either: retrain it to build on
the new values.

The dropdown shows the relationship. The entry sits directly under its parent as
`nn: <name>  (base: <preset>)`; hover it for the details (training rolls, held-out
verdict), and the parent's own tooltip lists the models built on it. If the parent
was edited or deleted since training, the entry reads `(base: <preset> as of
training)` and still works, and darktable runs log a note.

### Rebasing a model onto another stage

A model's `base_preset.json` may itself be a STAGED preset (stage-preset names
instead of inline values). Swapping one of its stages — e.g. putting the model on
a new crop stage — is a **rebase**: the model then runs on the new base, but its
corrections were learned on the old one. Record it in `model.json`:

```jsonc
"rebased": { "date": "2026-11-30",
             "base_preset": "default_nn_crop_and_inversion", // the preset the copy now equals
             "trained_base_copy": "base_preset_trained.json", // the copy it was trained on
             "changed_stages": { "crop": "better_crop -> nn_crop_30Nov2026" } }
```

`model.json`'s `base_preset` stays the training provenance; the dropdown then
lists the model under the `rebased.base_preset` preset, its tooltip and darktable
runs say it was rebased, and restoring = renaming `base_preset_trained.json` back
to `base_preset.json` and dropping the `rebased` record. Note a staged copy
follows edits to the stage presets it names (that is the point of staging).

`29Nov2026` (2026-11-30): trained on `default_better_crop_and_inversion`, rebased
onto crop `nn_crop_30Nov2026` (= `default_nn_crop_and_inversion`). Scored on the
4 fixture rolls (in-sample — it was trained on them; median histogram EMD vs your
edits): 0.0256 on its training base → 0.0260 on the NN-crop base (seed noise
≈ ±0.0013; analytical alone 0.0480 → 0.0488), 0 clipping frames. Retrain
`inversion_nn` on `default_nn_crop_and_inversion` to fit the corrections to the
new crop.

Models trained before the copy existed (no `base_preset.json`) still run on the
parent by name. For those the tooltip says so, and a deleted parent greys the entry
out and stops a darktable run with an error.

Running a model needs the optional torch stack: `uv sync --group nn` (a plain
`uv sync` removes it again; a darktable run then stops with an error saying so in
its `processing.log`). A
model is only valid for the feature version it was trained with (checked on load)
— retrain it after the feature code changes.

## Editing a preset by hand

It's plain JSON — change a value and run. The schema validation will reject a
typo'd or missing key on load and tell you which. For what each constant does
and its sane range, read `FIELDS` in `tuning.py` (the field docs) and the
per-kind ranges in `tests/calibration_registry.py`.

Mind that a stage preset can be shared: editing `stages/crop/better_crop.json`
changes every preset that references it (the Presets tab's *used by* column lists
them). To change one preset only, copy the stage preset under a new name first.
An NN model is unaffected either way (it runs on its frozen copy), but its
dropdown entry will then say its parent changed since training.
