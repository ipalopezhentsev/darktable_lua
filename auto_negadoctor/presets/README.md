# Tuning presets

Everything the debug UI's preset dropdown offers lives here:

| on disk | in the dropdown | what it is |
|---|---|---|
| `<name>.json` | `<name>` | a **tuning preset** — the analytical constants (below) |
| `<name>/` (folder) | `nn: <name>` | an **NN inversion model** — per-frame corrections on top of its base preset ([NN models](#nn-models-name-folders)) |
| `active.txt` | — | which one **darktable** runs use ([Selecting a preset](#selecting-a-preset)) |

Each `*.json` here is a **preset**: the values of the 58 fittable tuning
constants, grouped into a nested tree by the three calibration **kinds** and
their pipeline sub-stages:

```jsonc
{
  "crop":      { "border": {…}, "content": {…} },
  "inversion": { "film_base": {…}, "neutral_patch": {…}, "levels": {…},
                 "white_balance": {…}, "print": {…} },
  "vignette":  { "envelope": {…}, "profile": {…} }
}
```

It is the *values* half of the tuning configuration; the *documentation* half —
every field's rationale — lives in [`../tuning.py`](../tuning.py)'s `FIELDS`
schema, because JSON can't carry comments. The grouping (`GROUPS` in `tuning.py`)
is purely cosmetic: on load the tree is flattened back to the field set and
validated (it must cover **exactly** the 58 constants — no missing, no unknown,
each once) before being parsed into the immutable `Tuning` object the analysis
code reads via its `cfg` argument. A bare **flat** `CONSTANT: value` map is also
still accepted (older presets keep loading).

Structural/format constants (XMP byte offsets, the lens/negadoctor blob
templates, `CLIP_SRGB_THR`, `RESULTS_FILENAME`) are **not** here — a different
value there means a corrupt sidecar, not a different look, so there is nothing
to tune and they stay as plain constants in `auto_negadoctor.py`.

## Selecting a preset

**For darktable runs: edit [`active.txt`](active.txt)** — one line, written as the
dropdown shows it (`default_better_crop_and_inversion`, `nn: 29Nov2026`, …). It is
read fresh on every run, so the next darktable action uses it with no darktable
restart. Only darktable / command-line runs read it: the calibration runner and
the tests always start from `default` (or `$NEGA_PRESET`), so a darktable-side
choice never moves a calibration baseline.

From the command line, by name (→ `presets/<name>.json`) or by explicit path:

```sh
python auto_negadoctor.py img.tif --preset punchy
python auto_negadoctor.py img.tif --preset /path/to/experiment.json
python auto_negadoctor.py img.tif --model 29Nov2026        # an NN model folder
NEGA_PRESET=punchy python auto_negadoctor.py img.tif      # env var, same effect
```

Precedence: `--preset` / `--model` > `$NEGA_PRESET` / `$NEGA_MODEL` >
`active.txt` > the bundled `default`.

## Adopting calibration-fitted values (the whole point)

A calibration session writes a complete **drop-in preset** at
`tests/calibrations/<session>/fitted_preset.json` (= the default preset with the
session's fitted overrides applied). To adopt it there is **no editing of
`auto_negadoctor.py`** — either point at it directly, or copy it in as a named
preset:

```sh
# try it without committing to it
python auto_negadoctor.py img.tif --preset tests/calibrations/<session>/fitted_preset.json

# or promote it to a named preset
cp tests/calibrations/<session>/fitted_preset.json auto_negadoctor/presets/punchy.json
```

`fitted_params.json` in the same session folder remains the minimal record of
*just what moved* (constant → init → fitted); `fitted_preset.json` is the full,
runnable configuration.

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
